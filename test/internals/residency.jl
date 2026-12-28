println("
------------------------------
|   CPU Residency Tests      |
------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: DiskStorage, MemoryStorage, HostEnvStorage, MmapBasisSpec, MmapBasis,
    REFCOUNTED_MMAP, live_mappings, compact_environments!, resolve_environment_solver,
    BufferAllocator, DefaultAllocator, ScratchOutputOperator, _with_krylov_context,
    TransferMatrix, regularize, l_RR, r_RR
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, nonzero_values
using KrylovKit
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

# Exact backing-storage byte size (works for TensorMap, BlockTensorMap, SparseBlockTensorMap).
_residency_tensor_bytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_residency_tensor_bytes(t::BlockTensorMap) =
    sum(_residency_tensor_bytes, parent(t); init = Int64(0))
_residency_tensor_bytes(t::SparseBlockTensorMap) =
    sum(_residency_tensor_bytes, nonzero_values(t); init = Int64(0))
_residency_tensor_bytes(v::AbstractVector) =
    sum(_residency_tensor_bytes, v; init = Int64(0))

function _residency_env_total_bytes(envs)
    return _residency_tensor_bytes(envs.GLs) + _residency_tensor_bytes(envs.GRs)
end

function _cpu_live_bytes()::Int64
    GC.gc(true)
    return Int64(Base.gc_live_bytes())
end

# Instrumented operator wrapper that samples GC-managed live bytes on every apply.
# Forwards scratch-output traits so `_with_krylov_context` exercises `ScratchOutputOperator`.
mutable struct CPUResidencyProbeOp{O}
    const op::O
    const base_bytes::Int64
    applies::Int
    peak_delta::Int64
    last_delta::Int64
end
CPUResidencyProbeOp(op, base_bytes::Int64) =
    CPUResidencyProbeOp(op, base_bytes, 0, Int64(0), Int64(0))

function _record_sample!(p::CPUResidencyProbeOp)
    d = _cpu_live_bytes() - p.base_bytes
    p.last_delta = d
    if d > p.peak_delta
        p.peak_delta = d
    end
    return nothing
end

function (p::CPUResidencyProbeOp)(x)
    p.applies += 1
    y = p.op(x)
    _record_sample!(p)
    return y
end
(p::CPUResidencyProbeOp)(x, t::Number) = p(x)

function MPSKit.apply_into_scratch(p::CPUResidencyProbeOp, x, allocator)
    p.applies += 1
    y = MPSKit.apply_into_scratch(p.op, x, allocator)
    _record_sample!(p)
    return y
end
MPSKit._supports_scratch_output(::Type{<:CPUResidencyProbeOp{O}}) where {O} =
    MPSKit._supports_scratch_output(O)
MPSKit._operator_allocator(p::CPUResidencyProbeOp) = MPSKit._operator_allocator(p.op)
MPSKit.release!(p::CPUResidencyProbeOp) = MPSKit.release!(p.op)

function _build_tfim_infinite_cpu(L::Int, D::Int; T = ComplexF64, g = 1.5, seed = 2026)
    Random.seed!(seed + L)
    X = S_x(T, Trivial; spin = 1 // 2) * 2
    ZZ = S_z_S_z(T, Trivial; spin = 1 // 2) * 4
    P = space(X, 1)
    lattice = PeriodicArray(fill(P, L))
    H = InfiniteMPOHamiltonian(lattice, (i,) => -g * X for i in 1:L) +
        InfiniteMPOHamiltonian(lattice, (i, i + 1) => -ZZ for i in 1:L)
    ψ = InfiniteMPS(randn, T, fill(P, L), fill(ℂ^D, L))
    return ψ, H
end

# Bound formula: Δpeak <= n_env * B_env + (n_res + n_work) * B_vec + c * B_temp + slack
function _residency_bound(;
        B_env::Int64, B_vec::Int64,
        n_env::Int, n_res::Int, n_work::Int, c::Int, B_temp::Int64 = B_vec,
        slack::Int64 = max(Int64(1 << 19), B_vec ÷ 2)
    )
    return Int64(n_env) * B_env + Int64(n_res + n_work) * B_vec + Int64(c) * B_temp + slack
end

@testset "CPU Residency" begin
    if !REFCOUNTED_MMAP
        @info "Skipping mmap-based CPU residency tests (REFCOUNTED_MMAP == false)"
    else
        D = 128
        krylovdim = 14
        # Deterministic fast env solve (residency check, not ground-state convergence)
        env_alg = GMRES(; tol = 1e-4, krylovdim = 8, maxiter = 1)
        solve_alg_base = (; tol = 1e-12, krylovdim, maxiter = 1)

        # Under default B2 retention settings, idle scratch allocators stay bounded by the
        # effective trim threshold. The residency tests below set trim threshold to 0 so
        # retained per-environment scratch buffers do not mask live-byte deltas.
        @testset "Default scratch retention stays within trim threshold" begin
            ψ, H = _build_tfim_infinite_cpu(8, D; seed = 1010)
            mktempdir() do dir
                withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => nothing) do
                    ds = DiskStorage(; dir, threshold = 0, fallback = false)
                    envs = environments(ψ, H, ψ, env_alg; storage = ds)
                    compact_environments!(envs; force = true)
                    thresh = MPSKit._cpu_buffer_trim_threshold_bytes()
                    retained = isnothing(envs.scratch.halves) ? 0 :
                        sum(a -> a isa BufferAllocator ? length(a) : 0, envs.scratch.halves)
                    @test retained <= thresh
                end
            end
        end

        withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do

        @testset "Local AC eigsolve residency & L-independence (DiskStorage + MmapBasisSpec)" begin
            deltas = Dict{Int, Int64}()
            b_env_totals = Dict{Int, Int64}()
            b_vecs = Dict{Int, Int64}()
            b_envs = Dict{Int, Int64}()
            delta_ortho_4 = Int64(0)

            for L in (4, 16)
                mktempdir() do dir
                    ψ, H = _build_tfim_infinite_cpu(L, D; seed = 2026)
                    ds = DiskStorage(; dir, threshold = 0, fallback = false)
                    envs = environments(ψ, H, ψ, env_alg; storage = ds)
                    compact_environments!(envs; force = true)
                    @test envs.storage isa DiskStorage

                    B_env = _residency_tensor_bytes(envs.GLs[1])
                    B_env_total = _residency_env_total_bytes(envs)
                    B_vec = _residency_tensor_bytes(ψ.AC[2])
                    b_envs[L] = B_env
                    b_env_totals[L] = B_env_total
                    b_vecs[L] = B_vec

                    Hc = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; allocator = DefaultAllocator())
                    x0 = copy(ψ.AC[2])
                    spec_mm = MmapBasisSpec(; dir, threshold = 0, fallback = false)
                    alg_mm = Lanczos(; solve_alg_base..., basis = spec_mm)

                    # Warmup once on L=4 to eliminate JIT compilation heap artifacts
                    if L == 4
                        eigsolve(Hc, x0, 1, :SR, Lanczos(; tol = 1e-12, krylovdim = 4, maxiter = 1, basis = spec_mm))
                    end

                    base = _cpu_live_bytes()
                    probe = CPUResidencyProbeOp(Hc, base)
                    _, _, info = eigsolve(probe, x0, 1, :SR, alg_mm)
                    deltas[L] = probe.peak_delta

                    # CPU mmap: n_env = 0 (GC heap excludes mmap), n_res = 0, n_work = 4, c = 2
                    bound = _residency_bound(;
                        B_env, B_vec, n_env = 0, n_res = 0, n_work = 4, c = 2
                    )
                    @info "CPU AC eigsolve (L=$L, D=$D, MmapBasis)" applies = probe.applies Δpeak = probe.peak_delta bound B_env B_vec B_env_total
                    @test probe.applies >= krylovdim ÷ 2
                    @test probe.peak_delta <= bound
                    @test probe.peak_delta < B_env_total ÷ 2

                    # Contrast case on L=4: OrthonormalBasisSpec keeps the Krylov basis on the GC heap
                    if L == 4
                        alg_ortho = Lanczos(; solve_alg_base..., basis = KrylovKit.OrthonormalBasisSpec())
                        base_o = _cpu_live_bytes()
                        probe_o = CPUResidencyProbeOp(Hc, base_o)
                        eigsolve(probe_o, x0, 1, :SR, alg_ortho)
                        delta_ortho_4 = probe_o.peak_delta
                        @info "CPU AC eigsolve contrast (L=4, OrthonormalBasis)" applies = probe_o.applies Δpeak = probe_o.peak_delta vs_mmap = deltas[4]
                        @test probe_o.peak_delta > deltas[4] + Int64(krylovdim ÷ 2) * B_vec
                    end
                end
            end

            # L-independence: peak delta at L=16 must not scale with L (4x more env tensors)
            @info "CPU AC eigsolve L-independence" Δ_L4 = deltas[4] Δ_L16 = deltas[16] total_L4 = b_env_totals[4] total_L16 = b_env_totals[16]
            @test abs(deltas[16] - deltas[4]) <= max(2 * b_vecs[16], Int64(1 << 20))
            @test deltas[16] < b_env_totals[16] ÷ 4
            @test delta_ortho_4 > deltas[16] + Int64(krylovdim ÷ 2) * b_vecs[4]
        end

        @testset "Storage contrast: MemoryStorage vs DiskStorage environments (L = 16)" begin
            L = 16
            ψ, H = _build_tfim_infinite_cpu(L, D; seed = 3030)

            base_mem = _cpu_live_bytes()
            envs_mem = environments(ψ, H, ψ, env_alg; storage = MemoryStorage())
            compact_environments!(envs_mem; force = true)
            B_env_total = _residency_env_total_bytes(envs_mem)
            delta_mem = GC.@preserve envs_mem (_cpu_live_bytes() - base_mem)
            envs_mem = nothing

            mktempdir() do dir
                base_disk = _cpu_live_bytes()
                ds = DiskStorage(; dir, threshold = 0, fallback = false)
                envs_disk = environments(ψ, H, ψ, env_alg; storage = ds)
                compact_environments!(envs_disk; force = true)
                delta_disk = GC.@preserve envs_disk (_cpu_live_bytes() - base_disk)
                B_env = _residency_tensor_bytes(envs_disk.GLs[1])
                @info "CPU envs storage contrast (L=16, D=$D)" delta_mem delta_disk B_env B_env_total
                @test delta_mem >= B_env_total ÷ 2
                @test delta_disk <= B_env + Int64(1 << 20)
                @test delta_disk < delta_mem ÷ 4
            end
        end

        _fast_tests || @testset "Infinite-env GMRES linsolve residency (TransferMatrix + resolve_environment_solver)" begin
            L = 16
            mktempdir() do dir
                ψ, H = _build_tfim_infinite_cpu(L, D; seed = 4040)
                ds = DiskStorage(; dir, threshold = 0, fallback = false)
                envs = environments(ψ, H, ψ, env_alg; storage = ds)
                compact_environments!(envs; force = true)

                # Verify resolve_environment_solver attaches MmapBasisSpec with DiskStorage
                alg_gm_req = GMRES(; solve_alg_base...)
                alg_gm_resolved = withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
                    resolve_environment_solver(alg_gm_req, ψ, H, ψ; storage = ds)
                end
                @test alg_gm_resolved.basis isa MmapBasisSpec
                @test alg_gm_resolved.basis.dir == dir
                @test alg_gm_resolved.basis.threshold == 0
                @test alg_gm_resolved.basis.fallback == false

                # Build the regularized identity-level transfer matrix from compute_rightenvs! (GR1)
                T_op = regularize(TransferMatrix(ψ.AR, ψ.AR; allocator = DefaultAllocator()), l_RR(ψ), r_RR(ψ))
                b = copy(envs.GRs[end][1])
                x0 = zerovector(b)
                B_vec = _residency_tensor_bytes(b)
                B_env = _residency_tensor_bytes(envs.GLs[1])
                B_env_total = _residency_env_total_bytes(envs)

                # Warmup with CPUResidencyProbeOp at full krylovdim so one-time
                # MmapBasis/KrylovKit and probe specialization allocations are settled.
                linsolve(CPUResidencyProbeOp(T_op, _cpu_live_bytes()), b, x0, alg_gm_resolved, 1, -1)

                base = _cpu_live_bytes()
                probe = CPUResidencyProbeOp(T_op, base)
                linsolve(probe, b, x0, alg_gm_resolved, 1, -1)
                bound = _residency_bound(;
                    B_env, B_vec, n_env = 0, n_res = 0, n_work = 4, c = 2
                )
                @info "CPU GMRES linsolve (L=$L, D=$D, MmapBasis)" applies = probe.applies Δpeak = probe.peak_delta bound B_vec B_env_total
                @test probe.applies >= krylovdim ÷ 2
                @test probe.peak_delta <= bound
                @test probe.peak_delta < B_env_total ÷ 4

                # Contrast: OrthonormalBasisSpec GMRES
                alg_gm_ortho = GMRES(; solve_alg_base..., basis = KrylovKit.OrthonormalBasisSpec())
                base_o = _cpu_live_bytes()
                probe_o = CPUResidencyProbeOp(T_op, base_o)
                linsolve(probe_o, b, x0, alg_gm_ortho, 1, -1)
                @info "CPU GMRES linsolve contrast (OrthonormalBasis)" applies = probe_o.applies Δpeak = probe_o.peak_delta vs_mmap = probe.peak_delta
                @test probe_o.peak_delta > probe.peak_delta + Int64(max(2, probe_o.applies - 4)) * B_vec

                # Also exercise real MPSKit.compute_rightenvs! with MmapBasisSpec
                base_cr = _cpu_live_bytes()
                MPSKit.compute_rightenvs!(envs, ψ, H, ψ, alg_gm_resolved; allocator = DefaultAllocator())
                delta_cr = _cpu_live_bytes() - base_cr
                @info "CPU compute_rightenvs! post-call delta (L=$L, MmapBasis)" delta_cr B_env_total
                @test delta_cr < B_env_total ÷ 4
            end
        end

        @testset "_with_krylov_context wrapper path (ScratchOutputOperator / M3 guard)" begin
            L = 4
            mktempdir() do dir
                ψ, H = _build_tfim_infinite_cpu(L, D; seed = 5050)
                ds = DiskStorage(; dir, threshold = 0, fallback = false)
                envs = environments(ψ, H, ψ, env_alg; storage = ds)
                compact_environments!(envs; force = true)
                spec_mm = MmapBasisSpec(; dir, threshold = 0, fallback = false)

                # (a) AC eigsolve through _with_krylov_context with BufferAllocator (catches M3)
                scratch_ac = BufferAllocator()
                Hc = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; allocator = scratch_ac)
                x0 = copy(ψ.AC[2])
                B_env = _residency_tensor_bytes(envs.GLs[1])
                B_vec_ac = _residency_tensor_bytes(x0)
                alg_lanczos_mm = Lanczos(; solve_alg_base..., basis = spec_mm)
                # Warmup with a throwaway allocator so `scratch_ac` starts empty at baseline
                warmup_ac = BufferAllocator()
                Hc_warm = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; allocator = warmup_ac)
                _with_krylov_context(Hc_warm, x0, Lanczos(; tol = 1e-12, krylovdim = 4, maxiter = 1, basis = spec_mm); scratch = warmup_ac) do op, x
                    eigsolve(op, x, 1, :SR, Lanczos(; tol = 1e-12, krylovdim = 4, maxiter = 1, basis = spec_mm))
                end

                base_ac = _cpu_live_bytes()
                probe_ac = CPUResidencyProbeOp(Hc, base_ac)
                _with_krylov_context(probe_ac, x0, alg_lanczos_mm; scratch = scratch_ac) do op, x
                    eigsolve(op, x, 1, :SR, alg_lanczos_mm)
                end
                bound_ac = _residency_bound(;
                    B_env, B_vec = B_vec_ac, n_env = 0, n_res = 0, n_work = 4, c = 2
                )
                @info "CPU _with_krylov_context AC Lanczos+MmapBasis (M3 check)" applies = probe_ac.applies Δpeak = probe_ac.peak_delta bound = bound_ac scratch_max = Int64(scratch_ac.max_offset)
                @test probe_ac.applies >= krylovdim ÷ 2
                @test probe_ac.peak_delta <= bound_ac
                @test Int64(scratch_ac.max_offset) <= bound_ac

                # (b) TransferMatrix GMRES through _with_krylov_context with BufferAllocator (catches M3)
                scratch_tm = BufferAllocator()
                T_op = regularize(TransferMatrix(ψ.AR, ψ.AR; allocator = scratch_tm), l_RR(ψ), r_RR(ψ))
                b = copy(envs.GRs[end][1])
                x0_tm = zerovector(b)
                B_vec_tm = _residency_tensor_bytes(b)
                alg_gm_mm = GMRES(; solve_alg_base..., basis = spec_mm)

                # Warm `scratch_tm` before taking `base_tm` so Δpeak excludes initial buffer allocation
                alg_gm_warm = GMRES(; tol = 1e-12, krylovdim = 4, maxiter = 1, basis = spec_mm)
                _with_krylov_context(T_op, (b, x0_tm), alg_gm_warm; scratch = scratch_tm, extra_scalars = (1, -1)) do op, (b_k, x_k)
                    linsolve(op, b_k, x_k, alg_gm_warm, 1, -1)
                end

                base_tm = _cpu_live_bytes()
                probe_tm = CPUResidencyProbeOp(T_op, base_tm)
                _with_krylov_context(probe_tm, (b, x0_tm), alg_gm_mm; scratch = scratch_tm, extra_scalars = (1, -1)) do op, (b_k, x_k)
                    linsolve(op, b_k, x_k, alg_gm_mm, 1, -1)
                end
                bound_tm = _residency_bound(;
                    B_env, B_vec = B_vec_tm, n_env = 0, n_res = 0, n_work = 4, c = 2
                )
                @info "CPU _with_krylov_context TM GMRES+MmapBasis (M3 check)" applies = probe_tm.applies Δpeak = probe_tm.peak_delta bound = bound_tm scratch_max = Int64(scratch_tm.max_offset)
                @test probe_tm.applies >= krylovdim ÷ 2
                @test probe_tm.peak_delta <= bound_tm
                @test Int64(scratch_tm.max_offset) <= bound_tm
            end
        end

        _fast_tests || @testset "No retention over 3 environments(...) builds" begin
            L = 8
            ψ, H = _build_tfim_infinite_cpu(L, D; seed = 6060)
            function _build_and_drop_cpu_env(ψ, H, dir, env_alg)
                ds = DiskStorage(; dir, threshold = 0, fallback = false)
                envs = environments(ψ, H, ψ, env_alg; storage = ds)
                compact_environments!(envs; force = true)
                return WeakRef(envs), WeakRef(ds), WeakRef(envs.scratch)
            end
            mktempdir() do dir
                # Warmup build to stabilize caches and JIT
                wr_warm = _build_and_drop_cpu_env(ψ, H, dir, env_alg)
                GC.gc(true); GC.gc(true)
                base_bytes = _cpu_live_bytes()
                base_maps = live_mappings()
                deltas = Int64[]
                wrs = Any[]

                for iter in 1:3
                    wr = _build_and_drop_cpu_env(ψ, H, dir, env_alg)
                    push!(wrs, wr)
                    GC.gc(true); GC.gc(true)
                    push!(deltas, _cpu_live_bytes() - base_bytes)
                end
                after_maps = live_mappings()
                warm_alive = map(w -> !isnothing(w.value), wr_warm)
                iter_alive = [map(w -> !isnothing(w.value), wr) for wr in wrs]
                @info "CPU 3-build retention" deltas = Tuple(deltas) base_maps after_maps warm_alive iter_alive
                if any(warm_alive) || any(any, iter_alive)
                    for (idx, wr) in enumerate(vcat([wr_warm], wrs))
                        e = wr[1].value
                        if !isnothing(e)
                            @info "CPU retained envs #$idx" scratch_halves_bytes = Base.summarysize(e.scratch) envs_bytes = Base.summarysize(e) has_retired = !isnothing(e.storage.retired) tls_keys = collect(keys(Base.task_local_storage()))
                        end
                    end
                end
                @test deltas[end] <= Int64(512 * 1024)
                @test after_maps == base_maps
            end
        end
        end # withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0")
    end
end
