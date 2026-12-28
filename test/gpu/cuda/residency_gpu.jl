println("
-------------------------------------
|   CUDA Residency tests            |
-------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: HostEnvStorage, MemoryStorage, HostStagedBasisSpec,
    compact_environments!, resolve_environment_solver, DefaultAllocator,
    BufferAllocator, ScratchOutputOperator, _with_krylov_context,
    TransferMatrix, regularize, l_RR, r_RR
using TensorKit
using TensorOperations
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, nonzero_values
using KrylovKit
using CUDA, cuTENSOR
using Adapt
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

# Exact backing-storage byte size (works on CPU or GPU tensors).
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

function _meminfo_used_bytes()::Int64
    mi = CUDA.MemoryInfo()
    total = hasproperty(mi, :total_bytes) ? mi.total_bytes : mi.total
    free = hasproperty(mi, :free_bytes) ? mi.free_bytes : mi.free
    return Int64(total - free)
end

# Never calls `reclaim_gpu_caches!` (safe inside solves).
function _gpu_used_bytes()::Int64
    CUDA.synchronize()
    GC.gc(true)
    CUDA.reclaim()
    used = CUDA.used_memory()
    return ismissing(used) ? _meminfo_used_bytes() : Int64(used)
end

function _host_env_cache_stats(ext)
    isnothing(ext) && return (containers = 0, live_slots = 0, prefetch_slots = 0, total_live = 0)
    return @lock ext._HOST_ENV_CACHE_LOCK begin
        containers = length(ext._HOST_ENV_DEV_CACHES)
        live_slots = 0
        prefetch_slots = 0
        for c in values(ext._HOST_ENV_DEV_CACHES)
            live_slots += (!isnothing(c.val1)) + (!isnothing(c.val2))
            prefetch_slots += !isnothing(c.pf_val)
        end
        (; containers, live_slots, prefetch_slots, total_live = live_slots + prefetch_slots)
    end
end

function _ts(msg::AbstractString)
    get(ENV, "MPSKIT_TEST_VERBOSE", "0") == "1" || return nothing
    println("[gpu-residency ", round(time(); digits = 1), "] ", msg)
    flush(stdout)
    return nothing
end

# Instrumented GPU operator wrapper sampling VRAM and `_HOST_ENV_DEV_CACHES` on each apply.
# Forwards scratch-output traits so `_with_krylov_context` exercises `ScratchOutputOperator`.
mutable struct GPUResidencyProbeOp{O, E}
    const op::O
    const ext::E
    const base_bytes::Int64
    const sample_every::Int
    applies::Int
    samples::Int
    sample_time_s::Float64
    peak_delta::Int64
    last_delta::Int64
    max_live_slots::Int
    max_total_live::Int
    sample_applies::Vector{Int}
    sample_deltas::Vector{Int64}
end
GPUResidencyProbeOp(op, ext, base_bytes::Int64; sample_every::Int = 1) =
    GPUResidencyProbeOp(
        op, ext, base_bytes, sample_every, 0, 0, 0.0, Int64(0), Int64(0), 0, 0, Int[], Int64[]
    )

function _record_gpu_sample!(p::GPUResidencyProbeOp; force::Bool = false)
    (force || p.applies == 1 || mod(p.applies, p.sample_every) == 0) || return nothing
    t0 = time()
    d = _gpu_used_bytes() - p.base_bytes
    p.sample_time_s += time() - t0
    p.samples += 1
    p.last_delta = d
    push!(p.sample_applies, p.applies)
    push!(p.sample_deltas, d)
    if d > p.peak_delta
        p.peak_delta = d
    end
    stats = _host_env_cache_stats(p.ext)
    p.max_live_slots = max(p.max_live_slots, stats.live_slots)
    p.max_total_live = max(p.max_total_live, stats.total_live)
    return nothing
end

function _max_plateau_drift(p::GPUResidencyProbeOp; from_apply::Int = 3)::Int64
    idxs = findall(>=(from_apply), p.sample_applies)
    length(idxs) >= 2 || return Int64(0)
    d0 = p.sample_deltas[first(idxs)]
    return maximum(p.sample_deltas[i] - d0 for i in idxs)
end

function (p::GPUResidencyProbeOp)(x)
    p.applies += 1
    y = p.op(x)
    _record_gpu_sample!(p)
    return y
end
(p::GPUResidencyProbeOp)(x, t::Number) = p(x)

function MPSKit.apply_into_scratch(p::GPUResidencyProbeOp, x, allocator)
    p.applies += 1
    y = MPSKit.apply_into_scratch(p.op, x, allocator)
    _record_gpu_sample!(p)
    return y
end
MPSKit._supports_scratch_output(::Type{<:GPUResidencyProbeOp{O}}) where {O} =
    MPSKit._supports_scratch_output(O)
MPSKit._operator_allocator(p::GPUResidencyProbeOp) = MPSKit._operator_allocator(p.op)
MPSKit.release!(p::GPUResidencyProbeOp) = MPSKit.release!(p.op)

function _build_tfim_infinite_gpu(L::Int, D::Int; T = ComplexF32, g = 1.5, seed = 2026)
    Random.seed!(seed + L)
    X = S_x(T, Trivial; spin = 1 // 2) * T(2)
    ZZ = S_z_S_z(T, Trivial; spin = 1 // 2) * T(4)
    P = space(X, 1)
    lattice = PeriodicArray(fill(P, L))
    H_cpu = InfiniteMPOHamiltonian(lattice, (i,) => T(-g) * X for i in 1:L) +
        InfiniteMPOHamiltonian(lattice, (i, i + 1) => -ZZ for i in 1:L)
    # Match Float32 precision for canonicalization (default tol=1e-12 stalls for minutes in ComplexF32)
    ψ_cpu = InfiniteMPS(randn, T, fill(P, L), fill(ℂ^D, L); tol = real(T)(1e-4), maxiter = 20)
    return adapt(CuVecCF32, ψ_cpu), adapt(CuVecCF32, H_cpu)
end

# Bound formula: Δpeak <= n_env * B_env + (n_res + n_work) * B_vec + c * B_temp + slack
function _gpu_residency_bound(;
        B_env::Int64, B_vec::Int64,
        n_env::Int, n_res::Int, n_work::Int, c::Int, B_temp::Int64 = B_vec,
        slack::Int64 = max(Int64(2 << 20), B_vec)
    )
    return Int64(n_env) * B_env + Int64(n_res + n_work) * B_vec + Int64(c) * B_temp + slack
end

@testset "CUDA Residency" begin
    CUDA.allowscalar(false)
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    D = 192
    krylovdim = 12
    pool_slots = 4
    sample_every = 3
    # Deterministic fast env solve (residency check, not ground-state convergence)
    env_alg = GMRES(; tol = 1.0f-3, krylovdim = 8, maxiter = 1)
    solve_alg_base = (; tol = 1.0f-6, krylovdim, maxiter = 1)
    spec_hs = HostStagedBasisSpec(; threshold = 0, pool_slots)

    # Build L=4 and L=16 GPU states once and share across testsets to keep CI fast
    _ts("building ψ4, H4 (D=$D)")
    ψ4, H4 = _build_tfim_infinite_gpu(4, D; seed = 2026)
    _ts("building ψ16, H16 (D=$D)")
    ψ16, H16 = _build_tfim_infinite_gpu(16, D; seed = 2026)
    _ts("states ready")

    @testset "Local AC eigsolve residency & L-independence (HostEnvStorage + HostStagedBasis)" begin
        _ts("START testset 1: Local AC eigsolve")
        deltas = Dict{Int, Int64}()
        b_env_totals = Dict{Int, Int64}()
        b_vecs = Dict{Int, Int64}()
        delta_ortho_4 = Int64(0)

        for (L, ψ, H) in ((4, ψ4, H4), (16, ψ16, H16))
            _ts("AC L=$L: building envs")
            MPSKit.reclaim_gpu_caches!()
            envs = environments(ψ, H, ψ, env_alg; storage = HostEnvStorage())
            compact_environments!(envs; force = true)
            _ts("AC L=$L: envs ready")
            @test envs.storage isa HostEnvStorage
            @test all(t -> TensorKit.storagetype(t) <: Vector, envs.GLs)
            @test all(t -> TensorKit.storagetype(t) <: Vector, envs.GRs)

            B_env = _residency_tensor_bytes(envs.GLs[1])
            B_env_total = _residency_env_total_bytes(envs)
            B_vec = _residency_tensor_bytes(ψ.AC[2])
            b_env_totals[L] = B_env_total
            b_vecs[L] = B_vec

            # Pass DefaultAllocator() explicitly to model `set_buffering!(false)` without
            # mutating LocalPreferences.toml (`Defaults.buffering` is a compile-time const).
            Hc = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; prepare = false, allocator = DefaultAllocator())
            x0 = copy(ψ.AC[2])
            alg_hs = Lanczos(; solve_alg_base..., basis = spec_hs)

            if L == 4
                # Warmup to exclude kernel/cuTENSOR compilation allocations
                _ts("AC L=4: warmup")
                eigsolve(Hc, x0, 1, :SR, Lanczos(; tol = 1.0f-6, krylovdim = 4, maxiter = 1, basis = spec_hs))
                MPSKit.reclaim_gpu_caches!()
                compact_environments!(envs; force = true)
                Hc = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; prepare = false, allocator = DefaultAllocator())
            end

            _ts("AC L=$L: probed eigsolve (HostStagedBasis)")
            base = _gpu_used_bytes()
            probe = GPUResidencyProbeOp(Hc, ext_cuda, base; sample_every)
            eigsolve(probe, x0, 1, :SR, alg_hs)
            _record_gpu_sample!(probe; force = true)
            deltas[L] = probe.peak_delta
            _ts("AC L=$L: probed done (applies=$(probe.applies), samples=$(probe.samples), sample_s=$(round(probe.sample_time_s; digits=2)))")

            bound = _gpu_residency_bound(;
                B_env, B_vec, n_env = 2, n_res = pool_slots, n_work = 3, c = 2
            )
            @info "GPU AC eigsolve (L=$L, D=$D, HostStagedBasis)" applies = probe.applies Δpeak = probe.peak_delta bound B_env B_vec B_env_total max_live_slots = probe.max_live_slots max_total_live = probe.max_total_live
            @test probe.applies >= krylovdim ÷ 2
            @test probe.max_live_slots <= 2
            @test probe.peak_delta <= bound
            if L == 16
                @test probe.peak_delta < B_env_total ÷ 2
            end

            if L == 4
                alg_ortho = Lanczos(; solve_alg_base..., basis = KrylovKit.OrthonormalBasisSpec())
                base_o = _gpu_used_bytes()
                probe_o = GPUResidencyProbeOp(Hc, ext_cuda, base_o; sample_every)
                eigsolve(probe_o, x0, 1, :SR, alg_ortho)
                _record_gpu_sample!(probe_o; force = true)
                delta_ortho_4 = probe_o.peak_delta
                @info "GPU AC eigsolve contrast (L=4, OrthonormalBasis)" applies = probe_o.applies Δpeak = probe_o.peak_delta vs_hs = deltas[4]
                @test probe_o.peak_delta >= deltas[4] + Int64(max(2, krylovdim - pool_slots - 2)) * B_vec
            end

            envs = nothing
            Hc = nothing
            MPSKit.reclaim_gpu_caches!()
        end

        @info "GPU AC eigsolve L-independence" Δ_L4 = deltas[4] Δ_L16 = deltas[16] total_L4 = b_env_totals[4] total_L16 = b_env_totals[16]
        @test abs(deltas[16] - deltas[4]) <= max(3 * b_vecs[16], Int64(2 << 20))
        @test deltas[16] < b_env_totals[16] ÷ 2
        @test delta_ortho_4 >= deltas[16] + Int64(max(2, krylovdim - pool_slots - 2)) * b_vecs[4]
    end

    @testset "Storage contrast: MemoryStorage vs HostEnvStorage environments (L = 16)" begin
        _ts("START testset 2: Storage contrast")
        L = 16
        ψ, H = ψ16, H16

        # Warm up both storage paths once (without calling reclaim_gpu_caches! afterwards)
        # so the one-time cuTENSOR plan/workspace cache is already resident in both baselines.
        function _warm_env(ψ, H, env_alg, storage)
            envs = environments(ψ, H, ψ, env_alg; storage)
            compact_environments!(envs; force = true)
            return nothing
        end
        _warm_env(ψ, H, env_alg, MemoryStorage())
        _warm_env(ψ, H, env_alg, HostEnvStorage())

        base_mem = _gpu_used_bytes()
        envs_mem = environments(ψ, H, ψ, env_alg; storage = MemoryStorage())
        compact_environments!(envs_mem; force = true)
        B_env_total = _residency_env_total_bytes(envs_mem)
        delta_mem = GC.@preserve envs_mem (_gpu_used_bytes() - base_mem)
        envs_mem = nothing

        base_host = _gpu_used_bytes()
        envs_host = environments(ψ, H, ψ, env_alg; storage = HostEnvStorage())
        compact_environments!(envs_host; force = true)
        delta_host = GC.@preserve envs_host (_gpu_used_bytes() - base_host)
        B_env = _residency_tensor_bytes(envs_host.GLs[1])
        @info "GPU envs storage contrast (L=16, D=$D)" delta_mem delta_host diff = (delta_mem - delta_host) B_env B_env_total
        @test delta_mem >= B_env_total ÷ 2
        @test delta_host <= 2 * B_env + Int64(2 << 20)
        @test delta_host < delta_mem ÷ 4
        envs_host = nothing
        MPSKit.reclaim_gpu_caches!()
    end

    _fast_tests || @testset "Infinite-env GMRES linsolve residency & M5 mid-build cache check" begin
        _ts("START testset 3: GMRES linsolve + M5")
        L = 16
        MPSKit.reclaim_gpu_caches!()
        ψ, H = ψ16, H16
        envs = environments(ψ, H, ψ, env_alg; storage = HostEnvStorage())
        compact_environments!(envs; force = true)

        alg_gm_req = GMRES(; solve_alg_base...)
        alg_gm_resolved = withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
            resolve_environment_solver(alg_gm_req, ψ, H, ψ; storage = HostEnvStorage())
        end
        @test alg_gm_resolved.basis isa HostStagedBasisSpec

        # Explicit pool_slots = 4, threshold = 0 for residency check (identity level GR1).
        # Use a random RHS and tight tol so GMRES populates > pool_slots + 2 Krylov vectors
        # without converging early, making the OrthonormalBasis contrast non-vacuous.
        gm_alg_base = (; tol = 1.0f-10, krylovdim, maxiter = 1)
        alg_gm_hs = GMRES(; gm_alg_base..., basis = spec_hs)
        T_op = regularize(TransferMatrix(ψ.AR, ψ.AR; allocator = DefaultAllocator()), l_RR(ψ), r_RR(ψ))
        b = adapt(CuVecCF32, randn(MersenneTwister(777), ComplexF32, space(envs.GRs[end][1])))
        x0 = zerovector(b)
        B_vec = _residency_tensor_bytes(b)
        B_env = _residency_tensor_bytes(envs.GLs[1])
        B_env_total = _residency_env_total_bytes(envs)

        # Warmup
        linsolve(T_op, b, x0, GMRES(; tol = 1.0f-10, krylovdim = 4, maxiter = 1, basis = spec_hs), 1, -1)

        base = _gpu_used_bytes()
        probe = GPUResidencyProbeOp(T_op, ext_cuda, base; sample_every)
        linsolve(probe, b, x0, alg_gm_hs, 1, -1)
        _record_gpu_sample!(probe; force = true)
        bound = _gpu_residency_bound(;
            B_env, B_vec, n_env = 2, n_res = pool_slots, n_work = 3, c = 2
        )
        @info "GPU GMRES linsolve (L=$L, D=$D, HostStagedBasis)" applies = probe.applies Δpeak = probe.peak_delta bound B_vec B_env_total max_live_slots = probe.max_live_slots plateau_drift = _max_plateau_drift(probe)
        @test probe.applies >= pool_slots + 3
        @test probe.max_live_slots <= 2
        @test probe.peak_delta <= bound
        @test probe.peak_delta < B_env_total ÷ 4
        @test _max_plateau_drift(probe) <= B_vec

        # Contrast: OrthonormalBasisSpec GMRES on L=4 (a random L=16 unit cell raises
        # subleading eigenvalues to the 16th power so GMRES converges in <=8 ops; L=4 with
        # krylovdim=20 forces a full Krylov subspace where OrthonormalBasis clearly exceeds
        # the 4-slot HostStagedBasis ring).
        # Warm `(T_c, b_c)` without calling `reclaim_gpu_caches!` so the one-time rank-2
        # cuTENSOR plan/workspace cache (12·B_vec) is already resident in both baselines.
        gm_c_alg_base = (; tol = 1.0f-10, krylovdim = 20, maxiter = 1)
        T_c = regularize(TransferMatrix(ψ4.AR, ψ4.AR; allocator = DefaultAllocator()), l_RR(ψ4), r_RR(ψ4))
        b_c = adapt(CuVecCF32, randn(MersenneTwister(777), ComplexF32, space(r_RR(ψ4))))
        x0_c = zerovector(b_c)
        B_vec_c = _residency_tensor_bytes(b_c)
        linsolve(T_c, b_c, x0_c, GMRES(; gm_c_alg_base..., basis = spec_hs), 1, -1)
        base_chs = _gpu_used_bytes()
        probe_chs = GPUResidencyProbeOp(T_c, ext_cuda, base_chs; sample_every)
        linsolve(probe_chs, b_c, x0_c, GMRES(; gm_c_alg_base..., basis = spec_hs), 1, -1)
        _record_gpu_sample!(probe_chs; force = true)
        base_o = _gpu_used_bytes()
        probe_o = GPUResidencyProbeOp(T_c, ext_cuda, base_o; sample_every)
        linsolve(probe_o, b_c, x0_c, GMRES(; gm_c_alg_base..., basis = KrylovKit.OrthonormalBasisSpec()), 1, -1)
        _record_gpu_sample!(probe_o; force = true)
        @info "GPU GMRES linsolve contrast (L=4, krylovdim=20, OrthonormalBasis vs HostStagedBasis)" applies_hs = probe_chs.applies applies_ortho = probe_o.applies Δ_hs = probe_chs.peak_delta Δ_ortho = probe_o.peak_delta plateau_drift_hs = _max_plateau_drift(probe_chs) B_vec_c
        @test _max_plateau_drift(probe_chs) <= B_vec_c
        @test probe_o.applies >= pool_slots + 8
        @test probe_o.peak_delta >= probe_chs.peak_delta + Int64(max(2, probe_o.applies - pool_slots - 6)) * B_vec_c

        # M5 mid-build check: left half's device cache should be cleared before right half runs
        compact_environments!(envs; force = true)
        @test _host_env_cache_stats(ext_cuda).live_slots == 0
        MPSKit.compute_leftenvs!(envs, ψ, H, ψ, env_alg; allocator = DefaultAllocator())
        stats_after_left = _host_env_cache_stats(ext_cuda)
        MPSKit.compute_rightenvs!(envs, ψ, H, ψ, env_alg; allocator = DefaultAllocator())
        stats_after_right = _host_env_cache_stats(ext_cuda)
        @info "GPU M5 mid-build cache stats" stats_after_left stats_after_right
        # After M5, finished half's cache is cleared so total live slots stay <= 2 (not 4)
        @test stats_after_left.live_slots <= 2
        @test stats_after_right.live_slots <= 2

        envs = nothing
        MPSKit.reclaim_gpu_caches!()
    end

    @testset "_with_krylov_context wrapper path (ScratchOutputOperator / M3 guard)" begin
        _ts("START testset 4: _with_krylov_context M3")
        L = 4
        MPSKit.reclaim_gpu_caches!()
        ψ, H = ψ4, H4
        envs = environments(ψ, H, ψ, env_alg; storage = HostEnvStorage())
        compact_environments!(envs; force = true)
        B_env = _residency_tensor_bytes(envs.GLs[1])

        # (a) AC eigsolve via _with_krylov_context with CUDABufferAllocator (catches M3)
        scratch_ac = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        try
            Hc = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; prepare = false, allocator = scratch_ac)
            x0 = copy(ψ.AC[2])
            B_vec_ac = _residency_tensor_bytes(x0)
            alg_lanczos_hs = Lanczos(; solve_alg_base..., basis = spec_hs)

            warmup_ac = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            try
                Hc_warm = MPSKit.AC_hamiltonian(2, ψ, H, ψ, envs; prepare = false, allocator = warmup_ac)
                _with_krylov_context(Hc_warm, x0, Lanczos(; tol = 1.0f-6, krylovdim = 4, maxiter = 1, basis = spec_hs); scratch = warmup_ac, graph_capture = false) do op, x
                    eigsolve(op, x, 1, :SR, Lanczos(; tol = 1.0f-6, krylovdim = 4, maxiter = 1, basis = spec_hs))
                end
            finally
                MPSKit._release_allocator!(warmup_ac)
            end

            base_ac = _gpu_used_bytes()
            probe_ac = GPUResidencyProbeOp(Hc, ext_cuda, base_ac; sample_every)
            _with_krylov_context(probe_ac, x0, alg_lanczos_hs; scratch = scratch_ac, graph_capture = false) do op, x
                eigsolve(op, x, 1, :SR, alg_lanczos_hs)
            end
            _record_gpu_sample!(probe_ac; force = true)
            bound_ac = _gpu_residency_bound(;
                B_env, B_vec = B_vec_ac, n_env = 2, n_res = pool_slots, n_work = 3, c = 2
            )
            @info "GPU _with_krylov_context AC Lanczos+HostStagedBasis (M3 check)" applies = probe_ac.applies Δpeak = probe_ac.peak_delta bound = bound_ac scratch_max = Int64(scratch_ac.max_offset) max_live_slots = probe_ac.max_live_slots
            @test probe_ac.applies >= krylovdim ÷ 2
            @test probe_ac.max_live_slots <= 2
            @test probe_ac.peak_delta <= bound_ac
            @test Int64(scratch_ac.max_offset) <= bound_ac
        finally
            MPSKit._release_allocator!(scratch_ac)
        end

        # (b) TransferMatrix GMRES via _with_krylov_context with CUDABufferAllocator (catches M3)
        scratch_tm = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
        try
            T_op = regularize(TransferMatrix(ψ.AR, ψ.AR; allocator = scratch_tm), l_RR(ψ), r_RR(ψ))
            b = adapt(CuVecCF32, copy(envs.GRs[end][1]))
            x0_tm = zerovector(b)
            B_vec_tm = _residency_tensor_bytes(b)
            alg_gm_hs = GMRES(; solve_alg_base..., basis = spec_hs)

            # Warm scratch_tm and rank-3 plan cache (mirroring warmup_ac in (a)).
            _with_krylov_context(T_op, (b, x0_tm), alg_gm_hs; scratch = scratch_tm, extra_scalars = (1, -1), graph_capture = false) do op, (b_k, x_k)
                linsolve(op, b_k, x_k, alg_gm_hs, 1, -1)
            end

            base_tm = _gpu_used_bytes()
            probe_tm = GPUResidencyProbeOp(T_op, ext_cuda, base_tm; sample_every)
            _with_krylov_context(probe_tm, (b, x0_tm), alg_gm_hs; scratch = scratch_tm, extra_scalars = (1, -1), graph_capture = false) do op, (b_k, x_k)
                linsolve(op, b_k, x_k, alg_gm_hs, 1, -1)
            end
            _record_gpu_sample!(probe_tm; force = true)
            bound_tm = _gpu_residency_bound(;
                B_env, B_vec = B_vec_tm, n_env = 2, n_res = pool_slots, n_work = 3, c = 2
            )
            @info "GPU _with_krylov_context TM GMRES+HostStagedBasis (M3 check)" applies = probe_tm.applies Δpeak = probe_tm.peak_delta bound = bound_tm scratch_max = Int64(scratch_tm.max_offset) max_live_slots = probe_tm.max_live_slots plateau_drift = _max_plateau_drift(probe_tm)
            @test probe_tm.applies >= krylovdim ÷ 2
            @test probe_tm.max_live_slots <= 2
            @test probe_tm.peak_delta <= bound_tm
            @test Int64(scratch_tm.max_offset) <= bound_tm
            @test _max_plateau_drift(probe_tm) <= B_vec_tm
        finally
            MPSKit._release_allocator!(scratch_tm)
        end

        envs = nothing
        MPSKit.reclaim_gpu_caches!()
    end

    _fast_tests || @testset "No retention over 3 environments(...) builds" begin
        _ts("START testset 5: 3-build retention")
        L = 16
        MPSKit.reclaim_gpu_caches!()
        ψ, H = ψ16, H16
        function _build_and_drop_gpu_env(ψ, H, env_alg)
            envs = environments(ψ, H, ψ, env_alg; storage = HostEnvStorage())
            compact_environments!(envs; force = true)
            return WeakRef(envs)
        end

        # Warmup build to stabilize caches and JIT
        wr_warm = _build_and_drop_gpu_env(ψ, H, env_alg)
        MPSKit.reclaim_gpu_caches!()
        base_bytes = _gpu_used_bytes()
        deltas = Int64[]
        wrs = WeakRef[]

        for iter in 1:3
            push!(wrs, _build_and_drop_gpu_env(ψ, H, env_alg))
            MPSKit.reclaim_gpu_caches!()
            push!(deltas, _gpu_used_bytes() - base_bytes)
        end
        warm_alive = !isnothing(wr_warm.value)
        iter_alive = [!isnothing(w.value) for w in wrs]
        @info "GPU 3-build retention" deltas = Tuple(deltas) warm_alive iter_alive
        _ts("DONE all GPU residency tests")
        @test deltas[end] <= Int64(2 * 1024 * 1024)
        # No monotonic creep across the 3 builds
        @test !(deltas[1] < deltas[2] < deltas[3] && (deltas[3] - deltas[1]) > Int64(256 * 1024))
    end
end
