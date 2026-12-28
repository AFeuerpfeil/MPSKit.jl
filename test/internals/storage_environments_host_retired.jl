println("
----------------------------------------
|  Environments in DiskStorage          |
----------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: DiskStorage, MemoryStorage, compact_environments!, inbuffer, recalculate!
# KrylovKit is not a direct test dependency; reach the solver types through MPSKit
const GMRES = MPSKit.KrylovKit.GMRES
const CG = MPSKit.KrylovKit.CG
using TensorKit
using TensorKit: ℙ
using BlockTensorKit
using BlockTensorKit: nonzero_values
using TensorKitTensors.HubbardOperators: e_hopping, ud_num
using Random
using Serialization: serialize, deserialize

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

# environments that record the keywords they are queried with
struct RecordingEnvironments{E} <: MPSKit.AbstractMPSEnvironments
    envs::E
    queries::Vector{Any}
end
for f in (:leftenv, :rightenv)
    @eval function MPSKit.$f(
            e::RecordingEnvironments, site::Int, state; backend = nothing, allocator = nothing
        )
        push!(e.queries, (backend, allocator))
        return MPSKit.$f(e.envs, site, state)
    end
end

_blocks(t::TensorMap) = (t,)
_blocks(t::AbstractBlockTensorMap) = collect(nonzero_values(t))
mapped(envs, ts) = all(t -> all(b -> inbuffer(b, envs.storage.buffer), _blocks(t)), ts)
mapped(envs) = mapped(envs, envs.GLs) && mapped(envs, envs.GRs)
# the number of cached halves that depend on tensors which `ψ` has replaced since; this only reads
# the cache of `ψ`, such that nothing is gauged
function outdated_halves(envs, ψ)
    L = length(ψ)
    return sum((envs.halves.AC, envs.halves.AC2)) do h
        left = count(1:L) do k
            !isnothing(h.left[k]) && any(j -> ψ.ALs[j] !== envs.ldependencies[j], 1:(k - 1))
        end
        right = count(1:L) do k
            !isnothing(h.right[k]) && any(j -> ψ.ARs[j] !== envs.rdependencies[j], (k + 1):L)
        end
        return left + right
    end
end
function cached_halves(envs)
    (; AC, AC2) = envs.halves
    return sum(v -> count(!isnothing, v), (AC.left, AC.right, AC2.left, AC2.right))
end
# the effective Hamiltonians built from `envs` agree with those from fresh environments
function check_effective_hamiltonians(envs, ψ, H)
    fresh = environments(ψ, H, ψ; storage = MemoryStorage())
    for i in 1:length(ψ)
        AC = ψ.AC[i]
        @test MPSKit.AC_hamiltonian(i, ψ, H, ψ, envs) * AC ≈
            MPSKit.AC_hamiltonian(i, ψ, H, ψ, fresh) * AC
    end
    for i in 1:(length(ψ) - 1)
        AC2 = MPSKit.AC2(ψ, i)
        @test MPSKit.AC2_hamiltonian(i, ψ, H, ψ, envs) * AC2 ≈
            MPSKit.AC2_hamiltonian(i, ψ, H, ψ, fresh) * AC2
    end
    return nothing
end
# `expectation_value` and `variance` computed from explicitly constructed environments
function reference_values(ψ, H)
    E = expectation_value(ψ, H, environments(ψ, H, ψ; storage = MemoryStorage()))
    H² = (H - fill(E / length(H), length(H)))^2
    return E, real(expectation_value(ψ, H², environments(ψ, H², ψ; storage = MemoryStorage())))
end
# the same state, up to numerical noise
samestate(ψ, ϕ; atol = 1.0e-8) =
    isapprox(dot(ψ, ϕ), norm(ψ)^2; atol) && isapprox(norm(ψ), norm(ϕ); atol)

struct _HostEnvMockDevVec{T} <: DenseVector{T} end

@testset "HostEnvStorage (CPU)" begin
    using MPSKit: HostEnvStorage, EnvironmentStorage, isoverflowed, owned_storage

    # No collision with allocator's `MPSKit.HostStorage`
    @test MPSKit.HostStorage !== HostEnvStorage
    @test HostEnvStorage <: EnvironmentStorage

    # UnionAll `BlockTensorMap{TT}` / `SparseBlockTensorMap{TT}` type mapping (Fix 2)
    BT_u = BlockTensorKit.blocktensormaptype(ComplexSpace, 2, 1, _HostEnvMockDevVec{Float32})
    SBT_u = BlockTensorKit.sparseblocktensormaptype(ComplexSpace, 2, 1, _HostEnvMockDevVec{Float32})
    @test MPSKit._host_tensortype(BT_u) === BlockTensorKit.blocktensormaptype(ComplexSpace, 2, 1, Vector{Float32})
    @test MPSKit._host_tensortype(SBT_u) === BlockTensorKit.sparseblocktensormaptype(ComplexSpace, 2, 1, Vector{Float32})
    @test MPSKit._like_tensortype(BlockTensorKit.blocktensormaptype(ComplexSpace, 2, 1, Vector{Float32}), Vector{Float64}) ===
        BlockTensorKit.blocktensormaptype(ComplexSpace, 2, 1, Vector{Float32})

    # Constructors, delegation, deepcopy, serialization, and show
    s_mem = HostEnvStorage()
    @test s_mem isa HostEnvStorage{MemoryStorage}
    @test s_mem.backing isa MemoryStorage
    @test HostEnvStorage(; disk = false) isa HostEnvStorage{MemoryStorage}
    @test !isoverflowed(s_mem)
    @test owned_storage(s_mem) isa HostEnvStorage{MemoryStorage}
    @test occursin("HostEnvStorage(", sprint(show, s_mem))
    @test deepcopy(s_mem) isa HostEnvStorage{MemoryStorage}
    io_m = IOBuffer()
    serialize(io_m, s_mem)
    seekstart(io_m)
    @test deserialize(io_m) isa HostEnvStorage{MemoryStorage}

    disk_modes = MPSKit.REFCOUNTED_MMAP ? (false, true) : (false,)
    if MPSKit.REFCOUNTED_MMAP
        dir = mktempdir()
        s_disk = HostEnvStorage(; disk = true, dir, sizehint = 1024, threshold = 0, fallback = true)
        @test s_disk isa HostEnvStorage{DiskStorage}
        @test s_disk.backing.dir == dir
        @test s_disk.backing.fallback == true
        @test !isoverflowed(s_disk)
        s_owned = owned_storage(s_disk)
        @test s_owned isa HostEnvStorage{DiskStorage}
        @test s_owned.backing !== s_disk.backing
        s_dc = deepcopy(s_disk)
        @test s_dc isa HostEnvStorage{DiskStorage}
        @test s_dc.backing !== s_disk.backing
        io_d = IOBuffer()
        serialize(io_d, s_disk)
        seekstart(io_d)
        s_ser = deserialize(io_d)
        @test s_ser isa HostEnvStorage{DiskStorage}
        @test s_ser.backing.dir == dir
        @test occursin("HostEnvStorage(DiskStorage(", sprint(show, s_disk))
    end

    # `default_storage` remains opt-in (never returns `HostEnvStorage`)
    L_def = 4
    H_def = transverse_field_ising(; g = 1.5, L = L_def)
    ψ_def = FiniteMPS(rand, ComplexF64, L_def, ℂ^2, ℂ^4)
    @test !(MPSKit.default_storage(ψ_def, H_def, ψ_def) isa HostEnvStorage)

    @testset "FiniteEnvironments, DMRG2, TDVP, TDVP2, compact! (disk = $disk)" for disk in disk_modes
        L = 6
        H = transverse_field_ising(; g = 1.5, L)
        Random.seed!(4242)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
        st = HostEnvStorage(; disk)

        # FiniteEnvironments: zero PreparedHalves, Vector-backed slots, @inferred leftenv/rightenv
        envs_mem = environments(ψ₀, H, ψ₀; storage = MemoryStorage())
        envs_host = environments(ψ₀, H, ψ₀; storage = st)
        @test envs_host.storage isa HostEnvStorage
        @test isnothing(envs_host.halves)
        @test fieldtype(typeof(envs_host), :halves) === Nothing
        @test all(t -> TensorKit.storagetype(t) <: Vector, envs_host.GLs)
        @test all(t -> TensorKit.storagetype(t) <: Vector, envs_host.GRs)
        for i in 1:L
            gl = @inferred MPSKit.leftenv(envs_host, i, ψ₀)
            gr = @inferred MPSKit.rightenv(envs_host, i, ψ₀)
            @test gl ≈ MPSKit.leftenv(envs_mem, i, ψ₀)
            @test gr ≈ MPSKit.rightenv(envs_mem, i, ψ₀)
        end
        @test occursin("GL[1]:", sprint(show, MIME"text/plain"(), envs_host))

        compacted = compact_environments!(envs_host; force = true)
        @test compacted == disk
        if disk
            @test all(t -> all(b -> inbuffer(b, envs_host.storage.backing.buffer), _blocks(t)), envs_host.GLs)
            @test all(t -> all(b -> inbuffer(b, envs_host.storage.backing.buffer), _blocks(t)), envs_host.GRs)
        end

        # DMRG2 with bond growth
        alg_dmrg2 = DMRG2(; maxiter = 4, verbosity = 0, tol = 1.0e-10, trunc = truncrank(16))
        ψ_m, e_m, = find_groundstate(copy(ψ₀), H, alg_dmrg2, environments(ψ₀, H, ψ₀; storage = MemoryStorage()))
        ψ_h, e_h, = find_groundstate(copy(ψ₀), H, alg_dmrg2, environments(ψ₀, H, ψ₀; storage = HostEnvStorage(; disk)))
        @test e_h.storage isa HostEnvStorage
        @test isnothing(e_h.halves)
        @test expectation_value(ψ_h, H, e_h) ≈ expectation_value(ψ_m, H, e_m) atol = 1.0e-8
        @test samestate(ψ_m, ψ_h; atol = 1.0e-6)
        if disk
            @test all(t -> all(b -> inbuffer(b, e_h.storage.backing.buffer), _blocks(t)), e_h.GLs)
            @test all(t -> all(b -> inbuffer(b, e_h.storage.backing.buffer), _blocks(t)), e_h.GRs)
        end

        # TDVP & TDVP2 parity
        for (tname, talg) in ("TDVP" => TDVP(), "TDVP2" => TDVP2(; trunc = truncrank(14)))
            ψ_tm, e_tm = copy(ψ₀), environments(ψ₀, H, ψ₀; storage = MemoryStorage())
            ψ_th, e_th = copy(ψ₀), environments(ψ₀, H, ψ₀; storage = HostEnvStorage(; disk))
            for n in 0:2
                ψ_tm, e_tm = timestep(ψ_tm, H, 0.05 * n, 0.05, talg, e_tm)
                ψ_th, e_th = timestep(ψ_th, H, 0.05 * n, 0.05, talg, e_th)
            end
            @test e_th.storage isa HostEnvStorage
            @test isnothing(e_th.halves)
            @test samestate(ψ_tm, ψ_th; atol = 1.0e-8)
            @test expectation_value(ψ_th, H, e_th) ≈ expectation_value(ψ_tm, H, e_tm) atol = 1.0e-8
        end
    end

    _fast_tests || @testset "EffectiveExcitationHamiltonian parity (disk = $disk)" for disk in disk_modes
        Random.seed!(7777)
        L = 6
        H = transverse_field_ising(ComplexF64, Z2Irrep; g = 0.8, L)
        V = Z2Space(0 => 4, 1 => 4)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, Z2Space(0 => 1, 1 => 1), V)
        ψ, = find_groundstate(ψ₀, H, DMRG(; maxiter = 10, tol = 1.0e-10, verbosity = 0))
        ϕ = MPSKit.LeftGaugedQP(rand, ψ, ψ; sector = Z2Irrep(1))

        lenvs_mem = environments(ψ, H, ψ; storage = MemoryStorage())
        lenvs_host = environments(ψ, H, ψ; storage = HostEnvStorage(; disk))
        E₀ = MPSKit.effective_excitation_renormalization_energy(H, ϕ, lenvs_mem, lenvs_mem)
        alg_env = QuasiparticleAnsatz().alg_environments

        H_mem = MPSKit.EffectiveExcitationHamiltonian(H, lenvs_mem, lenvs_mem, E₀)
        H_host = MPSKit.EffectiveExcitationHamiltonian(H, lenvs_host, lenvs_host, E₀)
        @test H_host.storage isa HostEnvStorage

        y_mem = H_mem(ϕ, alg_env)
        y_host1 = H_host(ϕ, alg_env)
        y_host2 = H_host(ϕ, alg_env)
        @test norm(y_mem - y_host1) ≤ 1.0e-8 * norm(y_mem)
        @test norm(y_host2 - y_host1) ≤ 1.0e-10 * norm(y_host1)
        # HostEnvStorage streams GBL in O(1) (`left === nothing`, `free_gbl = true`) without
        # allocating L-site `left_qp_slots`, while keeping `rightBenvs` in HostEnvStorage.
        @test isnothing(H_host.scratch.left)
        @test H_host.scratch.envs.storage isa HostEnvStorage
        MPSKit.release!(H_host)
        @test isnothing(H_host.scratch.envs)
        @test isnothing(H_host.scratch.left)

        # Full excitations eigensolver parity
        E_mem, = excitations(H, QuasiparticleAnsatz(; tol = 1.0e-9), ϕ, lenvs_mem)
        E_host, = excitations(H, QuasiparticleAnsatz(; tol = 1.0e-9), ϕ, lenvs_host)
        @test E_host[1] ≈ E_mem[1] atol = 1.0e-6
    end

    @testset "InfiniteEnvironments parity & memory_environments preservation (disk = $disk)" for disk in disk_modes
        H_inf = repeat(transverse_field_ising(; g = 3.0), 2)
        ψ_inf = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^6, 2))
        e_m = environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())
        e_h = environments(ψ_inf, H_inf, ψ_inf; storage = HostEnvStorage(; disk))
        @test e_h.storage isa HostEnvStorage
        @test MPSKit.memory_environments(e_h) === e_h
        @test expectation_value(ψ_inf, H_inf, e_h) ≈ expectation_value(ψ_inf, H_inf, e_m) atol = 1.0e-8
        @test variance(ψ_inf, H_inf, e_h) ≈ variance(ψ_inf, H_inf, e_m) atol = 1.0e-7

        O_inf = force_planar(classical_ising())
        ψ_mpo = InfiniteMPS([ℙ^2], [ℙ^6])
        em_o = environments(ψ_mpo, O_inf, ψ_mpo; storage = MemoryStorage())
        eh_o = environments(ψ_mpo, O_inf, ψ_mpo; storage = HostEnvStorage(; disk))
        @test eh_o.storage isa HostEnvStorage
        @test leading_eigenvalue(ψ_mpo, O_inf, eh_o) ≈ leading_eigenvalue(ψ_mpo, O_inf, em_o) atol = 1.0e-8
    end
end

if MPSKit.REFCOUNTED_MMAP
    function quasiparticle_setup(kind)
        Random.seed!(97531)
        if kind === :finite
            L = 8
            H = transverse_field_ising(ComplexF64, Z2Irrep; g = 0.8, L)
            V = Z2Space(0 => 6, 1 => 6)
            ψ₀ = FiniteMPS(rand, ComplexF64, L, Z2Space(0 => 1, 1 => 1), V)
            ψ, = find_groundstate(ψ₀, H, DMRG(; maxiter = 20, tol = 1.0e-10, verbosity = 0))
            return H, ψ, MPSKit.LeftGaugedQP(rand, ψ, ψ; sector = Z2Irrep(1))
        elseif kind === :infinite
            H = repeat(heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1), 2)
            V = Rep[SU₂](0 => 4, 1 => 4, 2 => 2)
            ψ₀ = InfiniteMPS(fill(Rep[SU₂](1 => 1), 2), fill(V, 2))
            ψ, = find_groundstate(ψ₀, H, VUMPS(; maxiter = 30, tol = 1.0e-10, verbosity = 0))
            return H, ψ, MPSKit.LeftGaugedQP(rand, ψ, ψ; sector = SU2Irrep(1), momentum = 0.7)
        else
            H = classical_ising(; β = 0.4)
            ψ₀ = InfiniteMPS([ℂ^2], [ℂ^8])
            ψ, = leading_boundary(ψ₀, H, VUMPS(; maxiter = 300, tol = 1.0e-12, verbosity = 0))
            return H, ψ, MPSKit.LeftGaugedQP(rand, ψ, ψ; momentum = 0.3)
        end
    end


    _fast_tests || @testset "release_retired clears retired buffer across algorithm families" begin
        using MPSKit: HostEnvStorage, release_retired!

        _retired_empty(s::DiskStorage) = isnothing(s.retired) && isempty(s.earlier)
        _retired_empty(s::HostEnvStorage{DiskStorage}) = _retired_empty(s.backing)

        # Helper to confirm `release_retired = false` genuinely populates `retired` while
        # producing bit-identical (`==`) slot tensors to the `release_retired = true` path.
        function _check_retired_false_parity(envs_after, slots_fn)
            dir = mktempdir()
            st_ref = DiskStorage(; dir, sizehint = 1024)
            # Build a fresh DiskStorage-backed clone of the post-step tensors and compact twice:
            # first into a buffer, then forced with `release_retired = false` so `retired` is set.
            orig_slots = slots_fn(envs_after)
            clone_vecs = [copy(t) for v in orig_slots for t in v]
            # Put copies in `st_ref`, force compaction #1 (allocates buffer), then #2 (`release_retired = false`).
            for i in eachindex(clone_vecs)
                clone_vecs[i] = MPSKit.instorage(st_ref, clone_vecs[i])
            end
            slots_ref = [(clone_vecs, i) for i in eachindex(clone_vecs)]
            MPSKit.compact!(st_ref, slots_ref; force = true, release_retired = false)
            MPSKit.compact!(st_ref, slots_ref; force = true, release_retired = false)
            @test !isnothing(st_ref.retired)
            idx = 1
            for v in orig_slots, t in v
                @test t == clone_vecs[idx]
                idx += 1
            end
            MPSKit.compact!(st_ref, slots_ref; force = true, release_retired = true)
            @test _retired_empty(st_ref)
            return nothing
        end

        @testset "DMRG2 (DiskStorage & HostEnvStorage{DiskStorage})" begin
            L = 6
            H = transverse_field_ising(; g = 1.5, L)
            Random.seed!(5101)
            ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^2)
            alg = DMRG2(; maxiter = 3, verbosity = 0, tol = 1.0e-10, trunc = truncrank(12))

            dir = mktempdir()
            envs_d = environments(ψ₀, H, ψ₀; storage = DiskStorage(; dir, sizehint = 1024))
            ψ_d, envs_d, = find_groundstate(copy(ψ₀), H, alg, envs_d)
            @test _retired_empty(envs_d.storage)
            @test mapped(envs_d)
            _check_retired_false_parity(envs_d, e -> (e.GLs, e.GRs))

            envs_h = environments(ψ₀, H, ψ₀; storage = HostEnvStorage(; disk = true, dir, sizehint = 1024))
            ψ_h, envs_h, = find_groundstate(copy(ψ₀), H, alg, envs_h)
            @test _retired_empty(envs_h.storage)
            @test expectation_value(ψ_h, H, envs_h) == expectation_value(ψ_d, H, envs_d)
        end

        @testset "IDMRG / IDMRG2" begin
            L = 2
            H = repeat(heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1), L)
            Vp = SU2Space(0 => 2, 1 => 2)
            Random.seed!(5102)
            ψ₀ = InfiniteMPS(fill(SU2Space(1 => 1), L), fill(Vp, L))
            for (name, alg) in [
                    "IDMRG" => IDMRG(; verbosity = 0, maxiter = 2, miniter = 2, tol = 1.0e-14),
                    "IDMRG2" => IDMRG2(; verbosity = 0, maxiter = 2, miniter = 2, tol = 1.0e-14, trunc = truncrank(24)),
                ]
                dir = mktempdir()
                envs = environments(ψ₀, H, ψ₀; storage = DiskStorage(; dir, sizehint = 1024))
                it = MPSKit.IterativeSolver(
                    alg,
                    MPSKit.IDMRGState(
                        copy(ψ₀), H, envs, 0, 1.0, zeros(L), 0.0, MPSKit.NoTimerOutput(),
                        MPSKit.default_allocator(ψ₀, MPSKit.SerialScheduler()),
                    ),
                )
                for _ in 1:2
                    iterate(it, it.state)
                    @test _retired_empty(it.state.envs.storage)
                    @test mapped(it.state.envs)
                end
                _check_retired_false_parity(it.state.envs, e -> (e.GLs, e.GRs))
            end
        end

        @testset "TDVP2" begin
            L = 6
            H = transverse_field_ising(; g = 1.0, L)
            Random.seed!(5103)
            ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^2)
            alg = TDVP2(; trunc = truncrank(12))
            dir = mktempdir()
            envs = environments(ψ₀, H, ψ₀; storage = DiskStorage(; dir, sizehint = 1024))
            ψ = copy(ψ₀)
            for n in 0:1
                ψ, envs = timestep(ψ, H, 0.05 * n, 0.05, alg, envs)
                @test _retired_empty(envs.storage)
                @test mapped(envs)
            end
            _check_retired_false_parity(envs, e -> (e.GLs, e.GRs))
        end

        @testset "changebonds! ($name)" for (name, alg) in [
                "OptimalExpand" => OptimalExpand(; trunc = truncrank(2)),
                "SketchedExpand" => SketchedExpand(; trunc = truncrank(2)),
            ]
            L = 6
            H = transverse_field_ising(; g = 1.5, L)
            Random.seed!(5104)
            ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
            dir = mktempdir()
            envs = environments(ψ₀, H, ψ₀; storage = DiskStorage(; dir, sizehint = 1024))
            Random.seed!(5105)
            ψ₁, envs = changebonds!(copy(ψ₀), H, alg, envs)
            @test _retired_empty(envs.storage)
            @test mapped(envs)
            _check_retired_false_parity(envs, e -> (e.GLs, e.GRs))
            # Match against a DiskStorage run where compaction happens without releasing retired
            # (compare state tensors directly against an identical MemoryStorage run).
            Random.seed!(5105)
            ψ_m, = changebonds!(copy(ψ₀), H, alg, environments(ψ₀, H, ψ₀; storage = MemoryStorage()))
            @test samestate(ψ₁, ψ_m; atol = 1.0e-12)
        end

        @testset "QP environments & EffectiveExcitationHamiltonian" begin
            # FiniteQP (`qp_envs.jl`)
            Hf, ψf, ϕf = quasiparticle_setup(:finite)
            dir = mktempdir()
            lenvs_f = environments(ψf, Hf, ψf; storage = DiskStorage(; dir, sizehint = 1024))
            qpf = environments(ϕf, Hf; lenvs = lenvs_f, storage = DiskStorage(; dir, sizehint = 1024))
            @test _retired_empty(qpf.storage)
            _check_retired_false_parity(qpf, e -> (e.leftBenvs, e.rightBenvs))

            # InfiniteQP MPOHamiltonian (`qp_envs.jl` + `right_qp_environments`)
            Hi, ψi, ϕi = quasiparticle_setup(:infinite)
            lenvs_i = environments(ψi, Hi, ψi; storage = DiskStorage(; dir, sizehint = 1024))
            qpi = environments(ϕi, Hi; lenvs = lenvs_i, storage = DiskStorage(; dir, sizehint = 1024))
            @test _retired_empty(qpi.storage)
            _check_retired_false_parity(qpi, e -> (e.leftBenvs, e.rightBenvs))

            rqpi = MPSKit.right_qp_environments(
                ϕi, Hi; lenvs = lenvs_i, renvs = lenvs_i,
                storage = DiskStorage(; dir, sizehint = 1024),
            )
            @test _retired_empty(rqpi.storage)
            _check_retired_false_parity(rqpi, e -> (e.rightBenvs,))

            # InfiniteQP MPO / statmech (`qp_envs.jl`)
            Os, ψs, ϕs = quasiparticle_setup(:statmech)
            lenvs_s = environments(ψs, Os, ψs; storage = DiskStorage(; dir, sizehint = 1024))
            qps = environments(ϕs, Os; lenvs = lenvs_s, renvs = lenvs_s, storage = DiskStorage(; dir, sizehint = 1024))
            @test _retired_empty(qps.storage)
            _check_retired_false_parity(qps, e -> (e.leftBenvs, e.rightBenvs))

            # EffectiveExcitationHamiltonian (`quasiparticleexcitation.jl`)
            E₀ = MPSKit.effective_excitation_renormalization_energy(Hi, ϕi, lenvs_i, lenvs_i)
            alg_env = QuasiparticleAnsatz().alg_environments
            Heff = MPSKit.EffectiveExcitationHamiltonian(Hi, lenvs_i, lenvs_i, E₀)
            y1 = Heff(ϕi, alg_env)
            y2 = Heff(ϕi, alg_env)
            @test norm(y1 - y2) ≤ 1.0e-10 * norm(y1)
            @test _retired_empty(Heff.scratch.envs.storage)
            @test _retired_empty(Heff.scratch.left.storage)
            _check_retired_false_parity(Heff.scratch.envs, e -> (e.rightBenvs,))
            _check_retired_false_parity(Heff.scratch.left, l -> (l.slots,))

            # release!(::ExcitationScratch) with HostEnvStorage{DiskStorage}
            lenvs_h = environments(ψf, Hf, ψf; storage = HostEnvStorage(; disk = true, dir, sizehint = 1024))
            Ef = MPSKit.effective_excitation_renormalization_energy(Hf, ϕf, lenvs_h, lenvs_h)
            Heff_h = MPSKit.EffectiveExcitationHamiltonian(Hf, lenvs_h, lenvs_h, Ef)
            Heff_h(ϕf, alg_env)
            saved_envs = Heff_h.scratch.envs
            @test saved_envs.storage isa HostEnvStorage{DiskStorage}
            MPSKit.release!(Heff_h)
            @test _retired_empty(saved_envs.storage)
        end
    end
end
