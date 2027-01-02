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

if MPSKit.REFCOUNTED_MMAP
    onheap(storage, b) = !(
        inbuffer(b, storage.buffer) || any(buf -> inbuffer(b, buf), storage.earlier)
    )
    arena(storage, ts) = all(t -> all(b -> inbuffer(b, storage.buffer), _blocks(t)), ts)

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

    @testset "excitation Hamiltonian environments: $kind" for kind in (:finite, :infinite, :statmech)
        H, ψ, ϕ = quasiparticle_setup(kind)
        lenvs_mem = environments(ψ, H, ψ; storage = MemoryStorage())
        lenvs_disk = environments(ψ, H, ψ; storage = DiskStorage())
        compact_environments!(lenvs_disk)
        alg_env = QuasiparticleAnsatz().alg_environments
        E₀ = MPSKit.effective_excitation_renormalization_energy(H, ϕ, lenvs_mem, lenvs_mem)

        H_mem = MPSKit.EffectiveExcitationHamiltonian(H, lenvs_mem, lenvs_mem, E₀)
        H_disk = MPSKit.EffectiveExcitationHamiltonian(H, lenvs_disk, lenvs_disk, E₀)
        # the storage is that of the ground state environments, and never created for memory
        @test H_mem.storage isa MemoryStorage
        @test H_disk.storage isa DiskStorage
        @test MPSKit.EffectiveExcitationHamiltonian(
            H, lenvs_mem, lenvs_mem, E₀; storage = DiskStorage()
        ).storage isa DiskStorage

        y_mem = H_mem(ϕ, alg_env)
        y_disk = H_disk(ϕ, alg_env)
        @test norm(y_mem - y_disk) ≤ 1.0e-7 * norm(y_mem)
        @test H_mem.scratch.envs.storage isa MemoryStorage
        @test isnothing(H_mem.scratch.left)

        # all of the quasiparticle environments are in the arena, in storages of their own
        right = H_disk.scratch.envs
        left = H_disk.scratch.left
        @test right.storage isa DiskStorage
        @test left.storage isa DiskStorage
        @test right.storage !== left.storage !== lenvs_disk.storage
        @test arena(right.storage, right.rightBenvs)
        @test arena(left.storage, left.slots)
        # the ground state environments were not touched
        @test lenvs_disk.storage isa DiskStorage

        # repeated applications refresh in place: no growth, no new buffers, the same results
        buffers = (right.storage.buffer, left.storage.buffer)
        sizes = (length(right.storage.buffer), length(left.storage.buffer))
        dirs = Set(readdir(right.storage.dir))
        for _ in 1:20
            y = H_disk(ϕ, alg_env)
            @test norm(y - y_disk) ≤ 1.0e-10 * norm(y_disk)
        end
        @test H_disk.scratch.envs === right
        @test H_disk.scratch.left.storage === left.storage
        @test (right.storage.buffer, left.storage.buffer) == buffers
        @test (length(right.storage.buffer), length(left.storage.buffer)) == sizes
        @test arena(right.storage, right.rightBenvs) && arena(left.storage, left.slots)
        @test length(readdir(right.storage.dir)) ≤ length(dirs)
    end

    _fast_tests || @testset "excitations: DiskStorage equals MemoryStorage: $kind" for kind in (:finite, :infinite, :statmech)
        H, ψ, ϕ = quasiparticle_setup(kind)
        alg = QuasiparticleAnsatz(; tol = 1.0e-10)
        lenvs_mem = environments(ψ, H, ψ; storage = MemoryStorage())
        lenvs_disk = environments(ψ, H, ψ; storage = DiskStorage())
        if kind === :finite
            E_mem, = excitations(H, alg, ϕ, lenvs_mem)
            E_disk, = excitations(H, alg, ϕ, lenvs_disk)
            E_kw, = excitations(H, alg, ϕ, lenvs_mem; storage = DiskStorage())
        else
            p = kind === :statmech ? 0.3 : 0.7
            kw = kind === :infinite ? (; sector = SU2Irrep(1)) : (;)
            E_mem, = excitations(H, alg, p, ψ, lenvs_mem; kw...)
            E_disk, = excitations(H, alg, p, ψ, lenvs_disk; kw...)
            E_kw, = excitations(H, alg, p, ψ, lenvs_mem; storage = DiskStorage(), kw...)
        end
        @test E_disk[1] ≈ E_mem[1] atol = 1.0e-6
        @test E_kw[1] ≈ E_mem[1] atol = 1.0e-6
    end

    _fast_tests || @testset "excitations without ground state environments given, with storage" begin
        H, ψ, ϕ = quasiparticle_setup(:infinite)
        alg = QuasiparticleAnsatz(; tol = 1.0e-10)
        E_mem, = excitations(H, alg, 0.7, ψ; sector = SU2Irrep(1))
        E_disk, = excitations(H, alg, 0.7, ψ; sector = SU2Irrep(1), storage = DiskStorage())
        @test E_disk[1] ≈ E_mem[1] atol = 1.0e-6
    end

    @testset "full quasiparticle environments in DiskStorage give the same effective Hamiltonian" begin
        H, ψ, ϕ = quasiparticle_setup(:infinite)
        lenvs = environments(ψ, H, ψ; storage = DiskStorage())
        qp_mem = environments(ϕ, H; lenvs, renvs = lenvs, storage = MemoryStorage())
        qp_disk = environments(ϕ, H; lenvs, renvs = lenvs, storage = DiskStorage())
        @test qp_mem.storage isa MemoryStorage
        @test qp_disk.storage isa DiskStorage
        @test arena(qp_disk.storage, qp_disk.leftBenvs) && arena(qp_disk.storage, qp_disk.rightBenvs)
        @test norm(
            MPSKit.effective_excitation_hamiltonian(H, ϕ, qp_mem) -
                MPSKit.effective_excitation_hamiltonian(H, ϕ, qp_disk)
        ) ≤ 1.0e-10
    end

    _fast_tests || @testset "FiniteExcited builds its environments in the requested storage" begin
        Random.seed!(8642)
        L = 6
        H = transverse_field_ising(; g = 1.5, L)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)
        ψ, = find_groundstate(ψ₀, H, DMRG(; maxiter = 10, tol = 1.0e-10, verbosity = 0))
        init = MPSKit._perturbed_state(ψ)
        alg = FiniteExcited(; gsalg = DMRG(; maxiter = 20, tol = 1.0e-10, verbosity = 0))
        E_mem, = excitations(H, alg, ψ; init = copy(init))
        E_disk, = excitations(H, alg, ψ; init = copy(init), storage = DiskStorage())
        @test E_disk[1] ≈ E_mem[1] atol = 1.0e-6

        # the environments that are built, and handed to DMRG, are those of `storage`
        super_op = MPSKit.LinearCombination((H, MPSKit.ProjectionOperator(ψ)), (1.0, 10.0))
        envs = environments(init, super_op, init; storage = DiskStorage())
        @test MPSKit.environment_storage(envs) isa DiskStorage
    end

    @testset "FiniteEnvironments JordanMPOTensor DiskStorage sweep-1 direct alloc, NaN overwrite & scratch" begin
        L = 6
        Random.seed!(54321)
        H = transverse_field_ising(; g = 1.4, L)
        ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
        envs_disk = environments(ψ, H, ψ; storage = DiskStorage())
        envs_mem = environments(ψ, H, ψ; storage = MemoryStorage())

        # Scratch shells are lazily created and kept for reuse (B4), while backing buffers are
        # released on DiskStorage after recalculation when trimming is enabled (B2).
        @test isnothing(envs_disk.scratch.halves)
        retained_bytes(envs) = isnothing(envs.scratch.halves) ? 0 :
            sum(a -> a isa MPSKit.BufferAllocator ? length(a) : 0, envs.scratch.halves)
        withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do
            for i in 1:L
                @test MPSKit.leftenv(envs_disk, i, ψ) ≈ MPSKit.leftenv(envs_mem, i, ψ)
            end
            @test !isnothing(envs_disk.scratch.halves)
            @test retained_bytes(envs_disk) == 0
            @test all(
                a -> !(a isa MPSKit.BufferAllocator) || (length(a) == 0 && a.max_offset == 0),
                envs_disk.scratch.halves,
            )
            @test !isnothing(envs_mem.scratch.halves)
            for i in L:-1:1
                @test MPSKit.rightenv(envs_disk, i, ψ) ≈ MPSKit.rightenv(envs_mem, i, ψ)
            end
            @test !isnothing(envs_disk.scratch.halves)
            @test retained_bytes(envs_disk) == 0
            @test all(
                a -> !(a isa MPSKit.BufferAllocator) || (length(a) == 0 && a.max_offset == 0),
                envs_disk.scratch.halves,
            )
            @test !isnothing(envs_mem.scratch.halves)
        end
        # All blocks already live inside DiskStorage buffers before any compaction
        all_blocks = [b for v in (envs_disk.GLs, envs_disk.GRs) for t in v for b in _blocks(t)]
        @test !any(b -> onheap(envs_disk.storage, b), all_blocks)

        # In-place recomputation overwrites NaN cleanly and preserves tensor identity
        GLs_prev = copy(envs_disk.GLs)
        foreach(g -> foreach(b -> fill!(b.data, NaN), parent(g)), envs_disk.GLs[2:end])
        foreach(g -> foreach(b -> fill!(b.data, NaN), parent(g)), envs_disk.GRs[1:(end - 1)])
        ψ2 = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
        envs_mem2 = environments(ψ2, H, ψ2; storage = MemoryStorage())
        for i in 1:L
            g = MPSKit.leftenv(envs_disk, i, ψ2)
            @test all(b -> all(isfinite, b.data), parent(g))
            @test g ≈ MPSKit.leftenv(envs_mem2, i, ψ2)
        end
        @test all(i -> envs_disk.GLs[i] === GLs_prev[i], 2:L)
        for i in L:-1:1
            g = MPSKit.rightenv(envs_disk, i, ψ2)
            @test all(b -> all(isfinite, b.data), parent(g))
            @test g ≈ MPSKit.rightenv(envs_mem2, i, ψ2)
        end

        # Backwards-compatible 8-arg FiniteEnvironments constructor
        e8 = MPSKit.FiniteEnvironments(
            envs_mem.above, envs_mem.operator, envs_mem.ldependencies, envs_mem.rdependencies,
            envs_mem.GLs, envs_mem.GRs, envs_mem.halves, envs_mem.storage
        )
        @test e8.scratch isa MPSKit.EnvironmentScratch
        @test isnothing(e8.scratch.halves)
    end
end

@testset "G6p2: FiniteExcited release, poison! nothing sentinel & WindowMPS env ownership" begin
    Random.seed!(2027)
    L = 4
    H = transverse_field_ising(; g = 1.5, L)
    ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
    ψ, = find_groundstate(ψ₀, H, DMRG(; maxiter = 10, tol = 1.0e-8, verbosity = 0))

    # poison! sets dependencies to `nothing` without allocating and stays invalidated on repeat calls
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    @test all(isnothing, envs.ldependencies)
    @test all(isnothing, envs.rdependencies)
    @test !isnothing(MPSKit.leftenv(envs, L, ψ))
    @test !isnothing(MPSKit.rightenv(envs, 1, ψ))
    @test !isnothing(envs.ldependencies[2]) && !isnothing(envs.rdependencies[2])
    foreach(g -> foreach(b -> fill!(b.data, NaN), parent(g)), envs.GLs[3:end])
    foreach(g -> foreach(b -> fill!(b.data, NaN), parent(g)), envs.GRs[1:2])
    MPSKit.poison!(envs, 2)
    @test isnothing(envs.ldependencies[2]) && isnothing(envs.rdependencies[2])
    @test MPSKit.isreplaced_AL(ψ, 2, envs.ldependencies[2])
    @test MPSKit.isreplaced_AR(ψ, 2, envs.rdependencies[2])
    MPSKit.poison!(envs, 2) # idempotent
    @test isnothing(envs.ldependencies[2]) && isnothing(envs.rdependencies[2])
    envs_fresh = environments(ψ, H, ψ; storage = MemoryStorage())
    gL = MPSKit.leftenv(envs, L, ψ)
    gR = MPSKit.rightenv(envs, 1, ψ)
    @test all(b -> all(isfinite, b.data), parent(gL))
    @test all(b -> all(isfinite, b.data), parent(gR))
    @test gL ≈ MPSKit.leftenv(envs_fresh, L, ψ)
    @test gR ≈ MPSKit.rightenv(envs_fresh, 1, ψ)

    # FiniteExcited returns exact energies with num = 2 after releasing per-level envs
    ens, excis = excitations(
        H, FiniteExcited(; gsalg = DMRG(; maxiter = 10, tol = 1.0e-8, verbosity = 0)),
        ψ; num = 2, storage = MemoryStorage()
    )
    @test length(ens) == 2 && length(excis) == 2
    @test issorted(real.(ens))
    @test all(i -> isapprox(ens[i], expectation_value(excis[i], H); atol = 1.0e-8), 1:2)
    @test all(i -> abs(dot(ψ, excis[i])) < 1.0e-8, 1:2)
    @test abs(dot(excis[1], excis[2])) < 1.0e-8

    # WindowMPS environments: caller-owned lenvs/renvs are NOT released; default sentinels work
    H_inf = transverse_field_ising(; g = 1.5)
    ψ_inf = InfiniteMPS([ℂ^2], [ℂ^4])
    ψ_inf, lenvs = find_groundstate(ψ_inf, H_inf, VUMPS(; maxiter = 20, tol = 1.0e-8, verbosity = 0))
    w = WindowMPS(ψ_inf, 4)
    e_def = environments(w, H_inf, w; storage = MemoryStorage())
    e_caller = environments(w, H_inf, w; lenvs, renvs = lenvs, storage = MemoryStorage())
    @test !isempty(parent(lenvs.GLs)) && !isempty(parent(lenvs.GRs))
    @test MPSKit.leftenv(e_def, 3, w) ≈ MPSKit.leftenv(e_caller, 3, w)
    @test MPSKit.rightenv(e_def, 2, w) ≈ MPSKit.rightenv(e_caller, 2, w)
    H_w = WindowMPOHamiltonian(H_inf, 1:4)
    e_wham = environments(w, H_w, w; storage = MemoryStorage())
    @test isfinite(real(expectation_value(w, H_w, e_wham)))
end

