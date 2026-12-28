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
    @testset "finite environments: $name" for (name, alg) in [
            "DMRG" => DMRG(; maxiter = 4, verbosity = 0, tol = 1.0e-10),
            "DMRG2" => DMRG2(; maxiter = 4, verbosity = 0, tol = 1.0e-10, trunc = truncrank(24)),
        ]
        L = 8
        H = transverse_field_ising(; g = 1.5, L)
        Random.seed!(1234)
        D = alg isa DMRG2 ? 2 : 12
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^D)

        ψ_mem, envs_mem, = find_groundstate(ψ₀, H, alg, environments(ψ₀, H, ψ₀; storage = MemoryStorage()))
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ_disk, envs_disk, = find_groundstate(ψ₀, H, alg, envs₀)

        @test envs_disk.storage isa DiskStorage
        # only `MemoryStorage` caches the prepared halves
        @test !isnothing(envs_mem.halves)
        @test isnothing(envs_disk.halves)
        @test fieldtype(typeof(envs_disk), :halves) === Nothing
        @test expectation_value(ψ_disk, H, envs_disk) ≈ expectation_value(ψ_mem, H, envs_mem) atol = 1.0e-8
        @test samestate(ψ_mem, ψ_disk; atol = 1.0e-6)
        # environments queried after in-place updates agree with freshly computed ones
        fresh = environments(ψ_disk, H, ψ_disk; storage = MemoryStorage())
        for i in 1:L
            @test MPSKit.leftenv(envs_disk, i, ψ_disk) ≈ MPSKit.leftenv(fresh, i, ψ_disk)
            @test MPSKit.rightenv(envs_disk, i, ψ_disk) ≈ MPSKit.rightenv(fresh, i, ψ_disk)
        end
        compact_environments!(envs_disk; force = true)
        @test mapped(envs_disk, envs_disk.GLs)
        @test mapped(envs_disk, envs_disk.GRs)
        @test expectation_value(ψ_disk, H, envs_disk) ≈ expectation_value(ψ_mem, H, envs_mem) atol = 1.0e-8
    end

    @testset "finite MPO environments are updated in place: $T" for T in (ComplexF64, Float64)
        # plain `TensorMap` MPO tensors, such that the transfer is computed into the existing tensor
        L = 6
        Random.seed!(4321)
        Vs = [ℂ^1; fill(ℂ^3, L - 1); ℂ^1]
        O = FiniteMPO([rand(T, Vs[i] ⊗ ℂ^2 ← ℂ^2 ⊗ Vs[i + 1]) for i in 1:L])
        ψ = FiniteMPS(rand, T, L, ℂ^2, ℂ^5)
        envs_mem = environments(ψ, O, ψ; storage = MemoryStorage())
        envs_disk = environments(ψ, O, ψ; storage = DiskStorage())
        for round in 1:3
            # replace the tensors of the state, such that every environment has to be recomputed
            ψ = FiniteMPS(rand, T, L, ℂ^2, ℂ^5)
            GLs = copy(envs_disk.GLs)
            for i in 1:L
                @test MPSKit.leftenv(envs_disk, i, ψ) ≈ MPSKit.leftenv(envs_mem, i, ψ)
            end
            for i in L:-1:1
                @test MPSKit.rightenv(envs_disk, i, ψ) ≈ MPSKit.rightenv(envs_mem, i, ψ)
            end
            # `MemoryStorage` rebinds the entries, `DiskStorage` keeps the tensors it has
            round > 1 && @test all(i -> envs_disk.GLs[i] === GLs[i], 2:L)
            round > 1 && @test any(i -> envs_mem.GLs[i] !== GLs[i], 2:L)
        end
    end

    @testset "in-place environment updates ignore stale data and follow bond growth: $T" for T in (ComplexF64, Float64)
        L = 6
        Random.seed!(1234)
        Vs = [ℂ^1; fill(ℂ^3, L - 1); ℂ^1]
        O = FiniteMPO([rand(T, Vs[i] ⊗ ℂ^2 ← ℂ^2 ⊗ Vs[i + 1]) for i in 1:L])
        ψ = FiniteMPS(rand, T, L, ℂ^2, ℂ^3)
        envs = environments(ψ, O, ψ; storage = DiskStorage())
        for i in 1:L
            MPSKit.leftenv(envs, i, ψ)
        end
        # recomputation must not depend on what the destinations contain, also when they are invalid
        foreach(g -> fill!(g, NaN), envs.GLs[2:end])
        foreach(g -> fill!(g, NaN), envs.GRs[1:(end - 1)])
        for D in (6, 2)
            ψ = FiniteMPS(rand, T, L, ℂ^2, ℂ^D)
            envs_mem = environments(ψ, O, ψ; storage = MemoryStorage())
            for i in 1:L
                @test MPSKit.leftenv(envs, i, ψ) ≈ MPSKit.leftenv(envs_mem, i, ψ)
            end
            for i in L:-1:1
                @test MPSKit.rightenv(envs, i, ψ) ≈ MPSKit.rightenv(envs_mem, i, ψ)
            end
        end
    end

    @testset "infinite environments: sequential = $sequential" for sequential in (false, true)
        H = repeat(transverse_field_ising(; g = 3.0), 3)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 3), fill(ℂ^12, 3))
        alg = VUMPS(; verbosity = 0, tol = 1.0e-9, sequential, disk_environments = true)
        ψ_mem, envs_mem, = find_groundstate(ψ₀, H, alg, environments(ψ₀, H, ψ₀; storage = MemoryStorage()))
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ_disk, envs_disk, = find_groundstate(ψ₀, H, alg, envs₀)
        @test envs_disk.storage isa DiskStorage
        @test sum(expectation_value(ψ_disk, H, envs_disk)) ≈
            sum(expectation_value(ψ_mem, H, envs_mem)) atol = 1.0e-8
        compact_environments!(envs_disk; force = true)
        @test mapped(envs_disk, envs_disk.GLs)
        @test mapped(envs_disk, envs_disk.GRs)
        # updates are written into the mapped tensors
        recalculate!(envs_disk, ψ_disk, H, ψ_disk; tol = 1.0e-10)
        @test mapped(envs_disk, envs_disk.GLs)
        @test mapped(envs_disk, envs_disk.GRs)
    end

    @testset "algorithms that use all sites at once leave DiskStorage: $name" for (name, mk) in [
            "VUMPS" => (; kw...) -> VUMPS(; verbosity = 0, tol = 1.0e-9, kw...),
            "VUMPS, parallel = false" => (; kw...) -> VUMPS(; verbosity = 0, tol = 1.0e-9, parallel = false, kw...),
            "GradientGrassmann" => (; kw...) -> GradientGrassmann(; verbosity = 0, tol = 1.0e-8, kw...),
        ]
        # the test workers may be single-threaded, which selects the serial scheduler
        old_scheduler = MPSKit.Defaults.scheduler[]
        MPSKit.Defaults.set_scheduler!(:dynamic)
        L = 2
        H = repeat(transverse_field_ising(; g = 3.0), L)
        ψ₀ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^8, L))
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ_mem, envs_mem, = find_groundstate(ψ₀, H, mk(), environments(ψ₀, H, ψ₀; storage = MemoryStorage()))
        E_mem = sum(expectation_value(ψ_mem, H, envs_mem))

        ψ, envs, = find_groundstate(ψ₀, H, mk(), envs₀)
        @test envs.storage isa MemoryStorage
        @test sum(expectation_value(ψ, H, envs)) ≈ E_mem atol = 1.0e-7
        # the environments that were passed in were not converted in place
        @test envs₀.storage isa DiskStorage
        @test envs₀ !== envs

        # opt in
        ψ, envs, = find_groundstate(ψ₀, H, mk(; disk_environments = true), envs₀)
        @test envs.storage isa DiskStorage
        @test sum(expectation_value(ψ, H, envs)) ≈ E_mem atol = 1.0e-7

        # the same environments in memory are used as they are
        envs_m = environments(ψ₀, H, ψ₀; storage = MemoryStorage())
        @test MPSKit.memory_environments(envs_m) === envs_m
        # the conversion preserves the contents
        envs_c = MPSKit.memory_environments(envs₀)
        @test envs_c.storage isa MemoryStorage
        @test all(i -> envs_c.GLs[i] == envs₀.GLs[i] && envs_c.GRs[i] == envs₀.GRs[i], 1:L)
        @test !any(i -> envs_c.GLs[i] === envs₀.GLs[i], 1:L)
        MPSKit.Defaults.set_scheduler!(old_scheduler)
    end

    @testset "sequential VUMPS and the serial Grassmann scheduler keep DiskStorage" begin
        H = repeat(transverse_field_ising(; g = 3.0), 2)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^8, 2))
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        old = MPSKit.Defaults.scheduler[]
        try
            # Even under a dynamic scheduler, sequential VUMPS (and any stagnation hand-off)
            # must preserve DiskStorage without pulling environments into MemoryStorage.
            MPSKit.Defaults.set_scheduler!(:dynamic)
            _, envs, = find_groundstate(ψ₀, H, VUMPS(; verbosity = 0, sequential = true), envs₀)
            @test envs.storage isa DiskStorage

            MPSKit.Defaults.set_scheduler!(:serial)
            _, envs, = find_groundstate(ψ₀, H, GradientGrassmann(; verbosity = 0), envs₀)
            @test envs.storage isa DiskStorage
            MPSKit.Defaults.set_scheduler!(:dynamic)
            _, envs, = find_groundstate(ψ₀, H, GradientGrassmann(; verbosity = 0), envs₀)
            @test envs.storage isa MemoryStorage
        finally
            MPSKit.Defaults.set_scheduler!(old)
        end
    end

    @testset "VUMPS stagnation L-BFGS hand-off preserves DiskStorage without RSS spike" begin
        function _rss_bytes()
            Sys.islinux() || return 0
            for line in eachline("/proc/self/status")
                startswith(line, "VmRSS:") && return parse(Int, split(line)[2]) * 1024
            end
            return 0
        end

        old = MPSKit.Defaults.scheduler[]
        try
            MPSKit.Defaults.set_scheduler!(:dynamic)
            H = repeat(transverse_field_ising(; g = 1.0), 2)
            ψ₀ = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^12, 2))
            stag = MPSKit.VUMPSStagnation(;
                window = 1, factor = 0.1, min_iter = 1,
                enable_sequential = false, enable_lbfgs = true, lbfgs_m = 4,
            )

            # Force stagnation hand-off with DiskStorage under DynamicScheduler
            envs_d = environments(ψ₀, H, ψ₀; storage = DiskStorage())
            env_bytes = sum(MPSKit._tensor_storage_bytes, envs_d.GLs) +
                sum(MPSKit._tensor_storage_bytes, envs_d.GRs)
            GC.gc()
            rss_before = _rss_bytes()
            ψ_d, envs_out, info_d = find_groundstate(
                copy(ψ₀), H,
                VUMPS(; verbosity = 0, tol = 1.0e-12, maxiter = 10, sequential = true, stagnation = stag),
                envs_d,
            )
            rss_after = _rss_bytes()
            @test haskey(info_d, :stagnated) && info_d.stagnated === true
            @test info_d.stagnation_stage === :lbfgs
            @test envs_out === envs_d
            @test envs_out.storage isa DiskStorage
            @test envs_d.storage isa DiskStorage
            @test isfinite(real(expectation_value(ψ_d, H, envs_out)))
            if Sys.islinux()
                # Allow generous headroom for L-BFGS tangents and JIT overhead while catching full-env duplication.
                lbfgs_budget = MPSKit.vumps_lbfgs_memory_bytes(ψ₀; m = 4)
                @test (rss_after - rss_before) < max(env_bytes, lbfgs_budget) + 256 * 1024^2
            end

            # Also verify non-sequential VUMPS with explicit disk_environments = true keeps DiskStorage on hand-off
            envs_d2 = environments(ψ₀, H, ψ₀; storage = DiskStorage())
            _, envs_out2, info_d2 = find_groundstate(
                copy(ψ₀), H,
                VUMPS(; verbosity = 0, tol = 1.0e-12, maxiter = 10, disk_environments = true, stagnation = stag),
                envs_d2,
            )
            @test haskey(info_d2, :stagnated) && info_d2.stagnated === true
            @test info_d2.stagnation_stage === :lbfgs
            @test envs_out2 === envs_d2
            @test envs_out2.storage isa DiskStorage

            # Also verify HostEnvStorage{DiskStorage} is preserved on stagnation hand-off
            envs_h = environments(ψ₀, H, ψ₀; storage = MPSKit.HostEnvStorage(; disk = true))
            _, envs_outh, info_h = find_groundstate(
                copy(ψ₀), H,
                VUMPS(; verbosity = 0, tol = 1.0e-12, maxiter = 10, stagnation = stag),
                envs_h,
            )
            @test haskey(info_h, :stagnated) && info_h.stagnated === true
            @test info_h.stagnation_stage === :lbfgs
            @test envs_outh === envs_h
            @test envs_outh.storage isa MPSKit.HostEnvStorage{DiskStorage}
        finally
            MPSKit.Defaults.set_scheduler!(old)
        end
    end

    @testset "IDMRG keeps DiskStorage environments in the buffer: $name, unit cell $L" for name in ("IDMRG", "IDMRG2"), L in (2, 3)
        mkalg(n) = name == "IDMRG" ? IDMRG(; verbosity = 0, maxiter = n, miniter = n, tol = 1.0e-14) :
            IDMRG2(; verbosity = 0, maxiter = n, miniter = n, tol = 1.0e-14, trunc = truncrank(24))
        H = repeat(heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1), L)
        Vp = SU2Space(0 => 2, 1 => 2)
        ψ₀ = InfiniteMPS(fill(SU2Space(1 => 1), L), fill(Vp, L))
        ψm, em, = find_groundstate(ψ₀, H, mkalg(3), environments(ψ₀, H, ψ₀; storage = MemoryStorage()))
        ψd, ed, = find_groundstate(ψ₀, H, mkalg(3), environments(ψ₀, H, ψ₀; storage = DiskStorage()))
        @test ed.storage isa DiskStorage
        @test mapped(ed)
        @test expectation_value(ψd, H, ed) ≈ expectation_value(ψm, H, em) atol = 1.0e-10
        name == "IDMRG2" && @test any(i -> dim(left_virtualspace(ψd, i)) > dim(Vp), 1:L) # bond growth

        # the environments right after every iteration, before the final recalculation
        envs = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        it = MPSKit.IterativeSolver(mkalg(3), MPSKit.IDMRGState(
            copy(ψ₀), H, envs, 0, 1.0, zeros(L), 0.0, MPSKit.NoTimerOutput(),
            MPSKit.default_allocator(ψ₀, MPSKit.SerialScheduler())
        ))
        for _ in 1:3
            iterate(it, it.state)
            @test mapped(it.state.envs)
            @test !MPSKit.isoverflowed(it.state.envs.storage)
        end
    end

    @testset "the move to MemoryStorage is announced at verbosity 2 only" begin
        H = transverse_field_ising(; g = 3.0)
        ψ₀ = InfiniteMPS(ℂ^2, ℂ^6)
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        @test_logs (:info, r"DiskStorage") match_mode = :any find_groundstate(
            ψ₀, H, VUMPS(; verbosity = 2, maxiter = 2), envs₀
        )
        @test_logs find_groundstate(ψ₀, H, VUMPS(; verbosity = 0, maxiter = 2), envs₀)
    end

    @testset "Multiline VUMPS leaves DiskStorage" begin
        O = convert(MultilineMPO, classical_ising())
        ψ₀ = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
        envs₀ = environments(ψ₀, O, ψ₀; storage = DiskStorage())
        _, envs, = leading_boundary(ψ₀, O, VUMPS(; verbosity = 0, maxiter = 5), envs₀)
        @test all(e -> e.storage isa MemoryStorage, parent(envs))
        @test all(e -> e.storage isa DiskStorage, parent(envs₀))
        _, envs, = leading_boundary(
            ψ₀, O, VUMPS(; verbosity = 0, maxiter = 5, disk_environments = true), envs₀
        )
        @test all(e -> e.storage isa DiskStorage, parent(envs))
    end

    @testset "memory_environments of collections" begin
        H = transverse_field_ising(; g = 3.0)
        ψ = InfiniteMPS(ℂ^2, ℂ^4)
        multiple = MPSKit.MultipleEnvironments([
            environments(ψ, H, ψ; storage = DiskStorage()), environments(ψ, H, ψ; storage = MemoryStorage()),
        ])
        converted = MPSKit.memory_environments(multiple)
        @test all(e -> e.storage isa MemoryStorage, converted.envs)
        @test multiple.envs[1].storage isa DiskStorage
        mem = MPSKit.MultipleEnvironments([environments(ψ, H, ψ; storage = MemoryStorage())])
        @test MPSKit.memory_environments(mem) === mem
    end

    @testset "infinite MPO environments" begin
        O = force_planar(classical_ising())
        ψ₀ = InfiniteMPS([ℙ^2], [ℙ^10])
        alg = VUMPS(; verbosity = 0, disk_environments = true)
        ψ_mem, envs_mem, = leading_boundary(ψ₀, O, alg)
        ψ_disk, envs_disk, = leading_boundary(
            ψ₀, O, alg, environments(ψ₀, O, ψ₀; storage = DiskStorage())
        )
        @test expectation_value(ψ_disk, O, envs_disk) ≈ expectation_value(ψ_mem, O, envs_mem) atol = 1.0e-8
    end

    @testset "time evolution: $name" for (name, alg) in
        ["TDVP" => TDVP(), "TDVP2" => TDVP2(; trunc = truncrank(16))]
        L = 6
        H = transverse_field_ising(; g = 1.5, L)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)
        ψ_mem = ψ_disk = ψ₀
        envs_mem = environments(ψ₀, H, ψ₀; storage = MemoryStorage())
        envs_disk = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        @test isnothing(envs_disk.halves)
        for n in 0:2
            ψ_mem, envs_mem = timestep(ψ_mem, H, 0.05 * n, 0.05, alg, envs_mem)
            ψ_disk, envs_disk = timestep(ψ_disk, H, 0.05 * n, 0.05, alg, envs_disk)
            @test mapped(envs_disk)
        end
        @test samestate(ψ_mem, ψ_disk)
        @test expectation_value(ψ_disk, H, envs_disk) ≈ expectation_value(ψ_mem, H, envs_mem) atol = 1.0e-8
    end

    @testset "effective Hamiltonians without prepared halves: $name" for (name, O) in [
            "MPOHamiltonian" => transverse_field_ising(; g = 1.5, L = 6),
            "MPO" => FiniteMPO(transverse_field_ising(; g = 1.5, L = 6)),
        ]
        L = 6
        ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
        envs_mem = environments(ψ, O, ψ; storage = MemoryStorage())
        envs_disk = environments(ψ, O, ψ; storage = DiskStorage())
        @test isnothing(envs_disk.halves)
        for i in 1:L
            AC = ψ.AC[i]
            @test MPSKit.AC_hamiltonian(i, ψ, O, ψ, envs_disk) * AC ≈
                MPSKit.AC_hamiltonian(i, ψ, O, ψ, envs_mem) * AC
            # where `AL[i]` is unitary the error is pure round-off, so compare absolutely
            @test MPSKit.calc_galerkin(i, ψ, O, ψ, envs_disk; prepare = true) ≈
                MPSKit.calc_galerkin(i, ψ, O, ψ, envs_mem; prepare = true) atol = 1.0e-10
            compact_environments!(envs_disk)
        end
        for i in 1:(L - 1)
            AC2 = MPSKit.AC2(ψ, i)
            @test MPSKit.AC2_hamiltonian(i, ψ, O, ψ, envs_disk) * AC2 ≈
                MPSKit.AC2_hamiltonian(i, ψ, O, ψ, envs_mem) * AC2
            compact_environments!(envs_disk)
        end
    end

    @testset "linear_solve: $name" for (name, alg) in [
            "DMRGSolve" => DMRGSolve(;
                solver = GMRES(; tol = 1.0e-12), tol = 1.0e-10, maxiter = 3, verbosity = 0
            ),
            "DMRGSolve2" => DMRGSolve2(;
                solver = GMRES(; tol = 1.0e-12), trunc = truncrank(16), tol = 1.0e-10,
                maxiter = 3, verbosity = 0
            ),
            "LeastSquares" => DMRGSolve(;
                formulation = LeastSquares(), solver = CG(; tol = 1.0e-12, maxiter = 500),
                tol = 1.0e-10, maxiter = 3, verbosity = 0
            ),
        ]
        L = 6
        H = transverse_field_ising(; g = 1.5, L)
        b = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
        x₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)
        a₀, a₁ = 2.0 + 2.0im, -1

        x_mem, = linear_solve(x₀, H, b, alg, environments(x₀, H, x₀; storage = MemoryStorage()); a₀, a₁)
        envs₀ = environments(x₀, H, x₀; storage = DiskStorage())
        x_disk, envs_disk, = linear_solve(x₀, H, b, alg, envs₀; a₀, a₁)
        @test envs_disk === envs₀
        @test mapped(envs_disk)
        @test samestate(x_mem, x_disk)
    end

    @testset "approximate: $name, $kind" for (name, alg) in [
                "DMRG" => DMRG(; maxiter = 3, verbosity = 0),
                "DMRG2" => DMRG2(; maxiter = 3, verbosity = 0, trunc = truncrank(8)),
            ], kind in (:operator, :overlap)
        L = 6
        ϕ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
        args = kind === :operator ? (transverse_field_ising(; g = 1.5, L), ϕ) : (ϕ,)
        toapprox = kind === :operator ? args : ϕ

        ψ_mem, = approximate(ψ₀, toapprox, alg, environments(ψ₀, args...; storage = MemoryStorage()))
        envs₀ = environments(ψ₀, args...; storage = DiskStorage())
        ψ_disk, envs_disk, = approximate(ψ₀, toapprox, alg, envs₀)
        @test envs_disk === envs₀
        @test mapped(envs_disk)
        @test samestate(ψ_mem, ψ_disk)
    end

    @testset "environments of a LinearCombination" begin
        L = 6
        H₁ = transverse_field_ising(; g = 1.5, L)
        H₂ = transverse_field_ising(; g = 0.5, L)
        H = MPSKit.LinearCombination((H₁, H₂), (1.0, 0.5))
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)
        alg = DMRG(; maxiter = 2, verbosity = 0)
        envs₀ = MPSKit.LazyLincoCache(
            H, map(O -> environments(ψ₀, O, ψ₀; storage = DiskStorage()), (H₁, H₂))
        )
        _, envs, = find_groundstate(ψ₀, H, alg, envs₀)
        @test all(mapped, envs.envs)
    end

    @testset "other finite sweeps compact: $name" for (name, sweep) in [
            "OptimalExpand" => (ψ, H, envs) ->
                changebonds(ψ, H, OptimalExpand(; trunc = truncrank(2)), envs),
            "SketchedExpand" => (ψ, H, envs) ->
                changebonds(ψ, H, SketchedExpand(; trunc = truncrank(2)), envs),
            "GradientGrassmann" => (ψ, H, envs) -> MPSKit.GrassmannMPS.fg(ψ, H, envs),
        ]
        L = 6
        H = transverse_field_ising(; g = 1.5, L)
        ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
        envs = environments(ψ, H, ψ; storage = DiskStorage())
        sweep(ψ, H, envs)
        @test mapped(envs)
    end

    @testset "linear_solve context storage: $name" for name in [
            "FiniteEnvironments", "LeastSquares", "LazyLincoCache", "MultipleEnvironments",
        ]
        L = 6
        H₁ = transverse_field_ising(; g = 1.5, L)
        H₂ = transverse_field_ising(; g = 0.5, L)
        A = name == "LazyLincoCache" ? MPSKit.LinearCombination((H₁, H₂), (1.0, 0.5)) :
            name == "MultipleEnvironments" ? LazySum([H₁, H₂]) : H₁
        x = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
        b = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
        openvs = environments(x, A, x; storage = DiskStorage())
        formulation = name == "LeastSquares" ? LeastSquares() : Galerkin()
        ctx = MPSKit.linear_solve_environments(formulation, x, A, b, openvs)
        others = name == "LeastSquares" ? (ctx.rhsenvs, ctx.sqenvs, ctx.abenvs) : (ctx.rhsenvs,)
        @test all(e -> e.storage isa DiskStorage, others)
        # each environments object gets its own buffer
        name == "LeastSquares" && @test allunique([openvs.storage; [e.storage for e in others]])
    end

    @testset "promotion to complex keeps the storage: $kind" for kind in (:finite, :infinite)
        H = kind === :finite ? transverse_field_ising(; g = 1.5, L = 6) :
            transverse_field_ising(; g = 1.5)
        ψ = kind === :finite ? FiniteMPS(rand, Float64, 6, ℂ^2, ℂ^8) :
            InfiniteMPS(rand, Float64, [ℂ^2], [ℂ^8])
        envs = environments(ψ, H, ψ; storage = DiskStorage())
        ψ′, envs′ = MPSKit._timestep_copy(ψ, H, (envs,), true)
        @test scalartype(ψ′) <: Complex
        @test envs′.storage isa DiskStorage
        @test envs′.storage !== envs.storage
        if kind === :finite
            _, envs″ = timestep(ψ, H, 0.0, 0.05, TDVP(), envs)
            @test envs″.storage isa DiskStorage
            @test mapped(envs″)
        end
    end

    @testset "infinite changebonds keeps the storage: $name, unit cell $L" for (name, alg) in [
                "OptimalExpand" => OptimalExpand(; trunc = truncrank(2)),
                "SvdCut" => SvdCut(; trunc = truncrank(3)),
                "RandExpand" => RandExpand(; trunc = truncrank(2)),
                "SketchedExpand" => SketchedExpand(; trunc = truncrank(2)),
                "VUMPSSvdCut" => VUMPSSvdCut(; trunc = truncrank(6)),
            ], L in (1, 2)
        H = repeat(transverse_field_ising(; g = 1.5), L)
        ψ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^4, L))
        envs = environments(ψ, H, ψ; storage = DiskStorage())
        ψ′, envs′ = changebonds(ψ, H, alg, envs)
        @test envs′.storage isa DiskStorage
        @test mapped(envs′)
        @test sum(expectation_value(ψ′, H, envs′)) ≈ sum(expectation_value(ψ′, H)) atol = 1.0e-6
    end

    @testset "Multiline changebonds keeps the storage: $name" for (name, alg) in [
            "OptimalExpand" => OptimalExpand(; trunc = truncrank(2)),
            "SvdCut" => SvdCut(; trunc = truncrank(3)),
            "RandExpand" => RandExpand(; trunc = truncrank(2)),
        ]
        O = convert(MultilineMPO, classical_ising())
        ψ = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
        envs = environments(ψ, O, ψ; storage = DiskStorage())
        _, envs′ = changebonds(ψ, O, alg, envs)
        @test all(e -> e.storage isa DiskStorage, parent(envs′))
    end

    # whether the data of `b` lies outside of all buffers of `storage`
    onheap(storage, b) = !(
        inbuffer(b, storage.buffer) || any(buf -> inbuffer(b, buf), storage.earlier)
    )

    @testset "DiskStorage grows on demand instead of overflowing to the heap" begin
        storage = DiskStorage(; sizehint = 0)
        V = ℂ^64
        TT = TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}
        ts = TT[]
        for k in 1:12
            t = MPSKit.allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
            fill!(t, Float64(k))
            push!(ts, t)
        end
        @test MPSKit.isoverflowed(storage)
        @test !any(t -> onheap(storage, t), ts)
        # the tensors of earlier buffers stay valid when later ones are mapped
        for _ in 1:3
            t = MPSKit.allocate_tensor(storage, TT, V ← V)
            fill!(t, -1.0)
            push!(ts, t)
        end
        GC.gc()
        @test all(k -> all(==(Float64(k)), ts[k].data), 1:12)
        # a tensor larger than the buffer and the minimal growth
        big = MPSKit.allocate_tensor(storage, TT, ℂ^1024 ← ℂ^1024)
        fill!(big, 2.0)
        @test !onheap(storage, big)
        @test all(==(2.0), big.data)
        @test all(k -> all(==(Float64(k)), ts[k].data), 1:12)
    end

    @testset "finite environments never live on the heap before a compaction" begin
        L = 8
        H = transverse_field_ising(; g = 1.5, L)
        ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)
        envs = environments(ψ, H, ψ; storage = DiskStorage())
        # build all environments of the first sweep, without any compaction
        MPSKit.rightenv(envs, 1, ψ)
        MPSKit.leftenv(envs, L, ψ)
        tensors = [
            b for v in (envs.GLs, envs.GRs) for i in eachindex(v) if isassigned(v, i)
                for b in _blocks(v[i])
        ]
        @test !isempty(tensors)
        @test !any(b -> onheap(envs.storage, b), tensors)
        @test MPSKit.isoverflowed(envs.storage)
        # the heap check does detect heap data
        @test onheap(envs.storage, TensorMap{Float64}(undef, ℂ^64 ← ℂ^64))
        MPSKit.compact_environments!(envs)
        @test mapped(envs)
        @test !MPSKit.isoverflowed(envs.storage)
    end

    @testset "serialization of DiskStorage environments" begin
        H = transverse_field_ising(; g = 1.5)
        ψ = InfiniteMPS(ℂ^2, ℂ^8)
        sizehint = 2^24
        envs = environments(ψ, H, ψ; storage = DiskStorage(; sizehint))
        @test length(envs.storage.buffer) ≥ sizehint
        io = IOBuffer()
        serialize(io, envs)
        # the buffer is not written out
        @test position(io) < sizehint
        envs′ = deserialize(seekstart(io))
        @test envs′.storage isa DiskStorage
        @test envs′.storage.dir == envs.storage.dir
        @test envs′.GLs[1] ≈ envs.GLs[1]
        @test envs′.GRs[1] ≈ envs.GRs[1]
        recalculate!(envs′, ψ, H, ψ)
        @test mapped(envs′)
        @test expectation_value(ψ, H, envs′) ≈ expectation_value(ψ, H, envs)
    end

    @testset "quasiparticle environments" begin
        H = transverse_field_ising(; g = 4.0)
        ψ = InfiniteMPS(ℂ^2, ℂ^8)
        ψ, envs, = find_groundstate(ψ, H, VUMPS(; verbosity = 0, tol = 1.0e-10, disk_environments = true))
        ϕ = LeftGaugedQP(rand, ψ; momentum = 0.3)

        qp_mem = environments(ϕ, H, ϕ; lenvs = envs, storage = MemoryStorage())
        qp_disk = environments(ϕ, H, ϕ; lenvs = envs, storage = DiskStorage())
        for i in 1:length(ϕ)
            @test qp_disk.leftBenvs[i] ≈ qp_mem.leftBenvs[i]
            @test qp_disk.rightBenvs[i] ≈ qp_mem.rightBenvs[i]
        end
        @test mapped(qp_disk, qp_disk.leftBenvs)
        @test mapped(qp_disk, qp_disk.rightBenvs)

        # the effective Hamiltonian generates the left environments on the fly
        H3 = repeat(H, 3)
        ψ3, envs3, = find_groundstate(
            InfiniteMPS(fill(ℂ^2, 3), fill(ℂ^8, 3)), H3, VUMPS(; verbosity = 0, disk_environments = true)
        )
        ϕ3 = LeftGaugedQP(rand, ψ3; momentum = 0.7)
        E = MPSKit.effective_excitation_renormalization_energy(H3, ϕ3, envs3, envs3)
        Heff = MPSKit.EffectiveExcitationHamiltonian(H3, envs3, envs3, E)
        ref = MPSKit.effective_excitation_hamiltonian(
            H3, ϕ3, environments(ϕ3, H3; lenvs = envs3, storage = MemoryStorage()), E
        )
        for scheduler in (MPSKit.SerialScheduler(), MPSKit.DynamicScheduler())
            @test norm(Heff(ϕ3; scheduler) - ref) < 1.0e-10 * norm(ref)
        end

        L = 8
        Hf = transverse_field_ising(; g = 4.0, L)
        ψf, = find_groundstate(FiniteMPS(L, ℂ^2, ℂ^8), Hf, DMRG(; verbosity = 0))
        ϕf = LeftGaugedQP(rand, ψf)
        qpf_mem = environments(ϕf, Hf; storage = MemoryStorage())
        qpf_disk = environments(ϕf, Hf; storage = DiskStorage())
        for i in 1:L
            @test qpf_disk.leftBenvs[i] ≈ qpf_mem.leftBenvs[i]
            @test qpf_disk.rightBenvs[i] ≈ qpf_mem.rightBenvs[i]
        end
        @test mapped(qpf_disk, qpf_disk.leftBenvs)
    end
end

@testset "serialization leaves out the scratch space" begin
    H = transverse_field_ising(; g = 1.5)
    ψ = InfiniteMPS(ℂ^2, ℂ^8)
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    MPSKit.half_allocators!(envs.scratch, ψ)
    io = IOBuffer()
    serialize(io, envs)
    envs′ = deserialize(seekstart(io))
    @test isnothing(envs′.scratch.halves)
    @test envs′.GLs[1] ≈ envs.GLs[1]
    recalculate!(envs′, ψ, H, ψ)
    @test expectation_value(ψ, H, envs′) ≈ expectation_value(ψ, H, envs)
end

@testset "dense MPO effective Hamiltonians pass on backend and allocator: $f" for (f, site) in [
        (MPSKit.C_hamiltonian, 2), (MPSKit.AC_hamiltonian, 2), (MPSKit.AC2_hamiltonian, 2),
    ]
    L = 4
    O = FiniteMPO(transverse_field_ising(; g = 1.5, L))
    ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
    envs = RecordingEnvironments(environments(ψ, O, ψ; storage = MemoryStorage()), [])
    backend = MPSKit.DefaultBackend()
    allocator = MPSKit.BufferAllocator()
    f(site, ψ, O, ψ, envs; prepare = false, backend, allocator)
    @test length(envs.queries) == 2
    @test all(q -> q[1] === backend && q[2] === allocator, envs.queries)
end

@testset "buffered products with a ManualAllocator" begin
    ψ = InfiniteMPS(fill(ℂ^2, 3), fill(ℂ^12, 3))
    x = rand(ComplexF64, ℂ^12 ← ℂ^12)
    T = MPSKit.TransferMatrix(ψ.AL, ψ.AL)
    Tm = MPSKit.TransferMatrix(ψ.AL, ψ.AL; allocator = MPSKit.ManualAllocator())
    @test Tm(x) ≈ T(x)
end

@testset "SketchedExpand on InfiniteMPS: unit cell $L, style $style" for L in (1, 2), style in (:two_site, :three_s)
    H = repeat(transverse_field_ising(; g = 1.5), L)
    ψ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^4, L))
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    E = sum(expectation_value(ψ, H, envs))
    ψ′, envs′ = changebonds(ψ, H, SketchedExpand(; trunc = truncrank(2)), envs; style)
    @test dim(left_virtualspace(ψ′, 1)) > 4
    # the environments of the caller are left alone
    @test sum(expectation_value(ψ, H, envs)) ≈ E
end

@testset "finite sweeps release outdated halves: $name" for (name, alg) in [
        "DMRG" => DMRG(; maxiter = 2, verbosity = 0),
        "DMRG with OptimalExpand" => DMRG(;
            maxiter = 2, verbosity = 0, alg_expand = OptimalExpand(; trunc = truncrank(2)),
            trunc = truncrank(8)
        ),
        "DMRG3S" => DMRG(;
            maxiter = 2, verbosity = 0, alg_gauge = DMRG3S(0.1, ExponentialDecay(0.7)),
            trunc = truncrank(8)
        ),
        "DMRG2" => DMRG2(; maxiter = 2, verbosity = 0, trunc = truncrank(8)),
        "TDVP" => TDVP(),
        "TDVP2" => TDVP2(; trunc = truncrank(8)),
        "BUG" => BUG(),
        "truncating BUG" => BUG(; trunc = truncrank(4)),
    ]
    L = 8
    H = transverse_field_ising(; g = 1.5, L)
    ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    if alg isa Union{DMRG, DMRG2}
        ψ, envs, = find_groundstate(ψ, H, alg, envs)
    else
        for n in 0:1
            ψ, envs = timestep(ψ, H, 0.05 * n, 0.05, alg, envs)
        end
    end
    @test outdated_halves(envs, ψ) == 0
    # the halves of the last half-sweep are kept
    @test cached_halves(envs) >= L
    check_effective_hamiltonians(envs, ψ, H)
end

@testset "finite sweeps release outdated halves of a LazySum" begin
    L = 6
    H = LazySum([transverse_field_ising(; g = 1.5, L), transverse_field_ising(; g = 0.5, L)])
    ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
    ψ, envs, = find_groundstate(ψ, H, DMRG(; maxiter = 2, verbosity = 0), environments(ψ, H, ψ; storage = MemoryStorage()))
    @test all(e -> outdated_halves(e, ψ) == 0, envs.envs)
    @test all(e -> cached_halves(e) >= L, envs.envs)
end

# SU(2)-symmetric Hubbard chain at half filling, and a random state for it
function hubbard_chain(L)
    hop = e_hopping(Float64, U1Irrep, SU2Irrep)
    nud = ud_num(Float64, U1Irrep, SU2Irrep)
    P = space(nud, 1)
    H = FiniteMPOHamiltonian(
        fill(P, L),
        ((i, i + 1) => -hop for i in 1:(L - 1))...,
        ((i, i + 2) => -0.3 * hop for i in 1:(L - 2))...,
        ((i,) => 4 * nud for i in 1:L)...
    )
    S = FermionParity ⊠ U1Irrep ⊠ SU2Irrep
    V = Vect[S]((S(isodd(n), n, s) => 2 for n in 0:L for s in (0, 1 // 2, 1))...)
    right = Vect[S](S(0, L, 0) => 1)
    ψ = FiniteMPS(rand, ComplexF64, fill(P, L), V; right, normalize = false)
    return ψ, H
end

function finite_expval_case(name)
    L = 6
    if name == "real"
        H = transverse_field_ising(Float64; g = 1.5, L)
        return FiniteMPS(rand, Float64, L, ℂ^2, ℂ^6; normalize = false), H
    elseif name == "complex, non-hermitian"
        H = (1.0 + 0.5im) * transverse_field_ising(; g = 1.5, L)
        return FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6; normalize = false), H
    elseif name == "SU(2)"
        H = long_range_heisenberg(; L)
        V = Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1)
        ψ = FiniteMPS(rand, ComplexF64, fill(Rep[SU₂](1 // 2 => 1), L), V; normalize = false)
        return ψ, H
    else
        return hubbard_chain(4)
    end
end

@testset "expectation_value and variance without environments: $name" for name in
    ["real", "complex, non-hermitian", "SU(2)", "fermionic SU(2)"]
    Random.seed!(1234)
    ψ, H = finite_expval_case(name)
    @test !(norm(ψ) ≈ 1)
    E, V = reference_values(copy(ψ), H)
    # start from either gauge center
    for site in (1, length(ψ))
        ϕ = copy(ψ)
        ϕ.AC[site]
        @test expectation_value(ϕ, H) ≈ E
        @test variance(ϕ, H) ≈ V
        @test variance(ϕ, H, environments(ϕ, H, ϕ; storage = MemoryStorage())) ≈ V
    end
    for allocator in (MPSKit.DefaultAllocator(), MPSKit.BufferAllocator())
        @test expectation_value(copy(ψ), H; allocator) ≈ E
        @test variance(copy(ψ), H; allocator) ≈ V
    end
end

@testset "expectation_value and variance of sums without environments" begin
    L = 6
    H₁ = transverse_field_ising(; g = 1.5, L)
    H₂ = transverse_field_ising(; g = 0.5, L)
    ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6; normalize = false)
    for H in (
            MPSKit.LinearCombination((H₁, H₂), (1.0, 0.5im)),
            MPSKit.LinearCombination((H₁, FiniteMPO(H₂)), (1.0, 0.5)),
            LazySum([H₁, H₂]),
        )
        ϕ = copy(ψ)
        @test expectation_value(copy(ψ), H) ≈ expectation_value(ϕ, H, environments(ϕ, H; storage = MemoryStorage()))
    end
    H = LazySum([H₁, H₂])
    @test variance(copy(ψ), H) ≈ last(reference_values(copy(ψ), sum(H)))
end

# TDVP, TDVP2 and the quasiparticle ansatz keep the environments they use and build in the arena
if MPSKit.REFCOUNTED_MMAP
    arena(storage, ts) = all(t -> all(b -> inbuffer(b, storage.buffer), _blocks(t)), ts)

    @testset "TDVP keeps its environments in the arena: $name" for (name, alg, kind) in [
            ("TDVP finite", TDVP(), :finite), ("TDVP2 finite", TDVP2(; trunc = truncrank(16)), :finite),
            ("TDVP infinite", TDVP(), :infinite),
        ]
        Random.seed!(2468)
        if kind === :finite
            L = 6
            H = heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1, L)
            V = Rep[SU₂](0 => 4, 1 => 4, 2 => 2)
            ψ₀ = FiniteMPS(rand, ComplexF64, L, Rep[SU₂](1 => 1), V)
        else
            H = transverse_field_ising(ComplexF64, Z2Irrep; g = 1.2)
            ψ₀ = InfiniteMPS([Z2Space(0 => 1, 1 => 1)], [Z2Space(0 => 6, 1 => 6)])
        end
        envs_mem = environments(ψ₀, H, ψ₀; storage = MemoryStorage())
        envs_disk = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ_mem, ψ_disk = copy(ψ₀), copy(ψ₀)
        for step in 1:3
            ψ_mem, envs_mem = timestep(ψ_mem, H, 0.0, 0.05, alg, envs_mem)
            ψ_disk, envs_disk = timestep(ψ_disk, H, 0.0, 0.05, alg, envs_disk)
            @test envs_disk.storage isa DiskStorage
            @test envs_mem.storage isa MemoryStorage
            # also the very first step ends with everything in the arena
            @test mapped(envs_disk)
            @test samestate(ψ_mem, ψ_disk; atol = 1.0e-8)
        end
        @test real(expectation_value(ψ_disk, H, envs_disk)) ≈
            real(expectation_value(ψ_mem, H, envs_mem)) atol = 1.0e-8
        # the buffer is not replaced once it has the right size
        buffer = envs_disk.storage.buffer
        ψ_disk, envs_disk = timestep(ψ_disk, H, 0.0, 0.05, alg, envs_disk)
        @test envs_disk.storage.buffer === buffer
    end

    @testset "TDVP2 bond growth keeps the arena" begin
        Random.seed!(1357)
        L = 6
        H = transverse_field_ising(; g = 1.0, L)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^2)
        alg = TDVP2(; trunc = truncrank(12))
        envs = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ, envs = timestep(ψ₀, H, 0.0, 0.05, alg, envs)
        @test maximum(dim, MPSKit.left_virtualspace.(Ref(ψ), 1:L)) > 2
        @test mapped(envs)
        @test !MPSKit.isoverflowed(envs.storage)
    end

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

    @testset "excitations: DiskStorage equals MemoryStorage: $kind" for kind in (:finite, :infinite, :statmech)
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

    @testset "excitations without ground state environments given, with storage" begin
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

    @testset "FiniteExcited builds its environments in the requested storage" begin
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

    @testset "EffectiveExcitationHamiltonian parity (disk = $disk)" for disk in disk_modes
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
    @testset "release_retired clears retired buffer across algorithm families" begin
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
