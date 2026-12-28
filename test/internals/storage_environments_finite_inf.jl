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

    _fast_tests || @testset "algorithms that use all sites at once leave DiskStorage: $name" for (name, mk) in [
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

    _fast_tests || @testset "VUMPS stagnation L-BFGS hand-off preserves DiskStorage without RSS spike" begin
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

    _fast_tests || @testset "IDMRG keeps DiskStorage environments in the buffer: $name, unit cell $L" for name in ("IDMRG", "IDMRG2"), L in (2, 3)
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

end
