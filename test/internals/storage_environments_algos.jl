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

    _fast_tests || @testset "time evolution: $name" for (name, alg) in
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

    _fast_tests || @testset "linear_solve: $name" for (name, alg) in [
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

    _fast_tests || @testset "approximate: $name, $kind" for (name, alg) in [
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

    _fast_tests || @testset "infinite changebonds keeps the storage: $name, unit cell $L" for (name, alg) in [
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

    _fast_tests || @testset "Multiline changebonds keeps the storage: $name" for (name, alg) in [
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

    _fast_tests || @testset "quasiparticle environments" begin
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
end
