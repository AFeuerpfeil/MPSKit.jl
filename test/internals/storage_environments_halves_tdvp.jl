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

_fast_tests || @testset "SketchedExpand on InfiniteMPS: unit cell $L, style $style" for L in (1, 2), style in (:two_site, :three_s)
    H = repeat(transverse_field_ising(; g = 1.5), L)
    ψ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^4, L))
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    E = sum(expectation_value(ψ, H, envs))
    ψ′, envs′ = changebonds(ψ, H, SketchedExpand(; trunc = truncrank(2)), envs; style)
    @test dim(left_virtualspace(ψ′, 1)) > 4
    # the environments of the caller are left alone
    @test sum(expectation_value(ψ, H, envs)) ≈ E
end

_fast_tests || @testset "finite sweeps release outdated halves: $name" for (name, alg) in [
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

    _fast_tests || @testset "TDVP keeps its environments in the arena: $name" for (name, alg, kind) in [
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

    _fast_tests || @testset "TDVP2 bond growth keeps the arena" begin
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

end
