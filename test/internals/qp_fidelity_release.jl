println("
-------------------------------------------------
|   QP & Fidelity Susceptibility Release Tests  |
-------------------------------------------------
")

using .TestSetup
using Test
using KrylovKit
using MPSKit
using TensorKit
using TensorOperations

struct _SpyReleaseError <: Exception end

mutable struct _SpyEigensolver <: KrylovKit.KrylovAlgorithm
    throw_err::Bool
    captured_op::Any
    captured_x0::Any
end
_SpyEigensolver(; throw_err::Bool = false) = _SpyEigensolver(throw_err, nothing, nothing)

function KrylovKit.eigsolve(
        f, x₀, howmany::Int, which::KrylovKit.Selector, alg::_SpyEigensolver; kwargs...
    )
    alg.captured_op = f
    alg.captured_x0 = x₀
    # Populate H_eff scratch (halves, sites, envs) with one operator application.
    y = f(x₀)
    alg.throw_err && throw(_SpyReleaseError())
    T = complex(scalartype(x₀))
    return T[one(T)], [y], KrylovKit.ConvergenceInfo(1, [y], [0.0], 1, 1)
end

mutable struct _SpyLinearSolver <: KrylovKit.LinearSolver
    throw_err::Bool
    return_alias::Symbol # :none, :x_is_b, :r_is_b, :r_is_x
    captured_op::Any
    captured_b::Any
    on_call::Union{Nothing, Function}
end
function _SpyLinearSolver(; throw_err::Bool = false, return_alias::Symbol = :none, on_call = nothing)
    return _SpyLinearSolver(throw_err, return_alias, nothing, nothing, on_call)
end

function KrylovKit.linsolve(
        f, b, x₀, alg::_SpyLinearSolver, a₀::Number = 0, a₁::Number = 1; kwargs...
    )
    alg.captured_op = f
    alg.captured_b = b
    isnothing(alg.on_call) || alg.on_call(f, b, x₀)
    y = f(b)
    alg.throw_err && throw(_SpyReleaseError())
    x = alg.return_alias === :x_is_b ? b : y
    r = if alg.return_alias === :r_is_b
        b
    elseif alg.return_alias === :r_is_x
        x
    else
        copy(b)
    end
    return x, KrylovKit.ConvergenceInfo(1, r, 0.0, 1, 1)
end

_unwrap_op(f) = hasproperty(f, :op) ? getproperty(f, :op) : f

function _extract_heff(f)
    inner = _unwrap_op(f)
    inner isa MPSKit.EffectiveExcitationHamiltonian && return inner
    hasproperty(inner, :H_eff) && return getproperty(inner, :H_eff)
    error("Could not extract H_eff from operator of type $(typeof(f))")
end

function _scratch_released(H::MPSKit.EffectiveExcitationHamiltonian)
    return isnothing(H.scratch.halves) && isnothing(H.scratch.sites) &&
        isnothing(H.scratch.envs) && isnothing(H.scratch.left) && isnothing(H.scratch.key)
end

@testset "MKF-02 / MK-A02: statmech excitations release & backend forwarding" begin
    O = classical_ising(; β = 0.4)
    H_ml = MultilineMPO([O, O])
    ψ_ml = MultilineMPS(fill(ℂ^2, 2, 1), fill(ℂ^4, 2, 1))
    envs_ml = environments(ψ_ml, H_ml, ψ_ml; storage = MPSKit.MemoryStorage())
    ϕ₀_ml = LeftGaugedQP(rand, ψ_ml, ψ_ml; momentum = 0.0)
    custom_backend = TensorOperations.StridedNative()

    for throw_err in (false, true)
        spy = _SpyEigensolver(; throw_err)
        alg = QuasiparticleAnsatz(spy, MPSKit.Defaults.alg_environments(; maxiter = 5), custom_backend)
        if throw_err
            @test_throws _SpyReleaseError excitations(H_ml, alg, ϕ₀_ml, envs_ml, envs_ml; num = 1)
        else
            Es, ϕs = excitations(H_ml, alg, ϕ₀_ml, envs_ml, envs_ml; num = 1)
            @test length(Es) == 1
            @test length(ϕs) == 1
        end
        heff = _extract_heff(spy.captured_op)
        @test heff isa MPSKit.Multiline
        @test all(_scratch_released, parent(heff))
        # Verify backend was forwarded into the wrapped operator closure.
        inner = _unwrap_op(spy.captured_op)
        @test getproperty(inner, :alg).backend === custom_backend
    end

    # InfiniteMPO (L279): backend forwarding + release
    ψ_inf = InfiniteMPS([ℂ^2], [ℂ^4])
    envs_inf = environments(ψ_inf, O, ψ_inf; storage = MPSKit.MemoryStorage())
    ϕ₀_inf = LeftGaugedQP(rand, ψ_inf, ψ_inf; momentum = 0.0)
    spy_inf = _SpyEigensolver()
    alg_inf = QuasiparticleAnsatz(spy_inf, MPSKit.Defaults.alg_environments(; maxiter = 5), custom_backend)
    Es_inf, ϕs_inf = excitations(O, alg_inf, ϕ₀_inf, envs_inf, envs_inf; num = 1)
    @test length(Es_inf) == 1
    @test length(ϕs_inf) == 1
    @test _scratch_released(_extract_heff(spy_inf.captured_op))
    @test getproperty(_unwrap_op(spy_inf.captured_op), :alg).backend === custom_backend
end

@testset "MKF-03 / MK-A01: fidelity_susceptibility release, venvs lifetime & backend" begin
    X = TensorMap(ComplexF64[0 1; 1 0], ℂ^2 ← ℂ^2)
    Z = TensorMap(ComplexF64[1 0; 0 -1], ℂ^2 ← ℂ^2)
    H_X = InfiniteMPOHamiltonian(X)
    H₀ = InfiniteMPOHamiltonian(Z ⊗ Z) + 2.0 * H_X
    ψ_inf = InfiniteMPS([ℂ^2], [ℂ^4])
    henvs_inf = environments(ψ_inf, H₀, ψ_inf; storage = MPSKit.MemoryStorage())
    custom_backend = TensorOperations.StridedNative()

    # InfiniteMPS: venvs released before linsolve; H_eff released on normal return & throw;
    # caller-supplied henvs remains intact.
    for throw_err in (false, true)
        venvs = environments(ψ_inf, H_X, ψ_inf; storage = MPSKit.MemoryStorage())
        @test !isempty(parent(venvs.GLs))
        venvs_released_before_solve = Ref(false)
        spy = _SpyLinearSolver(;
            throw_err,
            on_call = (f, b, x₀) -> (venvs_released_before_solve[] = isempty(parent(venvs.GLs))),
        )
        x₀ = similar(LeftGaugedQP(rand, ψ_inf), ComplexF64)
        if throw_err
            @test_throws _SpyReleaseError MPSKit._fidelity_susceptibility_term(
                ψ_inf, H₀, H_X, spy, henvs_inf, venvs, x₀, custom_backend
            )
        else
            x = MPSKit._fidelity_susceptibility_term(
                ψ_inf, H₀, H_X, spy, henvs_inf, venvs, x₀, custom_backend
            )
            @test x isa MPSKit.LeftGaugedQP
        end
        @test venvs_released_before_solve[]
        @test isempty(parent(venvs.GLs))
        @test isempty(parent(venvs.GRs))
        @test _scratch_released(_extract_heff(spy.captured_op))
        @test !isempty(parent(henvs_inf.GLs))
    end

    # FiniteMPS: aliasing cases (:x_is_b, :r_is_b, :r_is_x) and backend forwarding
    L = 4
    H_fin = open_boundary_conditions(H₀, L)
    V_fin = open_boundary_conditions(H_X, L)
    ψ_fin = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^4)
    henvs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MPSKit.MemoryStorage())
    for alias in (:none, :x_is_b, :r_is_b, :r_is_x)
        spy = _SpyLinearSolver(; return_alias = alias)
        χ = fidelity_susceptibility(ψ_fin, H_fin, [V_fin, V_fin], spy, henvs_fin; backend = custom_backend)
        @test size(χ) == (2, 2)
        @test all(isfinite, χ)
        @test _scratch_released(_extract_heff(spy.captured_op))
        inner = _unwrap_op(spy.captured_op)
        @test getproperty(inner, :backend_eff) === custom_backend
    end

    # Empty Vs returns 0x0 matrix of promoted scalar type
    χ0 = fidelity_susceptibility(ψ_fin, H_fin, typeof(V_fin)[], henvs_fin; maxiter = 2)
    @test size(χ0) == (0, 0)
    @test eltype(χ0) == ComplexF64
end

struct _NoScalarIdxTupleVec <: AbstractVector{Tuple{Int, Int}}
    len::Int
end
Base.size(v::_NoScalarIdxTupleVec) = (v.len,)
Base.getindex(::_NoScalarIdxTupleVec, ::Int) = error("scalar indexing forbidden")

struct _OpaqueQPWrapper{T}
    inner::T
end

@testset "_qp_may_alias strict whitelist & fail-closed coverage" begin
    ψ = InfiniteMPS(randn, ComplexF64, [ℂ^2], [ℂ^4])
    q1 = LeftGaugedQP(randn, ψ, ψ)
    q2 = LeftGaugedQP(randn, ψ, ψ)
    @assert all(!isempty(x.data) for x in q1.Xs)
    @assert all(!isempty(x.data) for x in q2.Xs)

    # Whitelisted precise cases
    @test !MPSKit._qp_may_alias(nothing, q1)
    @test MPSKit._qp_may_alias(q1, q1)
    @test !MPSKit._qp_may_alias(q2, q1)

    # n-D Array / Matrix of QPs with unassigned slots
    M1 = Matrix{typeof(q1)}(undef, 2, 2)
    M1[1, 2] = q1
    M2 = Matrix{typeof(q1)}(undef, 2, 2)
    M2[1, 1] = q2
    @test MPSKit._qp_may_alias(M1, q1)
    @test !MPSKit._qp_may_alias(M2, q1)

    # Multiline{<:QP} (PeriodicArray parent)
    ml1 = MPSKit.Multiline([q2, q1])
    ml2 = MPSKit.Multiline([q2])
    @test MPSKit._qp_may_alias(ml1, q1)
    @test !MPSKit._qp_may_alias(ml2, q1)

    # Fail-closed edge cases (must return true without throwing or recursing)
    @test MPSKit._qp_may_alias((q2, nothing), q1)
    @test MPSKit._qp_may_alias(q2.Xs, q1)
    @test MPSKit._qp_may_alias(MPSKit.Multiline(Any[q2, nothing]), q1)
    @test MPSKit._qp_may_alias(reinterpret(Float64, q2.Xs[1].data), q1)
    @test MPSKit._qp_may_alias(view(M2, :, 1), q1)
    @test MPSKit._qp_may_alias(MPSKit.WindowArray([q2], [q2], [q2]), q1)
    cyc = Any[]
    push!(cyc, cyc)
    @test MPSKit._qp_may_alias(cyc, q1)
    @test MPSKit._qp_may_alias(_NoScalarIdxTupleVec(4), q1)
    @test MPSKit._qp_may_alias(_OpaqueQPWrapper(q2), q1)

    # Protected call leaves q1.Xs data unchanged
    snap = [copy(x.data) for x in q1.Xs]
    MPSKit._free_qp_if_unaliased!(q1, M1)
    MPSKit._free_qp_if_unaliased!(q1, ml1)
    MPSKit._free_qp_if_unaliased!(q1, cyc)
    @test all(q1.Xs[i].data == snap[i] for i in eachindex(q1.Xs))
end
