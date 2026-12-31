# We separate some of the internals needed for implementing GradientGrassmann into a
# submodule, to keep the MPSKit module namespace cleaner.
"""
A module for functions related to treating an InfiniteMPS in left-canonical form as a bunch
of points on Grassmann manifolds, and performing things like retractions and transports
on these Grassmann manifolds.

The module exports nothing, and all references to it should be qualified, e.g.
`GrassmannMPS.fg`.
"""
module GrassmannMPS

using ..MPSKit
using ..MPSKit: AbstractMPSEnvironments, InfiniteEnvironments, MultilineEnvironments, site_type, width,
    AC_projection, recalculate!, compact_environments!, release_outdated_halves!,
    NoTimerOutput, @timeit, default_allocator, _env_scheduler, _release_allocator!,
    _is_device_storage, _resolve_svd_alg, _resolve_exact_svd_alg, tforeach,
    _free_temp_gpu_tensor!, _free_non_aliasing_gpu_tensor!
using TensorOperations: AbstractBackend, DefaultBackend
using TensorKit
using MatrixAlgebraKit: MatrixAlgebraKit, DefaultAlgorithm, notrunc
using OhMyThreads: OhMyThreads, Scheduler, SerialScheduler, DynamicScheduler, StaticScheduler, GreedyScheduler
import TensorKitManifolds
import TensorKitManifolds.Grassmann
using TensorKitManifolds.Grassmann: GrassmannTangent, checkbase
using VectorInterface: VectorInterface, One
using OptimKit: OptimKit

# Device-storage helpers for Grassmann manifold operations
# --------------------------------------------------------
# TensorKitManifolds.Grassmann._sincosSV / _lmul! iterate over diagonal entries with scalar
# indexing (`bS[i, i]`), which throws under `CUDA.allowscalar(false)`. On device-backed tensors,
# we perform the SVD via MPSKit's device-aware `_resolve_svd_alg` and apply diagonal cos/sin
# scalings via `DiagonalTensorMap` broadcasts and `lmul!`/`*` (zero scalar indexing, no piracy).

@inline _is_device_tensor(t::AbstractTensorMap)::Bool = _is_device_storage(TensorKit.storagetype(t))
@inline _is_device_state(state)::Bool = _is_device_storage(TensorKit.storagetype(state))
@inline _grassmann_scheduler(state) =
    _is_device_state(state) ? SerialScheduler() : MPSKit.Defaults.scheduler[]

# Compact SVD on device-backed tensors routed through `svd_trunc` with `notrunc()` so
# `TieredGPUSVD` (which implements `svd_trunc!(..., TruncatedAlgorithm{TieredGPUSVD})`) is
# dispatched directly without touching MatrixAlgebraKit's `alg.kwargs` field.
function _device_svd_compact(t::AbstractTensorMap; exact::Bool = false)
    svd_alg = exact ?
        _resolve_exact_svd_alg(DefaultAlgorithm(), t) :
        _resolve_svd_alg(DefaultAlgorithm(), t)
    U, S, V, _ = svd_trunc(t; trunc = notrunc(), alg = svd_alg)
    return U, S, V
end

function _grassmann_svd_device(Δ::GrassmannTangent)
    U = Base.getfield(Δ, :U)
    S = Base.getfield(Δ, :S)
    V = Base.getfield(Δ, :V)
    if U === nothing || S === nothing || V === nothing
        U, S, V = _device_svd_compact(Δ.Z)
        Base.setfield!(Δ, :U, U)
        Base.setfield!(Δ, :S, S)
        Base.setfield!(Δ, :V, V)
    end
    return U, S, V
end

# Broadcast sin(α * S) and cos(α * S) on device without scalar indexing.
function _sincos_diag_device(α::Real, S::DiagonalTensorMap)
    αT = convert(eltype(S.data), α)
    s_data = sin.(αT .* S.data)
    c_data = cos.(αT .* S.data)
    return DiagonalTensorMap(s_data, S.domain), DiagonalTensorMap(c_data, S.domain)
end

# `DiagonalTensorMap` is not a `TensorMap` subtype, so unwrap `.data` for `device_free!`
# and bypass `_has_device_storage(::AbstractVector)` (which would iterate a `CuVector`).
@inline _free_diag_device!(d::DiagonalTensorMap) =
    (_is_device_storage(typeof(d.data)) && _free_temp_gpu_tensor!(d.data); nothing)
@inline _free_diag_device!(t) = _free_non_aliasing_gpu_tensor!(t)

@inline function _fg_site_grad(AC′, AL, C, is_dev::Bool, scale = nothing)
    g = Grassmann.project(AC′, AL)
    isnothing(scale) || rmul!(g, scale)
    is_dev && _free_non_aliasing_gpu_tensor!(AC′, g.Z, AL)
    out = rmul(g, C')
    is_dev && _free_non_aliasing_gpu_tensor!(g.Z, out.Z, AL)
    return out
end

function _sincosSV_device(α::Real, S::DiagonalTensorMap, V::AbstractTensorMap)
    sS, cS = _sincos_diag_device(α, S)
    try
        return sS * V, cS * V
    finally
        _free_diag_device!(sS)
        _free_diag_device!(cS)
    end
end

# Isometric projection via polar factor `W_iso = U * Vᴴ` using `_device_svd_compact(; exact = true)`.
function _grassmann_project_isometric_device!(W::AbstractTensorMap)
    U, S, Vᴴ = _device_svd_compact(W; exact = true)
    try
        return mul!(W, U, Vᴴ)
    finally
        _free_non_aliasing_gpu_tensor!(U, W)
        _free_diag_device!(S)
        _free_non_aliasing_gpu_tensor!(Vᴴ, W)
    end
end

function _grassmann_retract_device(W::AbstractTensorMap, Δ::GrassmannTangent, α::Real)
    W == Grassmann.base(Δ) || throw(ArgumentError("not a valid tangent vector at base point"))
    U, S, V = _grassmann_svd_device(Δ)
    WVd = W * V'
    sSV, cSV = _sincosSV_device(α, S, V)
    t1 = WVd * cSV
    t2 = U * sSV
    W′ = _grassmann_project_isometric_device!(axpy!(true, t2, t1))
    _free_non_aliasing_gpu_tensor!(t2, W′)
    _free_non_aliasing_gpu_tensor!(t1, W′)
    sSSV = lmul!(S, sSV)
    cSSV = lmul!(S, cSV)
    t3 = WVd * sSSV
    t4 = U * cSSV
    Z′ = TensorKitManifolds.projectcomplement!(axpy!(-1, t3, t4), W′)
    _free_non_aliasing_gpu_tensor!(t3, Z′)
    _free_non_aliasing_gpu_tensor!(t4, Z′)
    _free_non_aliasing_gpu_tensor!(WVd, W, V, W′, Z′)
    _free_non_aliasing_gpu_tensor!(sSSV, S, V, W′, Z′)
    _free_non_aliasing_gpu_tensor!(cSSV, S, V, W′, Z′)
    _free_non_aliasing_gpu_tensor!(sSV, sSSV, S, V, W′, Z′)
    _free_non_aliasing_gpu_tensor!(cSV, cSSV, S, V, W′, Z′)
    return W′, GrassmannTangent(W′, Z′)
end

function _grassmann_transport_device!(
        Θ::GrassmannTangent, W::AbstractTensorMap, Δ::GrassmannTangent, α::Real, W′::AbstractTensorMap
    )
    W == checkbase(Δ, Θ) || throw(ArgumentError("not a valid tangent vector at base point"))
    U, S, V = _grassmann_svd_device(Δ)
    WVd = W * V'
    UdΘ = U' * Θ.Z
    sSUdθ, cSUdθ = _sincosSV_device(α, S, UdΘ)
    cSm1UdΘ = axpy!(-1, UdΘ, cSUdθ)
    t1 = U * cSm1UdΘ
    t2 = WVd * sSUdθ
    Z′ = axpy!(true, axpy!(-1, t2, t1), Θ.Z)
    _free_non_aliasing_gpu_tensor!(t2, Z′, Θ.Z)
    _free_non_aliasing_gpu_tensor!(t1, Z′, Θ.Z)
    _free_non_aliasing_gpu_tensor!(WVd, W, V, Z′, Θ.Z)
    _free_non_aliasing_gpu_tensor!(UdΘ, U, Z′, Θ.Z)
    _free_non_aliasing_gpu_tensor!(sSUdθ, Z′, Θ.Z)
    _free_non_aliasing_gpu_tensor!(cSm1UdΘ, Z′, Θ.Z)
    _free_non_aliasing_gpu_tensor!(cSUdθ, cSm1UdΘ, Z′, Θ.Z)
    Z′ = TensorKitManifolds.projectcomplement!(Z′, W′)
    return GrassmannTangent(W′, Z′)
end

@inline function _grassmann_retract_site(W::AbstractTensorMap, Δ::GrassmannTangent, α::Real)
    return _is_device_tensor(W) ? _grassmann_retract_device(W, Δ, α) : Grassmann.retract(W, Δ, α)
end

@inline function _grassmann_transport_site!(
        Θ::GrassmannTangent, W::AbstractTensorMap, Δ::GrassmannTangent, α::Real, W′::AbstractTensorMap
    )
    return _is_device_tensor(W) ?
        _grassmann_transport_device!(Θ, W, Δ, α, W′) :
        Grassmann.transport!(Θ, W, Δ, α, W′)
end

# utility
# -------
function rmul(Δ::GrassmannTangent, C::AbstractTensorMap)
    return GrassmannTangent(Δ.W, Δ.Z * C)
end

# TODO: implement VectorInterface support for TensorKitManifolds
function add!(x::GrassmannTangent, y::GrassmannTangent, α::Number = One(), β::Number = One())
    checkbase(x, y)
    VectorInterface.add!(x.Z, y.Z, α, β)
    Base.setfield!(x, :U, nothing)
    Base.setfield!(x, :S, nothing)
    Base.setfield!(x, :V, nothing)
    return x
end
function add!(x::AbstractArray, y::AbstractArray, α::Number = One(), β::Number = One())
    add!.(x, y, α, β)
    return x
end

function scale!(x::GrassmannTangent, α::Number)
    VectorInterface.scale!(x.Z, α)
    if !isnothing(Base.getfield(x, :S))
        sα = sign(α)
        if sα != 1
            VectorInterface.scale!(x.U, sα)
        end
        VectorInterface.scale!(x.S, abs(α))
    end
    return x
end
scale!(x::AbstractArray, α::Number) = (scale!.(x, α); x)

# manifold methods
# ----------------
"""
    inner(state, g1, g2)

The inner product between tangent vectors on the left-canonical MPS manifold.
This is given by the (Euclidean) inner product between the tangent vectors at each site.
Because the cost function is assumed holomorphic, we take the twice the real part of the result.

For the effective inner product lifted from the Hilbert space metric,
see also [`precondition`](@ref).
"""
inner(state, g1, g2) = 2 * real(sum(x -> Grassmann.inner(x...), zip(state.AL, g1, g2)))

"""
    precondition(state, g)

In order to obtain an effective inner product between tangent vectors that is lifted from
the inner product of the Hilbert space of the state, we additionally include the inverse
metric: ``g ↦ g / ρ`` where `ρ` is the (regularised) right fixed point of the MPS transfer
matrix.
"""
function precondition(state, g)
    g′ = similar(g)
    rtolmin = eps(real(scalartype(state)))^(3 / 4)
    tforeach(keys(g); scheduler = _grassmann_scheduler(state)) do i
        rtol = max(rtolmin, norm(g[i]))
        g′[i] = rmul_rho_inv_regularized(g[i], state.C[i]; rtol)
        return nothing
    end
    return g′
end

"""
    retract(state, g, α) -> state′, ξ

Retract a state a distance `α` along a direction `g`, obtaining a new state and the local tangent vector.
"""
function retract(state::FiniteMPS, g, α::Real)
    state′ = copy(state)
    h = map(eachindex(state)) do i
        AL′, ξ = _grassmann_retract_site(state.AL[i], g[i], α)
        state′.AC[i] = (AL′, state.C[i])
        return ξ
    end
    normalize!(state′)
    return state′, h
end
function retract(state::InfiniteMPS, g, α::Real)
    AL′ = similar(state.AL)
    g′ = similar(g)
    tforeach(eachindex(state); scheduler = _grassmann_scheduler(state)) do i
        AL′[i], g′[i] = _grassmann_retract_site(state.AL[i], g[i], α)
        return nothing
    end
    state′ = InfiniteMPS(AL′, state.C[end])
    return state′, g′
end
function retract(state::MultilineMPS, g, α::Real)
    AL′ = similar(state.AL)
    g′ = similar(g)
    tforeach(keys(g); scheduler = _grassmann_scheduler(state)) do i
        AL′[i], g′[i] = _grassmann_retract_site(state.AL[i], g[i], α)
        return nothing
    end
    state′ = MultilineMPS(AL′, state.C[:, end])
    return state′, g′
end

"""
    transport!(h, state, g, α, state′) -> h

In-place transport of a tangent vector `g` at a point `state`, to a new point `state′`.
"""
function transport!(h, state, g, α::Real, state′)
    tforeach(keys(g); scheduler = _grassmann_scheduler(state)) do i
        h[i] = _grassmann_transport_site!(h[i], state.AL[i], g[i], α, state′.AL[i])
        return nothing
    end
    return h
end

"""
    fg_scratch(state)

Scratch allocators for [`fg`](@ref) that persist across its calls, one for every site that `fg`
handles concurrently, such that each buffer is sized by the first call and reused afterwards.
"""
fg_scratch(state::FiniteMPS) = [default_allocator(state, SerialScheduler())]
fg_scratch(state) = [default_allocator(state, SerialScheduler()) for _ in 1:length(state.AL)]

"""
    fg(state, operator, envs = environments(state, operator, state; storage = MemoryStorage()); kwargs...)

Compute the cost function and the tangent vector with respect to the `AL` parameters of the state.

For an infinite state the sites are handled concurrently, as decided by the `scheduler` keyword
argument. Note that the scheduler should be passed in from the caller rather than defaulted to, so
that the allocator it selects is inferable.
"""
function fg(
        state::FiniteMPS, operator::Union{O, LazySum{O}},
        envs::AbstractMPSEnvironments = environments(state, operator, state; storage = MemoryStorage());
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(),
        # accepted for interface uniformity, but unused: this gradient is serial regardless
        scheduler::Scheduler = SerialScheduler(),
        scratch = nothing,
    ) where {O <: FiniteMPOHamiltonian}
    f = @timeit timeroutput "expval" expectation_value(state, operator, envs)
    isapprox(imag(f), 0; atol = eps(abs(f))^(3 / 4)) || @warn "MPO might not be Hermitian: $f"
    # the sweep is serial, so a single allocator serves all sites
    owned = isnothing(scratch)
    allocator = owned ? default_allocator(state, SerialScheduler()) : first(scratch)
    is_dev = _is_device_state(state)
    gs = try
        @timeit timeroutput "gradient" map(1:length(state)) do i
            AC′ = AC_projection(i, state, operator, state, envs; backend, allocator)
            release_outdated_halves!(envs, state, Val(:right), i)
            return _fg_site_grad(AC′, state.AL[i], state.C[i], is_dev)
        end
    finally
        owned && _release_allocator!(allocator)
    end
    compact_environments!(envs; release_retired = true)
    return real(f), gs
end
function fg(
        state::InfiniteMPS, operator::Union{O, LazySum{O}},
        envs::AbstractMPSEnvironments = environments(state, operator, state; storage = MemoryStorage());
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(),
        scheduler::Scheduler = MPSKit.Defaults.scheduler[],
        scratch = nothing,
    ) where {O <: InfiniteMPOHamiltonian}
    sched_eff = _env_scheduler(envs, state, scheduler)
    @timeit timeroutput "envs (parallel)" recalculate!(envs, state, operator, state; timeroutput, backend, scheduler = sched_eff)
    f = @timeit timeroutput "expval" expectation_value(state, operator, envs)
    isapprox(imag(f), 0; atol = eps(abs(f))^(3 / 4)) || @warn "MPO might not be Hermitian: $f"

    A = Core.Compiler.return_type(Grassmann.project, Tuple{eltype(state), eltype(state)})
    gs = Vector{A}(undef, length(state))
    shared = isnothing(scratch) ? default_allocator(state, sched_eff) : nothing
    is_dev = _is_device_state(state)
    try
        @timeit timeroutput "gradient" tforeach(1:length(state); scheduler = sched_eff) do i
            allocator = isnothing(scratch) ? shared : scratch[i]
            AC′ = AC_projection(i, state, operator, state, envs; backend, allocator)
            gs[i] = _fg_site_grad(AC′, state.AL[i], state.C[i], is_dev)
            return nothing
        end
    finally
        isnothing(shared) || _release_allocator!(shared)
    end
    return real(f), gs
end
function fg(
        state::InfiniteMPS, operator::Union{O, LazySum{O}},
        envs::AbstractMPSEnvironments = environments(state, operator, state; storage = MemoryStorage());
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(),
        scheduler::Scheduler = MPSKit.Defaults.scheduler[],
        scratch = nothing,
    ) where {O <: InfiniteMPO}
    sched_eff = _env_scheduler(envs, state, scheduler)
    @timeit timeroutput "envs (parallel)" recalculate!(envs, state, operator, state; timeroutput, backend, scheduler = sched_eff)
    f = @timeit timeroutput "expval" leading_eigenvalue(state, operator, envs)
    isapprox(imag(f), 0; atol = eps(abs(f))^(3 / 4)) || @warn "MPO might not be Hermitian: $f"

    A = Core.Compiler.return_type(Grassmann.project, Tuple{eltype(state), eltype(state)})
    gs = Vector{A}(undef, length(state))
    shared = isnothing(scratch) ? default_allocator(state, sched_eff) : nothing
    is_dev = _is_device_state(state)
    try
        @timeit timeroutput "gradient" tforeach(eachindex(state); scheduler = sched_eff) do i
            allocator = isnothing(scratch) ? shared : scratch[i]
            AC′ = AC_projection(i, state, operator, state, envs; backend, allocator)
            gs[i] = _fg_site_grad(AC′, state.AL[i], state.C[i], is_dev, -inv(f))
            return nothing
        end
    finally
        isnothing(shared) || _release_allocator!(shared)
    end
    return -log(real(f)), gs
end
function fg(
        state::MultilineMPS, operator::MultilineMPO,
        envs::MultilineEnvironments = environments(state, operator, state; storage = MemoryStorage());
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(),
        scheduler::Scheduler = MPSKit.Defaults.scheduler[],
        scratch = nothing,
    )
    @assert size(state, 1) == 1 "not implemented"
    sched_eff = _env_scheduler(envs, state, scheduler)
    @timeit timeroutput "envs (parallel)" recalculate!(envs, state, operator, state; timeroutput, backend, scheduler = sched_eff)
    f = @timeit timeroutput "expval" leading_eigenvalue(state, operator, envs)
    isapprox(imag(f), 0; atol = eps(abs(f))^(3 / 4)) || @warn "MPO might not be Hermitian: $f"

    A = Core.Compiler.return_type(Grassmann.project, Tuple{site_type(state), site_type(state)})
    gs = Matrix{A}(undef, length(state), width(state))
    shared = isnothing(scratch) ? default_allocator(state, sched_eff) : nothing
    is_dev = _is_device_state(state)
    try
        @timeit timeroutput "gradient" tforeach(CartesianIndices(gs); scheduler = sched_eff) do i
            allocator = isnothing(scratch) ? shared : scratch[LinearIndices(gs)[i]]
            AC′ = AC_projection(i, state, operator, state, envs; backend, allocator)
            gs[i] = _fg_site_grad(AC′, state.AL[i], state.C[i], is_dev, -inv(f))
            return nothing
        end
    finally
        isnothing(shared) || _release_allocator!(shared)
    end
    return -log(real(f)), gs
end

"""
    rmul_rho_inv_regularized(Δ, C; rtol = eps(real(scalartype(C)))^(3 / 4))

Right-multiply the tangent vector `Δ` with the (regularized) inverse of the MPS fixed point
`ρ = C * C'`. Here we use the Tikhonov regularization, i.e. `inv(ρ) = inv(C * C' + δ²1)`,
where the regularization parameter is `δ = rtol * norm(C)`.

The inverse is applied in factored form, `((Δ.Z * U) * inv(S² + δ²)) * U'`, rather than formed
explicitly: its condition number can reach `1 / rtol²`, and once that exceeds `1 / eps` the
explicit matrix `U * inv(S² + δ²) * U'` is no longer numerically positive definite, such that
the preconditioned gradient need not be a descent direction.
"""
function rmul_rho_inv_regularized(Δ::GrassmannTangent, C; rtol = eps(real(scalartype(C)))^(3 / 4))
    is_dev = _is_device_tensor(C)
    U, S, Vᴴ = is_dev ? _device_svd_compact(C) : svd_compact(C)
    is_dev && _free_non_aliasing_gpu_tensor!(Vᴴ, C, U)
    ZU = Δ.Z * U
    Sinv = pinv_tikhonov!!(S; rtol)
    # the diagonal scaling has to happen before mixing back with U' to preserve definiteness
    Z′ = ZU * Sinv
    outZ = Z′ * U'
    if is_dev
        _free_non_aliasing_gpu_tensor!(ZU, Δ.Z, outZ)
        _free_non_aliasing_gpu_tensor!(Z′, Δ.Z, outZ)
        _free_non_aliasing_gpu_tensor!(U, C, Δ.Z, outZ)
        _free_diag_device!(Sinv)
        S === Sinv || _free_diag_device!(S)
    end
    return GrassmannTangent(Δ.W, outZ)
end

function pinv_tikhonov!!(S::DiagonalTensorMap{<:Real}; rtol = zero(scalartype(S)))
    if _is_device_tensor(S)
        smax = isempty(S.data) ? zero(scalartype(S)) : maximum(S.data)
        δ² = (rtol * smax)^2
        S.data .= inv.(S.data .^ 2 .+ δ²)
        return S
    end
    smax = zero(scalartype(S))
    TensorKit._foreachblock(S) do _, (b,)
        isempty(b.diag) || (smax = max(smax, maximum(b.diag)))
    end
    δ² = (rtol * smax)^2
    TensorKit._foreachblock(S) do _, (b,)
        b.diag .= inv.(b.diag .^ 2 .+ δ²)
    end
    return S
end
# TensorKit v0.13 still outputs AbstractTensorMap so define fallback
function pinv_tikhonov!!(S::AbstractTensorMap{<:Real}; rtol = zero(scalartype(S)))
    δ² = (rtol * norm(S, Inf))^2
    return inv(S^2 + δ² * one(S))
end

# utility test function
function optimtest(
        ψ, O, envs = environments(ψ, O, ψ; storage = MemoryStorage());
        alpha = -0.1:0.001:0.1, retract = retract, inner = inner
    )
    _fg(x) = fg(x, O, envs)
    return OptimKit.optimtest(_fg, ψ; alpha, retract, inner)
end

end  # module GrassmannMPS
