# Algorithms
# ----------

const _GAUGE_ALG_EIGSOLVE = Defaults.alg_eigsolve(; ishermitian = false, tol_factor = 1)

"""
$(TYPEDEF)

Algorithm for bringing an `InfiniteMPS` into the left-canonical form.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `alg` argument of [`gaugefix!`](@ref).
"""
@kwdef struct LeftCanonical{O, E} <: Algorithm
    "convergence tolerance, compared against the residual of the gauge fixed-point iteration"
    tol::Float64 = Defaults.tolgauge
    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter
    "setting for how much information is displayed"
    verbosity::Int = VERBOSE_WARN

    "algorithm used for orthogonalization of the tensors"
    alg_orth::O = Defaults.alg_orth()
    "algorithm used for the eigensolver"
    alg_eigsolve::E = _GAUGE_ALG_EIGSOLVE
    "minimal amount of iterations before using the eigensolver steps"
    eig_miniter::Int = 10
end

# Outer converting constructors preserve the non-parametric struct's conversion behavior
# (e.g. `tol::Float32` or `tol::Int` -> `Float64`) while remaining less specific than the
# default concrete constructor (zero method ambiguity).
function LeftCanonical(
        tol::Real, maxiter::Integer, verbosity::Integer,
        alg_orth::O, alg_eigsolve::E, eig_miniter::Integer
    ) where {O, E}
    return LeftCanonical{O, E}(tol, maxiter, verbosity, alg_orth, alg_eigsolve, eig_miniter)
end

"""
$(TYPEDEF)

Algorithm for bringing an `InfiniteMPS` into the right-canonical form.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `alg` argument of [`gaugefix!`](@ref).
"""
@kwdef struct RightCanonical{O, E} <: Algorithm
    "convergence tolerance, compared against the residual of the gauge fixed-point iteration"
    tol::Float64 = Defaults.tolgauge
    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter
    "setting for how much information is displayed"
    verbosity::Int = VERBOSE_WARN

    "algorithm used for orthogonalization of the tensors"
    alg_orth::O = Defaults.alg_orth()
    "algorithm used for the eigensolver"
    alg_eigsolve::E = _GAUGE_ALG_EIGSOLVE
    "minimal amount of iterations before using the eigensolver steps"
    eig_miniter::Int = 10
end

function RightCanonical(
        tol::Real, maxiter::Integer, verbosity::Integer,
        alg_orth::O, alg_eigsolve::E, eig_miniter::Integer
    ) where {O, E}
    return RightCanonical{O, E}(tol, maxiter, verbosity, alg_orth, alg_eigsolve, eig_miniter)
end

IterativeLoggers.IterLog(::LeftCanonical) = IterLog("LC")
IterativeLoggers.IterLog(::RightCanonical) = IterLog("RC")

"""
$(TYPEDEF)

Algorithm for bringing an `InfiniteMPS` into the mixed-canonical form.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `alg` argument of [`gaugefix!`](@ref).
"""
struct MixedCanonical{L <: LeftCanonical, R <: RightCanonical} <: Algorithm
    "algorithm for bringing an `InfiniteMPS` into left-canonical form."
    alg_leftcanonical::L
    "algorithm for bringing an `InfiniteMPS` into right-canonical form."
    alg_rightcanonical::R
    "order in which to apply the canonicalizations, should be `:L`, `:R`, `:LR` or `:RL`"
    order::Symbol
end

function MixedCanonical(;
        tol::Real = Defaults.tolgauge, maxiter::Int = Defaults.maxiter,
        verbosity::Int = VERBOSE_WARN, alg_orth = Defaults.alg_orth(),
        alg_eigsolve = _GAUGE_ALG_EIGSOLVE,
        eig_miniter::Int = 10, order::Symbol = :LR
    )
    left = LeftCanonical(;
        tol, maxiter, verbosity, alg_orth, alg_eigsolve, eig_miniter
    )
    right = RightCanonical(;
        tol, maxiter = maxiter, verbosity, alg_orth, alg_eigsolve, eig_miniter
    )

    return MixedCanonical(left, right, order)
end

# Interface
# ---------

@doc """
    gaugefix!(ψ::InfiniteMPS, A, C₀; kwargs...) -> ψ
    gaugefix!(ψ::InfiniteMPS, A, C₀, alg::Algorithm) -> ψ

Bring an `InfiniteMPS` into a uniform gauge, using the specified algorithm.
"""
gaugefix!

function gaugefix!(
        ψ::InfiniteMPS, A, C₀ = ψ.C[end];
        order = :LR, timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        kwargs...
    )
    # `backend` and `allocator` are named explicitly so that they are not swept into the
    # algorithm constructor's keyword arguments, which describe the gauge itself. Same
    # convention as `recalculate!`.
    alg = if order === :LR || order === :RL
        MixedCanonical(; order, kwargs...)
    elseif order === :L
        LeftCanonical(; kwargs...)
    elseif order === :R
        RightCanonical(; kwargs...)
    else
        throw(ArgumentError("Invalid order: $order"))
    end

    return gaugefix!(ψ, A, C₀, alg; timeroutput, backend, allocator)
end

# expert mode: actual implementation
function gaugefix!(
        ψ::InfiniteMPS, A, C₀, alg::MixedCanonical;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if alg.order === :LR
        gaugefix!(ψ, A, C₀, alg.alg_leftcanonical; timeroutput, backend, allocator)
        gaugefix!(ψ, ψ.AL, ψ.C[end], alg.alg_rightcanonical; timeroutput, backend, allocator)
    elseif alg.order === :RL
        gaugefix!(ψ, A, C₀, alg.alg_rightcanonical; timeroutput, backend, allocator)
        gaugefix!(ψ, ψ.AR, ψ.C[end], alg.alg_leftcanonical; timeroutput, backend, allocator)
    else
        throw(ArgumentError("Invalid order: $(alg.order)"))
    end
    return ψ
end
function gaugefix!(
        ψ::InfiniteMPS, A, C₀, alg::LeftCanonical;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    uniform_leftorth!((ψ.AL, ψ.C), A, C₀, alg; timeroutput, backend, allocator)
    return ψ
end
function gaugefix!(
        ψ::InfiniteMPS, A, C₀, alg::RightCanonical;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    uniform_rightorth!((ψ.AR, ψ.C), A, C₀, alg; timeroutput, backend, allocator)
    return ψ
end

@doc """
    regauge!(AC::GenericMPSTensor, C::MPSBondTensor; alg) -> AL
    regauge!(CL::MPSBondTensor, AC::GenericMPSTensor; alg) -> AR

Bring updated `AC` and `C` tensors back into a consistent set of left or right canonical
tensors. This minimizes `∥AC_i - AL_i * C_i∥` or `∥AC_i - C_{i-1} * AR_i∥`.

The `alg` is passed on to `left_orth!` and `right_orth!`, and can be used to control the kind of
factorization used. By default, this is set to a (positive) QR/LQ, even though the
optimal algorithm would use a polar decompositions instead, sacrificing a bit of
performance for accuracy.

!!! note
    Computing `AL` is slightly faster than `AR`, as it avoids an intermediate transposition.
"""
regauge!

function regauge!(
        AC::GenericMPSTensor, C::MPSBondTensor; alg = Defaults.alg_orth()
    )
    if !_is_device_tensor(AC)
        Q_AC, _ = left_orth!(AC; alg = _resolve_orth_alg(alg, AC))
        Q_C, _ = left_orth!(C; alg = _resolve_orth_alg(alg, C))
        return mul!(AC, Q_AC, Q_C')
    end
    Q_AC, R_AC = left_orth!(AC; alg = _resolve_orth_alg(alg, AC))
    Q_C = nothing
    R_C = nothing
    out = nothing
    try
        Q_C, R_C = left_orth!(C; alg = _resolve_orth_alg(alg, C))
        out = mul!(AC, Q_AC, Q_C')
        return out
    finally
        # `R_AC`, `R_C`, `Q_AC`, `Q_C` are freshly allocated factorization outputs;
        # compute all alias flags before freeing anything, and never free anything that
        # may alias the caller's `AC`/`C` or the returned `out`.
        free_R_AC = !(_may_alias_conservative(Q_AC, R_AC) || _may_alias_conservative(AC, R_AC) ||
            _may_alias_conservative(out, R_AC))
        free_R_C = !isnothing(R_C) && !(_may_alias_conservative(Q_C, R_C) ||
            _may_alias_conservative(C, R_C) || _may_alias_conservative(out, R_C) ||
            _may_alias_conservative(R_AC, R_C))
        free_Q_AC = !(_may_alias_conservative(out, Q_AC) || _may_alias_conservative(AC, Q_AC))
        free_Q_C = !isnothing(Q_C) && !(_may_alias_conservative(out, Q_C) ||
            _may_alias_conservative(C, Q_C) || _may_alias_conservative(Q_AC, Q_C))
        free_R_AC && _free_temp_gpu_tensor!(R_AC)
        free_R_C && _free_temp_gpu_tensor!(R_C)
        free_Q_AC && _free_temp_gpu_tensor!(Q_AC)
        free_Q_C && _free_temp_gpu_tensor!(Q_C)
    end
end
function regauge!(AC::AbstractVector{<:GenericMPSTensor}, C::AbstractVector{<:MPSBondTensor}; kwargs...)
    for i in 1:length(AC)
        regauge!(AC[i], C[i]; kwargs...)
    end
    return AC
end
function regauge!(
        CL::MPSBondTensor, AC::GenericMPSTensor; alg = Defaults.alg_orth()
    )
    if !_is_device_tensor(AC)
        AC_tail = _transpose_tail(AC)
        _, Q_AC = right_orth!(AC_tail; alg = _resolve_orth_alg(alg, AC_tail))
        _, Q_C = right_orth!(CL; alg = _resolve_orth_alg(alg, CL))
        AR_tail = mul!(AC_tail, Q_C', Q_AC)
        return repartition!(AC, AR_tail)
    end
    AC_tail = _transpose_tail(AC)
    R_AC, Q_AC = right_orth!(AC_tail; alg = _resolve_orth_alg(alg, AC_tail))
    R_C = nothing
    Q_C = nothing
    AR_tail = nothing
    out = nothing
    try
        R_C, Q_C = right_orth!(CL; alg = _resolve_orth_alg(alg, CL))
        AR_tail = mul!(AC_tail, Q_C', Q_AC)
        out = repartition!(AC, AR_tail)
        return out
    finally
        _free_temp_tensors!((R_AC, R_C, Q_AC, Q_C, AC_tail, AR_tail), (AC, CL, out), DefaultAllocator())
    end
end
function regauge!(CL::AbstractVector{<:MPSBondTensor}, AC::AbstractVector{<:GenericMPSTensor}; kwargs...)
    for i in length(CL):-1:1
        regauge!(CL[i], AC[i]; kwargs...)
    end
    return CL
end
# fix ambiguity + error
regauge!(::MPSBondTensor, ::MPSBondTensor; kwargs...) = error("method ambiguity")
function regauge!(::AbstractVector{<:MPSBondTensor}, ::AbstractVector{<:MPSBondTensor}; kwargs...)
    return error("method ambiguity")
end

# Implementation
# --------------

function uniform_leftorth!(
        (AL, C), A, C₀, alg::LeftCanonical;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    C[end] = normalize!(C₀)
    tol = _clamp_tolgauge(alg.tol, scalartype(C₀))
    return with_verbosity(; alg.verbosity) do
        # initialize algorithm and temporary variables
        log = IterLog(alg)
        A_tail = _transpose_tail.(A) # pre-transpose A
        CA_tail = similar.(A_tail)  # pre-allocate workspace
        state = (; AL, C, A, A_tail, CA_tail, iter = 0, ϵ = Inf, timeroutput, backend, allocator)
        it = IterativeSolver(alg, state)
        @log_initialization loginit!(log, it.ϵ)

        # iteratively solve
        for (AL, C) in it
            iter, ϵ = it.iter, it.ϵ
            if ϵ <= tol
                @log_convergence logfinish!(log, iter, ϵ)
                return AL, C
            elseif iter > it.maxiter
                @log_nonconvergence logcancel!(log, iter, ϵ)
                return AL, C
            end
            @log_iteration logiter!(log, iter, ϵ)
        end
    end
end

function _gauge_diff_norm(C₀, C₁, C, iter::Int)
    is_dev = _is_device_tensor(C₀)
    if C₀ === C₁
        return zero(real(scalartype(C₀)))
    elseif iter > 0 && scalartype(C₀) === scalartype(C₁) &&
            space(C₀) == space(C₁) && !_may_alias_conservative(C, C₀)
        add!(C₀, C₁, -one(real(scalartype(C₀))))
        n = norm(C₀)
        is_dev && _free_temp_gpu_tensor!(C₀)
        return n
    end
    diff = C₀ - C₁
    n = norm(diff)
    is_dev && _free_temp_gpu_tensor!(diff)
    return n
end

function Base.iterate(it::IterativeSolver{<:LeftCanonical}, state::NamedTuple)
    timeroutput = state.timeroutput
    C₀ = @timeit timeroutput "gauge_eigsolve" gauge_eigsolve_step!(it, state)
    C₁ = @timeit timeroutput "gauge_orth" gauge_orth_step!(it, state)
    ϵ = oftype(state.ϵ, _gauge_diff_norm(C₀, C₁, state.C, state.iter))

    iter = state.iter + 1
    it.state = (;
        state.AL, state.C, state.A, state.A_tail, state.CA_tail, iter, ϵ, timeroutput,
        state.backend, state.allocator,
    )

    return (it.state.AL, it.state.C), it.state
end

function gauge_eigsolve_step!(it::IterativeSolver{<:LeftCanonical}, state)
    (; AL, C, A, iter, ϵ, backend, allocator) = state
    if iter ≥ it.eig_miniter
        alg_eigsolve = adapt_solver(
            it.alg_eigsolve; iter = 1, g_global = ϵ^2,
            tol_floor = _clamp_tolgauge(0.0, scalartype(C[end])),
        )
        _, vec, info = fixedpoint(
            flip(TransferMatrix(A, AL; backend, allocator)), C[end], :LM, alg_eigsolve, allocator
        )
        if !_is_device_tensor(C[end])
            _, C[end] = left_orth!(vec; alg = _resolve_orth_alg(it.alg_orth, vec))
        else
            old_c = C[end]
            Q_vec = nothing
            R_vec = nothing
            try
                Q_vec, R_vec = left_orth!(vec; alg = _resolve_orth_alg(it.alg_orth, vec))
                C[end] = R_vec
            finally
                res = info.residual isa Missing ? nothing : info.residual
                temps = iter > 0 ? (Q_vec, vec, res, R_vec, old_c) : (Q_vec, vec, res, R_vec)
                prot = iter > 0 ? (C[end], C) : (C[end], old_c, C)
                _free_temp_tensors!(temps, prot, DefaultAllocator())
            end
        end
    end
    return C[end]
end

function gauge_orth_step!(it::IterativeSolver{<:LeftCanonical}, state)
    (; AL, C, A_tail, CA_tail, backend, allocator) = state
    for i in 1:length(AL)
        # repartition!(A_tail[i], AL[i])
        mul!(CA_tail[i], C[i - 1], A_tail[i])
        repartition!(AL[i], CA_tail[i], One(), Zero(), backend, allocator)
        AL[i], C[i] = left_orth!(AL[i]; alg = _resolve_orth_alg(it.alg_orth, AL[i]))
    end
    normalize!(C[end])
    return C[end]
end

function uniform_rightorth!(
        (AR, C), A, C₀, alg::RightCanonical;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    C[end] = normalize!(C₀)
    tol = _clamp_tolgauge(alg.tol, scalartype(C₀))
    return with_verbosity(; alg.verbosity) do
        # initialize algorithm and temporary variables
        log = IterLog(alg)
        AC_tail = _similar_tail.(A) # pre-allocate workspace
        state = (; AR, C, A, AC_tail, iter = 0, ϵ = Inf, timeroutput, backend, allocator)
        it = IterativeSolver(alg, state)
        @log_initialization loginit!(log, it.ϵ)

        # iteratively solve
        for (AR, C) in it
            iter, ϵ = it.iter, it.ϵ
            if ϵ <= tol
                @log_convergence logfinish!(log, iter, ϵ)
                return AR, C
            elseif iter > it.maxiter
                @log_nonconvergence logcancel!(log, iter, ϵ)
                return AR, C
            end
            @log_iteration logiter!(log, iter, ϵ)
        end
    end
end

function Base.iterate(it::IterativeSolver{<:RightCanonical}, state::NamedTuple)
    timeroutput = state.timeroutput
    C₀ = @timeit timeroutput "gauge_eigsolve" gauge_eigsolve_step!(it, state)
    C₁ = @timeit timeroutput "gauge_orth" gauge_orth_step!(it, state)
    ϵ = oftype(state.ϵ, _gauge_diff_norm(C₀, C₁, state.C, state.iter))

    iter = state.iter + 1
    it.state = (; state.AR, state.C, state.A, state.AC_tail, iter, ϵ, timeroutput, state.backend, state.allocator)

    return (it.state.AR, it.state.C), it.state
end

function gauge_eigsolve_step!(it::IterativeSolver{<:RightCanonical}, state)
    (; AR, C, A, iter, ϵ, backend, allocator) = state
    if iter ≥ it.eig_miniter
        alg_eigsolve = adapt_solver(
            it.alg_eigsolve; iter = 1, g_global = ϵ^2,
            tol_floor = _clamp_tolgauge(0.0, scalartype(C[end])),
        )
        _, vec, info = fixedpoint(
            TransferMatrix(A, AR; backend, allocator), C[end], :LM, alg_eigsolve, allocator
        )
        if !_is_device_tensor(C[end])
            C[end], _ = right_orth!(vec; alg = _resolve_orth_alg(it.alg_orth, vec))
        else
            old_c = C[end]
            R_vec = nothing
            Q_vec = nothing
            try
                R_vec, Q_vec = right_orth!(vec; alg = _resolve_orth_alg(it.alg_orth, vec))
                C[end] = R_vec
            finally
                res = info.residual isa Missing ? nothing : info.residual
                temps = iter > 0 ? (Q_vec, vec, res, R_vec, old_c) : (Q_vec, vec, res, R_vec)
                prot = iter > 0 ? (C[end], C) : (C[end], old_c, C)
                _free_temp_tensors!(temps, prot, DefaultAllocator())
            end
        end
    end
    return C[end]
end

function gauge_orth_step!(it::IterativeSolver{<:RightCanonical}, state)
    (; A, AR, C, AC_tail, backend, allocator) = state
    for i in length(AR):-1:1
        AC = mul!(AR[i], A[i], C[i])   # use AR as temporary storage for A * C
        tmp = repartition!(AC_tail[i], AC, One(), Zero(), backend, allocator)
        C[i - 1], tmp = right_orth!(tmp; alg = _resolve_orth_alg(it.alg_orth, tmp))
        repartition!(AR[i], tmp, One(), Zero(), backend, allocator)  # TODO: avoid doing this every iteration
    end
    normalize!(C[end])
    return C[end]
end
