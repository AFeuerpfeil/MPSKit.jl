"""
    time_evolve(ψ₀, H, t_span, alg, [envs]; kwargs...) -> (ψ, envs, info)
    time_evolve!(ψ₀, H, t_span, alg, [envs]; kwargs...) -> (ψ₀, envs, info)

Time-evolve the initial state `ψ₀` with Hamiltonian `H` over a given time span by stepping
through each of the time points obtained by iterating t_span.

# Arguments

- `ψ₀::AbstractMPS`: initial state
- `H::AbstractMPO`: operator that generates the time evolution (can be time-dependent).
- `t_span::AbstractVector{<:Number}`: time points over which the time evolution is stepped
- `alg`: algorithm to use for the time evolution, e.g. [`TDVP`](@ref) or [`TDVP2`](@ref).
- `envs`: MPS environment manager

# Keyword Arguments

- `verbosity::Int = 0`: verbosity level for logging
- `imaginary_evolution::Bool = false`: if true, the time evolution is done with an imaginary time step
    instead, (i.e. ``\\exp(-Hdt)`` instead of ``\\exp(-iHdt)``). This can be useful to compute the
    ground state of a Hamiltonian, or to compute finite-temperature properties of a system.
- `normalize::Bool = false`: if true, the state is renormalized after every step, which can be useful
    to retain numerical stability when the norm loss is not information that is needed.

# Returns

- `ψ`: the time-stepped state
- `envs`: the updated environment manager
- `info::AlgorithmInfo`: `numiter`, the number of steps taken, and for an algorithm that
    truncates `truncation_errors`, holding the per-bond truncation errors of every step as reported
    by [`timestep`](@ref), one vector per step. See [`AlgorithmInfo`](@ref) and
    [Time evolution accuracy](@ref) in the manual for what this does not measure.

The largest truncation error of each step is logged at `verbosity ≥ 3`, and that of the whole
evolution at `verbosity ≥ 2`.
"""
function time_evolve end, function time_evolve! end

# Internal state of `time_evolve`
struct TimeEvolveState{S, O, E, T, F, K, P}
    mps::S
    operator::O
    envs::E
    iter::Int
    t_span::T
    stepper::F
    kwargs::K
    step::P
    owns_envs::Bool
end

# one iteration is a single time step followed by `finalize`, which receives the step's start time
function Base.iterate(
        it::IterativeSolver{<:Any, <:TimeEvolveState}, state::TimeEvolveState,
        step_alloc::Union{Nothing, Base.RefValue{Any}} = nothing
    )
    state.iter >= length(state.t_span) - 1 && return nothing
    iter = state.iter + 1
    t = state.t_span[iter]
    dt = state.t_span[iter + 1] - t

    ψ, envs, info, step = _evolve_step(it.alg, state, t, dt, step_alloc)
    ψ, envs = it.finalize(t, ψ, state.operator, envs)::Tuple{typeof(ψ), typeof(envs)}

    it.state = TimeEvolveState(
        ψ, state.operator, envs, iter, state.t_span, state.stepper, state.kwargs, step,
        state.owns_envs
    )
    return (ψ, envs, info), it.state
end

# only the first step copies the state, if `stepper` is `timestep`
function _evolve_step(alg, state::TimeEvolveState, t, dt, step_alloc = nothing)
    (; imaginary_evolution, normalize) = state.kwargs
    H = state.operator
    step = if isnothing(state.step)
        ψ, envs = state.stepper === timestep ?
            _timestep_copy(
                state.mps, H, (state.envs,),
                _promotes_to_complex(state.mps, H, dt, alg; imaginary_evolution);
                release_old = state.owns_envs
            ) : (state.mps, state.envs)
        TimeStepState(ψ, H, envs, t, dt; imaginary_evolution, normalize)
    else
        TimeStepState(
            state.mps, H, state.envs, t, dt; imaginary_evolution, normalize,
            state.step.scheduler, state.step.allocator,
        )
    end
    isnothing(step_alloc) || (step_alloc[] = step.allocator)
    step = _timestep!(alg, step)
    isnothing(step_alloc) || (step_alloc[] = step.allocator)
    return step.mps, step.envs, _step_info(step), step
end

for (timestep, time_evolve) in zip((:timestep, :timestep!), (:time_evolve, :time_evolve!))
    @eval function $time_evolve(
            ψ, H, t_span::AbstractVector{<:Number}, alg;
            verbosity::Int = 0, imaginary_evolution::Bool = false, normalize::Bool = false
        )
        envs = algorithm_environments(ψ, H, ψ)
        state = TimeEvolveState(
            ψ, H, envs, 0, t_span, $timestep, (; imaginary_evolution, normalize), nothing, true
        )
        return _time_evolve(alg, state; verbosity)
    end
    @eval function $time_evolve(
            ψ, H, t_span::AbstractVector{<:Number}, alg, envs;
            verbosity::Int = 0, imaginary_evolution::Bool = false, normalize::Bool = false
        )
        state = TimeEvolveState(
            ψ, H, envs, 0, t_span, $timestep, (; imaginary_evolution, normalize), nothing, false
        )
        return _time_evolve(alg, state; verbosity)
    end
end

function _time_evolve(alg, state::TimeEvolveState; verbosity::Int)
    log = IterLog(alg)
    t_span = state.t_span
    result = Ref{Tuple{Any, Any, AlgorithmInfo}}()
    # `invokelatest` acts as an inference/inlining barrier: the heavy `_time_evolve_body` is not
    # inferred into the `with_verbosity` wrapper chain (`withlevel`/`task_local_storage`), which
    # avoids recompiling that chain together with the algorithm body (TTFX).
    with_verbosity(; verbosity) do
        result[] = Base.invokelatest(_time_evolve_body, alg, state, log, t_span)
        return nothing
    end
    return result[]
end

@noinline function _time_evolve_body(alg, state::TimeEvolveState, log, t_span)
    @log_initialization loginit!(log, 0.0, first(t_span))
    if length(t_span) <= 1
        @log_convergence logfinish!(log, length(t_span), 0.0, t_span[end])
        return state.mps, state.envs, AlgorithmInfo(; numiter = length(t_span) - 1, truncation_errors = nothing)
    end
    # Run the first step separately so subsequent steps use a concrete `IterativeSolver`
    # even when step 1 promotes a real state to complex.
    it0 = IterativeSolver{typeof(alg), TimeEvolveState}(alg, state)
    step_alloc = Ref{Any}(nothing)
    return try
        next = iterate(it0, state, step_alloc)
        if isnothing(next)
            @log_convergence logfinish!(log, length(t_span), 0.0, t_span[end])
            return it0.state.mps, it0.state.envs, AlgorithmInfo(; numiter = length(t_span) - 1, truncation_errors = nothing)
        end
        (_, _, info_step1), state1 = next
        if haskey(info_step1, :truncation_errors)
            errs1 = [info_step1.truncation_errors]
            ϵ_max = Float64(maximum(info_step1.truncation_errors; init = 0.0))
        else
            errs1 = nothing
            ϵ_max = 0.0
        end
        @log_iteration logiter!(log, state1.iter, ϵ_max, t_span[state1.iter])
        _time_evolve_rest(alg, state1, log, t_span, errs1, ϵ_max)
    finally
        isnothing(step_alloc[]) || _release_allocator!(step_alloc[])
    end
end

function _time_evolve_rest(
        alg, state1::S, log, t_span, truncation_errors, ϵ_max::Float64
    ) where {S <: TimeEvolveState}
    it = IterativeSolver{typeof(alg), S}(alg, state1)
    while true
        next = iterate(it, it.state)
        isnothing(next) && break
        (_, _, info_step), _ = next
        # the log shows the largest per-bond error, or zero for a non-truncating algorithm
        ϵ_step = 0.0
        if haskey(info_step, :truncation_errors) && !isnothing(truncation_errors)
            push!(truncation_errors, info_step.truncation_errors)
            ϵ_step = Float64(maximum(info_step.truncation_errors; init = 0.0))
        end
        ϵ_max = max(ϵ_max, ϵ_step)
        @log_iteration logiter!(log, it.iter, ϵ_step, t_span[it.iter])
    end
    @log_convergence logfinish!(log, length(t_span), ϵ_max, t_span[end])
    info = AlgorithmInfo(;
        numiter = length(t_span) - 1,
        truncation_errors = isnothing(truncation_errors) ? nothing : copy(truncation_errors)
    )
    return it.state.mps, it.state.envs, info
end

"""
    timestep(ψ₀, H, t, dt, alg, [envs]; kwargs...) -> (ψ, envs, info)
    timestep!(ψ₀, H, t, dt, alg, [envs]; kwargs...) -> (ψ₀, envs, info)

Time-step the state `ψ₀` with Hamiltonian `H` over a given time step `dt` at time `t`,
solving the Schroedinger equation: ``i ∂ψ/∂t = H ψ``.

# Arguments

- `ψ₀::AbstractMPS`: initial state
- `H::AbstractMPO`: operator that generates the time evolution (can be time-dependent).
- `t::Number`: starting time of time-step
- `dt::Number`: time-step magnitude
- `alg`: algorithm to use for the time evolution, e.g. [`TDVP`](@ref) or [`TDVP2`](@ref).
- `envs`: MPS environment manager

# Keyword Arguments

- `imaginary_evolution::Bool = false`: if true, the time evolution is done with an imaginary time step
    instead, (i.e. ``\\exp(-Hdt)`` instead of ``\\exp(-iHdt)``). This can be useful to compute the
    ground state of a Hamiltonian, or to compute finite-temperature properties of a system.
- `normalize::Bool = false`: if true, the state is renormalized after every step, which can be useful
    to retain numerical stability when the norm loss is not information that is needed.

# Returns

- `ψ`: the time-stepped state
- `envs`: the updated environment manager
- `info::AlgorithmInfo`: what the step truncated (see below)

# Truncation error

A finite-system step sweeps over every bond twice, and `info.truncation_errors[i]` is the
truncation error of the last cut made at bond `i`, i.e. of the second half-sweep.
The entries are non-zero only for algorithms that truncate ([`TDVP2`](@ref), [`BUG`](@ref) with a
`trunc`, and [`TDVP`](@ref) with a bond expansion), and exactly `0` for a step that happened to
discard nothing. Infinite one-site [`TDVP`](@ref) never truncates and reports no
`truncation_errors` at all. Neither case means the step was exact, but rather that this particular
source of error is either absent or idle.

See [`AlgorithmInfo`](@ref) for the entries, and [Time evolution accuracy](@ref) in the manual
for the other error sources.

# Examples

Real-time evolution of the `|+···+⟩` product state under a transverse field `H = ∑ Zₖ`.
Each spin precesses independently, so `⟨Xₖ(t)⟩ = cos(2t)`; after a step `dt = 0.1` this is
`cos(0.2) ≈ 0.980067`. The initial state must be complex, since real-time evolution
multiplies by `-i`:

```jldoctest
julia> X = TensorMap(ComplexF64[0 1; 1 0], ℂ^2, ℂ^2);

julia> Z = TensorMap(ComplexF64[1 0; 0 -1], ℂ^2, ℂ^2);

julia> ψ₀ = FiniteMPS(ones(ComplexF64, (ℂ^2)^4));

julia> H = FiniteMPOHamiltonian(fill(ℂ^2, 4), ((i,) => Z for i in 1:4));

julia> ψ, envs = timestep(ψ₀, H, 0.0, 0.1, TDVP());

julia> round(real(expectation_value(ψ, 2 => X)); digits = 6)
0.980067
```
"""
function timestep end, function timestep! end

function timestep!(
        ψ::AbstractFiniteMPS, H, t::Number, dt::Number, alg,
        envs::AbstractMPSEnvironments = environments(ψ, H, ψ);
        imaginary_evolution::Bool = false, normalize::Bool = false,
        timeroutput = NoTimerOutput()
    )
    Defaults._refresh_config_if_env_changed!()
    state = TimeStepState(ψ, H, envs, t, dt; imaginary_evolution, normalize, timeroutput)
    return try
        state = _timestep!(alg, state)
        state.mps, state.envs, _step_info(state)
    finally
        _release_allocator!(state.allocator)
    end
end

function timestep(
        ψ::Union{AbstractFiniteMPS, InfiniteMPS}, H, time::Number, timestep::Number,
        alg, envs::AbstractMPSEnvironments...;
        imaginary_evolution::Bool = false, normalize::Bool = false, kwargs...
    )
    Defaults._refresh_config_if_env_changed!()
    promote = _promotes_to_complex(ψ, H, timestep, alg; imaginary_evolution)
    ψ′, envs′ = _timestep_copy(ψ, H, envs, promote)
    return timestep!(ψ′, H, time, timestep, alg, envs′; imaginary_evolution, normalize, kwargs...)
end

# Copy of `ψ` to step out of place, promoted to complex when the evolution leaves the reals,
# together with environments for that copy.
function _timestep_copy(ψ, H, envs, promote::Bool; release_old::Bool = false)
    ψ′ = promote ? complex(ψ) : copy(ψ)
    if length(envs) != 0 && promote
        old_env = only(envs)
        @warn "Currently cannot reuse real environments for complex evolution"
        envs′ = environments(ψ′, H, ψ′; storage = environment_storage(envs))
        release_old && release_environments!(old_env)
    elseif length(envs) == 1
        envs′ = only(envs)
    else
        @assert length(envs) == 0 "Invalid signature"
        envs′ = algorithm_environments(ψ′, H, ψ′)
    end
    return ψ′, envs′
end

@doc """
    make_time_mpo(H::MPOHamiltonian, dt::Number, alg; kwargs...) -> O::MPO

Construct an `MPO` that approximates ``\\exp(-iHdt)``.

# Keyword Arguments

- `imaginary_evolution::Bool = false`: if true, the time evolution is done with an imaginary time step
    instead, (i.e. ``\\exp(-Hdt)`` instead of ``\\exp(-iHdt)``). This can be useful to compute the
    ground state of a Hamiltonian, or to compute finite-temperature properties of a system.
""" make_time_mpo
