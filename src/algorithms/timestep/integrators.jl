"""
    integrate(f, y₀, t, dt, alg) -> y

Integrate the differential equation ``i dy/dt = f(y, t)`` over a time step `dt` starting from
``y(t₀)=y₀``, using the provided algorithm.

# Arguments

- `f`: driving function
- `y₀`: object to integrate
- `t::Number`: starting time of time-step
- `dt::Number`: time-step magnitude
- `alg`: integration scheme
"""
function integrate end

# default for things that are callable on two arguments
_eval_t(f, t::Number) = Base.Fix2(f, t)
_eval_t(f::DerivativeOperator, ::Number) = f
_eval_t(f::UntimedOperator{<:DerivativeOperator}, ::Number) = f
_eval_t(f::TimedOperator{<:DerivativeOperator}, t::Number) = MultipliedOperator(f.op, f.f(t))
function _eval_t(f::LazySum{<:DerivativeOrMultiplied}, t::Number)
    ops = map(o -> _eval_t(o, t), f.ops)
    return eltype(ops) <: DerivativeOrMultiplied ?
        LazySum(ops) :
        LazySum{DerivativeOrMultiplied}(ops)
end
_eval_x(f, x) = Base.Fix1(f, x)

# Raise untouched default solver tolerances for lower-precision states (e.g. Float32) so
# Krylov integration does not stall below machine precision.
function _precision_integrator(integrator::Union{Lanczos, Arnoldi}, x)
    T = real(scalartype(x))
    T === Float64 && return integrator
    # Compare against defaults with `basis` reset to `KrylovDefaults.basis` so a custom basis
    # spec does not disable the precision floor.
    cmp = hasproperty(integrator, :basis) ?
        (Accessors.@set integrator.basis = KrylovKit.KrylovDefaults.basis) : integrator
    (cmp == Defaults.alg_expsolve() || cmp == Defaults.alg_expsolve(; ishermitian = false)) ||
        return integrator
    tol = max(integrator.tol, Defaults.default_tol(T))
    tol == integrator.tol && return integrator
    return Accessors.@set integrator.tol = tol
end
_precision_integrator(integrator, x) = integrator

function integrate(
        f, y₀, t::Number, dt::Number, alg::Union{Arnoldi, Lanczos};
        imaginary_evolution::Bool = false
    )
    return integrate(f, y₀, t, dt, alg, _default_scratch(f); imaginary_evolution)
end

# Single-site / bond exponential solves (`TDVP`) typically converge in 3–8 matvecs on a
# single-use local operator, where CUDA Graph capture/instantiation overhead outweighs replay
# savings. Skip graph capture for 1-site/bond `integrate` and short single-cycle budgets while
# preserving graph capture for multi-cycle 2-site (`TDVP2`) solves and all `DMRG`/`DMRG2` solves.
@inline function _worth_integrate_graph_capture(y₀, alg::Union{Arnoldi, Lanczos})
    (y₀ isa MPSTensor || y₀ isa MPSBondTensor) && return false
    return !(alg.maxiter == 1 && alg.krylovdim <= 20)
end
@inline _worth_integrate_graph_capture(y₀, alg) = !(y₀ isa MPSTensor || y₀ isa MPSBondTensor)

function _integrate_dt(
        f, y₀, t::Number, dt::Number, dt′, alg::Union{Arnoldi, Lanczos}, scratch
    )
    alg′ = _precision_integrator(alg, y₀)
    f_t = _eval_t(f, t + dt / 2)
    y, convhist = _with_krylov_context(
        f_t, y₀, alg′;
        scratch, extra_scalars = (dt′,),
        graph_capture = _worth_integrate_graph_capture(y₀, alg′),
    ) do op, y_k
        exponentiate(op, dt′, y_k, alg′)
    end
    convhist.converged == 0 &&
        @warn "integrator failed to converge: normres = $(convhist.normres)"
    return y
end

function integrate(
        f, y₀, t::Number, dt::Number, alg::Union{Arnoldi, Lanczos}, scratch;
        imaginary_evolution::Bool = false
    )
    if imaginary_evolution
        return _integrate_dt(f, y₀, t, dt, -dt, alg, scratch)
    else
        return _integrate_dt(f, y₀, t, dt, -1im * dt, alg, scratch)
    end
end
