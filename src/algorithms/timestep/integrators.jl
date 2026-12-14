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

function integrate(
        f, y₀, t::Number, dt::Number, alg::Union{Arnoldi, Lanczos};
        imaginary_evolution::Bool = false
    )
    return integrate(f, y₀, t, dt, alg, _default_scratch(f); imaginary_evolution)
end

function integrate(
        f, y₀, t::Number, dt::Number, alg::Union{Arnoldi, Lanczos}, scratch;
        imaginary_evolution::Bool = false
    )
    dt′ = imaginary_evolution ? -dt : -1im * dt
    f_t = _eval_t(f, t + dt / 2)
    y, convhist = _with_krylov_context(f_t, y₀, alg; scratch, extra_scalars = (dt′,)) do op, y_k
        exponentiate(op, dt′, y_k, alg)
    end
    convhist.converged == 0 &&
        @warn "integrator failed to converge: normres = $(convhist.normres)"
    return y
end
