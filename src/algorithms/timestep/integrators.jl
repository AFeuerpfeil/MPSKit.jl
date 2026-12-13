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
_eval_x(f, x) = Base.Fix1(f, x)

function integrate(
        f, y₀, t::Number, dt::Number, alg::Union{Arnoldi, Lanczos};
        imaginary_evolution::Bool = false
    )
    return integrate(f, y₀, t, dt, alg, DefaultAllocator(); imaginary_evolution)
end

function integrate(
        f, y₀, t::Number, dt::Number, alg::Union{Arnoldi, Lanczos}, scratch;
        imaginary_evolution::Bool = false
    )
    dt′ = imaginary_evolution ? -dt : -1im * dt
    f_cached = _with_cached_cutensor(f, y₀)
    f_t = _eval_t(f_cached, t + dt / 2)
    f_run, owned = if Defaults.graph_capture_enabled()
        op_gc = graph_captured_operator(f_t, y₀)
        op_gc, op_gc !== f_t
    else
        f_t, false
    end
    y, convhist = try
        if scratch isa BufferAllocator && !_is_graph_captured(f_run)
            with_scratch(scratch) do
                exponentiate(
                    ScratchOutputOperator(f_run, scratch, scratch_outputs(alg)),
                    dt′, y₀, alg
                )
            end
        else
            exponentiate(f_run, dt′, y₀, alg)
        end
    finally
        owned && release!(f_run)
    end
    convhist.converged == 0 &&
        @warn "integrator failed to converge: normres = $(convhist.normres)"
    return y
end
