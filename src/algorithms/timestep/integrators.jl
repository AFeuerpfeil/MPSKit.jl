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
            f_scr = ScratchOutputOperator(f_run, scratch, scratch_outputs(alg))
            f_krylov, y_krylov = _wrap_krylov_problem(f_scr, y₀)
            with_scratch(scratch) do
                y_out, info_out = exponentiate(f_krylov, dt′, y_krylov, alg)
                _unwrap_krylov_vec(y_out), _unwrap_krylov_vec(info_out)
            end
        else
            f_krylov, y_krylov = _wrap_krylov_problem(f_run, y₀)
            y_out, info_out = exponentiate(f_krylov, dt′, y_krylov, alg)
            _unwrap_krylov_vec(y_out), _unwrap_krylov_vec(info_out)
        end
    finally
        owned && release!(f_run)
    end
    convhist.converged == 0 &&
        @warn "integrator failed to converge: normres = $(convhist.normres)"
    return y
end
