# Internal state of the finite DMRG/DMRG2 approximation, where `ϵ` is the largest relative
# local change of the last sweep
struct ApproximateState{S, O, E, A}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::Float64
    allocator::A
end

function approximate!(
        ψ::AbstractFiniteMPS, Oϕ, alg::Union{DMRG, DMRG2},
        envs = algorithm_environments(ψ, _environment_args(Oϕ)...)
    )
    allocator = default_allocator(ψ, SerialScheduler())
    log = IterLog(alg)
    it = IterativeSolver(alg, ApproximateState(ψ, Oϕ, envs, 0, 2 * alg.tol, allocator))

    try
        with_verbosity(; alg.verbosity) do
            @log_initialization loginit!(log, it.ϵ)
            for (_, _, ϵ) in Iterators.take(it, alg.maxiter)
                if ϵ <= alg.tol && it.iter >= alg.miniter
                    @log_convergence logfinish!(log, it.iter, ϵ)
                    break
                elseif it.iter == alg.maxiter
                    @log_nonconvergence logcancel!(log, it.iter, ϵ)
                else
                    @log_iteration logiter!(log, it.iter, ϵ)
                end
            end
        end
    finally
        _release_allocator!(allocator)
    end

    state = it.state
    info = AlgorithmInfo(; converged = state.ϵ <= alg.tol, localchange = state.ϵ, numiter = state.iter)
    return state.mps, state.envs, info
end

function Base.iterate(it::IterativeSolver{<:Union{DMRG, DMRG2}}, state::ApproximateState)
    iter = state.iter + 1
    state = setproperties(state; ϵ = 0.0)
    state = sweep!(it, state, Val(:right), iter)
    state = sweep!(it, state, Val(:left), iter)
    compact_environments!(state.envs; release_retired = true)
    ψ, envs = it.finalize(
        iter, state.mps, state.operator, state.envs
    )::Tuple{typeof(state.mps), typeof(state.envs)}
    it.state = setproperties(state; mps = ψ, envs, iter)
    return (ψ, envs, state.ϵ), it.state
end

function sweep!(it::IterativeSolver{<:DMRG2}, state::ApproximateState, direction, iter)
    fwd, bwd = sweep_ranges(it.alg, state.mps)
    sites = direction === Val(:right) ? fwd : bwd
    ψ, Oϕ, envs, ϵ = state.mps, state.operator, state.envs, state.ϵ
    target_ket = Oϕ isa Tuple ? Oϕ[end] : Oϕ
    ctx = (target_ket === ψ || target_ket isa AbstractFiniteMPS) ?
        _finite_sweep_free_ctx(ψ, envs, target_ket === ψ ? () : _finite_state_slots(target_ket)) :
        nothing
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    for pos in sites
        AC2′ = AC2_projection(pos, ψ, Oϕ, envs; it.alg.backend, state.allocator)
        al, c, ar, = svd_trunc!(AC2′, _resolve_svd_alg(inner_alg_gauge(it.alg), AC2′))
        if ctx !== nothing
            _free_temps_gpu_local!((AC2′,), ctx.seen, ctx.fixed_ids, (al, c, ar))
        elseif is_dev
            _free_non_aliasing_gpu_tensor!(AC2′, al, c, ar)
        end

        old_ac = ψ.AC[pos]
        old_ar = ψ.AR[pos + 1]
        ar_tail = _transpose_tail(old_ar)
        AC2 = old_ac * ar_tail
        alc = al * c
        rec = alc * ar
        diff = rec - AC2
        ϵ = max(ϵ, norm(diff) / norm(AC2))

        cc = complex(c)
        ar_front = _transpose_front(ar)
        ψ.AC[pos] = (al, cc)
        ψ.AC[pos + 1] = (cc, ar_front)
        if ctx !== nothing
            if !ctx.nonlocal
                _free_temps_gpu_local!(
                    (ar_tail, AC2, alc, rec, diff, ar, c, old_ac, old_ar),
                    ctx.seen, ctx.fixed_ids, (), ctx.mutable_arrays, pos - 2, pos + 3,
                )
            else
                _free_temps_gpu_local!(
                    (AC2, alc, rec, diff, ar, c),
                    ctx.seen, ctx.fixed_ids, (al, cc, ar_front),
                )
            end
        end
        release_outdated_halves!(envs, ψ, direction, pos)
    end
    return setproperties(state; mps = ψ, ϵ)
end

function sweep!(it::IterativeSolver{<:DMRG}, state::ApproximateState, direction, iter)
    fwd, bwd = sweep_ranges(it.alg, state.mps)
    sites = direction === Val(:right) ? fwd : bwd
    ψ, Oϕ, envs, ϵ = state.mps, state.operator, state.envs, state.ϵ
    target_ket = Oϕ isa Tuple ? Oϕ[end] : Oϕ
    ctx = (target_ket === ψ || target_ket isa AbstractFiniteMPS) ?
        _finite_sweep_free_ctx(ψ, envs, target_ket === ψ ? () : _finite_state_slots(target_ket)) :
        nothing
    for pos in sites
        AC′ = AC_projection(pos, ψ, Oϕ, envs; it.alg.backend, state.allocator)
        AC = ψ.AC[pos]
        diff = AC′ - AC
        ϵ = max(ϵ, norm(diff) / norm(AC′))

        ψ.AC[pos] = AC′
        if ctx !== nothing
            if !ctx.nonlocal
                _free_temps_gpu_local!(
                    (diff, AC), ctx.seen, ctx.fixed_ids, (), ctx.mutable_arrays, pos - 2, pos + 2,
                )
            else
                _free_temps_gpu_local!((diff,), ctx.seen, ctx.fixed_ids, (AC′,))
            end
        end
        release_outdated_halves!(envs, ψ, direction, pos)
    end
    return setproperties(state; mps = ψ, ϵ)
end
