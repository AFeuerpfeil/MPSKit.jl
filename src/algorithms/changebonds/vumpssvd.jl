"""
$(TYPEDEF)

An algorithm that uses a two-site update step to change the bond dimension of a state.

!!! note
    [`changebonds!`](@ref) updates both the state and environments in place to avoid stacking
    multiple environment sets in memory (especially for 1-site unit cells, which temporarily
    expand to 2 sites).

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`changebonds`](@ref).
"""
@kwdef struct VUMPSSvdCut{B} <: Algorithm
    "algorithm used for gauging the `InfiniteMPS`"
    alg_gauge = Defaults.alg_gauge(; dynamic_tols = false)

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve = Defaults.alg_eigsolve(; dynamic_tols = false)

    "algorithm used for the singular value decomposition"
    alg_svd = Defaults.alg_svd()

    "algorithm used for [truncation](@extref MatrixAlgebraKit.TruncationStrategy) of the two-site update"
    trunc::TruncationStrategy

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref). Applies when building `AC2`/`C` derivative operators before `fixedpoint`"
    prepare::Symbol = Defaults.prepare_mode()

    function VUMPSSvdCut(
            alg_gauge, alg_eigsolve, alg_svd, trunc::TruncationStrategy,
            backend::B, prepare::Symbol = Defaults.prepare_mode()
        ) where {B}
        Defaults._parse_prepare_mode(prepare, "prepare")
        return new{B}(alg_gauge, alg_eigsolve, alg_svd, trunc, backend, prepare)
    end
end

function _vumpssvd_1(
        state::InfiniteMPS, H, alg::VUMPSSvdCut, envs, envs_policy::Symbol;
        mutate_envs_inplace::Bool, invalidate_on_none::Bool
    )
    # the unitcell==1 case is unique, because there you have a self-consistency condition.
    # `envs` is never read here — only its storage is preserved. Release early when mutating
    # in place so the old 1-site `envs` does not coexist with the 2-site `nenvs` (basic
    # exception guarantee: on throw, `envs` is cleanly released and must be recalculated).
    storage = environment_storage(envs)
    if mutate_envs_inplace
        envs_policy === :reuse_inplace && _check_reuse_inplace_supported(envs)
        _release_changebonds_envs!(envs)
    else
        isnothing(envs) || _clear_env_dev_caches!(envs)
    end

    # expand the one site to two sites
    nstate = InfiniteMPS(repeat(state.AL, 2))
    nH = repeat(H, 2)
    nenvs = environments(nstate, nH, nstate; alg.backend, storage)
    collapsed = nothing
    try
        # skip the trailing 2-site environment rebuild: it is discarded before collapsing to 1 site
        nstate, nenvs = _vumpssvd_n(
            nstate, nH, alg, nenvs, :none;
            mutate_envs_inplace = true, invalidate_on_none = true
        )

        D1 = left_virtualspace(nstate, 1)
        D2 = left_virtualspace(nstate, 2)

        # collapse back to 1 site (2-arg SvdCut needs no environments)
        if D2 != D1
            cut_alg = SvdCut(; alg.alg_svd, trunc = truncspace(infimum(D1, D2)))
            old_nstate = nstate
            nstate = changebonds(old_nstate, cut_alg)
            _free_owned_mps!(old_nstate, nstate, state)
        end

        collapsed = InfiniteMPS(
            [nstate.AL[1]], nstate.C[1]; alg.alg_gauge.tol, alg.alg_gauge.maxiter
        )
    finally
        _release_changebonds_envs!(nenvs)
        _free_owned_mps!(nstate, collapsed, state)
    end

    envs′ = _finish_changebonds_envs(collapsed, H, envs, envs_policy; alg.backend, invalidate_on_none)
    return collapsed, envs′
end

function _vumpssvd_n(
        state::InfiniteMPS, H, alg::VUMPSSvdCut, envs, envs_policy::Symbol;
        mutate_envs_inplace::Bool, invalidate_on_none::Bool
    )
    allocator = default_allocator(state, SerialScheduler())
    L = length(state)
    caller_state = state
    cur_envs = envs
    owns_cur_envs = false
    envs_mutated = false
    try
        for loc in 1:L
            AC2 = nothing
            nAC2 = nothing
            nC2 = nothing
            AL1 = nothing
            S = nothing
            V = nothing
            AC = nothing
            QAC = nothing
            RAC = nothing
            QC = nothing
            RC = nothing
            dom_map = nothing
            AL2 = nothing
            new_state = nothing
            try
                @plansor AC2[-1 -2; -3 -4] := state.AC[loc][-1 -2; 1] * state.AR[loc + 1][1 -4; -3]

                Hac2 = AC2_hamiltonian(loc, state, H, state, cur_envs; alg.prepare, alg.backend, allocator)
                _, nAC2 = fixedpoint(Hac2, AC2, :SR, alg.alg_eigsolve, allocator)

                Hc = C_hamiltonian(loc + 1, state, H, state, cur_envs; alg.prepare, alg.backend, allocator)
                _, nC2 = fixedpoint(Hc, state.C[loc + 1], :SR, alg.alg_eigsolve, allocator)

                # svd ac2, get new AL1 and S, V ---> AC
                AL1, S, V = svd_trunc!(nAC2; trunc = alg.trunc, alg = _resolve_svd_alg(alg.alg_svd, nAC2, alg.trunc))
                @plansor AC[-1 -2; -3] := S[-1; 1] * V[1; -3 -2]

                # find AL2 from AC and C as in vumps paper
                QAC, RAC = qr_compact(AC; alg = _resolve_orth_alg(Defaults.alg_orth(), AC))
                QC, RC = qr_compact(nC2; alg = _resolve_orth_alg(Defaults.alg_orth(), nC2))
                dom_map = isometry(storagetype(QC), domain(QC), domain(QAC))

                @plansor AL2[-1 -2; -3] := QAC[-1 -2; 1] * conj(dom_map[2; 1]) * conj(QC[-3; 2])

                # make a new state using the updated A's
                copied = copy(state.AL)
                copied[loc] = AL1
                copied[loc + 1] = AL2
                new_state = InfiniteMPS(copied; alg.alg_gauge.tol, alg.alg_gauge.maxiter)
            finally
                if _is_device_storage(TensorKit.storagetype(state))
                    protected = _collect_assigned_mps_tensors!(Any[], state)
                    isnothing(new_state) || _collect_assigned_mps_tensors!(protected, new_state)
                    seen = IdDict{Any, Nothing}()
                    for t in (AL2, dom_map, RC, QC, RAC, QAC, AC, V, S, AL1, nC2, nAC2, AC2)
                        isnothing(t) || _free_non_aliasing_gpu_tensor_dedup!(t, (protected,), seen)
                    end
                end
            end

            prev_state = state
            state = new_state
            prev_state !== caller_state && _free_owned_mps!(prev_state, state, caller_state)

            if loc < L
                if owns_cur_envs || mutate_envs_inplace
                    cur_envs === envs && _check_reuse_inplace_supported(cur_envs)
                    cur_envs === envs && (envs_mutated = true)
                    cur_envs = _finish_changebonds_envs(
                        state, H, cur_envs, :reuse_inplace; alg.backend
                    )
                else
                    _clear_env_dev_caches!(cur_envs)
                    cur_envs = environments(
                        state, H, state; alg.backend, storage = environment_storage(cur_envs)
                    )
                    owns_cur_envs = true
                end
            else
                if owns_cur_envs
                    if envs_policy === :none
                        _release_changebonds_envs!(cur_envs)
                    else
                        cur_envs = _finish_changebonds_envs(
                            state, H, cur_envs, :reuse_inplace; alg.backend
                        )
                    end
                else
                    cur_envs = _finish_changebonds_envs(
                        state, H, cur_envs, envs_policy; alg.backend, invalidate_on_none
                    )
                end
            end
        end
        return state, cur_envs
    catch
        state !== caller_state && _free_owned_mps!(state, caller_state)
        if owns_cur_envs || (envs_mutated && cur_envs === envs)
            _release_changebonds_envs!(cur_envs)
        end
        rethrow()
    end
end

function changebonds(state::InfiniteMPS, H, alg::VUMPSSvdCut; envs_policy::Symbol = :build)
    _validate_envs_policy(envs_policy)
    if length(state) == 1
        return _vumpssvd_1(
            state, H, alg, nothing, envs_policy;
            mutate_envs_inplace = false, invalidate_on_none = false
        )
    end
    tmp_envs = environments(state, H, state; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ?
        (tmp_envs isa LazyLincoCache ? :build : :reuse_inplace) : envs_policy
    mutate_tmp = (inner_policy !== :build)
    return try
        new_state, envs′ = _vumpssvd_n(
            state, H, alg, tmp_envs, inner_policy;
            mutate_envs_inplace = mutate_tmp, invalidate_on_none = true
        )
        envs′ !== tmp_envs && _release_changebonds_envs!(tmp_envs)
        new_state, envs′
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds(
        state::InfiniteMPS, H, alg::VUMPSSvdCut, envs;
        envs_policy::Symbol = _default_envs_policy(state, envs)
    )
    _validate_envs_policy(envs_policy)
    mutate_envs_inplace = (envs_policy === :reuse_inplace)
    return length(state) == 1 ?
        _vumpssvd_1(
            state, H, alg, envs, envs_policy;
            mutate_envs_inplace, invalidate_on_none = false
        ) :
        _vumpssvd_n(
            state, H, alg, envs, envs_policy;
            mutate_envs_inplace, invalidate_on_none = false
        )
end

function changebonds!(state::InfiniteMPS, H, alg::VUMPSSvdCut; envs_policy::Symbol = :reuse_inplace)
    _validate_envs_policy(envs_policy)
    if length(state) == 1
        new_state, envs = _vumpssvd_1(
            state, H, alg, nothing, envs_policy;
            mutate_envs_inplace = false, invalidate_on_none = true
        )
        _assign_mps_tensors!(state, new_state)
        return state, envs
    end
    tmp_envs = environments(state, H, state; storage = MemoryStorage(), alg.backend)
    inner_policy = envs_policy === :build ?
        (tmp_envs isa LazyLincoCache ? :build : :reuse_inplace) : envs_policy
    mutate_tmp = (inner_policy !== :build)
    return try
        new_state, envs = _vumpssvd_n(
            state, H, alg, tmp_envs, inner_policy;
            mutate_envs_inplace = mutate_tmp, invalidate_on_none = true
        )
        envs !== tmp_envs && _release_changebonds_envs!(tmp_envs)
        _assign_mps_tensors!(state, new_state)
        state, envs
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds!(
        state::InfiniteMPS, H, alg::VUMPSSvdCut, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    mutate_envs_inplace = (envs_policy !== :build)
    new_state, envs′ = length(state) == 1 ?
        _vumpssvd_1(
            state, H, alg, envs, envs_policy;
            mutate_envs_inplace, invalidate_on_none = true
        ) :
        _vumpssvd_n(
            state, H, alg, envs, envs_policy;
            mutate_envs_inplace, invalidate_on_none = true
        )
    _assign_mps_tensors!(state, new_state)
    return state, envs′
end
