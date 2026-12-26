"""
$(TYPEDEF)

Algorithm wrapper representing the sequential application of two algorithms, as produced by
`alg1 & alg2`.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`changebonds`](@ref).
"""
struct UnionAlg{A, B} <: Algorithm
    "first algorithm"
    alg1::A
    "second algorithm"
    alg2::B
end

Base.:&(alg1::Algorithm, alg2::Algorithm) = UnionAlg(alg1, alg2)

_changebonds_uses_envs(alg::UnionAlg) =
    _changebonds_uses_envs(alg.alg1) || _changebonds_uses_envs(alg.alg2)

function changebonds(state, alg::UnionAlg)
    state = changebonds(state, alg.alg1)
    state = changebonds(state, alg.alg2)
    return state
end

function changebonds(state, H, alg::UnionAlg, envs = algorithm_environments(state, H, state))
    state, envs = changebonds(state, H, alg.alg1, envs)
    state, envs = changebonds(state, H, alg.alg2, envs)
    return state, envs
end
function changebonds(
        state::Union{InfiniteMPS, MultilineMPS}, H, alg::UnionAlg, envs;
        envs_policy::Symbol = _default_envs_policy(state, envs)
    )
    _validate_envs_policy(envs_policy)
    if !_changebonds_uses_envs(alg.alg2)
        if envs_policy === :reuse_inplace
            state1, envs = changebonds!(copy(state), H, alg.alg1, envs; envs_policy = :none)
            return changebonds(state1, H, alg.alg2, envs; envs_policy = :reuse_inplace)
        end
        state1, envs1 = changebonds(state, H, alg.alg1, envs; envs_policy = :none)
        return changebonds(state1, H, alg.alg2, envs1; envs_policy)
    end
    p1 = envs_policy === :reuse_inplace ? :reuse_inplace : :build
    state1, envs1 = changebonds(state, H, alg.alg1, envs; envs_policy = p1)
    p2 = envs_policy === :build ?
        (envs1 isa LazyLincoCache ? :build : :reuse_inplace) : envs_policy
    return try
        state2, envs2 = changebonds(state1, H, alg.alg2, envs1; envs_policy = p2)
        envs1 !== envs && envs1 !== envs2 && _release_changebonds_envs!(envs1)
        state2, envs2
    catch
        envs1 !== envs && _release_changebonds_envs!(envs1)
        rethrow()
    end
end
function changebonds(
        state::Union{InfiniteMPS, MultilineMPS}, H, alg::UnionAlg;
        envs_policy::Symbol = :build
    )
    _validate_envs_policy(envs_policy)
    if !_changebonds_uses_envs(alg.alg1)
        state1 = changebonds(state, alg.alg1)
        return changebonds(state1, H, alg.alg2; envs_policy)
    end
    tmp_envs = algorithm_environments(state, H, state)
    inner_policy = envs_policy === :build ?
        (tmp_envs isa LazyLincoCache ? :build : :reuse_inplace) : envs_policy
    return try
        new_state, envs′ = changebonds!(copy(state), H, alg, tmp_envs; envs_policy = inner_policy)
        envs′ !== tmp_envs && _release_changebonds_envs!(tmp_envs)
        new_state, envs′
    catch
        _release_changebonds_envs!(tmp_envs)
        rethrow()
    end
end

function changebonds!(
        state::Union{InfiniteMPS, MultilineMPS}, H, alg::UnionAlg, envs;
        envs_policy::Symbol = :reuse_inplace
    )
    _validate_envs_policy(envs_policy)
    if envs_policy === :build
        if !_changebonds_uses_envs(alg.alg2)
            state1, envs1 = changebonds(state, H, alg.alg1, envs; envs_policy = :none)
            _assign_mps_tensors!(state, state1)
            return try
                state2, envs2 = changebonds!(state, H, alg.alg2, envs1; envs_policy = :build)
                envs1 !== envs && envs1 !== envs2 && _release_changebonds_envs!(envs1)
                state2, envs2
            catch
                envs1 !== envs && _release_changebonds_envs!(envs1)
                rethrow()
            end
        end
        state, envs1 = changebonds!(state, H, alg.alg1, envs; envs_policy = :build)
        p2 = envs1 isa LazyLincoCache ? :build : :reuse_inplace
        return try
            state2, envs2 = changebonds!(state, H, alg.alg2, envs1; envs_policy = p2)
            envs1 !== envs && envs1 !== envs2 && _release_changebonds_envs!(envs1)
            state2, envs2
        catch
            envs1 !== envs && _release_changebonds_envs!(envs1)
            rethrow()
        end
    end
    p1 = _changebonds_uses_envs(alg.alg2) ? :reuse_inplace : :none
    state, envs = changebonds!(state, H, alg.alg1, envs; envs_policy = p1)
    state, envs = changebonds!(state, H, alg.alg2, envs; envs_policy)
    return state, envs
end

function find_groundstate(state, H, alg::UnionAlg, envs = algorithm_environments(state, H, state))
    state, envs = find_groundstate(state, H, alg.alg1, envs)
    return find_groundstate(state, H, alg.alg2, envs)
end

function approximate(state, toapprox, alg::UnionAlg, envs = algorithm_environments(state, toapprox...))
    state, envs = approximate(state, toapprox, alg.alg1, envs)
    return approximate(state, toapprox, alg.alg2, envs)
end
