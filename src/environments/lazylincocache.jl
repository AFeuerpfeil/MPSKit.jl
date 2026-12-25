struct LazyLincoCache{A <: LinearCombination, C <: Tuple} <: AbstractMPSEnvironments
    operator::A
    envs::C
end

function environments(below, H::LinearCombination, above = below; kwargs...)
    return LazyLincoCache(H, broadcast(o -> environments(below, o, above; kwargs...), H.opps))
end

environment_storage(envs::LazyLincoCache) = environment_storage(envs.envs)

function release_outdated_halves!(envs::LazyLincoCache, state, direction, site)
    return foreach(e -> release_outdated_halves!(e, state, direction, site), envs.envs)
end

function memory_environments(envs::LazyLincoCache)
    new = memory_environments_map(envs.envs)
    return isnothing(new) ? envs : LazyLincoCache(envs.operator, Tuple(new))
end

function compact_environments!(envs::LazyLincoCache; kwargs...)
    return mapreduce(e -> compact_environments!(e; kwargs...), |, envs.envs; init = false)
end

function release_environments!(envs::LazyLincoCache)
    foreach(release_environments!, envs.envs)
    return nothing
end

function _release_mismatched_linco!(
        envs::LazyLincoCache, below, operator::LinearCombination, above
    )
    is_dev = _is_device_storage(TensorKit.storagetype(below)) ||
        _is_device_storage(TensorKit.storagetype(above))
    (is_dev || environment_storage(envs) isa DiskStorage) || return nothing
    for (subenvs, subO) in zip(envs.envs, operator.opps)
        if subenvs isa InfiniteEnvironments && !issamespace(subenvs, below, subO, above)
            release_environments!(subenvs)
        end
    end
    return nothing
end

function recalculate!(
        envs::LazyLincoCache, below, operator::LinearCombination, above = below; kwargs...
    )
    length(envs.envs) == length(operator.opps) ||
        throw(DimensionMismatch("LazyLincoCache and LinearCombination must have the same number of summands"))
    _release_mismatched_linco!(envs, below, operator, above)
    for (subenvs, subO) in zip(envs.envs, operator.opps)
        recalculate!(subenvs, below, subO, above; kwargs...)
    end
    return envs
end
function recalculate!(
        envs::LazyLincoCache, below, operator::LinearCombination, above, alg; kwargs...
    )
    length(envs.envs) == length(operator.opps) ||
        throw(DimensionMismatch("LazyLincoCache and LinearCombination must have the same number of summands"))
    _release_mismatched_linco!(envs, below, operator, above)
    for (subenvs, subO) in zip(envs.envs, operator.opps)
        recalculate!(subenvs, below, subO, above, alg; kwargs...)
    end
    return envs
end
