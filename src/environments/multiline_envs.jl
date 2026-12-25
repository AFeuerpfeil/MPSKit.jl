const MultilineEnvironments{E <: AbstractMPSEnvironments} = Multiline{E}

function environments(
        below::MultilineMPS, operator::MultilineMPO, above::MultilineMPS;
        kwargs...
    )
    (rows = size(above, 1)) == size(operator, 1) == size(below, 1) ||
        throw(ArgumentError("Incompatible sizes"))
    envs = map(1:rows) do row
        return environments(below[row + 1], operator[row], above[row]; kwargs...)
    end
    return Multiline(PeriodicVector(envs))
end
function environments(
        below::MultilineMPS, operator::MultilineMPO, above::MultilineMPS, alg;
        kwargs...
    )
    (rows = size(above, 1)) == size(operator, 1) == size(below, 1) ||
        throw(ArgumentError("Incompatible sizes"))
    envs = map(1:rows) do row
        return environments(below[row + 1], operator[row], above[row], alg; kwargs...)
    end
    return Multiline(PeriodicVector(envs))
end

function _recalculate_multiline!(
        f::F, envs::MultilineEnvironments, below::MultilineMPS,
        operator::MultilineMPO, above::MultilineMPS;
        kwargs...
    ) where {F}
    (rows = size(above, 1)) == size(operator, 1) == size(below, 1) ||
        throw(ArgumentError("Incompatible sizes"))
    # Release any mismatched rows before allocating new tensors on device/disk storage so
    # old and new environments never coexist across rows (M12 / audit 842aaba1).
    is_dev = _is_device_storage(TensorKit.storagetype(below)) ||
        _is_device_storage(TensorKit.storagetype(above))
    if is_dev || environment_storage(envs) isa DiskStorage
        for row in 1:rows
            if !issamespace(envs[row], below[row + 1], operator[row], above[row])
                release_environments!(envs[row])
            end
        end
    end
    sched_eff = is_dev ? SerialScheduler() :
        _env_scheduler(envs, below, get(kwargs, :scheduler, Defaults.scheduler[]))
    tforeach(1:rows; scheduler = sched_eff) do row
        f(row)
        return nothing
    end
    return envs
end

function recalculate!(
        envs::MultilineEnvironments, below::MultilineMPS,
        operator::MultilineMPO, above::MultilineMPS;
        kwargs...
    )
    return _recalculate_multiline!(envs, below, operator, above; kwargs...) do row
        recalculate!(envs[row], below[row + 1], operator[row], above[row]; kwargs...)
    end
end
function recalculate!(
        envs::MultilineEnvironments, below::MultilineMPS,
        operator::MultilineMPO, above::MultilineMPS, alg;
        kwargs...
    )
    return _recalculate_multiline!(envs, below, operator, above; kwargs...) do row
        recalculate!(envs[row], below[row + 1], operator[row], above[row], alg; kwargs...)
    end
end
function recalculate!(
        envs::MultilineEnvironments, below, (operator, above)::Tuple; kwargs...
    )
    return recalculate!(envs, below, operator, above; kwargs...)
end
function recalculate!(
        envs::MultilineEnvironments, below, (operator, above)::Tuple, alg; kwargs...
    )
    return recalculate!(envs, below, operator, above, alg; kwargs...)
end

function TensorKit.normalize!(envs::MultilineEnvironments, below, operator, above)
    for row in 1:size(below, 1)
        normalize!(envs[row], below[row + 1], operator[row], above[row])
    end
    return envs
end
function TensorKit.normalize!(envs::MultilineEnvironments, below, (operator, above))
    for row in 1:size(above, 1)
        normalize!(envs[row], below[row + 1], operator[row], above[row])
    end
    return envs
end

function leftenv(envs::MultilineEnvironments, col::Int, state; kwargs...)
    return leftenv.(parent(envs), col, parent(state); kwargs...)
end
function rightenv(envs::MultilineEnvironments, col::Int, state; kwargs...)
    return rightenv.(parent(envs), col, parent(state); kwargs...)
end

function transfer_leftenv!(
        envs::MultilineEnvironments, below, operator, above, site::Int; kwargs...
    )
    for row in 1:size(above, 1)
        transfer_leftenv!(
            envs[row], below[row + 1], operator[row], above[row], site; kwargs...
        )
    end
    return envs
end
function transfer_leftenv!(
        envs::MultilineEnvironments, below, (O, above)::Tuple, site::Int; kwargs...
    )
    return transfer_leftenv!(envs, below, O, above, site; kwargs...)
end
function transfer_rightenv!(
        envs::MultilineEnvironments, below, operator, above, site::Int; kwargs...
    )
    for row in 1:size(above, 1)
        transfer_rightenv!(
            envs[row], below[row + 1], operator[row], above[row], site; kwargs...
        )
    end
    return envs
end
function transfer_rightenv!(
        envs::MultilineEnvironments, below, (O, above)::Tuple, site::Int; kwargs...
    )
    return transfer_rightenv!(envs, below, O, above, site; kwargs...)
end

# converters
Base.convert(::Type{MultilineEnvironments}, envs::InfiniteEnvironments) = Multiline([envs])
Base.convert(::Type{InfiniteEnvironments}, envs::MultilineEnvironments) = only(envs)

environment_storage(envs::MultilineEnvironments) = environment_storage(parent(envs))

function memory_environments(envs::MultilineEnvironments)
    new = memory_environments_map(parent(envs))
    return isnothing(new) ? envs : Multiline(collect(new))
end

function compact_environments!(envs::MultilineEnvironments; kwargs...)
    return mapreduce(e -> compact_environments!(e; kwargs...), |, parent(envs); init = false)
end

function release_environments!(envs::MultilineEnvironments)
    foreach(release_environments!, parent(envs))
    return nothing
end
