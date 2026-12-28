# the same holds after serialization, which could not restore the mappings of the buffers, and
# would only write out their contents
function Serialization.serialize(s::AbstractSerializer, storage::DiskStorage)
    Serialization.serialize_cycle_header(s, storage) && return nothing
    Serialization.serialize(s, (storage.dir, storage.threshold, storage.fallback))
    return nothing
end
function Serialization.deserialize(s::AbstractSerializer, ::Type{DiskStorage})
    dir, threshold, fallback = Serialization.deserialize(s)
    storage = DiskStorage(; dir, threshold, fallback)
    Serialization.deserialize_cycle(s, storage)
    return storage
end

function Serialization.serialize(s::AbstractSerializer, storage::HostEnvStorage)
    Serialization.serialize_cycle_header(s, storage) && return nothing
    Serialization.serialize(s, storage.backing)
    return nothing
end
function Serialization.deserialize(s::AbstractSerializer, ::Type{HostEnvStorage{B}}) where {B}
    backing = Serialization.deserialize(s)::B
    storage = HostEnvStorage{B}(backing)
    Serialization.deserialize_cycle(s, storage)
    return storage
end

