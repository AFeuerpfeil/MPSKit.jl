# -----------------------------------------------------------------------------
# KrylovKit flat-storage traits for MPSKit-owned `GPUKrylovVec` (zero piracy)
# & `HostStagedBasis` (pinned-host Krylov basis for GPU vectors)
# -----------------------------------------------------------------------------
# NOTE: Never define KrylovKit traits on `TensorMap` here — that belongs to
# `TensorKit/ext/TensorKitKrylovKitExt.jl` (Aqua piracy must stay green).

# Opt-in KrylovKit traits for MPSKit-owned `GPUKrylovVec` & `GPUKrylovQPVec`
@inline KrylovKit.flatstorage(v::GPUKrylovVec) = KrylovKit.flatstorage(v.tensor)

function KrylovKit.flatcompatible(proto::GPUKrylovVec, x::GPUKrylovVec)
    return KrylovKit.flatcompatible(proto.tensor, x.tensor)
end
KrylovKit.flatcompatible(::GPUKrylovVec, ::Any) = false
KrylovKit.flatcompatible(::Any, ::GPUKrylovVec) = false
KrylovKit.flatcompatible(::GPUKrylovVec, ::TensorMap) = false
KrylovKit.flatcompatible(::TensorMap, ::GPUKrylovVec) = false

function KrylovKit.wrapflat(proto::GPUKrylovVec, col::AbstractVector)
    return GPUKrylovVec(KrylovKit.wrapflat(proto.tensor, col), proto.weights)
end

function KrylovKit.innerweights(v::GPUKrylovVec)
    return KrylovKit.innerweights(v.tensor)
end

# Opt-in contiguous packing for `CuVector` (works on Julia >= 1.10 via refcounted `DataRef`).
@inline MPSKit._qp_can_pack_storage(::Type{<:CuVector}, ::Type{T}) where {T <: Number} = isbitstype(T)

# GPU contiguous-span wrapper for CuVector-backed `QP` (`MPSKit._qp_wrap_contiguous_flat`).
# All `Xs[i].data` are derived `CuVector` views into the same `CUDA.DataRef` (`v.data`),
# laid out contiguously from `first_vec`'s byte offset, so we build a single refcounted
# `CuArray{T, 1}(copy(first_vec.data), (total,); first_vec.maxsize, first_vec.offset)`
# (matching `GPUArrays.derive` in `CUDACore/src/array.jl`; zero-copy, GC-safe).
# Refcount semantics: the returned `CuVector` ALWAYS holds its own independent `copy(first_vec.data)`
# `DataRef` (even for 1-site QPs where `length(first_vec) == total`), incrementing `rc.count[]` by 1.
# Consumers (e.g. `CUDA.unsafe_free!(f)` or GC finalization of `f`) safely decrement `rc.count[]`
# without prematurely freeing `qp.Xs`, and conversely `_free_temp_qp_xs!(qp)` only releases the
# site views' `DataRef`s so a live `flatstorage` span remains valid until it is itself released.
function MPSKit._qp_wrap_contiguous_flat(
        first_vec::CuVector{T, M}, total::Int, Xs
    ) where {T, M}
    total == 0 && return CuVector{T, M}(undef, 0)
    needed = first_vec.offset + total * sizeof(T)
    if needed <= first_vec.maxsize
        # Verify all non-empty Xs share the exact same underlying CUDA Managed buffer.
        st = first_vec.data[]
        @inbounds for x in Xs
            d = x.data
            isempty(d) && continue
            d.data[] === st || return nothing
        end
        return CuArray{T, 1}(copy(first_vec.data), (total,); first_vec.maxsize, first_vec.offset)
    end
    return nothing
end

# Explicit ownership registry for contiguous GPU QP packs created by `_qp_pack_contiguous_xs`.
# Maps each owned pack's mutable `CUDA.DataRef.rc` (`GPUArrays.RefCounted`) weakly (`WeakKeyDict`)
# so entries vanish automatically when GC collects the pack without leaking memory.
# Guarded by `_OWNED_QP_PACKS_LOCK` for thread-safe registration/unregistration.
# Borrowed views (`StridedBasis` columns, `HostStagedBasis` stage-ring slots, `HostStagedBasis.proto`)
# are never registered (or are explicitly unregistered), so `_free_temp_qp_xs!` never infers
# ownership from buffer geometry alone.
const _OWNED_QP_PACKS_LOCK = ReentrantLock()
const _OWNED_QP_PACKS = WeakKeyDict{Any, Nothing}()

function _register_owned_qp_rc!(rc)
    @lock _OWNED_QP_PACKS_LOCK begin
        _OWNED_QP_PACKS[rc] = nothing
    end
    return nothing
end

function _unregister_owned_qp_rc!(rc)::Bool
    return @lock _OWNED_QP_PACKS_LOCK begin
        if haskey(_OWNED_QP_PACKS, rc)
            delete!(_OWNED_QP_PACKS, rc)
            true
        else
            false
        end
    end
end

function _unregister_qp_pack_ownership!(v)
    qp = v isa GPUKrylovQPVec ? v.qp : v
    qp isa MPSKit.QP || return nothing
    @inbounds for x in qp.Xs
        x isa TensorMap || continue
        d = x.data
        if d isa CuVector && !isempty(d) && !d.data.freed
            _unregister_owned_qp_rc!(d.data.rc)
        end
    end
    return nothing
end

# GPU-safe zero-copy contiguous slicing of a `CuVector`: `CuArray{T, 1}(copy(buf.data), ...)`
# increments the `DataRef` refcount and computes byte offset `buf.offset + (off - 1) * sizeof(T)`.
function MPSKit._qp_slice_buf_owned(buf::CuVector{T, M}, ::Nothing, off::Int, n::Int) where {T, M}
    n == 0 && return CuVector{T, M}(undef, 0)
    return CuArray{T, 1}(copy(buf.data), (n,); buf.maxsize, offset = buf.offset + (off - 1) * sizeof(T))
end

function MPSKit._qp_register_owned_pack!(buf::CuVector)
    # Never register `GPUArrays.AllocCache`-backed (`@cached`) buffers: `AllocCache` recycles
    # the same `DataRef.rc` across subsequent allocations, so a cached pack's `rc` remaining in
    # `_OWNED_QP_PACKS` could later match a recycled `StridedBasis(maxdim=1)` / `wrapflat` view.
    if !isempty(buf) && !buf.data.freed && !buf.data.cached
        _register_owned_qp_rc!(buf.data.rc)
    end
    return nothing
end

# Release `buf`'s own `DataRef` handle after slicing (non-empty `buf` only; empty `buf` has no
# live per-site views sharing its ref, and `total == 0` callers may still inspect length(buf) == 0).
# Each non-empty site view holds its own `copy(buf.data)` refcount, so the underlying CUDA
# `Managed` buffer remains alive until all site views (and any `flatstorage` span) are freed.
# Note: after this call, the second return value `buf` of `_qp_pack_contiguous_xs` is already
# released (`buf.data.freed == true`) on GPU and must not be dereferenced by callers.
function MPSKit._qp_release_pack_buf!(buf::CuVector)
    isempty(buf) || _safe_unsafe_free!(buf)
    return nothing
end

# Avoid leaking derived `view`/`reshape` `DataRef`s when initializing GPU `TensorMap`s:
# `blocks(a)` creates two derived `CuArray` wrappers per block (`view` + `reshape`), pinning
# the entire underlying `Managed` buffer until GC and defeating deterministic `_free_temp_qp_xs!`.
# Preserve exact per-block element-wise initialization order matching the generic CPU path
# while explicitly releasing both derived wrappers after each block finishes.
function MPSKit._fill_data_storage!(d::CuVector, a::TensorMap, dfun)
    isempty(d) && return a
    for (sz, r) in values(TensorKit.blockstructure(space(a)))
        isempty(r) && continue
        v1 = view(d, r)
        v2 = nothing
        try
            v2 = reshape(v1, sz)
            map!(x -> dfun(typeof(x)), v2, v2)
        finally
            if v2 !== nothing && v2.data !== v1.data && v2.data !== d.data
                _safe_unsafe_free!(v2)
            end
            if v1.data !== d.data
                _safe_unsafe_free!(v1)
            end
        end
    end
    return a
end
# Free the variational `Xs` buffers of an OWNED `CuVector`-backed `QP` deterministically.
# - Ownership is tracked explicitly via `_OWNED_QP_PACKS` (populated by `_qp_pack_contiguous_xs`
#   for non-`AllocCache` buffers, and unregistered when a QP is borrowed into `HostStagedBasis`
#   as `proto` or a stage-ring slot; `wrapflat` views into `StridedBasis` matrices and
#   `GPUArrays.AllocCache` (`@cached`) buffers are never registered).
# - If all non-empty sites share a single `DataRef.rc` and match contiguous pack geometry
#   (`first.offset == 0`, contiguous in site order, `total_bytes == maxsize`) AND that `rc` is
#   registered in `_OWNED_QP_PACKS`, unregister `rc` and release every non-empty site's own
#   `DataRef` once via `_safe_unsafe_free!`. If an external `flatstorage` span still holds a
#   `copy(data)` ref, `RefCounted.release` merely decrements the refcount and does NOT free the
#   underlying `Managed` buffer — no use-after-free.
# - If all non-empty sites share ONE `rc` that is NOT registered (e.g. a `StridedBasis` column
#   view, including `maxdim == 1`, a `HostStagedBasis` stage-ring slot, or `HostStagedBasis.proto`),
#   do nothing so foreign/borrowed buffers are never poisoned.
# - If sites have independent per-site buffers (e.g. manually constructed unpacked QPs, mixed
#   buffers, or non-`TensorMap` eltype), fall back to per-site `MPSKit._free_temp_gpu_tensor!`,
#   which keeps the `_is_derived_cu_vec` guard.
# - Completely idempotent: already-freed `DataRef`s are skipped without throwing or double-freeing.
# - If a packed QP already has some freed sites and some unfreed sites (partial free), refuse to
#   touch the remaining sites so we never silently misclassify a partial pack.
function MPSKit._free_temp_qp_xs!(qp::MPSKit.QP)
    Xs = qp.Xs
    isempty(Xs) && return nothing
    T1 = eltype(Xs)
    if !(T1 <: TensorMap)
        @inbounds for x in Xs
            MPSKit._free_temp_gpu_tensor!(x)
        end
        return nothing
    end
    T = eltype(first(Xs).data)
    first(Xs).data isa CuVector || return nothing
    esz = sizeof(T)
    first_rc = nothing
    first_st = nothing
    first_maxsize = 0
    expected_off = 0
    total_bytes = 0
    is_contiguous_pack = true
    all_same_rc = true
    has_nonempty = false
    has_freed = false
    @inbounds for x in Xs
        d = x.data
        if !(d isa CuVector{T})
            is_contiguous_pack = false
            all_same_rc = false
            break
        end
        n = length(d)
        n == 0 && continue
        if d.data.freed
            has_freed = true
            is_contiguous_pack = false
            break
        end
        nbytes = n * esz
        if !has_nonempty
            has_nonempty = true
            first_rc = d.data.rc
            first_st = d.data[]
            first_maxsize = d.maxsize
            if d.offset != 0 || d.maxsize <= 0
                is_contiguous_pack = false
            end
            expected_off = nbytes
            total_bytes = nbytes
        else
            if d.data.rc !== first_rc
                all_same_rc = false
                is_contiguous_pack = false
                break
            end
            if is_contiguous_pack
                if d.data[] !== first_st || d.maxsize != first_maxsize || d.offset != expected_off
                    is_contiguous_pack = false
                else
                    expected_off += nbytes
                    total_bytes += nbytes
                end
            end
        end
    end
    has_freed && return nothing
    has_nonempty || return nothing
    if all_same_rc
        if is_contiguous_pack && total_bytes == first_maxsize && _unregister_owned_qp_rc!(first_rc)
            @inbounds for x in Xs
                d = x.data
                (isempty(d) || d.data.freed) && continue
                _safe_unsafe_free!(d)
            end
        end
        # Either freed above as an owned pack, or an unregistered shared buffer (e.g. StridedBasis
        # column, HostStagedBasis slot/proto): never touch unregistered shared buffers.
        return nothing
    end
    # Fallback for unpacked/mixed QPs with independent per-site buffers (skips derived views).
    @inbounds for x in Xs
        d = x.data
        (isempty(d) || (d isa CuVector && d.data.freed)) && continue
        MPSKit._free_temp_gpu_tensor!(x)
    end
    return nothing
end
function MPSKit._qp_wrap_col_slice(col::CuVector{T, M}, ::Nothing, off::Int, n::Int) where {T, M}
    n == 0 && return CuVector{T, M}(undef, 0)
    return CuArray{T, 1}(copy(col.data), (n,); col.maxsize, offset = col.offset + (off - 1) * sizeof(T))
end

@inline KrylovKit.flatstorage(v::GPUKrylovQPVec) = KrylovKit.flatstorage(v.qp)

function KrylovKit.flatcompatible(proto::GPUKrylovQPVec, x::GPUKrylovQPVec)
    return KrylovKit.flatcompatible(proto.qp, x.qp)
end
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::Any) = false
KrylovKit.flatcompatible(::Any, ::GPUKrylovQPVec) = false
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::TensorMap) = false
KrylovKit.flatcompatible(::TensorMap, ::GPUKrylovQPVec) = false
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::MPSKit.QP) = false
KrylovKit.flatcompatible(::MPSKit.QP, ::GPUKrylovQPVec) = false
KrylovKit.flatcompatible(::GPUKrylovVec, ::MPSKit.QP) = false
KrylovKit.flatcompatible(::MPSKit.QP, ::GPUKrylovVec) = false
KrylovKit.flatcompatible(::GPUKrylovQPVec, ::GPUKrylovVec) = false
KrylovKit.flatcompatible(::GPUKrylovVec, ::GPUKrylovQPVec) = false

function KrylovKit.wrapflat(proto::GPUKrylovQPVec, col::AbstractVector)
    return GPUKrylovQPVec(KrylovKit.wrapflat(proto.qp, col), proto.weights)
end

function KrylovKit.innerweights(v::GPUKrylovQPVec)
    return KrylovKit.innerweights(v.qp)
end

function KrylovKit.flatalloc(proto::GPUKrylovQPVec, maxdim::Int)
    return KrylovKit.flatalloc(proto.qp, maxdim)
end

