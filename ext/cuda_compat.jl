# -----------------------------------------------------------------------------
# CUDA / GPUArrays internal-layout compatibility shim
# -----------------------------------------------------------------------------
# Centralizes every private `CuArray`, `DataRef`, `RefCounted`, and `CUDACore`
# access inside `MPSKitCUDAExt` so CUDA/GPUArrays version drift fails loudly in
# a single documented place rather than across scattered extension files.
#
# Tested against CUDA 6.4.2–6.6.0 (GPUArrays 11.5–12.5).
#
# Why each private helper exists (no public CUDA/GPUArrays equivalent):
#   - `_cu_storage`, `_cu_offset`, `_cu_maxsize`: byte offset & backing buffer
#     size needed to distinguish owned full-span `CuArray`s from derived views
#     (`StridedBasis` columns, `BufferAllocator` slices) and to build zero-copy
#     refcounted sub-slices (`_cu_derive_vec`).
#   - `_cu_is_freed`, `_cu_is_cached_ref`, `_cu_refcell`, `_cu_refcount`:
#     `DataRef` / `RefCounted` fields used for safe eager `unsafe_free!`,
#     `_OWNED_QP_PACKS` ownership registration, and `AllocCache` exclusion.
#   - `_cu_ctx_isvalid`, `_cu_stream_isvalid`: `CUDACore.isvalid` (not exported
#     on `CUDA`; `Base.isvalid` is not extended for `CuContext`/`CuStream`).
#   - `_cu_aligned_sizeof`, `_cu_memset_d8_async!`, `_CuReclaimHook`,
#     `_cu_register_reclaimable!`, `_CU_SINGLE_TO_DOUBLE_PERF_RATIO_ATTR`:
#     non-exported `CUDACore` helpers validated loudly here.

function _check_cuda_layout_error(msg::AbstractString)
    throw(
        ErrorException(
            "MPSKitCUDAExt: incompatible CUDA/GPUArrays internal layout ($msg). " *
                "Installed CUDA=$(Base.pkgversion(CUDA)). Update ext/cuda_compat.jl."
        )
    )
end

@inline function _cu_storage(x::CuArray)
    hasfield(typeof(x), :data) || _check_cuda_layout_error("CuArray missing :data field")
    return getfield(x, :data)
end

@inline function _cu_offset(x::CuArray)::Int
    hasfield(typeof(x), :offset) || _check_cuda_layout_error("CuArray missing :offset field")
    return getfield(x, :offset)::Int
end

@inline function _cu_maxsize(x::CuArray)::Int
    hasfield(typeof(x), :maxsize) || _check_cuda_layout_error("CuArray missing :maxsize field")
    return getfield(x, :maxsize)::Int
end

@inline function _cu_is_freed(x::CuArray)::Bool
    d = _cu_storage(x)
    hasfield(typeof(d), :freed) || _check_cuda_layout_error("DataRef missing :freed field")
    return getfield(d, :freed)::Bool
end

@inline function _cu_is_cached_ref(x::CuArray)::Bool
    d = _cu_storage(x)
    hasfield(typeof(d), :cached) || _check_cuda_layout_error("DataRef missing :cached field")
    return getfield(d, :cached)::Bool
end

@inline function _cu_refcell(x::CuArray)
    d = _cu_storage(x)
    hasfield(typeof(d), :rc) || _check_cuda_layout_error("DataRef missing :rc field")
    return getfield(d, :rc)
end

@inline function _cu_refcount(x::CuArray)::Int
    rc = _cu_refcell(x)
    hasfield(typeof(rc), :count) || _check_cuda_layout_error("RefCounted missing :count field")
    return getfield(rc, :count)[]::Int
end

@inline function _cu_same_storage(a::CuArray, b::CuArray)::Bool
    return _cu_refcell(a) === _cu_refcell(b)
end

@inline function _cu_remaining_bytes(x::CuArray)::Int
    return _cu_maxsize(x) - _cu_offset(x)
end

@inline function _cu_is_owned_fullspan(x::CuArray)::Bool
    return !_cu_is_freed(x) &&
        sizeof(x) > 0 &&
        _cu_offset(x) == 0 &&
        sizeof(x) == _cu_maxsize(x) &&
        _cu_refcount(x) == 1
end

@inline function _cu_is_derived_view(x::CuArray)::Bool
    return !_cu_is_freed(x) &&
        sizeof(x) > 0 &&
        (_cu_offset(x) != 0 || sizeof(x) < _cu_maxsize(x) || _cu_refcount(x) > 1)
end

@inline function _cu_is_derived_geometry(v::CuVector)::Bool
    return _cu_offset(v) != 0 || _cu_maxsize(v) > length(v) * sizeof(eltype(v))
end

# Zero-copy refcounted `CuVector` slice sharing `src`'s backing `DataRef`
# (matching `GPUArrays.derive` semantics in `CUDACore/src/array.jl`).
@inline function _cu_derive_vec(
        src::CuVector{T, M}, n::Int; offset::Int = _cu_offset(src)
    ) where {T, M}
    n == 0 && return CuVector{T, M}(undef, 0)
    return CuArray{T, 1}(copy(_cu_storage(src)), (n,); maxsize = _cu_maxsize(src), offset)
end

# Non-exported `CUDACore` submodule & feature validation helper.
const _CUDACore = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore :
    _check_cuda_layout_error("CUDA missing CUDACore submodule")

function _require_cudacore_symbol(name::Symbol)
    isdefined(_CUDACore, name) ||
        _check_cuda_layout_error("CUDACore missing required symbol :$name")
    return getfield(_CUDACore, name)
end

# Context / stream validity (`CUDACore.isvalid` is not exported on `CUDA`; fail loudly via
# `_check_cuda_layout_error` if missing so destroyed contexts/streams never masquerade as valid).
const _cu_isvalid_fn = let f = _require_cudacore_symbol(:isvalid)
    f isa Function || _check_cuda_layout_error("CUDACore.isvalid is not a Function: $f")
    (hasmethod(f, Tuple{CUDA.CuContext}) && hasmethod(f, Tuple{CUDA.CuStream})) ||
        _check_cuda_layout_error("CUDACore.isvalid missing methods for CuContext/CuStream")
    f
end

@inline _cu_ctx_isvalid(ctx::CUDA.CuContext)::Bool = _cu_isvalid_fn(ctx)::Bool
@inline _cu_stream_isvalid(st::CUDA.CuStream)::Bool = _cu_isvalid_fn(st)::Bool

@inline _cu_aligned_sizeof(::Type{T}) where {T} = CUDA.CUDACore.aligned_sizeof(T)
@inline _cu_memset_d8_async!(ptr, val::UInt8, nbytes, st) =
    CUDA.CUDACore.cuMemsetD8Async(ptr, val, nbytes, st)

# FP32/FP64 perf-ratio device attribute (`CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO`).
const _CU_SINGLE_TO_DOUBLE_PERF_RATIO_FALLBACK = 87
const _CU_SINGLE_TO_DOUBLE_PERF_RATIO_ATTR =
    isdefined(CUDA, :DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO) ?
    CUDA.DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO :
    isdefined(_CUDACore, :CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO) ?
    _CUDACore.CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO :
    isdefined(_CUDACore, :CUdevice_attribute) ?
    _CUDACore.CUdevice_attribute(_CU_SINGLE_TO_DOUBLE_PERF_RATIO_FALLBACK) :
    _check_cuda_layout_error(
        "missing CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO and CUdevice_attribute"
    )

# Pre-reclaim hook interface (`CUDACore.Reclaimable`, `purge!`, `drop!`, `register_reclaimable!`).
const _CuReclaimable = let T = _require_cudacore_symbol(:Reclaimable)
    (T isa DataType && isabstracttype(T)) ||
        _check_cuda_layout_error("CUDACore.Reclaimable is not an abstract type: $T")
    T
end
let f = _require_cudacore_symbol(:purge!)
    f isa Function || _check_cuda_layout_error("CUDACore.purge! is not a Function: $f")
end
let f = _require_cudacore_symbol(:drop!)
    f isa Function || _check_cuda_layout_error("CUDACore.drop! is not a Function: $f")
end
const _cu_register_reclaimable_fn = let f = _require_cudacore_symbol(:register_reclaimable!)
    f isa Function || _check_cuda_layout_error("CUDACore.register_reclaimable! is not a Function: $f")
    hasmethod(f, Tuple{_CuReclaimable}) ||
        _check_cuda_layout_error("CUDACore.register_reclaimable! missing method for Reclaimable")
    f
end

struct _CuReclaimHook{P, D} <: _CuReclaimable
    on_purge::P
    on_drop::D
end
@eval $(GlobalRef(_CUDACore, :purge!))(h::_CuReclaimHook) = h.on_purge()
@eval $(GlobalRef(_CUDACore, :drop!))(h::_CuReclaimHook) = h.on_drop()
@inline _cu_register_reclaimable!(h::_CuReclaimHook) = _cu_register_reclaimable_fn(h)
