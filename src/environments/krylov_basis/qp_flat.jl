# ----------------------------------------------------------------------------
# KrylovKit flat-storage traits for MPSKit-owned `QP` (LeftGaugedQP / RightGaugedQP)
# ----------------------------------------------------------------------------
# Zero type piracy: MPSKit owns `LeftGaugedQP` and `RightGaugedQP` (`const QP`).

@inline function _qp_supports_flat(qp::QP)::Bool
    isempty(qp.Xs) && return false
    x1 = qp.Xs[1]
    x1 isa TensorMap || return false
    TensorKit.InnerProductStyle(x1) === TensorKit.EuclideanInnerProduct() || return false
    return _qp_can_pack_storage(typeof(x1.data), eltype(x1.data))
end

# Check whether all non-empty `Xs[i].data` are laid out contiguously in memory in site order.
# Returns `(is_contig, first_nonempty_idx, total_len)`.
function _qp_check_contiguous(Xs::Vector{<:TensorMap})
    total = 0
    first_idx = 0
    expected_ptr = UInt(0)
    T = eltype(Xs[1].data)
    esz = UInt(sizeof(T))
    @inbounds for i in eachindex(Xs)
        d = Xs[i].data
        ni = length(d)
        ni == 0 && continue
        p = UInt(pointer(d))
        if first_idx == 0
            first_idx = i
            expected_ptr = p + UInt(ni) * esz
        else
            p == expected_ptr || return (false, first_idx, 0)
            expected_ptr += UInt(ni) * esz
        end
        total += ni
    end
    return (true, first_idx, total)
end

# Wrap a contiguous host span starting at `first_vec` (length `total`), pinning an
# immutable snapshot of every non-empty site's `Memory{T}` (Julia >= 1.11) in
# `_PINNED_QP_MEMS` (non-blocking `trylock` finalizer). Replacing `qp.Xs[i]` or calling
# `sizehint!` on a site vector afterward cannot free the memory backing the returned span.
# On Julia 1.10 (no `Memory`), `_qp_supports_flat` already returns `false` for CPU `Vector`,
# so `flatstorage` safely returns `nothing`.
# For device `DenseVector`s (e.g. `CuVector`), `MPSKitCUDAExt` overrides `_qp_wrap_contiguous_flat`.
function _qp_wrap_contiguous_flat(first_vec::Vector{T}, total::Int, Xs) where {T}
    total == 0 && return Vector{T}(undef, 0)
    @static if VERSION >= v"1.11"
        mems = Memory{T}[x.data.ref.mem for x in Xs if !isempty(x.data)]
        h = _pin_flat_mem(mems)
        return GC.@preserve mems _wrap_pinned_mem_slice(h, pointer(first_vec), total)
    else
        return nothing
    end
end
_qp_wrap_contiguous_flat(::DenseVector, ::Int, ::Any) = nothing

function KrylovKit.flatstorage(qp::QP)
    _qp_supports_flat(qp) || return nothing
    is_contig, first_idx, total = _qp_check_contiguous(qp.Xs)
    is_contig || return nothing
    if first_idx == 0
        return similar(qp.Xs[1].data, eltype(qp.Xs[1].data), 0)
    end
    return _qp_wrap_contiguous_flat(qp.Xs[first_idx].data, total, qp.Xs)
end

function KrylovKit.flatcompatible(proto::QP, x::QP)
    typeof(proto) === typeof(x) || return false
    _qp_supports_flat(proto) || return false
    length(proto.Xs) == length(x.Xs) || return false
    @inbounds for i in eachindex(proto.Xs, x.Xs)
        space(proto.Xs[i]) == space(x.Xs[i]) || return false
        length(proto.Xs[i].data) == length(x.Xs[i].data) || return false
    end
    return _qp_check_contiguous(proto.Xs)[1] && _qp_check_contiguous(x.Xs)[1]
end
KrylovKit.flatcompatible(::QP, ::Any) = false
KrylovKit.flatcompatible(::Any, ::QP) = false
# Explicit disambiguation against `TensorKitKrylovKitExt`'s `(::TensorMap, ::Any)` / `(::Any, ::TensorMap)`.
KrylovKit.flatcompatible(::QP, ::TensorMap) = false
KrylovKit.flatcompatible(::TensorMap, ::QP) = false

function _qp_wrap_col_slice(col::Vector{T}, h::_FlatMemHandle, off::Int, n::Int) where {T}
    n == 0 && return Vector{T}(undef, 0)
    @static if VERSION >= v"1.11"
        # `h` pins `col.ref.mem` (the immutable `Memory{T}`), NOT the resizable `Vector{T}`,
        # so `sizehint!(col, ...)` reallocating `col` cannot free the memory backing `Xs[i]`.
        owner = col.ref.mem
        return GC.@preserve owner _wrap_pinned_mem_slice(h, pointer(col, off), n)
    else
        throw(ArgumentError("wrapflat(::QP, ::Vector) requires Julia >= 1.11 (Memory rooting)"))
    end
end
function _qp_wrap_col_slice(col::DenseVector{T}, ::Nothing, off::Int, n::Int) where {T}
    n == 0 && return similar(col, T, 0)
    return view(col, off:(off + n - 1))
end

function KrylovKit.wrapflat(proto::LeftGaugedQP, col::AbstractVector)
    _qp_supports_flat(proto) || throw(ArgumentError("wrapflat(::LeftGaugedQP, col) requires Euclidean TensorMap Xs"))
    T = eltype(proto.Xs[1].data)
    eltype(col) === T || throw(ArgumentError("column eltype $(eltype(col)) != QP scalartype $T"))
    total = sum(x -> length(x.data), proto.Xs; init = 0)
    length(col) == total || throw(DimensionMismatch("column length $(length(col)) != QP data length $total"))
    col isa DenseVector{T} || throw(ArgumentError("wrapflat(::LeftGaugedQP, col) requires a DenseVector{$T}, got $(typeof(col))"))
    @static if VERSION >= v"1.11"
        h = (col isa Vector{T} && total > 0) ? _pin_flat_mem(col.ref.mem) : nothing
    else
        h = nothing
    end
    off = 1
    Xs = Vector{eltype(proto.Xs)}(undef, length(proto.Xs))
    @inbounds for i in eachindex(proto.Xs)
        xi = proto.Xs[i]
        ni = length(xi.data)
        slice = _qp_wrap_col_slice(col, h, off, ni)
        off += ni
        Xs[i] = KrylovKit.wrapflat(xi, slice)
    end
    if h !== nothing && (@atomic h.refs) == 0
        @lock _PINNED_QP_MEMS_LOCK delete!(_PINNED_QP_MEMS, h.id)
    end
    return LeftGaugedQP(proto.left_gs, proto.right_gs, proto.VLs, Xs, proto.momentum)
end

function KrylovKit.wrapflat(proto::RightGaugedQP, col::AbstractVector)
    _qp_supports_flat(proto) || throw(ArgumentError("wrapflat(::RightGaugedQP, col) requires Euclidean TensorMap Xs"))
    T = eltype(proto.Xs[1].data)
    eltype(col) === T || throw(ArgumentError("column eltype $(eltype(col)) != QP scalartype $T"))
    total = sum(x -> length(x.data), proto.Xs; init = 0)
    length(col) == total || throw(DimensionMismatch("column length $(length(col)) != QP data length $total"))
    col isa DenseVector{T} || throw(ArgumentError("wrapflat(::RightGaugedQP, col) requires a DenseVector{$T}, got $(typeof(col))"))
    @static if VERSION >= v"1.11"
        h = (col isa Vector{T} && total > 0) ? _pin_flat_mem(col.ref.mem) : nothing
    else
        h = nothing
    end
    off = 1
    Xs = Vector{eltype(proto.Xs)}(undef, length(proto.Xs))
    @inbounds for i in eachindex(proto.Xs)
        xi = proto.Xs[i]
        ni = length(xi.data)
        slice = _qp_wrap_col_slice(col, h, off, ni)
        off += ni
        Xs[i] = KrylovKit.wrapflat(xi, slice)
    end
    if h !== nothing && (@atomic h.refs) == 0
        @lock _PINNED_QP_MEMS_LOCK delete!(_PINNED_QP_MEMS, h.id)
    end
    return RightGaugedQP(proto.left_gs, proto.right_gs, Xs, proto.VRs, proto.momentum)
end

function KrylovKit.innerweights(qp::QP)
    _qp_supports_flat(qp) || return nothing
    if TensorKit.FusionStyle(TensorKit.sectortype(qp)) isa TensorKit.UniqueFusion
        return nothing
    end
    T = eltype(qp.Xs[1].data)
    RT = real(T)
    total = sum(x -> length(x.data), qp.Xs; init = 0)
    total == 0 && return nothing
    w_host = zeros(RT, total)
    off = 0
    all_one = true
    @inbounds for x in qp.Xs
        ni = length(x.data)
        if ni > 0
            for (c, (_, r)) in pairs(TensorKit.blockstructure(space(x)))
                isempty(r) && continue
                dw = convert(RT, TensorKit.dim(c))
                dw == one(RT) || (all_one = false)
                for idx in r
                    w_host[off + idx] = dw
                end
            end
            off += ni
        end
    end
    all_one && return nothing
    if qp.Xs[1].data isa Vector{T}
        return w_host
    end
    w_dev = similar(qp.Xs[1].data, RT, total)
    copyto!(w_dev, w_host)
    return w_dev
end

function KrylovKit.flatalloc(proto::QP, maxdim::Int)
    _qp_supports_flat(proto) || throw(ArgumentError("flatalloc(::QP, maxdim) requires Euclidean TensorMap Xs"))
    T = eltype(proto.Xs[1].data)
    total = sum(x -> length(x.data), proto.Xs; init = 0)
    M = similar(proto.Xs[1].data, T, total, maxdim)
    if !(TensorKit.FusionStyle(TensorKit.sectortype(proto)) isa TensorKit.UniqueFusion)
        fill!(M, zero(T))
    end
    return M
end

