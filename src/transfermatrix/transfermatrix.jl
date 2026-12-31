# single site transfer
struct SingleTransferMatrix{A <: AbstractTensorMap, B, C <: AbstractTensorMap, Bk, Al} <:
    AbstractTransferMatrix
    above::A
    middle::B
    below::C
    isflipped::Bool
    backend::Bk
    allocator::Al
end

#the product of transfer matrices is its own type
struct ProductTransferMatrix{T <: AbstractTransferMatrix} <: AbstractTransferMatrix
    tms::Vector{T} # I don't want to use tuples, as an infinite mps transfer matrix will then be non-inferable
end

ProductTransferMatrix(v::AbstractVector) = ProductTransferMatrix(convert(Vector, v));

# a subset of possible operations, but certainly not all of them
function Base.:*(prod::ProductTransferMatrix{T}, tm::T) where {T <: AbstractTransferMatrix}
    return ProductTransferMatrix(vcat(prod.tms, tm))
end;
function Base.:*(tm::T, prod::ProductTransferMatrix{T}) where {T <: AbstractTransferMatrix}
    return ProductTransferMatrix(vcat(prod.tms, tm))
end;
Base.:*(tm1::T, tm2::T) where {T <: SingleTransferMatrix} = ProductTransferMatrix([tm1, tm2])

# regularized transfer matrices; where we project out after every full application
struct RegTransferMatrix{T <: AbstractTransferMatrix, L, R} <: AbstractTransferMatrix
    tm::T
    lvec::L
    rvec::R
end

#flip em
function TensorKit.flip(tm::SingleTransferMatrix)
    return SingleTransferMatrix(
        tm.above, tm.middle, tm.below, !tm.isflipped, tm.backend, tm.allocator
    )
end;
TensorKit.flip(tm::ProductTransferMatrix) = ProductTransferMatrix(flip.(reverse(tm.tms)));
TensorKit.flip(tm::RegTransferMatrix) = RegTransferMatrix(flip(tm.tm), tm.rvec, tm.lvec);

# TransferMatrix acting on a vector using *
Base.:*(tm::AbstractTransferMatrix, vec) = tm(vec);
Base.:*(vec, tm::AbstractTransferMatrix) = flip(tm)(vec);

@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::SingleTransferMatrix)::Nothing
    _collect_pin_ids!(st, x.above)
    _collect_pin_ids!(st, x.middle)
    _collect_pin_ids!(st, x.below)
    return nothing
end
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::RegTransferMatrix)::Nothing
    _collect_pin_ids!(st, x.tm)
    _collect_pin_ids!(st, x.lvec)
    _collect_pin_ids!(st, x.rvec)
    return nothing
end
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::ProductTransferMatrix)::Nothing
    for tm in x.tms
        _collect_pin_ids!(st, tm)
    end
    return nothing
end
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::Vector{<:AbstractTransferMatrix})::Nothing
    for i in eachindex(x)
        _collect_pin_ids!(st, @inbounds(x[i]))
    end
    return nothing
end

function _record_reclaim_pins!(x::SingleTransferMatrix, delta::Int)::Nothing
    _record_reclaim_pins!(x.above, delta)
    _record_reclaim_pins!(x.middle, delta)
    _record_reclaim_pins!(x.below, delta)
    return nothing
end
function _record_reclaim_pins!(x::RegTransferMatrix, delta::Int)::Nothing
    _record_reclaim_pins!(x.tm, delta)
    _record_reclaim_pins!(x.lvec, delta)
    _record_reclaim_pins!(x.rvec, delta)
    return nothing
end
function _record_reclaim_pins!(x::ProductTransferMatrix, delta::Int)::Nothing
    for tm in x.tms
        _record_reclaim_pins!(tm, delta)
    end
    return nothing
end
function _record_reclaim_pins!(x::Vector{<:AbstractTransferMatrix}, delta::Int)::Nothing
    for tm in x
        _record_reclaim_pins!(tm, delta)
    end
    return nothing
end

# Apply transfer factors right-to-left, eagerly freeing each GPU intermediate output
# once the next factor consumes it (or if a factor throws). Never frees the caller's
# input `vec`, the final returned tensor, or any intermediate aliased by `y`.
function _apply_chain(tms, vec)
    isempty(tms) && return vec
    if !_is_device_tensor(vec)
        return foldr((a, b) -> a(b), tms; init = vec)
    end
    return _with_reclaim_pins(tms, vec) do
        _apply_chain_device(tms, vec)
    end
end

function _apply_chain_device(tms, vec)
    x = vec
    try
        for k in reverse(eachindex(tms))
            y = tms[k](x)
            old = x
            x = y
            if old !== vec && !_may_alias_conservative(x, old) && !_may_alias_conservative(vec, old)
                _free_non_aliasing_gpu_tensor!(old, x, vec)
            end
        end
        out = x
        x = vec # ownership transfers to caller
        return out
    finally
        if x !== vec && !_may_alias_conservative(vec, x)
            _free_non_aliasing_gpu_tensor!(x, vec)
        end
    end
end

# TransferMatrix acting as a function
function (d::ProductTransferMatrix)(vec)
    length(d.tms) > 1 || return _apply_chain(d.tms, vec)
    allocator = last(d.tms).allocator
    if !(vec isa Union{TensorMap, BlockTensorMap}) || allocator isa DefaultAllocator ||
            !all(tm -> tm isa SingleTransferMatrix && tm.allocator === allocator, d.tms)
        return _apply_chain(d.tms, vec)
    end
    return _apply_buffered(d.tms, vec, allocator)
end

_transfer_tensortype(W::BlockTensorKit.TensorMapSumSpace, ::Type{M}) where {M} =
    BlockTensorKit.blocktensormaptype(spacetype(W), numout(W), numin(W), M)
_transfer_tensortype(W, ::Type{M}) where {M} =
    tensormaptype(spacetype(W), numout(W), numin(W), M)

# Internal toggle (default `true`): allocate `_apply_buffered`'s `out` lazily on the final
# transfer step (when `outalloc` is not a stack `BufferAllocator`) and ping-pong the two
# intermediate buffers when spaces match.
const _E1_LAZY_TRANSFER_OUT = Ref{Bool}(true)

@inline function _alloc_transfer_buffered_out(
        ::Type{M}, ::Type{TT}, Vout, ::Type{Tout}, outalloc, pins::Tuple
    ) where {M, TT, Tout}
    return _with_transfer_alloc_retry(M, :apply_buffered_out, Vout, Tout, pins) do
        isnothing(outalloc) ? TT(undef, Vout) :
            TensorOperations.tensoralloc(TT, Vout, Val(true), outalloc)
    end
end

@inline function _alloc_transfer_tmp(
        ::Type{M}, site::Symbol, W, ::Type{WT}, ::Type{T}, allocator, pins::Tuple
    ) where {M, WT, T}
    return _with_transfer_alloc_retry(M, site, W, T, pins) do
        TensorOperations.tensoralloc(WT, W, Val(true), allocator)
    end
end

# Apply a product of single-site transfer matrices, holding the intermediate (per-site) results
# in temporary scratch memory of `allocator` rather than leaving them to the garbage collector.
# The final result is a regular allocation, unless `outalloc` is given, in which case it is a
# temporary of that allocator which the caller releases. Falls back to the out-of-place
# application whenever no in-place transfer is available.
@noinline function _apply_buffered_device(
        tms::Union{AbstractVector, Tuple}, vec::Union{TensorMap, BlockTensorMap},
        allocator, outalloc, Vout, ::Type{Tout}, ::Type{M}
    ) where {Tout, M}
    return _with_reclaim_pins(tms, vec) do
        _apply_buffered_impl(tms, vec, allocator, outalloc, Vout, Tout, M)
    end
end

function _apply_buffered(
        tms::Union{AbstractVector, Tuple}, vec::Union{TensorMap, BlockTensorMap}, allocator, outalloc = nothing
    )
    isempty(tms) && return isnothing(outalloc) ? copy(vec) :
        copy!(TensorOperations.tensoralloc(typeof(vec), space(vec), Val(true), outalloc), vec)
    # check that every step has an in-place implementation, and gather the output type
    T = scalartype(vec)
    V = space(vec)
    for k in reverse(eachindex(tms))
        tm = tms[k]
        V = _transfer_space(tm, V)
        isnothing(V) && return _apply_chain(tms, vec)
        T = promote_type(
            T, scalartype(tm.above), scalartype(tm.below), _scalartype(tm.middle)
        )
    end
    T = TensorKit.promote_permute(T, sectortype(vec))
    M = TensorKit.similarstoragetype(storagetype(vec), T)
    if _is_device_storage(M)
        return _apply_buffered_device(tms, vec, allocator, outalloc, V, T, M)
    end
    return _apply_buffered_cpu(tms, vec, allocator, outalloc, V, T, M)
end

function _apply_buffered_cpu(
        tms::Union{AbstractVector, Tuple}, vec::Union{TensorMap, BlockTensorMap},
        allocator, outalloc, Vout, ::Type{Tout}, ::Type{M}
    ) where {Tout, M}
    TT_out = _transfer_tensortype(Vout, M)
    lazy_mode = _E1_LAZY_TRANSFER_OUT[]
    lazy_out = lazy_mode && !(outalloc isa BufferAllocator)
    out = lazy_out ? nothing : (
        isnothing(outalloc) ? TT_out(undef, Vout) :
            TensorOperations.tensoralloc(TT_out, Vout, Val(true), outalloc)
    )

    cp = try
        allocator_checkpoint!(allocator)
    catch
        if !isnothing(out) && !isnothing(outalloc)
            TensorOperations.tensorfree!(out, outalloc)
        end
        rethrow()
    end
    x = vec
    y = nothing
    spare = nothing
    returned = false
    try
        for k in reverse(eachindex(tms))
            tm = tms[k]
            if k == firstindex(tms)
                if !isnothing(spare)
                    old_spare = spare
                    spare = nothing
                    TensorOperations.tensorfree!(old_spare, allocator)
                end
                if isnothing(out)
                    out = isnothing(outalloc) ? TT_out(undef, Vout) :
                        TensorOperations.tensoralloc(TT_out, Vout, Val(true), outalloc)
                end
                y = out
            else
                W = _transfer_space(tm, space(x))
                WT = _transfer_tensortype(W, M)
                if lazy_mode && !isnothing(spare) && typeof(spare) === WT && space(spare) == W
                    y = spare
                    spare = nothing
                else
                    if !isnothing(spare)
                        old_spare = spare
                        spare = nothing
                        TensorOperations.tensorfree!(old_spare, allocator)
                    end
                    y = TensorOperations.tensoralloc(WT, W, Val(true), allocator)
                end
            end
            _apply_inplace!(y, tm, x)
            if x !== vec
                old = x
                x = y
                y = nothing
                if lazy_mode && k != firstindex(tms)
                    spare = old
                else
                    TensorOperations.tensorfree!(old, allocator)
                end
            else
                x = y
                y = nothing
            end
        end
        res = out::TT_out
        returned = true
        return res
    finally
        if !returned
            if !isnothing(spare) && spare !== vec && spare !== out
                TensorOperations.tensorfree!(spare, allocator)
            end
            if !isnothing(y) && y !== out && y !== vec && y !== spare
                TensorOperations.tensorfree!(y, allocator)
            end
            if x !== vec && x !== out && x !== spare && x !== y
                TensorOperations.tensorfree!(x, allocator)
            end
            if !isnothing(out) && !isnothing(outalloc)
                TensorOperations.tensorfree!(out, outalloc)
            end
        end
        allocator_reset!(allocator, cp)
    end
end

function _apply_buffered_impl(
        tms::Union{AbstractVector, Tuple}, vec::Union{TensorMap, BlockTensorMap},
        allocator, outalloc, Vout, ::Type{Tout}, ::Type{M}
    ) where {Tout, M}
    TT_out = _transfer_tensortype(Vout, M)
    # When `outalloc isa BufferAllocator`, `out` is carved from the stack allocator and must
    # outlive `allocator_reset!(allocator, cp)`, so allocate it before taking the checkpoint.
    # Otherwise allocate `out` lazily on the last step (`k == firstindex(tms)`) so `out` never
    # coexists with both intermediate buffers `x` and `y` (−1v peak).
    lazy_mode = _E1_LAZY_TRANSFER_OUT[]
    lazy_out = lazy_mode && !(outalloc isa BufferAllocator)
    out = lazy_out ? nothing : _alloc_transfer_buffered_out(M, TT_out, Vout, Tout, outalloc, (tms, vec))

    cp = try
        allocator_checkpoint!(allocator)
    catch
        if !isnothing(out)
            if isnothing(outalloc)
                _is_device_storage(storagetype(out)) && _free_temp_gpu_tensor!(out)
            else
                TensorOperations.tensorfree!(out, outalloc)
            end
        end
        rethrow()
    end
    x = vec
    y = nothing
    spare = nothing
    returned = false
    try
        for k in reverse(eachindex(tms))
            tm = tms[k]
            if k == firstindex(tms)
                if !isnothing(spare)
                    old_spare = spare
                    spare = nothing
                    TensorOperations.tensorfree!(old_spare, allocator)
                end
                if isnothing(out)
                    out = _alloc_transfer_buffered_out(M, TT_out, Vout, Tout, outalloc, (tms, vec, x, spare))
                end
                y = out
            else
                W = _transfer_space(tm, space(x))
                WT = _transfer_tensortype(W, M)
                if lazy_mode && !isnothing(spare) && typeof(spare) === WT && space(spare) == W
                    y = spare
                    spare = nothing
                else
                    if !isnothing(spare)
                        old_spare = spare
                        spare = nothing
                        TensorOperations.tensorfree!(old_spare, allocator)
                    end
                    y = _alloc_transfer_tmp(
                        M, :apply_buffered_tmp, W, WT, Tout, allocator, (tms, vec, x, out, spare)
                    )
                end
            end
            _apply_inplace!(y, tm, x)
            # `x` is an exclusively owned intermediate once `x !== vec`. On non-final steps in
            # lazy/ping-pong mode, stash `old` in `spare` for reuse on the next step (either
            # reused directly as `y` or freed before allocating `y`/`out`, so at most two
            # intermediates exist at any time); on the final step or when disabled, free it
            # immediately (no-op for stack allocators, `unsafe_free!` for `CUDAAllocator`).
            if x !== vec
                old = x
                x = y
                y = nothing
                if lazy_mode && k != firstindex(tms)
                    spare = old
                else
                    TensorOperations.tensorfree!(old, allocator)
                end
            else
                x = y
                y = nothing
            end
        end
        res = out::TT_out
        returned = true
        return res
    finally
        # On exception, release any live intermediates and any allocated unreturned `out` buffer.
        if !returned
            if !isnothing(spare) && spare !== vec && spare !== out
                TensorOperations.tensorfree!(spare, allocator)
            end
            if !isnothing(y) && y !== out && y !== vec && y !== spare
                TensorOperations.tensorfree!(y, allocator)
            end
            if x !== vec && x !== out && x !== spare && x !== y
                TensorOperations.tensorfree!(x, allocator)
            end
            if !isnothing(out)
                if isnothing(outalloc)
                    _is_device_storage(storagetype(out)) && _free_temp_gpu_tensor!(out)
                else
                    TensorOperations.tensorfree!(out, outalloc)
                end
            end
        end
        allocator_reset!(allocator, cp)
    end
end

# outputs of transfer matrices in the scratch space of a Krylov solve, see `apply_into_scratch`
function apply_into_scratch(tm::SingleTransferMatrix, x::Union{TensorMap, BlockTensorMap}, scratch::BufferAllocator)
    isnothing(_transfer_space(tm, space(x))) && return tm(x)
    return _apply_buffered((tm,), x, scratch, scratch)
end
function apply_into_scratch(d::ProductTransferMatrix, x::Union{TensorMap, BlockTensorMap}, scratch::BufferAllocator)
    all(tm -> tm isa SingleTransferMatrix, d.tms) || return d(x)
    return _apply_buffered(d.tms, x, scratch, scratch)
end
function apply_into_scratch(d::RegTransferMatrix, x::Union{TensorMap, BlockTensorMap}, scratch::BufferAllocator)
    if !_is_device_tensor(x)
        return regularize!(apply_into_scratch(d.tm, x, scratch), d.lvec, d.rvec; allocator = scratch)
    end
    return _with_reclaim_pins(d.lvec, d.rvec) do
        regularize!(apply_into_scratch(d.tm, x, scratch), d.lvec, d.rvec; allocator = scratch)
    end
end

_scalartype(::Nothing) = Bool
_scalartype(x) = scalartype(x)
_scalartype(::Type{Nothing}) = Bool
_scalartype(::Type{T}) where {T} = scalartype(T)

function VectorInterface.scalartype(::Type{<:SingleTransferMatrix{A, B, C}}) where {A, B, C}
    return promote_type(scalartype(A), _scalartype(B), scalartype(C))
end
function VectorInterface.scalartype(tm::ProductTransferMatrix)
    return mapreduce(scalartype, promote_type, tm.tms; init = Bool)
end
function VectorInterface.scalartype(::Type{<:ProductTransferMatrix{T}}) where {T}
    return isconcretetype(T) ? scalartype(T) : Any
end
function VectorInterface.scalartype(::Type{<:RegTransferMatrix{T, L, R}}) where {T, L, R}
    T_tm = isconcretetype(T) ? scalartype(T) : Any
    return promote_type(T_tm, scalartype(L), scalartype(R))
end
function VectorInterface.scalartype(tm::RegTransferMatrix)
    return promote_type(scalartype(tm.tm), scalartype(tm.lvec), scalartype(tm.rvec))
end

# the scalar type of the transfer of `x`
function _transfer_scalartype(x, O, A, Ab)
    T = promote_type(scalartype(x), _scalartype(O), scalartype(A), scalartype(Ab))
    return TensorKit.promote_permute(T, sectortype(x))
end

function _transfer_space(tm::SingleTransferMatrix, V)
    return tm.isflipped ? _transfer_left_space(V, tm.middle, tm.above, tm.below) :
        _transfer_right_space(V, tm.middle, tm.above, tm.below)
end

# Inference barrier (TTFX): the generator below depends on the types of `y` and `x`, so Julia
# only expands it for concrete (dispatch-tuple) argument types. Speculative inference through
# abstractly typed Krylov pool slots (e.g. `KrylovKit.RealVec` / `Union{TensorMap,
# BlockTensorMap}` with unresolved parameters) thus stops here instead of descending into
# `transfer_left!` -> TensorKit `_array_view_contract!` -> `Strided` kernels over `UnionAll`
# eltypes (~100 s of first-call inference for `InfiniteMPS`). Runtime calls always carry
# concrete types, so this adds no dispatch cost.
@generated function _apply_inplace!(y, tm::SingleTransferMatrix, x)
    # referencing the argument types marks the generator as type-dependent (see above)
    (isconcretetype(y) && isconcretetype(x)) || return :(_apply_inplace_impl!(y, tm, x))
    return :(_apply_inplace_impl!(y, tm, x))
end
function _apply_inplace_impl!(y, tm::SingleTransferMatrix, x)
    return if tm.isflipped
        transfer_left!(
            y, x, tm.middle, tm.above, tm.below, One(), Zero();
            tm.backend, tm.allocator
        )
    else
        transfer_right!(
            y, x, tm.middle, tm.above, tm.below, One(), Zero();
            tm.backend, tm.allocator
        )
    end
end

# KrylovKit solve-local vector recycling hooks (`src/apply.jl`).
function KrylovKit._supports_inplace_apply(
        tm::SingleTransferMatrix, x::Union{TensorMap, BlockTensorMap}
    )
    return !isnothing(_transfer_space(tm, space(x)))
end
function KrylovKit._apply_inplace!(
        y::Union{TensorMap, BlockTensorMap}, tm::SingleTransferMatrix, x::Union{TensorMap, BlockTensorMap}
    )
    V = _transfer_space(tm, space(x))
    isnothing(V) && return nothing
    T = _transfer_scalartype(x, tm.middle, tm.above, tm.below)
    (space(y) == V && scalartype(y) === T) || return nothing
    _apply_inplace!(y, tm, x)
    return y
end

function KrylovKit._supports_inplace_apply(
        d::ProductTransferMatrix, x::Union{TensorMap, BlockTensorMap}
    )
    isempty(d.tms) && return false
    all(tm -> tm isa SingleTransferMatrix, d.tms) || return false
    V = space(x)
    for k in reverse(eachindex(d.tms))
        V = _transfer_space(d.tms[k], V)
        isnothing(V) && return false
    end
    return true
end
@noinline function _apply_inplace_product_device!(
        dst::Union{TensorMap, BlockTensorMap}, tms, vec::Union{TensorMap, BlockTensorMap},
        allocator, ::Type{T}, ::Type{M}
    ) where {T, M}
    return _with_reclaim_pins(tms, vec, dst) do
        _apply_inplace_product_impl!(dst, tms, vec, allocator, T, M)
    end
end

function KrylovKit._apply_inplace!(
        dst::Union{TensorMap, BlockTensorMap}, d::ProductTransferMatrix, vec::Union{TensorMap, BlockTensorMap}
    )
    tms = d.tms
    isempty(tms) && return nothing
    if length(tms) == 1
        return KrylovKit._apply_inplace!(dst, only(tms), vec)
    end
    all(tm -> tm isa SingleTransferMatrix, tms) || return nothing
    T = scalartype(vec)
    V = space(vec)
    for k in reverse(eachindex(tms))
        tm = tms[k]
        V = _transfer_space(tm, V)
        isnothing(V) && return nothing
        T = promote_type(
            T, scalartype(tm.above), scalartype(tm.below), _scalartype(tm.middle)
        )
    end
    T = TensorKit.promote_permute(T, sectortype(vec))
    (space(dst) == V && scalartype(dst) === T) || return nothing

    allocator = last(tms).allocator
    M = TensorKit.similarstoragetype(storagetype(vec), T)
    if _is_device_storage(M)
        return _apply_inplace_product_device!(dst, tms, vec, allocator, T, M)
    end
    return _apply_inplace_product_cpu!(dst, tms, vec, allocator, T, M)
end

function _apply_inplace_product_cpu!(
        dst::Union{TensorMap, BlockTensorMap}, tms, vec::Union{TensorMap, BlockTensorMap},
        allocator, ::Type{T}, ::Type{M}
    ) where {T, M}
    cp = allocator_checkpoint!(allocator)
    x = vec
    y = nothing
    spare = nothing
    try
        for k in reverse(eachindex(tms))
            tm = tms[k]
            if k == firstindex(tms)
                if !isnothing(spare)
                    old_spare = spare
                    spare = nothing
                    TensorOperations.tensorfree!(old_spare, allocator)
                end
                y = dst
            else
                W = _transfer_space(tm, space(x))
                WT = _transfer_tensortype(W, M)
                if !isnothing(spare) && typeof(spare) === WT && space(spare) == W
                    y = spare
                    spare = nothing
                else
                    if !isnothing(spare)
                        old_spare = spare
                        spare = nothing
                        TensorOperations.tensorfree!(old_spare, allocator)
                    end
                    y = TensorOperations.tensoralloc(WT, W, Val(true), allocator)
                end
            end
            _apply_inplace!(y, tm, x)
            if x !== vec
                old = x
                x = y
                y = nothing
                if k != firstindex(tms)
                    spare = old
                else
                    TensorOperations.tensorfree!(old, allocator)
                end
            else
                x = y
                y = nothing
            end
        end
        return dst
    finally
        if !isnothing(spare) && spare !== vec && spare !== dst
            TensorOperations.tensorfree!(spare, allocator)
        end
        if !isnothing(y) && y !== dst && y !== vec && y !== spare
            TensorOperations.tensorfree!(y, allocator)
        end
        if x !== vec && x !== dst && x !== spare && x !== y
            TensorOperations.tensorfree!(x, allocator)
        end
        allocator_reset!(allocator, cp)
    end
end

function _apply_inplace_product_impl!(
        dst::Union{TensorMap, BlockTensorMap}, tms, vec::Union{TensorMap, BlockTensorMap},
        allocator, ::Type{T}, ::Type{M}
    ) where {T, M}
    cp = allocator_checkpoint!(allocator)
    x = vec
    y = nothing
    spare = nothing
    try
        for k in reverse(eachindex(tms))
            tm = tms[k]
            if k == firstindex(tms)
                if !isnothing(spare)
                    old_spare = spare
                    spare = nothing
                    _free_temp_tensor!(old_spare, allocator)
                end
                y = dst
            else
                W = _transfer_space(tm, space(x))
                WT = _transfer_tensortype(W, M)
                if !isnothing(spare) && typeof(spare) === WT && space(spare) == W
                    y = spare
                    spare = nothing
                else
                    if !isnothing(spare)
                        old_spare = spare
                        spare = nothing
                        _free_temp_tensor!(old_spare, allocator)
                    end
                    y = _alloc_transfer_tmp(
                        M, :apply_inplace_tmp, W, WT, T, allocator, (tms, vec, dst, x, spare)
                    )
                end
            end
            _apply_inplace!(y, tm, x)
            if x !== vec
                old = x
                x = y
                y = nothing
                if k != firstindex(tms)
                    spare = old
                else
                    _free_temp_tensor!(old, allocator)
                end
            else
                x = y
                y = nothing
            end
        end
        return dst
    finally
        if !isnothing(spare) && spare !== vec && spare !== dst
            _free_temp_tensor!(spare, allocator)
        end
        if !isnothing(y) && y !== dst && y !== vec && y !== spare
            _free_temp_tensor!(y, allocator)
        end
        if x !== vec && x !== dst && x !== spare && x !== y
            _free_temp_tensor!(x, allocator)
        end
        allocator_reset!(allocator, cp)
    end
end

function KrylovKit._supports_inplace_apply(d::RegTransferMatrix, x::Union{TensorMap, BlockTensorMap})
    return KrylovKit._supports_inplace_apply(d.tm, x)
end
function _apply_inplace_reg!(
        y::Union{TensorMap, BlockTensorMap}, d::RegTransferMatrix, x::Union{TensorMap, BlockTensorMap}
    )
    w = KrylovKit._apply_inplace!(y, d.tm, x)
    isnothing(w) && return nothing
    return regularize!(w, d.lvec, d.rvec; allocator = _operator_allocator(d.tm))
end
function KrylovKit._apply_inplace!(
        y::Union{TensorMap, BlockTensorMap}, d::RegTransferMatrix, x::Union{TensorMap, BlockTensorMap}
    )
    _is_device_tensor(x) || return _apply_inplace_reg!(y, d, x)
    return _with_reclaim_pins(d.lvec, d.rvec) do
        _apply_inplace_reg!(y, d, x)
    end
end
function (d::SingleTransferMatrix)(vec)
    return if d.isflipped
        transfer_left(vec, d.middle, d.above, d.below; d.backend, d.allocator)
    else
        transfer_right(vec, d.middle, d.above, d.below; d.backend, d.allocator)
    end
end;
function (d::RegTransferMatrix)(vec)
    if !_is_device_tensor(vec)
        return regularize!(d.tm * vec, d.lvec, d.rvec; allocator = _operator_allocator(d.tm))
    end
    return _with_reclaim_pins(d.lvec, d.rvec) do
        regularize!(d.tm * vec, d.lvec, d.rvec; allocator = _operator_allocator(d.tm))
    end
end

# constructors
TransferMatrix(a; kwargs...) = TransferMatrix(a, nothing, a; kwargs...);
TransferMatrix(a, b; kwargs...) = TransferMatrix(a, nothing, b; kwargs...);
function TransferMatrix(
        a::AbstractTensorMap, b, c::AbstractTensorMap, isflipped = false;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, a) : backend
    return SingleTransferMatrix(a, b, c, isflipped, backend_eff, allocator)
end
function TransferMatrix(
        a::AbstractVector, b, c::AbstractVector, isflipped = false;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    tot = ProductTransferMatrix(
        convert(Vector, TransferMatrix.(a, b, c; backend, allocator))
    )
    return isflipped ? flip(tot) : tot
end

regularize(t::AbstractTransferMatrix, lvec, rvec) = RegTransferMatrix(t, lvec, rvec);

function regularize!(
        v::MPSBondTensor, lvec::MPSBondTensor, rvec::MPSBondTensor;
        allocator = DefaultAllocator(),
    )
    return @plansor allocator = allocator v[-1; -2] -= lvec[1; 2] * v[2; 1] * rvec[-1; -2]
end

function regularize!(
        v::MPSTensor, lvec::MPSBondTensor, rvec::MPSBondTensor;
        allocator = DefaultAllocator(),
    )
    return @plansor allocator = allocator v[-1 -2; -3] -= lvec[1; 2] * v[2 -2; 1] * rvec[-1; -3]
end

function regularize!(
        v::AbstractTensorMap{T, S, 1, 2} where {T, S}, lvec::MPSBondTensor,
        rvec::MPSBondTensor;
        allocator = DefaultAllocator(),
    )
    return @plansor allocator = allocator v[-1; -2 -3] -= lvec[1; 2] * v[2; -2 1] * rvec[-1; -3]
end

function regularize!(
        v::MPOTensor, lvec::MPSTensor, rvec::MPSTensor;
        allocator = DefaultAllocator(),
    )
    return @plansor allocator = allocator v[-1 -2; -3 -4] -= v[1 2; -3 3] * lvec[3 2; 1] * rvec[-1 -2; -4]
end

function regularize!(
        v::MPOTensor, lvec::MPSBondTensor, rvec::MPSBondTensor;
        allocator = DefaultAllocator(),
    )
    if _is_device_tensor(v)
        res = _gpu_regularize_bond!(v, lvec, rvec)
        !isnothing(res) && return res
    end
    λ = @plansor allocator = allocator lvec[2; 1] * removeunit(removeunit(v, 3), 2)[1; 2]
    r_ins = insertleftunit(insertrightunit(rvec, 1; dual = isdual(space(v, 2))), 3)
    if !_is_device_tensor(v)
        return add!(v, r_ins, -λ)
    end
    try
        return _add_tensor!(v, r_ins, -λ)
    finally
        (_may_alias_conservative(v, r_ins) || _may_alias_conservative(rvec, r_ins)) ||
            _free_non_aliasing_gpu_tensor!(r_ins, v, rvec)
    end
end
