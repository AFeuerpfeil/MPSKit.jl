# ------------------------------------------
# | transfers for (vector, tensor, tensor) |
# ------------------------------------------

# transfer of density matrix (with possible utility legs in its domain) by generic mps tensors

"""
    transfer_left(v, A, Ā)

apply a transfer matrix to the left.

```
 ┌─A─
-v │
 └─Ā─
```
"""
@generated function transfer_left(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:v, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, 2:(N₂ + 1), -(N₁ + 1))
    t_bot = tensorexpr(:Abar, (1, (3:(N₂ + 1))...), -1)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return macroexpand(
            @__MODULE__, :(return @tensor backend = backend allocator = allocator $t_out := $t_in * $t_top * conj($t_bot))
        )
    end
    return macroexpand(
        @__MODULE__, :(return @plansor backend = backend allocator = allocator $t_out := $t_in * $t_top * conj($t_bot))
    )
end

"""
    transfer_right(v, A, Ā)
    
apply a transfer matrix to the right.

```
─A─┐
 │ v-
─Ā─┘
```
"""
@generated function transfer_right(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:v, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, (-1, reverse(3:(N₂ + 1))...), 1)
    t_bot = tensorexpr(:Abar, (-(N₁ + 1), reverse(3:(N₂ + 1))...), 2)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return macroexpand(
            @__MODULE__, :(return @tensor backend = backend allocator = allocator $t_out := $t_top * conj($t_bot) * $t_in)
        )
    end
    return macroexpand(
        @__MODULE__, :(return @plansor backend = backend allocator = allocator $t_out := $t_top * conj($t_bot) * $t_in)
    )
end

# transfer, but the upper A is an excited tensor
function transfer_left(v::MPSBondTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1; -2 -3] := v[1; 2] * A[2 3; -2 -3] * conj(Ab[1 3; -1])
    end
    return @plansor backend = backend allocator = allocator t[-1; -2 -3] := v[1; 2] * A[2 3; -2 -3] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPSBondTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1; -2 -3] := A[-1 3; -2 1] * v[1; 2] * conj(Ab[-3 3; 2])
    end
    return @plansor backend = backend allocator = allocator t[-1; -2 -3] := A[-1 3; -2 1] * v[1; 2] * conj(Ab[-3 3; 2])
end

# transfer, but the upper A is an excited tensor and there is an mpo leg being passed through
function transfer_left(v::MPSTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[1 -2; 4] * A[4 2; -3 -4] * conj(Ab[1 2; -1])
    end
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[1 3; 4] * A[4 5; -3 -4] * τ[3 2; 5 -2] * conj(Ab[1 2; -1])
end

function transfer_right(v::MPSTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 3; -3 5] * conj(Ab[-4 3; 1]) * v[5 -2; 1]
    end
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 4; -3 5] * τ[-2 3; 4 2] * conj(Ab[-4 3; 1]) * v[5 2; 1]
end

# the transfer operation of a density matrix with a utility leg in its codomain is ill defined - how should one braid the utility leg?
# hence the checks - to make sure that this operation is uniquely defined
function transfer_left(v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @tensor backend = backend allocator = allocator v[-1 -2; -3] := v[1 -2; 4] * A[4 3; -3] * conj(Ab[1 3; -1])
    end
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] := v[1 2; 4] * A[4 5; -3] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @tensor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 4; 1] * conj(Ab[-3 4; 5]) * v[1 -2; 5]
    end
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
end
# similar for Matrix Product Density Operators
function transfer_left(
        v::MPSTensor{S}, A::GenericMPSTensor{S, 3}, Ab::GenericMPSTensor{S, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @tensor backend = backend allocator = allocator v[-1 -2; -3] := v[1 -2; 8] * A[8 2 4; -3] * conj(Ab[1 2 4; -1])
    end
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] ≔ v[1 3; 8] * A[8 7 6; -3] * τ[3 2; 7 5] * τ[5 4; 6 -2] *
        conj(Ab[1 2 4; -1])
end
function transfer_right(
        v::MPSTensor{S}, A::GenericMPSTensor{S, 3}, Ab::GenericMPSTensor{S, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @tensor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 4 2; 1] * conj(Ab[-3 4 2; 8]) * v[1 -2; 8]
    end
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] ≔ A[-1 4 2; 1] * τ[-2 6; 4 5] * τ[5 7; 2 3] *
        conj(Ab[-3 6 7; 8]) * v[1 3; 8]
end

# the transfer operation with a utility leg in both the domain and codomain is also ill defined - only due to the codomain utility space
function transfer_left(v::MPOTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[1 -2; -3 4] * A[4 3; -4] * conj(Ab[1 3; -1])
    end
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[1 2; -3 4] * A[4 5; -4] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPOTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 4; 1] * conj(Ab[-4 4; 5]) * v[1 -2; -3 5]
    end
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-4 4; 5]) * v[1 3; -3 5]
end

#transfer for 2 mpo tensors
function transfer_left(v::MPSBondTensor, A::MPOTensor, B::MPOTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1; -2] := v[1; 2] * A[2 3; 4 -2] * conj(B[1 3; 4 -1])
    end
    return @plansor backend = backend allocator = allocator t[-1; -2] := v[1; 2] * A[2 3; 4 -2] * conj(B[1 3; 4 -1])
end
function transfer_right(v::MPSBondTensor, A::MPOTensor, B::MPOTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1; -2] := A[-1 3; 4 1] * conj(B[-2 3; 4 2]) * v[1; 2]
    end
    return @plansor backend = backend allocator = allocator t[-1; -2] := A[-1 3; 4 1] * conj(B[-2 3; 4 2]) * v[1; 2]
end

# ----------------------------------------------------
# | transfers for (vector, operator, tensor, tensor) |
# ----------------------------------------------------

transfer_left(v, ::Nothing, A, B; kwargs...) = transfer_left(v, A, B; kwargs...);
transfer_right(v, ::Nothing, A, B; kwargs...) = transfer_right(v, A, B; kwargs...);
# Helpers for asymmetric (rectangular MPO) blockwise gating and single OOM retry on the
# dense transfer fallback path (CPU path remains completely untouched and bit-identical).
@inline function _blockwise_eligible_inplace(y, x, O, A, Ab)::Bool
    (y isa TensorMap && sectortype(y) == sectortype(x)) || return false
    (numout(y) == 2 && numin(y) == 1) || return false
    _blockwise_eligible_common(x, O, A, Ab) || return false
    return !(
        y === x || _may_alias_conservative(y, x) || _may_alias_conservative(y, O) ||
            _may_alias_conservative(y, A) || _may_alias_conservative(y, Ab)
    )
end

function _select_blockwise_chunks_with_out(
        y::MPSTensor, x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor
    )::Int
    k = _select_blockwise_chunks(y, x, O, A, Ab)
    k > 0 && return k
    Defaults.transfer_blockwise_mode() === :auto || return 0
    M = storagetype(y)
    _is_device_storage(M) || return 0
    _blockwise_eligible_inplace(y, x, O, A, Ab) || return 0
    x_bytes = Int64(length(x.data)) * Int64(sizeof(scalartype(x)))
    y_bytes = Int64(length(y.data)) * Int64(sizeof(scalartype(y)))
    y_bytes > x_bytes || return 0
    min_bytes = Int64(Defaults.transfer_min_bytes())
    y_bytes < min_bytes && return 0
    free_b = _device_free_vram_bytes(M)
    free_i64 = isnothing(free_b) ? nothing : Int64(free_b)
    frac = Defaults.transfer_blockwise_vram_frac()
    d_in = ceil(Int, Float64(dim(space(A, 2))))
    k_out = _choose_auto_blockwise_chunks(y_bytes, free_i64, frac, d_in; min_bytes)
    if k_out > 0
        _log_tier_decision(
            :blockwise_transfer, (:inplace_out, :auto, true, k_out, y_bytes, d_in),
            "Blockwise transfer decision";
            path = :inplace, engaged = true, chunks = k_out, mode = :auto,
            reason = :output_bytes, v_bytes = y_bytes, x_bytes, y_bytes,
            free_vram_bytes = free_i64, vram_fraction = frac, d_in, is_device = true,
        )
    end
    return k_out
end

@inline function _transfer_space_bytes(V_out, ::Type{T})::Int64 where {T}
    bytes = Float64(TensorKit.dim(V_out)) * Float64(sizeof(T))
    return ceil(Int64, min(bytes, Float64(typemax(Int64) ÷ 8)))
end

function _select_blockwise_chunks_oop_with_out(
        ::Val{dir}, x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor
    )::Int where {dir}
    k = _select_blockwise_chunks_oop(x, O, A, Ab)
    k > 0 && return k
    Defaults.transfer_blockwise_mode() === :auto || return 0
    M = storagetype(x)
    _is_device_storage(M) || return 0
    _blockwise_eligible_common(x, O, A, Ab) || return 0
    V_out = dir === :left ? _transfer_left_space(space(x), O, A, Ab) :
        _transfer_right_space(space(x), O, A, Ab)
    isnothing(V_out) && return 0
    x_bytes = Int64(length(x.data)) * Int64(sizeof(scalartype(x)))
    y_bytes = _transfer_space_bytes(V_out, _transfer_scalartype(x, O, A, Ab))
    y_bytes > x_bytes || return 0
    min_bytes = Int64(Defaults.transfer_min_bytes())
    y_bytes < min_bytes && return 0
    free_b = _device_free_vram_bytes(M)
    free_i64 = isnothing(free_b) ? nothing : Int64(free_b)
    frac = Defaults.transfer_blockwise_vram_frac()
    d_in = ceil(Int, Float64(dim(space(A, 2))))
    k_out = _choose_auto_blockwise_chunks(y_bytes, free_i64, frac, d_in; min_bytes)
    if k_out > 0
        _log_tier_decision(
            :blockwise_transfer, (:oop_out, :auto, true, k_out, y_bytes, d_in),
            "Blockwise transfer decision";
            path = :oop, engaged = true, chunks = k_out, mode = :auto,
            reason = :output_bytes, v_bytes = y_bytes, x_bytes, y_bytes,
            free_vram_bytes = free_i64, vram_fraction = frac, d_in, is_device = true,
        )
    end
    return k_out
end

@noinline function _transfer_oom_reclaim!(pins::Tuple = ())::Bool
    b = active_device_backend()
    (!is_device(b) || is_capturing(b)) && return false
    if isempty(pins)
        reclaim_device_memory!(; gc = false)
    else
        _reclaim_device_memory_with_pins!(pins; gc = false)
    end
    return true
end

@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::JordanMPOTensor)::Nothing
    tensors = x.tensors
    for i in eachindex(tensors)
        _collect_pin_ids!(st, @inbounds(tensors[i]))
    end
    return nothing
end

function _record_reclaim_pins!(x::JordanMPOTensor, delta::Int)::Nothing
    _record_reclaim_pins!(x.tensors, delta)
    return nothing
end

@inline _transfer_retry_chunks()::Int =
    max(Defaults.transfer_chunk_count(), last(_BLOCKWISE_CHUNK_CANDIDATES))

#mpo transfer
function transfer_left(x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    k = _select_blockwise_chunks_oop_with_out(Val(:left), x, O, A, Ab)
    if k > 0
        y = _alloc_transfer_out(Val(:left), x, O, A, Ab)
        return _blockwise_transfer_left!(y, x, O, A, Ab, One(), Zero(), backend, allocator; chunks = k)
    end
    is_bos = BraidingStyle(sectortype(x)) isa Bosonic
    if !_is_device_storage(storagetype(x)) || Defaults.transfer_blockwise_mode() === :off
        if is_bos
            return @tensor backend = backend allocator = allocator y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
        end
        return @plansor backend = backend allocator = allocator y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
    end
    try
        if is_bos
            _maybe_transfer_alloc_hook(:transfer_left_dense, space(x), scalartype(x))
            return @tensor backend = backend allocator = allocator y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
        end
        return @plansor backend = backend allocator = allocator y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
    catch err
        if _is_oom_error(err) && is_bos && _blockwise_eligible_common(x, O, A, Ab) &&
                _transfer_oom_reclaim!((x, O, A, Ab))
            k_retry = _transfer_retry_chunks()
            _log_tier_decision(
                :blockwise_transfer, (:oom_retry, :oop, :left, k_retry),
                "Blockwise transfer OOM retry";
                path = :oop, dir = :left, engaged = true, chunks = k_retry,
                reason = :oom_retry, is_device = true,
            )
            y = _alloc_transfer_out(Val(:left), x, O, A, Ab)
            try
                return _blockwise_transfer_left!(y, x, O, A, Ab, One(), Zero(), backend, allocator; chunks = k_retry)
            catch
                _free_temp_gpu_tensor!(y)
                rethrow()
            end
        end
        rethrow()
    end
end
function transfer_right(v::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    k = _select_blockwise_chunks_oop_with_out(Val(:right), v, O, A, Ab)
    if k > 0
        y = _alloc_transfer_out(Val(:right), v, O, A, Ab)
        return _blockwise_transfer_right!(y, v, O, A, Ab, One(), Zero(), backend, allocator; chunks = k)
    end
    is_bos = BraidingStyle(sectortype(v)) isa Bosonic
    if !_is_device_storage(storagetype(v)) || Defaults.transfer_blockwise_mode() === :off
        if is_bos
            return @tensor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
        end
        return @plansor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
    end
    try
        if is_bos
            _maybe_transfer_alloc_hook(:transfer_right_dense, space(v), scalartype(v))
            return @tensor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
        end
        return @plansor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
    catch err
        if _is_oom_error(err) && is_bos && _blockwise_eligible_common(v, O, A, Ab) &&
                _transfer_oom_reclaim!((v, O, A, Ab))
            k_retry = _transfer_retry_chunks()
            _log_tier_decision(
                :blockwise_transfer, (:oom_retry, :oop, :right, k_retry),
                "Blockwise transfer OOM retry";
                path = :oop, dir = :right, engaged = true, chunks = k_retry,
                reason = :oom_retry, is_device = true,
            )
            y = _alloc_transfer_out(Val(:right), v, O, A, Ab)
            try
                return _blockwise_transfer_right!(y, v, O, A, Ab, One(), Zero(), backend, allocator; chunks = k_retry)
            catch
                _free_temp_gpu_tensor!(y)
                rethrow()
            end
        end
        rethrow()
    end
end

#mpo transfer, but with A an excitation-tensor
function transfer_left(v::MPSTensor, O::MPOTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
    end
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
end
function transfer_right(v::MPSTensor, O::MPOTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 4; -3 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; 1]
    end
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 4; -3 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; 1]
end

#mpo transfer, with an excitation leg
function transfer_left(v::MPOTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator v[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
    end
    return @plansor backend = backend allocator = allocator v[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
end
function transfer_right(v::MPOTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    if BraidingStyle(sectortype(v)) isa Bosonic
        return @tensor backend = backend allocator = allocator v[-1 -2; -3 -4] := A[-1 4; 5] * O[-2 2; 4 3] *
            conj(Ab[-4 2; 1]) * v[5 3; -3 1]
    end
    return @plansor backend = backend allocator = allocator v[-1 -2; -3 -4] := A[-1 4; 5] * O[-2 2; 4 3] *
        conj(Ab[-4 2; 1]) * v[5 3; -3 1]
end

# density matrix transfer
# braid handedness dependent on MPO-to-MPS conversion
function transfer_left(
        x::MPSTensor, O::MPOTensor, A::GenericMPSTensor{<:Any, 3}, Ab::GenericMPSTensor{<:Any, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return @plansor backend = backend allocator = allocator y[-1 -2; -3] ≔ x[1 2; 6] * A[6 7 8; -3] * O[2 3; 7 5] * τ[5 4; 8 -2] *
        conj(Ab[1 3 4; -1])
end
function transfer_right(
        x::MPSTensor, O::MPOTensor, A::GenericMPSTensor{<:Any, 3}, Ab::GenericMPSTensor{<:Any, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return @plansor backend = backend allocator = allocator y[-1 -2; -3] ≔ A[-1 4 2; 1] * O[-2 6; 4 5] * τ[5 7; 2 3] *
        conj(Ab[-3 6 7; 8]) * x[1 3; 8]
end

# ------------------------------------------------------------
# | in-place (accumulating) transfers: y ← β * y + α * T(x)  |
# ------------------------------------------------------------
# These mirror the index conventions of the out-of-place `transfer_left`/`transfer_right`
# exactly (same `@plansor` expressions), but write into a preallocated `y`. They allow
# accumulating the contributions of several MPO entries into a single destination, and
# filling preallocated scratch buffers, without creating garbage.

_iszero_scalar(β) = β isa Zero || iszero(β)

# `@_plansor_inplace backend allocator α β y[...] := rhs` expands to an overwrite (for `β = 0`,
# such that uninitialized memory in `y` is never read) or a rescale + accumulate otherwise.
macro _tensor_inplace(backend, allocator, α, β, ex)
    (ex isa Expr && ex.head in (:(:=), :(≔))) ||
        throw(ArgumentError("expected `y[...] := rhs`"))
    lhs, rhs = ex.args
    y = lhs.args[1]
    return esc(
        quote
            if $(GlobalRef(MPSKit, :_iszero_scalar))($β)
                @tensor backend = $backend allocator = $allocator $lhs = $α * $rhs
            else
                isone($β) || $(GlobalRef(MPSKit, :_scale_tensor!))($y, $β)
                @tensor backend = $backend allocator = $allocator $lhs += $α * $rhs
            end
            $y
        end
    )
end

macro _plansor_inplace(backend, allocator, α, β, ex)
    (ex isa Expr && ex.head in (:(:=), :(≔))) ||
        throw(ArgumentError("expected `y[...] := rhs`"))
    lhs, rhs = ex.args
    y = lhs.args[1]
    return esc(
        quote
            if $(GlobalRef(MPSKit, :_iszero_scalar))($β)
                @plansor backend = $backend allocator = $allocator $lhs = $α * $rhs
            else
                isone($β) || $(GlobalRef(MPSKit, :_scale_tensor!))($y, $β)
                @plansor backend = $backend allocator = $allocator $lhs += $α * $rhs
            end
            $y
        end
    )
end

"""
    transfer_left!(y, x, [O], A, Ā, α, β; backend, allocator) -> y
    transfer_right!(y, x, [O], A, Ā, α, β; backend, allocator) -> y

In-place versions of [`transfer_left`](@ref) and [`transfer_right`](@ref), computing
`y ← β * y + α * transfer(x, [O], A, Ā)`. For `β = 0` (or `Zero()`), `y` is overwritten.
"""
function transfer_left! end
function transfer_right! end

@generated function transfer_left!(
        y::AbstractTensorMap{<:Any, S, 1, N₁},
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:y, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, 2:(N₂ + 1), -(N₁ + 1))
    t_bot = tensorexpr(:Abar, (1, (3:(N₂ + 1))...), -1)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return macroexpand(
            @__MODULE__,
            :(return @_tensor_inplace backend allocator α β $t_out := $t_in * $t_top * conj($t_bot))
        )
    end
    return macroexpand(
        @__MODULE__,
        :(return @_plansor_inplace backend allocator α β $t_out := $t_in * $t_top * conj($t_bot))
    )
end
@generated function transfer_right!(
        y::AbstractTensorMap{<:Any, S, 1, N₁},
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:y, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, (-1, reverse(3:(N₂ + 1))...), 1)
    t_bot = tensorexpr(:Abar, (-(N₁ + 1), reverse(3:(N₂ + 1))...), 2)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return macroexpand(
            @__MODULE__,
            :(return @_tensor_inplace backend allocator α β $t_out := $t_top * conj($t_bot) * $t_in)
        )
    end
    return macroexpand(
        @__MODULE__,
        :(return @_plansor_inplace backend allocator α β $t_out := $t_top * conj($t_bot) * $t_in)
    )
end

# utility leg in the codomain, passed through by braiding
function transfer_left!(
        y::MPSTensor{S}, v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3] := v[1 -2; 4] * A[4 3; -3] * conj(Ab[1 3; -1])
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3] := v[1 2; 4] * A[4 5; -3] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right!(
        y::MPSTensor{S}, v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3] := A[-1 4; 1] * conj(Ab[-3 4; 5]) * v[1 -2; 5]
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
end

# QP transfers with no MPO (`O === nothing`): utility leg passed through by braiding
function transfer_left!(
        y::MPOTensor, v::MPSTensor, A::MPOTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if BraidingStyle(sectortype(y)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := v[1 -2; 4] * A[4 2; -3 -4] * conj(Ab[1 2; -1])
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := v[1 3; 4] * A[4 5; -3 -4] * τ[3 2; 5 -2] * conj(Ab[1 2; -1])
end
function transfer_right!(
        y::MPOTensor, v::MPSTensor, A::MPOTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if BraidingStyle(sectortype(y)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 3; -3 5] * conj(Ab[-4 3; 1]) * v[5 -2; 1]
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 4; -3 5] * τ[-2 3; 4 2] * conj(Ab[-4 3; 1]) * v[5 2; 1]
end
function transfer_left!(
        y::MPOTensor{S}, v::MPOTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := v[1 -2; -3 4] * A[4 3; -4] * conj(Ab[1 3; -1])
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := v[1 2; -3 4] * A[4 5; -4] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right!(
        y::MPOTensor{S}, v::MPOTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    if BraidingStyle(sectortype(S)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 4; 1] * conj(Ab[-4 4; 5]) * v[1 -2; -3 5]
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-4 4; 5]) * v[1 3; -3 5]
end

# signatures without a dedicated in-place contraction (e.g. tensors with several physical legs)
function transfer_left!(y, v, O, A, Ab, α::Number, β::Number; kwargs...)
    x = transfer_left(v, O, A, Ab; kwargs...)
    if !_is_device_tensor(x)
        return _accumulate!(y, x, α, β)
    end
    try
        return _accumulate!(y, x, α, β)
    finally
        # `x` is a freshly allocated transfer output consumed by `_accumulate!`;
        # guard against aliasing `y` or `v` in case an overload returns an input.
        (_may_alias_conservative(y, x) || _may_alias_conservative(v, x)) ||
            _free_non_aliasing_gpu_tensor!(x, y, v)
    end
end
function transfer_right!(y, v, O, A, Ab, α::Number, β::Number; kwargs...)
    x = transfer_right(v, O, A, Ab; kwargs...)
    if !_is_device_tensor(x)
        return _accumulate!(y, x, α, β)
    end
    try
        return _accumulate!(y, x, α, β)
    finally
        # `x` is a freshly allocated transfer output consumed by `_accumulate!`;
        # guard against aliasing `y` or `v` in case an overload returns an input.
        (_may_alias_conservative(y, x) || _may_alias_conservative(v, x)) ||
            _free_non_aliasing_gpu_tensor!(x, y, v)
    end
end
_accumulate!(y, x, α, β) = _iszero_scalar(β) ? _scale_tensor!(y, x, α) : _add_tensor!(y, x, α, β)

function transfer_left!(y, v, ::Nothing, A, Ab, α::Number, β::Number; kwargs...)
    return transfer_left!(y, v, A, Ab, α, β; kwargs...)
end
function transfer_right!(y, v, ::Nothing, A, Ab, α::Number, β::Number; kwargs...)
    return transfer_right!(y, v, A, Ab, α, β; kwargs...)
end

# mpo transfer (`O` may also be a `BraidingTensor`, representing an identity MPO entry)
function transfer_left!(
        y::MPSTensor, x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    k = _select_blockwise_chunks_with_out(y, x, O, A, Ab)
    if k > 0
        return _blockwise_transfer_left!(y, x, O, A, Ab, α, β, backend, allocator; chunks = k)
    end
    is_bos = BraidingStyle(sectortype(y)) isa Bosonic
    if !_is_device_storage(storagetype(y)) || Defaults.transfer_blockwise_mode() === :off
        if is_bos
            return @_tensor_inplace backend allocator α β y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
        end
        return @_plansor_inplace backend allocator α β y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
    end
    # Scale `y` by `β` once before the contraction so an OOM retry never double-scales `y`.
    β_zero = _iszero_scalar(β)
    if !β_zero && !isone(β)
        _scale_tensor!(y, β)
    end
    β_eff = β_zero ? Zero() : One()
    try
        if is_bos
            _maybe_transfer_alloc_hook(:transfer_left_dense, space(y), scalartype(y))
            return @_tensor_inplace backend allocator α β_eff y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
        end
        return @_plansor_inplace backend allocator α β_eff y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
    catch err
        if _is_oom_error(err) && is_bos && _blockwise_eligible_inplace(y, x, O, A, Ab) &&
                _transfer_oom_reclaim!((y, x, O, A, Ab))
            k_retry = _transfer_retry_chunks()
            _log_tier_decision(
                :blockwise_transfer, (:oom_retry, :inplace, :left, k_retry),
                "Blockwise transfer OOM retry";
                path = :inplace, dir = :left, engaged = true, chunks = k_retry,
                reason = :oom_retry, is_device = true,
            )
            return _blockwise_transfer_left!(y, x, O, A, Ab, α, β_eff, backend, allocator; chunks = k_retry)
        end
        rethrow()
    end
end
function transfer_right!(
        y::MPSTensor, v::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    k = _select_blockwise_chunks_with_out(y, v, O, A, Ab)
    if k > 0
        return _blockwise_transfer_right!(y, v, O, A, Ab, α, β, backend, allocator; chunks = k)
    end
    is_bos = BraidingStyle(sectortype(y)) isa Bosonic
    if !_is_device_storage(storagetype(y)) || Defaults.transfer_blockwise_mode() === :off
        if is_bos
            return @_tensor_inplace backend allocator α β y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
        end
        return @_plansor_inplace backend allocator α β y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
    end
    # Scale `y` by `β` once before the contraction so an OOM retry never double-scales `y`.
    β_zero = _iszero_scalar(β)
    if !β_zero && !isone(β)
        _scale_tensor!(y, β)
    end
    β_eff = β_zero ? Zero() : One()
    try
        if is_bos
            _maybe_transfer_alloc_hook(:transfer_right_dense, space(y), scalartype(y))
            return @_tensor_inplace backend allocator α β_eff y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
        end
        return @_plansor_inplace backend allocator α β_eff y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
    catch err
        if _is_oom_error(err) && is_bos && _blockwise_eligible_inplace(y, v, O, A, Ab) &&
                _transfer_oom_reclaim!((y, v, O, A, Ab))
            k_retry = _transfer_retry_chunks()
            _log_tier_decision(
                :blockwise_transfer, (:oom_retry, :inplace, :right, k_retry),
                "Blockwise transfer OOM retry";
                path = :inplace, dir = :right, engaged = true, chunks = k_retry,
                reason = :oom_retry, is_device = true,
            )
            return _blockwise_transfer_right!(y, v, O, A, Ab, α, β_eff, backend, allocator; chunks = k_retry)
        end
        rethrow()
    end
end

# QP mpo transfers (kicked-bond excitation tensor `A::MPOTensor` and propagating `v::MPOTensor`)
function transfer_left!(
        y::MPOTensor, v::MPSTensor, O::MPOTensor, A::MPOTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if BraidingStyle(sectortype(y)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
end
function transfer_right!(
        y::MPOTensor, v::MPSTensor, O::MPOTensor, A::MPOTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if BraidingStyle(sectortype(y)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 4; -3 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; 1]
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 4; -3 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; 1]
end
function transfer_left!(
        y::MPOTensor, v::MPOTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if BraidingStyle(sectortype(y)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
end
function transfer_right!(
        y::MPOTensor, v::MPOTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    if BraidingStyle(sectortype(y)) isa Bosonic
        return @_tensor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 4; 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; -3 1]
    end
    return @_plansor_inplace backend allocator α β y[-1 -2; -3 -4] := A[-1 4; 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; -3 1]
end

# Output space of the transfer of a vector with space `Vx`, for the signatures that have an
# in-place implementation (including `JordanMPOTensor` and QP boundary legs); `nothing` if none.
const _InplaceTransferMiddle = Union{Nothing, TensorMap, BraidingTensor, JordanMPOTensor}
function _transfer_left_space(Vx, O, A, Ab)
    _has_inplace_transfer(Vx, O, A, Ab) || return nothing
    Vout = O === nothing ? (numout(Vx) == 1 ? nothing : codomain(Vx)[2]) :
        right_virtualspace(O)'
    cod = isnothing(Vout) ? right_virtualspace(Ab) : (right_virtualspace(Ab) ⊗ Vout)
    dom = numin(Vx) == 2 ? (domain(Vx)[1] ⊗ right_virtualspace(A)) :
        numin(A) == 2 ? (domain(A)[1] ⊗ right_virtualspace(A)) :
        right_virtualspace(A)
    return cod ← dom
end
function _transfer_right_space(Vx, O, A, Ab)
    _has_inplace_transfer(Vx, O, A, Ab) || return nothing
    Vout = O === nothing ? (numout(Vx) == 1 ? nothing : codomain(Vx)[2]) :
        left_virtualspace(O)
    cod = isnothing(Vout) ? left_virtualspace(A) : (left_virtualspace(A) ⊗ Vout)
    dom = numin(Vx) == 2 ? (domain(Vx)[1] ⊗ left_virtualspace(Ab)) :
        numin(A) == 2 ? (domain(A)[1] ⊗ left_virtualspace(Ab)) :
        left_virtualspace(Ab)
    return cod ← dom
end
function _has_inplace_transfer(Vx, O, A, Ab)
    (A isa TensorMap && Ab isa TensorMap) || return false
    (numout(A) == 2 && numout(Ab) == 2 && numin(Ab) == 1) || return false
    O isa _InplaceTransferMiddle || return false
    if O isa JordanMPOTensor
        Vx isa BlockTensorKit.TensorMapSumSpace || return false
        (numout(O) == 2 && numin(O) == 2 && numout(Vx) == 2) || return false
        return (numin(Vx) == 1 && numin(A) in (1, 2)) || (numin(Vx) == 2 && numin(A) == 1)
    end
    (Vx isa HomSpace && !(Vx isa BlockTensorKit.TensorMapSumSpace)) || return false
    if O === nothing
        numin(Vx) == 1 && numin(A) == 1 && return numout(Vx) in (1, 2)
        numin(Vx) == 1 && numin(A) == 2 && return numout(Vx) == 2
        numin(Vx) == 2 && numin(A) == 1 && return numout(Vx) in (1, 2)
        return false
    end
    (numout(O) == 2 && numin(O) == 2 && numout(Vx) == 2) || return false
    return (numin(Vx) == 1 && numin(A) in (1, 2)) || (numin(Vx) == 2 && numin(A) == 1)
end

include("jordan_transfer.jl")
include("blockwise_transfer.jl")
