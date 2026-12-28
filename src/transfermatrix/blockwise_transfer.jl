# -----------------------------------------------------------------------------
# Blockwise MPO transfer (Option B+A): outer-bond sector chunking + physical split
# -----------------------------------------------------------------------------
# Replaces the monolithic 4-tensor contraction
#   transfer_left!:  y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
#   transfer_right!: y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
# for dense `O::MPOTensor` (e.g. the middle diagonal block `W[2, 2]` of a `JordanMPOTensor`
# with SumSpace `[1, D, 1]`) with a peak-bounded sequence using outer-bond chunks `C`
# (leg `1` on left, leg `5` on right) and 1D physical-leg slices `(s_in, s_out)`.
#
# Peak temporary memory (above `_apply_buffered`'s `out`/`x`/`y`):
# - Baseline fused contraction allocates `~6v–8v` peak intermediates.
# - Streamlined blockwise Option B+A eliminates the extra `t1_p`/`t2_p` permutations and
#   `y_tmp` + scatter kernel by accumulating directly into `y` via `@tensor ... +=`:
#   holds `x_C` (`f_C v`) + `d` slots of `T1` (`d f_C v`) + `T2` (`f_C v`) = `(d + 2) f_C v`
#   (plus `~1v` cuTENSOR/TensorOperations contraction workspace when `d=2`: `~1.5v` at `K=8`,
#   `~2.0v` at `K=4`, `~3.0v` at `K=2`, `~5.0v` at `K=1`).
# - Memory-aware `:auto` policy (active by default on GPU, zero user code changes):
#   keeps the fast unchunked path (`0`) when estimated peak (`8v`) fits within
#   `transfer_blockwise_vram_frac()` (default `0.5`) of free device VRAM (`_device_free_vram_bytes`),
#   otherwise selects the smallest chunk count `K ∈ {2, 4, 8, 16}` whose estimated peak fits.
# - For `Trivial` symmetry (`ComplexSpace`/`CartesianSpace`), slices the outer bond range `1:χ`
#   into equal chunks (plus at most one remainder chunk) combined with the physical-leg split.
#
# Every scratch tensor is allocated via `TensorOperations.tensoralloc(..., Val(true), allocator)`
# and freed via `TensorOperations.tensorfree!(..., allocator)` in `try/finally` blocks wrapped
# with `allocator_checkpoint!`/`allocator_reset!`, keeping the path CUDA Graph-capture safe.

const _BLOCKWISE_CHUNK_CANDIDATES = (2, 4, 8, 16, 32, 64)
const _BLOCKWISE_MAX_CHUNKS = 64

@inline function _transfer_vram_budget_override_bytes()::Union{Nothing, Int64}
    Defaults._test_hooks_enabled() || return nothing
    ov = Defaults._current_config_override(:transfer_blockwise_vram_budget_bytes)
    if ov !== nothing
        v = Defaults._parse_int64_override(ov, "with_config(transfer_blockwise_vram_budget_bytes)")
        v >= Int64(0) || throw(
            ArgumentError(
                "invalid transfer_blockwise_vram_budget_bytes=$(repr(ov)), expected non-negative integer bytes"
            )
        )
        return v
    end
    raw = strip(get(ENV, "MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES", ""))
    isempty(raw) && return nothing
    v = tryparse(Int64, raw)
    if v === nothing || v < Int64(0)
        throw(ArgumentError("invalid MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES=$(repr(raw)), expected non-negative integer bytes"))
    end
    return v
end

# Device VRAM reserved for the active Krylov basis during chunk selection:
# reuses `MPSKit._krylov_basis_reserved_bytes()` (task-local reservation set by
# `_with_krylov_basis_reservation` around environment solves), falling back to a conservative
# `(Defaults.device_krylovdim + 1) * v_bytes` outside a solve unless Krylov basis storage is
# forced off-device (`:on` / `:disk`).
@inline function _blockwise_krylov_reserve_bytes(v_bytes::Int64)::Int64
    v_bytes <= 0 && return Int64(0)
    reserved = _krylov_basis_reserved_bytes()
    reserved > 0 && return reserved
    kmode = Defaults.krylov_basis_storage_mode()
    (kmode === :on || kmode === :disk) && return Int64(0)
    return Int64(Defaults.device_krylovdim + 1) * v_bytes
end

# Estimated peak scratch bytes for chunked GPU blockwise transfer with `k` chunks,
# physical dimension `d_in`, and MPO operand size `o_bytes`.
# With per-chunk `M` in the idle ping-pong slot and outer-bond sub-sector slicing,
# the GPU executor allocates `align(dim(O)) + 2 * align(max_c max(dim(M_c), dim(T_c)))`
# ≈ `o_bytes + (2 * d_in / k) * v_bytes`. We apply a 1.1x headroom factor (2.2 * d_in / k).
@inline function _estimate_blockwise_peak_bytes(
        v_bytes::Int64, d_in::Int, k::Int; o_bytes::Int64 = Int64(0),
    )::Int64
    f_c = 1.0 / Float64(max(k, 1))
    mult = 2.2 * Float64(max(d_in, 1)) * f_c
    return o_bytes + Int64(ceil(Float64(v_bytes) * mult))
end

"""
    _choose_auto_blockwise_chunks(v_bytes, free_bytes, frac, d_in;
                                  min_bytes=0, reserve_bytes=0, o_bytes=0,
                                  budget_override=nothing) -> Int

Pure memory-aware selector returning `0` (use fast unchunked path) or the smallest
chunk count `K ∈ (2, 4, 8, 16, 32, 64)` whose estimated peak fits in
`frac * max(free_bytes - reserve_bytes, 0)` (capped by `budget_override` if set).
Returns `64` (maximum chunking) if `v_bytes >= min_bytes` and even `K = 64` exceeds budget.
"""
function _choose_auto_blockwise_chunks(
        v_bytes::Int64, free_bytes::Union{Nothing, Int64}, frac::Float64, d_in::Int;
        min_bytes::Int64 = Int64(0),
        reserve_bytes::Int64 = Int64(0),
        o_bytes::Int64 = Int64(0),
        budget_override::Union{Nothing, Int64} = nothing,
    )::Int
    (v_bytes <= 0 || v_bytes < min_bytes) && return 0
    isnothing(free_bytes) && isnothing(budget_override) && return 0
    isinf(frac) && isnothing(budget_override) && return 0
    budget = if !isnothing(budget_override)
        if isnothing(free_bytes) || isinf(frac)
            budget_override
        else
            eff_free = max(free_bytes - max(reserve_bytes, Int64(0)), Int64(0))
            min(budget_override, Int64(floor(frac * Float64(eff_free))))
        end
    else
        eff_free = max(free_bytes - max(reserve_bytes, Int64(0)), Int64(0))
        Int64(floor(frac * Float64(eff_free)))
    end
    unchunked_est = Int64(8) * v_bytes
    unchunked_est <= budget && return 0
    for k in _BLOCKWISE_CHUNK_CANDIDATES
        if _estimate_blockwise_peak_bytes(v_bytes, d_in, k; o_bytes) <= budget
            return k
        end
    end
    return last(_BLOCKWISE_CHUNK_CANDIDATES)
end

function _blockwise_eligible_common(x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor)::Bool
    I = sectortype(x)
    BraidingStyle(I) isa Bosonic || return false
    FusionStyle(I) isa UniqueFusion || return false
    (numout(x) == 2 && numin(x) == 1 && numout(O) == 2 && numin(O) == 2) || return false
    (numout(A) == 2 && numin(A) == 1 && numout(Ab) == 2 && numin(Ab) == 1) || return false
    (x isa TensorMap && O isa TensorMap && A isa TensorMap && Ab isa TensorMap) || return false
    (sectortype(O) == I && sectortype(A) == I && sectortype(Ab) == I) || return false
    if I !== Trivial
        (space(x, 1) isa GradedSpace && space(x, 3) isa GradedSpace && space(A, 2) isa GradedSpace && space(Ab, 2) isa GradedSpace) || return false
    end
    return true
end

function _select_blockwise_chunks(y::MPSTensor, x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor)::Int
    mode = Defaults.transfer_blockwise_mode()
    mode === :off && return 0
    (y isa TensorMap && sectortype(y) == sectortype(x)) || return 0
    (numout(y) == 2 && numin(y) == 1) || return 0
    _blockwise_eligible_common(x, O, A, Ab) || return 0
    # Conservative alias check: `y` must not alias `x`, `O`, `A`, or `Ab`.
    (y === x || _may_alias_conservative(y, x) || _may_alias_conservative(y, O) ||
        _may_alias_conservative(y, A) || _may_alias_conservative(y, Ab)) && return 0
    if mode === :always
        chunks = Defaults.transfer_chunk_count()
        _log_tier_decision(
            :blockwise_transfer, (:inplace, mode, chunks > 0, chunks, Int64(0)),
            "Blockwise transfer decision";
            path = :inplace, engaged = chunks > 0, chunks, mode,
            is_device = _is_device_storage(storagetype(y)),
        )
        return chunks
    end
    # :auto — leave CPU bit-identical; on device use memory-aware selection
    M = storagetype(y)
    _is_device_storage(M) || return 0
    v_bytes = Int64(length(x.data)) * Int64(sizeof(scalartype(x)))
    min_bytes = Int64(Defaults.transfer_min_bytes())
    budget_override = _transfer_vram_budget_override_bytes()
    if v_bytes < min_bytes && isnothing(budget_override)
        _log_tier_decision(
            :blockwise_transfer, (:inplace, mode, false, 0, :below_min_bytes),
            "Blockwise transfer decision";
            path = :inplace, engaged = false, chunks = 0, mode, reason = :below_min_bytes,
            v_bytes, min_bytes, is_device = true,
        )
        return 0
    end
    free_b = _device_free_vram_bytes(M)
    free_i64 = isnothing(free_b) ? nothing : Int64(free_b)
    frac = Defaults.transfer_blockwise_vram_frac()
    d_in = max(dim(space(A, 2)), dim(space(Ab, 2)))
    o_bytes = Int64(length(O.data)) * Int64(sizeof(scalartype(O)))
    reserve_bytes = _blockwise_krylov_reserve_bytes(v_bytes)
    chunks = _choose_auto_blockwise_chunks(
        v_bytes, free_i64, frac, d_in;
        min_bytes = isnothing(budget_override) ? min_bytes : Int64(0),
        reserve_bytes, o_bytes, budget_override,
    )
    _log_tier_decision(
        :blockwise_transfer, (:inplace, mode, chunks > 0, chunks, v_bytes, d_in),
        "Blockwise transfer decision";
        path = :inplace, engaged = chunks > 0, chunks, mode,
        v_bytes, o_bytes, reserve_bytes,
        free_vram_bytes = free_i64, vram_fraction = frac,
        budget_override, d_in, is_device = true,
    )
    return chunks
end

function _select_blockwise_chunks_oop(x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor)::Int
    mode = Defaults.transfer_blockwise_mode()
    mode === :off && return 0
    _blockwise_eligible_common(x, O, A, Ab) || return 0
    if mode === :always
        chunks = Defaults.transfer_chunk_count()
        _log_tier_decision(
            :blockwise_transfer, (:oop, mode, chunks > 0, chunks, Int64(0)),
            "Blockwise transfer decision";
            path = :oop, engaged = chunks > 0, chunks, mode,
            is_device = _is_device_storage(storagetype(x)),
        )
        return chunks
    end
    M = storagetype(x)
    _is_device_storage(M) || return 0
    v_bytes = Int64(length(x.data)) * Int64(sizeof(scalartype(x)))
    min_bytes = Int64(Defaults.transfer_min_bytes())
    budget_override = _transfer_vram_budget_override_bytes()
    if v_bytes < min_bytes && isnothing(budget_override)
        _log_tier_decision(
            :blockwise_transfer, (:oop, mode, false, 0, :below_min_bytes),
            "Blockwise transfer decision";
            path = :oop, engaged = false, chunks = 0, mode, reason = :below_min_bytes,
            v_bytes, min_bytes, is_device = true,
        )
        return 0
    end
    free_b = _device_free_vram_bytes(M)
    free_i64 = isnothing(free_b) ? nothing : Int64(free_b)
    frac = Defaults.transfer_blockwise_vram_frac()
    d_in = max(dim(space(A, 2)), dim(space(Ab, 2)))
    o_bytes = Int64(length(O.data)) * Int64(sizeof(scalartype(O)))
    reserve_bytes = _blockwise_krylov_reserve_bytes(v_bytes)
    chunks = _choose_auto_blockwise_chunks(
        v_bytes, free_i64, frac, d_in;
        min_bytes = isnothing(budget_override) ? min_bytes : Int64(0),
        reserve_bytes, o_bytes, budget_override,
    )
    _log_tier_decision(
        :blockwise_transfer, (:oop, mode, chunks > 0, chunks, v_bytes, d_in),
        "Blockwise transfer decision";
        path = :oop, engaged = chunks > 0, chunks, mode,
        v_bytes, o_bytes, reserve_bytes,
        free_vram_bytes = free_i64, vram_fraction = frac,
        budget_override, d_in, is_device = true,
    )
    return chunks
end

_use_blockwise_transfer(y::MPSTensor, x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor)::Bool =
    _select_blockwise_chunks(y, x, O, A, Ab) > 0
_should_blockwise_oop(x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor)::Bool =
    _select_blockwise_chunks_oop(x, O, A, Ab) > 0

# Canonical deterministic subspace of `V::GradedSpace` retaining only `keep_sectors`, preserving `isdual(V)`.
function _graded_subspace(V::GradedSpace{I}, keep_sectors::AbstractVector{I}) where {I <: Sector}
    du = isdual(V)
    dims_pairs = Pair{I, Int}[(du ? dual(q) : q) => dim(V, q) for q in keep_sectors if dim(V, q) > 0]
    return Vect[I](dims_pairs; dual = du)
end

# 1D graded space for a single physical sector `q` matching `isdual(V)`.
@inline function _phys_unit_space(V::GradedSpace{I}, q::I) where {I <: Sector}
    du = isdual(V)
    return Vect[I]((du ? dual(q) : q) => 1; dual = du)
end

# Canonical sector ordering (deterministic, space-only, zero runtime randomness).
@inline function _sorted_sectors(V::GradedSpace{I}) where {I <: Sector}
    secs = collect(I, sectors(V))
    sort!(secs)
    return secs
end

# Deterministic greedy LPT bin-packing of sectors into at most `max_chunks` balanced chunks.
function _plan_sector_chunks(V::GradedSpace{I}, weights::Vector{Int}, max_chunks::Int) where {I <: Sector}
    secs = _sorted_sectors(V)
    n = length(secs)
    n == 0 && return Vector{Vector{I}}()
    k = clamp(max_chunks, 1, n)
    order = sortperm(eachindex(secs); by = i -> (-weights[i], i))
    chunks = [I[] for _ in 1:k]
    loads = zeros(Int, k)
    for idx in order
        # Pick lightest bin (tie-break by smallest bin index for determinism)
        best = 1
        best_load = loads[1]
        for b in 2:k
            if loads[b] < best_load
                best = b
                best_load = loads[b]
            end
        end
        push!(chunks[best], secs[idx])
        loads[best] += max(weights[idx], 1)
    end
    filter!(!isempty, chunks)
    # Sort sectors inside each chunk for deterministic FusionTree traversal order
    for ch in chunks
        sort!(ch)
    end
    return chunks
end

# Compute deterministic outer-bond sector weights from `x`'s `subblockstructure` (space-only).
function _outer_sector_weights(V_x::HomSpace, leg_pos::Int, is_cod::Bool, secs::Vector{I}) where {I <: Sector}
    idx_map = Dict{I, Int}(q => i for (i, q) in enumerate(secs))
    weights = zeros(Int, length(secs))
    for ((f1, f2), (sz, _, _)) in pairs(TensorKit.subblockstructure(V_x))
        q = is_cod ? f1.uncoupled[leg_pos] : f2.uncoupled[leg_pos]
        i = get(idx_map, q, 0)
        if i != 0
            weights[i] += prod(sz)
        end
    end
    return weights
end

# Build deterministic list of (sector, basis_idx) entries for a graded physical space `P`.
function _phys_basis_entries(P::GradedSpace{I}) where {I <: Sector}
    entries = Tuple{I, Int}[]
    for q in _sorted_sectors(P)
        dq = dim(P, q)
        for j in 1:dq
            push!(entries, (q, j))
        end
    end
    return entries
end

# Copy/axpy helpers for strided subblock slices (`dst ← src`, `dst ← dst + α * src`).
# `ext/mpskit_gpu_contract.jl` overrides `_strided_subblock_copy!` / `_strided_subblock_axpy!`
# with a direct `@cuda` kernel for `CuVector`-backed `StridedView`s (zero scalar indexing,
# zero allocations, CUDA Graph-capture safe).
@inline function _subblock_copy!(dst, src)
    return _strided_subblock_copy!(dst, src)
end

@inline function _subblock_axpy!(dst, src, α)
    return _strided_subblock_axpy!(dst, src, α)
end

@inline function _strided_subblock_copy!(dst, src)
    copyto!(dst, src)
    return dst
end

@inline function _strided_subblock_axpy!(dst, src, α)
    if isone(α)
        dst .+= src
    else
        axpy!(α, src, dst)
    end
    return dst
end

@inline function _subblock_slice_copy!(dst, src, ::Val{ax}, idx::Int) where {ax}
    return _strided_slice_copy!(dst, src, Val(ax), idx)
end
@inline function _strided_slice_copy!(dst, src, ::Val{2}, idx::Int)
    copyto!(dst, view(src, :, idx:idx, :))
    return dst
end
@inline function _subblock_slice2_copy!(dst, src, idx2::Int, idx3::Int)
    return _strided_slice2_copy!(dst, src, idx2, idx3)
end
@inline function _strided_slice2_copy!(dst, src, idx2::Int, idx3::Int)
    copyto!(dst, view(src, :, idx2:idx2, idx3:idx3, :))
    return dst
end

# Note: `TensorKit.subblock(t, (f1, f2))` returns a `StridedView` with shape `(dims_cod..., dims_dom...)`
# where `dims_cod` and `dims_dom` are the degeneracies of the uncoupled legs in `(f1, f2)`.
# For UniqueFusion bosonic rank-3 `TensorMap{..., 2, 1}`: `(d1, d2, d3)`.
# For UniqueFusion bosonic rank-4 `TensorMap{..., 2, 2}`: `(d1, d2, d3, d4)`.

@inline function _alloc_tm(::Type{TT}, V, allocator) where {TT}
    return TensorOperations.tensoralloc(TT, V, Val(true), allocator)
end

@inline function _free_tm!(t, allocator)
    TensorOperations.tensorfree!(t, allocator)
    return nothing
end

@inline function _free_all_tms!(tms::Vector, allocator)
    for t in tms
        TensorOperations.tensorfree!(t, allocator)
    end
    empty!(tms)
    return nothing
end

# Prepare output tensor `y` for scatter-add accumulation according to `α, β`.
# Returns `true` if caller should return `y` immediately (`α == 0`).
function _prepare_blockwise_output!(y, α::Number, β::Number)::Bool
    if _iszero_scalar(β)
        if _iszero_scalar(α)
            zerovector!(y)
            return true
        end
        zerovector!(y)
        return false
    elseif _iszero_scalar(α)
        isone(β) || _scale_tensor!(y, β)
        return true
    else
        isone(β) || _scale_tensor!(y, β)
        return false
    end
end

# Slice a rank-3 TensorMap `(leg1, leg2; leg3)` by keeping `chunk_set` on `leg` (1 for left `x`, 3 for right `v`).
# Destination `dst` has the exact restricted space with sectors in `chunk_set` on `leg`.
function _slice_outer_gather!(
        dst::TensorMap{T, S, 2, 1}, src::TensorMap{T, S, 2, 1},
        ::Val{leg},
    ) where {T, S, leg}
    for (f1, f2) in fusiontrees(space(dst))
        dview = TensorKit.subblock(dst, (f1, f2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_copy!(dview, sview)
    end
    return dst
end

@inline _blockwise_scalar(::Type{T}, α::One) where {T} = one(T)
@inline _blockwise_scalar(::Type{T}, α::Zero) where {T} = zero(T)
@inline _blockwise_scalar(::Type{T}, α::Number) where {T} = convert(T, α)

# Scatter-add `α * src` into `dst` on rank-3 `TensorMap{..., 2, 1}`.
# Every fusion-tree pair of `src` is a valid fusion-tree pair of `dst` with matching shapes.
function _slice_outer_scatter_add!(
        dst::TensorMap{T, S, 2, 1}, src::TensorMap{T, S, 2, 1}, α,
    ) where {T, S}
    α_c = _blockwise_scalar(T, α)
    for (f1, f2) in fusiontrees(space(src))
        dview = TensorKit.subblock(dst, (f1, f2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_axpy!(dview, sview, α_c)
    end
    return dst
end

# Mixed scalar-type scatter-add fallback (when `src` was computed in promoted `T_work != T`).
function _slice_outer_scatter_add!(
        dst::TensorMap{Td, S, 2, 1}, src::TensorMap{Ts, S, 2, 1}, α,
    ) where {Td, Ts, S}
    α_c = _blockwise_scalar(Td, α)
    for (f1, f2) in fusiontrees(space(src))
        dview = TensorKit.subblock(dst, (f1, f2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_axpy!(dview, sview, α_c)
    end
    return dst
end

# Slice `A::MPSTensor` (`V4 ⊗ P ← V5`) on physical leg 2 at `(q_p, j_p)` into `dst` (`V4 ⊗ 1_{q_p} ← V5`).
function _slice_mps_phys!(
        dst::TensorMap{T, S, 2, 1}, src::TensorMap{T, S, 2, 1},
        q_p, j_p::Int,
    ) where {T, S}
    for (f1, f2) in fusiontrees(space(dst))
        dview = TensorKit.subblock(dst, (f1, f2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_slice_copy!(dview, sview, Val(2), j_p)
    end
    return dst
end

# Slice `Ab::MPSTensor` (`V1 ⊗ P ← V_out`) on outer leg 1 (`chunk` in `space(dst, 1)`) AND
# physical leg 2 at `(q_p, j_p)` into `dst` (`V1_C ⊗ 1_{q_p} ← V_out`).
function _slice_mps_outer_and_phys!(
        dst::TensorMap{T, S, 2, 1}, src::TensorMap{T, S, 2, 1},
        j_p::Int,
    ) where {T, S}
    for (f1, f2) in fusiontrees(space(dst))
        dview = TensorKit.subblock(dst, (f1, f2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_slice_copy!(dview, sview, Val(2), j_p)
    end
    return dst
end

# Slice `O::MPOTensor` (`V2 ⊗ P_out ← P_in ⊗ V_{-2}`) at physical indices `(j_out on leg 2, j_in on leg 3)`
# into `dst` (`V2 ⊗ 1_{q_out} ← 1_{q_in} ⊗ V_{-2}`).
# For `transfer_left!`:  O[2 3; 5 -2]  -> leg 2 is `3` (s_out, codomain 2), leg 3 is `5` (s_in, domain 1).
# For `transfer_right!`: O[-2 4; 2 3]  -> leg 2 is `4` (s_out, codomain 2), leg 3 is `2` (s_in, domain 1).
function _slice_mpo_phys!(
        dst::TensorMap{T, S, 2, 2}, src::TensorMap{T, S, 2, 2},
        j_leg2::Int, j_leg3::Int,
    ) where {T, S}
    for (f1, f2) in fusiontrees(space(dst))
        dview = TensorKit.subblock(dst, (f1, f2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_slice2_copy!(dview, sview, j_leg2, j_leg3)
    end
    return dst
end

# Slice `y_tmp[-1; -2 -3]` (rank 1←2) from `Ab_{C,s_out}[1 3; -1]` and `T2_p[1 3; -2 -3]`,
# and scatter-add `α * y_tmp` into `y[-1 -2; -3]`.
# Note: in `transfer_left!`, `y_tmp` has space `V_{-1} ← V_{-2} ⊗ V_{-3}` (1←2), which is a
# *subset* of `y`'s `(q_{-1}, q_{-2}; q_{-3})` blocks! On non-`Trivial` `UniqueFusion`,
# `subblock(y_tmp, (f_out1, f_out2))` has shape `(d_{-1}, d_{-2}, d_{-3})` matching
# `subblock(y, (f_y1, f_y2))` exactly because `y_tmp` and `y` share the same 3 uncoupled legs
# (we just permute `(f_out1, f_out2)` -> `((q_{-1}, q_{-2}), (q_{-3},))` with the fusion coefficient
# from TensorKit, which for `Bosonic` `UniqueFusion` is identically `1`).
function _scatter_add_repartition_left!(
        dst::TensorMap{Td, S, 2, 1}, src::TensorMap{Ts, S, 1, 2}, α,
    ) where {Td, Ts, S}
    α_c = _blockwise_scalar(Td, α)
    for (f1, f2) in fusiontrees(space(src))
        # src: (q_{-1}; q_{-2}, q_{-3})  ->  dst: (q_{-1}, q_{-2}; q_{-3})
        (fd1, fd2), coeff = TensorKit.permute((f1, f2), ((1, 2), (3,)))
        dview = TensorKit.subblock(dst, (fd1, fd2))
        sview = TensorKit.subblock(src, (f1, f2))
        _subblock_axpy!(dview, sview, α_c * convert(Td, coeff))
    end
    return dst
end

# For `transfer_right!`: `src` has space `V_{-1} ⊗ V_{-2} ← V_{-3}` (same `(2, 1)` layout as `dst`),
# so every fusion tree pair matches directly.
function _scatter_add_right!(
        dst::TensorMap{Td, S, 2, 1}, src::TensorMap{Ts, S, 2, 1}, α,
    ) where {Td, Ts, S}
    return _slice_outer_scatter_add!(dst, src, α)
end

# -----------------------------------------------------------------------------
# Graded (UniqueFusion, Bosonic) Option B+A: left & right
# -----------------------------------------------------------------------------

# Extension hook implemented by `MPSKitCUDAExt` (`ext/mpskit_blockwise_transfer.jl`)
# for cached-plan, ping-pong-scratch GPU blockwise transfer on graded `UniqueFusion`
# bosonic `CuVector`-backed `TensorMap`s. Returns `true` if handled.
@inline _blockwise_transfer_gpu!(
    ::Val, y, x, O, A, Ab, α::Number, β::Number, backend::AbstractBackend, allocator, chunks::Int,
)::Bool = false

function _blockwise_transfer_left!(
        y::TensorMap{Ty, S, 2, 1}, x::TensorMap{Tx, S, 2, 1},
        O::TensorMap{To, S, 2, 2}, A::TensorMap{Ta, S, 2, 1}, Ab::TensorMap{Tb, S, 2, 1},
        α::Number, β::Number, backend::AbstractBackend, allocator;
        chunks::Int = Defaults.transfer_chunk_count(),
    ) where {Ty, S, Tx, To, Ta, Tb}
    if sectortype(S) === Trivial
        return _blockwise_transfer_trivial!(Val(:left), y, x, O, A, Ab, α, β, backend, allocator; chunks)
    end
    _blockwise_transfer_gpu!(Val(:left), y, x, O, A, Ab, α, β, backend, allocator, chunks) && return y
    _prepare_blockwise_output!(y, α, β) && return y

    V1 = space(x, 1)
    V2 = space(x, 2)
    V4 = space(x, 3)'
    P_in = space(A, 2)    # leg 5 (codomain 2 of A; domain 1 of O')
    P_out = space(Ab, 2)  # leg 3 (codomain 2 of Ab; codomain 2 of O)
    Vm3 = space(A, 3)'    # leg -3
    Vm2 = space(O, 4)'    # leg -2
    Vm1 = space(Ab, 3)'   # leg -1

    secs_1 = _sorted_sectors(V1)
    weights_1 = _outer_sector_weights(space(x), 1, true, secs_1)
    chunk_list = chunks <= 1 ? [secs_1] : _plan_sector_chunks(V1, weights_1, chunks)
    isempty(chunk_list) && return y

    phys_in = _phys_basis_entries(P_in)
    phys_out = _phys_basis_entries(P_out)
    (isempty(phys_in) || isempty(phys_out)) && return y

    M_x = TensorKit.similarstoragetype(storagetype(x), Tx)
    M_a = TensorKit.similarstoragetype(storagetype(A), Ta)
    M_o = TensorKit.similarstoragetype(storagetype(O), To)
    M_b = TensorKit.similarstoragetype(storagetype(Ab), Tb)
    TT_x = tensormaptype(S, 2, 1, M_x)
    TT_a = tensormaptype(S, 2, 1, M_a)
    TT_o = tensormaptype(S, 2, 2, M_o)
    TT_b = tensormaptype(S, 2, 1, M_b)

    T_work = promote_type(Tx, Ta, To, Tb, Ty)
    M_work = TensorKit.similarstoragetype(storagetype(y), T_work)
    TT_t1w = tensormaptype(S, 2, 2, M_work)
    α_y = _blockwise_scalar(Ty, α)
    single_chunk = length(chunk_list) == 1

    # Pre-slice physical slices of A and O once (tiny: ~χ² each for A_s, ~D² each for O_{so,si})
    # Allocated via `allocator` so CUDA Graph capture has zero malloc/free nodes.
    cp = allocator_checkpoint!(allocator)
    A_slices = Vector{Union{Nothing, TT_a}}(undef, length(phys_in))
    fill!(A_slices, nothing)
    A_alloc_list = TT_a[]
    O_slices = Matrix{Union{Nothing, TT_o}}(undef, length(phys_out), length(phys_in))
    fill!(O_slices, nothing)
    O_alloc_list = TT_o[]
    try
        for (ii, (q_in, j_in)) in enumerate(phys_in)
            Pq_in = _phys_unit_space(P_in, q_in)
            V_as = V4 ⊗ Pq_in ← Vm3
            dim(V_as) == 0 && continue
            A_s = _alloc_tm(TT_a, V_as, allocator)
            push!(A_alloc_list, A_s)
            _slice_mps_phys!(A_s, A, q_in, j_in)
            A_slices[ii] = A_s
        end
        for (io, (q_out, j_out)) in enumerate(phys_out)
            Pq_out = _phys_unit_space(P_out, q_out)
            for (ii, (q_in, j_in)) in enumerate(phys_in)
                Pq_in = _phys_unit_space(P_in, q_in)
                V_oss = space(O, 1) ⊗ Pq_out ← Pq_in ⊗ Vm2
                dim(V_oss) == 0 && continue
                O_ss = _alloc_tm(TT_o, V_oss, allocator)
                push!(O_alloc_list, O_ss)
                _slice_mpo_phys!(O_ss, O, j_out, j_in)
                O_slices[io, ii] = O_ss
            end
        end

        for chunk in chunk_list
            if single_chunk
                V1_c = V1
                x_c = x
                own_xc = false
            else
                V1_c = _graded_subspace(V1, chunk)
                V_x_c = V1_c ⊗ V2 ← V4
                dim(V_x_c) == 0 && continue
                x_c = _alloc_tm(TT_x, V_x_c, allocator)
                own_xc = true
            end
            T1_slots = Vector{Union{Nothing, TT_t1w}}(undef, length(phys_in))
            fill!(T1_slots, nothing)
            T1_alloc = TT_t1w[]
            try
                own_xc && _slice_outer_gather!(x_c, x, Val(1))

                # Step 1: compute T1[s_in][1 2; 5 -3] := x_c[1 2; 4] * A_{s_in}[4 5; -3] (no permutation copy)
                for (ii, (q_in, _)) in enumerate(phys_in)
                    a_s = A_slices[ii]
                    isnothing(a_s) && continue
                    Pq_in = _phys_unit_space(P_in, q_in)
                    V_t1 = V1_c ⊗ V2 ← Pq_in' ⊗ Vm3
                    dim(V_t1) == 0 && continue
                    t1 = _alloc_tm(TT_t1w, V_t1, allocator)
                    @tensor backend = backend allocator = allocator t1[1 2; 5 -3] = x_c[1 2; 4] * a_s[4 5; -3]
                    push!(T1_alloc, t1)
                    T1_slots[ii] = t1
                end

                # Step 2 & 3: accumulate T2[1 3; -2 -3] := sum_{s_in} T1[s_in] * O_{s_out,s_in},
                # then accumulate α * conj(Ab_{C,s_out}) * T2 directly into `y` (no t2_p, no y_tmp, no scatter).
                for (io, (q_out, j_out)) in enumerate(phys_out)
                    Pq_out = _phys_unit_space(P_out, q_out)
                    V_ab_cs = V1_c ⊗ Pq_out ← Vm1
                    dim(V_ab_cs) == 0 && continue
                    V_t2 = V1_c ⊗ Pq_out ← Vm2 ⊗ Vm3
                    dim(V_t2) == 0 && continue

                    ab_cs = _alloc_tm(TT_b, V_ab_cs, allocator)
                    t2 = _alloc_tm(TT_t1w, V_t2, allocator)
                    try
                        _slice_mps_outer_and_phys!(ab_cs, Ab, j_out)
                        first_term = true
                        for (ii, _) in enumerate(phys_in)
                            t1 = T1_slots[ii]
                            isnothing(t1) && continue
                            o_ss = O_slices[io, ii]
                            isnothing(o_ss) && continue
                            if first_term
                                @tensor backend = backend allocator = allocator t2[1 3; -2 -3] = t1[1 2; 5 -3] * o_ss[2 3; 5 -2]
                                first_term = false
                            else
                                @tensor backend = backend allocator = allocator t2[1 3; -2 -3] += t1[1 2; 5 -3] * o_ss[2 3; 5 -2]
                            end
                        end
                        first_term && continue
                        if isone(α_y)
                            @tensor backend = backend allocator = allocator y[-1 -2; -3] += conj(ab_cs[1 3; -1]) * t2[1 3; -2 -3]
                        else
                            @tensor backend = backend allocator = allocator y[-1 -2; -3] += α_y * conj(ab_cs[1 3; -1]) * t2[1 3; -2 -3]
                        end
                    finally
                        _free_tm!(t2, allocator)
                        _free_tm!(ab_cs, allocator)
                    end
                end
            finally
                _free_all_tms!(T1_alloc, allocator)
                own_xc && _free_tm!(x_c, allocator)
            end
        end
    finally
        _free_all_tms!(O_alloc_list, allocator)
        _free_all_tms!(A_alloc_list, allocator)
        allocator_reset!(allocator, cp)
    end
    return y
end

function _blockwise_transfer_right!(
        y::TensorMap{Ty, S, 2, 1}, v::TensorMap{Tx, S, 2, 1},
        O::TensorMap{To, S, 2, 2}, A::TensorMap{Ta, S, 2, 1}, Ab::TensorMap{Tb, S, 2, 1},
        α::Number, β::Number, backend::AbstractBackend, allocator;
        chunks::Int = Defaults.transfer_chunk_count(),
    ) where {Ty, S, Tx, To, Ta, Tb}
    if sectortype(S) === Trivial
        return _blockwise_transfer_trivial!(Val(:right), y, v, O, A, Ab, α, β, backend, allocator; chunks)
    end
    _blockwise_transfer_gpu!(Val(:right), y, v, O, A, Ab, α, β, backend, allocator, chunks) && return y
    _prepare_blockwise_output!(y, α, β) && return y

    # transfer_right!: y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
    # Outer bond leg to chunk: leg 5 (domain 1 of `v`, i.e. space(v, 3)')
    V1 = space(v, 1)
    V3 = space(v, 2)
    V5 = space(v, 3)'
    P_in = space(A, 2)    # leg 2 (codomain 2 of A; domain 1 of O')
    P_out = space(Ab, 2)  # leg 4 (codomain 2 of Ab; codomain 2 of O)
    Vm1 = space(A, 1)     # leg -1
    Vm2 = space(O, 1)     # leg -2
    Vm3 = space(Ab, 1)    # leg -3

    secs_5 = _sorted_sectors(V5)
    weights_5 = _outer_sector_weights(space(v), 1, false, secs_5)
    chunk_list = chunks <= 1 ? [secs_5] : _plan_sector_chunks(V5, weights_5, chunks)
    isempty(chunk_list) && return y

    phys_in = _phys_basis_entries(P_in)
    phys_out = _phys_basis_entries(P_out)
    (isempty(phys_in) || isempty(phys_out)) && return y

    M_v = TensorKit.similarstoragetype(storagetype(v), Tx)
    M_a = TensorKit.similarstoragetype(storagetype(A), Ta)
    M_o = TensorKit.similarstoragetype(storagetype(O), To)
    M_b = TensorKit.similarstoragetype(storagetype(Ab), Tb)
    T_work = promote_type(Tx, Ta, To, Tb, Ty)
    M_work = TensorKit.similarstoragetype(storagetype(y), T_work)

    TT_v = tensormaptype(S, 2, 1, M_v)
    TT_a = tensormaptype(S, 2, 1, M_a)
    TT_o = tensormaptype(S, 2, 2, M_o)
    TT_b = tensormaptype(S, 2, 1, M_b)
    TT_t1w = tensormaptype(S, 2, 2, M_work)
    α_y = _blockwise_scalar(Ty, α)
    single_chunk = length(chunk_list) == 1

    cp = allocator_checkpoint!(allocator)
    A_slices = Vector{Union{Nothing, TT_a}}(undef, length(phys_in))
    fill!(A_slices, nothing)
    A_alloc_list = TT_a[]
    O_slices = Matrix{Union{Nothing, TT_o}}(undef, length(phys_out), length(phys_in))
    fill!(O_slices, nothing)
    O_alloc_list = TT_o[]
    try
        for (ii, (q_in, j_in)) in enumerate(phys_in)
            Pq_in = _phys_unit_space(P_in, q_in)
            V_as = Vm1 ⊗ Pq_in ← V1
            dim(V_as) == 0 && continue
            A_s = _alloc_tm(TT_a, V_as, allocator)
            push!(A_alloc_list, A_s)
            _slice_mps_phys!(A_s, A, q_in, j_in)
            A_slices[ii] = A_s
        end
        for (io, (q_out, j_out)) in enumerate(phys_out)
            Pq_out = _phys_unit_space(P_out, q_out)
            for (ii, (q_in, j_in)) in enumerate(phys_in)
                Pq_in = _phys_unit_space(P_in, q_in)
                V_oss = Vm2 ⊗ Pq_out ← Pq_in ⊗ V3
                dim(V_oss) == 0 && continue
                O_ss = _alloc_tm(TT_o, V_oss, allocator)
                push!(O_alloc_list, O_ss)
                _slice_mpo_phys!(O_ss, O, j_out, j_in)
                O_slices[io, ii] = O_ss
            end
        end

        for chunk in chunk_list
            if single_chunk
                V5_c = V5
                v_c = v
                own_vc = false
            else
                V5_c = _graded_subspace(V5, chunk)
                V_v_c = V1 ⊗ V3 ← V5_c
                dim(V_v_c) == 0 && continue
                v_c = _alloc_tm(TT_v, V_v_c, allocator)
                own_vc = true
            end
            T1_slots = Vector{Union{Nothing, TT_t1w}}(undef, length(phys_in))
            fill!(T1_slots, nothing)
            T1_alloc = TT_t1w[]
            try
                own_vc && _slice_outer_gather!(v_c, v, Val(3))

                # Step 1: for each physical input s_in, compute T1[-1 2; 3 5] := A_{s_in}[-1 2; 1] * v_c[1 3; 5]
                for (ii, (q_in, _)) in enumerate(phys_in)
                    a_s = A_slices[ii]
                    isnothing(a_s) && continue
                    Pq_in = _phys_unit_space(P_in, q_in)
                    V_t1 = Vm1 ⊗ Pq_in ← V3' ⊗ V5_c
                    dim(V_t1) == 0 && continue
                    t1 = _alloc_tm(TT_t1w, V_t1, allocator)
                    @tensor backend = backend allocator = allocator t1[-1 2; 3 5] = a_s[-1 2; 1] * v_c[1 3; 5]
                    push!(T1_alloc, t1)
                    T1_slots[ii] = t1
                end

                # Step 2 & 3: accumulate T2[-1 5; -2 4] := sum_{s_in} T1[-1 2; 3 5] * O_{s_out,s_in}[-2 4; 2 3]
                # then accumulate α * T2 * conj(Ab_{C,s_out}) directly into `y` (no y_tmp, no scatter).
                for (io, (q_out, j_out)) in enumerate(phys_out)
                    Pq_out = _phys_unit_space(P_out, q_out)
                    V_ab_cs = Vm3 ⊗ Pq_out ← V5_c
                    dim(V_ab_cs) == 0 && continue
                    V_t2 = Vm1 ⊗ V5_c' ← Vm2' ⊗ Pq_out'
                    dim(V_t2) == 0 && continue

                    ab_cs = _alloc_tm(TT_b, V_ab_cs, allocator)
                    t2 = _alloc_tm(TT_t1w, V_t2, allocator)
                    try
                        _slice_mps_outer_and_phys!(ab_cs, Ab, j_out)
                        first_term = true
                        for (ii, _) in enumerate(phys_in)
                            t1 = T1_slots[ii]
                            isnothing(t1) && continue
                            o_ss = O_slices[io, ii]
                            isnothing(o_ss) && continue
                            if first_term
                                @tensor backend = backend allocator = allocator t2[-1 5; -2 4] = t1[-1 2; 3 5] * o_ss[-2 4; 2 3]
                                first_term = false
                            else
                                @tensor backend = backend allocator = allocator t2[-1 5; -2 4] += t1[-1 2; 3 5] * o_ss[-2 4; 2 3]
                            end
                        end
                        first_term && continue
                        if isone(α_y)
                            @tensor backend = backend allocator = allocator y[-1 -2; -3] += t2[-1 5; -2 4] * conj(ab_cs[-3 4; 5])
                        else
                            @tensor backend = backend allocator = allocator y[-1 -2; -3] += α_y * t2[-1 5; -2 4] * conj(ab_cs[-3 4; 5])
                        end
                    finally
                        _free_tm!(t2, allocator)
                        _free_tm!(ab_cs, allocator)
                    end
                end
            finally
                _free_all_tms!(T1_alloc, allocator)
                own_vc && _free_tm!(v_c, allocator)
            end
        end
    finally
        _free_all_tms!(O_alloc_list, allocator)
        _free_all_tms!(A_alloc_list, allocator)
        allocator_reset!(allocator, cp)
    end
    return y
end

# -----------------------------------------------------------------------------
# Trivial symmetry fallback: χ-range slicing (leg 1 / leg 5) + physical split
# -----------------------------------------------------------------------------
# Uses plain reshaped array views / slices so cuTENSOR only sees ≤ 2 plans per site
# (main chunk size `b` + at most 1 remainder chunk size).

function _equal_ranges(n::Int, max_chunks::Int)
    n <= 0 && return UnitRange{Int}[]
    k = clamp(max_chunks, 1, n)
    b = cld(n, k)
    ranges = UnitRange{Int}[]
    lo = 1
    while lo <= n
        hi = min(lo + b - 1, n)
        push!(ranges, lo:hi)
        lo = hi + 1
    end
    return ranges
end

@inline _dense_sv(data::AbstractVector, sz::NTuple{3, Int}) =
    TensorKit.StridedView(data, sz, (1, sz[1], sz[1] * sz[2]))
@inline _dense_sv(data::AbstractVector, sz::NTuple{4, Int}) =
    TensorKit.StridedView(data, sz, (1, sz[1], sz[1] * sz[2], sz[1] * sz[2] * sz[3]))

function _blockwise_transfer_trivial!(
        ::Val{dir},
        y::TensorMap{Ty, S, 2, 1}, x::TensorMap{Tx, S, 2, 1},
        O::TensorMap{To, S, 2, 2}, A::TensorMap{Ta, S, 2, 1}, Ab::TensorMap{Tb, S, 2, 1},
        α::Number, β::Number, backend::AbstractBackend, allocator;
        chunks::Int = Defaults.transfer_chunk_count(),
    ) where {dir, Ty, S, Tx, To, Ta, Tb}
    _prepare_blockwise_output!(y, α, β) && return y
    dim(y) == 0 && return y

    d_in = dim(space(A, 2))
    d_out = dim(space(Ab, 2))
    (d_in == 0 || d_out == 0) && return y

    T_work = promote_type(Tx, Ta, To, Tb, Ty)
    M_work = TensorKit.similarstoragetype(storagetype(y), T_work)
    TT_x = tensormaptype(S, 2, 1, TensorKit.similarstoragetype(storagetype(x), Tx))
    TT_a = tensormaptype(S, 2, 1, TensorKit.similarstoragetype(storagetype(A), Ta))
    TT_o = tensormaptype(S, 2, 2, TensorKit.similarstoragetype(storagetype(O), To))
    TT_b = tensormaptype(S, 2, 1, TensorKit.similarstoragetype(storagetype(Ab), Tb))
    TT_t1 = tensormaptype(S, 2, 2, M_work)
    α_y = _blockwise_scalar(Ty, α)

    # Helper to construct a trivial ElementarySpace matching `isdual(ref)` with dimension `n`
    mkspace(ref, n::Int) = isdual(ref) ? dual(typeof(ref)(n)) : typeof(ref)(n)

    cp = allocator_checkpoint!(allocator)
    try
        if dir === :left
            V1, V2, V4 = space(x, 1), space(x, 2), space(x, 3)'
            Vm1, Vm2, Vm3 = space(Ab, 3)', space(O, 4)', space(A, 3)'
            P_in, P_out = space(A, 2), space(Ab, 2)
            ranges = _equal_ranges(dim(V1), max(chunks, 1))
            A_sv = _dense_sv(A.data, (dim(V4), d_in, dim(Vm3)))
            O_sv = _dense_sv(O.data, (dim(V2), d_out, d_in, dim(Vm2)))
            P1_in = mkspace(P_in, 1)
            P1_out = mkspace(P_out, 1)

            # Pre-slice A and O physical indices
            A_slices = TT_a[]
            O_slices = Matrix{TT_o}(undef, d_out, d_in)
            O_alloc_list = TT_o[]
            try
                for s_in in 1:d_in
                    a_s = _alloc_tm(TT_a, V4 ⊗ P1_in ← Vm3, allocator)
                    push!(A_slices, a_s)
                    _subblock_slice_copy!(_dense_sv(a_s.data, (dim(V4), 1, dim(Vm3))), A_sv, Val(2), s_in)
                end
                for s_out in 1:d_out, s_in in 1:d_in
                    o_ss = _alloc_tm(TT_o, V2' ⊗ P1_out ← P1_in ⊗ Vm2, allocator)
                    push!(O_alloc_list, o_ss)
                    _subblock_slice2_copy!(_dense_sv(o_ss.data, (dim(V2), 1, 1, dim(Vm2))), O_sv, s_out, s_in)
                    O_slices[s_out, s_in] = o_ss
                end
                for r in ranges
                    single_r = length(ranges) == 1
                    V1_c = single_r ? V1 : mkspace(V1, length(r))
                    x_c = single_r ? x : _alloc_tm(TT_x, V1_c ⊗ V2 ← V4, allocator)
                    T1_list = TT_t1[]
                    try
                        if !single_r
                            x_src_sv = TensorKit.StridedView(x.data, (length(r), dim(V2), dim(V4)), (1, dim(V1), dim(V1) * dim(V2)), first(r) - 1)
                            _subblock_copy!(_dense_sv(x_c.data, (length(r), dim(V2), dim(V4))), x_src_sv)
                        end
                        for s_in in 1:d_in
                            t1 = _alloc_tm(TT_t1, V1_c ⊗ V2 ← P1_in' ⊗ Vm3, allocator)
                            @tensor backend = backend allocator = allocator t1[1 2; 5 -3] = x_c[1 2; 4] * A_slices[s_in][4 5; -3]
                            push!(T1_list, t1)
                        end
                        for s_out in 1:d_out
                            ab_cs = _alloc_tm(TT_b, V1_c ⊗ P1_out ← Vm1, allocator)
                            t2 = _alloc_tm(TT_t1, V1_c ⊗ P1_out ← Vm2 ⊗ Vm3, allocator)
                            try
                                ab_src_sv = TensorKit.StridedView(Ab.data, (length(r), d_out, dim(Vm1)), (1, dim(V1), dim(V1) * d_out), first(r) - 1)
                                _subblock_slice_copy!(_dense_sv(ab_cs.data, (length(r), 1, dim(Vm1))), ab_src_sv, Val(2), s_out)
                                for s_in in 1:d_in
                                    if s_in == 1
                                        @tensor backend = backend allocator = allocator t2[1 3; -2 -3] = T1_list[s_in][1 2; 5 -3] * O_slices[s_out, s_in][2 3; 5 -2]
                                    else
                                        @tensor backend = backend allocator = allocator t2[1 3; -2 -3] += T1_list[s_in][1 2; 5 -3] * O_slices[s_out, s_in][2 3; 5 -2]
                                    end
                                end
                                if isone(α_y)
                                    @tensor backend = backend allocator = allocator y[-1 -2; -3] += conj(ab_cs[1 3; -1]) * t2[1 3; -2 -3]
                                else
                                    @tensor backend = backend allocator = allocator y[-1 -2; -3] += α_y * conj(ab_cs[1 3; -1]) * t2[1 3; -2 -3]
                                end
                            finally
                                _free_tm!(t2, allocator)
                                _free_tm!(ab_cs, allocator)
                            end
                        end
                    finally
                        _free_all_tms!(T1_list, allocator)
                        single_r || _free_tm!(x_c, allocator)
                    end
                end
            finally
                _free_all_tms!(O_alloc_list, allocator)
                _free_all_tms!(A_slices, allocator)
            end
        else
            V1, V3, V5 = space(x, 1), space(x, 2), space(x, 3)'
            Vm1, Vm2, Vm3 = space(A, 1), space(O, 1), space(Ab, 1)
            P_in, P_out = space(A, 2), space(Ab, 2)
            ranges = _equal_ranges(dim(V5), max(chunks, 1))
            A_sv = _dense_sv(A.data, (dim(Vm1), d_in, dim(V1)))
            O_sv = _dense_sv(O.data, (dim(Vm2), d_out, d_in, dim(V3)))
            P1_in = mkspace(P_in, 1)
            P1_out = mkspace(P_out, 1)

            A_slices = TT_a[]
            O_slices = Matrix{TT_o}(undef, d_out, d_in)
            O_alloc_list = TT_o[]
            try
                for s_in in 1:d_in
                    a_s = _alloc_tm(TT_a, Vm1 ⊗ P1_in ← V1, allocator)
                    push!(A_slices, a_s)
                    _subblock_slice_copy!(_dense_sv(a_s.data, (dim(Vm1), 1, dim(V1))), A_sv, Val(2), s_in)
                end
                for s_out in 1:d_out, s_in in 1:d_in
                    o_ss = _alloc_tm(TT_o, Vm2 ⊗ P1_out ← P1_in ⊗ V3, allocator)
                    push!(O_alloc_list, o_ss)
                    _subblock_slice2_copy!(_dense_sv(o_ss.data, (dim(Vm2), 1, 1, dim(V3))), O_sv, s_out, s_in)
                    O_slices[s_out, s_in] = o_ss
                end
                for r in ranges
                    single_r = length(ranges) == 1
                    V5_c = single_r ? V5 : mkspace(V5, length(r))
                    v_c = single_r ? x : _alloc_tm(TT_x, V1 ⊗ V3 ← V5_c, allocator)
                    T1_list = TT_t1[]
                    try
                        if !single_r
                            v_src_sv = TensorKit.StridedView(x.data, (dim(V1), dim(V3), length(r)), (1, dim(V1), dim(V1) * dim(V3)), (first(r) - 1) * dim(V1) * dim(V3))
                            _subblock_copy!(_dense_sv(v_c.data, (dim(V1), dim(V3), length(r))), v_src_sv)
                        end
                        for s_in in 1:d_in
                            t1 = _alloc_tm(TT_t1, Vm1 ⊗ P1_in ← V3' ⊗ V5_c, allocator)
                            @tensor backend = backend allocator = allocator t1[-1 2; 3 5] = A_slices[s_in][-1 2; 1] * v_c[1 3; 5]
                            push!(T1_list, t1)
                        end
                        for s_out in 1:d_out
                            ab_cs = _alloc_tm(TT_b, Vm3 ⊗ P1_out ← V5_c, allocator)
                            t2 = _alloc_tm(TT_t1, Vm1 ⊗ V5_c' ← Vm2' ⊗ P1_out', allocator)
                            try
                                ab_src_sv = TensorKit.StridedView(Ab.data, (dim(Vm3), d_out, length(r)), (1, dim(Vm3), dim(Vm3) * d_out), (first(r) - 1) * dim(Vm3) * d_out)
                                _subblock_slice_copy!(_dense_sv(ab_cs.data, (dim(Vm3), 1, length(r))), ab_src_sv, Val(2), s_out)
                                for s_in in 1:d_in
                                    if s_in == 1
                                        @tensor backend = backend allocator = allocator t2[-1 5; -2 4] = T1_list[s_in][-1 2; 3 5] * O_slices[s_out, s_in][-2 4; 2 3]
                                    else
                                        @tensor backend = backend allocator = allocator t2[-1 5; -2 4] += T1_list[s_in][-1 2; 3 5] * O_slices[s_out, s_in][-2 4; 2 3]
                                    end
                                end
                                if isone(α_y)
                                    @tensor backend = backend allocator = allocator y[-1 -2; -3] += t2[-1 5; -2 4] * conj(ab_cs[-3 4; 5])
                                else
                                    @tensor backend = backend allocator = allocator y[-1 -2; -3] += α_y * t2[-1 5; -2 4] * conj(ab_cs[-3 4; 5])
                                end
                            finally
                                _free_tm!(t2, allocator)
                                _free_tm!(ab_cs, allocator)
                            end
                        end
                    finally
                        _free_all_tms!(T1_list, allocator)
                        single_r || _free_tm!(v_c, allocator)
                    end
                end
            finally
                _free_all_tms!(O_alloc_list, allocator)
                _free_all_tms!(A_slices, allocator)
            end
        end
    finally
        allocator_reset!(allocator, cp)
    end
    return y
end
