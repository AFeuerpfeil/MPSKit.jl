# -----------------------------------------------------------------------------
# Blockwise unprepared MPO derivative (C, AC, AC2)
# -----------------------------------------------------------------------------
# Replaces the monolithic `@plansor` contractions in unprepared `MPO_C_Hamiltonian`,
# `MPO_AC_Hamiltonian`, and `MPO_AC2_Hamiltonian` (including the unprepared bulk block
# of `JordanMPO_*_Hamiltonian` when `prepare_operator!!` is skipped under tight VRAM):
#   C:   y[-1; -2]       := GL[-1 3; 1] * x[1; 2] * GR[2 3; -2]
#   AC:  y[-1 -2; -3]    := GL[-1 5; 4] * x[4 2; 1] * W[5 -2; 2 3] * GR[1 3; -3]
#   AC2: y[-1 -2; -3 -4] := GL[-1 7; 6] * x[6 5; 1 3] * W1[7 -2; 5 4] * W2[4 -4; 3 2] * GR[1 2; -3]
#
# Monolithic contractions materialize `~1v` (C), `~d*v` (AC, ~1.3–2v for d=2), or
# `~d1*d2*v` (AC2, ~4v for d=2) intermediates (where `v ≈ sizeof(GL)`), plus any internal
# permutation temporaries. This module:
#   1. Iterates over nonzero MPO-leg blocks `(i, j)` (or `(i, m, j)` for AC2) when `GL`,
#      `W`, `GR` are `AbstractBlockTensorMap`s, accumulating into a single tiny `y`.
#   2. For each dense `TensorMap` block (including the giant middle block of a
#      `JordanMPOTensor` with SumSpace `[1, D, 1]`), chunks the left outer virtual leg
#      `V_L = codomain(GL)[1]` into `K` balanced chunks (sector LPT bin-packing with
#      automatic degeneracy-range splitting for oversized or few-sector spaces, and
#      equal-range slicing for `Trivial`).
#   3. Hoists the tiny `x` / `W` permutations once outside the chunk loop, executes each
#      chunk via direct contiguous `_block_mul!` and explicit `tensoralloc_add`/`tensoradd!`
#      permutations, and immediately frees each temporary via `_bw_deriv_free!` before
#      allocating the next successor.
#
# Peak temporary memory (above `GL + GR + x + out`, with `1.0x` FLOPs — zero recomputation):
#   - C:   `≈ 2v / K`
#   - AC:  `≈ 2 d v / K`  (e.g. `≤ 0.5v` at `K = 8` for `d = 2`, `≤ 0.25v` at `K = 16`)
#   - AC2: `≈ 2 d1 d2 v / K`
#
# Policy (`Defaults.derivative_blockwise_mode()`, default `:auto`):
#   - On CPU under `:auto`, returns `nothing` immediately so CPU numerics stay bit-identical.
#   - On GPU under `:auto`, stays on the fast unchunked `@plansor` path whenever the
#     estimated unchunked peak fits within `Defaults.derivative_blockwise_vram_frac()`
#     (default `0.25`) of `_device_free_vram_bytes(M)`; otherwise chooses the smallest
#     `K ∈ (2, 4, 8, 16, 32)` whose estimated peak fits.
#   - Under `:on` (`MPSKIT_DERIVATIVE_BLOCKWISE=on`), uses `Defaults.derivative_chunk_count()`.
#   - Under `:off`, always uses the unchunked `@plansor` path.

const _DERIVATIVE_CHUNK_CANDIDATES = (2, 4, 8, 16, 32)

@inline function _estimate_derivative_peak_bytes(v_bytes::Int64, d_factor::Int, k::Int)::Int64
    df = max(d_factor, 1)
    if k <= 0
        # Unchunked: intermediate `d_factor * v` plus potential contraction/permute scratch.
        mult = Float64(2 * df + 1)
        return Int64(ceil(Float64(v_bytes) * mult))
    end
    # Chunked explicit permute + mul!: peak is `2 * d_factor * v / k` (two consecutive
    # intermediates live simultaneously during a permute or GEMM), plus a small 5% margin
    # for chunk imbalance and cuBLAS/cuTENSOR metadata.
    mult = (2.0 * Float64(df)) / Float64(k) + 0.05
    return Int64(ceil(Float64(v_bytes) * mult))
end

"""
    _choose_auto_derivative_chunks(v_bytes, free_bytes, frac, d_factor; min_bytes=0) -> Int

Pure memory-aware selector returning `0` (use fast unchunked path) or the smallest chunk
count `K ∈ (2, 4, 8, 16, 32)` whose estimated peak fits in `frac * free_bytes`.
Returns `32` if `v_bytes >= min_bytes` and even `K = 32` exceeds budget.
"""
function _choose_auto_derivative_chunks(
        v_bytes::Int64, free_bytes::Union{Nothing, Int64}, frac::Float64, d_factor::Int;
        min_bytes::Int64 = Int64(0),
    )::Int
    (v_bytes <= 0 || v_bytes < min_bytes) && return 0
    isnothing(free_bytes) && return 0
    isinf(frac) && return 0
    budget = Int64(floor(frac * Float64(max(free_bytes, Int64(0)))))
    _estimate_derivative_peak_bytes(v_bytes, d_factor, 0) <= budget && return 0
    for k in _DERIVATIVE_CHUNK_CANDIDATES
        if _estimate_derivative_peak_bytes(v_bytes, d_factor, k) <= budget
            return k
        end
    end
    return last(_DERIVATIVE_CHUNK_CANDIDATES)
end

@inline function _bw_deriv_free!(t, allocator)
    if allocator isa DefaultAllocator && _is_device_storage(storagetype(t))
        _free_temp_gpu_tensor!(t)
    else
        TensorOperations.tensorfree!(t, allocator)
    end
    return nothing
end

@inline function _bw_deriv_effective_allocator(allocator, ::Type{M}) where {M}
    if allocator isa DefaultAllocator && _is_device_storage(M)
        return default_allocator(M, SerialScheduler())
    end
    return allocator
end

@inline function _bw_deriv_block_or_nothing(t::TensorMap, ::CartesianIndex)
    return t
end
@inline function _bw_deriv_block_or_nothing(t::AbstractBlockTensorMap, I::CartesianIndex)
    if BlockTensorKit.issparse(t)
        return haskey(t, I) ? t[I] : nothing
    end
    return t[I]
end

@inline _bw_deriv_is_empty(t::TensorMap) = dim(space(t)) == 0
@inline function _bw_deriv_is_empty(t::AbstractBlockTensorMap)
    length(t) == 0 && return true
    return BlockTensorKit.issparse(t) && BlockTensorKit.nonzero_length(t) == 0
end

@inline function _bw_deriv_is_dense_or_block_env(G, ::Type{I})::Bool where {I}
    sectortype(G) == I || return false
    (numout(G) == 2 && numin(G) == 1) || return false
    if G isa TensorMap
        return true
    elseif G isa AbstractBlockTensorMap
        sz = size(G)
        return sz[1] == 1 && sz[3] == 1 && eltype(G) <: TensorMap
    end
    return false
end

@inline function _bw_deriv_is_dense_or_block_mpo(W, ::Type{I})::Bool where {I}
    sectortype(W) == I || return false
    (numout(W) == 2 && numin(W) == 2) || return false
    if W isa TensorMap
        return true
    elseif W isa AbstractBlockTensorMap
        sz = size(W)
        return sz[2] == 1 && sz[3] == 1 && eltype(W) <: TensorMap
    end
    return false
end

@inline function _bw_deriv_nblocks_mpo_leg(G::TensorMap, ::Int)
    return 1
end
@inline function _bw_deriv_nblocks_mpo_leg(G::AbstractBlockTensorMap, ax::Int)
    return size(G, ax)
end

function _bw_deriv_eligible_c(GL, GR, x)::Bool
    x isa TensorMap || return false
    (numout(x) == 1 && numin(x) == 1) || return false
    I = sectortype(x)
    (BraidingStyle(I) isa Bosonic && FusionStyle(I) isa UniqueFusion) || return false
    (_bw_deriv_is_dense_or_block_env(GL, I) && _bw_deriv_is_dense_or_block_env(GR, I)) || return false
    return _bw_deriv_nblocks_mpo_leg(GL, 2) == _bw_deriv_nblocks_mpo_leg(GR, 2)
end

function _bw_deriv_eligible_ac(GL, W, GR, x)::Bool
    x isa TensorMap || return false
    (numout(x) == 2 && numin(x) == 1) || return false
    I = sectortype(x)
    (BraidingStyle(I) isa Bosonic && FusionStyle(I) isa UniqueFusion) || return false
    (_bw_deriv_is_dense_or_block_env(GL, I) && _bw_deriv_is_dense_or_block_mpo(W, I) && _bw_deriv_is_dense_or_block_env(GR, I)) || return false
    return _bw_deriv_nblocks_mpo_leg(GL, 2) == _bw_deriv_nblocks_mpo_leg(W, 1) &&
        _bw_deriv_nblocks_mpo_leg(W, 4) == _bw_deriv_nblocks_mpo_leg(GR, 2)
end

function _bw_deriv_eligible_ac2(GL, W1, W2, GR, x)::Bool
    x isa TensorMap || return false
    (numout(x) == 2 && numin(x) == 2) || return false
    I = sectortype(x)
    (BraidingStyle(I) isa Bosonic && FusionStyle(I) isa UniqueFusion) || return false
    (_bw_deriv_is_dense_or_block_env(GL, I) && _bw_deriv_is_dense_or_block_mpo(W1, I) &&
        _bw_deriv_is_dense_or_block_mpo(W2, I) && _bw_deriv_is_dense_or_block_env(GR, I)) || return false
    return _bw_deriv_nblocks_mpo_leg(GL, 2) == _bw_deriv_nblocks_mpo_leg(W1, 1) &&
        _bw_deriv_nblocks_mpo_leg(W1, 4) == _bw_deriv_nblocks_mpo_leg(W2, 1) &&
        _bw_deriv_nblocks_mpo_leg(W2, 4) == _bw_deriv_nblocks_mpo_leg(GR, 2)
end

@inline function _bw_deriv_select_mode_and_chunks(GL, GR, x, d_factor::Int)
    mode = Defaults.derivative_blockwise_mode()
    mode === :off && return (:off, 0, nothing)
    if mode === :on
        return (:on, Defaults.derivative_chunk_count(), nothing)
    end
    # :auto — leave CPU bit-identical; on device use memory-aware selection
    M = TensorKit.promote_storagetype(scalartype(x), GL, GR, x)
    _is_device_storage(M) || return (:off, 0, nothing)
    v_bytes = Int64(max(_tensor_storage_bytes(GL), _tensor_storage_bytes(GR)))
    min_bytes = Int64(Defaults.derivative_min_bytes())
    v_bytes >= min_bytes || return (:off, 0, nothing)
    free_b = _device_free_vram_bytes(M)
    free_i64 = isnothing(free_b) ? nothing : Int64(free_b)
    k = _choose_auto_derivative_chunks(
        v_bytes, free_i64, Defaults.derivative_blockwise_vram_frac(), d_factor;
        min_bytes = min_bytes,
    )
    k == 0 && return (:off, 0, nothing)
    return (:auto, k, free_i64)
end

@inline function _bw_deriv_block_chunks(mode::Symbol, k_outer::Int, free_i64, GL_b::TensorMap, GR_b::TensorMap, d_factor::Int)::Int
    mode === :on && return k_outer
    v_b = Int64(max(_tensor_storage_bytes(GL_b), _tensor_storage_bytes(GR_b)))
    min_bytes = Int64(Defaults.derivative_min_bytes())
    k_b = _choose_auto_derivative_chunks(
        v_b, free_i64, Defaults.derivative_blockwise_vram_frac(), d_factor;
        min_bytes = min_bytes,
    )
    return max(k_b, 1)
end

# -----------------------------------------------------------------------------
# Output space helpers (handles both TensorMap and 1-block-outer AbstractBlockTensorMap)
# -----------------------------------------------------------------------------

@inline _elem_space_cod(t::TensorMap, i::Int) = codomain(t)[i]
@inline _elem_space_dom(t::TensorMap, i::Int) = domain(t)[i]
@inline _elem_space_cod(t::AbstractBlockTensorMap, i::Int) = only(codomain(t)[i])
@inline _elem_space_dom(t::AbstractBlockTensorMap, i::Int) = only(domain(t)[i])

@inline function _deriv_out_space_c(GL, GR)
    return _elem_space_cod(GL, 1) ← _elem_space_dom(GR, 1)
end
@inline function _deriv_out_space_ac(GL, W, GR)
    return _elem_space_cod(GL, 1) ⊗ _elem_space_cod(W, 2) ← _elem_space_dom(GR, 1)
end
@inline function _deriv_out_space_ac2(GL, W1, W2, GR)
    return _elem_space_cod(GL, 1) ⊗ _elem_space_cod(W1, 2) ← _elem_space_dom(GR, 1) ⊗ _elem_space_cod(W2, 2)'
end

@inline function _alloc_zero_output(::Type{TT}, V_y, out) where {TT}
    y = isnothing(out) ? TT(undef, V_y) : TensorOperations.tensoralloc(TT, V_y, Val(true), out)
    zerovector!(y)
    return y
end

# -----------------------------------------------------------------------------
# Balanced outer-bond chunk planner & strided gather / scatter helpers
# -----------------------------------------------------------------------------

function _deriv_equal_ranges(n::Int, k::Int)::Vector{UnitRange{Int}}
    n <= 0 && return UnitRange{Int}[]
    kk = clamp(k, 1, n)
    base, rem = divrem(n, kk)
    ranges = Vector{UnitRange{Int}}(undef, kk)
    pos = 1
    for i in 1:kk
        len = base + (i <= rem ? 1 : 0)
        ranges[i] = pos:(pos + len - 1)
        pos += len
    end
    return ranges
end

"""
    _plan_deriv_graded_chunks(V::GradedSpace{I}, weights::Vector{Int}, max_chunks::Int)

Deterministic LPT bin-packing of sectors of `V` into at most `max_chunks` balanced chunks,
splitting any oversized sector `(q, 1:dim(V, q))` into contiguous degeneracy sub-ranges so
that even few-sector spaces (e.g. `Z₂`) or heavily skewed sector distributions (e.g. `U(1)`)
achieve `≈ 1/K` peak chunk weight. Every chunk contains each sector at most once and is
sorted by sector for deterministic traversal.
"""
function _plan_deriv_graded_chunks(
        V::GradedSpace{I}, weights::Vector{Int}, max_chunks::Int
    ) where {I <: Sector}
    secs = _sorted_sectors(V)
    n = length(secs)
    n == 0 && return Vector{Vector{Tuple{I, UnitRange{Int}}}}()
    total = 0
    for w in weights
        total += w
    end
    if max_chunks <= 1 || total == 0
        only_ch = Tuple{I, UnitRange{Int}}[(q, 1:dim(V, q)) for q in secs if dim(V, q) > 0]
        return isempty(only_ch) ? Vector{Vector{Tuple{I, UnitRange{Int}}}}() : [only_ch]
    end

    target = max(1, cld(total, max_chunks))
    pieces = Tuple{I, UnitRange{Int}, Int}[]
    for (q, w) in zip(secs, weights)
        dq = dim(V, q)
        dq == 0 && continue
        if w > target && dq > 1
            n_splits = clamp(cld(w, target), 1, min(dq, max_chunks))
            for r in _deriv_equal_ranges(dq, n_splits)
                pw = max(1, cld(w * length(r), dq))
                push!(pieces, (q, r, pw))
            end
        else
            push!(pieces, (q, 1:dq, max(w, 1)))
        end
    end

    order = sortperm(eachindex(pieces); by = i -> (-pieces[i][3], i))
    chunks = [Tuple{I, UnitRange{Int}}[] for _ in 1:max_chunks]
    loads = zeros(Int, max_chunks)
    for idx in order
        q, r, pw = pieces[idx]
        # Pick lightest bin that does not already contain sector `q`
        best = 0
        best_load = typemax(Int)
        for b in 1:max_chunks
            loads[b] < best_load || continue
            dup = false
            for (qb, _) in chunks[b]
                if qb == q
                    dup = true
                    break
                end
            end
            dup && continue
            best = b
            best_load = loads[b]
        end
        push!(chunks[best], (q, r))
        loads[best] += pw
    end
    filter!(!isempty, chunks)
    for ch in chunks
        sort!(ch; by = first)
    end
    return chunks
end

function _chunk_graded_space(V::GradedSpace{I}, chunk::Vector{Tuple{I, UnitRange{Int}}}) where {I <: Sector}
    du = isdual(V)
    dims_pairs = Pair{I, Int}[(du ? dual(q) : q) => length(r) for (q, r) in chunk]
    return Vect[I](dims_pairs; dual = du)
end

@inline function _lookup_sector_range(chunk::Vector{Tuple{I, UnitRange{Int}}}, q::I)::UnitRange{Int} where {I}
    for (qc, r) in chunk
        qc == q && return r
    end
    error("sector $q not found in derivative chunk")
end

@inline function _sv_slice_axis1_3d(sv::TensorKit.StridedView, r::UnitRange{Int})
    sz = size(sv)
    st = strides(sv)
    new_off = sv.offset + (first(r) - 1) * st[1]
    return TensorKit.StridedView(sv.parent, (length(r), sz[2], sz[3]), st, new_off, sv.op)
end

@inline function _sv_2d_as_3d(sv::TensorKit.StridedView)
    sz = size(sv)
    st = strides(sv)
    return TensorKit.StridedView(sv.parent, (sz[1], sz[2], 1), (st[1], st[2], 0), sv.offset, sv.op)
end

@inline function _sv_slice_axis1_2d_as_3d(sv::TensorKit.StridedView, r::UnitRange{Int})
    sz = size(sv)
    st = strides(sv)
    new_off = sv.offset + (first(r) - 1) * st[1]
    return TensorKit.StridedView(sv.parent, (length(r), sz[2], 1), (st[1], st[2], 0), new_off, sv.op)
end

@inline function _sv_4d_slice4_3d(sv::TensorKit.StridedView, i4::Int, r1::UnitRange{Int})
    sz = size(sv)
    st = strides(sv)
    new_off = sv.offset + (first(r1) - 1) * st[1] + (i4 - 1) * st[4]
    return TensorKit.StridedView(sv.parent, (length(r1), sz[2], sz[3]), (st[1], st[2], st[3]), new_off, sv.op)
end

@inline function _sv_copy_3d_safe!(dst, src)
    _subblock_copy!(dst, src)
    return dst
end

function _gather_gl_chunk_graded!(
        dst::TensorMap{T, S, 2, 1}, src::TensorMap{T, S, 2, 1},
        chunk::Vector{Tuple{I, UnitRange{Int}}},
    ) where {T, S, I}
    for (f1, f2) in fusiontrees(space(dst))
        q1 = f1.uncoupled[1]
        r = _lookup_sector_range(chunk, q1)
        dv = TensorKit.subblock(dst, (f1, f2))
        sv = TensorKit.subblock(src, (f1, f2))
        if first(r) == 1 && last(r) == size(sv, 1)
            _sv_copy_3d_safe!(dv, sv)
        else
            _sv_copy_3d_safe!(dv, _sv_slice_axis1_3d(sv, r))
        end
    end
    return dst
end

function _scatter_add_y_chunk_graded!(
        dst::TensorMap{Td, S, 1, 1}, src::TensorMap{Ts, S, 1, 1},
        chunk::Vector{Tuple{I, UnitRange{Int}}},
    ) where {Td, Ts, S, I}
    α = one(Td)
    for (f1, f2) in fusiontrees(space(src))
        q1 = f1.uncoupled[1]
        r = _lookup_sector_range(chunk, q1)
        dv = TensorKit.subblock(dst, (f1, f2))
        sv = TensorKit.subblock(src, (f1, f2))
        _subblock_axpy!(_sv_slice_axis1_2d_as_3d(dv, r), _sv_2d_as_3d(sv), α)
    end
    return dst
end

function _scatter_add_y_chunk_graded!(
        dst::TensorMap{Td, S, 2, 1}, src::TensorMap{Ts, S, 2, 1},
        chunk::Vector{Tuple{I, UnitRange{Int}}},
    ) where {Td, Ts, S, I}
    α = one(Td)
    for (f1, f2) in fusiontrees(space(src))
        q1 = f1.uncoupled[1]
        r = _lookup_sector_range(chunk, q1)
        dv = TensorKit.subblock(dst, (f1, f2))
        sv = TensorKit.subblock(src, (f1, f2))
        if first(r) == 1 && last(r) == size(dv, 1)
            _subblock_axpy!(dv, sv, α)
        else
            _subblock_axpy!(_sv_slice_axis1_3d(dv, r), sv, α)
        end
    end
    return dst
end

function _scatter_add_y_chunk_graded!(
        dst::TensorMap{Td, S, 2, 2}, src::TensorMap{Ts, S, 2, 2},
        chunk::Vector{Tuple{I, UnitRange{Int}}},
    ) where {Td, Ts, S, I}
    α = one(Td)
    for (f1, f2) in fusiontrees(space(src))
        q1 = f1.uncoupled[1]
        r = _lookup_sector_range(chunk, q1)
        dv = TensorKit.subblock(dst, (f1, f2))
        sv = TensorKit.subblock(src, (f1, f2))
        n4 = size(sv, 4)
        rs = 1:size(sv, 1)
        for i4 in 1:n4
            _subblock_axpy!(_sv_4d_slice4_3d(dv, i4, r), _sv_4d_slice4_3d(sv, i4, rs), α)
        end
    end
    return dst
end

@inline function _gather_gl_chunk_trivial!(
        dst::TensorMap{T, S, 2, 1}, src::TensorMap{T, S, 2, 1}, r::UnitRange{Int},
    ) where {T, S}
    n1_s = dim(codomain(src)[1])
    n2 = dim(codomain(src)[2])
    n3 = dim(domain(src)[1])
    n1_d = length(r)
    dv = TensorKit.StridedView(dst.data, (n1_d, n2, n3), (1, n1_d, n1_d * n2))
    sv = TensorKit.StridedView(src.data, (n1_d, n2, n3), (1, n1_s, n1_s * n2), first(r) - 1)
    _subblock_copy!(dv, sv)
    return dst
end

@inline function _scatter_add_y_chunk_trivial!(
        dst::TensorMap{Td, S, 1, 1}, src::TensorMap{Ts, S, 1, 1}, r::UnitRange{Int},
    ) where {Td, Ts, S}
    n1_d = dim(codomain(dst)[1])
    n2 = dim(domain(dst)[1])
    n1_s = length(r)
    dv = TensorKit.StridedView(dst.data, (n1_s, n2, 1), (1, n1_d, 0), first(r) - 1)
    sv = TensorKit.StridedView(src.data, (n1_s, n2, 1), (1, n1_s, 0))
    _subblock_axpy!(dv, sv, one(Td))
    return dst
end

@inline function _scatter_add_y_chunk_trivial!(
        dst::TensorMap{Td, S, 2, 1}, src::TensorMap{Ts, S, 2, 1}, r::UnitRange{Int},
    ) where {Td, Ts, S}
    n1_d = dim(codomain(dst)[1])
    n2 = dim(codomain(dst)[2])
    n3 = dim(domain(dst)[1])
    n1_s = length(r)
    dv = TensorKit.StridedView(dst.data, (n1_s, n2, n3), (1, n1_d, n1_d * n2), first(r) - 1)
    sv = TensorKit.StridedView(src.data, (n1_s, n2, n3), (1, n1_s, n1_s * n2))
    _subblock_axpy!(dv, sv, one(Td))
    return dst
end

@inline function _scatter_add_y_chunk_trivial!(
        dst::TensorMap{Td, S, 2, 2}, src::TensorMap{Ts, S, 2, 2}, r::UnitRange{Int},
    ) where {Td, Ts, S}
    n1_d = dim(codomain(dst)[1])
    n2 = dim(codomain(dst)[2])
    n3 = dim(domain(dst)[1])
    n4 = dim(domain(dst)[2])
    n1_s = length(r)
    st4_d = n1_d * n2 * n3
    st4_s = n1_s * n2 * n3
    α = one(Td)
    for i4 in 1:n4
        dv = TensorKit.StridedView(dst.data, (n1_s, n2, n3), (1, n1_d, n1_d * n2), (first(r) - 1) + (i4 - 1) * st4_d)
        sv = TensorKit.StridedView(src.data, (n1_s, n2, n3), (1, n1_s, n1_s * n2), (i4 - 1) * st4_s)
        _subblock_axpy!(dv, sv, α)
    end
    return dst
end

# -----------------------------------------------------------------------------
# Explicit permute + direct mul! helpers (strictly allocator-backed)
# -----------------------------------------------------------------------------

@inline function _deriv_permute_alloc(src::TensorMap{T}, p, backend, allocator) where {T}
    dst = TensorOperations.tensoralloc_add(T, src, p, false, Val(true), allocator)
    try
        TensorOperations.tensoradd!(dst, src, p, false, One(), Zero(), backend)
        return dst
    catch
        _bw_deriv_free!(dst, allocator)
        rethrow()
    end
end

@inline function _deriv_mul_alloc(
        A::TensorMap{Ta, S}, B::TensorMap{Tb, S}, backend, allocator
    ) where {Ta, Tb, S}
    V = codomain(A) ← domain(B)
    dim(V) == 0 && return nothing
    TC = TensorOperations.promote_contract(Ta, Tb)
    MC = TensorKit.promote_storagetype(TC, A, B)
    TT = tensormaptype(S, numout(A), numin(B), MC)
    C = TensorOperations.tensoralloc(TT, V, Val(true), allocator)
    try
        _block_mul!(C, A, B, One(), Zero(), backend)
        return C
    catch
        _bw_deriv_free!(C, allocator)
        rethrow()
    end
end

@inline _mk_trivial_space(ref, n::Int) = isdual(ref) ? dual(typeof(ref)(n)) : typeof(ref)(n)

function _iter_gl_chunks(f::F, GL::TensorMap{T, S, 2, 1}, k::Int, allocator) where {F, T, S}
    V_L = codomain(GL)[1]
    V_m = codomain(GL)[2]
    V_in = domain(GL)[1]
    I = sectortype(S)
    if I === Trivial
        ranges = _deriv_equal_ranges(dim(V_L), k)
        isempty(ranges) && return nothing
        single = length(ranges) == 1
        TT_gl = tensormaptype(S, 2, 1, TensorKit.similarstoragetype(storagetype(GL), T))
        for r in ranges
            if single
                f(GL, false, nothing, true)
            else
                V_Lc = _mk_trivial_space(V_L, length(r))
                V_c = V_Lc ⊗ V_m ← V_in
                dim(V_c) == 0 && continue
                GL_c = _alloc_tm(TT_gl, V_c, allocator)
                try
                    _gather_gl_chunk_trivial!(GL_c, GL, r)
                catch
                    _bw_deriv_free!(GL_c, allocator)
                    rethrow()
                end
                # Ownership of `GL_c` transfers to `f`, which frees it in its `finally`.
                f(GL_c, true, r, false)
            end
        end
    else
        secs = _sorted_sectors(V_L)
        weights = _outer_sector_weights(space(GL), 1, true, secs)
        chunks = _plan_deriv_graded_chunks(V_L, weights, k)
        isempty(chunks) && return nothing
        single = length(chunks) == 1
        TT_gl = tensormaptype(S, 2, 1, TensorKit.similarstoragetype(storagetype(GL), T))
        for ch in chunks
            if single
                f(GL, false, nothing, true)
            else
                V_Lc = _chunk_graded_space(V_L, ch)
                V_c = V_Lc ⊗ V_m ← V_in
                dim(V_c) == 0 && continue
                GL_c = _alloc_tm(TT_gl, V_c, allocator)
                try
                    _gather_gl_chunk_graded!(GL_c, GL, ch)
                catch
                    _bw_deriv_free!(GL_c, allocator)
                    rethrow()
                end
                # Ownership of `GL_c` transfers to `f`, which frees it in its `finally`.
                f(GL_c, true, ch, false)
            end
        end
    end
    return nothing
end

@inline function _scatter_add_y_chunk!(y, y_c, chunk_tag::UnitRange{Int})
    return _scatter_add_y_chunk_trivial!(y, y_c, chunk_tag)
end
@inline function _scatter_add_y_chunk!(y, y_c, chunk_tag::Vector)
    return _scatter_add_y_chunk_graded!(y, y_c, chunk_tag)
end

# -----------------------------------------------------------------------------
# Dense TensorMap block kernels (C, AC, AC2) — accumulate into `y`
# -----------------------------------------------------------------------------

# C: y[-1; -2] += GL[-1 3; 1] * x[1; 2] * GR[2 3; -2]
function _blockwise_c_dense_add!(
        y::TensorMap{Ty, S, 1, 1},
        GL::TensorMap{<:Any, S, 2, 1},
        GR::TensorMap{<:Any, S, 2, 1},
        x::TensorMap{<:Any, S, 1, 1},
        backend, allocator, k::Int,
    ) where {Ty, S}
    (dim(space(GL)) == 0 || dim(space(GR)) == 0 || dim(space(x)) == 0) && return y
    _iter_gl_chunks(GL, k, allocator) do GL_c, own_glc, tag, single
        t1 = nothing
        t1_p = nothing
        y_c = nothing
        glc_freed = false
        try
            # T1[-1 3; 2] = GL_c[-1 3; 1] * x[1; 2]
            t1 = _deriv_mul_alloc(GL_c, x, backend, allocator)
            if own_glc
                _bw_deriv_free!(GL_c, allocator)
                glc_freed = true
            end
            isnothing(t1) && return nothing

            # T1_p[-1; 2 3] = permute(T1, ((1,), (3, 2)))
            t1_p = _deriv_permute_alloc(t1, ((1,), (3, 2)), backend, allocator)
            _bw_deriv_free!(t1, allocator)
            t1 = nothing

            # y_c[-1; -2] = T1_p[-1; 2 3] * GR[2 3; -2]
            if single
                _block_mul!(y, t1_p, GR, One(), One(), backend)
            else
                y_c = _deriv_mul_alloc(t1_p, GR, backend, allocator)
                if !isnothing(y_c)
                    _scatter_add_y_chunk!(y, y_c, tag)
                end
            end
        finally
            isnothing(y_c) || _bw_deriv_free!(y_c, allocator)
            isnothing(t1_p) || _bw_deriv_free!(t1_p, allocator)
            isnothing(t1) || _bw_deriv_free!(t1, allocator)
            (own_glc && !glc_freed) && _bw_deriv_free!(GL_c, allocator)
        end
        return nothing
    end
    return y
end

# AC: y[-1 -2; -3] += GL[-1 5; 4] * x[4 2; 1] * W[5 -2; 2 3] * GR[1 3; -3]
function _blockwise_ac_dense_add!(
        y::TensorMap{Ty, S, 2, 1},
        GL::TensorMap{<:Any, S, 2, 1},
        W::TensorMap{<:Any, S, 2, 2},
        GR::TensorMap{<:Any, S, 2, 1},
        x_p::TensorMap{<:Any, S, 1, 2},
        backend, allocator, k::Int,
    ) where {Ty, S}
    (dim(space(GL)) == 0 || dim(space(W)) == 0 || dim(space(GR)) == 0 || dim(space(x_p)) == 0) && return y
    # W_p[5 2; -2 3] = permute(W, ((1, 3), (2, 4))) — tiny, hoisted across chunks
    W_p = _deriv_permute_alloc(W, ((1, 3), (2, 4)), backend, allocator)
    try
        _iter_gl_chunks(GL, k, allocator) do GL_c, own_glc, tag, single
            t1 = nothing
            t1_p = nothing
            t2_p = nothing
            t2 = nothing
            y_c = nothing
            glc_freed = false
            try
                # T1[-1 5; 2 1] = GL_c[-1 5; 4] * x_p[4; 2 1]
                t1 = _deriv_mul_alloc(GL_c, x_p, backend, allocator)
                if own_glc
                    _bw_deriv_free!(GL_c, allocator)
                    glc_freed = true
                end
                isnothing(t1) && return nothing

                # T1_p[-1 1; 5 2] = permute(T1, ((1, 4), (2, 3)))
                t1_p = _deriv_permute_alloc(t1, ((1, 4), (2, 3)), backend, allocator)
                _bw_deriv_free!(t1, allocator)
                t1 = nothing

                # T2_p[-1 1; -2 3] = T1_p[-1 1; 5 2] * W_p[5 2; -2 3]
                t2_p = _deriv_mul_alloc(t1_p, W_p, backend, allocator)
                _bw_deriv_free!(t1_p, allocator)
                t1_p = nothing
                isnothing(t2_p) && return nothing

                # T2[-1 -2; 1 3] = permute(T2_p, ((1, 3), (2, 4)))
                t2 = _deriv_permute_alloc(t2_p, ((1, 3), (2, 4)), backend, allocator)
                _bw_deriv_free!(t2_p, allocator)
                t2_p = nothing

                # y_c[-1 -2; -3] = T2[-1 -2; 1 3] * GR[1 3; -3]
                if single
                    _block_mul!(y, t2, GR, One(), One(), backend)
                else
                    y_c = _deriv_mul_alloc(t2, GR, backend, allocator)
                    if !isnothing(y_c)
                        _scatter_add_y_chunk!(y, y_c, tag)
                    end
                end
            finally
                isnothing(y_c) || _bw_deriv_free!(y_c, allocator)
                isnothing(t2) || _bw_deriv_free!(t2, allocator)
                isnothing(t2_p) || _bw_deriv_free!(t2_p, allocator)
                isnothing(t1_p) || _bw_deriv_free!(t1_p, allocator)
                isnothing(t1) || _bw_deriv_free!(t1, allocator)
                (own_glc && !glc_freed) && _bw_deriv_free!(GL_c, allocator)
            end
            return nothing
        end
    finally
        _bw_deriv_free!(W_p, allocator)
    end
    return y
end

# AC2: y[-1 -2; -3 -4] += GL[-1 7; 6] * x[6 5; 1 3] * W1[7 -2; 5 4] * W2[4 -4; 3 2] * GR[1 2; -3]
function _blockwise_ac2_dense_add!(
        y::TensorMap{Ty, S, 2, 2},
        GL::TensorMap{<:Any, S, 2, 1},
        W1::TensorMap{<:Any, S, 2, 2},
        W2::TensorMap{<:Any, S, 2, 2},
        GR::TensorMap{<:Any, S, 2, 1},
        x_p::TensorMap{<:Any, S, 1, 3},
        backend, allocator, k::Int,
    ) where {Ty, S}
    (dim(space(GL)) == 0 || dim(space(W1)) == 0 || dim(space(W2)) == 0 || dim(space(GR)) == 0 || dim(space(x_p)) == 0) && return y
    W1_p = _deriv_permute_alloc(W1, ((1, 3), (2, 4)), backend, allocator)
    W2_p = nothing
    try
        W2_p = _deriv_permute_alloc(W2, ((1, 3), (2, 4)), backend, allocator)
        _iter_gl_chunks(GL, k, allocator) do GL_c, own_glc, tag, single
            t1 = nothing
            t1_p = nothing
            t2_p = nothing
            t2 = nothing
            t3_p = nothing
            t3 = nothing
            y_raw = nothing
            y_c = nothing
            glc_freed = false
            try
                # T1[-1 7; 5 1 3] = GL_c[-1 7; 6] * x_p[6; 5 1 3]
                t1 = _deriv_mul_alloc(GL_c, x_p, backend, allocator)
                if own_glc
                    _bw_deriv_free!(GL_c, allocator)
                    glc_freed = true
                end
                isnothing(t1) && return nothing

                # T1_p[-1 1 3; 7 5] = permute(T1, ((1, 4, 5), (2, 3)))
                t1_p = _deriv_permute_alloc(t1, ((1, 4, 5), (2, 3)), backend, allocator)
                _bw_deriv_free!(t1, allocator)
                t1 = nothing

                # T2_p[-1 1 3; -2 4] = T1_p[-1 1 3; 7 5] * W1_p[7 5; -2 4]
                t2_p = _deriv_mul_alloc(t1_p, W1_p, backend, allocator)
                _bw_deriv_free!(t1_p, allocator)
                t1_p = nothing
                isnothing(t2_p) && return nothing

                # T2[-1 -2 1; 4 3] = permute(T2_p, ((1, 4, 2), (5, 3)))
                t2 = _deriv_permute_alloc(t2_p, ((1, 4, 2), (5, 3)), backend, allocator)
                _bw_deriv_free!(t2_p, allocator)
                t2_p = nothing

                # T3_p[-1 -2 1; -4 2] = T2[-1 -2 1; 4 3] * W2_p[4 3; -4 2]
                t3_p = _deriv_mul_alloc(t2, W2_p, backend, allocator)
                _bw_deriv_free!(t2, allocator)
                t2 = nothing
                isnothing(t3_p) && return nothing

                # T3[-1 -2 -4; 1 2] = permute(T3_p, ((1, 2, 4), (3, 5)))
                t3 = _deriv_permute_alloc(t3_p, ((1, 2, 4), (3, 5)), backend, allocator)
                _bw_deriv_free!(t3_p, allocator)
                t3_p = nothing

                # y_raw[-1 -2 -4; -3] = T3[-1 -2 -4; 1 2] * GR[1 2; -3]
                y_raw = _deriv_mul_alloc(t3, GR, backend, allocator)
                _bw_deriv_free!(t3, allocator)
                t3 = nothing
                isnothing(y_raw) && return nothing

                # y_c[-1 -2; -3 -4] = permute(y_raw, ((1, 2), (4, 3)))
                if single
                    TensorOperations.tensoradd!(y, y_raw, ((1, 2), (4, 3)), false, One(), One(), backend)
                else
                    y_c = _deriv_permute_alloc(y_raw, ((1, 2), (4, 3)), backend, allocator)
                    _scatter_add_y_chunk!(y, y_c, tag)
                end
            finally
                isnothing(y_c) || _bw_deriv_free!(y_c, allocator)
                isnothing(y_raw) || _bw_deriv_free!(y_raw, allocator)
                isnothing(t3) || _bw_deriv_free!(t3, allocator)
                isnothing(t3_p) || _bw_deriv_free!(t3_p, allocator)
                isnothing(t2) || _bw_deriv_free!(t2, allocator)
                isnothing(t2_p) || _bw_deriv_free!(t2_p, allocator)
                isnothing(t1_p) || _bw_deriv_free!(t1_p, allocator)
                isnothing(t1) || _bw_deriv_free!(t1, allocator)
                (own_glc && !glc_freed) && _bw_deriv_free!(GL_c, allocator)
            end
            return nothing
        end
    finally
        isnothing(W2_p) || _bw_deriv_free!(W2_p, allocator)
        _bw_deriv_free!(W1_p, allocator)
    end
    return y
end

# -----------------------------------------------------------------------------
# Block-level drivers (handles TensorMap, 1-block, and multi-block AbstractBlockTensorMap)
# -----------------------------------------------------------------------------

function _blockwise_c_into!(y::TensorMap, GL, GR, x::TensorMap, backend, allocator, mode::Symbol, k_outer::Int, free_i64)
    zerovector!(y)
    (_bw_deriv_is_empty(GL) || _bw_deriv_is_empty(GR) || dim(space(x)) == 0) && return y
    alloc_eff = _bw_deriv_effective_allocator(allocator, storagetype(y))
    cp = allocator_checkpoint!(alloc_eff)
    try
        nb = _bw_deriv_nblocks_mpo_leg(GL, 2)
        for i in 1:nb
            GL_i = _bw_deriv_block_or_nothing(GL, CartesianIndex(1, i, 1))
            isnothing(GL_i) && continue
            GR_i = _bw_deriv_block_or_nothing(GR, CartesianIndex(1, i, 1))
            isnothing(GR_i) && continue
            k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL_i, GR_i, 1)
            _blockwise_c_dense_add!(y, GL_i, GR_i, x, backend, alloc_eff, k_b)
        end
    finally
        allocator_reset!(alloc_eff, cp)
    end
    return y
end

function _blockwise_ac_into!(y::TensorMap, GL, W, GR, x::TensorMap, backend, allocator, mode::Symbol, k_outer::Int, free_i64, d_factor::Int)
    zerovector!(y)
    (_bw_deriv_is_empty(GL) || _bw_deriv_is_empty(W) || _bw_deriv_is_empty(GR) || dim(space(x)) == 0) && return y
    alloc_eff = _bw_deriv_effective_allocator(allocator, storagetype(y))
    cp = allocator_checkpoint!(alloc_eff)
    x_p = nothing
    try
        x_p = _deriv_permute_alloc(x, ((1,), (2, 3)), backend, alloc_eff)
        if W isa TensorMap && GL isa TensorMap && GR isa TensorMap
            k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL, GR, d_factor)
            _blockwise_ac_dense_add!(y, GL, W, GR, x_p, backend, alloc_eff, k_b)
        elseif W isa AbstractBlockTensorMap
            for K in BlockTensorKit.nonzero_keys(W)
                i, _, _, j = Tuple(K)
                GL_i = _bw_deriv_block_or_nothing(GL, CartesianIndex(1, i, 1))
                isnothing(GL_i) && continue
                GR_j = _bw_deriv_block_or_nothing(GR, CartesianIndex(1, j, 1))
                isnothing(GR_j) && continue
                W_ij = W[K]
                k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL_i, GR_j, d_factor)
                _blockwise_ac_dense_add!(y, GL_i, W_ij, GR_j, x_p, backend, alloc_eff, k_b)
            end
        else
            # Mixed 1-block AbstractBlockTensorMap GL/GR with TensorMap W
            GL_b = _bw_deriv_block_or_nothing(GL, CartesianIndex(1, 1, 1))
            GR_b = _bw_deriv_block_or_nothing(GR, CartesianIndex(1, 1, 1))
            if !isnothing(GL_b) && !isnothing(GR_b)
                k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL_b, GR_b, d_factor)
                _blockwise_ac_dense_add!(y, GL_b, W, GR_b, x_p, backend, alloc_eff, k_b)
            end
        end
    finally
        isnothing(x_p) || _bw_deriv_free!(x_p, alloc_eff)
        allocator_reset!(alloc_eff, cp)
    end
    return y
end

function _blockwise_ac2_into!(y::TensorMap, GL, W1, W2, GR, x::TensorMap, backend, allocator, mode::Symbol, k_outer::Int, free_i64, d_factor::Int)
    zerovector!(y)
    (_bw_deriv_is_empty(GL) || _bw_deriv_is_empty(W1) || _bw_deriv_is_empty(W2) || _bw_deriv_is_empty(GR) || dim(space(x)) == 0) && return y
    alloc_eff = _bw_deriv_effective_allocator(allocator, storagetype(y))
    cp = allocator_checkpoint!(alloc_eff)
    x_p = nothing
    try
        x_p = _deriv_permute_alloc(x, ((1,), (2, 3, 4)), backend, alloc_eff)
        if W1 isa TensorMap && W2 isa TensorMap && GL isa TensorMap && GR isa TensorMap
            k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL, GR, d_factor)
            _blockwise_ac2_dense_add!(y, GL, W1, W2, GR, x_p, backend, alloc_eff, k_b)
        else
            # Build adjacency list of W2 keyed by middle block index `m`
            nm = _bw_deriv_nblocks_mpo_leg(W1, 4)
            w2_by_m = [Tuple{Int, Any}[] for _ in 1:nm]
            if W2 isa AbstractBlockTensorMap
                for K2 in BlockTensorKit.nonzero_keys(W2)
                    m, _, _, j = Tuple(K2)
                    push!(w2_by_m[m], (j, W2[K2]))
                end
            else
                push!(w2_by_m[1], (1, W2))
            end
            if W1 isa AbstractBlockTensorMap
                for K1 in BlockTensorKit.nonzero_keys(W1)
                    i, _, _, m = Tuple(K1)
                    isempty(w2_by_m[m]) && continue
                    GL_i = _bw_deriv_block_or_nothing(GL, CartesianIndex(1, i, 1))
                    isnothing(GL_i) && continue
                    W1_im = W1[K1]
                    for (j, W2_mj) in w2_by_m[m]
                        GR_j = _bw_deriv_block_or_nothing(GR, CartesianIndex(1, j, 1))
                        isnothing(GR_j) && continue
                        k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL_i, GR_j, d_factor)
                        _blockwise_ac2_dense_add!(y, GL_i, W1_im, W2_mj, GR_j, x_p, backend, alloc_eff, k_b)
                    end
                end
            else
                GL_1 = _bw_deriv_block_or_nothing(GL, CartesianIndex(1, 1, 1))
                if !isnothing(GL_1)
                    for (j, W2_1j) in w2_by_m[1]
                        GR_j = _bw_deriv_block_or_nothing(GR, CartesianIndex(1, j, 1))
                        isnothing(GR_j) && continue
                        k_b = _bw_deriv_block_chunks(mode, k_outer, free_i64, GL_1, GR_j, d_factor)
                        _blockwise_ac2_dense_add!(y, GL_1, W1, W2_1j, GR_j, x_p, backend, alloc_eff, k_b)
                    end
                end
            end
        end
    finally
        isnothing(x_p) || _bw_deriv_free!(x_p, alloc_eff)
        allocator_reset!(alloc_eff, cp)
    end
    return y
end

# -----------------------------------------------------------------------------
# Entrypoints wired from `MPO_C_Hamiltonian`, `MPO_AC_Hamiltonian`, `MPO_AC2_Hamiltonian`
# -----------------------------------------------------------------------------

function _maybe_blockwise_c(h::MPO_C_Hamiltonian, x, out)
    Defaults.derivative_blockwise_mode() === :off && return nothing
    GL, GR = h.leftenv, h.rightenv
    _bw_deriv_eligible_c(GL, GR, x) || return nothing
    mode, k, free_i64 = _bw_deriv_select_mode_and_chunks(GL, GR, x, 1)
    k == 0 && return nothing
    V_y = _deriv_out_space_c(GL, GR)
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(GR))
    MC = TensorKit.promote_storagetype(TC, GL, x, GR)
    TT_y = tensormaptype(spacetype(x), 1, 1, MC)
    y = _alloc_zero_output(TT_y, V_y, out)
    return _blockwise_c_into!(y, GL, GR, x, h.backend, h.allocator, mode, k, free_i64)
end

function _maybe_blockwise_ac(h::MPO_AC_Hamiltonian, x, out)
    Defaults.derivative_blockwise_mode() === :off && return nothing
    GL, GR = h.leftenv, h.rightenv
    W = only(h.operators)
    _bw_deriv_eligible_ac(GL, W, GR, x) || return nothing
    d_in = dim(_elem_space_dom(W, 1))
    d_out = dim(_elem_space_cod(W, 2))
    d_factor = max(d_in, d_out, 1)
    mode, k, free_i64 = _bw_deriv_select_mode_and_chunks(GL, GR, x, d_factor)
    k == 0 && return nothing
    V_y = _deriv_out_space_ac(GL, W, GR)
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(W), scalartype(GR))
    MC = TensorKit.promote_storagetype(TC, GL, x, W, GR)
    TT_y = tensormaptype(spacetype(x), 2, 1, MC)
    y = _alloc_zero_output(TT_y, V_y, out)
    return _blockwise_ac_into!(y, GL, W, GR, x, h.backend, h.allocator, mode, k, free_i64, d_factor)
end

function _maybe_blockwise_ac2(h::MPO_AC2_Hamiltonian, x, out)
    Defaults.derivative_blockwise_mode() === :off && return nothing
    GL, GR = h.leftenv, h.rightenv
    W1, W2 = h.operators
    _bw_deriv_eligible_ac2(GL, W1, W2, GR, x) || return nothing
    d1 = max(dim(_elem_space_dom(W1, 1)), dim(_elem_space_cod(W1, 2)), 1)
    d2 = max(dim(_elem_space_dom(W2, 1)), dim(_elem_space_cod(W2, 2)), 1)
    d_factor = d1 * d2
    mode, k, free_i64 = _bw_deriv_select_mode_and_chunks(GL, GR, x, d_factor)
    k == 0 && return nothing
    V_y = _deriv_out_space_ac2(GL, W1, W2, GR)
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(W1), scalartype(W2), scalartype(GR))
    MC = TensorKit.promote_storagetype(TC, GL, x, W1, W2, GR)
    TT_y = tensormaptype(spacetype(x), 2, 2, MC)
    y = _alloc_zero_output(TT_y, V_y, out)
    return _blockwise_ac2_into!(y, GL, W1, W2, GR, x, h.backend, h.allocator, mode, k, free_i64, d_factor)
end

# `apply_into_scratch` hooks (allocate `y` from `out` before chunk checkpoint when active)
function apply_into_scratch(h::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor}, x::MPSBondTensor, out)
    y_bw = _maybe_blockwise_c(h, x, out)
    return isnothing(y_bw) ? h(x) : y_bw
end
function apply_into_scratch(h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor}, x::MPSTensor, out)
    y_bw = _maybe_blockwise_ac(h, x, out)
    return isnothing(y_bw) ? h(x) : y_bw
end
function apply_into_scratch(h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor}, x::MPOTensor, out)
    y_bw = _maybe_blockwise_ac2(h, x, out)
    return isnothing(y_bw) ? h(x) : y_bw
end

# `KrylovKit._supports_inplace_apply` / `_apply_inplace!` hooks (only when blockwise is active)
function KrylovKit._supports_inplace_apply(h::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor}, x::MPSBondTensor)
    Defaults.derivative_blockwise_mode() === :off && return false
    _bw_deriv_eligible_c(h.leftenv, h.rightenv, x) || return false
    _, k, _ = _bw_deriv_select_mode_and_chunks(h.leftenv, h.rightenv, x, 1)
    return k > 0
end
function KrylovKit._supports_inplace_apply(h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor}, x::MPSTensor)
    Defaults.derivative_blockwise_mode() === :off && return false
    W = only(h.operators)
    _bw_deriv_eligible_ac(h.leftenv, W, h.rightenv, x) || return false
    d_factor = max(dim(_elem_space_dom(W, 1)), dim(_elem_space_cod(W, 2)), 1)
    _, k, _ = _bw_deriv_select_mode_and_chunks(h.leftenv, h.rightenv, x, d_factor)
    return k > 0
end
function KrylovKit._supports_inplace_apply(h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor}, x::MPOTensor)
    Defaults.derivative_blockwise_mode() === :off && return false
    W1, W2 = h.operators
    _bw_deriv_eligible_ac2(h.leftenv, W1, W2, h.rightenv, x) || return false
    d1 = max(dim(_elem_space_dom(W1, 1)), dim(_elem_space_cod(W1, 2)), 1)
    d2 = max(dim(_elem_space_dom(W2, 1)), dim(_elem_space_cod(W2, 2)), 1)
    _, k, _ = _bw_deriv_select_mode_and_chunks(h.leftenv, h.rightenv, x, d1 * d2)
    return k > 0
end

@inline function _bw_deriv_no_alias(y, x, GL, GR)::Bool
    return y !== x && !_may_alias_conservative(y, x) &&
        !_may_alias_conservative(y, GL) && !_may_alias_conservative(y, GR)
end

function KrylovKit._apply_inplace!(y::TensorMap, h::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor}, x::MPSBondTensor)
    Defaults.derivative_blockwise_mode() === :off && return nothing
    GL, GR = h.leftenv, h.rightenv
    _bw_deriv_eligible_c(GL, GR, x) || return nothing
    (numout(y) == 1 && numin(y) == 1 && space(y) == _deriv_out_space_c(GL, GR)) || return nothing
    _bw_deriv_no_alias(y, x, GL, GR) || return nothing
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(GR))
    promote_type(scalartype(y), TC) === scalartype(y) || return nothing
    mode, k, free_i64 = _bw_deriv_select_mode_and_chunks(GL, GR, x, 1)
    k == 0 && return nothing
    return _blockwise_c_into!(y, GL, GR, x, h.backend, h.allocator, mode, k, free_i64)
end

function KrylovKit._apply_inplace!(y::TensorMap, h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor}, x::MPSTensor)
    Defaults.derivative_blockwise_mode() === :off && return nothing
    GL, GR = h.leftenv, h.rightenv
    W = only(h.operators)
    _bw_deriv_eligible_ac(GL, W, GR, x) || return nothing
    (numout(y) == 2 && numin(y) == 1 && space(y) == _deriv_out_space_ac(GL, W, GR)) || return nothing
    (_bw_deriv_no_alias(y, x, GL, GR) && !_may_alias_conservative(y, W)) || return nothing
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(W), scalartype(GR))
    promote_type(scalartype(y), TC) === scalartype(y) || return nothing
    d_factor = max(dim(_elem_space_dom(W, 1)), dim(_elem_space_cod(W, 2)), 1)
    mode, k, free_i64 = _bw_deriv_select_mode_and_chunks(GL, GR, x, d_factor)
    k == 0 && return nothing
    return _blockwise_ac_into!(y, GL, W, GR, x, h.backend, h.allocator, mode, k, free_i64, d_factor)
end

function KrylovKit._apply_inplace!(y::TensorMap, h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor}, x::MPOTensor)
    Defaults.derivative_blockwise_mode() === :off && return nothing
    GL, GR = h.leftenv, h.rightenv
    W1, W2 = h.operators
    _bw_deriv_eligible_ac2(GL, W1, W2, GR, x) || return nothing
    (numout(y) == 2 && numin(y) == 2 && space(y) == _deriv_out_space_ac2(GL, W1, W2, GR)) || return nothing
    (_bw_deriv_no_alias(y, x, GL, GR) && !_may_alias_conservative(y, W1) && !_may_alias_conservative(y, W2)) || return nothing
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(W1), scalartype(W2), scalartype(GR))
    promote_type(scalartype(y), TC) === scalartype(y) || return nothing
    d1 = max(dim(_elem_space_dom(W1, 1)), dim(_elem_space_cod(W1, 2)), 1)
    d2 = max(dim(_elem_space_dom(W2, 1)), dim(_elem_space_cod(W2, 2)), 1)
    d_factor = d1 * d2
    mode, k, free_i64 = _bw_deriv_select_mode_and_chunks(GL, GR, x, d_factor)
    k == 0 && return nothing
    return _blockwise_ac2_into!(y, GL, W1, W2, GR, x, h.backend, h.allocator, mode, k, free_i64, d_factor)
end
