# -----------------------------------------------------------------------------
# Required Basis{T} primitives (§4.1) & I/O-avoidance hooks (§4.4)
# -----------------------------------------------------------------------------

Base.length(b::HostStagedBasis) = b.released ? 0 : b.k
Base.sizehint!(b::HostStagedBasis, ::Int) = b

# Deterministic round-robin staging ring: a vector returned by `getindex` stays valid until
# `length(b.stage_ring) - 1` subsequent `getindex` calls; the `length(b.stage_ring)`-th call
# waits on that slot's `CuEvent` before overwriting it.
function Base.getindex(b::HostStagedBasis{T, S}, i::Integer) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    idx = Int(i)
    # Reuse the single-column device cache populated by `_hs_commit_from_scratch!` when valid
    # (saves 1v H2D on `last(V)` right after `pushscaled!!` in Arnoldi/GMRES).
    if b.cached_col_idx == idx && b.cached_col_slot > 0
        slot = b.cached_col_slot
        # Leave `cached_col_slot` valid until that slot is overwritten by a later `getindex` or
        # mutation; advance `stage_cursor` only if this slot is the next slot to be recycled.
        if mod1(b.stage_cursor + 1, length(b.stage_ring)) == slot
            b.stage_cursor = slot
        end
        return b.stage_ring[slot]
    end
    nslots = length(b.stage_ring)
    slot = mod1(b.stage_cursor + 1, nslots)
    b.stage_cursor = slot
    if b.cached_col_slot == slot
        _invalidate_hs_col_cache!(b)
    end
    ev = b.stage_events[slot]
    CUDA.isdone(ev) || CUDA.synchronize(ev)
    dst = b.stage_ring[slot]
    # `_hs_d2h_async!` fences `d2h_event -> compute_st`, so H2D on `compute_st` is already
    # stream-ordered after any in-flight D2H write to `b.host_buf`.
    _hs_col_h2d_async!(b, _hs_data(dst), idx, ev)
    return dst
end

# Grow the device staging ring to at least `min_slots` buffers (used by block solvers so
# `BlockLanczos` holding `X` and `Xprev` = `2 * bs` live vectors never aliases a ring slot).
function _ensure_hs_pool_slots!(b::HostStagedBasis{T}, min_slots::Int) where {T}
    _check_hs_ctx!(b)
    cur = length(b.stage_ring)
    cur >= min_slots && return b
    for _ in (cur + 1):min_slots
        slot = _hs_alloc_owned(b.proto)
        _unregister_qp_pack_ownership!(slot)
        push!(b.stage_ring, slot)
        push!(b.stage_events, CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING))
    end
    return b
end

function Base.push!(b::HostStagedBasis{T, S}, blk::KrylovKit.Block{T}) where {T, S}
    _check_hs_ctx!(b)
    bs = length(blk)
    _ensure_hs_pool_slots!(b, 2 * bs + 2)
    for v in blk
        push!(b, v)
    end
    return b
end

function _hs_copy_owned_col(b::HostStagedBasis{T, S}, i::Int) where {T, S}
    _check_hs_ctx!(b)
    _sync_hs_scratch!(b)
    out = _hs_alloc_owned(b.proto)
    _hs_col_h2d_async!(b, _hs_data(out), i, b.scratch_event)
    CUDA.synchronize(b.scratch_event)
    return out
end

function Base.setindex!(b::HostStagedBasis{T, S}, v::T, i::Integer) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    idx = Int(i)
    src = _hs_data(v)
    _invalidate_hs_col_cache!(b, idx)
    _invalidate_hs_scratch!(b)
    col_off = (idx - 1) * b.n + 1
    # Note: `_hs_d2h_async!` fences `compute_st -> copy_st` so any prior H2D read of column `i`
    # on `compute_st` completes before `copy_st` writes to column `i`.
    _hs_d2h_async!(b, col_off, src, b.n)
    return b
end

function Base.push!(b::HostStagedBasis{T, S}, v::T) where {T, S}
    _check_hs_ctx!(b)
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted push to index $knew)"))
    _hs_compatible(b.proto, v) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    src = _hs_data(v)
    # Note: do NOT reuse `scratch_vec` in `push!` because callers may mutate `v` in-place on the
    # GPU (e.g. `orthogonalize!!(vj, b, c, orth); normalize!(vj); push!(b, vj)`).
    _invalidate_hs_col_cache!(b, knew)
    _invalidate_hs_scratch!(b)
    col_off = (knew - 1) * b.n + 1
    _hs_d2h_async!(b, col_off, src, b.n)
    b.k = knew
    return b
end

function Base.pop!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot pop! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, b.k)
    _invalidate_hs_col_cache!(b, b.k)
    b.k -= 1
    return out
end

function Base.popfirst!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot popfirst! from an empty HostStagedBasis"))
    out = _hs_copy_owned_col(b, 1)
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    _invalidate_hs_col_cache!(b)
    if b.n > 0
        GC.@preserve b begin
            for j in 1:(b.k - 1)
                copyto!(view(b.host_mat, :, j), view(b.host_mat, :, j + 1))
            end
        end
    end
    b.k -= 1
    return out
end

function KrylovKit._dropfirst!(b::HostStagedBasis)
    _check_hs_ctx!(b)
    b.k >= 1 || throw(ArgumentError("cannot drop first from an empty HostStagedBasis"))
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    _invalidate_hs_col_cache!(b)
    if b.n > 0
        GC.@preserve b begin
            for j in 1:(b.k - 1)
                copyto!(view(b.host_mat, :, j), view(b.host_mat, :, j + 1))
            end
        end
    end
    b.k -= 1
    return b
end

function Base.empty!(b::HostStagedBasis)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    empty!(b.pending_rot) # all columns dropped: queued rotations are moot
    _invalidate_hs_col_cache!(b)
    _invalidate_hs_scratch!(b)
    b.k = 0
    return b
end

function Base.resize!(b::HostStagedBasis, k::Int)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis resize! is shrink-only: requested $k with length $(b.k)"))
    isempty(b.pending_rot) || _flush_hs_givens!(b)
    if b.cached_col_idx > k
        _invalidate_hs_col_cache!(b)
    end
    b.k = k
    return b
end

function KrylovKit.truncate!(b::HostStagedBasis, k::Int)
    b.released && throw(ArgumentError("HostStagedBasis has been released"))
    0 <= k <= b.k || throw(ArgumentError("HostStagedBasis truncate! requires 0 <= $k <= $(b.k)"))
    isempty(b.pending_rot) || _flush_hs_givens!(b)
    if b.cached_col_idx > k
        _invalidate_hs_col_cache!(b)
    end
    b.k = k
    return b
end

function KrylovKit.setscaled!(b::HostStagedBasis{T, S}, i::Int, x::T, α::Number) where {T, S}
    _check_hs_ctx!(b)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _hs_compatible(b.proto, x) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (i - 1) * b.n + 1
    if iszero(α)
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        _invalidate_hs_col_cache!(b, i)
        _invalidate_hs_scratch!(b)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, i), zero(S))
    else
        a = convert(S, α)
        src = _hs_data(x)
        if _hs_matches_scratch(b, src)
            _hs_commit_from_scratch!(b, i, a; src_dev = nothing)
            _invalidate_hs_scratch!(b)
        else
            _invalidate_hs_col_cache!(b, i)
            _invalidate_hs_scratch!(b)
            _hs_d2h_async!(b, col_off, src, b.n)
            if !isone(a) && b.n > 0
                _sync_hs_d2h!(b)
                _sync_hs_reads!(b)
                GC.@preserve b rmul!(view(b.host_mat, :, i), a)
            end
        end
    end
    return b
end

function KrylovKit.pushscaled!(b::HostStagedBasis{T, S}, r::T, α::Number) where {T, S}
    _check_hs_ctx!(b)
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError("HostStagedBasis capacity maxdim = $(b.maxdim) exceeded (attempted pushscaled! to index $knew)"))
    _hs_compatible(b.proto, r) || throw(ArgumentError("incompatible vector for HostStagedBasis"))
    col_off = (knew - 1) * b.n + 1
    if iszero(α)
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        _invalidate_hs_col_cache!(b, knew)
        _invalidate_hs_scratch!(b)
        b.n > 0 && GC.@preserve b fill!(view(b.host_mat, :, knew), zero(S))
    else
        a = convert(S, α)
        src = _hs_data(r)
        if _hs_matches_scratch(b, src)
            # Fast path (GMRES/Arnoldi/Lanczos): `r` was just orthogonalized into `scratch_vec`!
            # Normalize directly on host into column `knew` (zero D2H, zero sync rmul! roundtrip)
            # and scale `r` on device into the staging ring cache (zero H2D) so the next `last(V)`
            # hits the device cache. Total: 1v D2H + 1v H2D = 2v/step.
            _hs_commit_from_scratch!(b, knew, a; src_dev = src)
            _invalidate_hs_scratch!(b)
        else
            _invalidate_hs_col_cache!(b, knew)
            _invalidate_hs_scratch!(b)
            _hs_d2h_async!(b, col_off, src, b.n)
            if !isone(a) && b.n > 0
                _sync_hs_d2h!(b)
                _sync_hs_reads!(b)
                GC.@preserve b rmul!(view(b.host_mat, :, knew), a)
            end
        end
    end
    b.k = knew
    return b
end

KrylovKit.pushscaled!!(b::HostStagedBasis, r, α::Number) = KrylovKit.pushscaled!(b, r, α)

