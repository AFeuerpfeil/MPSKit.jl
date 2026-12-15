# -----------------------------------------------------------------------------
# Stream-Safe Synchronization, Eviction & OOM Reclaim for Grouped GEMM Caches
# -----------------------------------------------------------------------------

function _with_valid_ctx(f::F, ctx::CUDA.CuContext) where {F}
    CUDA.CUDACore.isvalid(ctx) || return nothing
    _cuda_ctx() == ctx && return f()
    return CUDA.CUDACore.context!(f, ctx)
end

function _collect_valid_ctxs!(ctxs::Vector{CUDA.CuContext}, entries)::Nothing
    for e in entries
        ctx = e.ctx
        if CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs)
            push!(ctxs, ctx)
        end
    end
    return nothing
end

function _sync_context!(ctx::CUDA.CuContext)::Bool
    (CUDA.functional() && CUDA.CUDACore.isvalid(ctx)) || return false
    res = _with_valid_ctx(ctx) do
        CUDA.CUDACore.is_capturing() && return false
        CUDA.device_synchronize()
        return true
    end
    return res === true
end

function _safe_unsafe_free!(v)::Nothing
    v === nothing && return nothing
    try
        CUDA.unsafe_free!(v)
    catch e
        e isa CUDA.CuError || rethrow()
    end
    return nothing
end

function _free_gemm_plan!(p::_GemmPlan)::Nothing
    _with_valid_ctx(p.ctx) do
        foreach(_safe_unsafe_free!, (p.small_descs, p.small_tiles, p.zero_descs, p.large_descs))
    end
    return nothing
end

function _free_ptr_scratch!(ps::_GemmPtrScratch)::Nothing
    _with_valid_ctx(ps.ctx) do
        foreach(_safe_unsafe_free!, (ps.ptrA, ps.ptrB, ps.ptrC))
    end
    return nothing
end

function _free_graph_ref!(obj)::Nothing
    if obj isa Tuple
        foreach(_safe_unsafe_free!, obj)
    else
        _safe_unsafe_free!(obj)
    end
    return nothing
end

function _sync_and_free_gemm_victims!(;
        plans::Union{Nothing, Vector{_GemmPlan}} = nothing,
        ptrs::Union{Nothing, Vector{_GemmPtrScratch}} = nothing,
        scalars::Union{Nothing, Vector{_GemmScalarEntry}} = nothing,
        graph_refs::Union{Nothing, Vector{Tuple{CUDA.CuContext, Any}}} = nothing,
    )::Nothing
    has_p = plans !== nothing && !isempty(plans)
    has_s = ptrs !== nothing && !isempty(ptrs)
    has_sc = scalars !== nothing && !isempty(scalars)
    has_gr = graph_refs !== nothing && !isempty(graph_refs)
    (has_p || has_s || has_sc || has_gr) || return nothing
    (CUDA.functional() && !_is_gemm_capturing()) || return nothing
    ctxs = CUDA.CuContext[]
    has_p && _collect_valid_ctxs!(ctxs, plans)
    has_s && _collect_valid_ctxs!(ctxs, ptrs)
    has_sc && _collect_valid_ctxs!(ctxs, scalars)
    if has_gr
        for (ctx, _) in graph_refs
            if CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs)
                push!(ctxs, ctx)
            end
        end
    end
    isempty(ctxs) && return nothing
    synced = CUDA.CuContext[]
    GC.@preserve plans ptrs scalars graph_refs begin
        for ctx in ctxs
            _sync_context!(ctx) && push!(synced, ctx)
        end
    end
    isempty(synced) && return nothing
    if has_p
        for p in plans
            any(c -> c == p.ctx, synced) && _free_gemm_plan!(p)
        end
    end
    if has_s
        for ps in ptrs
            any(c -> c == ps.ctx, synced) && _free_ptr_scratch!(ps)
        end
    end
    if has_gr
        for (ctx, obj) in graph_refs
            any(c -> c == ctx, synced) && _with_valid_ctx(() -> _free_graph_ref!(obj), ctx)
        end
    end
    return nothing
end

function _prune_dead_gemm_caches_locked!()::Union{Nothing, Vector{Tuple{CUDA.CuContext, Any}}}
    filter!(p -> CUDA.CUDACore.isvalid(p.second.ctx), _MPSKIT_GEMM_CACHE)
    filter!(p -> CUDA.CUDACore.isvalid(p.second.ctx), _MPSKIT_GEMM_PTR_SCRATCH)
    dead_cids = nothing
    for (k, e) in collect(_MPSKIT_GEMM_SCALAR_REFS)
        if !CUDA.CUDACore.isvalid(e.ctx)
            delete!(_MPSKIT_GEMM_SCALAR_REFS, k)
            dead_cids === nothing && (dead_cids = Set{UInt}())
            push!(dead_cids, k[1])
        end
    end
    dead_cids === nothing || filter!(st -> !(st[1] in dead_cids), _MPSKIT_GEMM_SCALAR_SEEDED)
    dead_graph_refs = nothing
    capturing = CUDA.functional() && _is_gemm_capturing()
    for (cid, (ctx, refs)) in collect(_GRAPH_PINNED_REFS)
        if !CUDA.CUDACore.isvalid(ctx)
            delete!(_GRAPH_PINNED_REFS, cid)
        elseif !capturing
            keep = Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]
            for item in refs
                if _is_stream_live(item[2])
                    push!(keep, item)
                else
                    dead_graph_refs === nothing && (dead_graph_refs = Tuple{CUDA.CuContext, Any}[])
                    push!(dead_graph_refs, (ctx, item[3]))
                end
            end
            if isempty(keep)
                delete!(_GRAPH_PINNED_REFS, cid)
            elseif length(keep) != length(refs)
                _GRAPH_PINNED_REFS[cid] = (ctx, keep)
            end
        end
    end
    return dead_graph_refs
end

function _find_unpinned_key(dict::Dict; skip_common::Bool = false)
    oldest_k = nothing
    oldest_t = typemax(UInt64)
    for (k, v) in dict
        if !_is_entry_pinned(v) && (!skip_common || !_is_common_gemm_scalar(k[3])) &&
                (oldest_k === nothing || v.last_used < oldest_t)
            oldest_t = v.last_used
            oldest_k = k
        end
    end
    return oldest_k
end

function _evict_unpinned_to_cap_locked!(dict::Dict, target::Int, ::Type{V})::Union{Nothing, Vector{V}} where {V}
    victims = nothing
    while length(dict) > target
        victim = _find_unpinned_key(dict)
        victim === nothing && break
        victims === nothing && (victims = V[])
        push!(victims, pop!(dict, victim))
    end
    return victims
end

function _trim_gemm_scalars_locked!(target::Int)::Union{Nothing, Vector{_GemmScalarEntry}}
    victims = nothing
    while length(_MPSKIT_GEMM_SCALAR_REFS) > target
        victim = _find_unpinned_key(_MPSKIT_GEMM_SCALAR_REFS; skip_common = true)
        victim === nothing && (victim = _find_unpinned_key(_MPSKIT_GEMM_SCALAR_REFS))
        victim === nothing && break
        victims === nothing && (victims = _GemmScalarEntry[])
        push!(victims, pop!(_MPSKIT_GEMM_SCALAR_REFS, victim))
        _is_common_gemm_scalar(victim[3]) && delete!(_MPSKIT_GEMM_SCALAR_SEEDED, (victim[1], victim[2]))
    end
    return victims
end

function _unpin_gemm_graph_stream!(sid::UInt64, stream::Union{Nothing, CUDA.CuStream} = nothing)::Nothing
    removed_refs = lock(_MPSKIT_GEMM_LOCK) do
        for (k, ps) in _MPSKIT_GEMM_PTR_SCRATCH
            if (sid != UInt64(0) && k[2] == sid) ||
                    (stream !== nothing && ps.pinned_stream !== nothing && ps.pinned_stream.value === stream)
                ps.pinned_for_graph = false
                ps.pinned_stream = nothing
            end
        end
        foreach(p -> _unpin_shared_entry_stream_locked!(p, sid, stream), values(_MPSKIT_GEMM_CACHE))
        foreach(e -> _unpin_shared_entry_stream_locked!(e, sid, stream), values(_MPSKIT_GEMM_SCALAR_REFS))
        gr_out = nothing
        for (cid, (ctx, refs)) in collect(_GRAPH_PINNED_REFS)
            keep = Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]
            for item in refs
                if _is_stream_entry_live_other(item[1], item[2], sid, stream)
                    push!(keep, item)
                elseif CUDA.CUDACore.isvalid(ctx)
                    gr_out === nothing && (gr_out = Tuple{CUDA.CuContext, Any}[])
                    push!(gr_out, (ctx, item[3]))
                end
            end
            if isempty(keep)
                delete!(_GRAPH_PINNED_REFS, cid)
            else
                _GRAPH_PINNED_REFS[cid] = (ctx, keep)
            end
        end
        gr_out
    end
    _sync_and_free_gemm_victims!(; graph_refs = removed_refs)
    return nothing
end

function _rebind_existing_cublas_stream!()::Nothing
    CUDA.functional() || return nothing
    tls = task_local_storage()
    haskey(tls, :CUBLAS) || return nothing
    states = tls[:CUBLAS]
    if !(states isa AbstractDict) || haskey(states, _cuda_ctx())
        CUDA.cuBLAS.handle()
    end
    return nothing
end

function _reclaim_gemm_cache!(include_pinned::Bool)::Nothing
    CUDA.functional() && _is_gemm_capturing() && return nothing
    if CUDA.functional() && lock(
            () -> !isempty(_MPSKIT_GEMM_CACHE) || !isempty(_MPSKIT_GEMM_PTR_SCRATCH) ||
                !isempty(_MPSKIT_GEMM_SCALAR_REFS) || !isempty(_GRAPH_PINNED_REFS),
            _MPSKIT_GEMM_LOCK,
        )
        _rebind_existing_cublas_stream!()
    end
    _drain_retired_streams!()
    lock(_MPSKIT_STREAM_ID_LOCK) do
        filter!(p -> _is_stream_live(p.second[1]), _MPSKIT_STREAM_IDS)
    end
    plans_to_free, ptrs_to_free, scalars_to_free, graph_refs_to_free = lock(_MPSKIT_GEMM_LOCK) do
        dead_gr = _prune_dead_gemm_caches_locked!()
        p_out = _GemmPlan[]
        s_out = _GemmPtrScratch[]
        sc_out = _GemmScalarEntry[]
        gr_out = dead_gr === nothing ? Tuple{CUDA.CuContext, Any}[] : dead_gr
        for (k, p) in collect(_MPSKIT_GEMM_CACHE)
            if include_pinned || !_is_entry_pinned(p)
                delete!(_MPSKIT_GEMM_CACHE, k)
                push!(p_out, p)
            end
        end
        for (k, ps) in collect(_MPSKIT_GEMM_PTR_SCRATCH)
            if include_pinned || !_is_entry_pinned(ps)
                delete!(_MPSKIT_GEMM_PTR_SCRATCH, k)
                push!(s_out, ps)
            end
        end
        for (k, e) in collect(_MPSKIT_GEMM_SCALAR_REFS)
            if include_pinned || !_is_entry_pinned(e)
                delete!(_MPSKIT_GEMM_SCALAR_REFS, k)
                push!(sc_out, e)
                _is_common_gemm_scalar(k[3]) && delete!(_MPSKIT_GEMM_SCALAR_SEEDED, (k[1], k[2]))
            end
        end
        if include_pinned
            empty!(_MPSKIT_GEMM_SCALAR_SEEDED)
            for (_, (ctx, refs)) in _GRAPH_PINNED_REFS
                for (_, _, obj) in refs
                    push!(gr_out, (ctx, obj))
                end
            end
            empty!(_GRAPH_PINNED_REFS)
        end
        (p_out, s_out, sc_out, gr_out)
    end
    _sync_and_free_gemm_victims!(;
        plans = plans_to_free,
        ptrs = ptrs_to_free,
        scalars = scalars_to_free,
        graph_refs = graph_refs_to_free,
    )
    return nothing
end
