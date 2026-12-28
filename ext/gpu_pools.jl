# -----------------------------------------------------------------------------
# Generic Context/Stream-Keyed Scratch Pool (`StreamScratchPool`)
# -----------------------------------------------------------------------------
# Shared by `_QR_POOL` (`mpskit_gpu_qr.jl`), `_SVD_F64_POOL` (`mpskit_gpu_svd_f64.jl`),
# and `_KRYLOV_REDUCE_POOL` (`mpskit_krylov_vec.jl`).

struct StreamScratchPool{K, V}
    lock::ReentrantLock
    pools::Dict{K, Vector{V}}
    max_per_key::Int
    max_total::Int
    max_keys::Int
end

function StreamScratchPool{K, V}(;
        max_per_key::Int,
        max_total::Int = typemax(Int),
        max_keys::Int = typemax(Int),
    ) where {K, V}
    return StreamScratchPool{K, V}(ReentrantLock(), Dict{K, Vector{V}}(), max_per_key, max_total, max_keys)
end

Base.isempty(pool::StreamScratchPool)::Bool = @lock pool.lock isempty(pool.pools)
Base.length(pool::StreamScratchPool)::Int = @lock pool.lock length(pool.pools)

function _pool_checkout(pool::StreamScratchPool{K, V}, key::K, is_valid::F)::Union{Nothing, V} where {K, V, F}
    return @lock pool.lock begin
        stack = get(pool.pools, key, nothing)
        picked = nothing
        if !isnothing(stack)
            while !isempty(stack)
                cand = pop!(stack)
                if is_valid(cand)
                    picked = cand
                    break
                end
            end
            isempty(stack) && delete!(pool.pools, key)
        end
        picked
    end
end

function _pool_checkin!(
        pool::StreamScratchPool{K, V}, key::K, item::V,
        free_fn::F; capturing::Bool = _is_gemm_capturing(),
    )::Nothing where {K, V, F}
    evicted = V[]
    stored = @lock pool.lock begin
        stack = get(pool.pools, key, nothing)
        if !isnothing(stack) && length(stack) >= pool.max_per_key
            false
        else
            total = pool.max_total == typemax(Int) ? 0 : sum(length, values(pool.pools); init = 0)
            if !capturing && pool.max_total != typemax(Int)
                while total >= pool.max_total
                    victim_key = nothing
                    for (k, st) in pool.pools
                        isempty(st) && continue
                        if k != key
                            victim_key = k
                            break
                        elseif isnothing(victim_key)
                            victim_key = k
                        end
                    end
                    isnothing(victim_key) && break
                    vst = pool.pools[victim_key]
                    push!(evicted, popfirst!(vst))
                    isempty(vst) && delete!(pool.pools, victim_key)
                    total -= 1
                end
            end
            if isnothing(stack) && !capturing && length(pool.pools) >= pool.max_keys
                _, vst = pop!(pool.pools)
                append!(evicted, vst)
            end
            dst = get!(pool.pools, key) do
                V[]
            end
            if length(dst) < pool.max_per_key && (capturing || total < pool.max_total)
                push!(dst, item)
                true
            else
                false
            end
        end
    end
    if !capturing
        if !isempty(evicted)
            ctxs = CUDA.CuContext[]
            _collect_valid_ctxs!(ctxs, evicted)
            synced = CUDA.CuContext[]
            for ctx in ctxs
                _sync_context!(ctx) && push!(synced, ctx)
            end
            for ev in evicted
                if !CUDA.CUDACore.isvalid(ev.ctx) || any(c -> c == ev.ctx, synced)
                    free_fn(ev; sync = false)
                end
            end
        end
        stored || free_fn(item; sync = true)
    end
    return nothing
end

function _pool_reclaim!(pool::StreamScratchPool{K, V}, free_fn::F)::Nothing where {K, V, F}
    CUDA.functional() && _is_gemm_capturing() && return nothing
    entries = @lock pool.lock begin
        out = Tuple{K, V}[]
        for (k, stack) in pool.pools
            for item in stack
                push!(out, (k, item))
            end
        end
        empty!(pool.pools)
        out
    end
    isempty(entries) && return nothing
    ctxs = CUDA.CuContext[]
    for (_, item) in entries
        ctx = item.ctx
        CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs) && push!(ctxs, ctx)
    end
    synced = CUDA.CuContext[]
    for ctx in ctxs
        _sync_context!(ctx) && push!(synced, ctx)
    end
    for (k, item) in entries
        if !CUDA.CUDACore.isvalid(item.ctx) || any(c -> c == item.ctx, synced)
            free_fn(item; sync = false)
        else
            @lock pool.lock push!(get!(pool.pools, k, V[]), item)
        end
    end
    return nothing
end
