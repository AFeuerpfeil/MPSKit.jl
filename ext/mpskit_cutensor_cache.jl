# -----------------------------------------------------------------------------
# (ctx, stream)-Scoped Alignment-Keyed LRU CuTensorPlan Cache & Pinning
# -----------------------------------------------------------------------------
# Optional `cuTENSOR` via `TensorOperationscuTENSORExt`; zero hard dependency
# on `cuTENSOR` or `Strided`. `CachedCuTENSORBackend` is always available on GPU
# so grouped GEMM (`U1Irrep` / `SU2Irrep`) works even without `cuTENSOR`.

const _CUTENSOR_MAX_ALIGNMENT = UInt(256)
# Minimum operand pointer alignment required by cuTENSOR 2.x descriptors (prevents error 716 on <16B views).
const _CUTENSOR_MIN_ALIGNMENT = UInt32(16)
const _OP_TAG_PERMUTE = UInt8(0x01)
const _OP_TAG_BINARY = UInt8(0x02)
const _OP_TAG_CONTRACT = UInt8(0x03)
const _OP_TAG_TRACE = UInt8(0x04)
const _CUTENSOR_CAP_MISS_MSG =
    "MPSKit: cuTENSOR plan cache miss during CUDA stream capture (warm up outside capture first)"

@inline _cutensor_ext() = Base.get_extension(TensorOperations, :TensorOperationscuTENSORExt)

# Cache the world age at which `TensorOperationscuTENSORExt` (and `cuTENSOR`) finished
# defining its methods and bindings. On Julia 1.12/1.13, binding partitions can expose
# `Base.get_extension(...)` before an older-world compiled caller can see `ext.cuTENSOR`
# or extension methods, causing `UndefVarError`/`MethodError` unless gated by `invokelatest`.
# Packing `(ext, world)` into a single immutable entry stored in an atomic `Union{Nothing, ...}`
# pointer slot gives a single pointer-width acquire load with no torn-read window.
struct _CuTensorWorldEntry
    ext::Module
    world::UInt
end

mutable struct _CuTensorWorldCache
    @atomic entry::Union{Nothing, _CuTensorWorldEntry}
end
const _CUTENSOR_WORLD_CACHE = _CuTensorWorldCache(nothing)
const _CUTENSOR_WORLD_LOCK = ReentrantLock()

const _HAS_TLS_WORLD_AGE_CCALL = @static if isdefined(Base, :tls_world_age)
    false
else
    (try; cglobal(:jl_get_tls_world_age, Cvoid) != C_NULL; catch; false; end)
end

@inline function _current_world_age()::UInt
    @static if isdefined(Base, :tls_world_age)
        return UInt(Base.tls_world_age())
    else
        return _HAS_TLS_WORLD_AGE_CCALL ? ccall(:jl_get_tls_world_age, UInt, ()) : UInt(0)
    end
end

@noinline function _init_cutensor_ext_world(ext::Module)::UInt
    return lock(_CUTENSOR_WORLD_LOCK) do
        c = _CUTENSOR_WORLD_CACHE
        e = @atomic :acquire c.entry
        if e !== nothing && e.ext === ext
            return e.world
        end
        w = Base.invokelatest() do
            w_max = UInt(0)
            if hasfield(Method, :primary_world)
                for f in (TensorOperations.tensoradd!, TensorOperations.tensorcontract!, TensorOperations.tensortrace!)
                    for m in methods(f)
                        if m.module === ext
                            mw = reinterpret(UInt, m.primary_world)
                            mw > w_max && (w_max = mw)
                        end
                    end
                end
                if isdefined(ext, :cuTENSOR)
                    ext_ct = ext.cuTENSOR
                    if ext_ct isa Module
                        for m in methods(CUDA.unsafe_free!)
                            if m.module === ext_ct
                                mw = reinterpret(UInt, m.primary_world)
                                mw > w_max && (w_max = mw)
                            end
                        end
                    end
                end
            end
            w_max == UInt(0) ? UInt(Base.get_world_counter()) : w_max
        end
        @atomic :release c.entry = _CuTensorWorldEntry(ext, w)
        return w
    end
end

@inline function _cutensor_needs_invokelatest(ext::Module)::Bool
    e = @atomic :acquire _CUTENSOR_WORLD_CACHE.entry
    w = (e !== nothing && e.ext === ext) ? e.world : _init_cutensor_ext_world(ext)
    return _current_world_age() < w
end

@inline _cut_stream(::Nothing = nothing)::CUDA.CuStream = CUDA.stream()
@inline _cut_stream(ct)::CUDA.CuStream = ct.stream()

@inline _cut_stream_id(ct = nothing)::UInt64 = _gemm_stream_id(_cut_stream(ct))
@inline _is_cut_capturing(ct = nothing)::Bool = CUDA.is_capturing(_cut_stream(ct))
@inline _cut_ctx_stream(ct) = (_gemm_ctx_id(_cuda_ctx()), _gemm_stream_id(_cut_stream(ct)))

@inline _cutensor_alignment(a)::UInt32 = UInt32(gcd(_CUTENSOR_MAX_ALIGNMENT, convert(UInt, pointer(a))))
@inline _cutensor_op(ct::Module, sv, conj_flag::Bool) =
    (eltype(sv) <: Real || !xor(conj_flag, sv.op === conj)) ? ct.OP_IDENTITY : ct.OP_CONJ

@inline _cut_dtype_tag(::Type{Float32}) = Int8(1)
@inline _cut_dtype_tag(::Type{ComplexF32}) = Int8(2)
@inline _cut_dtype_tag(::Type{Float64}) = Int8(3)
@inline _cut_dtype_tag(::Type{ComplexF64}) = Int8(4)
@inline _cut_dtype_tag(::Type{Float16}) = Int8(5)
@inline _cut_dtype_tag(::Type{ComplexF16}) = Int8(0)
@inline _cut_dtype_tag(::Type) = Int8(0)

@inline function _to_cu_strided_view_raw(ext::Module, a)
    a isa ext.CuStridedView && return a
    TensorOperations.isstrided(a) || return nothing
    sv = ext.StridedView(a)
    return sv.parent isa CuArray ? sv : nothing
end

@inline function _normalize_conj_dest(svC, α, β, conjA::Bool)
    if eltype(svC) <: Complex && svC.op === conj
        return (conj(svC), conj(α), conj(β), !conjA)
    end
    return (svC, α, β, conjA)
end

@inline function _normalize_conj_dest(svC, α, β, conjA::Bool, conjB::Bool)
    if eltype(svC) <: Complex && svC.op === conj
        return (conj(svC), conj(α), conj(β), !conjA, !conjB)
    end
    return (svC, α, β, conjA, conjB)
end

const _CUTENSOR_DEFAULT_MAX_WORKSPACE_BYTES = 256 * 1024 * 1024
const _CUTENSOR_MAX_WORKSPACE_BYTES_OVERRIDE = Threads.Atomic{Int}(-1)

function _parse_cutensor_cache_bytes(raw::AbstractString)::Union{Nothing, Int}
    parsed = tryparse(Int, strip(raw))
    return (parsed !== nothing && parsed >= 0) ? parsed : nothing
end

function _default_cutensor_max_workspace_bytes()::Int
    ov = _CUTENSOR_MAX_WORKSPACE_BYTES_OVERRIDE[]
    ov >= 0 && return ov
    return MPSKit.Defaults._cutensor_cache_bytes()
end

# Plan handle without a private device workspace: contractions and reductions on the same
# `(ctx, stream)` serialize on the GPU, so they reuse one shared workspace buffer per
# `(ctx, stream)` in `CuTensorPlanCache.shared_workspaces` instead of allocating a separate
# 32 MiB workspace per cached contraction shape.
mutable struct _SharedCuTensorPlan
    ctx::CUDA.CuContext
    handle::Any
    required_bytes::Int
    scalar_type::DataType
    destroy_fn::Any
end

function _destroy_shared_cutensor_plan!(p::_SharedCuTensorPlan)::Nothing
    h = p.handle
    h == C_NULL && return nothing
    p.handle = C_NULL
    if _cu_ctx_isvalid(p.ctx)
        try
            CUDA.context!(p.ctx) do
                p.destroy_fn(h)
            end
        catch err
            err isa CUDA.CuError || rethrow()
        end
    end
    return nothing
end

@inline function _cutensor_plan_workspace_bytes(plan)::Int
    plan isa _SharedCuTensorPlan && return 0
    if hasproperty(plan, :workspace)
        ws = plan.workspace
        return ws isa AbstractArray ? Int(sizeof(ws)) : 0
    end
    return 0
end

@inline function _cutensor_plan_required_bytes(plan)::Int
    plan isa _SharedCuTensorPlan && return plan.required_bytes
    return _cutensor_plan_workspace_bytes(plan)
end

mutable struct _SharedCuTensorWorkspace
    ctx::CUDA.CuContext
    stream_id::UInt64
    buf::CuVector{UInt8, CUDA.DeviceMemory}
    in_use::Int
    pinned_for_graph::Bool
    pinned_stream::Union{Nothing, WeakRef}
    const retired_bufs::Vector{CuVector{UInt8, CUDA.DeviceMemory}}
end

@inline function _is_ws_pinned(w::_SharedCuTensorWorkspace)::Bool
    w.pinned_for_graph || return false
    if !_is_stream_live(w.pinned_stream)
        w.pinned_for_graph = false
        w.pinned_stream = nothing
        return false
    end
    return true
end

mutable struct _CuTensorPlanEntry
    ctx::CUDA.CuContext
    stream_id::UInt64
    plan::Any
    workspace_bytes::Int
    last_used::UInt64
    in_use::Int
    evicted::Bool
    allow_free_pinned::Bool
    pinned_for_graph::Bool
    pinned_stream::Union{Nothing, WeakRef}
end

# Lifetime and stream-ordering invariants:
# - An entry with `in_use > 0` or `_is_entry_pinned(e)` is never evicted by LRU trimming or
#   non-pinned reclaim (`include_pinned = false`).
# - Forced reclaim (`include_pinned = true`) may remove an `in_use > 0` entry from `c.plans`,
#   marking `e.evicted = true` and `e.allow_free_pinned = true`; it is freed only when the last
#   active caller exits `_release_cutensor_plan_entry!`.
# - If freeing is deferred because the caller's stream is capturing, the entry is pushed onto
#   `c.retired` and drained on the next non-capturing cache miss, reclaim, or cap update (not on
#   every acquire).
# - `_free_cutensor_entries!` synchronizes the entry's stream (or context when `allow_pinned`
#   or cross-stream) before destroying the plan handle and freeing its workspace.

@inline function _is_entry_pinned(e::_CuTensorPlanEntry)::Bool
    e.pinned_for_graph || return false
    if !_is_stream_live(e.pinned_stream)
        e.pinned_for_graph = false
        e.pinned_stream = nothing
        return false
    end
    return true
end

mutable struct CuTensorPlanCache
    const plans::Dict{Any, _CuTensorPlanEntry}
    const retired::Vector{_CuTensorPlanEntry}
    const shared_workspaces::Dict{Tuple{UInt, UInt64}, _SharedCuTensorWorkspace}
    const lock::ReentrantLock
    max_entries::Int
    max_workspace_bytes::Int
    workspace_bytes::Int
    tick::UInt64
    hits::Int
    misses::Int
    evictions::Int
end

const _CUTENSOR_REGISTRY_LOCK = ReentrantLock()
const _CUTENSOR_CACHE_REGISTRY = WeakRef[]

function _register_cutensor_cache!(c::CuTensorPlanCache)::CuTensorPlanCache
    lock(_CUTENSOR_REGISTRY_LOCK) do
        filter!(wr -> wr.value !== nothing, _CUTENSOR_CACHE_REGISTRY)
        push!(_CUTENSOR_CACHE_REGISTRY, WeakRef(c))
    end
    return c
end

function CuTensorPlanCache(
        max_entries::Int = 512,
        max_workspace_bytes::Int = _default_cutensor_max_workspace_bytes(),
    )
    max_workspace_bytes >= 0 ||
        throw(ArgumentError("cuTENSOR cache max_workspace_bytes must be >= 0, got $max_workspace_bytes"))
    c = CuTensorPlanCache(
        Dict{Any, _CuTensorPlanEntry}(), _CuTensorPlanEntry[],
        Dict{Tuple{UInt, UInt64}, _SharedCuTensorWorkspace}(), ReentrantLock(),
        max_entries, max_workspace_bytes, 0, UInt64(0), 0, 0, 0,
    )
    return _register_cutensor_cache!(c)
end

function _live_cutensor_caches()::Vector{CuTensorPlanCache}
    return lock(_CUTENSOR_REGISTRY_LOCK) do
        filter!(wr -> wr.value isa CuTensorPlanCache, _CUTENSOR_CACHE_REGISTRY)
        CuTensorPlanCache[wr.value::CuTensorPlanCache for wr in _CUTENSOR_CACHE_REGISTRY if wr.value isa CuTensorPlanCache]
    end
end

function _prune_dead_cutensor_locked!(c::CuTensorPlanCache)::Nothing
    for k in collect(keys(c.plans))
        e = c.plans[k]
        if !_cu_ctx_isvalid(e.ctx)
            delete!(c.plans, k)
            c.workspace_bytes = max(0, c.workspace_bytes - e.workspace_bytes)
        end
    end
    return nothing
end

function _evict_lru_locked!(
        c::CuTensorPlanCache, target_entries::Int, target_bytes::Int = typemax(Int),
    )::Vector{_CuTensorPlanEntry}
    _prune_dead_cutensor_locked!(c)
    victims = _CuTensorPlanEntry[]
    while length(c.plans) > target_entries || c.workspace_bytes > target_bytes
        oldest_k, oldest_t = nothing, typemax(UInt64)
        for (k, e) in c.plans
            if !_is_entry_pinned(e) && e.in_use == 0 && e.last_used < oldest_t
                oldest_t, oldest_k = e.last_used, k
            end
        end
        oldest_k === nothing && break
        victim = pop!(c.plans, oldest_k)
        victim.evicted = true
        c.workspace_bytes = max(0, c.workspace_bytes - victim.workspace_bytes)
        push!(victims, victim)
        c.evictions += 1
    end
    return victims
end

_free_cutensor_plan_handle!(plan::_SharedCuTensorPlan)::Nothing =
    _destroy_shared_cutensor_plan!(plan)

function _free_cutensor_plan_handle!(plan)::Nothing
    # NOTE: caller MUST have synchronized every stream/context that used `plan`
    # (see `_free_cutensor_entries!`) and verified `in_use == 0` before freeing.
    # For real `cuTENSOR.CuTensorPlan` (`handle != C_NULL`), `CUDA.unsafe_free!(plan)` already
    # frees `plan.workspace` and destroys the handle — do NOT double-free `plan.workspace`.
    # Only synthetic/test plans with `handle == C_NULL` free `plan.workspace` explicitly here.
    if plan.handle != C_NULL
        CUDA.unsafe_free!(plan)
    elseif hasproperty(plan, :workspace) && plan.workspace isa CuArray
        _safe_unsafe_free!(plan.workspace)
    end
    return nothing
end

function _destroy_cutensor_plan!(e::_CuTensorPlanEntry)::Nothing
    _with_valid_ctx(e.ctx) do
        try
            ext = _cutensor_ext()
            if ext !== nothing && _cutensor_needs_invokelatest(ext)
                Base.invokelatest(_free_cutensor_plan_handle!, e.plan)
            else
                _free_cutensor_plan_handle!(e.plan)
            end
        catch err
            err isa CUDA.CuError || rethrow()
        end
    end
    return nothing
end

function _free_cutensor_entries!(
        entries::Vector{_CuTensorPlanEntry};
        allow_pinned::Bool = false, fresh_duplicate::Bool = false,
    )::Vector{_CuTensorPlanEntry}
    isempty(entries) && return _CuTensorPlanEntry[]
    (!CUDA.functional() || _is_cut_capturing()) && return copy(entries)
    if fresh_duplicate
        foreach(_destroy_cutensor_plan!, entries)
        return _CuTensorPlanEntry[]
    end
    cur_ctx, cur_st = _cuda_ctx(), _cut_stream()
    cur_stream_id = _gemm_stream_id(cur_st)
    all_cur_stream, has_valid = !allow_pinned, false
    for e in entries
        _cu_ctx_isvalid(e.ctx) || continue
        has_valid = true
        if all_cur_stream && (e.ctx != cur_ctx || e.stream_id != cur_stream_id)
            all_cur_stream = false
        end
    end
    has_valid || return _CuTensorPlanEntry[]
    synced = CUDA.CuContext[]
    GC.@preserve entries begin
        if all_cur_stream
            CUDA.synchronize(cur_st)
            push!(synced, cur_ctx)
        else
            ctxs = CUDA.CuContext[]
            _collect_valid_ctxs!(ctxs, entries)
            for ctx in ctxs
                _sync_context!(ctx) && push!(synced, ctx)
            end
        end
    end
    unfreed = _CuTensorPlanEntry[]
    for e in entries
        _cu_ctx_isvalid(e.ctx) || continue
        (!allow_pinned && _is_entry_pinned(e)) && continue
        if any(c -> c == e.ctx, synced)
            _destroy_cutensor_plan!(e)
        else
            push!(unfreed, e)
        end
    end
    return unfreed
end

function _drain_retired_cutensor_entries!(c::CuTensorPlanCache)::Nothing
    (CUDA.functional() && _is_cut_capturing()) && return nothing
    pending = lock(c.lock) do
        isempty(c.retired) && return _CuTensorPlanEntry[]
        out = copy(c.retired)
        empty!(c.retired)
        return out
    end
    isempty(pending) && return nothing
    unpinned = _CuTensorPlanEntry[]
    pinned_ok = _CuTensorPlanEntry[]
    for e in pending
        if e.allow_free_pinned
            push!(pinned_ok, e)
        else
            push!(unpinned, e)
        end
    end
    unfreed = _CuTensorPlanEntry[]
    isempty(unpinned) || append!(unfreed, _free_cutensor_entries!(unpinned; allow_pinned = false))
    isempty(pinned_ok) || append!(unfreed, _free_cutensor_entries!(pinned_ok; allow_pinned = true))
    if !isempty(unfreed)
        lock(c.lock) do
            append!(c.retired, unfreed)
        end
    end
    return nothing
end

function _retire_or_free_cutensor_entry!(
        c::CuTensorPlanCache, entry::_CuTensorPlanEntry;
        allow_pinned::Bool = false, is_pinned::Bool = false, fresh_duplicate::Bool = false,
    )::Nothing
    if !allow_pinned && is_pinned
        return nothing
    end
    if !CUDA.functional() || _is_cut_capturing()
        lock(c.lock) do
            push!(c.retired, entry)
        end
        return nothing
    end
    unfreed = _free_cutensor_entries!(_CuTensorPlanEntry[entry]; allow_pinned, fresh_duplicate)
    if !isempty(unfreed)
        lock(c.lock) do
            append!(c.retired, unfreed)
        end
    end
    return nothing
end

function _set_cutensor_cache_cap!(c::CuTensorPlanCache, cap::Int)::Nothing
    cap >= 1 || throw(ArgumentError("cuTENSOR cache cap must be >= 1, got $cap"))
    capturing = CUDA.functional() && _is_cut_capturing()
    if !capturing
        _drain_retired_streams!()
        _drain_retired_cutensor_entries!(c)
    end
    victims = lock(c.lock) do
        c.max_entries = cap
        capturing ? _CuTensorPlanEntry[] : _evict_lru_locked!(c, cap, c.max_workspace_bytes)
    end
    capturing || _free_cutensor_entries!(victims)
    return nothing
end

function _set_cutensor_cache_bytes!(c::CuTensorPlanCache, max_bytes::Int)::Nothing
    max_bytes >= 0 || throw(ArgumentError("cuTENSOR cache max_workspace_bytes must be >= 0, got $max_bytes"))
    capturing = CUDA.functional() && _is_cut_capturing()
    if !capturing
        _drain_retired_streams!()
        _drain_retired_cutensor_entries!(c)
    end
    victims = lock(c.lock) do
        c.max_workspace_bytes = max_bytes
        if capturing
            _CuTensorPlanEntry[]
        else
            out = _evict_lru_locked!(c, c.max_entries, max_bytes)
            for (k, e) in collect(c.plans)
                if !_is_entry_pinned(e) && e.in_use == 0 && _cutensor_plan_required_bytes(e.plan) > max_bytes
                    delete!(c.plans, k)
                    e.evicted = true
                    c.workspace_bytes = max(0, c.workspace_bytes - e.workspace_bytes)
                    push!(out, e)
                    c.evictions += 1
                end
            end
            out
        end
    end
    if !capturing
        _free_cutensor_entries!(victims)
        _reclaim_shared_workspaces!(c, false; max_keep_bytes = max_bytes)
    end
    return nothing
end

function _set_cutensor_max_workspace_bytes!(max_bytes::Union{Nothing, Int})::Int
    if max_bytes === nothing
        _CUTENSOR_MAX_WORKSPACE_BYTES_OVERRIDE[] = -1
        target = _default_cutensor_max_workspace_bytes()
    else
        max_bytes >= 0 || throw(ArgumentError("cuTENSOR cache max_workspace_bytes must be >= 0, got $max_bytes"))
        _CUTENSOR_MAX_WORKSPACE_BYTES_OVERRIDE[] = max_bytes
        target = max_bytes
    end
    b = @lock _DEFAULT_CUTENSOR_LOCK _DEFAULT_CUTENSOR_BACKEND[]
    b !== nothing && _set_cutensor_cache_bytes!(b.cache, target)
    return target
end

function _acquire_cutensor_plan_entry!(creator::F, c::CuTensorPlanCache, key, ct = nothing) where {F}
    ctx = _cuda_ctx()
    st = _cut_stream(ct)
    stream_id = _gemm_stream_id(st)
    capturing = CUDA.is_capturing(st)
    hit_res = lock(c.lock) do
        hit = get(c.plans, key, nothing)
        if hit !== nothing
            if _cu_ctx_isvalid(hit.ctx) && hit.plan.handle != C_NULL
                hit.last_used = (c.tick += UInt64(1))
                hit.in_use += 1
                if capturing
                    hit.pinned_for_graph = true
                    hit.pinned_stream = WeakRef(st)
                elseif hit.pinned_stream !== nothing && !_is_stream_live(hit.pinned_stream)
                    hit.pinned_for_graph = false
                    hit.pinned_stream = nothing
                end
                c.hits += 1
                return (hit, hit.plan)
            end
            if !capturing
                delete!(c.plans, key)
                hit.evicted = true
                c.workspace_bytes = max(0, c.workspace_bytes - hit.workspace_bytes)
            end
        end
        return nothing
    end
    hit_res !== nothing && return hit_res
    capturing && throw(ErrorException(_CUTENSOR_CAP_MISS_MSG))
    _drain_retired_streams!()
    _drain_retired_cutensor_entries!(c)
    new_plan = _alloc_on_helper_stream(creator, ctx)
    new_ws_bytes = _cutensor_plan_workspace_bytes(new_plan)
    new_req_bytes = _cutensor_plan_required_bytes(new_plan)
    entry, plan, victims, is_dup = lock(c.lock) do
        existing = get(c.plans, key, nothing)
        if existing !== nothing && _cu_ctx_isvalid(existing.ctx) && existing.plan.handle != C_NULL
            existing.last_used = (c.tick += UInt64(1))
            existing.in_use += 1
            c.hits += 1
            discard = _CuTensorPlanEntry[
                _CuTensorPlanEntry(ctx, stream_id, new_plan, new_ws_bytes, UInt64(0), 0, true, false, false, nothing),
            ]
            return (existing, existing.plan, discard, true)
        end
        c.misses += 1
        cap = c.max_entries
        max_b = c.max_workspace_bytes
        if existing !== nothing
            delete!(c.plans, key)
            existing.evicted = true
            c.workspace_bytes = max(0, c.workspace_bytes - existing.workspace_bytes)
        end
        target_entries = cap > 0 ? max(0, cap - 1) : 0
        # If this single plan exceeds the entire byte budget (or max_entries == 0), return it
        # uncached without evicting live entries. Wrap in a temporary entry so `_release_cutensor_plan_entry!`
        # frees it deterministically after synchronizing the enqueue stream.
        if cap == 0 || (max_b >= 0 && (new_ws_bytes > max_b || new_req_bytes > max_b))
            tmp = _CuTensorPlanEntry(ctx, stream_id, new_plan, new_ws_bytes, UInt64(0), 1, true, false, false, nothing)
            return (tmp, new_plan, nothing, false)
        end
        target_bytes = max_b - new_ws_bytes
        ev = (length(c.plans) > target_entries || c.workspace_bytes > target_bytes) ?
            _evict_lru_locked!(c, target_entries, target_bytes) : nothing
        # Ensure `new_plan` fits; if pinned or in-use entries fill the budget, return it uncached.
        if length(c.plans) > target_entries || c.workspace_bytes > target_bytes
            tmp = _CuTensorPlanEntry(ctx, stream_id, new_plan, new_ws_bytes, UInt64(0), 1, true, false, false, nothing)
            return (tmp, new_plan, ev, false)
        end
        e = _CuTensorPlanEntry(
            ctx, stream_id, new_plan, new_ws_bytes, (c.tick += UInt64(1)), 1, false, false, false, nothing,
        )
        c.plans[key] = e
        c.workspace_bytes += new_ws_bytes
        return (e, new_plan, ev, false)
    end
    if victims !== nothing
        try
            _free_cutensor_entries!(victims; fresh_duplicate = is_dup)
        catch
            _release_cutensor_plan_entry!(c, entry)
            rethrow()
        end
    end
    return (entry, plan)
end

function _release_cutensor_plan_entry!(c::CuTensorPlanCache, entry::Union{Nothing, _CuTensorPlanEntry})::Nothing
    entry === nothing && return nothing
    should_free, allow_pinned, is_pinned = lock(c.lock) do
        entry.in_use = max(0, entry.in_use - 1)
        free_now = entry.evicted && entry.in_use == 0
        (free_now, entry.allow_free_pinned, free_now ? _is_entry_pinned(entry) : false)
    end
    should_free && _retire_or_free_cutensor_entry!(c, entry; allow_pinned, is_pinned)
    return nothing
end

function _acquire_shared_workspace!(
        c::CuTensorPlanCache, entry::_CuTensorPlanEntry, plan::_SharedCuTensorPlan, ct = nothing,
    )
    req = plan.required_bytes
    req == 0 && return (nothing, nothing, false)
    ctx = _cuda_ctx()
    st = _cut_stream(ct)
    capturing = CUDA.is_capturing(st)
    if entry.evicted
        capturing && throw(ErrorException(_CUTENSOR_CAP_MISS_MSG))
        ws = CuVector{UInt8, CUDA.DeviceMemory}(undef, req)
        return (ws, nothing, true)
    end
    wkey = (_gemm_ctx_id(ctx), _gemm_stream_id(st))
    fast = lock(c.lock) do
        w = get(c.shared_workspaces, wkey, nothing)
        if w !== nothing && _cu_ctx_isvalid(w.ctx) && !_cu_is_freed(w.buf) && sizeof(w.buf) >= req
            w.in_use += 1
            if capturing
                w.pinned_for_graph = true
                w.pinned_stream = WeakRef(st)
            elseif w.pinned_stream !== nothing && !_is_stream_live(w.pinned_stream)
                w.pinned_for_graph = false
                w.pinned_stream = nothing
            end
            return (w.buf, w)
        end
        return nothing
    end
    fast !== nothing && return (fast[1], fast[2], false)
    capturing && throw(ErrorException(_CUTENSOR_CAP_MISS_MSG))
    new_buf = _alloc_on_helper_stream(() -> CuVector{UInt8, CUDA.DeviceMemory}(undef, req), ctx)
    ws_buf, ws_entry, to_free, need_sync = lock(c.lock) do
        w = get(c.shared_workspaces, wkey, nothing)
        if w !== nothing && _cu_ctx_isvalid(w.ctx) && !_cu_is_freed(w.buf) && sizeof(w.buf) >= req
            w.in_use += 1
            return (w.buf, w, new_buf, false)
        elseif w === nothing || !_cu_ctx_isvalid(w.ctx) || _cu_is_freed(w.buf)
            w_new = _SharedCuTensorWorkspace(
                ctx, wkey[2], new_buf, 1, false, nothing, CuVector{UInt8, CUDA.DeviceMemory}[],
            )
            c.shared_workspaces[wkey] = w_new
            return (new_buf, w_new, nothing, false)
        else
            old_buf = w.buf
            w.buf = new_buf
            free_now = !_is_ws_pinned(w) && w.in_use == 0
            free_now || push!(w.retired_bufs, old_buf)
            w.in_use += 1
            return (new_buf, w, free_now ? old_buf : nothing, free_now)
        end
    end
    if to_free !== nothing
        need_sync && CUDA.synchronize(st)
        _safe_unsafe_free!(to_free)
    end
    return (ws_buf, ws_entry, false)
end

function _release_shared_workspace!(
        c::CuTensorPlanCache, ws_buf, ws_entry::Union{Nothing, _SharedCuTensorWorkspace},
        ws_temp::Bool, ct = nothing,
    )::Nothing
    if ws_temp
        if ws_buf !== nothing
            CUDA.synchronize(_cut_stream(ct))
            _safe_unsafe_free!(ws_buf)
        end
    elseif ws_entry !== nothing
        retired = lock(c.lock) do
            ws_entry.in_use = max(0, ws_entry.in_use - 1)
            if ws_entry.in_use == 0 && !isempty(ws_entry.retired_bufs) && !_is_ws_pinned(ws_entry) &&
                    !CUDA.is_capturing(_cut_stream(ct))
                bufs = copy(ws_entry.retired_bufs)
                empty!(ws_entry.retired_bufs)
                bufs
            else
                nothing
            end
        end
        if retired !== nothing && _cu_ctx_isvalid(ws_entry.ctx)
            st = _cut_stream(ct)
            synced = if _cuda_ctx() == ws_entry.ctx && _gemm_stream_id(st) == ws_entry.stream_id
                try
                    CUDA.synchronize(st)
                    true
                catch e
                    e isa CUDA.CuError || rethrow()
                    false
                end
            else
                _sync_context!(ws_entry.ctx)
            end
            if synced
                _with_valid_ctx(ws_entry.ctx) do
                    for rb in retired
                        _safe_unsafe_free!(rb)
                    end
                end
            else
                lock(c.lock) do
                    append!(ws_entry.retired_bufs, retired)
                end
            end
        end
    end
    return nothing
end

function _with_cutensor_exec(use::U, creator::F, c::CuTensorPlanCache, key, ct = nothing) where {U, F}
    entry, plan = _acquire_cutensor_plan_entry!(creator, c, key, ct)
    return try
        if plan isa _SharedCuTensorPlan
            ws_buf, ws_entry, ws_temp = _acquire_shared_workspace!(c, entry, plan, ct)
            try
                use(plan, ws_buf)
            finally
                _release_shared_workspace!(c, ws_buf, ws_entry, ws_temp, ct)
            end
        else
            use(plan, plan.workspace)
        end
    finally
        _release_cutensor_plan_entry!(c, entry)
    end
end

function _reclaim_shared_workspaces!(
        c::CuTensorPlanCache, include_pinned::Bool;
        max_keep_bytes::Int = -1,
    )::Nothing
    CUDA.functional() && _is_cut_capturing() && return nothing
    to_free = Tuple{CUDA.CuContext, UInt64, CuVector{UInt8, CUDA.DeviceMemory}}[]
    lock(c.lock) do
        for (k, w) in collect(c.shared_workspaces)
            if !_cu_ctx_isvalid(w.ctx)
                delete!(c.shared_workspaces, k)
                continue
            end
            pinned = _is_ws_pinned(w)
            can_touch = include_pinned || !pinned
            if can_touch && w.in_use == 0
                if !isempty(w.retired_bufs)
                    for rb in w.retired_bufs
                        push!(to_free, (w.ctx, w.stream_id, rb))
                    end
                    empty!(w.retired_bufs)
                end
                if max_keep_bytes < 0 || sizeof(w.buf) > max_keep_bytes
                    delete!(c.shared_workspaces, k)
                    push!(to_free, (w.ctx, w.stream_id, w.buf))
                end
            end
        end
    end
    isempty(to_free) && return nothing
    cur_ctx, cur_st = _cuda_ctx(), _cut_stream()
    cur_sid = _gemm_stream_id(cur_st)
    all_cur = !include_pinned && all(t -> t[1] == cur_ctx && t[2] == cur_sid, to_free)
    synced = CUDA.CuContext[]
    if all_cur
        CUDA.synchronize(cur_st)
        push!(synced, cur_ctx)
    else
        ctxs = CUDA.CuContext[]
        for (ctx, _, _) in to_free
            _cu_ctx_isvalid(ctx) && !any(x -> x == ctx, ctxs) && push!(ctxs, ctx)
        end
        for ctx in ctxs
            _sync_context!(ctx) && push!(synced, ctx)
        end
    end
    for (ctx, _, buf) in to_free
        if _cu_ctx_isvalid(ctx) && any(x -> x == ctx, synced)
            _with_valid_ctx(ctx) do
                _safe_unsafe_free!(buf)
            end
        end
    end
    return nothing
end

function _with_cutensor_plan(use::U, creator::F, c::CuTensorPlanCache, key, ct = nothing) where {U, F}
    entry, plan = _acquire_cutensor_plan_entry!(creator, c, key, ct)
    return try
        use(plan)
    finally
        _release_cutensor_plan_entry!(c, entry)
    end
end

function _unpin_cutensor_graph_stream!(sid::UInt64, stream::Union{Nothing, CUDA.CuStream} = nothing)::Nothing
    can_free = stream !== nothing && CUDA.functional() && CUDA.CUDACore.isvalid(stream) &&
        _cu_ctx_isvalid(stream.ctx) &&
        (_with_valid_ctx(stream.ctx) do
            try
                !CUDA.is_capturing(stream)
            catch e
                e isa CUDA.CuError || rethrow()
                false
            end
        end) === true
    for c in _live_cutensor_caches()
        to_free = CuVector{UInt8, CUDA.DeviceMemory}[]
        lock(c.lock) do
            for (_, e) in c.plans
                if (sid != UInt64(0) && e.stream_id == sid) ||
                        (stream !== nothing && e.pinned_stream !== nothing && e.pinned_stream.value === stream)
                    e.pinned_for_graph = false
                    e.pinned_stream = nothing
                end
            end
            for (k, w) in collect(c.shared_workspaces)
                if (sid != UInt64(0) && w.stream_id == sid) ||
                        (stream !== nothing && w.pinned_stream !== nothing && w.pinned_stream.value === stream)
                    w.pinned_for_graph = false
                    w.pinned_stream = nothing
                    if can_free && w.in_use == 0 && _cu_ctx_isvalid(w.ctx) && w.ctx == stream.ctx
                        append!(to_free, w.retired_bufs)
                        empty!(w.retired_bufs)
                        delete!(c.shared_workspaces, k)
                        push!(to_free, w.buf)
                    end
                end
            end
        end
        if !isempty(to_free) && _cu_ctx_isvalid(stream.ctx)
            synced = _with_valid_ctx(stream.ctx) do
                try
                    CUDA.synchronize(stream)
                    true
                catch e
                    e isa CUDA.CuError || rethrow()
                    false
                end
            end
            if synced === true
                _with_valid_ctx(stream.ctx) do
                    for buf in to_free
                        _safe_unsafe_free!(buf)
                    end
                end
            end
        end
    end
    return nothing
end

_unpin_mpskit_graph_stream!(::Nothing)::Nothing = nothing
function _unpin_mpskit_graph_stream!(stream_id::Unsigned)::Nothing
    sid = UInt64(stream_id)
    TensorKit._unpin_gpu_gemm_stream!(sid)
    _unpin_cutensor_graph_stream!(sid)
    _unpin_blockwise_stream!(sid)
    return nothing
end
function _unpin_mpskit_graph_stream!(stream::CUDA.CuStream)::Nothing
    sid = _gemm_stream_id(stream)
    TensorKit._unpin_gpu_gemm_stream!(sid, stream)
    _unpin_cutensor_graph_stream!(sid, stream)
    _unpin_blockwise_stream!(sid, stream)
    return nothing
end

function _reclaim_cutensor_cache!(c::CuTensorPlanCache, include_pinned::Bool)::Nothing
    has_work = lock(() -> !isempty(c.plans) || !isempty(c.retired) || !isempty(c.shared_workspaces), c.lock)
    has_work || return nothing
    CUDA.functional() && _is_cut_capturing() && return nothing
    _drain_retired_streams!()
    _drain_retired_cutensor_entries!(c)
    entries = lock(c.lock) do
        _prune_dead_cutensor_locked!(c)
        out = _CuTensorPlanEntry[]
        for (k, e) in collect(c.plans)
            if include_pinned
                delete!(c.plans, k)
                e.evicted = true
                e.allow_free_pinned = true
                c.workspace_bytes = max(0, c.workspace_bytes - e.workspace_bytes)
                # Active callers free it deterministically when `_release_cutensor_plan_entry!`
                # drops `in_use` to 0 (or retire it if capturing at release time).
                e.in_use == 0 && push!(out, e)
            elseif !_is_entry_pinned(e) && e.in_use == 0
                delete!(c.plans, k)
                e.evicted = true
                c.workspace_bytes = max(0, c.workspace_bytes - e.workspace_bytes)
                push!(out, e)
            end
        end
        out
    end
    _free_cutensor_entries!(entries; allow_pinned = include_pinned)
    _reclaim_shared_workspaces!(c, include_pinned)
    return nothing
end

function _reclaim_all_cutensor_caches!(include_pinned::Bool)::Nothing
    CUDA.functional() && _is_cut_capturing() && return nothing
    for c in _live_cutensor_caches()
        _reclaim_cutensor_cache!(c, include_pinned)
    end
    return nothing
end

"""
    CachedCuTENSORBackend(; max_entries = 512, max_workspace_bytes = 256 MiB) <: TensorOperations.AbstractBackend

`TensorOperations.AbstractBackend` providing grouped GEMM for symmetric `CuVector`-backed
`TensorMap`s (`U1Irrep`, `SU2Irrep`, ...) and a `(ctx, stream)`-scoped, alignment-keyed LRU
cache of `cuTENSOR.CuTensorPlan` objects (when `cuTENSOR` is loaded), bounded by both
`max_entries` and `max_workspace_bytes` (default `256 MiB`, overridable via
`ENV["MPSKIT_CUTENSOR_CACHE_BYTES"]`). Plans whose workspace exceeds `max_workspace_bytes` run
uncached and are destroyed after a stream synchronization on every call (and cannot be CUDA
graph-captured).
"""
struct CachedCuTENSORBackend <: TensorOperations.AbstractBackend
    cache::CuTensorPlanCache
end
CachedCuTENSORBackend(;
    max_entries::Int = 512,
    max_workspace_bytes::Int = _default_cutensor_max_workspace_bytes(),
) = CachedCuTENSORBackend(CuTensorPlanCache(max_entries, max_workspace_bytes))

function cache_stats(backend::CachedCuTENSORBackend)
    c = backend.cache
    return @lock c.lock begin
        shared_ws = 0
        for w in values(c.shared_workspaces)
            _cu_is_freed(w.buf) || (shared_ws += Int(sizeof(w.buf)))
            for rb in w.retired_bufs
                _cu_is_freed(rb) || (shared_ws += Int(sizeof(rb)))
            end
        end
        (;
            hits = c.hits,
            misses = c.misses,
            evictions = c.evictions,
            size = length(c.plans),
            workspace_bytes = c.workspace_bytes,
            shared_workspace_bytes = shared_ws,
            max_workspace_bytes = c.max_workspace_bytes,
        )
    end
end

function MPSKit.release!(backend::CachedCuTENSORBackend)
    _reclaim_cutensor_cache!(backend.cache, true)
    return backend
end

function Base.show(io::IO, backend::CachedCuTENSORBackend)
    st = cache_stats(backend)
    print(
        io, "CachedCuTENSORBackend(size=", st.size, "/", backend.cache.max_entries,
        ", workspace_bytes=", st.workspace_bytes, "/", st.max_workspace_bytes,
        ", hits=", st.hits, ", misses=", st.misses, ", evictions=", st.evictions, ")"
    )
    return nothing
end

const _DEFAULT_CUTENSOR_BACKEND = Ref{Union{Nothing, CachedCuTENSORBackend}}(nothing)
const _DEFAULT_CUTENSOR_LOCK = ReentrantLock()

function _cached_cutensor_backend(;
        max_entries::Int = 512,
        max_workspace_bytes::Int = _default_cutensor_max_workspace_bytes(),
        shared::Bool = true,
    )
    shared || return CachedCuTENSORBackend(; max_entries, max_workspace_bytes)
    return @lock _DEFAULT_CUTENSOR_LOCK begin
        b = _DEFAULT_CUTENSOR_BACKEND[]
        if isnothing(b)
            b = CachedCuTENSORBackend(; max_entries, max_workspace_bytes)
            _DEFAULT_CUTENSOR_BACKEND[] = b
        end
        b
    end
end

@inline _make_cut_desc(ct, sz, st, ::Type{T}, align::UInt32) where {T} =
    ct.CuTensorDescriptor(collect(Int64, sz), collect(Int64, st), T, align)

function _finalize_cut_plan(ct, desc)
    pref = Ref{ct.cutensorPlanPreference_t}()
    ct.cutensorCreatePlanPreference(ct.handle(), pref, ct.ALGO_DEFAULT, ct.JIT_MODE_NONE)
    plan = ct.CuTensorPlan(desc[], pref[]; workspacePref = ct.WORKSPACE_DEFAULT)
    ct.cutensorDestroyOperationDescriptor(desc[])
    ct.cutensorDestroyPlanPreference(pref[])
    return plan
end

function _finalize_cut_plan_shared(ct, desc)
    pref = Ref{ct.cutensorPlanPreference_t}()
    ct.cutensorCreatePlanPreference(ct.handle(), pref, ct.ALGO_DEFAULT, ct.JIT_MODE_NONE)
    try
        if isdefined(ct, :cutensorEstimateWorkspaceSize) &&
                isdefined(ct, :cutensorOperationDescriptorGetAttribute) &&
                isdefined(ct, :CUTENSOR_OPERATION_DESCRIPTOR_SCALAR_TYPE) &&
                isdefined(ct, :cutensorCreatePlan) &&
                isdefined(ct, :cutensorPlanGetAttribute) &&
                isdefined(ct, :CUTENSOR_PLAN_REQUIRED_WORKSPACE) &&
                isdefined(ct, :cutensorDestroyPlan)
            ws_est = Ref{UInt64}()
            ct.cutensorEstimateWorkspaceSize(ct.handle(), desc[], pref[], ct.WORKSPACE_DEFAULT, ws_est)
            req_st = isdefined(ct, :cutensorDataType_t) ? Ref{ct.cutensorDataType_t}() : Ref{CUDA.cudaDataType}()
            ct.cutensorOperationDescriptorGetAttribute(
                ct.handle(), desc[], ct.CUTENSOR_OPERATION_DESCRIPTOR_SCALAR_TYPE, req_st, sizeof(req_st),
            )
            plan_ref = Ref{ct.cutensorPlan_t}()
            ct.cutensorCreatePlan(ct.handle(), plan_ref, desc[], pref[], ws_est[])
            actual_ws = Ref{UInt64}()
            ct.cutensorPlanGetAttribute(
                ct.handle(), plan_ref[], ct.CUTENSOR_PLAN_REQUIRED_WORKSPACE, actual_ws, sizeof(actual_ws),
            )
            p = _SharedCuTensorPlan(
                CUDA.context(), plan_ref[], Int(actual_ws[]), Type(req_st[]), ct.cutensorDestroyPlan,
            )
            finalizer(_destroy_shared_cutensor_plan!, p)
            return p
        end
        return ct.CuTensorPlan(desc[], pref[]; workspacePref = ct.WORKSPACE_DEFAULT)
    finally
        ct.cutensorDestroyOperationDescriptor(desc[])
        ct.cutensorDestroyPlanPreference(pref[])
    end
end

function _build_contract_plan(ct, szA, stA, TA, Ainds, opA, alA, szB, stB, TB, Binds, opB, alB, szC, stC, TC, Cinds, alC)
    descA, descB, descC = _make_cut_desc(ct, szA, stA, TA, alA), _make_cut_desc(ct, szB, stB, TB, alB), _make_cut_desc(ct, szC, stC, TC, alC)
    ctype = ct.contraction_compute_types[(TA, TB, TC)]
    desc = Ref{ct.cutensorOperationDescriptor_t}()
    ct.cutensorCreateContraction(ct.handle(), desc, descA, collect(Cint, Ainds), opA, descB, collect(Cint, Binds), opB, descC, collect(Cint, Cinds), ct.OP_IDENTITY, descC, collect(Cint, Cinds), ctype)
    return _finalize_cut_plan_shared(ct, desc)
end

function _build_permute_plan(ct, szA, stA, TA, Ainds, opA, alA, szC, stC, TC, Cinds, alC)
    descA, descC = _make_cut_desc(ct, szA, stA, TA, alA), _make_cut_desc(ct, szC, stC, TC, alC)
    desc = Ref{ct.cutensorOperationDescriptor_t}()
    ct.cutensorCreatePermutation(ct.handle(), desc, descA, collect(Cint, Ainds), opA, descC, collect(Cint, Cinds), ct.permutation_compute_types[(TA, TC)])
    return _finalize_cut_plan(ct, desc)
end

function _build_binary_plan(ct, szA, stA, TA, Ainds, opA, alA, szC, stC, TC, Cinds, alC)
    descA, descC, modeC = _make_cut_desc(ct, szA, stA, TA, alA), _make_cut_desc(ct, szC, stC, TC, alC), collect(Cint, Cinds)
    desc = Ref{ct.cutensorOperationDescriptor_t}()
    ct.cutensorCreateElementwiseBinary(ct.handle(), desc, descA, collect(Cint, Ainds), opA, descC, modeC, ct.OP_IDENTITY, descC, modeC, ct.OP_ADD, ct.elementwise_binary_compute_types[(TA, TC)])
    return _finalize_cut_plan(ct, desc)
end

function _build_trace_plan(ct, szA, stA, TA, Ainds, q, opA, alA, szC, stC, TC, Cinds, alC)
    q2, stA_v = q[2], collect(Int64, stA)
    for (i, j) in zip(q[1], q2); stA_v[i] += stA_v[j]; end
    keep = [i for i in 1:length(szA) if !(i in q2)]
    descA = _make_cut_desc(ct, Int64[szA[i] for i in keep], Int64[stA_v[i] for i in keep], TA, alA)
    descC, modeC = _make_cut_desc(ct, szC, stC, TC, alC), collect(Cint, Cinds)
    desc = Ref{ct.cutensorOperationDescriptor_t}()
    ct.cutensorCreateReduction(ct.handle(), desc, descA, Cint[Ainds[i] for i in keep], opA, descC, modeC, ct.OP_IDENTITY, descC, modeC, ct.OP_ADD, ct.reduction_compute_types[(TA, TC)])
    return _finalize_cut_plan_shared(ct, desc)
end
