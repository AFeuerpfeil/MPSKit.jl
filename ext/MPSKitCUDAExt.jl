module MPSKitCUDAExt

using MPSKit
using CUDA
using TensorOperations
using TensorKit
using LinearAlgebra
using VectorInterface

if MPSKit.Defaults.buffering
    function MPSKit.default_allocator(
            ::Type{<:CuArray{<:Any, 1, M}}, ::MPSKit.SerialScheduler
        ) where {M}
        return TensorOperations.CUDABufferAllocator(; memory = M)
    end
end

# CUDA Graph replay operator
# --------------------------
_memory_type(::CuArray{<:Any, <:Any, M}) where {M} = M

const _CAPTURE_USES_MODE = :mode in Base.kwarg_decl(first(methods(CUDA.capture, Tuple{Function})))

function _cuda_capture(f::Function, cap_stream::CUDA.CuStream, mode)
    return if _CAPTURE_USES_MODE
        CUDA.capture(f; stream = cap_stream, mode, throw_error = false)
    else
        CUDA.stream!(cap_stream) do
            CUDA.capture(f; flags = mode, throw_error = false)
        end
    end
end

include("mpskit_cutensor_cache.jl")
include("mpskit_krylov_vec.jl")

const _GRAPH_ALLOC_POOL_MAX = 4
const _GRAPH_ALLOC_POOL = Dict{Tuple{UInt, UInt, DataType}, Vector{Tuple{Any, Any}}}()
const _GRAPH_ALLOC_LOCK = ReentrantLock()

function _checkout_graph_allocators(ctx_id::UInt, stream_id::UInt, ::Type{M}) where {M}
    key = (ctx_id, stream_id, M)
    pair = @lock _GRAPH_ALLOC_LOCK begin
        stack = get(_GRAPH_ALLOC_POOL, key, nothing)
        (!isnothing(stack) && !isempty(stack)) ? pop!(stack) : nothing
    end
    if isnothing(pair)
        return (
            TensorOperations.CUDABufferAllocator(; memory = M),
            TensorOperations.CUDABufferAllocator(; memory = M),
        )
    end
    ws_alloc, out_alloc = pair
    empty!(ws_alloc)
    empty!(out_alloc)
    return ws_alloc, out_alloc
end

function _checkin_graph_allocators!(
        ctx_id::UInt, stream_id::UInt, ::Type{M}, ws_alloc, out_alloc
    ) where {M}
    if _cuda_ctx_id() != ctx_id || _cuda_stream_id() != stream_id
        for alloc in (ws_alloc, out_alloc)
            !isnothing(alloc) && !isempty(alloc.buffer) && CUDA.unsafe_free!(alloc.buffer)
        end
        return nothing
    end
    !isnothing(ws_alloc) && empty!(ws_alloc)
    !isnothing(out_alloc) && empty!(out_alloc)
    if !isnothing(ws_alloc) && !isnothing(out_alloc)
        key = (ctx_id, stream_id, M)
        stored = @lock _GRAPH_ALLOC_LOCK begin
            stack = get!(_GRAPH_ALLOC_POOL, key) do
                Tuple{Any, Any}[]
            end
            if length(stack) < _GRAPH_ALLOC_POOL_MAX
                push!(stack, (ws_alloc, out_alloc))
                true
            else
                false
            end
        end
        stored && return nothing
    end
    for alloc in (ws_alloc, out_alloc)
        !isnothing(alloc) && !isempty(alloc.buffer) && CUDA.unsafe_free!(alloc.buffer)
    end
    return nothing
end

"""
    GraphCapturedOperator(op, x_template; mode = CUDA.STREAM_CAPTURE_MODE_RELAXED)

Wrap a GPU linear operator `op` with a captured `CUDA.CuGraphExec` backed by fixed input/output
buffers (`x_buf`, `y_buf`) and dedicated `CUDABufferAllocator` scratch (`ws_alloc`, `out_alloc`)
isolated from any Krylov basis allocator.

`mode` defaults to `CUDA.STREAM_CAPTURE_MODE_RELAXED` because `cuBLAS` on CUDA.jl 6.4.x /
CUDA 13.x invalidates capture in `GLOBAL`/`THREAD_LOCAL` modes (matching CUDA.jl 6.5's default).
Construction runs warmup pass(es) outside capture to initialize library handles, kernels, plan
caches, persistent scalar refs, and buffer sizes, then captures a single pass into a CUDA graph.
If capture fails or returns `nothing`, `active[]` is set to `false` and calls transparently fall
back to `op(x)`.
"""
mutable struct GraphCapturedOperator{O, X, Y, A, S} <: MPSKit.DerivativeOperator
    op::O
    x_buf::Union{Nothing, X}
    y_buf::Union{Nothing, Y}
    ws_alloc::Union{Nothing, A}
    out_alloc::Union{Nothing, A}
    plan_backend::Union{Nothing, CachedCuTENSORBackend}
    graph_exec::Union{Nothing, CUDA.CuGraphExec}
    stream::Union{Nothing, S}
    active::Base.RefValue{Bool}
    ctx_id::UInt
    stream_id::UInt
    mem_type::DataType
end

function _graph_has_alloc_nodes(graph::CUDA.CuGraph)
    cc = CUDA.CUDACore
    count = Ref{Csize_t}(0)
    cc.cuGraphGetNodes(graph, C_NULL, count)
    n = Int(count[])
    n == 0 && return false
    handles = Vector{cc.CUgraphNode}(undef, n)
    cc.cuGraphGetNodes(graph, handles, count)
    n_actual = min(n, Int(count[]))
    ntype = Ref{cc.CUgraphNodeType}()
    for i in 1:n_actual
        cc.cuGraphNodeGetType(handles[i], ntype)
        t = ntype[]
        if t == cc.CU_GRAPH_NODE_TYPE_MEM_ALLOC || t == cc.CU_GRAPH_NODE_TYPE_MEM_FREE
            return true
        end
    end
    return false
end

function GraphCapturedOperator(
        op, x_template::TensorMap;
        mode = CUDA.STREAM_CAPTURE_MODE_RELAXED,
    )
    data = x_template.data
    data isa CuArray || throw(ArgumentError("GraphCapturedOperator requires a CuArray-backed TensorMap"))
    M = _memory_type(data)
    ctx_id = _cuda_ctx_id()
    stream_id = _cuda_stream_id()
    x_buf = similar(x_template)
    copy!(x_buf, x_template)
    ws_alloc, out_alloc = _checkout_graph_allocators(ctx_id, stream_id, M)
    # Dedicated plan cache owned by this operator so its CuTensorPlan workspaces are never
    # evicted while `graph_exec` is active and are freed cleanly only after `finalize(graph_exec)`.
    # Only allocate a dedicated plan cache when at least one leaf upgrades; custom backends
    # (e.g. QSGpuMPSBackend) are preserved intact while rebinding allocator to `ws_alloc`.
    plan_backend = !isnothing(_cutensor_ext()) && _needs_plan_backend(op) ?
        CachedCuTENSORBackend() : nothing
    op_ws = _with_backend_and_allocator(op, plan_backend, ws_alloc)
    cap_stream = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
    # Ensure any pending writes to `op` environments or `x_template` complete before warmup on `cap_stream`.
    CUDA.synchronize(CUDA.stream())

    y_buf = nothing
    graph_exec = nothing
    active = Ref(false)
    try
        # Warmup outside capture: initialize handles, kernels, plan caches, and pre-size dedicated buffers.
        CUDA.stream!(cap_stream) do
            for _ in 1:3
                empty!(ws_alloc)
                empty!(out_alloc)
                y_warm = MPSKit.apply_into_scratch(op_ws, x_buf, out_alloc)
                CUDA.synchronize(cap_stream)
                need_resize = false
                if ws_alloc.max_offset > length(ws_alloc)
                    empty!(ws_alloc)
                    resize!(ws_alloc, ws_alloc.max_offset)
                    need_resize = true
                end
                if out_alloc.max_offset > length(out_alloc)
                    empty!(out_alloc)
                    resize!(out_alloc, out_alloc.max_offset)
                    need_resize = true
                end
                y_buf = y_warm
                need_resize || break
            end
        end

        y_cap = Ref{Any}(nothing)
        graph = _cuda_capture(cap_stream, mode) do
            empty!(ws_alloc)
            empty!(out_alloc)
            y_cap[] = MPSKit.apply_into_scratch(op_ws, x_buf, out_alloc)
        end
        if isnothing(graph)
            @debug "GraphCapturedOperator: CUDA.capture returned nothing; falling back to uncaptured operator" op = typeof(op)
        elseif _graph_has_alloc_nodes(graph)
            @debug "GraphCapturedOperator: rejecting graph with MEM_ALLOC/MEM_FREE nodes; falling back to uncaptured execution" op = typeof(op)
            y_cap[] = nothing
            finalize(graph)
            CUDA.synchronize(cap_stream)
            empty!(ws_alloc)
            empty!(out_alloc)
            active[] = false
        else
            exec = CUDA.instantiate(graph)
            if isdefined(CUDA, :upload)
                CUDA.upload(exec, cap_stream)
                CUDA.synchronize(cap_stream)
            end
            graph_exec = exec
            isnothing(y_cap[]) || (y_buf = y_cap[])
            empty!(ws_alloc)
            empty!(out_alloc)
            active[] = true
        end
    catch err
        err isa InterruptException && rethrow()
        @debug "GraphCapturedOperator: capture failed; falling back to uncaptured operator" op = typeof(op) exception = (err, catch_backtrace())
        graph_exec = nothing
        active[] = false
    end

    Y = isnothing(y_buf) ? Any : typeof(y_buf)
    g = GraphCapturedOperator{
        typeof(op), typeof(x_buf), Y, typeof(ws_alloc), typeof(cap_stream),
    }(
        op, x_buf, y_buf, ws_alloc, out_alloc, plan_backend, graph_exec, cap_stream, active,
        ctx_id, stream_id, M,
    )
    active[] || MPSKit.release!(g)
    return g
end

@inline function _can_replay_input(g::GraphCapturedOperator, x)
    return g.active[] && !isnothing(g.graph_exec) &&
        !isnothing(g.x_buf) && !isnothing(g.y_buf) &&
        x isa TensorMap &&
        space(x) == space(g.x_buf) &&
        scalartype(x) === scalartype(g.x_buf) &&
        TensorKit.storagetype(x) === TensorKit.storagetype(g.x_buf)
end

@inline function _replay!(g::GraphCapturedOperator, x)
    x.data === g.x_buf.data || copy!(g.x_buf, x)
    CUDA.launch(g.graph_exec, CUDA.stream())
    return g.y_buf
end

function (g::GraphCapturedOperator)(x)
    if _can_replay_input(g, x)
        return copy(_replay!(g, x))
    end
    return g.op(x)
end
function (g::GraphCapturedOperator)(x, t::Number)
    g.op isa Base.Fix2 && return g.op.x == t ? g(x) : g.op.f(x, t)
    g.op isa MPSKit.DerivativeOperator && return g(x)
    return g.op(x, t)
end

function MPSKit.apply_into_scratch(g::GraphCapturedOperator, x, out::MPSKit.BufferAllocator)
    if _can_replay_input(g, x)
        y_src = _replay!(g, x)
        y = TensorOperations.tensoralloc(typeof(y_src), space(y_src), Val(true), out)
        return y.data === y_src.data ? y : copy!(y, y_src)
    end
    return MPSKit.apply_into_scratch(g.op, x, out)
end

function LinearAlgebra.mul!(y::TensorMap, g::GraphCapturedOperator, x::TensorMap)
    if _can_replay_input(g, x) &&
            space(y) == space(g.y_buf) &&
            scalartype(y) === scalartype(g.y_buf) &&
            TensorKit.storagetype(y) === TensorKit.storagetype(g.y_buf)
        y_src = _replay!(g, x)
        return y.data === y_src.data ? y : copy!(y, y_src)
    end
    return copy!(y, g.op(x))
end

_inner_op(op::Base.Fix2) = _inner_op(op.f)
_inner_op(op::MPSKit.MultipliedOperator) = _inner_op(op.op)
_inner_op(op) = op

TensorKit.domain(g::GraphCapturedOperator) = TensorKit.domain(_inner_op(g.op))
TensorKit.codomain(g::GraphCapturedOperator) = TensorKit.codomain(_inner_op(g.op))
VectorInterface.scalartype(g::GraphCapturedOperator) = VectorInterface.scalartype(_inner_op(g.op))

function MPSKit.release!(g::GraphCapturedOperator)
    g.active[] = false
    exec = g.graph_exec
    g.graph_exec = nothing
    isnothing(exec) || finalize(exec)
    isnothing(g.plan_backend) || MPSKit.release!(g.plan_backend)
    g.plan_backend = nothing

    y_in_out = !isnothing(g.y_buf) && !isnothing(g.out_alloc) &&
        MPSKit.in_scratch(g.y_buf, g.out_alloc)
    if !isnothing(g.y_buf) && !y_in_out && !isempty(g.y_buf.data)
        CUDA.unsafe_free!(g.y_buf.data)
    end
    if !isnothing(g.x_buf) && !isempty(g.x_buf.data)
        CUDA.unsafe_free!(g.x_buf.data)
    end
    for alloc in (g.ws_alloc, g.out_alloc)
        !isnothing(alloc) && empty!(alloc)
    end
    isnothing(g.stream) || CUDA.synchronize(g.stream)
    _checkin_graph_allocators!(g.ctx_id, g.stream_id, g.mem_type, g.ws_alloc, g.out_alloc)
    g.x_buf = nothing
    g.y_buf = nothing
    g.ws_alloc = nothing
    g.out_alloc = nothing
    g.stream = nothing
    return g
end

function Base.show(io::IO, g::GraphCapturedOperator)
    status = g.active[] ? "active" : "inactive"
    print(io, "GraphCapturedOperator(", status, ", op=", typeof(g.op))
    isnothing(g.x_buf) || print(io, ", space=", space(g.x_buf))
    print(io, ")")
    return nothing
end

MPSKit._is_graph_captured(::GraphCapturedOperator) = true

function MPSKit.graph_captured_operator(
        op, x_template::TensorMap;
        mode = CUDA.STREAM_CAPTURE_MODE_RELAXED,
    )
    x_template.data isa CuArray || return op
    if op isa MPSKit.ScratchOutputOperator
        op′ = MPSKit.graph_captured_operator(op.op, x_template; mode)
        op′ === op.op && return op
        return MPSKit.ScratchOutputOperator(op′, op.allocator, op.remaining)
    end
    # Scalar multiply on `MultipliedOperator` (and unbound/bound `TimedOperator`) allocates
    # outside `apply_into_scratch`; keep `CachedCuTENSORBackend` instead of graph-capturing it.
    (op isa MPSKit.MultipliedOperator || op isa Base.Fix2{<:MPSKit.MultipliedOperator}) && return op
    op isa GraphCapturedOperator && return op
    return GraphCapturedOperator(op, x_template; mode)
end

end
