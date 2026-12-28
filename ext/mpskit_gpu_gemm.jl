# -----------------------------------------------------------------------------
# Grouped GEMM (`_gpu_mul!` delegation & `_gpu_mul_front!`) for CuVector TensorMaps
# -----------------------------------------------------------------------------

function _get_mul_plan(
        WA, WB, WC, transA::Bool, transB::Bool, ::Type{T}, ctx::CUDA.CuContext,
    )::_GemmPlan where {T}
    return _get_dense_mul_plan(
        TensorKit.blockstructure(WA), TensorKit.blockstructure(WB), TensorKit.blockstructure(WC),
        transA, transB, T, ctx,
    )
end

@inline function _is_gemm_front_2to1(sz::NTuple{3, Int}, str::NTuple{3, Int})::Bool
    return (sz[1] == 1 || str[1] == 1) && (sz[2] == 1 || str[2] == sz[1]) &&
        (sz[3] == 1 || str[3] >= sz[1] * sz[2])
end

@inline function _push_zero_front!(descs::Vector{GemmBlockDesc}, offC0::Int64, d1C::Int, d2::Int, d3::Int, s3C::Int)
    if d3 == 1 || s3C == d1C * d2
        push!(descs, GemmBlockDesc(0, 0, offC0, Int32(d1C), Int32(d2 * d3), Int32(0), Int32(1), Int32(1), Int32(max(1, d1C))))
    else
        for j in 0:(d2 - 1)
            push!(descs, GemmBlockDesc(0, 0, offC0 + Int64(j * d1C), Int32(d1C), Int32(d3), Int32(0), Int32(1), Int32(1), Int32(s3C)))
        end
    end
    return nothing
end

struct _FrontGemmPlan{P <: TensorKit.AbstractGemmPlan}
    plan::P
    supported::Bool
end

@inline function Base.getproperty(p::_FrontGemmPlan, name::Symbol)
    if name === :plan || name === :supported
        return getfield(p, name)
    end
    return getproperty(getfield(p, :plan), name)
end

@inline _in_flight_count(p::_FrontGemmPlan)::Int = _in_flight_count(getfield(p, :plan))
@inline _release_gemm_plan!(p::_FrontGemmPlan) = _release_gemm_plan!(getfield(p, :plan))
@inline _free_gemm_plan!(p::_FrontGemmPlan) = _free_gemm_plan!(getfield(p, :plan))
@inline _execute_gemm_plan!(p::_FrontGemmPlan, dataC, dataA, dataB, α, β, transA::Bool, transB::Bool) =
    _execute_gemm_plan!(getfield(p, :plan), dataC, dataA, dataB, α, β, transA, transB)

function _get_mul_front_plan(
        WA, WB, WC, transA::Bool, ::Type{T}, ctx::CUDA.CuContext;
        lease::Bool = false,
    )::_FrontGemmPlan where {T}
    cid = _gemm_ctx_id(ctx)
    key = (:front, WA, WB, WC, transA, T, cid)
    unsup_key = (:front_unsup, WA, WB, WC, transA, T, cid)
    st = CUDA.stream()
    capturing = _is_gemm_capturing()
    sid = _gemm_stream_id(st)
    hit = _lookup_gemm_plan(key, st, capturing, sid; lease)
    hit !== nothing && return _FrontGemmPlan(hit, true)
    hit_unsup = _lookup_gemm_plan(unsup_key, st, capturing, sid; lease)
    hit_unsup !== nothing && return _FrontGemmPlan(hit_unsup, false)
    capturing && throw(
        ErrorException("MPSKit: GEMM mul_front plan cache miss during CUDA stream capture (warm up outside capture first)")
    )
    bsA, sbsB, sbsC = TensorKit.blockstructure(WA), TensorKit.subblockstructure(WB), TensorKit.subblockstructure(WC)
    descs = GemmBlockDesc[]
    supported = true
    for ((f1, f2), (szC, strC, offC0)) in pairs(sbsC)
        (length(szC) == 3 && length(strC) == 3) || (supported = false; break)
        d1C, d2, d3 = szC[1], szC[2], szC[3]
        (d1C == 0 || d2 == 0 || d3 == 0) && continue
        s3C = strC[3]
        _is_gemm_front_2to1(szC, strC) || (supported = false; break)
        u = first(f1.uncoupled)
        if !(haskey(bsA, u) && haskey(sbsB, (f1, f2)))
            _push_zero_front!(descs, Int64(offC0), d1C, d2, d3, s3C); continue
        end
        (mAp, nAp), rA = bsA[u]
        kA = transA ? mAp : nAp
        if kA == 0
            _push_zero_front!(descs, Int64(offC0), d1C, d2, d3, s3C); continue
        end
        szB, strB, offB0 = sbsB[(f1, f2)]
        (length(szB) == 3 && length(strB) == 3) || (supported = false; break)
        d1B, s3B = szB[1], strB[3]
        _is_gemm_front_2to1(szB, strB) || (supported = false; break)
        ((transA ? nAp : mAp) == d1C && d1B == kA && szB[2] == d2 && szB[3] == d3) || (supported = false; break)
        offA0, lda = Int64(first(rA) - 1), Int32(max(1, mAp))
        if d3 == 1 || (s3C == d1C * d2 && s3B == d1B * d2)
            push!(descs, GemmBlockDesc(offA0, Int64(offB0), Int64(offC0), Int32(d1C), Int32(d2 * d3), Int32(kA), lda, Int32(max(1, d1B)), Int32(max(1, d1C))))
        else
            for j in 0:(d2 - 1)
                push!(descs, GemmBlockDesc(offA0, Int64(offB0) + Int64(j * d1B), Int64(offC0) + Int64(j * d1C), Int32(d1C), Int32(d3), Int32(kA), lda, Int32(s3B), Int32(s3C)))
            end
        end
    end
    plan = _build_gemm_plan(supported ? descs : GemmBlockDesc[], ctx)
    supported && T <: _GEMM_SUPPORTED_T && _ensure_gemm_scalars_seeded!(ctx, T)
    _drain_retired_streams!()
    cached = _cache_gemm_plan!(supported ? key : unsup_key, plan; lease)
    return _FrontGemmPlan(cached, supported)
end

function _gpu_mul!(
        tC::_CuGemmTensor, tA::_CuGemmTensor, tB::_CuGemmTensor,
        α::Number = true, β::Number = false,
    )
    TensorKit.compose(space(tA), space(tB)) == space(tC) ||
        throw(TensorKit.SpaceMismatch(lazy"$(space(tC)) ≠ $(space(tA)) * $(space(tB))"))
    T = TensorKit.scalartype(tC)
    if !(T <: _GEMM_SUPPORTED_T && TensorKit.scalartype(tA) === T && TensorKit.scalartype(tB) === T)
        return LinearAlgebra.mul!(tC, tA, tB, MPSKit._blasscalar(α), MPSKit._blasscalar(β))
    end
    if tC isa _CuAdjDenseTensor
        _gpu_mul!(parent(tC), adjoint(tB), adjoint(tA), conj(MPSKit._blasscalar(α)), conj(MPSKit._blasscalar(β)))
        return tC
    end
    transA = tA isa _CuAdjDenseTensor
    transB = tB isa _CuAdjDenseTensor
    WA = transA ? space(parent(tA)) : space(tA)
    WB = transB ? space(parent(tB)) : space(tB)
    TensorKit._dense_block_mul!(
        _cu_data(tC), TensorKit.blockstructure(space(tC)),
        _cu_data(tA), TensorKit.blockstructure(WA), transA,
        _cu_data(tB), TensorKit.blockstructure(WB), transB,
        _gemm_scalar(T, α), _gemm_scalar(T, β),
    )
    return tC
end

function _mul_front_or_fallback!(
        tC::_CuDenseTensor, tA::_CuGemmTensor, tB::_CuDenseTensor,
        α::Number, β::Number, backend::TensorOperations.AbstractBackend, allocator;
        throw_on_alias::Bool = false,
    )
    (
        TensorKit.numin(tC) == TensorKit.numin(tB) && TensorKit.numout(tC) == TensorKit.numout(tB) &&
            TensorKit.numin(tA) == TensorKit.numout(tA) == 1 &&
            domain(tA)[1] == codomain(tB)[1] && codomain(tA)[1] == codomain(tC)[1] &&
            domain(tB) == domain(tC) &&
            (TensorKit.numout(tB) < 2 || codomain(tB)[2] == codomain(tC)[2])
    ) || throw(TensorKit.SpaceMismatch())
    dataC, dataA, dataB = _cu_data(tC), _cu_data(tA), _cu_data(tB)
    aliased = _cu_buffers_overlap(dataC, dataA) || _cu_buffers_overlap(dataC, dataB)
    if aliased && throw_on_alias
        throw(ArgumentError("_gpu_mul_front! does not support aliased output and input buffers"))
    end
    TensorKit.numout(tB) == 1 && !aliased && return _gpu_mul!(tC, tA, tB, α, β)
    T = TensorKit.scalartype(tC)
    can_grouped = !aliased && TensorKit.numout(tB) == 2 && TensorKit.numin(tB) == 1 &&
        T <: _GEMM_SUPPORTED_T && TensorKit.scalartype(tA) === T && TensorKit.scalartype(tB) === T
    if can_grouped
        did = _gemm_device_id(dataC)
        (did == _gemm_device_id(dataA) && did == _gemm_device_id(dataB)) ||
            throw(ArgumentError("_gpu_mul_front! inputs must reside on the same GPU device"))
        transA = tA isa _CuAdjDenseTensor
        WA = transA ? space(parent(tA)) : space(tA)
        supported = _with_gemm_dev(did) do
            plan = _get_mul_front_plan(WA, space(tB), space(tC), transA, T, _cuda_ctx(); lease = true)
            try
                plan.supported || return false
                _execute_gemm_plan!(plan, dataC, dataA, dataB, _gemm_scalar(T, α), _gemm_scalar(T, β), transA, false)
                return true
            finally
                _release_gemm_plan!(plan)
            end
        end
        supported && return tC
    end
    return invoke(
        MPSKit.mul_front!,
        Tuple{
            TensorKit.AbstractTensorMap, TensorKit.AbstractTensorMap, TensorKit.AbstractTensorMap,
            Number, Number, TensorOperations.AbstractBackend, Any,
        },
        tC, tA, tB, α, β, backend, allocator,
    )
end

_gpu_mul_front!(tC::_CuDenseTensor, tA::_CuGemmTensor, tB::_CuDenseTensor, α::Number = true, β::Number = false) =
    _mul_front_or_fallback!(tC, tA, tB, α, β, TensorOperations.DefaultBackend(), MPSKit.DefaultAllocator(); throw_on_alias = true)

MPSKit.mul_front!(tC::_CuDenseTensor, tA::_CuGemmTensor, tB::_CuDenseTensor, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator = TensorOperations.DefaultAllocator()) =
    _mul_front_or_fallback!(tC, tA, tB, α, β, backend, allocator)

function _promote_cu_gemm_operand(t::_CuGemmTensor, ::Type{T}, allocator) where {T <: _GEMM_SUPPORTED_T}
    is_adj = t isa _CuAdjDenseTensor
    p = is_adj ? parent(t) : t
    data = p.data
    len = length(data)
    M = _memory_type(data)
    dst_arr, from_buf = _alloc_cu_temp(T, (len,), M, allocator)
    try
        len > 0 && _launch_copy_convert!(dst_arr, data, len)
        tp = TensorMap{T}(dst_arr, space(p))
        return (is_adj ? adjoint(tp) : tp), dst_arr, from_buf
    catch
        _free_cu_temp(dst_arr, from_buf, allocator)
        rethrow()
    end
end

@noinline function _gpu_mul_promote!(
        tC::_CuGemmTensor, tA::_CuGemmTensor, tB::_CuGemmTensor,
        α, β, allocator,
    )
    T = TensorKit.scalartype(tC)
    cp = TensorOperations.allocator_checkpoint!(allocator)
    return try
        tA′, bufA, fromA = TensorKit.scalartype(tA) === T ? (tA, nothing, false) : _promote_cu_gemm_operand(tA, T, allocator)
        try
            tB′, bufB, fromB = TensorKit.scalartype(tB) === T ? (tB, nothing, false) : _promote_cu_gemm_operand(tB, T, allocator)
            try
                _gpu_mul!(tC, tA′, tB′, α, β)
            finally
                bufB !== nothing && _free_cu_temp(bufB, fromB, allocator)
            end
        finally
            bufA !== nothing && _free_cu_temp(bufA, fromA, allocator)
        end
    finally
        TensorOperations.allocator_reset!(allocator, cp)
    end
end

function MPSKit._block_mul!(
        tC::_CuGemmTensor, tA::_CuGemmTensor, tB::_CuGemmTensor,
        α, β, ::CachedCuTENSORBackend, allocator = TensorOperations.DefaultAllocator(),
    )
    T = TensorKit.scalartype(tC)
    if T <: _GEMM_SUPPORTED_T
        TA, TB = TensorKit.scalartype(tA), TensorKit.scalartype(tB)
        dataC, dataA, dataB = _cu_data(tC), _cu_data(tA), _cu_data(tB)
        if !(_cu_buffers_overlap(dataC, dataA) || _cu_buffers_overlap(dataC, dataB))
            if TA === T && TB === T
                return _gpu_mul!(tC, tA, tB, α, β)
            elseif TA <: _GEMM_SUPPORTED_T && TB <: _GEMM_SUPPORTED_T &&
                    promote_type(TA, T) === T && promote_type(TB, T) === T
                return _gpu_mul_promote!(tC, tA, tB, α, β, allocator)
            end
        end
    end
    return LinearAlgebra.mul!(tC, tA, tB, MPSKit._blasscalar(α), MPSKit._blasscalar(β))
end

MPSKit._block_mul!(tC::_CuGemmTensor, tA::_CuGemmTensor, tB::_CuGemmTensor, backend::CachedCuTENSORBackend) =
    MPSKit._block_mul!(tC, tA, tB, true, false, backend)
