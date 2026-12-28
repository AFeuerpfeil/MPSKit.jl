# -----------------------------------------------------------------------------
# CachedCuTENSORBackend Execution Shims, cuBLAS GEMM & Operator Backend Plumbing
# -----------------------------------------------------------------------------

# Execute cuTENSOR contraction/reduction passing the workspace via raw `CuPtr{Cvoid}`
# inside `GC.@preserve plan ws` so `CUDACore.take_ownership!` never pins temporary capture streams.
function _cut_exec_contract!(ct, plan, ws, α, svA, svB, β, svC)
    st = plan.scalar_type
    ws_ptr = isnothing(ws) ? CUDA.CU_NULL : convert(CuPtr{Cvoid}, _raw_cu_ptr(ws))
    ws_bytes = isnothing(ws) ? UInt64(0) : UInt64(sizeof(ws))
    plan_handle = plan isa _SharedCuTensorPlan ? plan.handle : plan
    GC.@preserve plan ws ct.cutensorContract(
        ct.handle(), plan_handle, Ref{st}(_gemm_scalar(st, α)), svA, svB,
        Ref{st}(_gemm_scalar(st, β)), svC, svC, ws_ptr, ws_bytes, _cut_stream(ct),
    )
    return svC
end

function _cut_exec_reduce!(ct, plan, ws, α, svA, β, svC)
    st = plan.scalar_type
    ws_ptr = isnothing(ws) ? CUDA.CU_NULL : convert(CuPtr{Cvoid}, _raw_cu_ptr(ws))
    ws_bytes = isnothing(ws) ? UInt64(0) : UInt64(sizeof(ws))
    plan_handle = plan isa _SharedCuTensorPlan ? plan.handle : plan
    GC.@preserve plan ws ct.cutensorReduce(
        ct.handle(), plan_handle, Ref{st}(_gemm_scalar(st, α)), svA,
        Ref{st}(_gemm_scalar(st, β)), svC, svC, ws_ptr, ws_bytes, _cut_stream(ct),
    )
    return svC
end

function _copy_convert_kernel!(dst, src, len::Int)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= len && (@inbounds dst[i] = convert(eltype(dst), src[i]))
    return nothing
end

@inline function _launch_copy_convert!(dst_arr::CuArray, src_vec, len::Int)
    len == 0 && return nothing
    threads = min(256, len)
    CUDA.@cuda threads = threads blocks = cld(len, threads) _copy_convert_kernel!(reshape(dst_arr, len), src_vec, len)
    return nothing
end

@inline function _is_dense_cu_strided(X)
    P = X.parent
    (P isa CuArray && (eltype(X) <: Real || X.op === identity)) || return false
    expected = 1
    for (s, st) in zip(size(X), strides(X))
        s > 1 && (st == expected || return false; expected *= s)
    end
    len = length(X)
    return len == 0 || (X.offset >= 0 && X.offset + len <= length(P))
end

const _CuStageAllocator = Union{
    TensorOperations.DefaultAllocator,
    TensorOperations.CUDAAllocator,
    TensorOperations.BufferAllocator{<:CuArray},
}

@inline _dense_strides(::Tuple{}) = ()
@inline _dense_strides(sz::Tuple{Int}) = (1,)
@inline _dense_strides(sz::NTuple{N, Int}) where {N} = (1, Base.front(cumprod(sz))...)

@inline function _raw_device_flat_as(::Type{T}, a::CuArray{S}) where {T, S}
    ptr = convert(CuPtr{T}, _raw_cu_ptr(a))
    len = T === S ? length(a) : (length(a) * sizeof(S)) ÷ sizeof(T)
    return CUDA.CuDeviceArray{T, 1, CUDA.CUDACore.AS.Global}(
        reinterpret(Core.LLVMPtr{T, CUDA.CUDACore.AS.Global}, ptr),
        (len,),
        a.maxsize - a.offset,
    )
end

@inline _strided_linear_offset(::I, ::Tuple{}, ::Tuple{}, off::Int) where {I <: Integer} = off + 1
@inline _strided_linear_offset(k::I, ::Tuple{I}, st::Tuple{Int}, off::Int) where {I <: Integer} = off + 1 + Int(k) * st[1]
@inline function _strided_linear_offset(k::I, sz::NTuple{N, I}, st::NTuple{N, Int}, off::Int)::Int where {I <: Integer, N}
    coord = k % sz[1]
    rem = k ÷ sz[1]
    return Int(coord) * st[1] + _strided_linear_offset(rem, Base.tail(sz), Base.tail(st), off)
end

function _copy_strided_kernel!(
        dense, strided, sz::NTuple{N, I}, st::NTuple{N, Int}, off::Int, len::I,
        ::Val{TO_DENSE}, ::Val{DO_CONJ},
    ) where {N, I <: Integer, TO_DENSE, DO_CONJ}
    idx = (I(blockIdx().x) - one(I)) * I(blockDim().x) + I(threadIdx().x)
    stride_x = I(gridDim().x) * I(blockDim().x)
    while idx <= len
        pidx = _strided_linear_offset(idx - one(I), sz, st, off)
        if TO_DENSE
            @inbounds v = strided[pidx]
            @inbounds dense[Int(idx)] = DO_CONJ ? conj(v) : v
        else
            @inbounds v = dense[Int(idx)]
            @inbounds strided[pidx] = DO_CONJ ? conj(v) : v
        end
        idx += stride_x
    end
    return nothing
end

@inline function _launch_copy_strided!(
        buf::CuVector{T}, sv, ::Val{TO_DENSE}, ::Val{DO_CONJ},
    ) where {T, TO_DENSE, DO_CONJ}
    len = length(sv)
    len == 0 && return nothing
    P = sv.parent
    sz = size(sv)
    st = strides(sv)
    off = sv.offset
    threads = min(256, len)
    blocks = min(cld(len, threads), 65535)
    GC.@preserve buf P begin
        if len <= Int(typemax(Int32)) - threads * blocks
            CUDA.@cuda threads = threads blocks = blocks _copy_strided_kernel!(
                _raw_device_flat_as(T, buf),
                _raw_device_flat_as(T, P),
                Int32.(sz), st, off, Int32(len),
                Val(TO_DENSE), Val(DO_CONJ),
            )
        else
            CUDA.@cuda threads = threads blocks = blocks _copy_strided_kernel!(
                _raw_device_flat_as(T, buf),
                _raw_device_flat_as(T, P),
                sz, st, off, len,
                Val(TO_DENSE), Val(DO_CONJ),
            )
        end
    end
    return nothing
end

@inline _alloc_cut_stage_vec(::Type{T}, len::Int, ::CuArray, allocator::_CuStageAllocator) where {T} =
    (TensorOperations.tensoralloc(CuVector{T}, len, Val(true), allocator), true)
@inline _alloc_cut_stage_vec(::Type{T}, len::Int, parent::CuArray, allocator) where {T} =
    (CuVector{T, _memory_type(parent)}(undef, len), false)
@inline _free_cut_stage_vec(buf::CuVector, from_to::Bool, allocator) =
    (from_to ? TensorOperations.tensorfree!(buf, allocator) : CUDA.unsafe_free!(buf); nothing)

@inline function _stage_in_view(sv, al::UInt32, allocator)
    if al >= _CUTENSOR_MIN_ALIGNMENT || isempty(sv)
        return sv, nothing, false, al
    end
    T = eltype(sv)
    buf, from_to = _alloc_cut_stage_vec(T, length(sv), sv.parent, allocator)
    try
        tmp = TensorKit.StridedView(buf, size(sv), _dense_strides(size(sv)), 0, identity)
        al_tmp = _cutensor_alignment(tmp)
        al_tmp >= _CUTENSOR_MIN_ALIGNMENT || throw(
            ErrorException("MPSKit: staged cuTENSOR input buffer misaligned (alignment=$al_tmp < 16)")
        )
        do_conj = T <: Complex && sv.op === conj
        do_conj ? _launch_copy_strided!(buf, sv, Val(true), Val(true)) :
            _launch_copy_strided!(buf, sv, Val(true), Val(false))
        return tmp, buf, from_to, al_tmp
    catch
        _free_cut_stage_vec(buf, from_to, allocator)
        rethrow()
    end
end

@inline function _stage_out_view(svC, alC::UInt32, β::Number, allocator)
    if alC >= _CUTENSOR_MIN_ALIGNMENT || isempty(svC)
        return svC, nothing, false, alC
    end
    TC = eltype(svC)
    buf, from_to = _alloc_cut_stage_vec(TC, length(svC), svC.parent, allocator)
    try
        tmp = TensorKit.StridedView(buf, size(svC), _dense_strides(size(svC)), 0, identity)
        al_tmp = _cutensor_alignment(tmp)
        al_tmp >= _CUTENSOR_MIN_ALIGNMENT || throw(
            ErrorException("MPSKit: staged cuTENSOR destination buffer misaligned (alignment=$al_tmp < 16)")
        )
        if !iszero(β)
            do_conj = TC <: Complex && svC.op === conj
            do_conj ? _launch_copy_strided!(buf, svC, Val(true), Val(true)) :
                _launch_copy_strided!(buf, svC, Val(true), Val(false))
        end
        return tmp, buf, from_to, al_tmp
    catch
        _free_cut_stage_vec(buf, from_to, allocator)
        rethrow()
    end
end

@inline function _writeback_out_view!(bufC::CuVector, svC)
    do_conj = eltype(svC) <: Complex && svC.op === conj
    do_conj ? _launch_copy_strided!(bufC, svC, Val(false), Val(true)) :
        _launch_copy_strided!(bufC, svC, Val(false), Val(false))
    return nothing
end

const _BW_TEST_FAIL_ALLOCS = Ref{Int}(0)

@noinline function _alloc_cu_temp_oom_retry(::Type{T}, sz::NTuple{N, Int}, ::Type{M}) where {T, N, M}
    if !_is_gemm_capturing()
        GC.gc(false)
        CUDA.reclaim()
    end
    return CuArray{T, N, M}(undef, sz)
end

@inline function _alloc_cu_temp(
        ::Type{T}, sz::NTuple{N, Int}, ::Type{M},
        allocator::TensorOperations.BufferAllocator{<:CuArray};
        reclaim_on_oom::Bool = true,
    ) where {T, N, M}
    return (TensorOperations.tensoralloc(CuArray{T, N}, sz, Val(true), allocator), true)
end
@inline function _alloc_cu_temp(
        ::Type{T}, sz::NTuple{N, Int}, ::Type{M}, allocator;
        reclaim_on_oom::Bool = true,
    ) where {T, N, M}
    if _BW_TEST_FAIL_ALLOCS[] > 0
        _BW_TEST_FAIL_ALLOCS[] -= 1
        throw(CUDA.OutOfGPUMemoryError(UInt64(prod(sz)) * UInt64(sizeof(T))))
    end
    if !reclaim_on_oom
        return (CuArray{T, N, M}(undef, sz), false)
    end
    try
        return (CuArray{T, N, M}(undef, sz), false)
    catch err
        err isa CUDA.OutOfGPUMemoryError || rethrow()
        return (_alloc_cu_temp_oom_retry(T, sz, M), false)
    end
end
@inline _free_cu_temp(arr::CuArray, from_buf::Bool, allocator) =
    (from_buf ? TensorOperations.tensorfree!(arr, allocator) : CUDA.unsafe_free!(arr); nothing)

@noinline function _promote_cu_strided_operand(ext::Module, X, ::Type{TC}, backend::CachedCuTENSORBackend, allocator) where {TC}
    M, sz, len = _memory_type(X.parent), size(X), length(X)
    dst_arr, dst_buf = _alloc_cu_temp(TC, sz, M, allocator)
    try
        if len > 0
            if _is_dense_cu_strided(X)
                P_vec = reshape(X.parent, length(X.parent))
                _launch_copy_convert!(dst_arr, view(P_vec, (X.offset + 1):(X.offset + len)), len)
            else
                TX = eltype(X)
                tmp_tx, tmp_buf = _alloc_cu_temp(TX, sz, M, allocator)
                try
                    _cached_tensoradd_same!(ext, TensorKit.StridedView(tmp_tx), X, (ntuple(identity, ndims(X)), ()), false, one(TX), zero(TX), backend, allocator)
                    _launch_copy_convert!(dst_arr, reshape(tmp_tx, len), len)
                finally
                    _free_cu_temp(tmp_tx, tmp_buf, allocator)
                end
            end
        end
    catch
        _free_cu_temp(dst_arr, dst_buf, allocator)
        rethrow()
    end
    return TensorKit.StridedView(dst_arr), dst_arr, dst_buf
end

@inline _needs_add_promotion(ct::Module, is_perm::Bool, ::Type{TA}, ::Type{TC}) where {TA, TC} =
    TA !== TC && !haskey(is_perm ? ct.permutation_compute_types : ct.elementwise_binary_compute_types, (TA, TC)) && promote_type(TA, TC) === TC
@inline _needs_contract_promotion(ct::Module, ::Type{TA}, ::Type{TB}, ::Type{TC}) where {TA, TB, TC} =
    !(TA === TC && TB === TC) && !haskey(ct.contraction_compute_types, (TA, TB, TC)) && promote_type(TA, TB) <: TC
@inline _needs_trace_promotion(ct::Module, ::Type{TA}, ::Type{TC}) where {TA, TC} =
    TA !== TC && !haskey(ct.reduction_compute_types, (TA, TC)) && promote_type(TA, TC) === TC

@noinline function _cached_tensoradd_promote!(ext::Module, svC, svA, pA, conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator)
    A_p, A_arr, A_buf = _promote_cu_strided_operand(ext, svA, eltype(svC), backend, allocator)
    return try
        _cached_tensoradd_same!(ext, svC, A_p, pA, conjA, α, β, backend, allocator)
    finally
        _free_cu_temp(A_arr, A_buf, allocator)
    end
end

function _cached_tensoradd_raw!(
        ext::Module, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    TA, TC = eltype(svA), eltype(svC)
    if TA !== TC && _needs_add_promotion(ext.cuTENSOR, iszero(β), TA, TC)
        return _cached_tensoradd_promote!(ext, svC, svA, pA, conjA, α, β, backend, allocator)
    end
    return _cached_tensoradd_same!(ext, svC, svA, pA, conjA, α, β, backend, allocator)
end

function _cached_tensoradd_aligned!(
        ct::Module, is_perm::Bool, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, alA::UInt32, alC::UInt32, backend::CachedCuTENSORBackend,
    )
    TA, TC = eltype(svA), eltype(svC)
    tA, tC = _cut_dtype_tag(TA), _cut_dtype_tag(TC)
    Ainds, Cinds = TensorOperations.add_labels(pA)
    opA = _cutensor_op(ct, svA, conjA)
    ctx_id, stream_id = _cut_ctx_stream(ct)
    szA, szC, stA, stC = map(Int64, size(svA)), map(Int64, size(svC)), map(Int64, strides(svA)), map(Int64, strides(svC))
    key = (ctx_id, stream_id, is_perm ? _OP_TAG_PERMUTE : _OP_TAG_BINARY, (tA, tC), (szA, szC), (stA, stC), (alA, alC), UInt32(opA), (map(Int8, Ainds), map(Int8, Cinds)))
    _with_cutensor_plan(
        () -> is_perm ? _build_permute_plan(ct, szA, stA, TA, Ainds, opA, alA, szC, stC, TC, Cinds, alC) :
            _build_binary_plan(ct, szA, stA, TA, Ainds, opA, alA, szC, stC, TC, Cinds, alC),
        backend.cache, key, ct,
    ) do plan
        is_perm ? ct.permute!(plan, _gemm_scalar(plan.scalar_type, α), svA, svC) :
            ct.elementwise_binary_execute!(plan, _gemm_scalar(plan.scalar_type, α), svA, _gemm_scalar(plan.scalar_type, β), svC, svC)
    end
    return svC
end

@noinline function _cached_tensoradd_staged!(
        ct::Module, is_perm::Bool, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, alA::UInt32, alC::UInt32, backend::CachedCuTENSORBackend, allocator,
    )
    cp = TensorOperations.allocator_checkpoint!(allocator)
    return try
        svA′, bufA, from_toA, alA′ = _stage_in_view(svA, alA, allocator)
        try
            svC′, bufC, from_toC, alC′ = _stage_out_view(svC, alC, β, allocator)
            try
                _cached_tensoradd_aligned!(ct, is_perm, svC′, svA′, pA, conjA, α, β, alA′, alC′, backend)
                bufC !== nothing && _writeback_out_view!(bufC, svC)
            finally
                bufC !== nothing && _free_cut_stage_vec(bufC, from_toC, allocator)
            end
        finally
            bufA !== nothing && _free_cut_stage_vec(bufA, from_toA, allocator)
        end
        svC
    finally
        TensorOperations.allocator_reset!(allocator, cp)
    end
end

function _cached_tensoradd_same!(
        ext::Module, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    ct, is_perm = ext.cuTENSOR, iszero(β)
    TA, TC = eltype(svA), eltype(svC)
    tA, tC = _cut_dtype_tag(TA), _cut_dtype_tag(TC)
    tbl = is_perm ? ct.permutation_compute_types : ct.elementwise_binary_compute_types
    if isempty(svC) || isempty(svA) || tA == 0 || tC == 0 || !haskey(tbl, (TA, TC))
        return TensorOperations.tensoradd!(svC, svA, pA, conjA, α, β, TensorOperations.cuTENSORBackend(), allocator)
    end
    svC, α, β, conjA = _normalize_conj_dest(svC, α, β, conjA)
    alA, alC = _cutensor_alignment(svA), _cutensor_alignment(svC)
    if alA < _CUTENSOR_MIN_ALIGNMENT || alC < _CUTENSOR_MIN_ALIGNMENT
        return _cached_tensoradd_staged!(ct, is_perm, svC, svA, pA, conjA, α, β, alA, alC, backend, allocator)
    end
    return _cached_tensoradd_aligned!(ct, is_perm, svC, svA, pA, conjA, α, β, alA, alC, backend)
end

@noinline function _cached_tensorcontract_promote!(
        ext::Module, svC, svA, pA, conjA::Bool, svB, pB, conjB::Bool, pAB, α::Number, β::Number,
        backend::CachedCuTENSORBackend, allocator,
    )
    TC = eltype(svC)
    A_p, A_arr, A_buf = eltype(svA) === TC ? (svA, nothing, false) : _promote_cu_strided_operand(ext, svA, TC, backend, allocator)
    return try
        B_p, B_arr, B_buf = eltype(svB) === TC ? (svB, nothing, false) : _promote_cu_strided_operand(ext, svB, TC, backend, allocator)
        try
            _cached_tensorcontract_same!(ext, svC, A_p, pA, conjA, B_p, pB, conjB, pAB, α, β, backend, allocator)
        finally
            B_arr !== nothing && _free_cu_temp(B_arr, B_buf, allocator)
        end
    finally
        A_arr !== nothing && _free_cu_temp(A_arr, A_buf, allocator)
    end
end

function _cached_tensorcontract_raw!(
        ext::Module, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        svB, pB::TensorOperations.Index2Tuple, conjB::Bool, pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    TA, TB, TC = eltype(svA), eltype(svB), eltype(svC)
    if (TA !== TC || TB !== TC) && _needs_contract_promotion(ext.cuTENSOR, TA, TB, TC)
        return _cached_tensorcontract_promote!(ext, svC, svA, pA, conjA, svB, pB, conjB, pAB, α, β, backend, allocator)
    end
    return _cached_tensorcontract_same!(ext, svC, svA, pA, conjA, svB, pB, conjB, pAB, α, β, backend, allocator)
end

function _cached_tensorcontract_aligned!(
        ct::Module, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        svB, pB::TensorOperations.Index2Tuple, conjB::Bool, pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, alA::UInt32, alB::UInt32, alC::UInt32, backend::CachedCuTENSORBackend,
    )
    TA, TB, TC = eltype(svA), eltype(svB), eltype(svC)
    tA, tB, tC = _cut_dtype_tag(TA), _cut_dtype_tag(TB), _cut_dtype_tag(TC)
    Ainds, Binds, Cinds = TensorOperations.contract_labels(pA, pB, pAB)
    opA, opB = _cutensor_op(ct, svA, conjA), _cutensor_op(ct, svB, conjB)
    ctx_id, stream_id = _cut_ctx_stream(ct)
    szA, szB, szC = map(Int64, size(svA)), map(Int64, size(svB)), map(Int64, size(svC))
    stA, stB, stC = map(Int64, strides(svA)), map(Int64, strides(svB)), map(Int64, strides(svC))
    key = (ctx_id, stream_id, _OP_TAG_CONTRACT, (tA, tB, tC), (szA, szB, szC), (stA, stB, stC), (alA, alB, alC), (UInt32(opA), UInt32(opB)), (map(Int8, Ainds), map(Int8, Binds), map(Int8, Cinds)))
    _with_cutensor_exec(
        () -> _build_contract_plan(ct, szA, stA, TA, Ainds, opA, alA, szB, stB, TB, Binds, opB, alB, szC, stC, TC, Cinds, alC),
        backend.cache, key, ct,
    ) do plan, ws
        _cut_exec_contract!(ct, plan, ws, α, svA, svB, β, svC)
    end
    return svC
end

@noinline function _cached_tensorcontract_staged!(
        ct::Module, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        svB, pB::TensorOperations.Index2Tuple, conjB::Bool, pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, alA::UInt32, alB::UInt32, alC::UInt32, backend::CachedCuTENSORBackend, allocator,
    )
    cp = TensorOperations.allocator_checkpoint!(allocator)
    return try
        svA′, bufA, from_toA, alA′ = _stage_in_view(svA, alA, allocator)
        try
            svB′, bufB, from_toB, alB′ = _stage_in_view(svB, alB, allocator)
            try
                svC′, bufC, from_toC, alC′ = _stage_out_view(svC, alC, β, allocator)
                try
                    _cached_tensorcontract_aligned!(ct, svC′, svA′, pA, conjA, svB′, pB, conjB, pAB, α, β, alA′, alB′, alC′, backend)
                    bufC !== nothing && _writeback_out_view!(bufC, svC)
                finally
                    bufC !== nothing && _free_cut_stage_vec(bufC, from_toC, allocator)
                end
            finally
                bufB !== nothing && _free_cut_stage_vec(bufB, from_toB, allocator)
            end
        finally
            bufA !== nothing && _free_cut_stage_vec(bufA, from_toA, allocator)
        end
        svC
    finally
        TensorOperations.allocator_reset!(allocator, cp)
    end
end

function _cached_tensorcontract_same!(
        ext::Module, svC, svA, pA::TensorOperations.Index2Tuple, conjA::Bool,
        svB, pB::TensorOperations.Index2Tuple, conjB::Bool, pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    ct, TA, TB, TC = ext.cuTENSOR, eltype(svA), eltype(svB), eltype(svC)
    tA, tB, tC = _cut_dtype_tag(TA), _cut_dtype_tag(TB), _cut_dtype_tag(TC)
    if isempty(svC) || isempty(svA) || isempty(svB) || tA == 0 || tB == 0 || tC == 0 || !haskey(ct.contraction_compute_types, (TA, TB, TC))
        return TensorOperations.tensorcontract!(svC, svA, pA, conjA, svB, pB, conjB, pAB, α, β, TensorOperations.cuTENSORBackend(), allocator)
    end
    svC, α, β, conjA, conjB = _normalize_conj_dest(svC, α, β, conjA, conjB)
    alA, alB, alC = _cutensor_alignment(svA), _cutensor_alignment(svB), _cutensor_alignment(svC)
    if alA < _CUTENSOR_MIN_ALIGNMENT || alB < _CUTENSOR_MIN_ALIGNMENT || alC < _CUTENSOR_MIN_ALIGNMENT
        return _cached_tensorcontract_staged!(ct, svC, svA, pA, conjA, svB, pB, conjB, pAB, α, β, alA, alB, alC, backend, allocator)
    end
    return _cached_tensorcontract_aligned!(ct, svC, svA, pA, conjA, svB, pB, conjB, pAB, α, β, alA, alB, alC, backend)
end

@noinline function _cached_tensortrace_promote!(ext::Module, svC, svA, p, q, conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator)
    A_p, A_arr, A_buf = _promote_cu_strided_operand(ext, svA, eltype(svC), backend, allocator)
    return try
        _cached_tensortrace_same!(ext, svC, A_p, p, q, conjA, α, β, backend, allocator)
    finally
        _free_cu_temp(A_arr, A_buf, allocator)
    end
end

function _cached_tensortrace_raw!(
        ext::Module, svC, svA, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    isempty(q[1]) && return _cached_tensoradd_raw!(ext, svC, svA, p, conjA, α, β, backend, allocator)
    TA, TC = eltype(svA), eltype(svC)
    if TA !== TC && _needs_trace_promotion(ext.cuTENSOR, TA, TC)
        return _cached_tensortrace_promote!(ext, svC, svA, p, q, conjA, α, β, backend, allocator)
    end
    return _cached_tensortrace_same!(ext, svC, svA, p, q, conjA, α, β, backend, allocator)
end

function _cached_tensortrace_aligned!(
        ct::Module, svC, svA, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, alA::UInt32, alC::UInt32, backend::CachedCuTENSORBackend,
    )
    TA, TC = eltype(svA), eltype(svC)
    tA, tC = _cut_dtype_tag(TA), _cut_dtype_tag(TC)
    Ainds, Cinds = TensorOperations.trace_labels(p, q)
    opA = _cutensor_op(ct, svA, conjA)
    ctx_id, stream_id = _cut_ctx_stream(ct)
    szA, szC, stA, stC = map(Int64, size(svA)), map(Int64, size(svC)), map(Int64, strides(svA)), map(Int64, strides(svC))
    key = (ctx_id, stream_id, _OP_TAG_TRACE, (tA, tC), (szA, szC), (stA, stC), (alA, alC), UInt32(opA), (map(Int8, Ainds), map(Int8, Cinds), map(Int8, q[1]), map(Int8, q[2])))
    _with_cutensor_exec(
        () -> _build_trace_plan(ct, szA, stA, TA, Ainds, q, opA, alA, szC, stC, TC, Cinds, alC),
        backend.cache, key, ct,
    ) do plan, ws
        _cut_exec_reduce!(ct, plan, ws, α, svA, β, svC)
    end
    return svC
end

@noinline function _cached_tensortrace_staged!(
        ct::Module, svC, svA, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, alA::UInt32, alC::UInt32, backend::CachedCuTENSORBackend, allocator,
    )
    cp = TensorOperations.allocator_checkpoint!(allocator)
    return try
        svA′, bufA, from_toA, alA′ = _stage_in_view(svA, alA, allocator)
        try
            svC′, bufC, from_toC, alC′ = _stage_out_view(svC, alC, β, allocator)
            try
                _cached_tensortrace_aligned!(ct, svC′, svA′, p, q, conjA, α, β, alA′, alC′, backend)
                bufC !== nothing && _writeback_out_view!(bufC, svC)
            finally
                bufC !== nothing && _free_cut_stage_vec(bufC, from_toC, allocator)
            end
        finally
            bufA !== nothing && _free_cut_stage_vec(bufA, from_toA, allocator)
        end
        svC
    finally
        TensorOperations.allocator_reset!(allocator, cp)
    end
end

function _cached_tensortrace_same!(
        ext::Module, svC, svA, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    ct, TA, TC = ext.cuTENSOR, eltype(svA), eltype(svC)
    tA, tC = _cut_dtype_tag(TA), _cut_dtype_tag(TC)
    if isempty(svC) || isempty(svA) || tA == 0 || tC == 0 || !haskey(ct.reduction_compute_types, (TA, TC))
        return TensorOperations.tensortrace!(svC, svA, p, q, conjA, α, β, TensorOperations.cuTENSORBackend(), allocator)
    end
    svC, α, β, conjA = _normalize_conj_dest(svC, α, β, conjA)
    alA, alC = _cutensor_alignment(svA), _cutensor_alignment(svC)
    if alA < _CUTENSOR_MIN_ALIGNMENT || alC < _CUTENSOR_MIN_ALIGNMENT
        return _cached_tensortrace_staged!(ct, svC, svA, p, q, conjA, α, β, alA, alC, backend, allocator)
    end
    return _cached_tensortrace_aligned!(ct, svC, svA, p, q, conjA, α, β, alA, alC, backend)
end

@inline function _tensoradd_cutensor!(
        ext::Module, C::AbstractArray, A::AbstractArray, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    svC, svA = _to_cu_strided_view_raw(ext, C), _to_cu_strided_view_raw(ext, A)
    (isnothing(svC) || isnothing(svA)) &&
        return TensorOperations.tensoradd!(C, A, pA, conjA, α, β, TensorOperations.DefaultBackend(), allocator)
    _cached_tensoradd_raw!(ext, svC, svA, pA, conjA, α, β, backend, allocator)
    return C
end

function TensorOperations.tensoradd!(
        C::AbstractArray, A::AbstractArray, pA::TensorOperations.Index2Tuple, conjA::Bool,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator = TensorOperations.DefaultAllocator(),
    )
    ext = _cutensor_ext()
    isnothing(ext) &&
        return TensorOperations.tensoradd!(C, A, pA, conjA, α, β, TensorOperations.DefaultBackend(), allocator)
    if _cutensor_needs_invokelatest(ext)
        Base.invokelatest(_tensoradd_cutensor!, ext, C, A, pA, conjA, α, β, backend, allocator)
        return C
    end
    return _tensoradd_cutensor!(ext, C, A, pA, conjA, α, β, backend, allocator)
end

@inline function _tensorcontract_cutensor!(
        ext::Module, C::AbstractArray, A::AbstractArray, pA::TensorOperations.Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::TensorOperations.Index2Tuple, conjB::Bool, pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    svC, svA, svB = _to_cu_strided_view_raw(ext, C), _to_cu_strided_view_raw(ext, A), _to_cu_strided_view_raw(ext, B)
    (isnothing(svC) || isnothing(svA) || isnothing(svB)) &&
        return TensorOperations.tensorcontract!(C, A, pA, conjA, B, pB, conjB, pAB, α, β, TensorOperations.DefaultBackend(), allocator)
    _cached_tensorcontract_raw!(ext, svC, svA, pA, conjA, svB, pB, conjB, pAB, α, β, backend, allocator)
    return C
end

function TensorOperations.tensorcontract!(
        C::AbstractArray, A::AbstractArray, pA::TensorOperations.Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::TensorOperations.Index2Tuple, conjB::Bool, pAB::TensorOperations.Index2Tuple,
        α::Number, β::Number, backend::CachedCuTENSORBackend, allocator = TensorOperations.DefaultAllocator(),
    )
    ext = _cutensor_ext()
    isnothing(ext) &&
        return TensorOperations.tensorcontract!(C, A, pA, conjA, B, pB, conjB, pAB, α, β, TensorOperations.DefaultBackend(), allocator)
    if _cutensor_needs_invokelatest(ext)
        Base.invokelatest(
            _tensorcontract_cutensor!, ext, C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator,
        )
        return C
    end
    return _tensorcontract_cutensor!(ext, C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator)
end

@inline function _tensortrace_cutensor!(
        ext::Module, C::AbstractArray, A::AbstractArray, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator,
    )
    svC, svA = _to_cu_strided_view_raw(ext, C), _to_cu_strided_view_raw(ext, A)
    (isnothing(svC) || isnothing(svA)) &&
        return TensorOperations.tensortrace!(C, A, p, q, conjA, α, β, TensorOperations.DefaultBackend(), allocator)
    _cached_tensortrace_raw!(ext, svC, svA, p, q, conjA, α, β, backend, allocator)
    return C
end

function TensorOperations.tensortrace!(
        C::AbstractArray, A::AbstractArray, p::TensorOperations.Index2Tuple, q::TensorOperations.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend::CachedCuTENSORBackend, allocator = TensorOperations.DefaultAllocator(),
    )
    ext = _cutensor_ext()
    isnothing(ext) &&
        return TensorOperations.tensortrace!(C, A, p, q, conjA, α, β, TensorOperations.DefaultBackend(), allocator)
    if _cutensor_needs_invokelatest(ext)
        Base.invokelatest(_tensortrace_cutensor!, ext, C, A, p, q, conjA, α, β, backend, allocator)
        return C
    end
    return _tensortrace_cutensor!(ext, C, A, p, q, conjA, α, β, backend, allocator)
end

const _UpgradeableBackend = Union{TensorOperations.DefaultBackend, TensorOperations.cuTENSORBackend}
const _PlanUpgradeableBackend = Union{_UpgradeableBackend, CachedCuTENSORBackend}
@inline _pick_backend(leaf_backend, plan_backend) =
    isnothing(plan_backend) ? leaf_backend : (leaf_backend isa _PlanUpgradeableBackend ? plan_backend : leaf_backend)

_needs_plan_backend(op) = false
_needs_plan_backend(op::Base.Fix2) = _needs_plan_backend(op.f)
_needs_plan_backend(op::MPSKit.MultipliedOperator) = _needs_plan_backend(op.op)
_needs_plan_backend(op::MPSKit.ScratchOutputOperator) = _needs_plan_backend(op.op)
_needs_plan_backend(op::Union{MPSKit.PrecomputedDerivative, MPSKit.MPODerivativeOperator, MPSKit.ProjectionDerivativeOperator}) =
    op.backend isa _PlanUpgradeableBackend
_needs_plan_backend(op::Union{MPSKit.JordanMPO_C_Hamiltonian, MPSKit.JordanMPO_AC_Hamiltonian}) =
    op.backend isa _PlanUpgradeableBackend || (!ismissing(op.A) && _needs_plan_backend(op.A))
_needs_plan_backend(op::MPSKit.JordanMPO_AC2_Hamiltonian) =
    op.backend isa _PlanUpgradeableBackend || (!ismissing(op.AA) && _needs_plan_backend(op.AA))
_needs_plan_backend(op::MPSKit.SingleTransferMatrix) = op.backend isa _PlanUpgradeableBackend
_needs_plan_backend(op::MPSKit.ProductTransferMatrix) = any(_needs_plan_backend, op.tms)
_needs_plan_backend(op::MPSKit.RegTransferMatrix) = _needs_plan_backend(op.tm)
_needs_plan_backend(op::MPSKit.LinearCombination) = any(_needs_plan_backend, op.opps)
_needs_plan_backend(op::MPSKit.LazySum) = any(_needs_plan_backend, op.ops)

_extract_plan_backend(op) = nothing
_extract_plan_backend(op::Base.Fix2) = _extract_plan_backend(op.f)
_extract_plan_backend(op::MPSKit.MultipliedOperator) = _extract_plan_backend(op.op)
_extract_plan_backend(op::MPSKit.ScratchOutputOperator) = _extract_plan_backend(op.op)
_extract_plan_backend(op::Union{MPSKit.PrecomputedDerivative, MPSKit.MPODerivativeOperator, MPSKit.ProjectionDerivativeOperator, MPSKit.SingleTransferMatrix}) =
    op.backend isa CachedCuTENSORBackend ? op.backend : nothing
function _extract_plan_backend(op::Union{MPSKit.JordanMPO_C_Hamiltonian, MPSKit.JordanMPO_AC_Hamiltonian})
    op.backend isa CachedCuTENSORBackend && return op.backend
    return ismissing(op.A) ? nothing : _extract_plan_backend(op.A)
end
function _extract_plan_backend(op::MPSKit.JordanMPO_AC2_Hamiltonian)
    op.backend isa CachedCuTENSORBackend && return op.backend
    return ismissing(op.AA) ? nothing : _extract_plan_backend(op.AA)
end
function _extract_plan_backend(op::MPSKit.ProductTransferMatrix)
    for tm in op.tms
        pb = _extract_plan_backend(tm)
        isnothing(pb) || return pb
    end
    return nothing
end
_extract_plan_backend(op::MPSKit.RegTransferMatrix) = _extract_plan_backend(op.tm)
function _extract_plan_backend(op::MPSKit.LinearCombination)
    for o in op.opps
        pb = _extract_plan_backend(o)
        isnothing(pb) || return pb
    end
    return nothing
end
function _extract_plan_backend(op::MPSKit.LazySum)
    for o in op.ops
        pb = _extract_plan_backend(o)
        isnothing(pb) || return pb
    end
    return nothing
end

_with_backend_and_allocator(op, backend, ws_alloc) = op
_with_backend_and_allocator(op::Base.Fix2, backend, ws_alloc) =
    Base.Fix2(_with_backend_and_allocator(op.f, backend, ws_alloc), op.x)
_with_backend_and_allocator(op::MPSKit.MultipliedOperator, backend, ws_alloc) =
    MPSKit.MultipliedOperator(_with_backend_and_allocator(op.op, backend, ws_alloc), op.f)
_with_backend_and_allocator(op::MPSKit.PrecomputedDerivative, backend, ws_alloc) =
    MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc)
_with_backend_and_allocator(op::MPSKit.MPODerivativeOperator, backend, ws_alloc) =
    MPSKit.MPODerivativeOperator(op.leftenv, op.operators, op.rightenv, _pick_backend(op.backend, backend), ws_alloc)
_with_backend_and_allocator(op::MPSKit.ProjectionDerivativeOperator, backend, ws_alloc) =
    MPSKit.ProjectionDerivativeOperator(op.leftenv, op.As, op.rightenv, _pick_backend(op.backend, backend), ws_alloc)
_with_backend_and_allocator(op::Union{MPSKit.JordanMPO_C_Hamiltonian, MPSKit.JordanMPO_AC_Hamiltonian}, backend, ws_alloc) =
    MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc, ismissing(op.A) ? missing : _with_backend_and_allocator(op.A, backend, ws_alloc))
_with_backend_and_allocator(op::MPSKit.JordanMPO_AC2_Hamiltonian, backend, ws_alloc) =
    MPSKit._rebind(op, _pick_backend(op.backend, backend), ws_alloc, ismissing(op.AA) ? missing : _with_backend_and_allocator(op.AA, backend, ws_alloc))
_with_backend_and_allocator(op::MPSKit.SingleTransferMatrix, backend, ws_alloc) =
    MPSKit.SingleTransferMatrix(op.above, op.middle, op.below, op.isflipped, _pick_backend(op.backend, backend), ws_alloc)
_with_backend_and_allocator(op::MPSKit.ProductTransferMatrix, backend, ws_alloc) =
    isempty(op.tms) ? op : MPSKit.ProductTransferMatrix(map(tm -> _with_backend_and_allocator(tm, backend, ws_alloc), op.tms))
_with_backend_and_allocator(op::MPSKit.RegTransferMatrix, backend, ws_alloc) =
    MPSKit.RegTransferMatrix(_with_backend_and_allocator(op.tm, backend, ws_alloc), op.lvec, op.rvec)
_with_backend_and_allocator(op::MPSKit.LinearCombination, backend, ws_alloc) =
    MPSKit.LinearCombination(map(o -> _with_backend_and_allocator(o, backend, ws_alloc), op.opps), op.coeffs)
function _with_backend_and_allocator(op::MPSKit.LazySum{O}, backend, ws_alloc) where {O}
    ops′ = map(o -> _with_backend_and_allocator(o, backend, ws_alloc), op.ops)
    return O <: MPSKit.DerivativeOrMultiplied && !(eltype(ops′) <: MPSKit.DerivativeOrMultiplied) ?
        MPSKit.LazySum{MPSKit.DerivativeOrMultiplied}(ops′) : MPSKit.LazySum(ops′)
end

_upgrade_backend(op, backend) = op
_upgrade_backend(::_UpgradeableBackend, backend) = backend
_upgrade_backend(op::Base.Fix2, backend) = ((f′ = _upgrade_backend(op.f, backend)) === op.f ? op : Base.Fix2(f′, op.x))
_upgrade_backend(op::MPSKit.MultipliedOperator, backend) =
    ((op′ = _upgrade_backend(op.op, backend)) === op.op ? op : MPSKit.MultipliedOperator(op′, op.f))
_upgrade_backend(op::MPSKit.ScratchOutputOperator, backend) =
    ((op′ = _upgrade_backend(op.op, backend)) === op.op ? op : MPSKit.ScratchOutputOperator(op′, op.allocator, op.remaining))
_upgrade_backend(op::Union{MPSKit.PrecomputedDerivative, MPSKit.MPODerivativeOperator, MPSKit.ProjectionDerivativeOperator, MPSKit.SingleTransferMatrix}, backend) =
    op.backend isa _UpgradeableBackend ? _with_backend_and_allocator(op, backend, op.allocator) : op
function _upgrade_backend(op::Union{MPSKit.JordanMPO_C_Hamiltonian, MPSKit.JordanMPO_AC_Hamiltonian}, backend)
    return (op.backend isa _UpgradeableBackend || (!ismissing(op.A) && _upgrade_backend(op.A, backend) !== op.A)) ?
        _with_backend_and_allocator(op, backend, op.allocator) : op
end
function _upgrade_backend(op::MPSKit.JordanMPO_AC2_Hamiltonian, backend)
    return (op.backend isa _UpgradeableBackend || (!ismissing(op.AA) && _upgrade_backend(op.AA, backend) !== op.AA)) ?
        _with_backend_and_allocator(op, backend, op.allocator) : op
end
function _upgrade_backend(op::MPSKit.ProductTransferMatrix, backend)
    isempty(op.tms) && return op
    tms′ = map(tm -> _upgrade_backend(tm, backend), op.tms)
    return all(splat(===), zip(tms′, op.tms)) ? op : MPSKit.ProductTransferMatrix(tms′)
end
_upgrade_backend(op::MPSKit.RegTransferMatrix, backend) =
    ((tm′ = _upgrade_backend(op.tm, backend)) === op.tm ? op : MPSKit.RegTransferMatrix(tm′, op.lvec, op.rvec))
function _upgrade_backend(op::MPSKit.LinearCombination, backend)
    opps′ = map(o -> _upgrade_backend(o, backend), op.opps)
    return all(splat(===), zip(opps′, op.opps)) ? op : MPSKit.LinearCombination(opps′, op.coeffs)
end
function _upgrade_backend(op::MPSKit.LazySum{O}, backend) where {O}
    isempty(op.ops) && return op
    ops′ = map(o -> _upgrade_backend(o, backend), op.ops)
    all(splat(===), zip(ops′, op.ops)) && return op
    return O <: MPSKit.DerivativeOrMultiplied && !(eltype(ops′) <: MPSKit.DerivativeOrMultiplied) ?
        MPSKit.LazySum{MPSKit.DerivativeOrMultiplied}(ops′) : MPSKit.LazySum(ops′)
end

function MPSKit._with_cached_cutensor(op, ::_CuGemmTensor)
    return _upgrade_backend(op, MPSKit.cached_cutensor_backend())
end
