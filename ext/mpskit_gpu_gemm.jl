# -----------------------------------------------------------------------------
# Grouped GEMM (`_gpu_mul!` and `_gpu_mul_front!`) for CuVector-Backed TensorMaps
# -----------------------------------------------------------------------------

function _build_gemm_plan(host_descs::Vector{GemmBlockDesc}, ctx::CUDA.CuContext; supported::Bool = true)::_GemmPlan
    supported || return _GemmPlan(ctx, false, nothing, nothing, nothing, 0, nothing, _GemmBatchBucket[], GemmBlockDesc[], 0, false, nothing, UInt64(0))
    small_h, tiles_h, zero_h = GemmBlockDesc[], _GemmTileDesc[], GemmBlockDesc[]
    large_groups = Dict{NTuple{6, Int32}, Vector{GemmBlockDesc}}()
    max_dim, zero_max_tiles = 0, 0
    for d in host_descs
        (d.m == 0 || d.n == 0) && continue
        md = max(Int(d.m), Int(d.n), Int(d.k))
        md > max_dim && (max_dim = md)
        if d.k == 0
            push!(zero_h, d)
            zero_max_tiles = max(zero_max_tiles, cld(Int(d.m) * Int(d.n), 256))
        elseif md <= _GEMM_SMALL_MAX_DIM
            push!(small_h, d)
            di = Int32(length(small_h))
            for n0 in 0:_GEMM_TILE:(Int(d.n) - 1), m0 in 0:_GEMM_TILE:(Int(d.m) - 1)
                push!(tiles_h, _GemmTileDesc(di, Int32(m0), Int32(n0)))
            end
        else
            push!(get!(large_groups, (d.m, d.n, d.k, d.lda, d.ldb, d.ldc), GemmBlockDesc[]), d)
        end
    end
    # Small shape groups go to direct `cublasGemmEx` (`singles`); only groups that benefit from batching
    # are uploaded to `large_h` for `_patch_gemm_ptrs_kernel!` + `cublasGemmBatchedEx`.
    large_h, buckets, singles = GemmBlockDesc[], _GemmBatchBucket[], GemmBlockDesc[]
    for (bkey, grp) in large_groups
        if length(grp) <= _GEMM_DIRECT_MAX_COUNT
            append!(singles, grp)
        else
            push!(buckets, _GemmBatchBucket(bkey..., length(large_h) + 1, length(grp)))
            append!(large_h, grp)
        end
    end
    has_dev = !isempty(small_h) || !isempty(tiles_h) || !isempty(zero_h) || !isempty(large_h)
    small_d, tiles_d, zero_d, large_d = if has_dev
        _alloc_on_helper_stream(ctx) do
            (
                isempty(small_h) ? nothing : _upload_uncached(small_h),
                isempty(tiles_h) ? nothing : _upload_uncached(tiles_h),
                isempty(zero_h) ? nothing : _upload_uncached(zero_h),
                isempty(large_h) ? nothing : _upload_uncached(large_h),
            )
        end
    else
        (nothing, nothing, nothing, nothing)
    end
    return _GemmPlan(
        ctx, true, small_d, tiles_d, zero_d, min(zero_max_tiles, 1024),
        large_d, buckets, singles, max_dim, false, nothing, UInt64(0),
    )
end

function _grouped_gemm_tile_kernel!(
        baseC, baseA, baseB, descs, tiles,
        α::T, β::T, zero_β::Bool,
        ::Val{TA}, ::Val{TB},
    ) where {T, TA, TB}
    @inbounds td = tiles[Int(blockIdx().x)]
    @inbounds d = descs[Int(td.desc_idx)]
    tx, ty = Int(threadIdx().x), Int(threadIdx().y)
    m, n, k = Int(d.m), Int(d.n), Int(d.k)
    lda, ldb, ldc = Int(d.lda), Int(d.ldb), Int(d.ldc)
    offA, offB, offC = Int(d.offA), Int(d.offB), Int(d.offC)
    m0, n0 = Int(td.m0), Int(td.n0)
    row, col = m0 + tx, n0 + ty
    sA = CuStaticSharedArray(T, (16, 17)); sB = CuStaticSharedArray(T, (16, 17))
    # Invariant: sA[r, q] = op(A)[m0 + r, p0 + q] and sB[q, c] = op(B)[p0 + q, n0 + c].
    # Loads are coalesced along `tx` for every (TA, TB): transposed operands read the raw
    # (k × m) / (n × k) slab with `tx` along the contiguous dim and store transposed into shared memory.
    # Hoisted linear indices advance by one 16-wide k-slab per iteration and are only dereferenced
    # under their bounds guard.
    if TA  # thread loads A_raw[p0 + tx, m0 + ty] -> sA[ty, tx]
        idxA, stepA, validA = offA + tx + (m0 + ty - 1) * lda, 16, (m0 + ty) <= m
    else   # thread loads A[row, p0 + ty] -> sA[tx, ty]
        idxA, stepA, validA = offA + row + (ty - 1) * lda, 16 * lda, row <= m
    end
    if TB  # thread loads B_raw[n0 + tx, p0 + ty] -> sB[ty, tx]
        idxB, stepB, validB = offB + n0 + tx + (ty - 1) * ldb, 16 * ldb, (n0 + tx) <= n
    else   # thread loads B[p0 + tx, col] -> sB[tx, ty]
        idxB, stepB, validB = offB + tx + (col - 1) * ldb, 16, col <= n
    end
    acc, p0 = zero(T), 0
    while p0 < k
        if TA
            if validA && p0 + tx <= k
                @inbounds sA[ty, tx] = conj(baseA[idxA])
            else
                @inbounds sA[ty, tx] = zero(T)
            end
        else
            if validA && p0 + ty <= k
                @inbounds sA[tx, ty] = baseA[idxA]
            else
                @inbounds sA[tx, ty] = zero(T)
            end
        end
        if TB
            if validB && p0 + ty <= k
                @inbounds sB[ty, tx] = conj(baseB[idxB])
            else
                @inbounds sB[ty, tx] = zero(T)
            end
        else
            if validB && p0 + tx <= k
                @inbounds sB[tx, ty] = baseB[idxB]
            else
                @inbounds sB[tx, ty] = zero(T)
            end
        end
        sync_threads()
        @inbounds begin
            Base.Cartesian.@nexprs 16 q -> (acc = muladd(sA[tx, q], sB[q, ty], acc))
        end
        sync_threads()
        idxA += stepA
        idxB += stepB
        p0 += 16
    end
    if row <= m && col <= n
        idxC = offC + row + (col - 1) * ldc
        @inbounds baseC[idxC] = zero_β ? (α * acc) : (α * acc + β * baseC[idxC])
    end
    return nothing
end

function _scale_blocks_kernel!(baseC, descs, β::T, zero_β::Bool) where {T}
    @inbounds d = descs[Int(blockIdx().y)]
    (!zero_β && β == one(T)) && return nothing
    m, n, offC, ldc = Int(d.m), Int(d.n), Int(d.offC), Int(d.ldc)
    tot, stride_x = m * n, Int(gridDim().x) * Int(blockDim().x)
    idx = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x) - 1
    while idx < tot
        i, j = idx % m, idx ÷ m
        @inbounds p = offC + i + j * ldc + 1
        @inbounds baseC[p] = zero_β ? zero(T) : β * baseC[p]
        idx += stride_x
    end
    return nothing
end

function _patch_gemm_ptrs_kernel!(
        ptrA, ptrB, ptrC,
        baseA::UInt64, baseB::UInt64, baseC::UInt64,
        descs, count::Int32, esz::UInt64,
    )
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i > count && return nothing
    @inbounds d = descs[i]
    @inbounds ptrA[i] = baseA + UInt64(d.offA) * esz
    @inbounds ptrB[i] = baseB + UInt64(d.offB) * esz
    @inbounds ptrC[i] = baseC + UInt64(d.offC) * esz
    return nothing
end

@inline function _raw_device_vec(a::CuVector{T}) where {T}
    ptr = _raw_cu_ptr(a)
    return CUDA.CuDeviceArray{T, 1, CUDA.CUDACore.AS.Global}(
        reinterpret(Core.LLVMPtr{T, CUDA.CUDACore.AS.Global}, ptr),
        size(a),
        a.maxsize - a.offset,
    )
end

function _execute_gemm_plan!(
        plan::_GemmPlan,
        dataC::CuVector{T}, dataA::CuVector{T}, dataB::CuVector{T},
        α::T, β::T, transA::Bool, transB::Bool,
    ) where {T <: _GEMM_SUPPORTED_T}
    has_singles = !isempty(plan.singles)
    has_batched = plan.large_descs !== nothing && !isempty(plan.buckets)
    has_cublas = has_singles || has_batched
    # Fetch batched pointer scratch and scalar refs BEFORE launching any kernels so a
    # cache miss during CUDA stream capture throws cleanly without recording partial nodes.
    # Singles-only plans need no pointer scratch (direct `cublasGemmEx` with host-computed pointers).
    nl = has_batched ? Int32(length(plan.large_descs)) : Int32(0)
    ps = has_batched ? _get_ptr_scratch(plan.ctx, Int(nl)) : nothing
    α_ref = has_cublas ? _gemm_scalar_ref(plan.ctx, T, α) : nothing
    β_ref = has_cublas ? _gemm_scalar_ref(plan.ctx, T, β) : nothing

    zero_β = iszero(β)
    # Pass cached read-only metadata and strictly per-stream scratch via raw device views/pointers
    # (all pre-synchronized on `_get_alloc_stream`) inside `GC.@preserve` so `CUDACore.take_ownership!`
    # never stamps `Managed.stream = cap_stream` (which would root temporary graph capture streams).
    GC.@preserve plan begin
        if plan.zero_descs !== nothing && (zero_β || β != one(T))
            CUDA.@cuda threads = 256 blocks = (max(1, plan.zero_max_tiles), length(plan.zero_descs)) _scale_blocks_kernel!(
                dataC, _raw_device_vec(plan.zero_descs), β, zero_β,
            )
        end
        if plan.small_descs !== nothing && plan.small_tiles !== nothing
            CUDA.@cuda threads = (16, 16) blocks = length(plan.small_tiles) _grouped_gemm_tile_kernel!(
                dataC, dataA, dataB, _raw_device_vec(plan.small_descs), _raw_device_vec(plan.small_tiles),
                α, β, zero_β, Val(transA), Val(transB),
            )
        end
        if has_cublas
            opA = transA ? CUDA.cuBLAS.CUBLAS_OP_C : CUDA.cuBLAS.CUBLAS_OP_N
            opB = transB ? CUDA.cuBLAS.CUBLAS_OP_C : CUDA.cuBLAS.CUBLAS_OP_N
            ctype, hdl = _gemm_compute_type(T), CUDA.cuBLAS.handle()
            α_ptr = convert(CuPtr{Cvoid}, _raw_cu_ptr(α_ref))
            β_ptr = convert(CuPtr{Cvoid}, _raw_cu_ptr(β_ref))
            GC.@preserve α_ref β_ref dataA dataB dataC ps begin
                baseA_u, baseB_u, baseC_u = UInt64(pointer(dataA)), UInt64(pointer(dataB)), UInt64(pointer(dataC))
                elem_sz = UInt64(sizeof(T))
                if has_batched && ps !== nothing
                    pA, pB, pC = ps.ptrA, ps.ptrB, ps.ptrC
                    GC.@preserve pA pB pC begin
                        CUDA.@cuda threads = min(Int(nl), 256) blocks = cld(Int(nl), 256) _patch_gemm_ptrs_kernel!(
                            _raw_device_vec(pA), _raw_device_vec(pB), _raw_device_vec(pC),
                            baseA_u, baseB_u, baseC_u,
                            _raw_device_vec(plan.large_descs), nl, elem_sz,
                        )
                        bpA, bpB, bpC = UInt64(_raw_cu_ptr(pA)), UInt64(_raw_cu_ptr(pB)), UInt64(_raw_cu_ptr(pC))
                        for b in plan.buckets
                            boff = UInt64(b.start_idx - 1) * UInt64(sizeof(UInt64))
                            CUDA.cuBLAS.cublasGemmBatchedEx(
                                hdl, opA, opB, Cint(b.m), Cint(b.n), Cint(b.k),
                                α_ptr, CuPtr{Ptr{Cvoid}}(bpA + boff), T, Cint(b.lda),
                                CuPtr{Ptr{Cvoid}}(bpB + boff), T, Cint(b.ldb),
                                β_ptr, CuPtr{Ptr{Cvoid}}(bpC + boff), T, Cint(b.ldc),
                                Cint(b.count), ctype, CUDA.cuBLAS.CUBLAS_GEMM_DEFAULT,
                            )
                        end
                    end
                end
                for d in plan.singles
                    CUDA.cuBLAS.cublasGemmEx(
                        hdl, opA, opB, Cint(d.m), Cint(d.n), Cint(d.k),
                        α_ptr, CuPtr{Cvoid}(baseA_u + UInt64(d.offA) * elem_sz), T, Cint(d.lda),
                        CuPtr{Cvoid}(baseB_u + UInt64(d.offB) * elem_sz), T, Cint(d.ldb),
                        β_ptr, CuPtr{Cvoid}(baseC_u + UInt64(d.offC) * elem_sz), T, Cint(d.ldc),
                        ctype, CUDA.cuBLAS.CUBLAS_GEMM_DEFAULT,
                    )
                end
            end
        end
    end
    return nothing
end

function _get_mul_plan(WA, WB, WC, transA::Bool, transB::Bool, ::Type{T}, ctx::CUDA.CuContext)::_GemmPlan where {T}
    key = (:mul, WA, WB, WC, transA, transB, T, _gemm_ctx_id(ctx))
    st = CUDA.stream()
    capturing = _is_gemm_capturing()
    sid = _gemm_stream_id(st)
    hit = lock(_MPSKIT_GEMM_LOCK) do
        p = get(_MPSKIT_GEMM_CACHE, key, nothing)
        if p !== nothing && CUDA.CUDACore.isvalid(p.ctx)
            p.last_used = _next_gemm_tick_locked!()
            capturing && _pin_shared_entry_locked!(p, st, sid)
            return p
        end
        return nothing
    end
    hit !== nothing && return hit
    capturing && throw(
        ErrorException("MPSKit: GEMM mul plan cache miss during CUDA stream capture (warm up outside capture first)")
    )
    bsA, bsB, bsC = TensorKit.blockstructure(WA), TensorKit.blockstructure(WB), TensorKit.blockstructure(WC)
    descs = GemmBlockDesc[]
    for (c, ((mC, nC), rC)) in pairs(bsC)
        (mC == 0 || nC == 0) && continue
        offC = Int64(first(rC) - 1)
        if haskey(bsA, c) && haskey(bsB, c)
            (mAp, nAp), rA = bsA[c]
            (mBp, nBp), rB = bsB[c]
            kA = transA ? mAp : nAp
            if kA == 0
                push!(descs, GemmBlockDesc(0, 0, offC, Int32(mC), Int32(nC), Int32(0), Int32(1), Int32(1), Int32(mC)))
            else
                push!(descs, GemmBlockDesc(Int64(first(rA) - 1), Int64(first(rB) - 1), offC, Int32(mC), Int32(nC), Int32(kA), Int32(max(1, mAp)), Int32(max(1, mBp)), Int32(mC)))
            end
        else
            push!(descs, GemmBlockDesc(0, 0, offC, Int32(mC), Int32(nC), Int32(0), Int32(1), Int32(1), Int32(mC)))
        end
    end
    plan = _build_gemm_plan(descs, ctx)
    T <: _GEMM_SUPPORTED_T && _ensure_gemm_scalars_seeded!(ctx, T)
    _drain_retired_streams!()
    return _cache_gemm_plan!(key, plan)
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

function _get_mul_front_plan(WA, WB, WC, transA::Bool, ::Type{T}, ctx::CUDA.CuContext)::_GemmPlan where {T}
    key = (:front, WA, WB, WC, transA, T, _gemm_ctx_id(ctx))
    st = CUDA.stream()
    capturing = _is_gemm_capturing()
    sid = _gemm_stream_id(st)
    hit = lock(_MPSKIT_GEMM_LOCK) do
        p = get(_MPSKIT_GEMM_CACHE, key, nothing)
        if p !== nothing && CUDA.CUDACore.isvalid(p.ctx)
            p.last_used = _next_gemm_tick_locked!()
            capturing && _pin_shared_entry_locked!(p, st, sid)
            return p
        end
        return nothing
    end
    hit !== nothing && return hit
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
    plan = _build_gemm_plan(descs, ctx; supported)
    supported && T <: _GEMM_SUPPORTED_T && _ensure_gemm_scalars_seeded!(ctx, T)
    _drain_retired_streams!()
    return _cache_gemm_plan!(key, plan)
end

@inline function _cu_buffers_overlap(a::CuVector{Ta}, b::CuVector{Tb})::Bool where {Ta, Tb}
    (isempty(a) || isempty(b)) && return false
    Base.mightalias(a, b) || return false
    pa = UInt64(_raw_cu_ptr(a))
    pb = UInt64(_raw_cu_ptr(b))
    ea = pa + UInt64(length(a)) * UInt64(sizeof(Ta))
    eb = pb + UInt64(length(b)) * UInt64(sizeof(Tb))
    return (pa < eb) && (pb < ea)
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
    dataC, dataA, dataB = _cu_data(tC), _cu_data(tA), _cu_data(tB)
    (_cu_buffers_overlap(dataC, dataA) || _cu_buffers_overlap(dataC, dataB)) &&
        throw(ArgumentError("_gpu_mul! does not support aliased output and input buffers"))
    did = _gemm_device_id(dataC)
    (did == _gemm_device_id(dataA) && did == _gemm_device_id(dataB)) ||
        throw(ArgumentError("_gpu_mul! inputs must reside on the same GPU device"))
    if tC isa _CuAdjDenseTensor
        _gpu_mul!(parent(tC), adjoint(tB), adjoint(tA), conj(MPSKit._blasscalar(α)), conj(MPSKit._blasscalar(β)))
        return tC
    end
    transA = tA isa _CuAdjDenseTensor
    transB = tB isa _CuAdjDenseTensor
    WA = transA ? space(parent(tA)) : space(tA)
    WB = transB ? space(parent(tB)) : space(tB)
    _with_gemm_dev(did) do
        plan = _get_mul_plan(WA, WB, space(tC), transA, transB, T, _cuda_ctx())
        _execute_gemm_plan!(plan, dataC, dataA, dataB, _gemm_scalar(T, α), _gemm_scalar(T, β), transA, transB)
    end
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
            plan = _get_mul_front_plan(WA, space(tB), space(tC), transA, T, _cuda_ctx())
            plan.supported || return false
            _execute_gemm_plan!(plan, dataC, dataA, dataB, _gemm_scalar(T, α), _gemm_scalar(T, β), transA, false)
            return true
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
