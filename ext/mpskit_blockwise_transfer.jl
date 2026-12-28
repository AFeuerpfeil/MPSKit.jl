# -----------------------------------------------------------------------------
# Fast Cached-Plan GPU Blockwise MPO Transfer (Graded Bosonic UniqueFusion)
# -----------------------------------------------------------------------------
# Eliminates the three bottlenecks of the generic `@tensor` blockwise path on GPU:
# 1. Per-subblock `@cuda` copy launches (zero slicing of `x`/`v`, `A`, `O`, `Ab`).
# 2. Physical-leg splitting & redundant `TensorKit` 4D permutations (`64–128` calls
#    and repeated full-size `1.0v` `y_tmp` permutes on `transfer_left!`).
# 3. Hundreds of per-chunk `cuMemAllocFromPoolAsync`/`cuMemFreeAsync` calls and
#    host-side space/fusion-tree/contraction-plan recomputation.
#
# Instead:
# - Partitions the outer domain bond (`Vm3` for `:left`, `V5` for `:right`) into `K`
#   balanced contiguous chunks (slicing heavy sectors along their degeneracy index when
#   needed so every chunk has weight `≈ 1/K` up to `K = 64`), writing directly into
#   disjoint output slices of `y` on `:left`.
# - Allocates a single flat scratch buffer (`O_p` + two ping-pong intermediate slots)
#   via `_alloc_cu_temp` (1 alloc/free per call, or 0 under `CUDABufferAllocator` during
#   CUDA Graph capture). `A_C_p`/`Ab_C_p` is permuted per chunk directly into the idle
#   ping-pong slot (`off_b2` on `:left`, `off_b1` on `:right`), so `scratch_len` scales as
#   `align(dim(O)) + 2 * align(max_c max(dim(M_c), dim(T_c))) ≈ dim(O) + (2*d/K)*v`.
# - Executes each chunk via 3 cached `TensorKitCUDAExt._GemmPlan` / grouped-32 GEMM calls
#   and coalesced warp-tiled batched permute kernels (leg 1 stays stride-1 in all large
#   permutes), with budget capping and 2×-chunk OOM retry on `OutOfGPUMemoryError`.

const _BW_ALIGN_ELEMS = Int64(256)
const _BW_PERM_MAX_BLOCKS = 2048
const _BW_PLAN_CACHE_CAP = 64
const _BW_GEMM_TILE = 32
const _BW_GEMM_MAX_TILES_PER_PLAN = 16384
# Route small/medium blocks into our single-launch 32×32 register-tiled grouped GEMM
# kernel instead of separate `cublasGemmEx` calls (avoiding ~8–14 µs per-block host+device
# launch latency and cuBLAS `splitKreduce` / `cgemm_largek` overhead).
# Larger blocks (high arithmetic intensity / DMMA Tensor Core regime for F64) stay in
# `TensorKitCUDAExt`'s `_GemmPlan` (`cublasGemmBatchedEx` / `cublasGemmEx`).
@inline _bw_use_grouped_32(::Type{T}, vol::Int64, m::Int, n::Int, k::Int) where {T <: Union{Float32, ComplexF32}} =
    vol <= Int64(8_388_608) || (min(m, n, k) <= 32 && vol <= Int64(33_554_432)) || (max(m, n, k) <= 64)
@inline _bw_use_grouped_32(::Type{T}, vol::Int64, m::Int, n::Int, k::Int) where {T <: Union{Float64, ComplexF64}} =
    vol <= Int64(4_194_304) || (min(m, n, k) <= 32 && vol <= Int64(16_777_216)) || (max(m, n, k) <= 64)

struct _BwGemmTile
    desc_idx::Int32
    m0::Int32
    n0::Int32
end

struct _BwGemmPlan{P <: TensorKit.AbstractGemmPlan}
    descs32::Union{Nothing, CuVector{GemmBlockDesc}}
    tiles32::Union{Nothing, CuVector{_BwGemmTile}}
    ntiles32::Int
    cu_plan::P  # remaining large/batched/zero-k blocks via `TensorKitCUDAExt`
end

function _free_bw_gemm_plan!(p::_BwGemmPlan)::Nothing
    p.descs32 !== nothing && _safe_unsafe_free!(p.descs32)
    p.tiles32 !== nothing && _safe_unsafe_free!(p.tiles32)
    _free_gemm_plan!(p.cu_plan)
    return nothing
end

function _build_bw_gemm_plan(host_descs::Vector{GemmBlockDesc}, ::Type{T}, ctx::CUDA.CuContext)::_BwGemmPlan where {T}
    g32_h = GemmBlockDesc[]
    tiles_h = _BwGemmTile[]
    rest_h = GemmBlockDesc[]
    for d in host_descs
        (d.m == 0 || d.n == 0) && continue
        if d.k == 0
            push!(rest_h, d)
            continue
        end
        m, n, k = Int(d.m), Int(d.n), Int(d.k)
        vol = Int64(m) * Int64(n) * Int64(k)
        tm = cld(m, _BW_GEMM_TILE)
        tn = cld(n, _BW_GEMM_TILE)
        nt = tm * tn
        if _bw_use_grouped_32(T, vol, m, n, k) && nt <= 2048 && length(tiles_h) + nt <= _BW_GEMM_MAX_TILES_PER_PLAN
            push!(g32_h, d)
            di = Int32(length(g32_h))
            for n0 in 0:_BW_GEMM_TILE:(n - 1), m0 in 0:_BW_GEMM_TILE:(m - 1)
                push!(tiles_h, _BwGemmTile(di, Int32(m0), Int32(n0)))
            end
        else
            push!(rest_h, d)
        end
    end
    d32, t32 = if isempty(tiles_h)
        (nothing, nothing)
    else
        _alloc_on_helper_stream(ctx) do
            (TensorKit.upload_uncached(CuVector, g32_h), TensorKit.upload_uncached(CuVector, tiles_h))
        end
    end
    cu_plan = _build_gemm_plan(rest_h, ctx)
    return _BwGemmPlan(d32, t32, length(tiles_h), cu_plan)
end

# 32×32 output-tile, BK=16, 2×2 register-blocked grouped GEMM (`threads = (16, 16)`).
# Supports arbitrary heterogeneous `(m, n, k, lda, ldb, ldc)` blocks in a single launch,
# coalesced loads/stores for all `(TA, TB)`, padded shared memory (zero bank conflicts),
# and NaN-safe overwrite when `ZeroBeta == true`.
function _bw_grouped_gemm_32x32_kernel!(
        baseC::CuDeviceVector{T}, baseA::CuDeviceVector{T}, baseB::CuDeviceVector{T},
        descs::CuDeviceVector{GemmBlockDesc}, tiles::CuDeviceVector{_BwGemmTile},
        α::T, β::T, ::Val{ZeroBeta}, ::Val{TA}, ::Val{TB},
    ) where {T, ZeroBeta, TA, TB}
    @inbounds td = tiles[Int32(blockIdx().x)]
    @inbounds d = descs[td.desc_idx]
    tx = Int(threadIdx().x)
    ty = Int(threadIdx().y)
    m, n, k = Int(d.m), Int(d.n), Int(d.k)
    lda, ldb, ldc = Int64(d.lda), Int64(d.ldb), Int64(d.ldc)
    offA, offB, offC = d.offA, d.offB, d.offC
    m0, n0 = Int(td.m0), Int(td.n0)
    r0, r1 = m0 + tx, m0 + tx + 16
    c0, c1 = n0 + ty, n0 + ty + 16

    sA = CuStaticSharedArray(T, (33, 16))
    sB = CuStaticSharedArray(T, (17, 32))
    z = zero(T)
    acc00 = z; acc10 = z; acc01 = z; acc11 = z

    if TA
        am0 = m0 + ty; am1 = am0 + 16
        va0 = am0 <= m; va1 = am1 <= m
        idxA0 = offA + Int64(tx) + Int64(am0 - 1) * lda
        idxA1 = idxA0 + Int64(16) * lda
        stepA = Int64(16)
    else
        va0 = r0 <= m; va1 = r1 <= m
        idxA0 = offA + Int64(r0) + Int64(ty - 1) * lda
        idxA1 = idxA0 + Int64(16)
        stepA = Int64(16) * lda
    end
    if TB
        bn0 = n0 + tx; bn1 = bn0 + 16
        vb0 = bn0 <= n; vb1 = bn1 <= n
        idxB0 = offB + Int64(bn0) + Int64(ty - 1) * ldb
        idxB1 = idxB0 + Int64(16)
        stepB = Int64(16) * ldb
    else
        vb0 = c0 <= n; vb1 = c1 <= n
        idxB0 = offB + Int64(tx) + Int64(c0 - 1) * ldb
        idxB1 = idxB0 + Int64(16) * ldb
        stepB = Int64(16)
    end

    p0 = 0
    while p0 < k
        if TA
            vk = p0 + tx <= k
            @inbounds sA[ty, tx] = (va0 & vk) ? conj(baseA[idxA0]) : z
            @inbounds sA[ty + 16, tx] = (va1 & vk) ? conj(baseA[idxA1]) : z
        else
            vk = p0 + ty <= k
            @inbounds sA[tx, ty] = (va0 & vk) ? baseA[idxA0] : z
            @inbounds sA[tx + 16, ty] = (va1 & vk) ? baseA[idxA1] : z
        end
        if TB
            vk = p0 + ty <= k
            @inbounds sB[ty, tx] = (vb0 & vk) ? conj(baseB[idxB0]) : z
            @inbounds sB[ty, tx + 16] = (vb1 & vk) ? conj(baseB[idxB1]) : z
        else
            vk = p0 + tx <= k
            @inbounds sB[tx, ty] = (vb0 & vk) ? baseB[idxB0] : z
            @inbounds sB[tx, ty + 16] = (vb1 & vk) ? baseB[idxB1] : z
        end
        CUDA.sync_threads()
        @inbounds Base.Cartesian.@nexprs 16 q -> begin
            a0 = sA[tx, q]
            a1 = sA[tx + 16, q]
            b0 = sB[q, ty]
            b1 = sB[q, ty + 16]
            acc00 = muladd(a0, b0, acc00)
            acc10 = muladd(a1, b0, acc10)
            acc01 = muladd(a0, b1, acc01)
            acc11 = muladd(a1, b1, acc11)
        end
        CUDA.sync_threads()
        idxA0 += stepA; idxA1 += stepA
        idxB0 += stepB; idxB1 += stepB
        p0 += 16
    end

    vr0 = r0 <= m; vr1 = r1 <= m
    if c0 <= n
        base0 = offC + Int64(r0) + Int64(c0 - 1) * ldc
        if vr0
            @inbounds baseC[base0] = ZeroBeta ? (α * acc00) : muladd(α, acc00, β * baseC[base0])
        end
        if vr1
            @inbounds baseC[base0 + Int64(16)] = ZeroBeta ? (α * acc10) : muladd(α, acc10, β * baseC[base0 + Int64(16)])
        end
    end
    if c1 <= n
        base1 = offC + Int64(r0) + Int64(c1 - 1) * ldc
        if vr0
            @inbounds baseC[base1] = ZeroBeta ? (α * acc01) : muladd(α, acc01, β * baseC[base1])
        end
        if vr1
            @inbounds baseC[base1 + Int64(16)] = ZeroBeta ? (α * acc11) : muladd(α, acc11, β * baseC[base1 + Int64(16)])
        end
    end
    return nothing
end

@inline function _execute_bw_gemm_plan!(
        p::_BwGemmPlan, dataC::CuVector{T}, dataA::CuVector{T}, dataB::CuVector{T},
        α::T, β::T, ::Val{TA}, ::Val{TB},
    )::Nothing where {T <: _GEMM_SUPPORTED_T, TA, TB}
    if p.ntiles32 > 0
        GC.@preserve p begin
            d_dev = TensorKit.raw_device_vec(p.descs32)
            t_dev = TensorKit.raw_device_vec(p.tiles32)
            if iszero(β)
                CUDA.@cuda threads = (16, 16) blocks = p.ntiles32 _bw_grouped_gemm_32x32_kernel!(
                    dataC, dataA, dataB, d_dev, t_dev, α, β, Val(true), Val(TA), Val(TB),
                )
            else
                CUDA.@cuda threads = (16, 16) blocks = p.ntiles32 _bw_grouped_gemm_32x32_kernel!(
                    dataC, dataA, dataB, d_dev, t_dev, α, β, Val(false), Val(TA), Val(TB),
                )
            end
        end
    end
    cp = p.cu_plan
    if cp.zero_descs !== nothing || cp.small_descs !== nothing || !isempty(cp.singles) || (cp.large_descs !== nothing && !isempty(cp.buckets))
        _execute_gemm_plan!(cp, dataC, dataA, dataB, α, β, TA, TB)
    end
    return nothing
end

@inline _bw_align(n::Int64)::Int64 = (n + _BW_ALIGN_ELEMS - Int64(1)) & ~(_BW_ALIGN_ELEMS - Int64(1))

struct _BwPerm3Desc
    off_dst::Int64
    off_src::Int64
    n1::Int32
    n2::Int32
    n3::Int32
    n1_tiles::Int32
    total_warps::Int32
    ds1::Int64
    ds2::Int64
    ds3::Int64
    ss1::Int64
    ss2::Int64
    ss3::Int64
    coeff::Int8
end

struct _BwPerm4Desc
    off_dst::Int64
    off_src::Int64
    n1::Int32
    n2::Int32
    n3::Int32
    n4::Int32
    n23::Int32
    n1_tiles::Int32
    total_warps::Int32
    ds1::Int64
    ds2::Int64
    ds3::Int64
    ds4::Int64
    ss1::Int64
    ss2::Int64
    ss3::Int64
    ss4::Int64
    coeff::Int8
end

struct _BwPermTile
    desc_idx::Int32
    slice_idx::Int32
    num_slices::Int32
end

struct _BwPermPlan{D}
    descs::Union{Nothing, CuVector{D}}
    tiles::Union{Nothing, CuVector{_BwPermTile}}
    nblocks::Int
end

_empty_perm_plan(::Type{D}) where {D} = _BwPermPlan{D}(nothing, nothing, 0)

function _free_perm_plan!(p::_BwPermPlan)::Nothing
    p.descs !== nothing && _safe_unsafe_free!(p.descs)
    p.tiles !== nothing && _safe_unsafe_free!(p.tiles)
    return nothing
end

# Assign up to `_BW_PERM_MAX_BLOCKS` (32×8 = 8-warp) threadblocks proportionally to each
# subblock's warp count so tiny subblocks get 1 block and huge subblocks saturate the GPU,
# while metadata stays strictly bounded (~24 KiB) regardless of tensor size.
function _build_perm_tiles(warp_counts::Vector{Int32})::Vector{_BwPermTile}
    total_w = Int64(0)
    nonempty = 0
    for w in warp_counts
        if w > 0
            total_w += Int64(w)
            nonempty += 1
        end
    end
    nonempty == 0 && return _BwPermTile[]
    budget = max(_BW_PERM_MAX_BLOCKS, nonempty)
    tiles = _BwPermTile[]
    sizehint!(tiles, min(budget + nonempty, 4096))
    for (idx, w) in enumerate(warp_counts)
        w <= 0 && continue
        max_b = Int(cld(w, Int32(8)))
        nb = clamp(Int(round(Int64, Float64(budget) * Float64(w) / Float64(total_w))), 1, max_b)
        di = Int32(idx)
        ns = Int32(nb)
        for s in Int32(0):(ns - Int32(1))
            push!(tiles, _BwPermTile(di, s, ns))
        end
    end
    return tiles
end

function _bw_perm3_kernel!(
        dst::CuDeviceVector{T}, src::CuDeviceVector{T},
        descs::CuDeviceVector{_BwPerm3Desc}, tiles::CuDeviceVector{_BwPermTile},
        α::T, β::T, ::Val{ZeroBeta}, ::Val{UnitAlpha},
    ) where {T, ZeroBeta, UnitAlpha}
    @inbounds tile = tiles[Int32(blockIdx().x)]
    @inbounds d = descs[tile.desc_idx]
    tx = Int32(threadIdx().x) - Int32(1)
    ty = Int32(threadIdx().y) - Int32(1)
    w = tile.slice_idx * Int32(8) + ty
    w_stride = tile.num_slices * Int32(8)
    n1 = d.n1
    n2 = d.n2
    n1_tiles = d.n1_tiles
    total_warps = d.total_warps
    ds1, ds2, ds3 = d.ds1, d.ds2, d.ds3
    ss1, ss2, ss3 = d.ss1, d.ss2, d.ss3
    od = d.off_dst + Int64(1)
    os = d.off_src + Int64(1)
    neg = d.coeff < Int8(0)
    unit_s1 = (ds1 == Int64(1)) & (ss1 == Int64(1))
    while w < total_warps
        u_w = reinterpret(UInt32, w)
        u_nt = reinterpret(UInt32, n1_tiles)
        i1_tile = Int32(u_w % u_nt)
        i_out = reinterpret(UInt32, Int32(u_w ÷ u_nt))
        u_n2 = reinterpret(UInt32, n2)
        i2 = Int64(i_out % u_n2)
        i3 = Int64(i_out ÷ u_n2)
        i1 = i1_tile * Int32(32) + tx
        if i1 < n1
            i1_64 = Int64(i1)
            di = od + (unit_s1 ? i1_64 : i1_64 * ds1) + i2 * ds2 + i3 * ds3
            si = os + (unit_s1 ? i1_64 : i1_64 * ss1) + i2 * ss2 + i3 * ss3
            @inbounds v = src[si]
            if neg
                v = -v
            end
            if UnitAlpha
                if ZeroBeta
                    @inbounds dst[di] = v
                else
                    @inbounds dst[di] = muladd(β, dst[di], v)
                end
            else
                if ZeroBeta
                    @inbounds dst[di] = α * v
                else
                    @inbounds dst[di] = muladd(α, v, β * dst[di])
                end
            end
        end
        w += w_stride
    end
    return nothing
end

function _bw_perm4_kernel!(
        dst::CuDeviceVector{T}, src::CuDeviceVector{T},
        descs::CuDeviceVector{_BwPerm4Desc}, tiles::CuDeviceVector{_BwPermTile},
    ) where {T}
    @inbounds tile = tiles[Int32(blockIdx().x)]
    @inbounds d = descs[tile.desc_idx]
    tx = Int32(threadIdx().x) - Int32(1)
    ty = Int32(threadIdx().y) - Int32(1)
    w = tile.slice_idx * Int32(8) + ty
    w_stride = tile.num_slices * Int32(8)
    n1 = d.n1
    n2 = d.n2
    n23 = d.n23
    n1_tiles = d.n1_tiles
    total_warps = d.total_warps
    ds1, ds2, ds3, ds4 = d.ds1, d.ds2, d.ds3, d.ds4
    ss1, ss2, ss3, ss4 = d.ss1, d.ss2, d.ss3, d.ss4
    od = d.off_dst + Int64(1)
    os = d.off_src + Int64(1)
    neg = d.coeff < Int8(0)
    unit_s1 = (ds1 == Int64(1)) & (ss1 == Int64(1))
    while w < total_warps
        u_w = reinterpret(UInt32, w)
        u_nt = reinterpret(UInt32, n1_tiles)
        i1_tile = Int32(u_w % u_nt)
        i_out = reinterpret(UInt32, Int32(u_w ÷ u_nt))
        u_n23 = reinterpret(UInt32, n23)
        i4 = Int64(i_out ÷ u_n23)
        rem = i_out % u_n23
        u_n2 = reinterpret(UInt32, n2)
        i2 = Int64(rem % u_n2)
        i3 = Int64(rem ÷ u_n2)
        i1 = i1_tile * Int32(32) + tx
        if i1 < n1
            i1_64 = Int64(i1)
            di = od + (unit_s1 ? i1_64 : i1_64 * ds1) + i2 * ds2 + i3 * ds3 + i4 * ds4
            si = os + (unit_s1 ? i1_64 : i1_64 * ss1) + i2 * ss2 + i3 * ss3 + i4 * ss4
            @inbounds v = src[si]
            @inbounds dst[di] = neg ? -v : v
        end
        w += w_stride
    end
    return nothing
end

@inline function _launch_bw_perm3!(
        dst::CuVector{T}, src::CuVector{T}, plan::_BwPermPlan{_BwPerm3Desc},
        α::T, β::T,
    )::Nothing where {T}
    plan.nblocks == 0 && return nothing
    zero_β = iszero(β)
    unit_α = (α == one(T))
    GC.@preserve plan begin
        d_dev = TensorKit.raw_device_vec(plan.descs)
        t_dev = TensorKit.raw_device_vec(plan.tiles)
        if unit_α && zero_β
            CUDA.@cuda threads = (32, 8) blocks = plan.nblocks _bw_perm3_kernel!(
                dst, src, d_dev, t_dev, α, β, Val(true), Val(true),
            )
        elseif unit_α
            CUDA.@cuda threads = (32, 8) blocks = plan.nblocks _bw_perm3_kernel!(
                dst, src, d_dev, t_dev, α, β, Val(false), Val(true),
            )
        elseif zero_β
            CUDA.@cuda threads = (32, 8) blocks = plan.nblocks _bw_perm3_kernel!(
                dst, src, d_dev, t_dev, α, β, Val(true), Val(false),
            )
        else
            CUDA.@cuda threads = (32, 8) blocks = plan.nblocks _bw_perm3_kernel!(
                dst, src, d_dev, t_dev, α, β, Val(false), Val(false),
            )
        end
    end
    return nothing
end

@inline function _launch_bw_perm4!(
        dst::CuVector{T}, src::CuVector{T}, plan::_BwPermPlan{_BwPerm4Desc},
    )::Nothing where {T}
    plan.nblocks == 0 && return nothing
    GC.@preserve plan begin
        CUDA.@cuda threads = (32, 8) blocks = plan.nblocks _bw_perm4_kernel!(
            dst, src, TensorKit.raw_device_vec(plan.descs), TensorKit.raw_device_vec(plan.tiles),
        )
    end
    return nothing
end

@inline function _bw_coeff_i8(c)::Union{Nothing, Int8}
    isreal(c) || return nothing
    r = real(c)
    r == 1 && return Int8(1)
    r == -1 && return Int8(-1)
    return nothing
end

@inline function _bw_homspace_leg(V::TensorKit.HomSpace, i::Int)
    n1 = length(codomain(V))
    return i <= n1 ? codomain(V)[i] : domain(V)[i - n1]'
end

function _bw_permute_homspace(V::TensorKit.HomSpace, p1::Tuple, p2::Tuple)
    cod = reduce(⊗, map(i -> _bw_homspace_leg(V, i), p1))
    dom = reduce(⊗, map(i -> _bw_homspace_leg(V, i)', p2))
    return cod ← dom
end

function _append_perm3_descs!(
        descs::Vector{_BwPerm3Desc}, warps::Vector{Int32},
        V_iter, sbs_src, sbs_dst, p::TensorOperations.Index2Tuple,
        off_dst_base::Int64, off_src_base::Int64;
        src_leg3_offs::Union{Nothing, Dict} = nothing,
        dst_leg3_offs::Union{Nothing, Dict} = nothing,
    )::Bool
    perm = (p[1]..., p[2]...)
    for (f1, f2) in fusiontrees(V_iter)
        haskey(sbs_src, (f1, f2)) || continue
        (fd1, fd2), coeff = TensorKit.permute((f1, f2), p)
        ci = _bw_coeff_i8(coeff)
        ci === nothing && return false
        haskey(sbs_dst, (fd1, fd2)) || return false
        sz_s, str_s, off_s = sbs_src[(f1, f2)]
        sz_d, str_d, off_d = sbs_dst[(fd1, fd2)]
        src_off_extra = Int64(0)
        dst_off_extra = Int64(0)
        if src_leg3_offs !== nothing
            q3 = length(f2.uncoupled) == 1 ? f2.uncoupled[1] : f2.uncoupled[end]
            col_off = get(src_leg3_offs, q3, 0)
            n1, n2, n3 = Int64(sz_d[1]), Int64(sz_d[2]), Int64(sz_d[3])
            (n1 == 0 || n2 == 0 || n3 == 0) && continue
            (sz_s[perm[1]] == n1 && sz_s[perm[2]] == n2 && col_off >= 0 && col_off + n3 <= sz_s[perm[3]]) || return false
            src_off_extra = Int64(col_off) * Int64(str_s[perm[3]])
        elseif dst_leg3_offs !== nothing
            q3 = length(fd2.uncoupled) == 1 ? fd2.uncoupled[1] : fd2.uncoupled[end]
            col_off = get(dst_leg3_offs, q3, 0)
            n1, n2, n3 = Int64(sz_s[perm[1]]), Int64(sz_s[perm[2]]), Int64(sz_s[perm[3]])
            (n1 == 0 || n2 == 0 || n3 == 0) && continue
            (sz_d[1] == n1 && sz_d[2] == n2 && col_off >= 0 && col_off + n3 <= sz_d[3]) || return false
            dst_off_extra = Int64(col_off) * Int64(str_d[3])
        else
            n1, n2, n3 = Int64(sz_d[1]), Int64(sz_d[2]), Int64(sz_d[3])
            (n1 == 0 || n2 == 0 || n3 == 0) && continue
            (sz_s[perm[1]] == n1 && sz_s[perm[2]] == n2 && sz_s[perm[3]] == n3) || return false
        end
        n1_tiles = cld(n1, Int64(32))
        tw = n1_tiles * n2 * n3
        (n1 <= typemax(Int32) && n2 <= typemax(Int32) && n3 <= typemax(Int32) && tw <= typemax(Int32)) || return false
        push!(descs, _BwPerm3Desc(
            off_dst_base + Int64(off_d) + dst_off_extra,
            off_src_base + Int64(off_s) + src_off_extra,
            Int32(n1), Int32(n2), Int32(n3), Int32(n1_tiles), Int32(tw),
            Int64(str_d[1]), Int64(str_d[2]), Int64(str_d[3]),
            Int64(str_s[perm[1]]), Int64(str_s[perm[2]]), Int64(str_s[perm[3]]),
            ci,
        ))
        push!(warps, Int32(tw))
    end
    return true
end

function _append_perm4_descs!(
        descs::Vector{_BwPerm4Desc}, warps::Vector{Int32},
        V_iter, sbs_src, sbs_dst, p::TensorOperations.Index2Tuple,
        off_dst_base::Int64, off_src_base::Int64,
    )::Bool
    perm = (p[1]..., p[2]...)
    for (f1, f2) in fusiontrees(V_iter)
        haskey(sbs_src, (f1, f2)) || continue
        (fd1, fd2), coeff = TensorKit.permute((f1, f2), p)
        ci = _bw_coeff_i8(coeff)
        ci === nothing && return false
        haskey(sbs_dst, (fd1, fd2)) || return false
        sz_s, str_s, off_s = sbs_src[(f1, f2)]
        sz_d, str_d, off_d = sbs_dst[(fd1, fd2)]
        n1, n2, n3, n4 = Int64(sz_d[1]), Int64(sz_d[2]), Int64(sz_d[3]), Int64(sz_d[4])
        (n1 == 0 || n2 == 0 || n3 == 0 || n4 == 0) && continue
        (sz_s[perm[1]] == n1 && sz_s[perm[2]] == n2 && sz_s[perm[3]] == n3 && sz_s[perm[4]] == n4) || return false
        n23 = n2 * n3
        n1_tiles = cld(n1, Int64(32))
        tw = n1_tiles * n23 * n4
        (n1 <= typemax(Int32) && n2 <= typemax(Int32) && n3 <= typemax(Int32) &&
            n4 <= typemax(Int32) && n23 <= typemax(Int32) && tw <= typemax(Int32)) || return false
        push!(descs, _BwPerm4Desc(
            off_dst_base + Int64(off_d), off_src_base + Int64(off_s),
            Int32(n1), Int32(n2), Int32(n3), Int32(n4), Int32(n23), Int32(n1_tiles), Int32(tw),
            Int64(str_d[1]), Int64(str_d[2]), Int64(str_d[3]), Int64(str_d[4]),
            Int64(str_s[perm[1]]), Int64(str_s[perm[2]]), Int64(str_s[perm[3]]), Int64(str_s[perm[4]]),
            ci,
        ))
        push!(warps, Int32(tw))
    end
    return true
end

function _upload_perm_plan(descs::Vector{D}, warps::Vector{Int32})::_BwPermPlan{D} where {D}
    tiles = _build_perm_tiles(warps)
    isempty(tiles) && return _empty_perm_plan(D)
    return _BwPermPlan{D}(TensorKit.upload_uncached(CuVector, descs), TensorKit.upload_uncached(CuVector, tiles), length(tiles))
end

function _build_block_gemm_descs(
        WA, WB, WC, offA_base::Int64, offB_base::Int64, offC_base::Int64,
        transA::Bool, transB::Bool,
    )::Tuple{Vector{GemmBlockDesc}, Bool}
    bsA = TensorKit.blockstructure(WA)
    bsB = TensorKit.blockstructure(WB)
    bsC = TensorKit.blockstructure(WC)
    descs = GemmBlockDesc[]
    for (c, ((mC, nC), rC)) in pairs(bsC)
        (mC == 0 || nC == 0) && continue
        (mC <= typemax(Int32) && nC <= typemax(Int32)) || return (descs, false)
        offC = offC_base + Int64(first(rC) - 1)
        if haskey(bsA, c) && haskey(bsB, c)
            (mA, nA), rA = bsA[c]
            (mB, nB), rB = bsB[c]
            (mA <= typemax(Int32) && nA <= typemax(Int32) && mB <= typemax(Int32) && nB <= typemax(Int32)) ||
                return (descs, false)
            kA = transA ? mA : nA
            kB = transB ? nB : mB
            mEff = transA ? nA : mA
            nEff = transB ? mB : nB
            if kA > 0 && kB > 0
                (mEff == mC && nEff == nC && kA == kB) || return (descs, false)
                push!(descs, GemmBlockDesc(
                    offA_base + Int64(first(rA) - 1),
                    offB_base + Int64(first(rB) - 1),
                    offC,
                    Int32(mC), Int32(nC), Int32(kA),
                    Int32(max(1, mA)), Int32(max(1, mB)), Int32(max(1, mC)),
                ))
            else
                push!(descs, GemmBlockDesc(Int64(0), Int64(0), offC, Int32(mC), Int32(nC), Int32(0), Int32(1), Int32(1), Int32(max(1, mC))))
            end
        else
            push!(descs, GemmBlockDesc(Int64(0), Int64(0), offC, Int32(mC), Int32(nC), Int32(0), Int32(1), Int32(1), Int32(max(1, mC))))
        end
    end
    return (descs, true)
end

# Optimal contiguous partition of sorted `secs` into at most `max_chunks` balanced chunks
# (minimizing max chunk load via binary search on the answer). Contiguous chunks minimize
# the number of active coupled blocks per chunk and improve L2 cache locality.
function _plan_contiguous_sector_chunks(secs::Vector{I}, weights::Vector{Int}, max_chunks::Int) where {I <: Sector}
    n = length(secs)
    n == 0 && return Vector{Vector{I}}()
    k = clamp(max_chunks, 1, n)
    w = [max(Int64(weights[i]), Int64(1)) for i in 1:n]
    lo = maximum(w)
    hi = sum(w)
    while lo < hi
        mid = lo + ((hi - lo) >>> 1)
        cnt = 1
        acc = Int64(0)
        for wi in w
            if acc + wi > mid
                cnt += 1
                acc = wi
            else
                acc += wi
            end
        end
        if cnt <= k
            hi = mid
        else
            lo = mid + Int64(1)
        end
    end
    chunks = Vector{I}[]
    cur = I[]
    acc = Int64(0)
    for i in 1:n
        if !isempty(cur) && acc + w[i] > lo
            push!(chunks, cur)
            cur = I[]
            acc = Int64(0)
        end
        push!(cur, secs[i])
        acc += w[i]
    end
    isempty(cur) || push!(chunks, cur)
    return chunks
end

function _graded_subspace_from_slices(V::GradedSpace{I}, slices::Vector{Tuple{I, UnitRange{Int}}}) where {I <: Sector}
    du = isdual(V)
    dims_pairs = Pair{I, Int}[(du ? dual(q) : q) => length(r) for (q, r) in slices if !isempty(r)]
    return Vect[I](dims_pairs; dual = du)
end

# Partition sorted sectors of `V` into at most `max_chunks` balanced contiguous chunks,
# slicing heavy sectors along their degeneracy index `1:dim(V, q)` whenever whole-sector
# partitioning cannot achieve within 15% of `total_weight / max_chunks` (e.g. a dominant
# U(1) charge sector holding 30–45% of χ, or `max_chunks > length(secs)` up to K = 64).
# Every sector appears at most once per chunk, and ranges across all chunks partition
# `1:dim(V, q)` exactly.
function _plan_balanced_sector_slices(
        V::GradedSpace{I}, secs::Vector{I}, weights::Vector{Int}, max_chunks::Int,
    )::Vector{Vector{Tuple{I, UnitRange{Int}}}} where {I <: Sector}
    active_secs = I[]
    active_dims = Int[]
    active_w = Int64[]
    for (i, q) in enumerate(secs)
        d = dim(V, q)
        d > 0 || continue
        push!(active_secs, q)
        push!(active_dims, d)
        push!(active_w, max(Int64(weights[i]), Int64(1)))
    end
    isempty(active_secs) && return Vector{Vector{Tuple{I, UnitRange{Int}}}}()
    k = clamp(max_chunks, 1, sum(active_dims))
    if k <= 1
        return [[(q, 1:d) for (q, d) in zip(active_secs, active_dims)]]
    end
    total_w = sum(active_w)
    target = cld(total_w, Int64(k))
    tol_load = Int64(ceil(1.15 * Float64(target)))
    if length(active_secs) >= k && maximum(active_w) <= tol_load
        whole = _plan_contiguous_sector_chunks(active_secs, [Int(w) for w in active_w], k)
        idx_map = Dict{I, Int}(q => i for (i, q) in enumerate(active_secs))
        max_whole = Int64(0)
        for ch in whole
            s = Int64(0)
            for q in ch
                s += active_w[idx_map[q]]
            end
            s > max_whole && (max_whole = s)
        end
        if max_whole <= tol_load
            return [[(q, 1:active_dims[idx_map[q]]) for q in ch] for ch in whole]
        end
    end

    chunks = Vector{Tuple{I, UnitRange{Int}}}[]
    sizehint!(chunks, k)
    rem_w = Float64(total_w)
    rem_k = k
    cur = Tuple{I, UnitRange{Int}}[]
    cur_w = 0.0
    for i in eachindex(active_secs)
        q = active_secs[i]
        d = active_dims[i]
        u = Float64(active_w[i]) / Float64(d)
        lo = 1
        while lo <= d
            if rem_k <= 1
                push!(cur, (q, lo:d))
                dw = Float64(d - lo + 1) * u
                cur_w += dw
                rem_w -= dw
                lo = d + 1
                break
            end
            goal = max(rem_w / Float64(rem_k), u)
            need = goal - cur_w
            if need <= 0.0 && !isempty(cur)
                push!(chunks, cur)
                cur = Tuple{I, UnitRange{Int}}[]
                cur_w = 0.0
                rem_k -= 1
                continue
            end
            avail = d - lo + 1
            take = isempty(cur) ? max(1, Int(floor(need / u + 1.0e-9))) : Int(floor(need / u + 1.0e-9))
            if take <= 0
                push!(chunks, cur)
                cur = Tuple{I, UnitRange{Int}}[]
                cur_w = 0.0
                rem_k -= 1
                continue
            end
            take = min(take, avail)
            hi = lo + take - 1
            push!(cur, (q, lo:hi))
            dw = Float64(take) * u
            cur_w += dw
            rem_w -= dw
            lo = hi + 1
            if hi < d || (cur_w >= goal - 0.5 * u && i < length(active_secs))
                push!(chunks, cur)
                cur = Tuple{I, UnitRange{Int}}[]
                cur_w = 0.0
                rem_k -= 1
            end
        end
    end
    isempty(cur) || push!(chunks, cur)
    return chunks
end

struct _BwChunkPlan{P <: TensorKit.AbstractGemmPlan}
    perm_in::_BwPermPlan{_BwPerm3Desc}   # unused on :left; `v -> v_C_p` on :right
    perm_M::_BwPermPlan{_BwPerm3Desc}    # per-chunk `A_C -> A_C_p` (:left, into off_b2) or `Ab_C -> Ab_C_p` (:right, into off_b1)
    gemm1::_BwGemmPlan{P}
    perm1::_BwPermPlan{_BwPerm4Desc}
    gemm2::_BwGemmPlan{P}
    perm2::_BwPermPlan{_BwPerm4Desc}
    gemm3::_BwGemmPlan{P}
    perm_out::_BwPermPlan{_BwPerm3Desc}  # `y_p_C -> y` on :left; unused on :right
end

mutable struct _BwTransferPlan{C}
    ctx::CUDA.CuContext
    supported::Bool
    scratch_len::Int64
    pre_O::_BwPermPlan{_BwPerm4Desc}
    chunks::Vector{C}
    in_flight::Int
    pinned_for_graph::Bool
    pinned_streams::Union{Nothing, Vector{Tuple{UInt64, WeakRef}}}
    last_used::UInt64
end

function _free_bw_plan!(p::_BwTransferPlan)::Nothing
    p.supported || return nothing
    _free_perm_plan!(p.pre_O)
    for ch in p.chunks
        _free_perm_plan!(ch.perm_in)
        _free_perm_plan!(ch.perm_M)
        _free_bw_gemm_plan!(ch.gemm1)
        _free_perm_plan!(ch.perm1)
        _free_bw_gemm_plan!(ch.gemm2)
        _free_perm_plan!(ch.perm2)
        _free_bw_gemm_plan!(ch.gemm3)
        _free_perm_plan!(ch.perm_out)
    end
    empty!(p.chunks)
    p.supported = false
    return nothing
end

function _is_bw_plan_pinned(p::_BwTransferPlan)::Bool
    p.pinned_for_graph || return false
    ws = p.pinned_streams
    ws === nothing && return true
    any(pair -> _is_stream_live(pair[2]), ws) && return true
    p.pinned_for_graph = false
    p.pinned_streams = nothing
    return false
end

function _pin_bw_plan_locked!(p::_BwTransferPlan, st::CUDA.CuStream, sid::UInt64)::Nothing
    p.pinned_for_graph = true
    ws = p.pinned_streams
    if ws === nothing
        p.pinned_streams = Tuple{UInt64, WeakRef}[(sid, WeakRef(st))]
        return nothing
    end
    filter!(pair -> _is_stream_live(pair[2]), ws)
    any(pair -> (sid != UInt64(0) && pair[1] == sid) || pair[2].value === st, ws) ||
        push!(ws, (sid, WeakRef(st)))
    return nothing
end

function _unpin_bw_plan_stream_locked!(p::_BwTransferPlan, sid::UInt64, stream::Union{Nothing, CUDA.CuStream} = nothing)::Nothing
    (p.pinned_for_graph && p.pinned_streams !== nothing) || return nothing
    ws = p.pinned_streams
    filter!(pair -> TensorKit.is_stream_entry_live_other(pair[1], pair[2], sid, stream), ws)
    if isempty(ws)
        p.pinned_for_graph = false
        p.pinned_streams = nothing
    end
    return nothing
end

const _BW_PLAN_LOCK = ReentrantLock()
const _BW_PLAN_CACHE = Dict{Any, _BwTransferPlan}()
const _BW_PLAN_TICK = Ref{UInt64}(0)

@inline function _next_bw_tick_locked!()::UInt64
    t = _BW_PLAN_TICK[] + UInt64(1)
    _BW_PLAN_TICK[] = t
    return t
end

function _unpin_blockwise_stream!(sid::UInt64, stream::Union{Nothing, CUDA.CuStream} = nothing)::Nothing
    lock(_BW_PLAN_LOCK) do
        for p in values(_BW_PLAN_CACHE)
            _unpin_bw_plan_stream_locked!(p, sid, stream)
        end
    end
    return nothing
end

function _sync_and_free_bw_plans!(victims::Vector{_BwTransferPlan})::Nothing
    isempty(victims) && return nothing
    ctxs = CUDA.CuContext[]
    _collect_valid_ctxs!(ctxs, victims)
    synced = CUDA.CuContext[]
    for ctx in ctxs
        _sync_context!(ctx) && push!(synced, ctx)
    end
    for p in victims
        if _cuda_ctx_isvalid(p.ctx)
            if any(c -> c == p.ctx, synced)
                _with_valid_ctx(() -> _free_bw_plan!(p), p.ctx)
            end
        end
    end
    return nothing
end

function _reclaim_blockwise_plans!(; include_pinned::Bool = false)::Nothing
    victims = _BwTransferPlan[]
    lock(_BW_PLAN_LOCK) do
        for (k, p) in collect(_BW_PLAN_CACHE)
            p.in_flight > 0 && continue
            if !include_pinned && _is_bw_plan_pinned(p)
                continue
            end
            delete!(_BW_PLAN_CACHE, k)
            push!(victims, p)
        end
    end
    _sync_and_free_bw_plans!(victims)
    return nothing
end

function _lookup_bw_plan(key, st::CUDA.CuStream, capturing::Bool, sid::UInt64)::Union{Nothing, _BwTransferPlan}
    return lock(_BW_PLAN_LOCK) do
        p = get(_BW_PLAN_CACHE, key, nothing)
        p === nothing && return nothing
        p.in_flight += 1
        p.last_used = _next_bw_tick_locked!()
        capturing && _pin_bw_plan_locked!(p, st, sid)
        return p
    end
end

function _release_bw_plan!(p::_BwTransferPlan)::Nothing
    lock(_BW_PLAN_LOCK) do
        p.in_flight > 0 && (p.in_flight -= 1)
    end
    return nothing
end

function _cache_bw_plan!(key, plan::_BwTransferPlan)::_BwTransferPlan
    victims = _BwTransferPlan[]
    ret = lock(_BW_PLAN_LOCK) do
        existing = get(_BW_PLAN_CACHE, key, nothing)
        if existing !== nothing
            existing.in_flight += 1
            existing.last_used = _next_bw_tick_locked!()
            push!(victims, plan)
            return existing
        end
        while length(_BW_PLAN_CACHE) >= _BW_PLAN_CACHE_CAP
            evict_k = nothing
            evict_tick = typemax(UInt64)
            for (k, v) in _BW_PLAN_CACHE
                (v.in_flight > 0 || _is_bw_plan_pinned(v)) && continue
                if v.last_used < evict_tick
                    evict_tick = v.last_used
                    evict_k = k
                end
            end
            evict_k === nothing && break
            push!(victims, pop!(_BW_PLAN_CACHE, evict_k))
        end
        plan.in_flight = 1
        plan.last_used = _next_bw_tick_locked!()
        _BW_PLAN_CACHE[key] = plan
        return plan
    end
    _sync_and_free_bw_plans!(victims)
    return ret
end

_unsupported_bw_plan(ctx::CUDA.CuContext) = _BwTransferPlan(
    ctx, false, Int64(0), _empty_perm_plan(_BwPerm4Desc),
    _BwChunkPlan{TensorKit.AbstractGemmPlan}[], 0, false, nothing, UInt64(0),
)

function _build_bw_transfer_plan(
        dir::Symbol, Vy, Vx, VO, VA, VAb, ::Type{T}, k::Int, ctx::CUDA.CuContext,
    )::_BwTransferPlan where {T <: _GEMM_SUPPORTED_T}
    sbs_y = TensorKit.subblockstructure(Vy)
    sbs_x = TensorKit.subblockstructure(Vx)
    sbs_O = TensorKit.subblockstructure(VO)
    sbs_A = TensorKit.subblockstructure(VA)
    sbs_Ab = TensorKit.subblockstructure(VAb)

    if dir === :left
        # y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
        # Chunk outer domain leg `Vm3` (leg -3), slicing heavy sectors along 1:dim(Vm3, q).
        Vm3 = domain(VA)[1]
        secs = MPSKit._sorted_sectors(Vm3)
        weights = MPSKit._outer_sector_weights(Vy, 1, false, secs)
        chunk_list = _plan_balanced_sector_slices(Vm3, secs, weights, k)

        V_Op = _bw_permute_homspace(VO, (1, 3), (2, 4))
        V_A_chunks = Any[]
        V_Ap_chunks = Any[]
        V_T1_chunks = Any[]
        V_T1p_chunks = Any[]
        V_T2p_chunks = Any[]
        V_T2_chunks = Any[]
        V_yp_chunks = Any[]
        V_yc_chunks = Any[]
        col_offs_chunks = Any[]
        max_buf = Int64(0)
        for ch in chunk_list
            Vm3_c = _graded_subspace_from_slices(Vm3, ch)
            V_Ac = codomain(VA) ← Vm3_c
            V_Apc = _bw_permute_homspace(V_Ac, (1,), (2, 3))
            V_T1 = codomain(Vx) ← domain(V_Apc)
            V_T1p = _bw_permute_homspace(V_T1, (1, 4), (2, 3))
            V_T2p = codomain(V_T1p) ← domain(V_Op)
            V_T2 = _bw_permute_homspace(V_T2p, (1, 3), (4, 2))
            V_yp = domain(VAb) ← domain(V_T2)
            V_yc = _bw_permute_homspace(V_yp, (1, 2), (3,))
            dim(V_yc) == 0 && continue
            (domain(Vx) == codomain(V_Apc) && domain(V_T1p) == codomain(V_Op) && codomain(VAb) == codomain(V_T2)) ||
                return _unsupported_bw_plan(ctx)
            has_split = any(pair -> first(pair[2]) != 1 || last(pair[2]) != dim(Vm3, pair[1]), ch)
            col_offs = has_split ? Dict(q => first(r) - 1 for (q, r) in ch) : nothing
            push!(V_A_chunks, V_Ac); push!(V_Ap_chunks, V_Apc)
            push!(V_T1_chunks, V_T1); push!(V_T1p_chunks, V_T1p)
            push!(V_T2p_chunks, V_T2p); push!(V_T2_chunks, V_T2)
            push!(V_yp_chunks, V_yp); push!(V_yc_chunks, V_yc)
            push!(col_offs_chunks, col_offs)
            # `A_c_p` is permuted per chunk into idle ping-pong slot `off_b2` before `gemm1`.
            max_buf = max(
                max_buf,
                Int64(dim(V_Apc)),
                Int64(dim(V_T1)), Int64(dim(V_T1p)), Int64(dim(V_T2p)), Int64(dim(V_T2)), Int64(dim(V_yp)),
            )
        end
        off_O = Int64(0)
        off_b1 = _bw_align(Int64(dim(V_Op)))
        buf_stride = _bw_align(max_buf)
        off_b2 = off_b1 + buf_stride
        total_len = off_b2 + buf_stride

        pre_O_d, pre_O_w = _BwPerm4Desc[], Int32[]
        _append_perm4_descs!(pre_O_d, pre_O_w, VO, sbs_O, TensorKit.subblockstructure(V_Op), ((1, 3), (2, 4)), off_O, Int64(0)) ||
            return _unsupported_bw_plan(ctx)
        chunk_specs = Any[]
        for i in eachindex(V_A_chunks)
            V_Ac, V_Apc = V_A_chunks[i], V_Ap_chunks[i]
            V_T1, V_T1p, V_T2p, V_T2, V_yp = V_T1_chunks[i], V_T1p_chunks[i], V_T2p_chunks[i], V_T2_chunks[i], V_yp_chunks[i]
            col_offs = col_offs_chunks[i]
            pm_d, pm_w = _BwPerm3Desc[], Int32[]
            _append_perm3_descs!(
                pm_d, pm_w, V_Ac, sbs_A, TensorKit.subblockstructure(V_Apc), ((1,), (2, 3)),
                off_b2, Int64(0); src_leg3_offs = col_offs,
            ) || return _unsupported_bw_plan(ctx)
            g1, ok1 = _build_block_gemm_descs(Vx, V_Apc, V_T1, Int64(0), off_b2, off_b1, false, false)
            ok1 || return _unsupported_bw_plan(ctx)
            p1_d, p1_w = _BwPerm4Desc[], Int32[]
            _append_perm4_descs!(p1_d, p1_w, V_T1, TensorKit.subblockstructure(V_T1), TensorKit.subblockstructure(V_T1p), ((1, 4), (2, 3)), off_b2, off_b1) ||
                return _unsupported_bw_plan(ctx)
            g2, ok2 = _build_block_gemm_descs(V_T1p, V_Op, V_T2p, off_b2, off_O, off_b1, false, false)
            ok2 || return _unsupported_bw_plan(ctx)
            p2_d, p2_w = _BwPerm4Desc[], Int32[]
            _append_perm4_descs!(p2_d, p2_w, V_T2p, TensorKit.subblockstructure(V_T2p), TensorKit.subblockstructure(V_T2), ((1, 3), (4, 2)), off_b2, off_b1) ||
                return _unsupported_bw_plan(ctx)
            g3, ok3 = _build_block_gemm_descs(VAb, V_T2, V_yp, Int64(0), off_b2, off_b1, true, false)
            ok3 || return _unsupported_bw_plan(ctx)
            po_d, po_w = _BwPerm3Desc[], Int32[]
            _append_perm3_descs!(
                po_d, po_w, V_yp, TensorKit.subblockstructure(V_yp), sbs_y, ((1, 2), (3,)),
                Int64(0), off_b1; dst_leg3_offs = col_offs,
            ) || return _unsupported_bw_plan(ctx)
            push!(chunk_specs, (nothing, (pm_d, pm_w), g1, (p1_d, p1_w), g2, (p2_d, p2_w), g3, (po_d, po_w)))
        end
    else
        # y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
        # Chunk outer domain leg `V5` (leg 5), slicing heavy sectors along 1:dim(V5, q).
        V5 = domain(Vx)[1]
        secs = MPSKit._sorted_sectors(V5)
        weights = MPSKit._outer_sector_weights(Vx, 1, false, secs)
        chunk_list = _plan_balanced_sector_slices(V5, secs, weights, k)

        V_Op = _bw_permute_homspace(VO, (3, 4), (1, 2))
        V_Ab_chunks = Any[]
        V_Abp_chunks = Any[]
        V_vc_chunks = Any[]
        V_vcp_chunks = Any[]
        V_T1_chunks = Any[]
        V_T1p_chunks = Any[]
        V_T2p_chunks = Any[]
        V_T2_chunks = Any[]
        col_offs_chunks = Any[]
        max_buf = Int64(0)
        for ch in chunk_list
            V5_c = _graded_subspace_from_slices(V5, ch)
            V_vc = codomain(Vx) ← V5_c
            dim(V_vc) == 0 && continue
            V_Abc = codomain(VAb) ← V5_c
            V_Abpc = _bw_permute_homspace(V_Abc, (1,), (2, 3))
            V_vcp = _bw_permute_homspace(V_vc, (1,), (2, 3))
            V_T1 = codomain(VA) ← domain(V_vcp)
            V_T1p = _bw_permute_homspace(V_T1, (1, 4), (2, 3))
            V_T2p = codomain(V_T1p) ← domain(V_Op)
            V_T2 = _bw_permute_homspace(V_T2p, (1, 3), (4, 2))
            (domain(VA) == codomain(V_vcp) && domain(V_T1p) == codomain(V_Op) &&
                domain(V_T2) == domain(V_Abpc) && codomain(V_T2) == codomain(Vy) && codomain(V_Abpc) == domain(Vy)) ||
                return _unsupported_bw_plan(ctx)
            has_split = any(pair -> first(pair[2]) != 1 || last(pair[2]) != dim(V5, pair[1]), ch)
            col_offs = has_split ? Dict(q => first(r) - 1 for (q, r) in ch) : nothing
            push!(V_Ab_chunks, V_Abc); push!(V_Abp_chunks, V_Abpc)
            push!(V_vc_chunks, V_vc); push!(V_vcp_chunks, V_vcp)
            push!(V_T1_chunks, V_T1); push!(V_T1p_chunks, V_T1p)
            push!(V_T2p_chunks, V_T2p); push!(V_T2_chunks, V_T2)
            push!(col_offs_chunks, col_offs)
            # `Ab_c_p` is permuted per chunk into idle ping-pong slot `off_b1` right before `gemm3`.
            max_buf = max(
                max_buf,
                Int64(dim(V_Abpc)),
                Int64(dim(V_vcp)), Int64(dim(V_T1)), Int64(dim(V_T1p)), Int64(dim(V_T2p)), Int64(dim(V_T2)),
            )
        end
        off_O = Int64(0)
        off_b1 = _bw_align(Int64(dim(V_Op)))
        buf_stride = _bw_align(max_buf)
        off_b2 = off_b1 + buf_stride
        total_len = off_b2 + buf_stride

        pre_O_d, pre_O_w = _BwPerm4Desc[], Int32[]
        _append_perm4_descs!(pre_O_d, pre_O_w, VO, sbs_O, TensorKit.subblockstructure(V_Op), ((3, 4), (1, 2)), off_O, Int64(0)) ||
            return _unsupported_bw_plan(ctx)
        chunk_specs = Any[]
        for i in eachindex(V_vc_chunks)
            V_Abc, V_Abpc = V_Ab_chunks[i], V_Abp_chunks[i]
            V_vc, V_vcp = V_vc_chunks[i], V_vcp_chunks[i]
            V_T1, V_T1p, V_T2p, V_T2 = V_T1_chunks[i], V_T1p_chunks[i], V_T2p_chunks[i], V_T2_chunks[i]
            col_offs = col_offs_chunks[i]
            pi_d, pi_w = _BwPerm3Desc[], Int32[]
            _append_perm3_descs!(
                pi_d, pi_w, V_vc, sbs_x, TensorKit.subblockstructure(V_vcp), ((1,), (2, 3)),
                off_b2, Int64(0); src_leg3_offs = col_offs,
            ) || return _unsupported_bw_plan(ctx)
            pm_d, pm_w = _BwPerm3Desc[], Int32[]
            _append_perm3_descs!(
                pm_d, pm_w, V_Abc, sbs_Ab, TensorKit.subblockstructure(V_Abpc), ((1,), (2, 3)),
                off_b1, Int64(0); src_leg3_offs = col_offs,
            ) || return _unsupported_bw_plan(ctx)
            g1, ok1 = _build_block_gemm_descs(VA, V_vcp, V_T1, Int64(0), off_b2, off_b1, false, false)
            ok1 || return _unsupported_bw_plan(ctx)
            p1_d, p1_w = _BwPerm4Desc[], Int32[]
            _append_perm4_descs!(p1_d, p1_w, V_T1, TensorKit.subblockstructure(V_T1), TensorKit.subblockstructure(V_T1p), ((1, 4), (2, 3)), off_b2, off_b1) ||
                return _unsupported_bw_plan(ctx)
            g2, ok2 = _build_block_gemm_descs(V_T1p, V_Op, V_T2p, off_b2, off_O, off_b1, false, false)
            ok2 || return _unsupported_bw_plan(ctx)
            p2_d, p2_w = _BwPerm4Desc[], Int32[]
            _append_perm4_descs!(p2_d, p2_w, V_T2p, TensorKit.subblockstructure(V_T2p), TensorKit.subblockstructure(V_T2), ((1, 3), (4, 2)), off_b2, off_b1) ||
                return _unsupported_bw_plan(ctx)
            g3, ok3 = _build_block_gemm_descs(V_T2, V_Abpc, Vy, off_b2, off_b1, Int64(0), false, true)
            ok3 || return _unsupported_bw_plan(ctx)
            push!(chunk_specs, ((pi_d, pi_w), (pm_d, pm_w), g1, (p1_d, p1_w), g2, (p2_d, p2_w), g3, nothing))
        end
    end

    # Upload all permute metadata on the helper stream (synchronized before returning)
    # so CUDA Graph capture never stamps `Managed.stream = cap_stream`.
    pre_O_plan, perm_plans = _alloc_on_helper_stream(ctx) do
        pO = _upload_perm_plan(pre_O_d, pre_O_w)
        pp = map(chunk_specs) do spec
            pi = spec[1] === nothing ? _empty_perm_plan(_BwPerm3Desc) : _upload_perm_plan(spec[1][1], spec[1][2])
            pm = _upload_perm_plan(spec[2][1], spec[2][2])
            p1 = _upload_perm_plan(spec[4][1], spec[4][2])
            p2 = _upload_perm_plan(spec[6][1], spec[6][2])
            po = spec[8] === nothing ? _empty_perm_plan(_BwPerm3Desc) : _upload_perm_plan(spec[8][1], spec[8][2])
            (pi, pm, p1, p2, po)
        end
        (pO, pp)
    end
    ch_plans = map(eachindex(chunk_specs)) do i
        spec = chunk_specs[i]
        pi, pm, p1, p2, po = perm_plans[i]
        _BwChunkPlan(
            pi,
            pm,
            _build_bw_gemm_plan(spec[3], T, ctx),
            p1,
            _build_bw_gemm_plan(spec[5], T, ctx),
            p2,
            _build_bw_gemm_plan(spec[7], T, ctx),
            po,
        )
    end
    _ensure_gemm_scalars_seeded!(ctx, T)
    _drain_retired_streams!()
    return _BwTransferPlan(ctx, true, total_len, pre_O_plan, ch_plans, 0, false, nothing, UInt64(0))
end

const _BW_OOM_RETRY_COUNT = Ref{Int}(0)

function _acquire_bw_plan(
        dir::Symbol, Vy, Vx, VO, VA, VAb, ::Type{T}, k::Int, ctx::CUDA.CuContext,
        cid::UInt64, st::CUDA.CuStream, capturing::Bool, sid::UInt64,
    )::_BwTransferPlan where {T <: _GEMM_SUPPORTED_T}
    key = (dir, Vy, Vx, VO, VA, VAb, T, k, cid)
    plan = _lookup_bw_plan(key, st, capturing, sid)
    if plan === nothing
        capturing && throw(
            ErrorException("MPSKit: blockwise transfer plan cache miss during CUDA stream capture (warm up outside capture first)")
        )
        plan = _cache_bw_plan!(key, _build_bw_transfer_plan(dir, Vy, Vx, VO, VA, VAb, T, k, ctx))
    end
    return plan
end

function MPSKit._blockwise_transfer_gpu!(
        ::Val{dir},
        y::_CuDenseTensor{T, S, 2, 1}, x::_CuDenseTensor{T, S, 2, 1},
        O::_CuDenseTensor{T, S, 2, 2}, A::_CuDenseTensor{T, S, 2, 1}, Ab::_CuDenseTensor{T, S, 2, 1},
        α::Number, β::Number, backend::TensorOperations.AbstractBackend, allocator, chunks::Int,
    )::Bool where {dir, T <: _GEMM_SUPPORTED_T, S}
    (dir === :left || dir === :right) || return false
    I = sectortype(S)
    I === Trivial && return false
    (BraidingStyle(I) isa Bosonic && FusionStyle(I) isa UniqueFusion) || return false
    dY, dX, dO, dA, dAb = y.data, x.data, O.data, A.data, Ab.data
    (_cu_buffers_overlap(dY, dX) || _cu_buffers_overlap(dY, dO) ||
        _cu_buffers_overlap(dY, dA) || _cu_buffers_overlap(dY, dAb)) && return false
    did = _gemm_device_id(dY)
    (did == _gemm_device_id(dX) && did == _gemm_device_id(dO) &&
        did == _gemm_device_id(dA) && did == _gemm_device_id(dAb)) || return false

    if MPSKit._iszero_scalar(α) || isempty(dY)
        if MPSKit._iszero_scalar(β)
            isempty(dY) || fill!(dY, zero(T))
        elseif !isone(β)
            MPSKit._scale_tensor!(y, β)
        end
        return true
    end

    α_t = _gemm_scalar(T, α)
    β_t = _gemm_scalar(T, β)
    max_k = MPSKit._BLOCKWISE_MAX_CHUNKS
    k_cur = max(chunks, 1)
    v_bytes = Int64(length(dX)) * Int64(sizeof(T))
    max_retries = 2

    return _with_gemm_dev(did) do
        ctx = _cuda_ctx()
        cid = _gemm_ctx_id(ctx)
        st = CUDA.stream()
        capturing = _is_gemm_capturing()
        sid = _gemm_stream_id(st)
        Vy, Vx, VO, VA, VAb = space(y), space(x), space(O), space(A), space(Ab)
        M = _memory_type(dY)
        mode = MPSKit.Defaults.transfer_blockwise_mode()
        budget_override = MPSKit._transfer_vram_budget_override_bytes()
        did_gc = false

        for attempt in 0:max_retries
            plan = nothing
            retry_needed = false
            retry_req_bytes = Int64(0)
            y_mutated = false
            try
                plan = _acquire_bw_plan(dir, Vy, Vx, VO, VA, VAb, T, k_cur, ctx, cid, st, capturing, sid)
                # In `:auto` mode (outside graph capture), cap `_alloc_cu_temp` at what actually fits
                # in free VRAM (minus a 10% safety headroom) by stepping `k_cur` up before allocating.
                if !capturing && attempt == 0 && mode === :auto && plan.supported && !isempty(plan.chunks) && k_cur < max_k
                    free_now = MPSKit._device_free_vram_bytes(typeof(dY))
                    cap_bytes = if free_now !== nothing
                        Int64(floor(0.9 * Float64(max(Int64(free_now), Int64(0)))))
                    else
                        nothing
                    end
                    if budget_override !== nothing
                        cap_bytes = cap_bytes === nothing ? budget_override : min(cap_bytes, budget_override)
                    end
                    if cap_bytes !== nothing
                        req_now = plan.scratch_len * Int64(sizeof(T))
                        k_orig = k_cur
                        while req_now > cap_bytes && k_cur < max_k
                            _release_bw_plan!(plan)
                            plan = nothing
                            k_cur = min(2 * k_cur, max_k)
                            plan = _acquire_bw_plan(dir, Vy, Vx, VO, VA, VAb, T, k_cur, ctx, cid, st, capturing, sid)
                            plan.supported || break
                            req_now = plan.scratch_len * Int64(sizeof(T))
                        end
                        if k_cur != k_orig
                            MPSKit._log_tier_decision(
                                :blockwise_transfer_cap,
                                (dir, k_orig, k_cur, req_now, cap_bytes),
                                "Blockwise transfer scratch capped to fit VRAM";
                                path = dir, chunks_prev = k_orig, chunks_next = k_cur,
                                req_bytes = req_now, cap_bytes, v_bytes,
                                free_vram_bytes = free_now, is_device = true,
                            )
                        end
                    end
                end

                plan.supported || return false
                if isempty(plan.chunks)
                    if iszero(β_t)
                        fill!(dY, zero(T))
                    elseif β_t != one(T)
                        MPSKit._scale_tensor!(y, β_t)
                    end
                    return true
                end
                req_bytes = plan.scratch_len * Int64(sizeof(T))
                retry_req_bytes = req_bytes
                cp = TensorOperations.allocator_checkpoint!(allocator)
                scratch = nothing
                from_buf = false
                try
                    if budget_override !== nothing && req_bytes > budget_override
                        throw(CUDA.OutOfGPUMemoryError(UInt64(req_bytes)))
                    end
                    scratch, from_buf = _alloc_cu_temp(
                        T, (Int(plan.scratch_len),), M, allocator;
                        reclaim_on_oom = false,
                    )
                    one_t = one(T)
                    zero_t = zero(T)
                    _launch_bw_perm4!(scratch, dO, plan.pre_O)
                    if dir === :left
                        for ch in plan.chunks
                            _launch_bw_perm3!(scratch, dA, ch.perm_M, one_t, zero_t)
                            _execute_bw_gemm_plan!(ch.gemm1, scratch, dX, scratch, one_t, zero_t, Val(false), Val(false))
                            _launch_bw_perm4!(scratch, scratch, ch.perm1)
                            _execute_bw_gemm_plan!(ch.gemm2, scratch, scratch, scratch, one_t, zero_t, Val(false), Val(false))
                            _launch_bw_perm4!(scratch, scratch, ch.perm2)
                            _execute_bw_gemm_plan!(ch.gemm3, scratch, dAb, scratch, one_t, zero_t, Val(true), Val(false))
                            y_mutated = true
                            _launch_bw_perm3!(dY, scratch, ch.perm_out, α_t, β_t)
                        end
                    else
                        for (ci, ch) in enumerate(plan.chunks)
                            _launch_bw_perm3!(scratch, dX, ch.perm_in, one_t, zero_t)
                            _execute_bw_gemm_plan!(ch.gemm1, scratch, dA, scratch, one_t, zero_t, Val(false), Val(false))
                            _launch_bw_perm4!(scratch, scratch, ch.perm1)
                            _execute_bw_gemm_plan!(ch.gemm2, scratch, scratch, scratch, one_t, zero_t, Val(false), Val(false))
                            _launch_bw_perm4!(scratch, scratch, ch.perm2)
                            _launch_bw_perm3!(scratch, dAb, ch.perm_M, one_t, zero_t)
                            y_mutated = true
                            _execute_bw_gemm_plan!(ch.gemm3, dY, scratch, scratch, α_t, ci == 1 ? β_t : one_t, Val(false), Val(true))
                        end
                    end
                    return true
                finally
                    if scratch !== nothing
                        _free_cu_temp(scratch, from_buf, allocator)
                    end
                    TensorOperations.allocator_reset!(allocator, cp)
                end
            catch err
                if !(err isa CUDA.OutOfGPUMemoryError) || capturing || attempt >= max_retries || (y_mutated && !iszero(β_t))
                    rethrow()
                end
                retry_needed = true
            finally
                plan !== nothing && _release_bw_plan!(plan)
            end

            if retry_needed
                k_prev = k_cur
                k_next = min(2 * k_cur, max_k)
                _BW_OOM_RETRY_COUNT[] += 1
                if !did_gc
                    GC.gc(false)
                    did_gc = true
                end
                _reclaim_blockwise_plans!(; include_pinned = false)
                CUDA.reclaim()
                free_after = MPSKit._device_free_vram_bytes(typeof(dY))
                MPSKit._log_tier_decision(
                    :blockwise_transfer_oom_retry,
                    (dir, attempt + 1, k_prev, k_next, retry_req_bytes),
                    "Blockwise transfer OOM retry";
                    path = dir, attempt = attempt + 1, max_retries,
                    chunks_prev = k_prev, chunks_next = k_next,
                    req_bytes = retry_req_bytes, v_bytes,
                    free_vram_bytes = free_after,
                    vram_fraction = MPSKit.Defaults.transfer_blockwise_vram_frac(),
                    budget_override, did_gc, is_device = true,
                )
                k_cur = k_next
            end
        end
        return false
    end
end
