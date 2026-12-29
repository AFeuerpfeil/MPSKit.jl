# -----------------------------------------------------------------------------
# TieredGPUSVD & TieredGPUQR Algorithms, MAK Hooks, Zero-Piracy GPU Resolvers,
# and CPU Fallback Solvers
# -----------------------------------------------------------------------------

"""
    TieredGPUSVD(; cpu_max_elems = 65536, cpu_total_max = 131072,
                   gram_max_dim = 1024, cond_guard = nothing,
                   promote_f64 = true, tier1_promote_f64 = false,
                   adaptive_f64 = true) <: MatrixAlgebraKit.AbstractAlgorithm

Tiered SVD algorithm for `CuArray`-backed `TensorMap`s (with CPU LAPACK fallback):

- **Tier 0 (`min(m, n) == 1`)**: analytic rank-1 SVD (zero cuSOLVER/LAPACK call).
- **Tier 1 (CPU-hybrid, single DMA)**: when every block satisfies
  `min(m, n) == 1 || m * n <= cpu_max_elems` and total elements `<= cpu_total_max`,
  performs one pinned D2H transfer of flat `t.data`, runs CPU `LAPACK.gesdd!`
  (in native precision `T` by default since direct `gesdd!` does not square `κ(A)`,
  or promoted to `Float64`/`ComplexF64` when `promote_f64 && tier1_promote_f64` and
  `real(T) === Float32`, parallelized across independent sectors via `Threads.@threads`
  when `BLAS.get_num_threads() == 1`), runs exact host `TensorKit` truncation
  (`findtruncated_svd` + `truncation_error!`), and uploads truncated `(U, S, Vᴴ)`
  cast back to `(T, real(T), T)` in one pinned H2D transfer per output factor.
- **Tier 2 (Batched Gram `eigh` on GPU)**: for `1 < min(m, n) <= gram_max_dim`,
  forms the smaller Hermitian Gram matrix (`A Aᴴ` or `Aᴴ A`), eigendecomposes
  via `syevjBatched`/`heevjBatched` (`<= 32`), `cusolverDnXsyevBatched`, or
  `cusolverDnXsyevd`, truncates on host, and recovers the complementary factor.
  When `promote_f64 == true` and `real(T) === Float32`:
  - If `adaptive_f64 == false`, or the device has fast FP64 (e.g. V100/A100/H100/B200,
    `gpu_fp32_to_fp64_ratio() < 8`), or the tensor is a single large block
    (`n_blocks == 1 && max_dim > 512`), Gram formation, eigensolve, and optional
    CholeskyQR2/Householder reorthogonalization run in on-device `Float64`/`ComplexF64`.
  - On low-FP64 GPUs (`gpu_fp32_to_fp64_ratio() >= 8`, e.g. T4/L4/L40S/B40/Ada) with
    `adaptive_f64 == true`, multi-sector or moderate blocks (`n_blocks >= 2 || max_dim <= 512`)
    run native `Float32`/`ComplexF32` Gram first. Any individual sector that fails,
    trips the condition guard on kept modes, or has a discarded tail mode near the
    `Float32` Gram noise floor escalates to on-device `Float64`/`ComplexF64` Gram
    before falling back to Tier-3 exact SVD if needed.
  Set `promote_f64 = false` to disable all `Float64` promotion regardless of `adaptive_f64`.
  The runtime mode can also be overridden via `ENV["MPSKIT_GPU_FP64_MODE"]`
  (`"auto"`, `"always"`, or `"low_fp64"`).
- **Tier 3 fallback**: blocks exceeding `gram_max_dim` fall back to CPU LAPACK
  (small), `cusolverDnXgesvdp` (`promote_f64 == true`), or `MatrixAlgebraKit.Jacobi()`.
"""
struct TieredGPUSVD <: MatrixAlgebraKit.AbstractAlgorithm
    cpu_max_elems::Int
    cpu_total_max::Int
    gram_max_dim::Int
    cond_guard::Union{Nothing, Float64}
    promote_f64::Bool
    tier1_promote_f64::Bool
    adaptive_f64::Bool
    function TieredGPUSVD(;
            cpu_max_elems::Int = 65536,
            cpu_total_max::Int = 131072,
            gram_max_dim::Int = 1024,
            cond_guard::Union{Nothing, Real} = nothing,
            promote_f64::Bool = true,
            tier1_promote_f64::Bool = false,
            adaptive_f64::Bool = true,
        )
        cpu_max_elems >= 0 || throw(ArgumentError("cpu_max_elems must be >= 0, got $cpu_max_elems"))
        cpu_total_max >= 0 || throw(ArgumentError("cpu_total_max must be >= 0, got $cpu_total_max"))
        gram_max_dim >= 0 || throw(ArgumentError("gram_max_dim must be >= 0, got $gram_max_dim"))
        cg = cond_guard === nothing ? nothing : Float64(cond_guard)
        if cg !== nothing && !(cg >= 0.0 && isfinite(cg))
            throw(ArgumentError("cond_guard must be finite and >= 0 or nothing, got $cond_guard"))
        end
        return new(cpu_max_elems, cpu_total_max, gram_max_dim, cg, promote_f64, tier1_promote_f64, adaptive_f64)
    end
end

"""
    TieredGPUQR(; cpu_max_dim = 64, cpu_total_max = 131072,
                  use_cholesky_qr2 = true, positive = true,
                  promote_f64 = true, adaptive_f64 = true) <: MatrixAlgebraKit.AbstractAlgorithm

Tiered QR/LQ orthogonalization algorithm for `CuArray`-backed `TensorMap`s
(with CPU LAPACK fallback):

- **Tier 1 (CPU-hybrid, single DMA)**: when total elements `<= cpu_total_max`
  and every block satisfies `min(m, n) <= cpu_max_dim` (automatically relaxed to
  `max(cpu_max_dim, 128)` when `cpu_max_dim > 0` and the tensor has `>= 2` blocks),
  performs one pinned D2H copy, runs CPU `LAPACK.geqrf!`/`ungqr!` or
  `gelqf!`/`unglq!` (in `Float64`/`ComplexF64` when `promote_f64 == true` and
  `real(T) === Float32`, parallelized across independent sectors via
  `Threads.@threads` when `BLAS.get_num_threads() == 1`) with optional positive
  diagonal gauge fixing, and performs one pinned H2D upload per output factor
  cast back to `T`.
- **Tier 2 (Adaptive CholeskyQR / CholeskyQR2 on GPU)**: for well-conditioned tall
  (`m >= n`, QR) or wide (`m <= n`, LQ) blocks when `use_cholesky_qr2 == true`, runs
  1-pass (when well-conditioned) or 2-pass CholeskyQR directly on GPU using pooled
  device/pinned scratch. When `promote_f64 == true` and `real(T) === Float32`:
  - If `adaptive_f64 == false` or the device has fast FP64 (`gpu_fp32_to_fp64_ratio() < 8`),
    runs on-device `Float64`/`ComplexF64` CholeskyQR2 directly.
  - On low-FP64 GPUs (`gpu_fp32_to_fp64_ratio() >= 8`) with `adaptive_f64 == true`,
    tries native `Float32`/`ComplexF32` CholeskyQR2 first and escalates any failing
    block to `Float64`/`ComplexF64` CholeskyQR2 before falling back to Tier 3.
  Set `promote_f64 = false` to disable all `Float64` promotion regardless of `adaptive_f64`.
- **Tier 3 fallback**: non-PD or ill-conditioned blocks fall back cleanly to
  CPU LAPACK (small) or `MatrixAlgebraKit.Householder(; positive)` (large).
"""
struct TieredGPUQR <: MatrixAlgebraKit.AbstractAlgorithm
    cpu_max_dim::Int
    cpu_total_max::Int
    use_cholesky_qr2::Bool
    positive::Bool
    promote_f64::Bool
    adaptive_f64::Bool
    function TieredGPUQR(;
            cpu_max_dim::Int = 64,
            cpu_total_max::Int = 131072,
            use_cholesky_qr2::Bool = true,
            positive::Bool = true,
            promote_f64::Bool = true,
            adaptive_f64::Bool = true,
        )
        cpu_max_dim >= 0 || throw(ArgumentError("cpu_max_dim must be >= 0, got $cpu_max_dim"))
        cpu_total_max >= 0 || throw(ArgumentError("cpu_total_max must be >= 0, got $cpu_total_max"))
        return new(cpu_max_dim, cpu_total_max, use_cholesky_qr2, positive, promote_f64, adaptive_f64)
    end
end

@inline _promote_f64_type(::Type{Float32}) = Float64
@inline _promote_f64_type(::Type{ComplexF32}) = ComplexF64
@inline _promote_f64_type(::Type{T}) where {T} = T

function _cast_host_tensor(t::TensorMap, ::Type{Tnew}) where {Tnew <: Number}
    dst = similar(t, Vector{Tnew}, space(t))
    copyto!(dst.data, t.data)
    return dst
end

function _cast_host_tensor(d::DiagonalTensorMap, ::Type{Tnew}) where {Tnew <: Number}
    dst = TensorKit.similar_diagonal(d, Vector{Tnew}, d.domain)
    copyto!(dst.data, d.data)
    return dst
end

function _cast_host_tensor(t::AbstractTensorMap, ::Type{Tnew}) where {Tnew <: Number}
    dst = similar(t, Vector{Tnew}, space(t))
    rel_dst = TensorKit._blockview_releasable(dst)
    TensorKit._foreachblock(t) do c, (b,)
        bd = TensorKit._blockview(dst, c)
        try
            copy!(bd, b)
        finally
            rel_dst && TensorKit._release_blockview!(bd)
        end
    end
    return dst
end

_copy_tensor_cast!(dst::TensorMap, src::TensorMap) = (copyto!(dst.data, src.data); dst)
function _copy_tensor_cast!(dst::AbstractTensorMap, src::AbstractTensorMap)
    rel_dst = TensorKit._blockview_releasable(dst)
    TensorKit._foreachblock(src) do c, (b,)
        bd = TensorKit._blockview(dst, c)
        try
            copy!(bd, b)
        finally
            rel_dst && TensorKit._release_blockview!(bd)
        end
    end
    return dst
end

# Zero-piracy GPU algorithm resolvers (extended by `MPSKitCUDAExt` for `CuArray`-backed tensors).
# On CPU (`Vector` storage), `_default_gpu_*` inline to `nothing` and const-fold away.
@inline _default_gpu_svd_alg(x) = nothing
@inline _default_gpu_orth_alg(x; positive::Bool = true) = nothing
@inline _default_gpu_exact_svd_alg(x) = nothing
@inline _default_gpu_exact_orth_alg(x; positive::Bool = true) = nothing

@inline _resolve_exact_svd_alg(alg, x) = alg
@inline function _resolve_exact_svd_alg(alg::MatrixAlgebraKit.DefaultAlgorithm, x)
    isempty(alg.kwargs) || return alg
    g = _default_gpu_exact_svd_alg(x)
    return isnothing(g) ? alg : g
end
@inline function _resolve_exact_svd_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm, x)
    inner = _resolve_exact_svd_alg(alg.alg, x)
    return inner === alg.alg ? alg : MatrixAlgebraKit.TruncatedAlgorithm(inner, alg.trunc)
end

@inline _resolve_exact_orth_alg(alg, x) = alg
@inline function _resolve_exact_orth_alg(alg::MatrixAlgebraKit.Householder, x)
    kw = alg.kwargs
    if all(k -> k === :blocksize || k === :driver || k === :pivoted || k === :positive, keys(kw)) &&
            get(kw, :blocksize, 0) == 0 &&
            get(kw, :driver, MatrixAlgebraKit.DefaultDriver()) isa MatrixAlgebraKit.DefaultDriver &&
            !get(kw, :pivoted, false)
        g = _default_gpu_exact_orth_alg(x; positive = get(kw, :positive, true))
        return isnothing(g) ? alg : g
    end
    return alg
end
@inline function _resolve_exact_orth_alg(alg::MatrixAlgebraKit.DefaultAlgorithm, x)
    isempty(alg.kwargs) || return alg
    g = _default_gpu_exact_orth_alg(x; positive = true)
    return isnothing(g) ? alg : g
end
@inline _resolve_exact_orth_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm, x) = _resolve_exact_svd_alg(alg, x)
for (W, fn) in (
        (:LeftOrthViaSVD, :_resolve_exact_svd_alg),
        (:RightOrthViaSVD, :_resolve_exact_svd_alg),
        (:LeftOrthViaQR, :_resolve_exact_orth_alg),
        (:RightOrthViaLQ, :_resolve_exact_orth_alg),
    )
    @eval @inline function _resolve_exact_orth_alg(alg::MatrixAlgebraKit.$W, x)
        inner = $fn(alg.alg, x)
        return inner === alg.alg ? alg : MatrixAlgebraKit.$W(inner)
    end
end

@inline _resolve_svd_alg(alg, x) = alg
@inline function _resolve_svd_alg(alg::MatrixAlgebraKit.DefaultAlgorithm, x)
    isempty(alg.kwargs) || return alg
    g = _default_gpu_svd_alg(x)
    return isnothing(g) ? alg : g
end
@inline function _resolve_svd_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm, x)
    inner = _resolve_svd_alg_for_trunc(alg.alg, x, alg.trunc)
    return inner === alg.alg ? alg : MatrixAlgebraKit.TruncatedAlgorithm(inner, alg.trunc)
end

"""
    _trunc_min_tol(trunc) -> Float64

Return the smallest positive tolerance (`atol` or `rtol`) present in a
`MatrixAlgebraKit.TruncationStrategy` (including `TruncationByValue`,
`TruncationByError`, `TruncationIntersection` (`&`), `TruncationUnion` (`|`),
and `TruncationMultiplets`), or `Inf` if none (e.g. `NoTruncation`,
`TruncationByOrder`/`truncrank`, `TruncationSpace`, `TruncationByFilter`).
"""
@inline _trunc_min_tol(::MatrixAlgebraKit.TruncationStrategy)::Float64 = Inf
@inline _trunc_min_tol(::MatrixAlgebraKit.NoTruncation)::Float64 = Inf
@inline _trunc_min_tol(::MatrixAlgebraKit.TruncationByOrder)::Float64 = Inf
@inline _trunc_min_tol(::MatrixAlgebraKit.TruncationByFilter)::Float64 = Inf
@inline function _min_pos_tol(atol::Real, rtol::Real)::Float64
    a = atol > 0 ? Float64(atol) : Inf
    r = rtol > 0 ? Float64(rtol) : Inf
    return min(a, r)
end
@inline _trunc_min_tol(t::MatrixAlgebraKit.TruncationByValue)::Float64 = _min_pos_tol(t.atol, t.rtol)
@inline _trunc_min_tol(t::MatrixAlgebraKit.TruncationByError)::Float64 = _min_pos_tol(t.atol, t.rtol)
@inline _trunc_min_tol(t::MatrixAlgebraKit.TruncationMultiplets)::Float64 = _trunc_min_tol(t.trunc)
@inline _trunc_min_tol(t::MatrixAlgebraKit.TruncationIntersection)::Float64 =
    isempty(t.components) ? Inf : minimum(_trunc_min_tol, t.components)
@inline _trunc_min_tol(t::MatrixAlgebraKit.TruncationUnion)::Float64 =
    isempty(t.components) ? Inf : minimum(_trunc_min_tol, t.components)

# Separate `(min_atol, min_rtol)` extraction for scale-aware Gram guarding inside `TieredGPUSVD`
# (so an `atol` is normalized by the block's `smax` without rescaling `rtol`).
@inline _trunc_min_atol_rtol(::MatrixAlgebraKit.TruncationStrategy)::Tuple{Float64, Float64} = (Inf, Inf)
@inline _trunc_min_atol_rtol(t::MatrixAlgebraKit.TruncationByValue)::Tuple{Float64, Float64} =
    (t.atol > 0 ? Float64(t.atol) : Inf, t.rtol > 0 ? Float64(t.rtol) : Inf)
@inline _trunc_min_atol_rtol(t::MatrixAlgebraKit.TruncationByError)::Tuple{Float64, Float64} =
    (t.atol > 0 ? Float64(t.atol) : Inf, t.rtol > 0 ? Float64(t.rtol) : Inf)
@inline _trunc_min_atol_rtol(t::MatrixAlgebraKit.TruncationMultiplets)::Tuple{Float64, Float64} =
    _trunc_min_atol_rtol(t.trunc)
@inline function _trunc_min_atol_rtol(
        t::Union{MatrixAlgebraKit.TruncationIntersection, MatrixAlgebraKit.TruncationUnion}
    )::Tuple{Float64, Float64}
    a, r = Inf, Inf
    for c in t.components
        ac, rc = _trunc_min_atol_rtol(c)
        a = min(a, ac); r = min(r, rc)
    end
    return a, r
end

@inline function _trunc_needs_exact_svd(trunc, x)::Bool
    _is_device_storage(TensorKit.storagetype(x)) || return false
    min_tol = _trunc_min_tol(trunc)
    isfinite(min_tol) || return false
    thr = Defaults.exact_svd_tol(scalartype(x))
    return thr > 0.0 && min_tol <= thr
end

@inline function _resolve_svd_alg(alg, x, trunc)
    _is_device_storage(TensorKit.storagetype(x)) || return alg
    return _trunc_needs_exact_svd(trunc, x) ? _resolve_exact_svd_alg(alg, x) : _resolve_svd_alg(alg, x)
end
@inline function _resolve_svd_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm, x, trunc)
    inner = _resolve_svd_alg(alg.alg, x, trunc)
    return inner === alg.alg ? alg : MatrixAlgebraKit.TruncatedAlgorithm(inner, alg.trunc)
end

@inline _resolve_svd_alg_for_trunc(alg, x, trunc) = _resolve_svd_alg(alg, x, trunc)

@inline _resolve_orth_alg(alg, x) = alg
@inline function _resolve_orth_alg(alg::MatrixAlgebraKit.Householder, x)
    kw = alg.kwargs
    if all(k -> k === :blocksize || k === :driver || k === :pivoted || k === :positive, keys(kw)) &&
            get(kw, :blocksize, 0) == 0 &&
            get(kw, :driver, MatrixAlgebraKit.DefaultDriver()) isa MatrixAlgebraKit.DefaultDriver &&
            !get(kw, :pivoted, false)
        g = _default_gpu_orth_alg(x; positive = get(kw, :positive, true))
        return isnothing(g) ? alg : g
    end
    return alg
end
@inline function _resolve_orth_alg(alg::MatrixAlgebraKit.DefaultAlgorithm, x)
    isempty(alg.kwargs) || return alg
    g = _default_gpu_orth_alg(x; positive = true)
    return isnothing(g) ? alg : g
end
@inline _resolve_orth_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm, x) = _resolve_svd_alg(alg, x)
for (W, fn) in (
        (:LeftOrthViaSVD, :_resolve_svd_alg),
        (:RightOrthViaSVD, :_resolve_svd_alg),
        (:LeftOrthViaQR, :_resolve_orth_alg),
        (:RightOrthViaLQ, :_resolve_orth_alg),
    )
    @eval @inline function _resolve_orth_alg(alg::MatrixAlgebraKit.$W, x)
        inner = $fn(alg.alg, x)
        return inner === alg.alg ? alg : MatrixAlgebraKit.$W(inner)
    end
end

# Register with MatrixAlgebraKit `left_orth_alg` / `right_orth_alg`
MatrixAlgebraKit.left_orth_alg(alg::TieredGPUSVD) =
    MatrixAlgebraKit.LeftOrthViaSVD(MatrixAlgebraKit.TruncatedAlgorithm(alg, MatrixAlgebraKit.NoTruncation()))
MatrixAlgebraKit.left_orth_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD}) =
    MatrixAlgebraKit.LeftOrthViaSVD(alg)
MatrixAlgebraKit.right_orth_alg(alg::TieredGPUSVD) =
    MatrixAlgebraKit.RightOrthViaSVD(MatrixAlgebraKit.TruncatedAlgorithm(alg, MatrixAlgebraKit.NoTruncation()))
MatrixAlgebraKit.right_orth_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD}) =
    MatrixAlgebraKit.RightOrthViaSVD(alg)
MatrixAlgebraKit.left_orth_alg(alg::TieredGPUQR) = MatrixAlgebraKit.LeftOrthViaQR(alg)
MatrixAlgebraKit.right_orth_alg(alg::TieredGPUQR) = MatrixAlgebraKit.RightOrthViaLQ(alg)

# Avoid pre-allocating unused full GPU output tensors before entering tiered solvers
for f! in (:svd_trunc!, :svd_trunc_no_error!)
    @eval MatrixAlgebraKit.initialize_output(::typeof(MatrixAlgebraKit.$f!), ::AbstractTensorMap, ::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD}) = nothing
    @eval MatrixAlgebraKit.initialize_output(::typeof(MatrixAlgebraKit.$f!), ::TensorKit.AdjointTensorMap, ::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD}) = nothing
    @eval MatrixAlgebraKit.initialize_output(::typeof(MatrixAlgebraKit.$f!), ::BlockTensorKit.AbstractBlockTensorMap, ::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD}) = nothing
end
for f! in (:qr_compact!, :lq_compact!)
    @eval MatrixAlgebraKit.initialize_output(::typeof(MatrixAlgebraKit.$f!), ::AbstractTensorMap, ::TieredGPUQR) = nothing
    @eval MatrixAlgebraKit.initialize_output(::typeof(MatrixAlgebraKit.$f!), ::TensorKit.AdjointTensorMap, ::TieredGPUQR) = nothing
    @eval MatrixAlgebraKit.initialize_output(::typeof(MatrixAlgebraKit.$f!), ::BlockTensorKit.AbstractBlockTensorMap, ::TieredGPUQR) = nothing
end

# CPU fallback implementations (single-source CPU/GPU API)
function MatrixAlgebraKit.svd_trunc!(
        t::AbstractTensorMap,
        out,
        alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD},
    )
    cpu_alg = MatrixAlgebraKit.TruncatedAlgorithm(MatrixAlgebraKit.SafeDivideAndConquer(), alg.trunc)
    T = scalartype(t)
    if alg.alg.promote_f64 && alg.alg.tier1_promote_f64 && real(T) === Float32
        T64 = _promote_f64_type(T)
        Tr = real(T)
        t64 = _cast_host_tensor(t, T64)
        U64, S64, Vh64, ϵ64 = MatrixAlgebraKit.svd_trunc!(t64, cpu_alg)
        return _cast_host_tensor(U64, T), _cast_host_tensor(S64, Tr), _cast_host_tensor(Vh64, T), convert(Tr, ϵ64)
    end
    return out === nothing ? MatrixAlgebraKit.svd_trunc!(t, cpu_alg) : MatrixAlgebraKit.svd_trunc!(t, out, cpu_alg)
end

function MatrixAlgebraKit.svd_trunc_no_error!(
        t::AbstractTensorMap,
        out,
        alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD},
    )
    U, S, Vᴴ, _ = MatrixAlgebraKit.svd_trunc!(t, out, alg)
    return U, S, Vᴴ
end

function MatrixAlgebraKit.qr_compact!(t::AbstractTensorMap, out, alg::TieredGPUQR)
    cpu_alg = MatrixAlgebraKit.Householder(; positive = alg.positive)
    T = scalartype(t)
    if alg.promote_f64 && real(T) === Float32
        T64 = _promote_f64_type(T)
        Q64, R64 = MatrixAlgebraKit.qr_compact!(_cast_host_tensor(t, T64), cpu_alg)
        if out === nothing
            return _cast_host_tensor(Q64, T), _cast_host_tensor(R64, T)
        end
        _copy_tensor_cast!(out[1], Q64)
        _copy_tensor_cast!(out[2], R64)
        return out
    end
    return out === nothing ? MatrixAlgebraKit.qr_compact!(t, cpu_alg) : MatrixAlgebraKit.qr_compact!(t, out, cpu_alg)
end

function MatrixAlgebraKit.lq_compact!(t::AbstractTensorMap, out, alg::TieredGPUQR)
    cpu_alg = MatrixAlgebraKit.Householder(; positive = alg.positive)
    T = scalartype(t)
    if alg.promote_f64 && real(T) === Float32
        T64 = _promote_f64_type(T)
        L64, Q64 = MatrixAlgebraKit.lq_compact!(_cast_host_tensor(t, T64), cpu_alg)
        if out === nothing
            return _cast_host_tensor(L64, T), _cast_host_tensor(Q64, T)
        end
        _copy_tensor_cast!(out[1], L64)
        _copy_tensor_cast!(out[2], Q64)
        return out
    end
    return out === nothing ? MatrixAlgebraKit.lq_compact!(t, cpu_alg) : MatrixAlgebraKit.lq_compact!(t, out, cpu_alg)
end

# Disambiguate BlockTensorKit.AbstractBlockTensorMap vs TieredGPUQR / TieredGPUSVD
function MatrixAlgebraKit.qr_compact!(t::BlockTensorKit.AbstractBlockTensorMap, out, alg::TieredGPUQR)
    cpu_alg = MatrixAlgebraKit.Householder(; positive = alg.positive)
    return out === nothing ? MatrixAlgebraKit.qr_compact!(t, cpu_alg) : MatrixAlgebraKit.qr_compact!(t, out, cpu_alg)
end
function MatrixAlgebraKit.lq_compact!(t::BlockTensorKit.AbstractBlockTensorMap, out, alg::TieredGPUQR)
    cpu_alg = MatrixAlgebraKit.Householder(; positive = alg.positive)
    return out === nothing ? MatrixAlgebraKit.lq_compact!(t, cpu_alg) : MatrixAlgebraKit.lq_compact!(t, out, cpu_alg)
end
function MatrixAlgebraKit.svd_trunc!(t::BlockTensorKit.AbstractBlockTensorMap, out, alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD})
    cpu_alg = MatrixAlgebraKit.TruncatedAlgorithm(MatrixAlgebraKit.SafeDivideAndConquer(), alg.trunc)
    return out === nothing ? MatrixAlgebraKit.svd_trunc!(t, cpu_alg) : MatrixAlgebraKit.svd_trunc!(t, out, cpu_alg)
end
function MatrixAlgebraKit.svd_trunc_no_error!(t::BlockTensorKit.AbstractBlockTensorMap, out, alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD})
    U, S, Vᴴ, _ = MatrixAlgebraKit.svd_trunc!(t, out, alg)
    return U, S, Vᴴ
end

function MatrixAlgebraKit.svd_trunc!(t::TensorKit.AdjointTensorMap, out, alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD})
    U, S, Vᴴ, ϵ = MatrixAlgebraKit.svd_trunc!(adjoint(t), out === nothing ? nothing : reverse(adjoint.(out)), alg)
    return Vᴴ', S, U', ϵ
end
function MatrixAlgebraKit.svd_trunc_no_error!(t::TensorKit.AdjointTensorMap, out, alg::MatrixAlgebraKit.TruncatedAlgorithm{TieredGPUSVD})
    U, S, Vᴴ, _ = MatrixAlgebraKit.svd_trunc!(t, out, alg)
    return U, S, Vᴴ
end
function MatrixAlgebraKit.qr_compact!(t::TensorKit.AdjointTensorMap, out, alg::TieredGPUQR)
    L, Q = MatrixAlgebraKit.lq_compact!(adjoint(t), out === nothing ? nothing : reverse(adjoint.(out)), alg)
    return Q', L'
end
function MatrixAlgebraKit.lq_compact!(t::TensorKit.AdjointTensorMap, out, alg::TieredGPUQR)
    Q, R = MatrixAlgebraKit.qr_compact!(adjoint(t), out === nothing ? nothing : reverse(adjoint.(out)), alg)
    return R', Q'
end

const _RECLAIM_PIN_LOCK = ReentrantLock()
const _RECLAIM_PINNED_BUFFERS = Dict{UInt, Int}()
const _RECLAIM_PINNED_COUNT = Threads.Atomic{Int}(0)

const _RECLAIM_PIN_KEY = :mpskit_reclaim_pins

# Per-task lazy pin stacks stored in TLS (created once per task):
# - `ids::Vector{UInt}` stores buffer `dataids` directly on hot device transfer paths (0 B steady-state,
#   zero boxing of immutable `TensorMap`/`SingleTransferMatrix` structs).
# - `objs::Vector{Any}` stores composite containers (`envs`, `DerivativeOperator`, etc.) on colder
#   prepare/reclaim paths so `HostEnvStorage` cache slots are resolved at reclaim time.
struct _ReclaimPinStacks
    ids::Vector{UInt}
    objs::Vector{Any}
end

@inline function _get_reclaim_pin_stacks()::_ReclaimPinStacks
    tls = current_task().storage
    if tls === nothing
        st = _ReclaimPinStacks(sizehint!(UInt[], 64), sizehint!(Any[], 16))
        task_local_storage(_RECLAIM_PIN_KEY, st)
        return st
    end
    st = get(tls, _RECLAIM_PIN_KEY, nothing)
    if st === nothing
        st_new = _ReclaimPinStacks(sizehint!(UInt[], 64), sizehint!(Any[], 16))
        tls[_RECLAIM_PIN_KEY] = st_new
        return st_new
    end
    return st::_ReclaimPinStacks
end

@inline function _current_reclaim_pin_stacks()::Union{Nothing, _ReclaimPinStacks}
    tls = current_task().storage
    tls === nothing && return nothing
    st = get(tls, _RECLAIM_PIN_KEY, nothing)
    st === nothing && return nothing
    sv = st::_ReclaimPinStacks
    (isempty(sv.ids) && isempty(sv.objs)) && return nothing
    return sv
end

@inline function _pop_to!(v::Vector, mark::Int)::Nothing
    while length(v) > mark
        pop!(v)
    end
    return nothing
end

# Zero-alloc recursive `UInt` dataid collectors for hot device tensor/transfer types.
@inline _collect_pin_ids!(::_ReclaimPinStacks, ::Nothing)::Nothing = nothing
@inline _collect_pin_ids!(::_ReclaimPinStacks, ::Missing)::Nothing = nothing
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::TensorMap)::Nothing
    ids = st.ids
    for id in _buffer_dataids(x.data)
        push!(ids, id)
    end
    return nothing
end
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::DiagonalTensorMap)::Nothing
    ids = st.ids
    for id in _buffer_dataids(x.data)
        push!(ids, id)
    end
    return nothing
end
@inline _collect_pin_ids!(st::_ReclaimPinStacks, x::TensorKit.AdjointTensorMap)::Nothing =
    _collect_pin_ids!(st, parent(x))
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::AbstractBlockTensorMap)::Nothing
    for b in BlockTensorKit.nonzero_values(x)
        _collect_pin_ids!(st, b)
    end
    return nothing
end
@inline _collect_pin_ids!(::_ReclaimPinStacks, ::AbstractTensorMap)::Nothing = nothing
const _PinArray = Union{
    DenseArray{<:Number}, SubArray{<:Number}, Base.ReshapedArray{<:Number},
    Base.ReinterpretArray{<:Number}, PermutedDimsArray{<:Number},
    LinearAlgebra.Adjoint{<:Number}, LinearAlgebra.Transpose{<:Number},
}
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::_PinArray)::Nothing
    ids = st.ids
    for id in _buffer_dataids(x)
        push!(ids, id)
    end
    return nothing
end
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x::Tuple)::Nothing
    for el in x
        _collect_pin_ids!(st, el)
    end
    return nothing
end
@inline function _collect_pin_ids!(st::_ReclaimPinStacks, x)::Nothing
    push!(st.objs, x)
    return nothing
end

@inline function _with_reclaim_pins(f::F, pins) where {F}
    (isnothing(pins) || (pins isa Tuple && isempty(pins))) && return f()
    st = _get_reclaim_pin_stacks()
    id_mark = length(st.ids)
    obj_mark = length(st.objs)
    _collect_pin_ids!(st, pins)
    try
        return f()
    finally
        _pop_to!(st.ids, id_mark)
        _pop_to!(st.objs, obj_mark)
    end
end

@inline function _with_reclaim_pins(f::F, a, b) where {F}
    st = _get_reclaim_pin_stacks()
    id_mark = length(st.ids)
    obj_mark = length(st.objs)
    _collect_pin_ids!(st, a)
    _collect_pin_ids!(st, b)
    try
        return f()
    finally
        _pop_to!(st.ids, id_mark)
        _pop_to!(st.objs, obj_mark)
    end
end

@inline function _with_reclaim_pins(f::F, a, b, c) where {F}
    st = _get_reclaim_pin_stacks()
    id_mark = length(st.ids)
    obj_mark = length(st.objs)
    _collect_pin_ids!(st, a)
    _collect_pin_ids!(st, b)
    _collect_pin_ids!(st, c)
    try
        return f()
    finally
        _pop_to!(st.ids, id_mark)
        _pop_to!(st.objs, obj_mark)
    end
end

@inline function _with_reclaim_pins(f::F, a, b, c, d, e) where {F}
    st = _get_reclaim_pin_stacks()
    id_mark = length(st.ids)
    obj_mark = length(st.objs)
    _collect_pin_ids!(st, a)
    _collect_pin_ids!(st, b)
    _collect_pin_ids!(st, c)
    _collect_pin_ids!(st, d)
    _collect_pin_ids!(st, e)
    try
        return f()
    finally
        _pop_to!(st.ids, id_mark)
        _pop_to!(st.objs, obj_mark)
    end
end

@inline function _record_reclaim_pin_id!(id::UInt, delta::Int)::Nothing
    @lock _RECLAIM_PIN_LOCK begin
        cur = get(_RECLAIM_PINNED_BUFFERS, id, 0) + delta
        if cur <= 0
            delete!(_RECLAIM_PINNED_BUFFERS, id)
        else
            _RECLAIM_PINNED_BUFFERS[id] = cur
        end
        _RECLAIM_PINNED_COUNT[] = length(_RECLAIM_PINNED_BUFFERS)
    end
    return nothing
end

_record_reclaim_pins!(::Nothing, ::Int)::Nothing = nothing
_record_reclaim_pins!(::Missing, ::Int)::Nothing = nothing
function _record_reclaim_pins!(x::TensorMap, delta::Int)::Nothing
    for id in _buffer_dataids(x.data)
        _record_reclaim_pin_id!(id, delta)
    end
    return nothing
end
function _record_reclaim_pins!(x::DiagonalTensorMap, delta::Int)::Nothing
    for id in _buffer_dataids(x.data)
        _record_reclaim_pin_id!(id, delta)
    end
    return nothing
end
_record_reclaim_pins!(x::TensorKit.AdjointTensorMap, delta::Int)::Nothing =
    _record_reclaim_pins!(parent(x), delta)
function _record_reclaim_pins!(x::AbstractBlockTensorMap, delta::Int)::Nothing
    for b in BlockTensorKit.nonzero_values(x)
        _record_reclaim_pins!(b, delta)
    end
    return nothing
end
_record_reclaim_pins!(::AbstractTensorMap, ::Int)::Nothing = nothing
function _record_reclaim_pins!(x::_PinArray, delta::Int)::Nothing
    for id in _buffer_dataids(x)
        _record_reclaim_pin_id!(id, delta)
    end
    return nothing
end
function _record_reclaim_pins!(x::Tuple, delta::Int)::Nothing
    for el in x
        _record_reclaim_pins!(el, delta)
    end
    return nothing
end
_record_reclaim_pins!(x, ::Int)::Nothing = nothing

@noinline function _push_pin_stack!(st::Union{Nothing, _ReclaimPinStacks}, delta::Int)::Nothing
    st === nothing && return nothing
    ids = st.ids
    for i in eachindex(ids)
        _record_reclaim_pin_id!(@inbounds(ids[i]), delta)
    end
    objs = st.objs
    for i in eachindex(objs)
        _record_reclaim_pins!(@inbounds(objs[i]), delta)
    end
    return nothing
end

@inline function _is_tensor_reclaim_pinned(x)::Bool
    isnothing(x) && return false
    _RECLAIM_PINNED_COUNT[] == 0 && return false
    return _is_tensor_reclaim_pinned_slow(x)
end

@noinline function _is_tensor_reclaim_pinned_slow(x)::Bool
    if x isa TensorMap
        ids = _buffer_dataids(x.data)
        isempty(ids) && return false
        return @lock _RECLAIM_PIN_LOCK any(id -> haskey(_RECLAIM_PINNED_BUFFERS, id), ids)
    elseif x isa DiagonalTensorMap
        ids = _buffer_dataids(x.data)
        isempty(ids) && return false
        return @lock _RECLAIM_PIN_LOCK any(id -> haskey(_RECLAIM_PINNED_BUFFERS, id), ids)
    elseif x isa AbstractBlockTensorMap
        for b in BlockTensorKit.nonzero_values(x)
            _is_tensor_reclaim_pinned_slow(b) && return true
        end
        return false
    elseif x isa _PinArray
        ids = _buffer_dataids(x)
        isempty(ids) && return false
        return @lock _RECLAIM_PIN_LOCK any(id -> haskey(_RECLAIM_PINNED_BUFFERS, id), ids)
    elseif x isa TensorKit.AdjointTensorMap
        return _is_tensor_reclaim_pinned_slow(parent(x))
    end
    return false
end

@noinline function _reclaim_device_memory_with_pins!(
        pins::Tuple;
        include_pinned::Bool = false,
        gc::Bool = false,
        clear_host_caches::Bool = false,
    )::Nothing
    return _with_reclaim_pins(pins) do
        reclaim_device_memory!(; include_pinned, gc, clear_host_caches)
    end
end

"""
    reclaim_gpu_caches!(; include_pinned::Bool = false)::Nothing

Reclaim cached GPU scratch, SVD parameter, grouped GEMM, and cuTENSOR plan buffers.
A no-op on `HostBackend`.
"""
function reclaim_gpu_caches!(; include_pinned::Bool = false)::Nothing
    return device_reclaim_caches!(active_device_backend(); include_pinned)
end

# Trim TensorKit's KrylovKit inner-product weights cache when its tracked bytes strictly
# exceed `Defaults.tk_cache_trim_threshold_bytes()` (default 256 MiB, `MPSKIT_TK_CACHE_TRIM_BYTES`),
# unless opted out via `MPSKIT_TK_CACHE_TRIM=off` / `Defaults.set_tk_cache_trim!(:off)`.
# Leaves `MemoizationKit` structure and tree-transformer caches intact so steady-state
# performance is unchanged.
function _maybe_trim_tk_weights_cache!()::Nothing
    Defaults.tk_cache_trim_mode() === :auto || return nothing
    isdefined(TensorKit, :cache_bytes) && isdefined(TensorKit, :empty_caches!) || return nothing
    threshold = Defaults.tk_cache_trim_threshold_bytes()
    if TensorKit.cache_bytes(; weights_only = true) > threshold
        TensorKit.empty_caches!(; weights_only = true)
    end
    return nothing
end

# Trim TensorKit's GPU device tree-transformer caches (`device_treebraider`,
# `device_treetransposer`, `device_treetracer`, `device_treetwister`) when their tracked
# bytes strictly exceed `Defaults.tk_device_cache_trim_threshold_bytes()` (default 256 MiB,
# `MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES`), unless opted out via `MPSKIT_TK_CACHE_TRIM=off` /
# `Defaults.set_tk_cache_trim!(:off)`.
function _maybe_trim_tk_device_cache!()::Nothing
    Defaults.tk_cache_trim_mode() === :auto || return nothing
    isdefined(TensorKit, :cache_bytes) && isdefined(TensorKit, :empty_caches!) || return nothing
    threshold = Defaults.tk_device_cache_trim_threshold_bytes()
    if TensorKit.cache_bytes(; device_only = true) > threshold
        TensorKit.empty_caches!(; device_only = true)
    end
    return nothing
end

"""
    reclaim_device_memory!(;
        include_pinned::Bool = false,
        gc::Bool = true,
        clear_host_caches::Bool = false,
    )::Nothing

Reclaim idle GPU caches, run optional garbage collection, trim or clear TensorKit's global
host caches, and return freed blocks to the CUDA memory pool via `CUDA.reclaim()`.

When `clear_host_caches = true`, all TensorKit global caches are emptied via
`TensorKit.empty_globalcaches!()`. When `clear_host_caches = false` (default), TensorKit's
KrylovKit inner-product weights cache is still trimmed if its size exceeds
`MPSKIT_TK_CACHE_TRIM_BYTES` (default `256 MiB`), and TensorKit's GPU device
tree-transformer caches are trimmed if their size exceeds
`MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES` (default `256 MiB`), unless disabled via
`MPSKIT_TK_CACHE_TRIM=off`.

Intended to be called **between** bond-dimension (`χ`) rounds after dropping old states,
environments, and any held `GraphCapturedOperator` / `LazyGraphCapturedOperator` wrappers
(call `MPSKit.release!(op)` on those first).

When `MPSKitCUDAExt` is loaded and the active or default CUDA stream is currently capturing,
this function is a no-op so stream capture is never disrupted. Without `MPSKitCUDAExt`, only
the requested garbage collection and host cache trimming/clearing run.
"""
function reclaim_device_memory!(;
        include_pinned::Bool = false,
        gc::Bool = true,
        clear_host_caches::Bool = false,
    )::Nothing
    b = active_device_backend()
    is_capturing(b) && return nothing
    st = _current_reclaim_pin_stacks()
    st === nothing || _push_pin_stack!(st, 1)
    try
        gc && GC.gc(true)
        device_reclaim_caches!(b; include_pinned)
        if clear_host_caches && isdefined(TensorKit, :empty_globalcaches!)
            TensorKit.empty_globalcaches!()
        else
            _maybe_trim_tk_weights_cache!()
            _maybe_trim_tk_device_cache!()
        end
        gc && GC.gc(false)
        device_reclaim_pool!(b)
    finally
        st === nothing || _push_pin_stack!(st, -1)
    end
    return nothing
end

const _CACHE_AUTO_RECLAIM = Defaults._CachedConfig{Symbol}(:auto)

@inline function _auto_reclaim_mode()::Symbol
    ov = Defaults._current_config_override(:auto_reclaim)
    ov !== nothing && return ov::Symbol
    return Defaults._get_cached_config(_CACHE_AUTO_RECLAIM) do
        raw = get(ENV, "MPSKIT_AUTO_RECLAIM", "")
        isempty(raw) && return :auto
        s = lowercase(strip(raw))
        s in ("auto", "on", "true", "1") && return :auto
        s in ("off", "false", "0") && return :off
        throw(
            ArgumentError(
                "invalid MPSKIT_AUTO_RECLAIM=$(repr(raw)), expected \"auto\" or \"off\""
            )
        )
    end
end

# Lightweight per-round device cache/pool reclaim (no full GC). Called automatically at the
# end of device-backed `changebonds`/`changebonds!` rounds unless `MPSKIT_AUTO_RECLAIM=off`.
@inline function _maybe_auto_reclaim!(x)::Nothing
    b = device_backend(TensorKit.storagetype(x))
    is_device(b) || return nothing
    _auto_reclaim_mode() === :auto || return nothing
    is_capturing(b) && return nothing
    device_reclaim_caches!(b)
    _maybe_trim_tk_weights_cache!()
    _maybe_trim_tk_device_cache!()
    device_reclaim_pool!(b)
    return nothing
end

"""
    gpu_fp32_to_fp64_ratio()::Float64

Return the active accelerator device's FP32-to-FP64 throughput ratio (`t_fp64 / t_fp32`),
cached per physical device ID when a device backend is loaded. Returns `1.0` on `HostBackend`
or when no functional GPU is available.
"""
function gpu_fp32_to_fp64_ratio()::Float64
    return device_fp32_to_fp64_ratio(active_device_backend())
end
