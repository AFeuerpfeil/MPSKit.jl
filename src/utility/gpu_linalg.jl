# -----------------------------------------------------------------------------
# TieredGPUSVD & TieredGPUQR Algorithms, MAK Hooks, Zero-Piracy GPU Resolvers,
# and CPU Fallback Solvers
# -----------------------------------------------------------------------------

"""
    TieredGPUSVD(; cpu_max_elems = 24576, cpu_total_max = 131072,
                   gram_max_dim = 1024, cond_guard = nothing,
                   promote_f64 = true) <: MatrixAlgebraKit.AbstractAlgorithm

Tiered SVD algorithm for `CuArray`-backed `TensorMap`s (with CPU LAPACK fallback):

- **Tier 0 (`min(m, n) == 1`)**: analytic rank-1 SVD (zero cuSOLVER/LAPACK call).
- **Tier 1 (CPU-hybrid, single DMA)**: when every block satisfies
  `min(m, n) == 1 || m * n <= cpu_max_elems` and total elements `<= cpu_total_max`,
  performs one pinned D2H transfer of flat `t.data`, runs CPU `LAPACK.gesdd!`
  (in `Float64`/`ComplexF64` when `promote_f64 == true` and `real(T) === Float32`,
  parallelized across independent sectors via `Threads.@threads` when
  `BLAS.get_num_threads() == 1`), runs exact host `TensorKit` truncation
  (`findtruncated_svd` + `truncation_error!`), and uploads truncated `(U, S, Vᴴ)`
  cast back to `(T, real(T), T)` in one pinned H2D transfer per output factor.
- **Tier 2 (Batched Gram `eigh` on GPU)**: for `1 < min(m, n) <= gram_max_dim`,
  forms the smaller Hermitian Gram matrix (`A Aᴴ` or `Aᴴ A`), eigendecomposes
  via `syevjBatched`/`heevjBatched` (`<= 32`), `cusolverDnXsyevBatched`, or
  `cusolverDnXsyevd`, truncates on host, and recovers the complementary factor.
  When `promote_f64 == true` and `real(T) === Float32`, Gram formation,
  eigensolve, and optional CholeskyQR2/Householder reorthogonalization run in
  on-device `Float64`/`ComplexF64`. Otherwise, any sector with kept
  `σ_min / σ_max < cond_guard` (default `1e-2` for `Float32`, `1e-6` for
  `Float64`) falls back selectively to exact SVD.
- **Tier 3 fallback**: blocks exceeding `gram_max_dim` fall back to CPU LAPACK
  (small), `cusolverDnXgesvdp` (`promote_f64 == true`), or `MatrixAlgebraKit.Jacobi()`.
"""
struct TieredGPUSVD <: MatrixAlgebraKit.AbstractAlgorithm
    cpu_max_elems::Int
    cpu_total_max::Int
    gram_max_dim::Int
    cond_guard::Union{Nothing, Float64}
    promote_f64::Bool
    function TieredGPUSVD(;
            cpu_max_elems::Int = 24576,
            cpu_total_max::Int = 131072,
            gram_max_dim::Int = 1024,
            cond_guard::Union{Nothing, Real} = nothing,
            promote_f64::Bool = true,
        )
        cpu_max_elems >= 0 || throw(ArgumentError("cpu_max_elems must be >= 0, got $cpu_max_elems"))
        cpu_total_max >= 0 || throw(ArgumentError("cpu_total_max must be >= 0, got $cpu_total_max"))
        gram_max_dim >= 0 || throw(ArgumentError("gram_max_dim must be >= 0, got $gram_max_dim"))
        cg = cond_guard === nothing ? nothing : Float64(cond_guard)
        if cg !== nothing && !(cg >= 0.0 && isfinite(cg))
            throw(ArgumentError("cond_guard must be finite and >= 0 or nothing, got $cond_guard"))
        end
        return new(cpu_max_elems, cpu_total_max, gram_max_dim, cg, promote_f64)
    end
end

"""
    TieredGPUQR(; cpu_max_dim = 64, cpu_total_max = 131072,
                  use_cholesky_qr2 = true, positive = true,
                  promote_f64 = true) <: MatrixAlgebraKit.AbstractAlgorithm

Tiered QR/LQ orthogonalization algorithm for `CuArray`-backed `TensorMap`s
(with CPU LAPACK fallback):

- **Tier 1 (CPU-hybrid, single DMA)**: when total elements `<= cpu_total_max`
  and every block satisfies `min(m, n) <= cpu_max_dim`, performs one pinned D2H
  copy, runs CPU `LAPACK.geqrf!`/`ungqr!` or `gelqf!`/`unglq!` (in
  `Float64`/`ComplexF64` when `promote_f64 == true` and `real(T) === Float32`,
  parallelized across independent sectors via `Threads.@threads` when
  `BLAS.get_num_threads() == 1`) with optional positive diagonal gauge fixing,
  and performs one pinned H2D upload per output factor cast back to `T`.
- **Tier 2 (CholeskyQR2 on GPU)**: for well-conditioned tall (`m >= n`, QR) or
  wide (`m <= n`, LQ) blocks when `use_cholesky_qr2 == true`, runs two-pass
  CholeskyQR directly on GPU (no `orgqr!`, no transpose for LQ).
- **Tier 3 fallback**: non-PD or ill-conditioned blocks fall back cleanly to
  CPU LAPACK (small) or `MatrixAlgebraKit.Householder(; positive)` (large).
"""
struct TieredGPUQR <: MatrixAlgebraKit.AbstractAlgorithm
    cpu_max_dim::Int
    cpu_total_max::Int
    use_cholesky_qr2::Bool
    positive::Bool
    promote_f64::Bool
    function TieredGPUQR(;
            cpu_max_dim::Int = 64,
            cpu_total_max::Int = 131072,
            use_cholesky_qr2::Bool = true,
            positive::Bool = true,
            promote_f64::Bool = true,
        )
        cpu_max_dim >= 0 || throw(ArgumentError("cpu_max_dim must be >= 0, got $cpu_max_dim"))
        cpu_total_max >= 0 || throw(ArgumentError("cpu_total_max must be >= 0, got $cpu_total_max"))
        return new(cpu_max_dim, cpu_total_max, use_cholesky_qr2, positive, promote_f64)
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
    for (c, b) in blocks(t)
        copy!(block(dst, c), b)
    end
    return dst
end

_copy_tensor_cast!(dst::TensorMap, src::TensorMap) = (copyto!(dst.data, src.data); dst)
function _copy_tensor_cast!(dst::AbstractTensorMap, src::AbstractTensorMap)
    for (c, b) in blocks(src)
        copy!(block(dst, c), b)
    end
    return dst
end

@inline function _svd_cond_guard(alg::TieredGPUSVD, ::Type{Tr})::Tr where {Tr <: AbstractFloat}
    alg.cond_guard !== nothing && return convert(Tr, alg.cond_guard)
    return Tr === Float32 ? convert(Tr, 1.0e-2) : convert(Tr, 1.0e-6)
end

# Zero-piracy GPU algorithm resolvers (extended by `MPSKitCUDAExt` for `CuArray`-backed tensors).
# On CPU (`Vector` storage), `_default_gpu_*` inline to `nothing` and const-fold away.
@inline _default_gpu_svd_alg(x) = nothing
@inline _default_gpu_orth_alg(x; positive::Bool = true) = nothing

@inline _resolve_svd_alg(alg, x) = alg
@inline function _resolve_svd_alg(alg::MatrixAlgebraKit.DefaultAlgorithm, x)
    isempty(alg.kwargs) || return alg
    g = _default_gpu_svd_alg(x)
    return isnothing(g) ? alg : g
end
@inline function _resolve_svd_alg(alg::MatrixAlgebraKit.TruncatedAlgorithm, x)
    inner = _resolve_svd_alg(alg.alg, x)
    return inner === alg.alg ? alg : MatrixAlgebraKit.TruncatedAlgorithm(inner, alg.trunc)
end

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
@inline function _resolve_orth_alg(alg::MatrixAlgebraKit.LeftOrthViaSVD, x)
    inner = _resolve_svd_alg(alg.alg, x)
    return inner === alg.alg ? alg : MatrixAlgebraKit.LeftOrthViaSVD(inner)
end
@inline function _resolve_orth_alg(alg::MatrixAlgebraKit.RightOrthViaSVD, x)
    inner = _resolve_svd_alg(alg.alg, x)
    return inner === alg.alg ? alg : MatrixAlgebraKit.RightOrthViaSVD(inner)
end
@inline function _resolve_orth_alg(alg::MatrixAlgebraKit.LeftOrthViaQR, x)
    inner = _resolve_orth_alg(alg.alg, x)
    return inner === alg.alg ? alg : MatrixAlgebraKit.LeftOrthViaQR(inner)
end
@inline function _resolve_orth_alg(alg::MatrixAlgebraKit.RightOrthViaLQ, x)
    inner = _resolve_orth_alg(alg.alg, x)
    return inner === alg.alg ? alg : MatrixAlgebraKit.RightOrthViaLQ(inner)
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
    if alg.alg.promote_f64 && real(T) === Float32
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

# Disambiguate BlockTensorKit.AbstractBlockTensorMap vs TieredGPUQR
function MatrixAlgebraKit.qr_compact!(t::BlockTensorKit.AbstractBlockTensorMap, out, alg::TieredGPUQR)
    cpu_alg = MatrixAlgebraKit.Householder(; positive = alg.positive)
    return out === nothing ? MatrixAlgebraKit.qr_compact!(t, cpu_alg) : MatrixAlgebraKit.qr_compact!(t, out, cpu_alg)
end
function MatrixAlgebraKit.lq_compact!(t::BlockTensorKit.AbstractBlockTensorMap, out, alg::TieredGPUQR)
    cpu_alg = MatrixAlgebraKit.Householder(; positive = alg.positive)
    return out === nothing ? MatrixAlgebraKit.lq_compact!(t, cpu_alg) : MatrixAlgebraKit.lq_compact!(t, out, cpu_alg)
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

"""
    reclaim_gpu_caches!(; include_pinned::Bool = false)::Nothing

Reclaim cached GPU scratch, SVD parameter, grouped GEMM, and cuTENSOR plan buffers.
A no-op when `MPSKitCUDAExt` is not loaded.
"""
function reclaim_gpu_caches!(; include_pinned::Bool = false)::Nothing
    ext = Base.get_extension(@__MODULE__, :MPSKitCUDAExt)
    isnothing(ext) || ext.reclaim_gpu_caches!(; include_pinned)
    return nothing
end
