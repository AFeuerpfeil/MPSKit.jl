# -----------------------------------------------------------------------------
# Runtime GPU FP32/FP64 Precision Ratio Probe & Adaptive Promotion Policy
# -----------------------------------------------------------------------------

# Threshold separating fast-FP64 datacenter GPUs (V100/A100/H100/B200: ratio 2)
# from low-FP64 GPUs (T4/L4/L40S/B40/Ada/RTX: ratio 16-64).
const _LOW_FP64_RATIO_THRESHOLD = 8.0
const _GPU_FP64_PROBE_DIM = 512
const _GPU_FP64_PROBE_ITERS = 3

const _GPU_FP64_PROBE_LOCK = ReentrantLock()
const _GPU_FP64_RATIO_CACHE = Dict{Int, Float64}()
const _GPU_FP64_RATIO_OVERRIDE = Ref{Union{Nothing, Float64}}(nothing)

# Parse optional `MPSKIT_GPU_FP64_MODE` env override ("auto" | "always" | "low_fp64").
# Returns `nothing` for "auto" / unset, `1.0` for "always" (force F64), or `64.0` for "low_fp64".
function _env_gpu_fp64_ratio_override()::Union{Nothing, Float64}
    raw = get(ENV, "MPSKIT_GPU_FP64_MODE", "")
    isempty(raw) && return nothing
    mode = lowercase(strip(raw))
    mode == "auto" && return nothing
    mode == "always" && return 1.0
    mode == "low_fp64" && return 64.0
    @warn "Ignoring unrecognized MPSKIT_GPU_FP64_MODE (expected auto|always|low_fp64)" value = raw maxlog = 1
    return nothing
end

function _set_gpu_fp64_ratio_override!(ratio::Union{Nothing, Real})::Union{Nothing, Float64}
    val = if ratio === nothing
        nothing
    else
        r = Float64(ratio)
        (isfinite(r) && r > 0.0) || throw(ArgumentError("FP32/FP64 ratio override must be finite and > 0 or nothing, got $ratio"))
        r
    end
    @lock _GPU_FP64_PROBE_LOCK begin
        _GPU_FP64_RATIO_OVERRIDE[] = val
    end
    return val
end

function _reset_gpu_fp64_probe_cache!()::Nothing
    @lock _GPU_FP64_PROBE_LOCK begin
        empty!(_GPU_FP64_RATIO_CACHE)
    end
    return nothing
end

const _CU_SINGLE_TO_DOUBLE_PERF_RATIO_FALLBACK = 87
const _CU_SINGLE_TO_DOUBLE_PERF_RATIO_ATTR =
    isdefined(CUDA, :DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO) ?
    CUDA.DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO :
    isdefined(CUDA.CUDACore, :CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO) ?
    CUDA.CUDACore.CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO :
    CUDA.CUDACore.CUdevice_attribute(_CU_SINGLE_TO_DOUBLE_PERF_RATIO_FALLBACK)

function _gpu_driver_fp32_to_fp64_ratio(dev::CUDA.CuDevice)::Union{Nothing, Float64}
    return try
        r = Int(CUDA.attribute(dev, _CU_SINGLE_TO_DOUBLE_PERF_RATIO_ATTR))
        r > 0 ? Float64(r) : nothing
    catch err
        err isa CUDA.CuError || rethrow()
        nothing
    end
end

# Tiny cuBLAS 512x512 GEMM micro-probe (Float32 vs Float64). Only called when not capturing
# a CUDA graph; frees all temporary buffers before returning. Returns `nothing` on OOM/error.
function _gpu_gemm_fp32_to_fp64_ratio(did::Int)::Union{Nothing, Float64}
    _is_gemm_capturing() && return nothing
    n = _GPU_FP64_PROBE_DIM
    iters = _GPU_FP64_PROBE_ITERS
    return try
        _with_gemm_dev(did) do
            A32 = nothing; B32 = nothing; C32 = nothing
            A64 = nothing; B64 = nothing; C64 = nothing
            ev0 = nothing; ev1 = nothing
            try
                A32 = CUDA.fill(Float32(0.01), n, n)
                B32 = CUDA.fill(Float32(0.01), n, n)
                C32 = CUDA.zeros(Float32, n, n)
                A64 = CUDA.fill(0.01, n, n)
                B64 = CUDA.fill(0.01, n, n)
                C64 = CUDA.zeros(Float64, n, n)
                st = CUDA.stream()
                ev0 = CUDA.CuEvent()
                ev1 = CUDA.CuEvent()
                # Warm up both cuBLAS kernels so handle init & JIT do not skew timing.
                cuBLAS.gemm!('N', 'N', one(Float32), A32, B32, zero(Float32), C32)
                cuBLAS.gemm!('N', 'N', one(Float64), A64, B64, zero(Float64), C64)
                CUDA.synchronize(st)

                CUDA.record(ev0, st)
                for _ in 1:iters
                    cuBLAS.gemm!('N', 'N', one(Float32), A32, B32, zero(Float32), C32)
                end
                CUDA.record(ev1, st)
                CUDA.synchronize(ev1)
                t32 = Float64(CUDA.elapsed(ev0, ev1))

                CUDA.record(ev0, st)
                for _ in 1:iters
                    cuBLAS.gemm!('N', 'N', one(Float64), A64, B64, zero(Float64), C64)
                end
                CUDA.record(ev1, st)
                CUDA.synchronize(ev1)
                t64 = Float64(CUDA.elapsed(ev0, ev1))

                (isfinite(t32) && isfinite(t64) && t32 > 0.0 && t64 > 0.0) ? (t64 / t32) : nothing
            finally
                C64 !== nothing && _safe_unsafe_free!(C64)
                B64 !== nothing && _safe_unsafe_free!(B64)
                A64 !== nothing && _safe_unsafe_free!(A64)
                C32 !== nothing && _safe_unsafe_free!(C32)
                B32 !== nothing && _safe_unsafe_free!(B32)
                A32 !== nothing && _safe_unsafe_free!(A32)
            end
        end
    catch err
        (err isa CUDA.OutOfGPUMemoryError || err isa CUDA.CuError) || rethrow()
        nothing
    end
end

"""
    _gpu_fp32_to_fp64_ratio(dev_id::Int = Int(CUDA.deviceid(CUDA.device())))::Float64

Return the effective FP32-to-FP64 throughput ratio (`t_fp64 / t_fp32`) for CUDA device
`dev_id`, caching the probed hardware value per physical device ID behind a lock.

Resolution order:
1. Internal test override (`_set_gpu_fp64_ratio_override!`) if set.
2. `ENV["MPSKIT_GPU_FP64_MODE"]` (`"always"` -> `1.0`, `"low_fp64"` -> `64.0`, `"auto"`/unset -> probe).
3. Cached per-device hardware ratio.
4. When not capturing a CUDA graph, queries
   `CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO` (attribute 87) and falls back
   to a tiny 512×512 cuBLAS `gemm!` micro-probe if the driver attribute is unavailable; if the
   driver attribute is available and positive, it is returned directly (zero-sync,
   graph-capture-safe) without launching warmup kernels unless the attribute is missing.
"""
function _gpu_fp32_to_fp64_ratio(dev_id::Int = Int(CUDA.deviceid(CUDA.device())))::Float64
    ov = @lock _GPU_FP64_PROBE_LOCK _GPU_FP64_RATIO_OVERRIDE[]
    ov !== nothing && return ov
    env_ov = _env_gpu_fp64_ratio_override()
    env_ov !== nothing && return env_ov
    cached = @lock _GPU_FP64_PROBE_LOCK get(_GPU_FP64_RATIO_CACHE, dev_id, nothing)
    cached !== nothing && return cached

    dev = CUDA.CuDevice(dev_id)
    drv = _gpu_driver_fp32_to_fp64_ratio(dev)
    if drv !== nothing && drv > 0.0
        @lock _GPU_FP64_PROBE_LOCK begin
            _GPU_FP64_RATIO_CACHE[dev_id] = drv
        end
        return drv
    end

    # Driver attribute unavailable: fall back to a one-time micro-probe outside capture.
    if _is_gemm_capturing()
        return 1.0
    end
    probed = _gpu_gemm_fp32_to_fp64_ratio(dev_id)
    ratio = (probed !== nothing && isfinite(probed) && probed > 0.0) ? probed : 1.0
    if probed !== nothing
        @lock _GPU_FP64_PROBE_LOCK begin
            _GPU_FP64_RATIO_CACHE[dev_id] = ratio
        end
    end
    return ratio
end

@inline function _gpu_is_low_fp64(dev_id::Int = Int(CUDA.deviceid(CUDA.device())))::Bool
    return _gpu_fp32_to_fp64_ratio(dev_id) >= _LOW_FP64_RATIO_THRESHOLD
end

@inline function _gpu_prefer_f32_first_svd(
        alg::TieredGPUSVD, ::Type{Tr}, n_blocks::Int, max_dim::Int, dev_id::Int,
    )::Bool where {Tr}
    Tr === Float32 || return false
    (alg.promote_f64 && alg.adaptive_f64) || return false
    _gpu_is_low_fp64(dev_id) || return false
    # On low-FP64 GPUs, multi-sector SVDs and moderate blocks benefit strongly from F32-first
    # Gram with per-block F64 escalation; single huge blocks stay on F64 Gram.
    return n_blocks >= 2 || max_dim <= 512
end

@inline function _gpu_prefer_f32_first_qr(
        alg::TieredGPUQR, ::Type{Tr}, dev_id::Int,
    )::Bool where {Tr}
    Tr === Float32 || return false
    (alg.promote_f64 && alg.adaptive_f64) || return false
    return _gpu_is_low_fp64(dev_id)
end

function gpu_fp32_to_fp64_ratio()::Float64
    CUDA.functional() || return 1.0
    return _gpu_fp32_to_fp64_ratio()
end
