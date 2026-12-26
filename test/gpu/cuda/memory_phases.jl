println("
----------------------------------------------
|   CUDA MEMLOG (E11), E3/E7/E8 phases       |
----------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: Defaults, MemoryStorage, HostEnvStorage, release_environments!, recalculate!
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, nonzero_values
using KrylovKit
using CUDA, cuTENSOR
using Adapt
using Random

_mp_tensor_bytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_mp_tensor_bytes(t::BlockTensorMap) = sum(_mp_tensor_bytes, parent(t); init = Int64(0))
_mp_tensor_bytes(t::SparseBlockTensorMap) = sum(_mp_tensor_bytes, nonzero_values(t); init = Int64(0))
_mp_env_bytes(envs) =
    sum(_mp_tensor_bytes, envs.GLs; init = Int64(0)) +
    sum(_mp_tensor_bytes, envs.GRs; init = Int64(0))
_mp_state_bytes(ψ) =
    sum(_mp_tensor_bytes, ψ.AL; init = Int64(0)) +
    sum(_mp_tensor_bytes, ψ.AR; init = Int64(0)) +
    sum(_mp_tensor_bytes, ψ.C; init = Int64(0)) +
    sum(_mp_tensor_bytes, ψ.AC; init = Int64(0))

function _mp_pool()
    tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(tmp)
    CUDA.synchronize()
    return CUDA.memory_pool(CUDA.device())
end

function _mp_pool_curr()::Int64
    CUDA.synchronize()
    pool = _mp_pool()
    if isdefined(CUDA.CUDACore, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT)
        return Int64(CUDA.CUDACore.attribute(UInt64, pool, CUDA.CUDACore.CU_MEMPOOL_ATTR_USED_MEM_CURRENT))
    end
    u = CUDA.used_memory()
    return ismissing(u) ? Int64(0) : Int64(u)
end

function _mp_reset_hwm!()
    CUDA.synchronize()
    pool = _mp_pool()
    if isdefined(CUDA.CUDACore, :CU_MEMPOOL_ATTR_USED_MEM_HIGH)
        CUDA.CUDACore.attribute!(pool, CUDA.CUDACore.CU_MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    end
    return pool
end

function _mp_read_hwm(pool)::Int64
    CUDA.synchronize()
    if isdefined(CUDA.CUDACore, :CU_MEMPOOL_ATTR_USED_MEM_HIGH)
        return Int64(CUDA.CUDACore.attribute(UInt64, pool, CUDA.CUDACore.CU_MEMPOOL_ATTR_USED_MEM_HIGH))
    end
    return _mp_pool_curr()
end

function _mp_settle!()
    CUDA.synchronize()
    GC.gc(true)
    MPSKit.reclaim_gpu_caches!()
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

function _mp_make_sumspace_ham(T, L::Int, range_max::Int = 6)
    P = ℂ^2
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    terms = Pair[]
    for i in 1:L
        push!(terms, (i,) => T(0.7) * X)
        for r in 1:range_max
            c = T(0.65^r)
            push!(terms, (i, i + r) => c * (Z ⊗ Z))
        end
    end
    H_cpu = InfiniteMPOHamiltonian(PeriodicVector(fill(P, L)), terms...)
    H_cpu = changebonds(H_cpu, SvdCut(; trunc = trunctol(; rtol = 1.0e-5)))
    return adapt(CuArray{T}, H_cpu)
end

const _MP_T = ComplexF32
const _MP_L = 2
const _MP_H_SHARED = Ref{Any}(nothing)
function _mp_shared_ham()
    if _MP_H_SHARED[] === nothing
        _MP_H_SHARED[] = _mp_make_sumspace_ham(_MP_T, _MP_L, 6)
    end
    return _MP_H_SHARED[]
end

@testset "E11 GPU MEMLOG phases & OOM reporting" begin
    T = _MP_T
    L = _MP_L
    Random.seed!(202612)
    H = _mp_shared_ham()
    ψ_cpu = InfiniteMPS(rand, T, fill(ℂ^2, L), fill(ℂ^12, L))
    ψ = adapt(CuArray{T}, ψ_cpu)

    tmp = tempname() * ".jsonl"
    try
        withenv("MPSKIT_MEMLOG" => tmp) do
            MPSKit._reset_decision_log!()
            ψ1, envs1, _ = find_groundstate(
                ψ, H, VUMPS(; verbosity = 0, maxiter = 2, alg_environments = Defaults.alg_environments(T; krylovdim = 6))
            )
            ψ2, envs2 = changebonds!(
                ψ1, H, OptimalExpand(; trunc = truncrank(4)), envs1; envs_policy = :reuse_inplace
            )
            release_environments!(envs2)

            # Synthetic OOM catch/log/rethrow verification
            oom_err = CUDA.OutOfGPUMemoryError(12345)
            caught = try
                MPSKit._with_memlog(:oom_test; iter = 9, is_dev = true, v_bytes = Int64(1024)) do
                    throw(oom_err)
                end
                nothing
            catch e
                e
            end
            @test caught === oom_err
        end

        blob = read(tmp, String)
        for tok in (
                "\"phase\":\"vumps_env_init\"",
                "\"phase\":\"vumps_ac\"",
                "\"phase\":\"vumps_c\"",
                "\"phase\":\"vumps_gauge\"",
                "\"phase\":\"vumps_env\"",
                "\"phase\":\"recalculate\"",
                "\"phase\":\"expand_optimal\"",
                "\"phase\":\"changebonds_envs\"",
                "\"event\":\"oom\"",
                "\"phase\":\"oom_test\"",
                "\"device\":\"gpu\"",
                "\"peak_bytes\":",
                "\"host_rss_bytes\":",
            )
            @test occursin(tok, blob)
        end
        @test occursin("\"category\":\"krylov_basis_tier\"", blob)
        @info "MEMLOG GPU sample lines" first_lines = first(readlines(tmp), 4) oom_line = last(readlines(tmp))
    finally
        isfile(tmp) && rm(tmp; force = true)
    end
end

@testset "E7 VRAM held between χ rounds after changebonds! + auto reclaim" begin
    T = _MP_T
    L = _MP_L
    χ0 = 32
    add_χ = 16
    Random.seed!(707)
    H = _mp_shared_ham()
    ψ_cpu = InfiniteMPS(rand, T, fill(ℂ^2, L), fill(ℂ^χ0, L))

    # Warmup
    let ψw = adapt(CuArray{T}, ψ_cpu),
        ew = environments(ψw, H, ψw; storage = MemoryStorage())
        _, ew = changebonds!(ψw, H, OptimalExpand(; trunc = truncrank(add_χ)), ew)
        release_environments!(ew)
    end
    _mp_settle!()

    ψ = adapt(CuArray{T}, ψ_cpu)
    envs = environments(ψ, H, ψ; storage = MemoryStorage())
    _mp_settle!()
    base_old = _mp_pool_curr()

    ψ, envs = changebonds!(ψ, H, OptimalExpand(; trunc = truncrank(add_χ)), envs)
    # Immediately after changebonds! (auto reclaim ran, NO manual GC!)
    used_after_nogc = _mp_pool_curr()
    v_new = _mp_tensor_bytes(envs.GLs[1])
    state_envs_new = _mp_state_bytes(ψ) + _mp_env_bytes(envs)
    _mp_settle!()
    used_after_gc = _mp_pool_curr()

    excess_vs_gc_v = Float64(used_after_nogc - used_after_gc) / Float64(v_new)
    excess_vs_live_v = Float64(used_after_nogc - state_envs_new) / Float64(v_new)
    @info "E7 VRAM between χ rounds" χ0 χ1 = dim(left_virtualspace(ψ, 1)) v_new_MiB = v_new / 2^20 base_old_MiB = base_old / 2^20 used_after_nogc_MiB = used_after_nogc / 2^20 used_after_gc_MiB = used_after_gc / 2^20 state_envs_new_MiB = state_envs_new / 2^20 excess_vs_gc_v excess_vs_live_v
    @test used_after_nogc - used_after_gc <= Int64(2) * v_new

    release_environments!(envs)
    _mp_settle!()
end

@testset "E8 peak VRAM per extra Krylov dimension ≈ 1v" begin
    T = _MP_T
    L = _MP_L
    χ = 48
    K1 = 6
    K2 = 14
    Random.seed!(808)
    H = _mp_shared_ham()
    ψ = adapt(CuArray{T}, InfiniteMPS(rand, T, fill(ℂ^2, L), fill(ℂ^χ, L)))

    # Measure on middle-level GMRES linsolve with explicit OrthonormalBasisSpec()
    # (device-resident basis, avoiding host-staged offload).
    envs_ref = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = K1, basis = KrylovKit.OrthonormalBasisSpec())
    GL1 = envs_ref.GLs[1]
    v_bytes = _mp_tensor_bytes(GL1)
    # Build middle-level diagonal TransferMatrix (level 2)
    @test !MPSKit.isemptylevel(H, 2)
    alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
    diag_ops, λ = MPSKit._diagonal_entries(H, 2)
    T_mid = flip(MPSKit.TransferMatrix(ψ.AL, diag_ops, ψ.AL; allocator = alloc))
    rhs = copy(GL1[2])
    v_level = _mp_tensor_bytes(rhs)
    x0 = zerovector(rhs)

    # Warmup both krylovdims so cuTENSOR / cuBLAS plans are cached before HWM measurement
    for K in (K1, K2)
        alg_w = KrylovKit.GMRES(; tol = 1.0f-12, krylovdim = K, maxiter = 1, basis = KrylovKit.OrthonormalBasisSpec())
        KrylovKit.linsolve(T_mid, rhs, copy(x0), alg_w, one(T), -λ)
    end
    _mp_settle!()

    function _measure_gmres_peak(K::Int)
        alg = KrylovKit.GMRES(; tol = 1.0f-12, krylovdim = K, maxiter = 1, basis = KrylovKit.OrthonormalBasisSpec())
        base = _mp_pool_curr()
        pool = _mp_reset_hwm!()
        x, _ = KrylovKit.linsolve(T_mid, rhs, copy(x0), alg, one(T), -λ)
        peak = _mp_read_hwm(pool)
        MPSKit._free_temp_gpu_tensor!(x)
        _mp_settle!()
        return (; base, peak, delta = peak - base)
    end

    m1 = _measure_gmres_peak(K1)
    m2 = _measure_gmres_peak(K2)
    slope_v = Float64(m2.peak - m1.peak) / Float64((K2 - K1) * v_level)
    @info "E8 GMRES peak per extra krylovdim" χ K1 K2 v_level_MiB = v_level / 2^20 v_total_MiB = v_bytes / 2^20 peak_K1_MiB = m1.peak / 2^20 peak_K2_MiB = m2.peak / 2^20 delta_K1_MiB = m1.delta / 2^20 delta_K2_MiB = m2.delta / 2^20 slope_v
    @test 0.5 <= slope_v <= 2.0

    release_environments!(envs_ref)
    _mp_settle!()
end
