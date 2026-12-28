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
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, SumSpace, eachspace, nonzero_values
using KrylovKit
using CUDA, cuTENSOR
using Adapt
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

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

function _mp_make_sumspace_ham(T, L::Int, D_mid::Int = 6)
    P = ℂ^2
    V1 = ℂ^1
    Vmid = ℂ^D_mid
    Vsum = SumSpace(V1, Vmid, V1)
    Wspace = Vsum ⊗ P ← P ⊗ Vsum
    X_mat = T[0 1; 1 0]
    Z_mat = T[1 0; 0 -1]
    I_mat = T[1 0; 0 1]
    X = TensorMap(X_mat, P ← P)
    # Exact Hermitian multi-exponential ZZ + transverse X interaction:
    #   H = ∑_i 0.7 X_i + ∑_i ∑_{k=1}^{D_mid} c_k λ_k^{r-1} Z_i Z_{i+r}
    # Direct SumSpace JordanMPO avoids SvdCut overhead while keeping W[2,1,1,2] contractive.
    λs = [real(T)(0.35 + 0.30 * (k - 1) / max(D_mid - 1, 1)) for k in 1:D_mid]
    cs = [real(T)(0.65 / D_mid) for _ in 1:D_mid]

    C_arr = zeros(T, 1, 2, 2, D_mid)
    B_arr = zeros(T, D_mid, 2, 2, 1)
    A_arr = zeros(T, D_mid, 2, 2, D_mid)
    for k in 1:D_mid
        sc = T(sqrt(cs[k]))
        C_arr[1, :, :, k] .= sc .* Z_mat
        B_arr[k, :, :, 1] .= sc .* Z_mat
        A_arr[k, :, :, k] .= T(λs[k]) .* I_mat
    end

    Ws = Vector{MPSKit.jordanmpotensortype(spacetype(P), T)}(undef, L)
    for site in 1:L
        W = MPSKit.jordanmpotensortype(spacetype(P), T)(undef, Wspace)
        es = eachspace(W)
        W[1, 1, 1, 2] = TensorMap(copy(C_arr), es[1, 1, 1, 2])
        W[2, 1, 1, 3] = TensorMap(copy(B_arr), es[2, 1, 1, 3])
        W[1, 1, 1, 3] = insertrightunit(insertleftunit(T(0.7) * X, 1), 3)
        W[2, 1, 1, 2] = TensorMap(copy(A_arr), es[2, 1, 1, 2])
        Ws[site] = W
    end
    return adapt(CuArray{T}, InfiniteMPOHamiltonian(Ws))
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
    old_memlog = Defaults.memlog[]
    had_env = haskey(ENV, "MPSKIT_MEMLOG")
    old_env = had_env ? ENV["MPSKIT_MEMLOG"] : ""
    try
        had_env && delete!(ENV, "MPSKIT_MEMLOG")
        MPSKit.reload_config!()
        Defaults.set_memlog!(tmp)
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
            MPSKit._with_memlog(() -> throw(oom_err), :oom_test; iter = 9, is_dev = true, v_bytes = Int64(1024))
            nothing
        catch e
            e
        end
        @test caught === oom_err

        # Real forced OOM: verify pre-reclaim hook captures pre-reclaim snapshot + requested_bytes
        big_req = Int(CUDA.total_memory()) * 2
        forced_err = try
            MPSKit._with_memlog(:oom_forced_test; iter = 10, is_dev = true, v_bytes = Int64(1024)) do
                CUDA.CuVector{UInt8}(undef, big_req)
            end
            nothing
        catch e
            e
        end
        @test forced_err isa CUDA.OutOfGPUMemoryError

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
                "\"phase\":\"oom_forced_test\"",
                "\"requested_bytes\":$(big_req)",
                "\"pre_reclaim_captured\":true",
                "\"pre_reclaim_current_bytes\":",
                "\"pre_reclaim_free_bytes\":",
                "\"callsite\":",
                "\"device\":\"gpu\"",
                "\"peak_bytes\":",
                "\"pool_alloc_bytes\":",
                "\"pool_reserved_bytes\":",
                "\"host_rss_bytes\":",
            )
            @test occursin(tok, blob)
        end
        @test occursin("\"category\":\"krylov_basis_tier\"", blob)
        lines = filter(!isempty, readlines(tmp))
        gpu_lines = filter(
            l -> occursin("\"device\":\"gpu\"", l) &&
                (occursin("\"event\":\"phase_end\"", l) || occursin("\"event\":\"oom\"", l)),
            lines,
        )
        @test !isempty(gpu_lines)
        for l in gpu_lines
            ma = match(r"\"pool_alloc_bytes\":(-?\d+)", l)
            mr = match(r"\"pool_reserved_bytes\":(-?\d+)", l)
            @test ma !== nothing && parse(Int64, ma.captures[1]) >= 0
            @test mr !== nothing && parse(Int64, mr.captures[1]) >= 0
        end
        @info "MEMLOG GPU sample lines" first_lines = first(lines, 4) oom_line = last(gpu_lines)
        oom_lines = filter(l -> occursin("\"phase\":\"oom_forced_test\"", l), lines)
        isempty(oom_lines) || println("FORCED_OOM_JSON=", first(oom_lines))
    finally
        Defaults.set_memlog!(old_memlog)
        if had_env
            ENV["MPSKIT_MEMLOG"] = old_env
        else
            delete!(ENV, "MPSKIT_MEMLOG")
        end
        MPSKit.reload_config!()
        isfile(tmp) && rm(tmp; force = true)
    end
end

_fast_tests || @testset "E7 VRAM held between χ rounds after changebonds! + auto reclaim" begin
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

_fast_tests || @testset "E8 peak VRAM per extra Krylov dimension ≈ 1v" begin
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
