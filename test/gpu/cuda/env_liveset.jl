println("
-------------------------------------------------
|  CUDA Env Live-Set (E1) & Host Mem (E2) Tests |
-------------------------------------------------
")

using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using KrylovKit
using TensorKit
using TensorOperations
using BlockTensorKit: SumSpace, BlockTensorMap, SparseBlockTensorMap, nonzero_values
using MPSKit
using MPSKit: MemoryStorage, DiskStorage, HostEnvStorage, JordanMPOTensor,
    release_environments!, recalculate!, compact_environments!, inbuffer

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _withenv_config(f, pairs...)
    try
        return withenv(pairs...) do
            MPSKit.reload_config!()
            return f()
        end
    finally
        MPSKit.reload_config!()
    end
end

const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

_ls_tensor_bytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_ls_tensor_bytes(t::BlockTensorMap) = sum(_ls_tensor_bytes, parent(t); init = Int64(0))
_ls_tensor_bytes(t::SparseBlockTensorMap) = sum(_ls_tensor_bytes, nonzero_values(t); init = Int64(0))

function _ls_pool_attr(names::Tuple)
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in names
            isdefined(mod, nm) && return getfield(mod, nm)
        end
    end
    return nothing
end

const _LS_ATTR_HIGH = _ls_pool_attr((:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH))
const _LS_ATTR_CUR = _ls_pool_attr((:MEMPOOL_ATTR_USED_MEM_CURRENT, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT))

function _ls_ensure_pool!()
    tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(tmp)
    CUDA.synchronize()
    return CUDA.memory_pool(CUDA.device())
end

function _ls_reset_hw!()
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_LS_ATTR_HIGH) || CUDA.attribute!(pool, _LS_ATTR_HIGH, UInt64(0))
    return pool
end

function _ls_read_hw()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_LS_ATTR_HIGH) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _LS_ATTR_HIGH))
end

function _ls_read_cur()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_LS_ATTR_CUR) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _LS_ATTR_CUR))
end

function _ls_settle!(; reclaim_caches::Bool = false)
    CUDA.synchronize()
    GC.gc(true)
    reclaim_caches && MPSKit.reclaim_gpu_caches!()
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

function _ls_make_jordan_1D1_ham(::Type{T}, L::Int, D::Int; seed::Int = 5050) where {T}
    rng = MersenneTwister(seed)
    P = ℂ^2
    V_virt = SumSpace(ℂ^1, ℂ^D, ℂ^1)
    V_W = V_virt ⊗ P ← P ⊗ V_virt
    Ws = Vector{MPSKit.jordanmpotensortype(ComplexSpace, T)}(undef, L)
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    I2 = TensorMap(T[1 0; 0 1], P ← P)
    for site in 1:L
        W = MPSKit.jordanmpotensortype(ComplexSpace, T)(undef, V_W)
        h_loc = T(0.7) * X + T(0.15 * site) * Z
        W[1, 1, 1, 3] = MPSKit.insertrightunit(MPSKit.insertleftunit(h_loc, 1), 3)
        C_arr = zeros(T, 1, 2, 2, D)
        B_arr = zeros(T, D, 2, 2, 1)
        for a in 1:D
            op = isodd(a) ? Z : X
            w_a = T(0.35 / sqrt(D)) * T(0.9^(a - 1))
            for p1 in 1:2, p2 in 1:2
                C_arr[1, p1, p2, a] = w_a * op[p1, p2]
                B_arr[a, p1, p2, 1] = op[p1, p2]
            end
        end
        W[1, 1, 1, 2] = TensorMap(C_arr, ℂ^1 ⊗ P ← P ⊗ ℂ^D)
        W[2, 1, 1, 3] = TensorMap(B_arr, ℂ^D ⊗ P ← P ⊗ ℂ^1)
        # Nonzero contractive W[2,2] with spectral radius ~0.9 so middle level requires
        # a genuine multi-step GMRES linsolve that exercises the full krylovdim=8 basis
        A_arr = zeros(T, D, 2, 2, D)
        for a in 1:D
            decay = T(0.45 + 0.42 * (a / D))
            for p1 in 1:2, p2 in 1:2
                A_arr[a, p1, p2, a] = decay * I2[p1, p2]
            end
            if a < D
                coup = T(0.03) * (isodd(a + site) ? one(T) : -one(T))
                for p1 in 1:2, p2 in 1:2
                    A_arr[a, p1, p2, a + 1] = coup * Z[p1, p2]
                end
            end
        end
        A_arr .+= randn(rng, T, D, 2, 2, D) * T(0.01 / D)
        W[2, 1, 1, 2] = TensorMap(A_arr, ℂ^D ⊗ P ← P ⊗ ℂ^D)
        Ws[site] = W
    end
    H_cpu = InfiniteMPOHamiltonian(Ws)
    return H_cpu, adapt(CuArray{T}, H_cpu)
end

@testset "CUDA E1 Live-Set & E2 HostEnvStorage Improvements" begin
    CUDA.allowscalar(false)
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)
    _ls_ensure_pool!()

    @testset "_trim_host_env_dev_cache!, _set_slot_block!, _zero_slot_block! & MPSKIT_HOST_ENV_DISK" begin
        L = 4
        D = 6
        chi = 32
        H_cpu, H_gpu = _ls_make_jordan_1D1_ham(ComplexF32, L, D; seed = 5101)
        Random.seed!(5102)
        ψ_cpu = InfiniteMPS(randn, ComplexF32, fill(ℂ^2, L), fill(ℂ^chi, L); tol = 1.0f-5, maxiter = 30)
        ψ_gpu = adapt(CuArray{ComplexF32}, ψ_cpu)

        e_mem = environments(ψ_gpu, H_gpu, ψ_gpu; storage = MemoryStorage(), krylovdim = 8, tol = 1.0f-4)
        E_ref = real(sum(expectation_value(ψ_gpu, H_gpu, e_mem)))

        e_host = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(), krylovdim = 8, tol = 1.0f-4)
        E_host = real(sum(expectation_value(ψ_gpu, H_gpu, e_host)))
        @test isapprox(E_host, E_ref; rtol = 1.0f-3, atol = 1.0f-3)
        for s in 1:L
            gl_h = MPSKit.leftenv(e_host, s, ψ_gpu)
            gl_m = MPSKit.leftenv(e_mem, s, ψ_gpu)
            @test norm(gl_h - gl_m) <= 1.0f-2 * max(1.0f0, norm(gl_m))
        end

        # Populate val1, val2, pf_val via sequential reads, then test `_trim_host_env_dev_cache!`
        compact_environments!(e_host; force = true)
        MPSKit.leftenv(e_host, 1, ψ_gpu)
        MPSKit.leftenv(e_host, 2, ψ_gpu)
        DT = typeof(MPSKit.leftenv(e_mem, 1, ψ_gpu))
        cache = ext_cuda._get_dev_cache(e_host.GLs, DT)
        @test cache.key1 != 0 && cache.key2 != 0
        @test cache.pf_key == 3 && !isnothing(cache.pf_val)

        # keep = 2 evicts key 1 and pf_val while keeping key 2 live
        MPSKit._trim_host_env_dev_cache!(e_host.GLs; keep = 2)
        @test isnothing(cache.pf_val) && cache.pf_key == 0
        @test ((cache.key1 == 2 && cache.key2 == 0) || (cache.key2 == 2 && cache.key1 == 0))

        # keep = nothing evicts all GPU slots while keeping cache registered
        MPSKit._trim_host_env_dev_cache!(e_host.GLs; keep = nothing)
        @test isnothing(cache.val1) && isnothing(cache.val2) && isnothing(cache.pf_val)
        @test cache.key1 == 0 && cache.key2 == 0 && cache.pf_key == 0

        # Single-level write-through updates ONLY block 2 on host without touching blocks 1 & 3
        # and without staging a full slot back into `_DevSlotCache`
        b1_before = copy(e_host.GLs[1][1].data)
        b3_before = copy(e_host.GLs[1][3].data)
        x_new = scale!(copy(MPSKit.leftenv(e_mem, 1, ψ_gpu)[2]), 2.5f0)
        x_new_host = Array(x_new.data)
        MPSKit._set_slot_block!(e_host.storage, e_host.GLs, 1, 2, x_new)
        @test e_host.GLs[1][1].data == b1_before
        @test e_host.GLs[1][3].data == b3_before
        @test e_host.GLs[1][2].data == x_new_host
        @test isnothing(cache.val1) && isnothing(cache.val2)
        MPSKit._free_temp_gpu_tensor!(x_new)

        # Single-level zero updates ONLY block 2 on host
        gl1 = MPSKit.leftenv(e_host, 1, ψ_gpu)
        zerovector!(gl1[2])
        MPSKit._zero_slot_block!(e_host.storage, e_host.GLs, 1, 2, gl1)
        @test e_host.GLs[1][1].data == b1_before
        @test e_host.GLs[1][3].data == b3_before
        @test all(iszero, e_host.GLs[1][2].data)

        release_environments!(e_mem)
        release_environments!(e_host)

        # KrylovKit._releases_storage trait on GPUKrylovVec / GPUKrylovQPVec (when supported)
        if isdefined(KrylovKit, :_releases_storage)
            t_probe = adapt(CuVecCF32, randn(MersenneTwister(5109), ComplexF32, ℂ^8 ← ℂ^8))
            _, kv_probe = MPSKit._wrap_krylov_problem(identity, t_probe)
            @test kv_probe isa ext_cuda.GPUKrylovVec
            @test KrylovKit._releases_storage(kv_probe) === true
            KrylovKit.release!(kv_probe)

            qp_probe = LeftGaugedQP(rand, ψ_gpu, ψ_gpu)
            _, kv_qp_probe = MPSKit._wrap_krylov_problem(identity, qp_probe)
            @test kv_qp_probe isa ext_cuda.GPUKrylovQPVec
            @test KrylovKit._releases_storage(kv_qp_probe) === true
            KrylovKit.release!(kv_qp_probe)
        end

        # MPSKIT_HOST_ENV_DISK=auto (default) activates DiskStorage when MPSKIT_ENV_DIR is set
        if MPSKit.REFCOUNTED_MMAP
            dir = mktempdir()
            _withenv_config("MPSKIT_HOST_ENV_DISK" => nothing, "MPSKIT_ENV_DIR" => dir) do
                e_disk = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(), krylovdim = 8, tol = 1.0f-4)
                @test e_disk.storage isa HostEnvStorage{DiskStorage}
                @test e_disk.storage.backing.dir == dir
                @test isnothing(e_disk.storage.backing.retired)
                @test isapprox(real(sum(expectation_value(ψ_gpu, H_gpu, e_disk))), E_ref; rtol = 1.0f-3, atol = 1.0f-3)
                release_environments!(e_disk)
            end
            _withenv_config("MPSKIT_HOST_ENV_DISK" => "0", "MPSKIT_ENV_DIR" => dir) do
                @test HostEnvStorage() isa HostEnvStorage{MemoryStorage}
            end
        end
    end

    _fast_tests || @testset "E1 GPU live-set peak in units of v (L=3, chi=288, D=16, v>=10 MiB, K=8)" begin
        T = ComplexF32
        L = 3
        D = 16
        chi = 288
        K = 8
        H_cpu, H_gpu = _ls_make_jordan_1D1_ham(T, L, D; seed = 5201)
        @test !MPSKit.isidentitylevel(H_gpu, 2) && !MPSKit.isemptylevel(H_gpu, 2)
        rng_mps = MersenneTwister(5202)
        As_gpu = [adapt(CuArray{T}, randn(rng_mps, T, ℂ^chi ⊗ ℂ^2 ← ℂ^chi)) for _ in 1:L]
        ψ_gpu = InfiniteMPS(As_gpu; tol = 1.0f-4, maxiter = 20)

        # Single middle-level block size v = chi * D * chi * sizeof(ComplexF32)
        # (chi=288, D=16 -> 10.125 MiB >= 8 MiB)
        v_bytes = Int64(chi) * Int64(D) * Int64(chi) * Int64(sizeof(T))
        @test v_bytes >= 8 << 20

        env_kw = (; krylovdim = K, tol = 1.0f-5, maxiter = 10)

        # Warmup compilation and shared cuTENSOR plan cache once
        let ew = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(), env_kw...)
            @test _ls_tensor_bytes(ew.GLs[1][2]) == v_bytes
            release_environments!(ew)
        end
        _ls_settle!()

        function _measure_env_peak(trim_on::Bool, lazy_on::Bool)
            old_trim = MPSKit._E1_TRIM_HOST_ENV_CACHE[]
            old_lazy = MPSKit._E1_LAZY_TRANSFER_OUT[]
            MPSKit._E1_TRIM_HOST_ENV_CACHE[] = trim_on
            MPSKit._E1_LAZY_TRANSFER_OUT[] = lazy_on
            try
                _ls_settle!()
                base = _ls_read_cur()
                _ls_reset_hw!()
                envs = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(), env_kw...)
                peak = _ls_read_hw()
                E = real(sum(expectation_value(ψ_gpu, H_gpu, envs)))
                release_environments!(envs)
                _ls_settle!()
                return (; base, peak, d_peak = peak - base, peak_v = peak / v_bytes, d_peak_v = (peak - base) / v_bytes, E)
            finally
                MPSKit._E1_TRIM_HOST_ENV_CACHE[] = old_trim
                MPSKit._E1_LAZY_TRANSFER_OUT[] = old_lazy
            end
        end

        m_before = _measure_env_peak(false, false)
        m_fix1 = _measure_env_peak(true, false)
        m_fix2 = _measure_env_peak(false, true)
        m_after = _measure_env_peak(true, true)

        @info "CUDA E1 infinite-env live-set peak (L=$L, chi=$chi, D=$D, K=$K)" v_MiB = v_bytes / 2^20 before_d_peak_v = m_before.d_peak_v fix1_d_peak_v = m_fix1.d_peak_v fix2_d_peak_v = m_fix2.d_peak_v after_d_peak_v = m_after.d_peak_v saved_v = m_before.d_peak_v - m_after.d_peak_v before_total_v = m_before.peak_v after_total_v = m_after.peak_v
        flush(stdout)
        flush(stderr)

        # Parity across all toggles
        @test isapprox(m_after.E, m_before.E; rtol = 1.0f-3, atol = 1.0f-3)
        @test isapprox(m_fix1.E, m_before.E; rtol = 1.0f-3, atol = 1.0f-3)
        @test isapprox(m_fix2.E, m_before.E; rtol = 1.0f-3, atol = 1.0f-3)

        # Absolute live-set bound and before/after reduction:
        # At d=2 (unblocked 4-leg transfer adds 2d*v = 4v), theoretical peak is
        # K (basis) + 3 (rhs, prev, x) + 2 (_apply_buffered x, out) + 4 (transfer) + <1.5v ≈ K + 10.5v
        # (measured 17.625v vs 21.0v before E1-fix1/fix2, saving 3.375v; drops further with blockwise transfer).
        @test m_after.d_peak_v <= K + 10.5
        @test m_fix1.d_peak_v <= m_before.d_peak_v - 1.5
        @test m_fix2.d_peak_v <= m_before.d_peak_v - 0.5
        @test m_after.d_peak_v <= m_before.d_peak_v - 2.5
    end
end
