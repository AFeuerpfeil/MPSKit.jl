println("
-------------------------------------------
|   CUDA Environment Peak & Release Tests |
-------------------------------------------
")

using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using KrylovKit
using TensorKit
using TensorOperations
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, nonzero_values
using MPSKit
using MPSKit: MemoryStorage, release_environments!, recalculate!,
    resolve_environment_solver, DefaultAlgorithm

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

_ep_tensor_bytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_ep_tensor_bytes(t::BlockTensorMap) = sum(_ep_tensor_bytes, parent(t); init = Int64(0))
_ep_tensor_bytes(t::SparseBlockTensorMap) = sum(_ep_tensor_bytes, nonzero_values(t); init = Int64(0))
_ep_env_bytes(envs) =
    sum(_ep_tensor_bytes, envs.GLs; init = Int64(0)) +
    sum(_ep_tensor_bytes, envs.GRs; init = Int64(0))

function _ep_pool_attr(names::Tuple)
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in names
            isdefined(mod, nm) && return getfield(mod, nm)
        end
    end
    return nothing
end

const _EP_ATTR_HIGH = _ep_pool_attr((:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH))
const _EP_ATTR_CUR = _ep_pool_attr((:MEMPOOL_ATTR_USED_MEM_CURRENT, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT))

function _ep_ensure_pool!()
    tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(tmp)
    CUDA.synchronize()
    return CUDA.memory_pool(CUDA.device())
end

function _ep_reset_hw!()
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_EP_ATTR_HIGH) || CUDA.attribute!(pool, _EP_ATTR_HIGH, UInt64(0))
    return pool
end

function _ep_read_hw()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_EP_ATTR_HIGH) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _EP_ATTR_HIGH))
end

function _ep_read_cur()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_EP_ATTR_CUR) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _EP_ATTR_CUR))
end

function _ep_settle!(; reclaim_caches::Bool = false)
    CUDA.synchronize()
    GC.gc(true)
    reclaim_caches && MPSKit.reclaim_gpu_caches!()
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

function _ep_make_sumspace_ham(T, L::Int, rmax::Int)
    P = ℂ^2
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    terms = Pair[]
    for i in 1:L
        push!(terms, (i,) => T(0.7) * X)
        for r in 1:rmax
            push!(terms, (i, i + r) => T(0.65^r) * (Z ⊗ Z))
        end
    end
    H_cpu = InfiniteMPOHamiltonian(PeriodicVector(fill(P, L)), terms...)
    H_cpu = changebonds(H_cpu, SvdCut(; trunc = trunctol(; rtol = 1.0e-5)))
    return H_cpu, adapt(CuArray{T}, H_cpu)
end

@testset "CUDA GPUKrylovVec release!, env_alg tol & env rebuild peak" begin
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)
    _ep_ensure_pool!()

    @testset "KrylovKit.release!(::GPUKrylovVec) owned vs shared/derived & SU2 weights" begin
        rng = MersenneTwister(2026)

        # 1) Owned GPUKrylovVec: release! frees exact backing bytes immediately without GC
        t_owned = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, randn(rng, ComplexF32, ℂ^96 ⊗ ℂ^10 ← ℂ^96))
        bytes_t = _ep_tensor_bytes(t_owned)
        _, kv_owned = MPSKit._wrap_krylov_problem(identity, t_owned)
        @test kv_owned isa ext_cuda.GPUKrylovVec
        cur0 = _ep_read_cur()
        KrylovKit.release!(kv_owned)
        cur1 = _ep_read_cur()
        @test t_owned.data.data.freed
        @test cur0 - cur1 == bytes_t
        # Idempotent on already-freed vector (must not throw or double-free)
        @test KrylovKit.release!(kv_owned) === nothing

        # 2) Shared full-span view (rc > 1): release! MUST be a no-op and preserve data
        t_orig = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, randn(rng, ComplexF32, ℂ^32 ⊗ ℂ^4 ← ℂ^32))
        ref_arr = Array(t_orig.data)
        d_shared = CuArray{ComplexF32, 1}(copy(t_orig.data.data), size(t_orig.data); t_orig.data.maxsize, t_orig.data.offset)
        t_shared = TensorMap(d_shared, space(t_orig))
        _, kv_shared = MPSKit._wrap_krylov_problem(identity, t_shared)
        cur_s0 = _ep_read_cur()
        KrylovKit.release!(kv_shared)
        cur_s1 = _ep_read_cur()
        @test cur_s1 == cur_s0
        @test !t_orig.data.data.freed
        @test Array(t_orig.data) == ref_arr
        CUDA.unsafe_free!(d_shared)
        CUDA.unsafe_free!(t_orig.data)

        # 3) Derived offset slice (like a StridedBasis column): release! MUST be a no-op
        backing = CUDA.randn(ComplexF32, 32 * 4 * 32, 2)
        col2 = view(backing, :, 2)
        t_col = TensorMap(col2, ℂ^32 ⊗ ℂ^4 ← ℂ^32)
        _, kv_col = MPSKit._wrap_krylov_problem(identity, t_col)
        cur_c0 = _ep_read_cur()
        KrylovKit.release!(kv_col)
        @test _ep_read_cur() == cur_c0
        @test !backing.data.freed
        # _release_colview! releases the derived view cleanly without freeing backing
        KrylovKit._release_colview!(kv_col)
        @test !backing.data.freed
        @test backing.data.rc.count[] == 1
        CUDA.unsafe_free!(backing)

        # 4) _release_colview! is a no-op on standalone owned vectors (rc == 1, offset == 0)
        t_solo = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, randn(rng, ComplexF32, ℂ^16 ← ℂ^16))
        _, kv_solo = MPSKit._wrap_krylov_problem(identity, t_solo)
        KrylovKit._release_colview!(kv_solo)
        @test !t_solo.data.data.freed
        KrylovKit.release!(kv_solo)
        @test t_solo.data.data.freed

        # 5) SU2Irrep: release! frees tensor data but NEVER frees shared cached `weights`
        Vsu2 = Rep[SU₂](0 => 8, 1 // 2 => 10, 1 => 6)
        t_su2_1 = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, randn(rng, ComplexF32, Vsu2 ← Vsu2))
        t_su2_2 = adapt(CuVector{ComplexF32, CUDA.DeviceMemory}, randn(rng, ComplexF32, Vsu2 ← Vsu2))
        _, kv_su2_1 = MPSKit._wrap_krylov_problem(identity, t_su2_1)
        _, kv_su2_2 = MPSKit._wrap_krylov_problem(identity, t_su2_2)
        @test !isnothing(kv_su2_1.weights)
        @test kv_su2_1.weights === kv_su2_2.weights
        n2_before = norm(kv_su2_2)
        KrylovKit.release!(kv_su2_1)
        @test t_su2_1.data.data.freed
        @test !kv_su2_2.weights[1].data.freed
        @test !kv_su2_2.weights[2].data.freed
        @test norm(kv_su2_2) ≈ n2_before rtol = 1.0f-6
        KrylovKit.release!(kv_su2_2)
        @test !kv_su2_1.weights[1].data.freed
    end

    @testset "KrylovKit.release!(::GPUKrylovQPVec) packed, unpacked & borrowed views" begin
        rng = MersenneTwister(2027)
        ψ_cpu = InfiniteMPS(rand, ComplexF32, fill(ℂ^2, 2), fill(ℂ^8, 2); tol = 1.0f-5, maxiter = 20)
        ψ_gpu = adapt(CuArray{ComplexF32}, ψ_cpu)
        qp0 = LeftGaugedQP(rand, ψ_gpu, ψ_gpu)

        # 1) Owned packed GPU QP (registered in `_OWNED_QP_PACKS` via `similar`)
        qp_packed = similar(qp0)
        expected_packed_bytes = sum(_ep_tensor_bytes, qp_packed.Xs)
        _, kv_packed = MPSKit._wrap_krylov_problem(identity, qp_packed)
        @test kv_packed isa ext_cuda.GPUKrylovQPVec
        cur_p0 = _ep_read_cur()
        KrylovKit.release!(kv_packed)
        cur_p1 = _ep_read_cur()
        @test all(x -> x.data.data.freed, qp_packed.Xs)
        @test cur_p0 - cur_p1 == expected_packed_bytes
        @test KrylovKit.release!(kv_packed) === nothing # idempotent

        # 2) Unpacked per-site CuVectors (each rc == 1)
        unpacked_Xs = [copy(x) for x in qp0.Xs]
        qp_unpacked = LeftGaugedQP(qp0.left_gs, qp0.right_gs, qp0.VLs, unpacked_Xs, qp0.momentum)
        expected_bytes = sum(_ep_tensor_bytes, unpacked_Xs)
        _, kv_qp = MPSKit._wrap_krylov_problem(identity, qp_unpacked)
        @test kv_qp isa ext_cuda.GPUKrylovQPVec
        cur0 = _ep_read_cur()
        KrylovKit.release!(kv_qp)
        cur1 = _ep_read_cur()
        @test all(x -> x.data.data.freed, unpacked_Xs)
        @test cur0 - cur1 == expected_bytes

        # 3) Borrowed wrapflat column view (unregistered in `_OWNED_QP_PACKS`): release! is a no-op
        n_flat = sum(x -> length(x.data), qp0.Xs)
        backing_qp = CUDA.randn(ComplexF32, n_flat, 2)
        col_qp = view(backing_qp, :, 2)
        _, kv_proto = MPSKit._wrap_krylov_problem(identity, qp0)
        kv_col_qp = KrylovKit.wrapflat(kv_proto, col_qp)
        cur_b0 = _ep_read_cur()
        KrylovKit.release!(kv_col_qp)
        @test _ep_read_cur() == cur_b0
        @test !backing_qp.data.freed
        KrylovKit._release_colview!(kv_col_qp)
        @test !backing_qp.data.freed
        CUDA.unsafe_free!(col_qp)
        @test backing_qp.data.rc.count[] == 1
        CUDA.unsafe_free!(backing_qp)

        # 4) Shared site tensor (rc > 1) must NOT free original storage
        x1_orig = copy(qp0.Xs[1])
        x1_ref = Array(x1_orig.data)
        d_alias = CuArray{ComplexF32, 1}(copy(x1_orig.data.data), size(x1_orig.data); x1_orig.data.maxsize, x1_orig.data.offset)
        qp_shared = LeftGaugedQP(qp0.left_gs, qp0.right_gs, qp0.VLs, [TensorMap(d_alias, space(x1_orig)), copy(qp0.Xs[2])], qp0.momentum)
        _, kv_qp_shared = MPSKit._wrap_krylov_problem(identity, qp_shared)
        KrylovKit.release!(kv_qp_shared)
        @test !x1_orig.data.data.freed
        @test Array(x1_orig.data) == x1_ref
        d_alias.data.freed || CUDA.unsafe_free!(d_alias)
        CUDA.unsafe_free!(x1_orig.data)
    end

    @testset "Shared per-stream cuTENSOR workspace avoids O(#plans) 32 MiB bloat" begin
        cb = MPSKit.cached_cutensor_backend(; max_entries = 64, max_workspace_bytes = 256 << 20, shared = false)
        try
            for D in (4, 6, 8, 10)
                A = CUDA.randn(ComplexF32, 64, D, 2, 64)
                W = CUDA.randn(ComplexF32, D, 2, 2, D)
                C = CUDA.zeros(ComplexF32, 64, D, 64, 2)
                TensorOperations.tensorcontract!(
                    C, A, ((1, 4), (2, 3)), false, W, ((1, 2), (4, 3)), false, ((1, 3, 2, 4), ()),
                    1.0f0 + 0.0f0im, 0.0f0 + 0.0f0im, cb, TensorOperations.DefaultAllocator(),
                )
                CUDA.unsafe_free!(A); CUDA.unsafe_free!(W); CUDA.unsafe_free!(C)
            end
            st = ext_cuda.cache_stats(cb)
            @test st.size == 4
            @test st.evictions == 0
            @test st.workspace_bytes == 0
            # Single shared workspace (<= 32 MiB on cuTENSOR 2.x), NOT 4 * 32 = 128 MiB
            @test st.shared_workspace_bytes <= 32 << 20
        finally
            MPSKit.release!(cb)
        end
        st_after = ext_cuda.cache_stats(cb)
        @test st_after.size == 0
        @test st_after.shared_workspace_bytes == 0
    end

    _fast_tests || @testset "Infinite env rebuild peak bound & restart-count invariance (chi=96, L=4, D_mpo=12)" begin
        T = ComplexF32
        L = 4
        chi = 96
        Random.seed!(2026)
        H_cpu, H = _ep_make_sumspace_ham(T, L, 10)
        ψ_cpu = InfiniteMPS(rand, T, fill(ℂ^2, L), fill(ℂ^chi, L); tol = 1.0f-5, maxiter = 30)
        ψ = adapt(CuArray{T}, ψ_cpu)

        # Precision-aware default tol on GPU ComplexF32 vs exact Defaults.tol on ComplexF64
        alg_f32 = resolve_environment_solver(DefaultAlgorithm(), ψ, H, ψ; storage = MemoryStorage())
        @test alg_f32.tol ≈ MPSKit.Defaults.default_tol(ComplexF32)
        @test alg_f32.krylovdim == MPSKit.Defaults.device_krylovdim

        # Warmup compilation & cuTENSOR plan cache
        let ew = environments(ψ, H, ψ; storage = MemoryStorage())
            release_environments!(ew)
        end
        _ep_settle!()

        # 1) Default recalculate! peak <= c * E_new with c = 12 (measured ~7.6 * E_new
        #    including the 32 MiB shared cuTENSOR workspace; d_peak ~2.6 * E_new; was ~221 * E_new)
        envs = environments(ψ, H, ψ; storage = MemoryStorage(), maxiter = 1)
        E_new = _ep_env_bytes(envs)
        release_environments!(envs)
        _ep_settle!()
        base_def = _ep_read_cur()
        _ep_reset_hw!()
        recalculate!(envs, ψ, H, ψ)
        peak_def = _ep_read_hw()
        d_peak_def = peak_def - base_def

        # Energy correctness vs CPU
        E_gpu = real(sum(expectation_value(ψ, H, envs)))
        E_cpu = real(sum(expectation_value(ψ_cpu, H_cpu)))
        @test isapprox(E_gpu, E_cpu; rtol = 1.0e-3, atol = 1.0e-3)

        # Documented moderate constant c = 12 (E_new = 6.75 MiB -> bound = 81 MiB;
        # ~32 MiB shared cuTENSOR workspace + ~6.75 MiB envs + ~10 MiB Krylov/transfer scratch ≈ 52 MiB).
        c_total = 12.0
        c_delta = 5.0
        @info "CUDA infinite env rebuild peak (chi=$chi, L=$L)" E_new_MiB = E_new / 2^20 base_MiB = base_def / 2^20 peak_MiB = peak_def / 2^20 d_peak_MiB = d_peak_def / 2^20 peak_over_E = peak_def / E_new d_peak_over_E = d_peak_def / E_new
        @test peak_def <= c_total * E_new
        @test d_peak_def <= c_delta * E_new

        release_environments!(envs)
        _ep_settle!()

        # 2) Restart-count invariance: forcing unreachable tol=1e-10 with maxiter=5 vs maxiter=30
        #    must NOT cause peak VRAM to scale with maxiter (previously grew +6.3 MiB/restart).
        peaks_mi = Dict{Int, Int64}()
        for mi in (5, 30)
            e_mi = environments(ψ, H, ψ; storage = MemoryStorage(), maxiter = 1)
            release_environments!(e_mi)
            _ep_settle!()
            _ep_reset_hw!()
            recalculate!(e_mi, ψ, H, ψ; tol = 1.0e-10, maxiter = mi)
            peaks_mi[mi] = _ep_read_hw()
            release_environments!(e_mi)
            _ep_settle!()
        end
        @test peaks_mi[30] <= c_total * E_new
        @test abs(peaks_mi[30] - peaks_mi[5]) <= 2 << 20
    end
end
