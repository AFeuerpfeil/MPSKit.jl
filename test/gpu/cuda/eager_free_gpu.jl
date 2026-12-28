println("
-------------------------------------
|   CUDA Eager-Free (M9) tests      |
-------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: HostEnvStorage, MemoryStorage, DefaultAllocator,
    with_scratch_copy, _apply_chain, _may_alias_conservative, _free_temp_gpu_tensor!,
    _free_prepared!, _free_prepared_precomputed!, _free_gpu_if_unaliased!,
    compact_environments!, TransferMatrix, AC2_projection, regauge!
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, SumSpace, nonzero_values
using KrylovKit
using CUDA, cuTENSOR
using Adapt
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

_ef_tensor_bytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_ef_tensor_bytes(t::BlockTensorMap) = sum(_ef_tensor_bytes, parent(t); init = Int64(0))
_ef_tensor_bytes(t::SparseBlockTensorMap) = sum(_ef_tensor_bytes, nonzero_values(t); init = Int64(0))

function _ef_pool_used_bytes()::Int64
    u = CUDA.used_memory()
    return ismissing(u) ? Int64(-1) : Int64(u)
end

function _ef_reset_pool_high!()::Bool
    cc = CUDA.CUDACore
    try
        pool = cc.default_memory_pool(CUDA.device())
        val = Ref{UInt64}(0)
        cc.cuMemPoolSetAttribute(pool, cc.CU_MEMPOOL_ATTR_USED_MEM_HIGH, val)
        return true
    catch
        return false
    end
end

function _ef_get_pool_high()::Int64
    cc = CUDA.CUDACore
    try
        pool = cc.default_memory_pool(CUDA.device())
        val = Ref{UInt64}(0)
        cc.cuMemPoolGetAttribute(pool, cc.CU_MEMPOOL_ATTR_USED_MEM_HIGH, val)
        return Int64(val[])
    catch
        return Int64(-1)
    end
end

struct _OpaqueWrapper{T}
    inner::T
end

function _build_sumspace_diag_ham(L::Int, D_bond::Int, D_mid::Int; T = ComplexF32, seed = 42)
    Random.seed!(seed)
    P = ℂ^2
    V1 = ℂ^1
    Vm = ℂ^D_mid
    Sz = TensorMap(T[0.5 0; 0 -0.5], P ← P)
    Sp = TensorMap(T[0 1; 0 0], P ← P)
    Sm = TensorMap(T[0 0; 1 0], P ← P)
    Id = id(T, P)
    V = SumSpace(V1, Vm, V1)
    Ps = SumSpace(P)
    A_arr = zeros(T, D_mid, 2, 2, D_mid)
    B_arr = zeros(T, D_mid, 2, 2, 1)
    C_arr = zeros(T, 1, 2, 2, D_mid)
    for k in 1:D_mid
        α = T(0.5 * (0.85^(k - 1)))
        op_c, op_b = k % 3 == 1 ? (Sp, Sm) : (k % 3 == 2 ? (Sm, Sp) : (Sz, Sz))
        for p1 in 1:2, p2 in 1:2
            C_arr[1, p1, p2, k] = α * op_c.data[p1 + (p2 - 1) * 2]
            B_arr[k, p1, p2, 1] = op_b.data[p1 + (p2 - 1) * 2]
            # Nonzero diagonal entry so GMRES runs on the middle level
            A_arr[k, p1, p2, k] = T(0.45 + 0.01 * (k % 17)) * Id.data[p1 + (p2 - 1) * 2]
        end
        if k < D_mid && k % 4 == 0
            for p1 in 1:2, p2 in 1:2
                A_arr[k, p1, p2, k + 1] = T(0.05) * Id.data[p1 + (p2 - 1) * 2]
            end
        end
    end
    A_t = TensorMap(A_arr, Vm ⊗ P ← P ⊗ Vm)
    B_t = TensorMap(B_arr, Vm ⊗ P ← P ⊗ V1)
    C_t = TensorMap(C_arr, V1 ⊗ P ← P ⊗ Vm)
    D_t = TensorMap(reshape(copy(Sz.data) .* T(0.37), 1, 2, 2, 1), V1 ⊗ P ← P ⊗ V1)
    Ws = map(1:L) do _
        W = JordanMPOTensor{T}(undef, V ⊗ Ps ← Ps ⊗ V)
        W[1, 1, 1, 1] = one(T)
        W[3, 1, 1, 3] = one(T)
        W[1, 1, 1, 3] = D_t
        W[1, 1, 1, 2] = C_t
        W[2, 1, 1, 3] = B_t
        W[2, 1, 1, 2] = A_t
        W
    end
    H_cpu = InfiniteMPOHamiltonian(Ws)
    ψ_cpu = InfiniteMPS(randn, T, fill(P, L), fill(ℂ^D_bond, L); tol = real(T)(1e-4), maxiter = 10)
    return ψ_cpu, H_cpu
end

@testset "CUDA Eager Free (M9)" begin
    CUDA.allowscalar(false)

    @testset "_may_alias_conservative ownership guards & zero ambiguities" begin
        # Zero method ambiguities on eager-free helpers
        ambs = Test.detect_ambiguities(MPSKit)
        ef_syms = Set([
            :_may_alias_conservative, :_free_prepared!, :_free_prepared_precomputed!,
            :_free_gpu_if_unaliased!, :_is_device_tensor, :_clear_env_dev_caches!,
        ])
        ef_ambs = filter(ambs) do (m1, m2)
            m1.name in ef_syms || m2.name in ef_syms
        end
        @test isempty(ef_ambs)

        a = adapt(CuVecCF32, randn(ComplexF32, ℂ^16 ← ℂ^16))
        b = adapt(CuVecCF32, randn(ComplexF32, ℂ^16 ← ℂ^16))
        @test _may_alias_conservative(a, a)
        @test !_may_alias_conservative(b, a)
        @test !_may_alias_conservative(nothing, a)
        @test !_may_alias_conservative(missing, a)
        @test !_may_alias_conservative(1.0f0, a)
        @test !_may_alias_conservative(:sym, a)
        @test _may_alias_conservative(adjoint(a), a)
        @test !_may_alias_conservative(adjoint(b), a)
        @test _may_alias_conservative(a, adjoint(a))
        @test !_may_alias_conservative(b, adjoint(a))
        @test _may_alias_conservative((b, a), a)
        @test !_may_alias_conservative((b, nothing), a)
        @test _may_alias_conservative([b, a], a)
        @test !_may_alias_conservative([b], a)
        @test _may_alias_conservative(a.data, a)
        @test _may_alias_conservative(view(a.data, 5:20), a)
        @test !_may_alias_conservative(b.data, a)
        # Unknown wrapper struct must be treated conservatively as aliasing
        @test _may_alias_conservative(_OpaqueWrapper(b), a)
        @test _may_alias_conservative(_OpaqueWrapper(a), a)
        @test _may_alias_conservative(a, _OpaqueWrapper(b))
        # ConvergenceInfo with TensorMap, missing, and Vector residuals
        @test _may_alias_conservative(KrylovKit.ConvergenceInfo(1, a, 0.0f0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, b, 0.0f0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, missing, 0.0f0, 1, 1), a)
        @test _may_alias_conservative(KrylovKit.ConvergenceInfo(1, [b, a], 0.0f0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, [b], 0.0f0, 1, 1), a)
        # Freed CuArray must not throw on alias check
        c = adapt(CuVecCF32, randn(ComplexF32, ℂ^16 ← ℂ^16))
        _free_temp_gpu_tensor!(c)
        @test !_may_alias_conservative(c, a)
        @test !_may_alias_conservative(a, c)
        # Clean up explicitly
        _free_temp_gpu_tensor!(a)
        _free_temp_gpu_tensor!(b)
    end

    @testset "with_scratch_copy eager free & alias safety" begin
        V = ℂ^256 ⊗ ℂ^2 ← ℂ^256
        t = adapt(CuVecCF32, randn(MersenneTwister(1), ComplexF32, V))
        n_t = _ef_tensor_bytes(t)
        norm_ref = norm(t)

        # Warmup
        with_scratch_copy(t, DefaultAllocator()) do prev
            norm(prev)
        end
        GC.gc(true); CUDA.reclaim()

        # Dropping `prev` must free it eagerly without GC
        base = _ef_pool_used_bytes()
        for _ in 1:8
            s = with_scratch_copy(t, DefaultAllocator()) do prev
                norm(prev)
            end
            @test s ≈ norm_ref
        end
        after_nogc = _ef_pool_used_bytes()
        @test after_nogc - base < 2 * n_t
        @test norm(t) ≈ norm_ref # original input untouched

        # Returning `prev` directly must NOT free it
        ret = with_scratch_copy(t, DefaultAllocator()) do prev
            return prev
        end
        @test norm(ret) ≈ norm_ref

        # Returning `prev` inside a tuple must NOT free it
        _, ret2 = with_scratch_copy(t, DefaultAllocator()) do prev
            return (1.0f0, prev)
        end
        @test norm(ret2) ≈ norm_ref

        # Returning `prev` inside an opaque struct must NOT free it
        wrapped = with_scratch_copy(t, DefaultAllocator()) do prev
            return _OpaqueWrapper(prev)
        end
        @test norm(wrapped.inner) ≈ norm_ref

        # Exception inside `f` must still free `prev`
        base_exc = _ef_pool_used_bytes()
        for _ in 1:8
            @test_throws ErrorException with_scratch_copy(t, DefaultAllocator()) do prev
                error("boom")
            end
        end
        after_exc = _ef_pool_used_bytes()
        @test after_exc - base_exc < 2 * n_t

        _free_temp_gpu_tensor!(ret)
        _free_temp_gpu_tensor!(ret2)
        _free_temp_gpu_tensor!(wrapped.inner)
        _free_temp_gpu_tensor!(t)
    end

    @testset "_apply_chain eager intermediate freeing" begin
        ψ_cpu, H_cpu = _build_sumspace_diag_ham(6, 64, 16; seed = 7)
        ψ = adapt(CuVecCF32, ψ_cpu)
        H = adapt(CuVecCF32, H_cpu)
        T = TransferMatrix(ψ.AL, ψ.AL; allocator = DefaultAllocator())
        v = adapt(CuVecCF32, randn(MersenneTwister(9), ComplexF32, space(ψ.AL[1], 1) ← space(ψ.AL[1], 1)))
        v_bytes = _ef_tensor_bytes(v)

        ref = foldr((a, b) -> a(b), T.tms; init = v)
        out = _apply_chain(T.tms, v)
        @test isapprox(out, ref; rtol = 1.0f-4, atol = 1.0f-5)
        @test !isnan(norm(v))

        # Repeat without GC: intermediates should not accumulate
        GC.gc(true); CUDA.reclaim()
        base = _ef_pool_used_bytes()
        outs = Vector{Any}(undef, 4)
        for k in 1:4
            outs[k] = _apply_chain(T.tms, v)
        end
        after_nogc = _ef_pool_used_bytes()
        @test after_nogc - base <= 6 * v_bytes
        foreach(_free_temp_gpu_tensor!, outs)
        _free_temp_gpu_tensor!(out)
        _free_temp_gpu_tensor!(ref)
        _free_temp_gpu_tensor!(v)
    end

    _fast_tests || @testset "InfiniteMPOHamiltonian nonzero-diag env build & OptimalExpand correctness" begin
        L, D_bond, D_mid, K = 4, 64, 16, 8
        ψ_cpu, H_cpu = _build_sumspace_diag_ham(L, D_bond, D_mid; seed = 42)
        alg_cpu = GMRES(; tol = 1.0f-4, krylovdim = K, maxiter = 2)
        envs_cpu = environments(ψ_cpu, H_cpu, ψ_cpu, alg_cpu; storage = MemoryStorage())
        e_cpu = real(expectation_value(ψ_cpu, H_cpu, envs_cpu))
        @test !MPSKit.isemptylevel(H_cpu, 2)
        @test !MPSKit.isidentitylevel(H_cpu, 2)

        ψ = adapt(CuVecCF32, ψ_cpu)
        H = adapt(CuVecCF32, H_cpu)
        # Warmup
        ew = environments(ψ, H, ψ, alg_cpu; storage = MemoryStorage())
        v_bytes = _ef_tensor_bytes(ew.GLs[1][2])
        ew = nothing
        GC.gc(true); CUDA.reclaim()

        base = _ef_pool_used_bytes()
        has_hw = _ef_reset_pool_high!()
        envs_gpu = environments(ψ, H, ψ, alg_cpu; storage = MemoryStorage())
        hw = has_hw ? _ef_get_pool_high() : Int64(-1)
        e_gpu = real(expectation_value(ψ, H, envs_gpu))
        @info "M9 test InfiniteMPOHamiltonian env build (MemoryStorage)" v_MiB = v_bytes / 1024^2 peak_delta_v = (has_hw ? (hw - base) / v_bytes : NaN) e_cpu e_gpu
        @test isapprox(e_gpu, e_cpu; rtol = 1.0f-3, atol = 1.0f-3)

        # OptimalExpand correctness + caller ψ/envs untouched
        ψ_norm_before = norm(ψ)
        ψ_exp_cpu, envs_exp_cpu = changebonds(ψ_cpu, H_cpu, OptimalExpand(; trunc = truncrank(4)), envs_cpu)
        e_exp_cpu = real(expectation_value(ψ_exp_cpu, H_cpu, envs_exp_cpu))

        ψ_exp_gpu, envs_exp_gpu = changebonds(
            ψ, H, OptimalExpand(; trunc = truncrank(4)), envs_gpu; envs_policy = :build
        )
        e_exp_gpu = real(expectation_value(ψ_exp_gpu, H, envs_exp_gpu))
        @test isapprox(e_exp_gpu, e_exp_cpu; rtol = 1.0f-3, atol = 1.0f-3)
        @test isapprox(norm(ψ), ψ_norm_before; rtol = 1.0f-5)
        @test isapprox(real(expectation_value(ψ, H, envs_gpu)), e_gpu; rtol = 1.0f-5)

        # regauge! correctness
        AC = copy(ψ.AC[1])
        C = copy(ψ.C[1])
        AL_gpu = regauge!(AC, C)
        AC_c = copy(ψ_cpu.AC[1])
        C_c = copy(ψ_cpu.C[1])
        AL_cpu = regauge!(AC_c, C_c)
        @test isapprox(adapt(Array, AL_gpu), AL_cpu; rtol = 1.0f-3, atol = 1.0f-3)

        # AC2_projection correctness
        ac2p_gpu = AC2_projection(1, ψ, H, ψ, envs_gpu)
        ac2p_cpu = AC2_projection(1, ψ_cpu, H_cpu, ψ_cpu, envs_cpu)
        @test isapprox(adapt(Array, ac2p_gpu), ac2p_cpu; rtol = 1.0f-3, atol = 1.0f-3)
        _free_temp_gpu_tensor!(ac2p_gpu)
        _free_temp_gpu_tensor!(AL_gpu)

        # fixedpoint concrete Lanczos routing on JordanMPO_AC_Hamiltonian + _free_prepared!
        Hac_gpu = MPSKit.AC_hamiltonian(1, ψ, H, ψ, envs_gpu)
        @test Hac_gpu isa MPSKit.JordanMPO_AC_Hamiltonian
        val_g, vec_g, _ = MPSKit.fixedpoint(
            Hac_gpu, copy(ψ.AC[1]), :SR, Lanczos(; tol = 1.0f-4, krylovdim = 8, maxiter = 1)
        )
        MPSKit._free_prepared!(Hac_gpu, envs_gpu.GLs, envs_gpu.GRs, ψ.AC[1], vec_g)
        Hac_cpu = MPSKit.AC_hamiltonian(1, ψ_cpu, H_cpu, ψ_cpu, envs_cpu)
        val_c, _, _ = MPSKit.fixedpoint(
            Hac_cpu, copy(ψ_cpu.AC[1]), :SR, Lanczos(; tol = 1.0f-4, krylovdim = 8, maxiter = 1)
        )
        @test isapprox(real(val_g), real(val_c); rtol = 1.0f-3, atol = 1.0f-3)
        @test isapprox(norm(vec_g), 1.0f0; atol = 1.0f-3)
        @test isapprox(real(expectation_value(ψ, H, envs_gpu)), e_gpu; rtol = 1.0f-5)
        _free_temp_gpu_tensor!(vec_g)
    end
end
