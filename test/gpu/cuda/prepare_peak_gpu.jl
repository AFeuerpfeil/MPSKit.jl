println("
----------------------------------------------
|   GPU prepare_operator peak benchmark test |
----------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using TensorKit
using BlockTensorKit
using KrylovKit
using CUDA
using cuTENSOR
using Adapt
using LinearAlgebra
using Random
using Printf

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _pp_pool_attr(names::Tuple)
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in names
            isdefined(mod, nm) && return getfield(mod, nm)
        end
    end
    error("CUDA mempool attribute not found: $names")
end
const _PP_ATTR_HIGH = _pp_pool_attr((:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH))
const _PP_ATTR_CURR = _pp_pool_attr((:MEMPOOL_ATTR_USED_MEM_CURRENT, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT))

function _pp_reset_pool_high!()::Bool
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    CUDA.attribute!(pool, _PP_ATTR_HIGH, UInt64(0))
    return true
end

function _pp_get_pool_high()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    return Int64(CUDA.attribute(UInt64, pool, _PP_ATTR_HIGH))
end

function _pp_get_pool_curr()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    return Int64(CUDA.attribute(UInt64, pool, _PP_ATTR_CURR))
end

# Warm up `run`, then return `(peak, residual)` pool bytes of a measured `run()` relative to
# the pre-run baseline (`residual` is measured after `release` of the result).
function _pp_peak_and_residual(run, release)::Tuple{Int64, Int64}
    release(run())
    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
    base = _pp_get_pool_curr(); _pp_reset_pool_high!()
    out = run()
    peak = _pp_get_pool_high() - base
    release(out); out = nothing
    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
    return peak, _pp_get_pool_curr() - base
end

function _pp_make_sumspace_u1(; D::Int = 64, chi::Int = 128, L::Int = 2, T = ComplexF64, n_mid_blocks::Int = 1)
    # Use a balanced half-integer physical space P = (-1/2, +1/2) with alternating virtual
    # spaces so the transfer matrix is primitive (non-degenerate dominant eigenvalue).
    # With P = (0, 1) and identical V on every site, A is block upper-triangular in U(1)
    # charge and uniform_rightorth! can stall on near-degenerate transfer-matrix eigenvalues.
    P = U1Space(-1 // 2 => 1, 1 // 2 => 1)
    V_even = U1Space(
        U1Irrep(-2) => max(1, chi ÷ 16),
        U1Irrep(-1) => max(1, chi ÷ 5),
        U1Irrep(0)  => max(1, chi ÷ 3),
        U1Irrep(1)  => max(1, chi ÷ 5),
        U1Irrep(2)  => max(1, chi ÷ 16),
    )
    V_odd = U1Space(
        U1Irrep(-3 // 2) => max(1, chi ÷ 8),
        U1Irrep(-1 // 2) => max(1, chi ÷ 3),
        U1Irrep(1 // 2)  => max(1, chi ÷ 3),
        U1Irrep(3 // 2)  => max(1, chi ÷ 8),
    )
    Vs = iseven(L) ? [isodd(i) ? V_odd : V_even for i in 1:L] : fill(V_even, L)
    V_triv = U1Space(0 => 1)
    mid_spaces = map(1:n_mid_blocks) do _
        Db = D ÷ n_mid_blocks
        d1 = max(1, Db ÷ 4)
        d0 = max(1, Db - 2 * d1)
        U1Space(-1 => d1, 0 => d0, 1 => d1)
    end
    V_sum = SumSpace(V_triv, mid_spaces..., V_triv)
    nb = length(V_sum)

    rng = Random.MersenneTwister(42)
    Ws = map(1:L) do _
        W = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
        h_loc = randn(rng, T, P ← P)
        W[1, 1, 1, nb] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        for b in 2:(nb - 1)
            Vm = V_sum[b]
            W[1, 1, 1, b] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ Vm)
            W[b, 1, 1, nb] = 0.02 * randn(rng, T, Vm ⊗ P ← P ⊗ V_triv)
            for b2 in 2:(nb - 1)
                Vm2 = V_sum[b2]
                W[b, 1, 1, b2] = (0.01 / sqrt(D)) * randn(rng, T, Vm ⊗ P ← P ⊗ Vm2)
            end
        end
        W
    end
    H_cpu = InfiniteMPOHamiltonian(Ws)
    ψ_rng = Random.MersenneTwister(42)
    ψ_cpu = InfiniteMPS((t, s) -> randn(ψ_rng, t, s), T, fill(P, L), Vs)
    return ψ_cpu, H_cpu
end

function _pp_run_case(tag::String; D::Int, chi::Int, n_mid_blocks::Int = 1)
    @printf("\n=== [%s] D=%d chi=%d n_mid_blocks=%d ===\n", tag, D, chi, n_mid_blocks); flush(stdout)
    ψ_cpu, H_cpu = _pp_make_sumspace_u1(; D, chi, L = 2, n_mid_blocks)
    envs_cpu = environments(ψ_cpu, H_cpu, ψ_cpu; krylovdim = 8)
    GL2 = envs_cpu.GLs[1][2:(end - 1)]
    v_bytes = sum(length(b.data) * sizeof(eltype(b.data)) for b in BlockTensorKit.nonzero_values(GL2))
    @printf("v = %.3f MiB (nblocks=%d)\n", v_bytes / 1024^2, length(GL2)); flush(stdout)

    alg_eig = Arnoldi(; tol = 1e-8, maxiter = 10, krylovdim = 8, eager = true)
    Hac_cpu = MPSKit.AC_hamiltonian(1, ψ_cpu, H_cpu, ψ_cpu, envs_cpu; prepare = true)
    y_cpu = Hac_cpu(ψ_cpu.AC[1])
    val_cpu, _ = MPSKit.fixedpoint(Hac_cpu, ψ_cpu.AC[1], :SR, alg_eig)

    ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
    H_gpu = Adapt.adapt(CuArray, H_cpu)
    envs_gpu = environments(ψ_gpu, H_gpu, ψ_gpu; krylovdim = 8, storage = MPSKit.MemoryStorage())
    alloc = MPSKit.default_allocator(ψ_gpu, MPSKit.SerialScheduler())

    # Warmup + parity
    Ht = MPSKit.AC_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = true, allocator = alloc)
    yt = Ht(ψ_gpu.AC[1])
    Hf = MPSKit.AC_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = false, allocator = alloc)
    yf = Hf(ψ_gpu.AC[1])
    CUDA.synchronize()
    rel_pu = norm(Adapt.adapt(Array, yt) - Adapt.adapt(Array, yf)) / norm(Adapt.adapt(Array, yf))
    rel_cpu = norm(Adapt.adapt(Array, yt) - y_cpu) / norm(y_cpu)
    @printf("Parity: GPU(prep vs unprep)=%.3e, GPU vs CPU=%.3e\n", rel_pu, rel_cpu); flush(stdout)
    @test rel_pu < 1e-11
    @test rel_cpu < 1e-11
    Ht = nothing; Hf = nothing; yt = nothing; yf = nothing

    peak_ac_prep = Int64(0)
    peak_ac_unprep = Int64(0)
    est_ac_bytes = 0
    for prep in (true, false)
        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
        CUDA.synchronize()
        base_p = _pp_get_pool_curr()
        _pp_reset_pool_high!()
        t_prep = @elapsed begin
            Hac = MPSKit.AC_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = prep, allocator = alloc)
            CUDA.synchronize()
        end
        hwm_p = _pp_get_pool_high()
        live_p = _pp_get_pool_curr()
        if prep
            peak_ac_prep = hwm_p - base_p
        else
            peak_ac_unprep = hwm_p - base_p
            est_ac_bytes = MPSKit._estimated_prepared_env_bytes(Hac)
        end

        t_mv = @elapsed begin
            y = Hac(ψ_gpu.AC[1])
            for _ in 1:9
                y = Hac(ψ_gpu.AC[1])
            end
            CUDA.synchronize()
        end
        Hac = nothing; y = nothing

        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
        CUDA.synchronize()
        base_e = _pp_get_pool_curr()
        _pp_reset_pool_high!()
        val_gpu = zero(ComplexF64)
        t_full = @elapsed begin
            Hac2 = MPSKit.AC_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = prep, allocator = alloc)
            val_gpu, _ = MPSKit.fixedpoint(Hac2, ψ_gpu.AC[1], :SR, alg_eig, alloc)
            CUDA.synchronize()
        end
        hwm_e = _pp_get_pool_high()
        live_e = _pp_get_pool_curr()
        rel_E = abs(val_gpu - val_cpu) / max(1.0, abs(val_cpu))
        @printf("  prepare=%-5s | prep: %7.2f ms, HWM=%6.2fv, live=%6.2fv | mv: %6.2f ms/mv | prep+eig: %7.2f ms, HWM=%6.2fv, live=%6.2fv, |dE|=%.2e\n",
            string(prep),
            t_prep * 1000, (hwm_p - base_p) / v_bytes, (live_p - base_p) / v_bytes,
            t_mv * 100,
            t_full * 1000, (hwm_e - base_e) / v_bytes, (live_e - base_e) / v_bytes, rel_E); flush(stdout)
        @test rel_E < 1e-7
    end

    # AC2_hamiltonian(prepare=true) HWM & estimator bound
    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
    CUDA.synchronize()
    base_2n = _pp_get_pool_curr()
    _pp_reset_pool_high!()
    Hac2_u = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = false, allocator = alloc)
    CUDA.synchronize()
    peak_ac2_unprep = _pp_get_pool_high() - base_2n
    est_ac2_bytes = MPSKit._estimated_prepared_env_bytes(Hac2_u)
    MPSKit._free_prepared!(Hac2_u, true, envs_gpu.GLs, envs_gpu.GRs)
    Hac2_u = nothing

    GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
    CUDA.synchronize()
    base_2 = _pp_get_pool_curr()
    _pp_reset_pool_high!()
    t_ac2 = @elapsed begin
        Hac2 = MPSKit.AC2_hamiltonian(1, ψ_gpu, H_gpu, ψ_gpu, envs_gpu; prepare = true, allocator = alloc)
        CUDA.synchronize()
    end
    hwm_2 = _pp_get_pool_high()
    live_2 = _pp_get_pool_curr()
    peak_ac2_prep = hwm_2 - base_2
    @printf("  AC2 prepare=true | prep: %7.2f ms, HWM=%6.2fv, live=%6.2fv | est=%.2fv\n",
        t_ac2 * 1000, peak_ac2_prep / v_bytes, (live_2 - base_2) / v_bytes, est_ac2_bytes / v_bytes); flush(stdout)
    @test est_ac_bytes >= peak_ac_prep - peak_ac_unprep
    @test est_ac2_bytes >= peak_ac2_prep - peak_ac2_unprep
    MPSKit._free_prepared!(Hac2, true, envs_gpu.GLs, envs_gpu.GRs)
end

@testset "GPU prepare_operator peak, VRAM policy & reclaim" begin
    println("GPU: ", CUDA.name(CUDA.device()), " total=", round(CUDA.total_memory() / 1024^3, digits = 1), " GiB")
    tag = get(ENV, "PP_TAG", "AFTER")
    _pp_run_case(tag; D = 64, chi = 128, n_mid_blocks = 1)
    _pp_run_case(tag; D = 64, chi = 128, n_mid_blocks = 2)
    _pp_run_case(tag; D = 128, chi = 256, n_mid_blocks = 1)

    ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    if isdefined(ext, :_reclaim_krylov_weights_cache!)
        ext._reclaim_krylov_weights_cache!()
        @test isempty(ext._KRYLOV_WEIGHTS_CACHE)
        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext._KRYLOV_WEIGHTS_CACHE)
    end

    if isdefined(MPSKit, :_should_prepare_device)
        ψ_c, H_c = _pp_make_sumspace_u1(; D = 64, chi = 128, L = 2, n_mid_blocks = 1)
        ψ_g = Adapt.adapt(CuArray, ψ_c)
        H_g = Adapt.adapt(CuArray, H_c)
        envs_g = environments(ψ_g, H_g, ψ_g; krylovdim = 8, storage = MPSKit.MemoryStorage())
        alloc_g = MPSKit.default_allocator(ψ_g, MPSKit.SerialScheduler())
        y_skip = nothing
        withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "0") do
            H_skip = MPSKit.AC_hamiltonian(1, ψ_g, H_g, ψ_g, envs_g; prepare = true, allocator = alloc_g)
            @test !(H_skip.A isa MPSKit.PrecomputedDerivative)
            y_skip = H_skip(ψ_g.AC[1])
            CUDA.synchronize()
            @test isfinite(real(norm(y_skip)))
        end
        H_prep = MPSKit.AC_hamiltonian(1, ψ_g, H_g, ψ_g, envs_g; prepare = true, allocator = alloc_g)
        @test H_prep.A isa MPSKit.PrecomputedDerivative
        y_prep = H_prep(ψ_g.AC[1])
        CUDA.synchronize()
        rel_skip = norm(Adapt.adapt(Array, y_skip) - Adapt.adapt(Array, y_prep)) /
            norm(Adapt.adapt(Array, y_prep))
        @test rel_skip < 1e-11
        MPSKit._free_prepared!(H_prep, false, envs_g.GLs, envs_g.GRs)
        @test isfinite(norm(Adapt.adapt(Array, envs_g.GRs[1])))
        @test isfinite(norm(Adapt.adapt(Array, envs_g.GLs[1])))

        # Perms skipped on VRAM budget skip
        withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "0") do
            H_skip2 = MPSKit.AC2_hamiltonian(1, ψ_g, H_g, ψ_g, envs_g; prepare = :auto, allocator = alloc_g)
            @test !(H_skip2.AA isa MPSKit.PrecomputedDerivative)
            @test ismissing(H_skip2._CA_perm) && ismissing(H_skip2._AB_perm)
            MPSKit._free_prepared!(H_skip2, true, envs_g.GLs, envs_g.GRs)
        end

        # Forced CUDA.OutOfGPUMemoryError fallback on GPU
        MPSKit._reset_decision_log!()
        old_hook = MPSKit._PREPARE_OOM_HOOK[]
        try
            MPSKit._PREPARE_OOM_HOOK[] = _ -> throw(CUDA.OutOfGPUMemoryError(UInt64(1024)))
            H_oom = MPSKit.Defaults._with_test_hooks() do
                MPSKit.AC2_hamiltonian(1, ψ_g, H_g, ψ_g, envs_g; prepare = :auto, allocator = alloc_g)
            end
            @test !(H_oom.AA isa MPSKit.PrecomputedDerivative)
            @test ismissing(H_oom._CA_perm) && ismissing(H_oom._AB_perm)
            ac2_g = MPSKit.AC2(ψ_g, 1)
            @test isfinite(real(norm(H_oom(ac2_g))))
            MPSKit._free_prepared!(H_oom, true, envs_g.GLs, envs_g.GRs)
        finally
            MPSKit._PREPARE_OOM_HOOK[] = old_hook
            MPSKit._reset_decision_log!()
        end

        # _free_prepared!(::JordanMPO_AC2_Hamiltonian, true, ...) reclaims GPU VRAM
        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base_f = _pp_get_pool_curr()
        H2_prep = MPSKit.AC2_hamiltonian(1, ψ_g, H_g, ψ_g, envs_g; prepare = :always, allocator = alloc_g)
        CUDA.synchronize()
        live_f = _pp_get_pool_curr() - base_f
        MPSKit._free_prepared!(H2_prep, true, envs_g.GLs, envs_g.GRs)
        CUDA.synchronize()
        after_f = _pp_get_pool_curr() - base_f
        @test live_f > 0
        @test after_f < live_f * 0.25
        @test isfinite(norm(Adapt.adapt(Array, envs_g.GRs[1])))
        @test isfinite(norm(Adapt.adapt(Array, envs_g.GLs[1])))
    end
end

@testset "E18 chunked prepare on GPU: parity, peak, estimate" begin
    if CUDA.functional()
        ψ_c, H_c = _pp_make_sumspace_u1(; D = 16, chi = _fast_tests ? 128 : 256, L = 2, n_mid_blocks = 8)
        envs_c = environments(ψ_c, H_c, ψ_c; krylovdim = 6)
        GL = Adapt.adapt(CuArray, envs_c.GLs[1][2:(end - 1)])
        GR = Adapt.adapt(CuArray, envs_c.GRs[2][2:(end - 1)])
        O1 = Adapt.adapt(CuArray, H_c[1].A)
        O2 = Adapt.adapt(CuArray, H_c[2].A)
        bk, al = MPSKit.DefaultBackend(), MPSKit.DefaultAllocator()
        est_ac = MPSKit._estimated_prepared_env_bytes(MPSKit.MPO_AC_Hamiltonian(GL, O1, GR, bk, al))
        out = Dict{Symbol, Any}()
        for (tag, thr) in ((:unchunked, typemax(Int)), (:chunked, 0))
            MPSKit.with_prepare_chunk_min_bytes(thr) do
                # Warm up (compile) before measuring the pool high-water mark.
                Lw = MPSKit.prepare_operator_left(Val(1), GL, O1, bk, al); CUDA.unsafe_free!(Lw.data)
                Rw = MPSKit.prepare_operator_right(Val(2), GR, O2, bk, al); CUDA.unsafe_free!(Rw.data)
                GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim()
                base = _pp_get_pool_curr(); _pp_reset_pool_high!()
                L = MPSKit.prepare_operator_left(Val(1), GL, O1, bk, al)
                pL = _pp_get_pool_high() - base
                base = _pp_get_pool_curr(); _pp_reset_pool_high!()
                R = MPSKit.prepare_operator_right(Val(2), GR, O2, bk, al)
                pR = _pp_get_pool_high() - base
                out[tag] = (Array(L.data), Array(R.data), pL, pR,
                    length(L.data) * sizeof(eltype(L.data)), length(R.data) * sizeof(eltype(R.data)))
                CUDA.unsafe_free!(L.data); CUDA.unsafe_free!(R.data)
            end
        end
        u, c = out[:unchunked], out[:chunked]
        @printf("E18 GPU: L=%.2f MiB peak unchunked=%.2fx chunked=%.2fx est_ac=%.2fx | R=%.2f MiB peak unchunked=%.2fx chunked=%.2fx\n",
            u[5] / 2^20, u[3] / u[5], c[3] / c[5], est_ac / u[5], u[6] / 2^20, u[4] / u[6], c[4] / c[6])
        @test norm(u[1] - c[1]) <= 8 * eps(Float64) * norm(u[1])
        @test norm(u[2] - c[2]) <= 8 * eps(Float64) * norm(u[2])
        @test c[3] <= u[3]
        @test c[4] <= u[4]
        @test est_ac >= u[3]
    end
end

@testset "Non-Jordan multi-block prepare estimate >= GPU measured" begin
    if CUDA.functional()
        rng = Random.MersenneTwister(2026)
        P_nj = U1Space(0 => 1, 1 => 1)
        Vb1 = U1Space(-1 => 4, 0 => 6, 1 => 4)
        Vb2 = U1Space(-1 => 2, 0 => 4, 1 => 2)
        V_l1 = SumSpace(Vb1, Vb2)
        V_l2 = SumSpace(Vb1, Vb2, Vb1)
        V_l3 = SumSpace(Vb2, Vb1)
        V_o1 = SumSpace(Vb1, Vb2)
        V_o2 = SumSpace(P_nj, U1Space(0 => 1))
        GL_c = BlockTensorMap(randn(rng, ComplexF64, V_l1 ⊗ V_l2' ← V_l3))
        GR_c = BlockTensorMap(randn(rng, ComplexF64, V_l3 ⊗ V_o1 ← V_l1))
        O1_c = BlockTensorMap(randn(rng, ComplexF64, V_l2 ⊗ V_o2 ← V_o2 ⊗ V_o1))
        O2_c = BlockTensorMap(randn(rng, ComplexF64, V_o1 ⊗ V_o2 ← V_o2 ⊗ V_o1))
        GL_g = Adapt.adapt(CuArray, GL_c)
        GR_g = Adapt.adapt(CuArray, GR_c)
        O1_g = Adapt.adapt(CuArray, O1_c)
        O2_g = Adapt.adapt(CuArray, O2_c)

        bk, al = MPSKit.DefaultBackend(), MPSKit.DefaultAllocator()
        Hac = MPSKit.MPO_AC_Hamiltonian(GL_g, O1_g, GR_g, bk, al)
        Hac2 = MPSKit.MPO_AC2_Hamiltonian(GL_g, O1_g, O2_g, GR_g, bk, al)
        Hc = MPSKit.MPO_C_Hamiltonian(GL_g, GR_g, bk, al)
        @test MPSKit._needs_dense_copy(GL_g) && MPSKit._needs_dense_copy(GR_g)
        est_ac = MPSKit._estimated_prepared_env_bytes(Hac)
        est_ac2 = MPSKit._estimated_prepared_env_bytes(Hac2)
        est_c = MPSKit._estimated_prepared_env_bytes(Hc)
        fast_ac = MPSKit._fast_ac_prepare_upper_bytes(GL_g, O1_g, GR_g)
        fast_ac2 = MPSKit._fast_ac2_prepare_upper_bytes(GL_g, O1_g, O2_g, GR_g)
        fast_c = MPSKit._fast_c_prepare_upper_bytes(GL_g, GR_g)
        @test fast_ac >= est_ac
        @test fast_ac2 >= est_ac2
        @test fast_c >= est_c

        # Warm up (compile) and verify parity with CPU prepare_operator_left/right + TensorMap(GR_c)
        L_cpu = MPSKit.prepare_operator_left(Val(1), GL_c, O1_c, bk, al)
        R2_cpu = MPSKit.prepare_operator_right(Val(2), GR_c, O2_c, bk, al)
        GR_dense_cpu = TensorMap(GR_c)
        Hac_w = MPSKit.prepare_operator!!(Hac)
        Hac2_w = MPSKit.prepare_operator!!(Hac2)
        Hc_w = MPSKit.prepare_operator!!(Hc)
        @test norm(Array(Hac_w.leftenv.data) - L_cpu.data) <= 8 * eps(Float64) * norm(L_cpu.data)
        @test norm(Array(Hac_w.rightenv.data) - GR_dense_cpu.data) <= 8 * eps(Float64) * norm(GR_dense_cpu.data)
        @test norm(Array(Hac2_w.rightenv.data) - R2_cpu.data) <= 8 * eps(Float64) * norm(R2_cpu.data)
        MPSKit._free_prepared!(Hac_w, true)
        MPSKit._free_prepared!(Hac2_w, true)
        MPSKit._free_prepared!(Hc_w, true)
        Hac_w = nothing; Hac2_w = nothing; Hc_w = nothing

        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base1 = _pp_get_pool_curr(); _pp_reset_pool_high!()
        Hac_p = MPSKit.prepare_operator!!(Hac)
        CUDA.synchronize()
        peak_ac = _pp_get_pool_high() - base1
        MPSKit._free_prepared!(Hac_p, true)
        Hac_p = nothing

        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base2 = _pp_get_pool_curr(); _pp_reset_pool_high!()
        Hac2_p = MPSKit.prepare_operator!!(Hac2)
        CUDA.synchronize()
        peak_ac2 = _pp_get_pool_high() - base2
        MPSKit._free_prepared!(Hac2_p, true)
        Hac2_p = nothing

        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base_c = _pp_get_pool_curr(); _pp_reset_pool_high!()
        Hc_p = MPSKit.prepare_operator!!(Hc)
        CUDA.synchronize()
        peak_c = _pp_get_pool_high() - base_c
        MPSKit._free_prepared!(Hc_p, true)
        Hc_p = nothing

        # Skewed MPO_AC_Hamiltonian where `L_copy + R_copy` dominates `2*L_bytes + ...`
        V_tiny = U1Space(0 => 2)
        V_big1 = U1Space(-1 => 32, 0 => 64, 1 => 32)
        V_big2 = U1Space(-1 => 16, 0 => 32, 1 => 16)
        V_gr_l = SumSpace(V_big1, V_big2)
        V_gr_r = SumSpace(V_big2, V_big1)
        V_tiny_m = SumSpace(U1Space(0 => 1), U1Space(0 => 1))
        GL_sk_c = BlockTensorMap(randn(rng, ComplexF64, V_tiny ⊗ V_tiny_m' ← V_tiny))
        O_sk_c = BlockTensorMap(randn(rng, ComplexF64, V_tiny_m ⊗ P_nj ← P_nj ⊗ V_tiny_m))
        GR_sk_c = BlockTensorMap(randn(rng, ComplexF64, V_gr_l ⊗ V_tiny_m ← V_gr_r))
        GL_sk_g = Adapt.adapt(CuArray, GL_sk_c)
        O_sk_g = Adapt.adapt(CuArray, O_sk_c)
        GR_sk_g = Adapt.adapt(CuArray, GR_sk_c)
        Hac_sk = MPSKit.MPO_AC_Hamiltonian(GL_sk_g, O_sk_g, GR_sk_g, bk, al)
        align_g = MPSKit._GPU_ALLOC_ALIGN_BYTES
        L_sk_bytes = MPSKit._estimated_prepared_left_bytes(GL_sk_g, O_sk_g)
        L_copy_sk = MPSKit._align_up_bytes(L_sk_bytes, align_g)
        R_copy_sk = MPSKit._align_up_bytes(MPSKit._dense_tensor_bytes(GR_sk_g), align_g)
        est_sk = MPSKit._estimated_prepared_env_bytes(Hac_sk)
        fast_sk = MPSKit._fast_ac_prepare_upper_bytes(GL_sk_g, O_sk_g, GR_sk_g)
        @test MPSKit._needs_dense_copy(GR_sk_g)
        @test est_sk == L_copy_sk + R_copy_sk
        Hac_sk_w = MPSKit.prepare_operator!!(Hac_sk)
        MPSKit._free_prepared!(Hac_sk_w, true); Hac_sk_w = nothing
        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base_sk = _pp_get_pool_curr(); _pp_reset_pool_high!()
        Hac_sk_p = MPSKit.prepare_operator!!(Hac_sk)
        CUDA.synchronize()
        peak_sk = _pp_get_pool_high() - base_sk
        MPSKit._free_prepared!(Hac_sk_p, true); Hac_sk_p = nothing

        # Skewed MPO_AC2_Hamiltonian where step 2 (`L_live + 2 * R_bytes + ...`) dominates step 1
        V_gr2_l = SumSpace(V_big1, V_big2)
        V_gr2_r = SumSpace(V_big2, V_big1)
        GR_sk2_c = BlockTensorMap(randn(rng, ComplexF64, V_gr2_l ⊗ V_tiny_m ← V_gr2_r))
        O2_sk_c = BlockTensorMap(randn(rng, ComplexF64, V_tiny_m ⊗ P_nj ← P_nj ⊗ V_tiny_m))
        GR_sk2_g = Adapt.adapt(CuArray, GR_sk2_c)
        O2_sk_g = Adapt.adapt(CuArray, O2_sk_c)
        Hac2_sk = MPSKit.MPO_AC2_Hamiltonian(GL_sk_g, O_sk_g, O2_sk_g, GR_sk2_g, bk, al)
        est_ac2_sk = MPSKit._estimated_prepared_env_bytes(Hac2_sk)
        fast_ac2_sk = MPSKit._fast_ac2_prepare_upper_bytes(GL_sk_g, O_sk_g, O2_sk_g, GR_sk2_g)
        step1_ac2_sk = 2 * L_sk_bytes + MPSKit._prepared_input_scratch_bytes(GL_sk_g, align_g) +
            MPSKit._prepared_input_scratch_bytes(O_sk_g, align_g) +
            MPSKit._prepared_braiding_cache_bytes(O_sk_g, ComplexF64, align_g) +
            MPSKit._prepared_output_align_pad(Val(:left), GL_sk_g, O_sk_g, align_g)
        @test est_ac2_sk > step1_ac2_sk # step 2 dominates step 1
        Hac2_sk_w = MPSKit.prepare_operator!!(Hac2_sk)
        MPSKit._free_prepared!(Hac2_sk_w, true); Hac2_sk_w = nothing
        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base_ac2_sk = _pp_get_pool_curr(); _pp_reset_pool_high!()
        Hac2_sk_p = MPSKit.prepare_operator!!(Hac2_sk)
        CUDA.synchronize()
        peak_ac2_sk = _pp_get_pool_high() - base_ac2_sk
        MPSKit._free_prepared!(Hac2_sk_p, true); Hac2_sk_p = nothing

        # Skewed MPO_C_Hamiltonian where `L_dense + R_copy` dominates `L_copy + L_dense`
        GL_c_sk_c = BlockTensorMap(randn(rng, ComplexF64, V_tiny ⊗ V_tiny_m ← V_tiny))
        GL_c_sk_g = Adapt.adapt(CuArray, GL_c_sk_c)
        Hc_sk = MPSKit.MPO_C_Hamiltonian(GL_c_sk_g, GR_sk_g, bk, al)
        L_dense_c_sk = MPSKit._align_up_bytes(MPSKit._dense_tensor_bytes(GL_c_sk_g), align_g)
        R_copy_c_sk = MPSKit._align_up_bytes(MPSKit._dense_tensor_bytes(GR_sk_g), align_g)
        est_c_sk = MPSKit._estimated_prepared_env_bytes(Hc_sk)
        fast_c_sk = MPSKit._fast_c_prepare_upper_bytes(GL_c_sk_g, GR_sk_g)
        @test est_c_sk == L_dense_c_sk + R_copy_c_sk
        Hc_sk_w = MPSKit.prepare_operator!!(Hc_sk)
        MPSKit._free_prepared!(Hc_sk_w, true); Hc_sk_w = nothing
        GC.gc(true); MPSKit.reclaim_gpu_caches!(); CUDA.reclaim(); CUDA.synchronize()
        base_c_sk = _pp_get_pool_curr(); _pp_reset_pool_high!()
        Hc_sk_p = MPSKit.prepare_operator!!(Hc_sk)
        CUDA.synchronize()
        peak_c_sk = _pp_get_pool_high() - base_c_sk
        MPSKit._free_prepared!(Hc_sk_p, true); Hc_sk_p = nothing

        @printf("Non-Jordan GPU: AC peak=%d B est=%d B fast=%.0f B | AC2 peak=%d B est=%d B fast=%.0f B | C peak=%d B est=%d B fast=%.0f B | Skew AC=%d/%d AC2=%d/%d C=%d/%d\n",
            peak_ac, est_ac, fast_ac, peak_ac2, est_ac2, fast_ac2, peak_c, est_c, fast_c,
            peak_sk, est_sk, peak_ac2_sk, est_ac2_sk, peak_c_sk, est_c_sk)
        @test peak_ac > 0
        @test peak_ac2 > 0
        @test peak_c > 0
        @test peak_sk > 0
        @test peak_ac2_sk > 0
        @test peak_c_sk > 0
        @test fast_ac >= est_ac >= peak_ac
        @test fast_ac2 >= est_ac2 >= peak_ac2
        @test fast_c >= est_c >= peak_c
        @test fast_sk >= est_sk >= peak_sk
        @test fast_ac2_sk >= est_ac2_sk >= peak_ac2_sk
        @test fast_c_sk >= est_c_sk >= peak_c_sk
    end
end

@testset "GPU Jordan + braiding chunked prepare under allowscalar(false)" begin
    if CUDA.functional()
        gac = parentmodule(CUDA.allowscalar)
        old_req = gac.requested_scalar_indexing[]
        old_tls = get(task_local_storage(), :ScalarIndexing, nothing)
        CUDA.allowscalar(false)
        try
            let
            rng = Random.MersenneTwister(31415)
            P = U1Space(0 => 1, 1 => 1)
            V = U1Space(-1 => 4, 0 => 6, 1 => 4)
            V_triv = U1Space(0 => 1)
            Vc = U1Space(-1 => 1, 0 => 2, 1 => 1)
            V_sum = SumSpace(V_triv, Vc, Vc, V_triv)
            W1 = MPSKit.JordanMPOTensor{ComplexF64}(undef, V_sum ⊗ P ← P ⊗ V_sum)
            h_loc = randn(rng, ComplexF64, P ← P)
            W1[1, 1, 1, 4] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
            W1[1, 1, 1, 2] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ Vc)
            W1[2, 1, 1, 2] = 0.5 + 0.0im
            W1[2, 1, 1, 3] = 0.3 + 0.0im
            W1[3, 1, 1, 2] = 0.01 * randn(rng, ComplexF64, Vc ⊗ P ← P ⊗ Vc)
            W1[3, 1, 1, 3] = -0.25 + 0.0im
            W1[3, 1, 1, 4] = 0.02 * randn(rng, ComplexF64, Vc ⊗ P ← P ⊗ V_triv)
            H_j = InfiniteMPOHamiltonian([W1, copy(W1)])
            ψ_j = InfiniteMPS((t, s) -> randn(rng, t, s), ComplexF64, [P, P], [V, V])
            envs_j = environments(ψ_j, H_j, ψ_j; krylovdim = 6)

            GL_cpu = envs_j.GLs[1]
            GR_cpu = envs_j.GRs[2]
            W1_cpu, W2_cpu = H_j[1], H_j[2]
            bk = MPSKit.DefaultBackend()
            L_ref = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
                MPSKit.prepare_operator_left(Val(1), GL_cpu, W1_cpu, bk, MPSKit.DefaultAllocator())
            end
            R_ref = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
                MPSKit.prepare_operator_right(Val(2), GR_cpu, W2_cpu, bk, MPSKit.DefaultAllocator())
            end

            GL_g = Adapt.adapt(CuArray, GL_cpu)
            GR_g = Adapt.adapt(CuArray, GR_cpu)
            W1_g = Adapt.adapt(CuArray, W1_cpu)
            W2_g = Adapt.adapt(CuArray, W2_cpu)
            cuda_alloc = MPSKit.default_allocator(GL_g, MPSKit.SerialScheduler())
            for al_g in (MPSKit.DefaultAllocator(), cuda_alloc)
                MPSKit.with_prepare_chunk_min_bytes(0) do
                    Lw = MPSKit.prepare_operator_left(Val(1), GL_g, W1_g, bk, al_g)
                    Rw = MPSKit.prepare_operator_right(Val(2), GR_g, W2_g, bk, al_g)
                    @test norm(Array(Lw.data) - L_ref.data) <= 8 * eps(Float64) * max(norm(L_ref.data), 1)
                    @test norm(Array(Rw.data) - R_ref.data) <= 8 * eps(Float64) * max(norm(R_ref.data), 1)
                    CUDA.unsafe_free!(Lw.data); CUDA.unsafe_free!(Rw.data)
                end
            end

            # Mixed eltype on GPU: ComplexF64 env with Float64 JordanMPOTensor
            W1_f = MPSKit.JordanMPOTensor{Float64}(undef, V_sum ⊗ P ← P ⊗ V_sum)
            h_f = randn(rng, Float64, P ← P)
            W1_f[1, 1, 1, 4] = MPSKit.add_util_leg(0.05 * (h_f + h_f'))
            W1_f[1, 1, 1, 2] = 0.02 * randn(rng, Float64, V_triv ⊗ P ← P ⊗ Vc)
            W1_f[2, 1, 1, 2] = 0.5
            W1_f[3, 1, 1, 4] = 0.02 * randn(rng, Float64, Vc ⊗ P ← P ⊗ V_triv)
            L_mix_ref = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
                MPSKit.prepare_operator_left(Val(1), GL_cpu, W1_f, bk, MPSKit.DefaultAllocator())
            end
            W1_f_g = Adapt.adapt(CuArray, W1_f)
            L_mix_g = MPSKit.with_prepare_chunk_min_bytes(0) do
                MPSKit.prepare_operator_left(Val(1), GL_g, W1_f_g, bk, cuda_alloc)
            end
            @test norm(Array(L_mix_g.data) - L_mix_ref.data) <= 8 * eps(Float64) * max(norm(L_mix_ref.data), 1)
            CUDA.unsafe_free!(L_mix_g.data)

            # Non-Jordan SparseBlockTensorMap{AbstractTensorMap} with BraidingTensor entries
            P1_nb = U1Space(0 => 1, 1 => 1)
            P2_nb = U1Space(0 => 1, 1 => 2)
            O_nb_cpu = SparseBlockTensorMap{AbstractTensorMap{ComplexF64, typeof(P1_nb), 2, 2}}(undef, V_sum ⊗ P1_nb ← P1_nb ⊗ V_sum)
            O_nb_cpu[1, 1, 1, 2] = TensorMap(randn(rng, ComplexF64, V_triv ⊗ P1_nb ← P1_nb ⊗ Vc))
            O_nb_cpu[2, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(P1_nb, Vc, false)
            O_nb_cpu[3, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(P1_nb, Vc, false)
            O_nb_cpu[3, 1, 1, 3] = TensorKit.BraidingTensor{ComplexF64}(Vc, P1_nb, true)
            O_nb_cpu[1, 1, 1, 4] = TensorMap(randn(rng, ComplexF64, V_triv ⊗ P1_nb ← P1_nb ⊗ V_triv))
            GL_nb_cpu = BlockTensorMap(randn(rng, ComplexF64, V ⊗ V_sum' ← V))
            GR_nb_cpu = BlockTensorMap(randn(rng, ComplexF64, V ⊗ V_sum ← V))
            O_nb_dense = TensorMap(O_nb_cpu)
            L_nb_ref = MPSKit.prepare_operator_left(Val(1), TensorMap(GL_nb_cpu), O_nb_dense, bk, MPSKit.DefaultAllocator())
            R_nb_ref = MPSKit.prepare_operator_right(Val(2), TensorMap(GR_nb_cpu), O_nb_dense, bk, MPSKit.DefaultAllocator())

            GL_nb_g = Adapt.adapt(CuArray, GL_nb_cpu)
            GR_nb_g = Adapt.adapt(CuArray, GR_nb_cpu)
            st_nb_g = TensorKit.storagetype(GL_nb_g)
            O_nb_g = SparseBlockTensorMap{AbstractTensorMap{ComplexF64, typeof(P1_nb), 2, 2}}(undef, space(O_nb_cpu))
            for (K, v) in BlockTensorKit.nonzero_pairs(O_nb_cpu)
                O_nb_g[K] = v isa TensorKit.BraidingTensor ?
                    TensorKit.BraidingTensor{ComplexF64, typeof(v.V1), st_nb_g}(v.V1, v.V2, v.adjoint) :
                    Adapt.adapt(CuArray, v)
            end
            L_nb_g, R_nb_g = MPSKit.with_prepare_chunk_min_bytes(0) do
                @test MPSKit._prepare_chunk_eligible(GL_nb_g, O_nb_g, 4, 0)
                @test MPSKit._prepare_chunk_eligible(GR_nb_g, O_nb_g, 1, 0)
                (
                    MPSKit.prepare_operator_left(Val(1), GL_nb_g, O_nb_g, bk, cuda_alloc),
                    MPSKit.prepare_operator_right(Val(2), GR_nb_g, O_nb_g, bk, cuda_alloc),
                )
            end
            @test norm(Array(L_nb_g.data) - L_nb_ref.data) <= 8 * eps(Float64) * max(norm(L_nb_ref.data), 1)
            @test norm(Array(R_nb_g.data) - R_nb_ref.data) <= 8 * eps(Float64) * max(norm(R_nb_ref.data), 1)
            CUDA.unsafe_free!(L_nb_g.data); CUDA.unsafe_free!(R_nb_g.data)

            # Multi-block physical space (size(O, 2) > 1): ineligible for chunking -> falls back to unchunked on GPU,
            # while `_update_idP_cache!` evicts & frees previous GPU `idP` on key change.
            P_nb = SumSpace(P1_nb, P2_nb)
            O_ev_cpu = SparseBlockTensorMap{AbstractTensorMap{ComplexF64, typeof(P1_nb), 2, 2}}(undef, V_sum ⊗ P_nb ← P_nb ⊗ V_sum)
            O_ev_cpu[2, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(P1_nb, Vc, false)
            O_ev_cpu[2, 2, 2, 2] = TensorKit.BraidingTensor{ComplexF64}(Vc, P2_nb, true)
            O_ev_cpu[3, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(P1_nb, Vc, false)
            O_ev_dense = TensorMap(O_ev_cpu)
            L_ev_ref = MPSKit.prepare_operator_left(Val(1), TensorMap(GL_nb_cpu), O_ev_dense, bk, MPSKit.DefaultAllocator())
            R_ev_ref = MPSKit.prepare_operator_right(Val(2), TensorMap(GR_nb_cpu), O_ev_dense, bk, MPSKit.DefaultAllocator())
            O_ev_g = SparseBlockTensorMap{TensorMap{ComplexF64, typeof(P1_nb), 2, 2, st_nb_g}}(undef, space(O_ev_cpu))
            for (K, v) in BlockTensorKit.nonzero_pairs(O_ev_cpu)
                O_ev_g[K] = Adapt.adapt(CuArray, TensorMap(v))
            end
            @test !MPSKit._prepare_chunk_eligible(GL_nb_g, O_ev_g, 4, 0)
            @test !MPSKit._prepare_chunk_eligible(GR_nb_g, O_ev_g, 1, 0)
            L_ev_g = MPSKit.prepare_operator_left(Val(1), GL_nb_g, O_ev_g, bk, cuda_alloc)
            R_ev_g = MPSKit.prepare_operator_right(Val(2), GR_nb_g, O_ev_g, bk, cuda_alloc)
            @test norm(Array(L_ev_g.data) - L_ev_ref.data) <= 8 * eps(Float64) * max(norm(L_ev_ref.data), 1)
            @test norm(Array(R_ev_g.data) - R_ev_ref.data) <= 8 * eps(Float64) * max(norm(R_ev_ref.data), 1)
            CUDA.unsafe_free!(L_ev_g.data); CUDA.unsafe_free!(R_ev_g.data)
            let
                TT_id_ev_g = TensorKit.tensormaptype(typeof(P1_nb), 1, 1, st_nb_g)
                V_id1 = P1_nb ← P1_nb
                V_id2 = P2_nb ← P2_nb
                id1_g = MPSKit._alloc_idP(V_id1, TT_id_ev_g, cuda_alloc)
                c_ev_g = MPSKit._SingleTensorCache(V_id1, id1_g)
                @test MPSKit._update_idP_cache!(c_ev_g, V_id1, TT_id_ev_g, cuda_alloc) === id1_g
                id2_g = MPSKit._update_idP_cache!(c_ev_g, V_id2, TT_id_ev_g, cuda_alloc)
                @test id2_g !== id1_g && c_ev_g.key == V_id2 && c_ev_g.has
                MPSKit._free_single_cache!(c_ev_g, cuda_alloc)
                @test !c_ev_g.has
            end

            # Non-Bosonic (FermionParity) 4-leg _fill_braiding_tensor! path on GPU
            Pf1 = Vect[FermionParity](0 => 1, 1 => 1)
            Vf_triv = Vect[FermionParity](0 => 1)
            Vf_c = Vect[FermionParity](0 => 1, 1 => 1)
            Vf_sum = SumSpace(Vf_triv, Vf_c, Vf_c, Vf_c, Vf_triv)
            V_mps_f = Vect[FermionParity](0 => 2, 1 => 2)
            GL_f_cpu = BlockTensorMap(randn(rng, ComplexF64, V_mps_f ⊗ Vf_sum' ← V_mps_f))
            GR_f_cpu = BlockTensorMap(randn(rng, ComplexF64, V_mps_f ⊗ Vf_sum ← V_mps_f))
            O_f_cpu = SparseBlockTensorMap{AbstractTensorMap{ComplexF64, typeof(Pf1), 2, 2}}(undef, Vf_sum ⊗ Pf1 ← Pf1 ⊗ Vf_sum)
            O_f_cpu[1, 1, 1, 2] = TensorMap(randn(rng, ComplexF64, Vf_triv ⊗ Pf1 ← Pf1 ⊗ Vf_c))
            O_f_cpu[2, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(Pf1, Vf_c, false)
            O_f_cpu[3, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(Pf1, Vf_c, false)
            O_f_cpu[4, 1, 1, 2] = TensorKit.BraidingTensor{ComplexF64}(Vf_c, Pf1, true)
            O_f_cpu[2, 1, 1, 3] = TensorKit.BraidingTensor{ComplexF64}(Pf1, Vf_c, false)
            O_f_cpu[2, 1, 1, 4] = TensorKit.BraidingTensor{ComplexF64}(Vf_c, Pf1, true)
            O_f_cpu[3, 1, 1, 5] = TensorMap(randn(rng, ComplexF64, Vf_c ⊗ Pf1 ← Pf1 ⊗ Vf_triv))
            O_f_dense = TensorMap(O_f_cpu)
            L_f_ref = MPSKit.prepare_operator_left(Val(1), TensorMap(GL_f_cpu), O_f_dense, bk, MPSKit.DefaultAllocator())
            R_f_ref = MPSKit.prepare_operator_right(Val(2), TensorMap(GR_f_cpu), O_f_dense, bk, MPSKit.DefaultAllocator())

            GL_f_g = Adapt.adapt(CuArray, GL_f_cpu)
            GR_f_g = Adapt.adapt(CuArray, GR_f_cpu)
            st_f_g = TensorKit.storagetype(GL_f_g)
            O_f_g = SparseBlockTensorMap{AbstractTensorMap{ComplexF64, typeof(Pf1), 2, 2}}(undef, space(O_f_cpu))
            for (K, v) in BlockTensorKit.nonzero_pairs(O_f_cpu)
                O_f_g[K] = v isa TensorKit.BraidingTensor ?
                    TensorKit.BraidingTensor{ComplexF64, typeof(v.V1), st_f_g}(v.V1, v.V2, v.adjoint) :
                    Adapt.adapt(CuArray, v)
            end
            L_f_g = MPSKit._prepare_env_chunked(Val(:left), GL_f_g, O_f_g, bk, cuda_alloc)
            R_f_g = MPSKit._prepare_env_chunked(Val(:right), GR_f_g, O_f_g, bk, cuda_alloc)
            @test norm(Array(L_f_g.data) - L_f_ref.data) <= 8 * eps(Float64) * max(norm(L_f_ref.data), 1)
            @test norm(Array(R_f_g.data) - R_f_ref.data) <= 8 * eps(Float64) * max(norm(R_f_ref.data), 1)
            CUDA.unsafe_free!(L_f_g.data); CUDA.unsafe_free!(R_f_g.data)

            # Measured pool peak vs detailed/fast estimates, and post-free return to baseline.
            al_d = MPSKit.DefaultAllocator()
            free_h = Hp -> MPSKit._free_prepared!(Hp, true)
            free_t = t -> CUDA.unsafe_free!(t.data)
            # `prepared_operator_type` cannot promote the abstract-eltype `O_nb_g` storage, so
            # its full `prepare_operator!!` is not supported; measure the left / right steps instead.
            for (G_l, O_c, G_r, full) in ((GL_g, W1_g, GR_g, true), (GL_nb_g, O_nb_g, GR_nb_g, false))
                Hac_m = MPSKit.MPO_AC_Hamiltonian(G_l, O_c, G_r, bk, al_d)
                Hac2_m = MPSKit.MPO_AC2_Hamiltonian(G_l, O_c, O_c, G_r, bk, al_d)
                est_m, est2_m = MPSKit._estimated_prepared_env_bytes(Hac_m), MPSKit._estimated_prepared_env_bytes(Hac2_m)
                fast_m = MPSKit._fast_ac_prepare_upper_bytes(G_l, O_c, G_r)
                fast2_m = MPSKit._fast_ac2_prepare_upper_bytes(G_l, O_c, O_c, G_r)
                run1 = full ? (() -> MPSKit.prepare_operator!!(Hac_m)) :
                    (() -> MPSKit.prepare_operator_left(Val(1), G_l, O_c, bk, al_d))
                run2 = full ? (() -> MPSKit.prepare_operator!!(Hac2_m)) :
                    (() -> MPSKit.prepare_operator_right(Val(2), G_r, O_c, bk, al_d))
                pk, res = MPSKit.with_prepare_chunk_min_bytes(0) do
                    _pp_peak_and_residual(run1, full ? free_h : free_t)
                end
                pk2, res2 = MPSKit.with_prepare_chunk_min_bytes(0) do
                    _pp_peak_and_residual(run2, full ? free_h : free_t)
                end
                @test fast_m >= est_m >= pk > 0
                @test fast2_m >= est2_m >= pk2 > 0
                @test res <= 0 && res2 <= 0
            end
            # FermionParity (chunking-ineligible): direct chunked left vs AC step, right vs AC2 step 2.
            Hac_f = MPSKit.MPO_AC_Hamiltonian(GL_f_g, O_f_g, GR_f_g, bk, al_d)
            Hac2_f = MPSKit.MPO_AC2_Hamiltonian(GL_f_g, O_f_g, O_f_g, GR_f_g, bk, al_d)
            est_f, est2_f = MPSKit._estimated_prepared_env_bytes(Hac_f), MPSKit._estimated_prepared_env_bytes(Hac2_f)
            pk_fl, res_fl = _pp_peak_and_residual(() -> MPSKit._prepare_env_chunked(Val(:left), GL_f_g, O_f_g, bk, al_d), free_t)
            pk_fr, res_fr = _pp_peak_and_residual(() -> MPSKit._prepare_env_chunked(Val(:right), GR_f_g, O_f_g, bk, al_d), free_t)
            @test MPSKit._fast_ac_prepare_upper_bytes(GL_f_g, O_f_g, GR_f_g) >= est_f >= pk_fl > 0
            @test MPSKit._fast_ac2_prepare_upper_bytes(GL_f_g, O_f_g, O_f_g, GR_f_g) >= est2_f >= pk_fr > 0
            @test res_fl <= 0 && res_fr <= 0
            end
        finally
            gac.requested_scalar_indexing[] = old_req
            isnothing(old_tls) ? delete!(task_local_storage(), :ScalarIndexing) :
                task_local_storage(:ScalarIndexing, old_tls)
        end
    end
end
