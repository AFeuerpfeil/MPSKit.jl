println("
----------------------------------------
|   CUDA Blockwise MPO Transfer Tests  |
----------------------------------------
")

using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using KrylovKit
using TensorKit
using TensorOperations
using VectorInterface
using MPSKit
using MPSKit: Defaults, MemoryStorage, release_environments!, recalculate!,
    transfer_left!, transfer_right!, TransferMatrix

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

const _BW_ATTR_HIGH = let
    attr = nothing
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in (:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH)
            if isdefined(mod, nm)
                attr = getfield(mod, nm)
                break
            end
        end
        isnothing(attr) || break
    end
    attr
end
const _BW_ATTR_CUR = let
    attr = nothing
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in (:MEMPOOL_ATTR_USED_MEM_CURRENT, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT)
            if isdefined(mod, nm)
                attr = getfield(mod, nm)
                break
            end
        end
        isnothing(attr) || break
    end
    attr
end

function _bw_pool()
    tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(tmp)
    CUDA.synchronize()
    return CUDA.memory_pool(CUDA.device())
end

function _bw_reset_hw!()
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_BW_ATTR_HIGH) || CUDA.attribute!(pool, _BW_ATTR_HIGH, UInt64(0))
    return pool
end

function _bw_read_hw()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_BW_ATTR_HIGH) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _BW_ATTR_HIGH))
end

function _bw_read_cur()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_BW_ATTR_CUR) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _BW_ATTR_CUR))
end

function _bw_settle!()
    CUDA.synchronize()
    GC.gc(true)
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

function _with_bw(f, mode::Symbol; chunks::Int = 8, min_bytes::Int = 0)
    old_m = Defaults.transfer_blockwise[]
    old_k = Defaults.transfer_blockwise_chunks[]
    old_b = Defaults.transfer_blockwise_min_bytes[]
    Defaults.set_transfer_blockwise!(mode)
    Defaults.set_transfer_chunk_count!(chunks)
    Defaults.set_transfer_min_bytes!(min_bytes)
    try
        return f()
    finally
        Defaults.set_transfer_blockwise!(old_m)
        Defaults.set_transfer_chunk_count!(old_k)
        Defaults.set_transfer_min_bytes!(old_b)
    end
end

function _make_u1_bond(chi::Int, max_q::Int)
    qs = -max_q:max_q
    ws = [exp(-0.5 * (q / max(1.0, max_q / 2.5))^2) for q in qs]
    ws ./= sum(ws)
    ds = [max(1, round(Int, w * chi)) for w in ws]
    return U1Space((q => d for (q, d) in zip(qs, ds))...)
end

function _make_u1_mpo_ham(T, L::Int, D_target::Int)
    P = U1Space(0 => 1, 1 => 1)
    # Build a U1-symmetric long-range hopping Hamiltonian giving a non-trivial middle block W[2,2]
    Sz = TensorMap(T[-0.5 0; 0 0.5], P ← P)
    h_nn = randn(MersenneTwister(99), T, P ⊗ P ← P ⊗ P)
    h_nn = (h_nn + h_nn') / 2
    terms = Pair[]
    rmax = min(D_target, 16)
    for i in 1:L
        push!(terms, (i,) => T(0.3) * Sz)
        for r in 1:rmax
            push!(terms, (i, i + r) => T(0.7^r) * h_nn)
        end
    end
    H_cpu = InfiniteMPOHamiltonian(PeriodicVector(fill(P, L)), terms...)
    H_cpu = changebonds(H_cpu, SvdCut(; trunc = trunctol(; rtol = 1.0e-5)))
    return H_cpu, adapt(CuArray{T}, H_cpu)
end

@testset "CUDA blockwise transfer peak, parity, full env & graph capture" begin
    _bw_pool()
    T = ComplexF32

    @testset "Single transfer_left! / transfer_right! U1 peak & parity" begin
        rng = MersenneTwister(2026)
        V = _make_u1_bond(512, 8)
        W = _make_u1_bond(64, 4)
        P = U1Space(0 => 1, 1 => 1)
        x_cpu = randn(rng, T, V ⊗ W' ← V)
        A_cpu = randn(rng, T, V ⊗ P ← V)
        Ab_cpu = randn(rng, T, V ⊗ P ← V)
        OL_cpu = randn(rng, T, W ⊗ P ← P ⊗ W)
        OR_cpu = randn(rng, T, W' ⊗ P ← P ⊗ W')

        x = adapt(CuArray{T}, x_cpu)
        A = adapt(CuArray{T}, A_cpu)
        Ab = adapt(CuArray{T}, Ab_cpu)
        OL = adapt(CuArray{T}, OL_cpu)
        OR = adapt(CuArray{T}, OR_cpu)
        y_off = similar(x)
        y_bw = similar(x)
        v_bytes = Int64(length(x.data) * sizeof(T))
        alloc = MPSKit.default_allocator(x, MPSKit.SerialScheduler())
        bk = MPSKit.cached_cutensor_backend()

        # Left transfer
        _with_bw(:off) do
            transfer_left!(y_off, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        _bw_settle!()
        base_off = _bw_read_cur()
        _bw_reset_hw!()
        _with_bw(:off) do
            transfer_left!(y_off, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        dpeak_off_L = _bw_read_hw() - base_off

        _with_bw(:always; chunks = 8) do
            transfer_left!(y_bw, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        _bw_settle!()
        base_bw = _bw_read_cur()
        _bw_reset_hw!()
        _with_bw(:always; chunks = 8) do
            transfer_left!(y_bw, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        dpeak_bw_L = _bw_read_hw() - base_bw

        @info "Single U1 transfer_left! peak" v_MiB = v_bytes / 2^20 off_v = dpeak_off_L / v_bytes bw_v = dpeak_bw_L / v_bytes
        @test isapprox(Array(y_bw.data), Array(y_off.data); rtol = 1.0f-4, atol = 1.0f-4)
        @test dpeak_bw_L <= 1.8 * v_bytes
        @test dpeak_off_L >= 4.0 * v_bytes

        # Right transfer
        _with_bw(:off) do
            transfer_right!(y_off, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        _bw_settle!()
        base_off_R = _bw_read_cur()
        _bw_reset_hw!()
        _with_bw(:off) do
            transfer_right!(y_off, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        dpeak_off_R = _bw_read_hw() - base_off_R

        _with_bw(:always; chunks = 8) do
            transfer_right!(y_bw, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        _bw_settle!()
        base_bw_R = _bw_read_cur()
        _bw_reset_hw!()
        _with_bw(:always; chunks = 8) do
            transfer_right!(y_bw, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        dpeak_bw_R = _bw_read_hw() - base_bw_R

        @info "Single U1 transfer_right! peak" v_MiB = v_bytes / 2^20 off_v = dpeak_off_R / v_bytes bw_v = dpeak_bw_R / v_bytes
        @test isapprox(Array(y_bw.data), Array(y_off.data); rtol = 1.0f-4, atol = 1.0f-4)
        @test dpeak_bw_R <= 1.8 * v_bytes
        @test dpeak_off_R >= 4.0 * v_bytes
    end

    @testset "Full environments/recalculate! on U1 InfiniteMPOHamiltonian [1, D, 1]" begin
        L = 2
        H_cpu, H = _make_u1_mpo_ham(T, L, 12)
        P = U1Space(0 => 1, 1 => 1)
        V = _make_u1_bond(256, 6)
        Random.seed!(42)
        ψ_cpu = InfiniteMPS(rand, T, fill(P, L), fill(V, L); tol = 1.0f-4, maxiter = 10)
        ψ = adapt(CuArray{T}, ψ_cpu)

        # Warmup both modes
        _with_bw(:off) do
            ew = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 6, maxiter = 3)
            release_environments!(ew)
        end
        _with_bw(:always; chunks = 8) do
            ew = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 6, maxiter = 3)
            release_environments!(ew)
        end
        _bw_settle!()

        envs_off = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 6, maxiter = 1)
        v_bytes = Int64(maximum(i -> length(envs_off.GLs[1][i].data) * sizeof(T), 2:(length(envs_off.GLs[1]) - 1); init = Int(length(envs_off.GLs[1][2].data) * sizeof(T))))
        # Use a fresh env measure without release+reallocate confusion
        _bw_settle!()
        base_off = _bw_read_cur()
        _bw_reset_hw!()
        _with_bw(:off) do
            recalculate!(envs_off, ψ, H, ψ; krylovdim = 6, maxiter = 3)
        end
        dpeak_off = _bw_read_hw() - base_off
        E_off = real(sum(expectation_value(ψ, H, envs_off)))
        release_environments!(envs_off)
        _bw_settle!()

        envs_bw = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 6, maxiter = 1)
        _bw_settle!()
        base_bw = _bw_read_cur()
        _bw_reset_hw!()
        _with_bw(:always; chunks = 8) do
            recalculate!(envs_bw, ψ, H, ψ; krylovdim = 6, maxiter = 3)
        end
        dpeak_bw = _bw_read_hw() - base_bw
        E_bw = real(sum(expectation_value(ψ, H, envs_bw)))
        release_environments!(envs_bw)
        _bw_settle!()

        @info "Full U1 recalculate! peak" v_MiB = v_bytes / 2^20 off_v = dpeak_off / v_bytes bw_v = dpeak_bw / v_bytes saved_v = (dpeak_off - dpeak_bw) / v_bytes E_off E_bw
        @test isapprox(E_bw, E_off; rtol = 1.0f-3, atol = 1.0f-3)
        @test dpeak_off - dpeak_bw >= 2.0 * v_bytes
    end

    @testset "Graph capture on ProductTransferMatrix with :always" begin
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(314)
        V = _make_u1_bond(64, 4)
        W = _make_u1_bond(16, 2)
        P = U1Space(0 => 1, 1 => 1)
        A = adapt(CuArray{T}, randn(rng, T, V ⊗ P ← V))
        O = adapt(CuArray{T}, randn(rng, T, W ⊗ P ← P ⊗ W))
        x = adapt(CuArray{T}, randn(rng, T, V ⊗ W' ← V))
        b = adapt(CuArray{T}, randn(rng, T, V ⊗ W' ← V))
        alloc = MPSKit.default_allocator(x, MPSKit.SerialScheduler())
        tm = TransferMatrix([A, A], [O, O], [A, A], true; allocator = alloc)

        _with_bw(:always; chunks = 4) do
            y_ref = tm * x
            scratch = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            g = ext_cuda.LazyGraphCapturedOperator(
                MPSKit._with_cached_cutensor(tm, x), x; capture_after = 1
            )
            try
                for _ in 1:4
                    empty!(scratch)
                    y = MPSKit.apply_into_scratch(g, x, scratch)
                    @test isapprox(Array(y.data), Array(y_ref.data); rtol = 1.0f-4, atol = 1.0f-4)
                end
                @test g.captures == 1
                @test g.fallbacks == 0
                @test g.replays == 3
            finally
                MPSKit.release!(g)
                MPSKit._release_allocator!(scratch)
            end
        end

        # Also verify linsolve with graph_captured_operator (U1)
        _with_bw(:always; chunks = 4) do
            g = MPSKit.graph_captured_operator(tm, x)
            try
                res_g, _ = linsolve(g, b, x, GMRES(; krylovdim = 4, maxiter = 2), 1.0f0, -0.1f0)
                @test !isnothing(g.graph_exec)
                res_ref, _ = linsolve(tm, b, x, GMRES(; krylovdim = 4, maxiter = 2), 1.0f0, -0.1f0)
                @test isapprox(Array(res_g.data), Array(res_ref.data); rtol = 1.0f-4, atol = 1.0f-4)
            finally
                MPSKit.release!(g)
            end
        end

        # Also test Trivial symmetry graph capture
        Vt, Wt, Pt = ℂ^32, ℂ^12, ℂ^2
        At = adapt(CuArray{T}, randn(rng, T, Vt ⊗ Pt ← Vt))
        Ot = adapt(CuArray{T}, randn(rng, T, Wt ⊗ Pt ← Pt ⊗ Wt))
        xt = adapt(CuArray{T}, randn(rng, T, Vt ⊗ Wt' ← Vt))
        bt = adapt(CuArray{T}, randn(rng, T, Vt ⊗ Wt' ← Vt))
        tmt = TransferMatrix([At, At], [Ot, Ot], [At, At], true; allocator = alloc)

        _with_bw(:always; chunks = 4) do
            yt_ref = tmt * xt
            scratch = TensorOperations.CUDABufferAllocator(; memory = CUDA.DeviceMemory)
            gt = ext_cuda.LazyGraphCapturedOperator(
                MPSKit._with_cached_cutensor(tmt, xt), xt; capture_after = 1
            )
            try
                for _ in 1:4
                    empty!(scratch)
                    y = MPSKit.apply_into_scratch(gt, xt, scratch)
                    @test isapprox(Array(y.data), Array(yt_ref.data); rtol = 1.0f-4, atol = 1.0f-4)
                end
                @test gt.captures == 1
                @test gt.fallbacks == 0
                @test gt.replays == 3
            finally
                MPSKit.release!(gt)
                MPSKit._release_allocator!(scratch)
            end
        end

        _with_bw(:always; chunks = 4) do
            gt = MPSKit.graph_captured_operator(tmt, xt)
            try
                res_gt, _ = linsolve(gt, bt, xt, GMRES(; krylovdim = 4, maxiter = 2), 1.0f0, -0.1f0)
                @test !isnothing(gt.graph_exec)
                res_reft, _ = linsolve(tmt, bt, xt, GMRES(; krylovdim = 4, maxiter = 2), 1.0f0, -0.1f0)
                @test isapprox(Array(res_gt.data), Array(res_reft.data); rtol = 1.0f-4, atol = 1.0f-4)
            finally
                MPSKit.release!(gt)
            end
        end
    end

    @testset "GPU cached-plan parity: duals, d=3, U1xZ2, Float32/64, α/β+NaN, reclaim" begin
        rng = MersenneTwister(777)
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        Va = U1Space(-2 => 2, -1 => 3, 0 => 5, 1 => 3, 2 => 2)
        Vb = U1Space(-2 => 1, -1 => 4, 0 => 4, 1 => 2, 2 => 3)
        Wu = U1Space(-1 => 2, 0 => 3, 1 => 2)
        Pu = U1Space(0 => 1, 1 => 1)
        Pd3 = U1Space(0 => 2, 1 => 1)
        Vz = Vect[U1Irrep ⊠ Z2Irrep]((0, 0) => 3, (0, 1) => 2, (1, 0) => 2, (1, 1) => 3, (-1, 0) => 2, (-1, 1) => 2)
        Wz = Vect[U1Irrep ⊠ Z2Irrep]((0, 0) => 2, (0, 1) => 2, (1, 0) => 1, (-1, 0) => 1)
        Pz = Vect[U1Irrep ⊠ Z2Irrep]((0, 0) => 1, (1, 1) => 1)

        cases = (
            ("U1 duals CF64", ComplexF64, Va', Wu, Vb', Vb', Wu', Va', Pu', Pu', 1.0e-12),
            ("U1 d=3 CF64", ComplexF64, Va, Wu', Vb, Vb, Wu, Va, Pd3, Pd3, 1.0e-12),
            ("U1xZ2 CF64", ComplexF64, Vz, Wz', Vz, Vz, Wz, Vz, Pz, Pz, 1.0e-12),
            ("U1xZ2 duals CF64", ComplexF64, Vz', Wz, Vz', Vz', Wz', Vz', Pz', Pz', 1.0e-12),
            ("U1 F32", Float32, Va, Wu', Vb, Vb, Wu, Va, Pu, Pu, 1.0f-5),
            ("U1 F64", Float64, Va, Wu', Vb, Vb, Wu, Va, Pu, Pu, 1.0e-12),
        )
        for (_, Ts, V1, V2, V4, Vm1, Vm2, Vm3, Pin, Pout, tol) in cases
            xL = adapt(CuArray{Ts}, randn(rng, Ts, V1 ⊗ V2 ← V4))
            AL = adapt(CuArray{Ts}, randn(rng, Ts, V4 ⊗ Pin ← Vm3))
            OL = adapt(CuArray{Ts}, randn(rng, Ts, V2' ⊗ Pout ← Pin ⊗ Vm2))
            AbL = adapt(CuArray{Ts}, randn(rng, Ts, V1 ⊗ Pout ← Vm1))
            yL0 = adapt(CuArray{Ts}, randn(rng, Ts, Vm1 ⊗ Vm2' ← Vm3))

            xR = adapt(CuArray{Ts}, randn(rng, Ts, V1 ⊗ V2 ← V4))
            AR = adapt(CuArray{Ts}, randn(rng, Ts, Vm1 ⊗ Pin ← V1))
            OR = adapt(CuArray{Ts}, randn(rng, Ts, Vm2 ⊗ Pout ← Pin ⊗ V2))
            AbR = adapt(CuArray{Ts}, randn(rng, Ts, Vm3 ⊗ Pout ← V4))
            yR0 = adapt(CuArray{Ts}, randn(rng, Ts, Vm1 ⊗ Vm2 ← Vm3))

            alloc = MPSKit.default_allocator(xL, MPSKit.SerialScheduler())
            bk = MPSKit.cached_cutensor_backend()
            ab_grid = Ts <: Complex ?
                ((One(), Zero()), (Zero(), One()), (Zero(), Zero()), (Ts(0.3 - 0.2im), Ts(0.7 + 0.1im)), (Ts(0.4 + 0.5im), One())) :
                ((One(), Zero()), (Zero(), One()), (Zero(), Zero()), (Ts(0.3), Ts(0.7)), (Ts(0.4), One()))
            for (α, β) in ab_grid, K in (1, 3, 8)
                yLo, yLb = copy(yL0), copy(yL0)
                yRo, yRb = copy(yR0), copy(yR0)
                if MPSKit._iszero_scalar(β)
                    fill!(yLb.data, Ts(NaN)); fill!(yRb.data, Ts(NaN))
                end
                _with_bw(:off) do
                    transfer_left!(yLo, xL, OL, AL, AbL, α, β; backend = bk, allocator = alloc)
                    transfer_right!(yRo, xR, OR, AR, AbR, α, β; backend = bk, allocator = alloc)
                end
                _with_bw(:always; chunks = K) do
                    transfer_left!(yLb, xL, OL, AL, AbL, α, β; backend = bk, allocator = alloc)
                    transfer_right!(yRb, xR, OR, AR, AbR, α, β; backend = bk, allocator = alloc)
                end
                hLo, hLb = Array(yLo.data), Array(yLb.data)
                hRo, hRb = Array(yRo.data), Array(yRb.data)
                @test all(isfinite, hLb) && isapprox(hLb, hLo; rtol = tol, atol = tol)
                @test all(isfinite, hRb) && isapprox(hRb, hRo; rtol = tol, atol = tol)
            end
        end
        # Verify cache reclaim runs cleanly without errors
        ext_cuda.reclaim_gpu_caches!(; include_pinned = false)
        @test isempty(ext_cuda._BW_PLAN_CACHE)

        # Regression test (A7): cross-stream async transfer followed by immediate reclaim
        # must synchronize before freeing cached plan descriptor buffers (no UAF/illegal addr).
        xL = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, Va ⊗ Wu ← Vb))
        AL = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, Vb ⊗ Pu ← Va))
        OL = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, Wu' ⊗ Pu ← Pu ⊗ Wu))
        AbL = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, Va ⊗ Pu ← Va))
        yL_ref = adapt(CuArray{ComplexF32}, zeros(ComplexF32, Va ⊗ Wu' ← Va))
        yL_st = adapt(CuArray{ComplexF32}, zeros(ComplexF32, Va ⊗ Wu' ← Va))
        bk_cs = MPSKit.cached_cutensor_backend()
        _with_bw(:off) do
            transfer_left!(yL_ref, xL, OL, AL, AbL, One(), Zero(); backend = bk_cs)
        end
        CUDA.synchronize()
        s_worker = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        for iter in 1:6
            fill!(yL_st.data, ComplexF32(0))
            CUDA.stream!(s_worker) do
                _with_bw(:always; chunks = 4) do
                    transfer_left!(yL_st, xL, OL, AL, AbL, One(), Zero(); backend = bk_cs)
                end
            end
            # Reclaim on default stream while worker stream may still be executing
            ext_cuda._reclaim_blockwise_plans!(; include_pinned = false)
            @test isapprox(Array(yL_st.data), Array(yL_ref.data); rtol = 1.0f-4, atol = 1.0f-4)
        end
        CUDA.synchronize()
    end

    @testset "E14: right_cyclethrough! / recalculate! & asymmetric blockwise gating under tight VRAM" begin
        Ts = ComplexF32
        _, H_gpu = _make_u1_mpo_ham(Ts, 2, 4)
        P = U1Space(0 => 1, 1 => 1)
        V = _make_u1_bond(16, 2)
        Random.seed!(42)
        ψ_cpu = InfiniteMPS(randn, Ts, [P, P], [V, V])
        ψ = adapt(CuArray{Ts}, ψ_cpu)
        alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
        bk = MPSKit.cached_cutensor_backend()
        env_alg = Defaults.alg_environments(Ts; krylovdim = 8)

        # Reference unchunked environments
        envs_ref = _with_bw(:off) do
            MPSKit.environments(ψ, H_gpu, ψ, env_alg; storage = MemoryStorage())
        end

        # Tight VRAM fraction under :auto -> must engage blockwise and log decision
        old_frac = Defaults.transfer_blockwise_vram_fraction[]
        old_memlog = Defaults.memlog[]
        tmp = tempname() * ".jsonl"
        try
            Defaults.set_transfer_blockwise_vram_fraction!(1.0e-9)
            Defaults.set_memlog!(tmp)
            MPSKit._reset_decision_log!()
            envs_bw = _with_bw(:auto; min_bytes = 0) do
                e = MPSKit.InfiniteEnvironments(
                    MPSKit.initialize_environments(ψ, H_gpu, ψ; storage = MemoryStorage())...,
                    MemoryStorage(),
                    MPSKit.EnvironmentScratch(),
                )
                recalculate!(e, ψ, H_gpu, ψ, env_alg)
                e
            end
            for i in 1:2, k in 1:length(envs_ref.GRs[i])
                a = Array(envs_ref.GRs[i][k].data)
                b = Array(envs_bw.GRs[i][k].data)
                @test all(isfinite, b)
                @test isapprox(b, a; rtol = 1.0f-3, atol = 1.0f-3)
            end
            blob = read(tmp, String)
            @test occursin("\"category\":\"blockwise_transfer\"", blob)
            @test occursin("\"engaged\":true", blob)

            # Explicit right_cyclethrough! with asymmetric rectangular block (D_in=1 -> D_out=D)
            MPSKit._reset_decision_log!()
            GR_bw = MPSKit.PeriodicVector([deepcopy(g) for g in envs_ref.GRs])
            GR_ref = MPSKit.PeriodicVector([deepcopy(g) for g in envs_ref.GRs])
            _with_bw(:off) do
                MPSKit.right_cyclethrough!(2, GR_ref, ψ, H_gpu, ψ; backend = bk, allocator = alloc)
            end
            _with_bw(:auto; min_bytes = 0) do
                MPSKit.right_cyclethrough!(2, GR_bw, ψ, H_gpu, ψ; backend = bk, allocator = alloc)
            end
            for i in 1:2
                @test isapprox(Array(GR_bw[i][2].data), Array(GR_ref[i][2].data); rtol = 1.0f-3, atol = 1.0f-3)
            end

            # Verify Krylov tier switches to HostStagedBasisSpec under a tiny VRAM fraction
            old_hf = Defaults.KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[]
            try
                _withenv_config("MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => "1e-12") do
                    alg_sel = MPSKit.resolve_environment_solver(
                        Defaults.alg_environments(Ts; krylovdim = 8), ψ, H_gpu, ψ;
                        storage = MemoryStorage(),
                    )
                    @test alg_sel.basis isa MPSKit.HostStagedBasisSpec
                end
            finally
                Defaults.KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[] = old_hf
            end
        finally
            Defaults.set_transfer_blockwise_vram_fraction!(old_frac)
            Defaults.set_memlog!(old_memlog)
            isfile(tmp) && rm(tmp; force = true)
        end
    end

    _fast_tests || @testset "E14 scratch 1/chunks scaling (incl. skewed U1 & K up to 64)" begin
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(2027)
        # Skewed U1 bond where q=0 holds ~45% of χ (previously floored peak at ~1.8v regardless of K!)
        V = U1Space(-2 => 24, -1 => 80, 0 => 220, 1 => 80, 2 => 24)
        W = _make_u1_bond(48, 3)
        P = U1Space(0 => 1, 1 => 1)
        x = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, V ⊗ W' ← V))
        A = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, V ⊗ P ← V))
        Ab = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, V ⊗ P ← V))
        OL = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, W ⊗ P ← P ⊗ W))
        OR = adapt(CuArray{ComplexF32}, randn(rng, ComplexF32, W' ⊗ P ← P ⊗ W'))
        y_ref_L = similar(x)
        y_ref_R = similar(x)
        alloc = MPSKit.default_allocator(x, MPSKit.SerialScheduler())
        bk = MPSKit.cached_cutensor_backend()
        v_bytes = Int64(length(x.data) * sizeof(ComplexF32))

        _with_bw(:off) do
            transfer_left!(y_ref_L, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            transfer_right!(y_ref_R, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end

        peaks_L = Dict{Int, Int64}()
        peaks_R = Dict{Int, Int64}()
        for K in (1, 4, 8, 16, 32, 64)
            yL = similar(x); fill!(yL.data, ComplexF32(NaN))
            yR = similar(x); fill!(yR.data, ComplexF32(NaN))
            # Warmup plan outside high-water window
            _with_bw(:always; chunks = K) do
                transfer_left!(yL, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                transfer_right!(yR, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            end
            @test isapprox(Array(yL.data), Array(y_ref_L.data); rtol = 1.0f-5, atol = 1.0f-5)
            @test isapprox(Array(yR.data), Array(y_ref_R.data); rtol = 1.0f-5, atol = 1.0f-5)

            _bw_settle!()
            base_L = _bw_read_cur()
            _bw_reset_hw!()
            _with_bw(:always; chunks = K) do
                transfer_left!(yL, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            end
            peaks_L[K] = _bw_read_hw() - base_L

            _bw_settle!()
            base_R = _bw_read_cur()
            _bw_reset_hw!()
            _with_bw(:always; chunks = K) do
                transfer_right!(yR, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            end
            peaks_R[K] = _bw_read_hw() - base_R
        end
        @info "Skewed U1 peak/v scaling" v_MiB = v_bytes / 2^20 peaks_L_over_v = [k => round(peaks_L[k] / v_bytes; digits = 3) for k in (1, 4, 8, 16, 32, 64)] peaks_R_over_v = [k => round(peaks_R[k] / v_bytes; digits = 3) for k in (1, 4, 8, 16, 32, 64)]
        # Verify monotonic 1/K reduction (K=4 < K=1/2.5, K=16 < K=4/2.5, K=64 <= 0.25v)
        @test peaks_L[4] < 0.45 * peaks_L[1]
        @test peaks_L[16] < 0.45 * peaks_L[4]
        @test peaks_L[64] <= 0.25 * v_bytes
        @test peaks_R[4] < 0.45 * peaks_R[1]
        @test peaks_R[16] < 0.45 * peaks_R[4]
        @test peaks_R[64] <= 0.25 * v_bytes
    end

    _fast_tests || @testset "E14 parity vs unchunked (F64 <= 1e-12, F32 <= 1e-5, K up to 64)" begin
        rng = MersenneTwister(2028)
        V = U1Space(-2 => 10, -1 => 24, 0 => 50, 1 => 24, 2 => 10)
        W = U1Space(-1 => 4, 0 => 8, 1 => 4)
        P = U1Space(0 => 1, 1 => 1)
        for (Ts, tol) in ((ComplexF64, 1.0e-12), (Float64, 1.0e-12), (ComplexF32, 1.0f-5), (Float32, 1.0f-5))
            x = adapt(CuArray{Ts}, randn(rng, Ts, V ⊗ W' ← V))
            A = adapt(CuArray{Ts}, randn(rng, Ts, V ⊗ P ← V))
            Ab = adapt(CuArray{Ts}, randn(rng, Ts, V ⊗ P ← V))
            OL = adapt(CuArray{Ts}, randn(rng, Ts, W ⊗ P ← P ⊗ W))
            OR = adapt(CuArray{Ts}, randn(rng, Ts, W' ⊗ P ← P ⊗ W'))
            alloc = MPSKit.default_allocator(x, MPSKit.SerialScheduler())
            bk = MPSKit.cached_cutensor_backend()
            yL_ref = similar(x); yR_ref = similar(x)
            _with_bw(:off) do
                transfer_left!(yL_ref, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                transfer_right!(yR_ref, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            end
            hL_ref = Array(yL_ref.data)
            hR_ref = Array(yR_ref.data)
            for K in (1, 4, 8, 16, 32, 64)
                yL = similar(x); fill!(yL.data, Ts(NaN))
                yR = similar(x); fill!(yR.data, Ts(NaN))
                _with_bw(:always; chunks = K) do
                    transfer_left!(yL, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                    transfer_right!(yR, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                end
                @test isapprox(Array(yL.data), hL_ref; rtol = tol, atol = tol)
                @test isapprox(Array(yR.data), hR_ref; rtol = tol, atol = tol)
            end
        end
    end

    _fast_tests || @testset "E14 forced-OOM retry & budget override hooks" begin
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(2029)
        V = U1Space(-2 => 16, -1 => 48, 0 => 112, 1 => 48, 2 => 16)
        W = _make_u1_bond(32, 3)
        P = U1Space(0 => 1, 1 => 1)
        x = adapt(CuArray{ComplexF64}, randn(rng, ComplexF64, V ⊗ W' ← V))
        A = adapt(CuArray{ComplexF64}, randn(rng, ComplexF64, V ⊗ P ← V))
        Ab = adapt(CuArray{ComplexF64}, randn(rng, ComplexF64, V ⊗ P ← V))
        OL = adapt(CuArray{ComplexF64}, randn(rng, ComplexF64, W ⊗ P ← P ⊗ W))
        OR = adapt(CuArray{ComplexF64}, randn(rng, ComplexF64, W' ⊗ P ← P ⊗ W'))
        alloc = MPSKit.default_allocator(x, MPSKit.SerialScheduler())
        bk = MPSKit.cached_cutensor_backend()
        v_bytes = Int64(length(x.data) * sizeof(ComplexF64))

        yL_ref = similar(x); yR_ref = similar(x)
        _with_bw(:off) do
            transfer_left!(yL_ref, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            transfer_right!(yR_ref, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end

        # (1) Forced OOM via MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES:
        # Start at chunks=2 (scratch ~2.0v), set budget = 0.75v -> fails at K=2 & K=4, succeeds at K=8 (2 retries).
        budget_2retries = Int64(round(0.75 * v_bytes))
        yL_retry = similar(x); yR_retry = similar(x)
        c0 = ext_cuda._BW_OOM_RETRY_COUNT[]
        MPSKit.Defaults._with_test_hooks() do
            _withenv_config("MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES" => string(budget_2retries)) do
                _with_bw(:always; chunks = 2) do
                    MPSKit._reset_decision_log!()
                    MPSKit._with_verbosity_hint(2) do
                        transfer_left!(yL_retry, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                        transfer_right!(yR_retry, x, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                    end
                end
            end
        end
        @test ext_cuda._BW_OOM_RETRY_COUNT[] - c0 >= 4
        @test isapprox(Array(yL_retry.data), Array(yL_ref.data); rtol = 1.0e-12, atol = 1.0e-12)
        @test isapprox(Array(yR_retry.data), Array(yR_ref.data); rtol = 1.0e-12, atol = 1.0e-12)

        # (2) Budget impossibly tiny -> exhausts 2 retries and rethrows OutOfGPUMemoryError
        c1 = ext_cuda._BW_OOM_RETRY_COUNT[]
        MPSKit.Defaults._with_test_hooks() do
            _withenv_config("MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES" => "1024") do
                _with_bw(:always; chunks = 2) do
                    @test_throws CUDA.OutOfGPUMemoryError transfer_left!(
                        yL_retry, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc
                    )
                end
            end
        end
        @test ext_cuda._BW_OOM_RETRY_COUNT[] - c1 == 2

        # (3) Mocked allocator failure on first 2 attempts -> recovers on 3rd attempt (2 retries)
        yL_mock = similar(x)
        c2 = ext_cuda._BW_OOM_RETRY_COUNT[]
        ext_cuda._BW_TEST_FAIL_ALLOCS[] = 2
        try
            _with_bw(:always; chunks = 2) do
                transfer_left!(yL_mock, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            end
        finally
            ext_cuda._BW_TEST_FAIL_ALLOCS[] = 0
        end
        @test ext_cuda._BW_OOM_RETRY_COUNT[] - c2 == 2
        @test isapprox(Array(yL_mock.data), Array(yL_ref.data); rtol = 1.0e-12, atol = 1.0e-12)

        # (4) :auto mode with MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES selects chunks without OOM
        yL_auto = similar(x)
        c3 = ext_cuda._BW_OOM_RETRY_COUNT[]
        MPSKit.Defaults._with_test_hooks() do
            _withenv_config("MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES" => string(Int64(round(0.35 * v_bytes)))) do
                _with_bw(:auto; min_bytes = 0) do
                    transfer_left!(yL_auto, x, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
                end
            end
        end
        @test ext_cuda._BW_OOM_RETRY_COUNT[] == c3
        @test isapprox(Array(yL_auto.data), Array(yL_ref.data); rtol = 1.0e-12, atol = 1.0e-12)
    end

    @testset "E20 OOM retry preserves HostEnvStorage-cached operands (no UAF)" begin
        ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(2030)
        V = U1Space(-1 => 4, 0 => 8, 1 => 4)
        W = U1Space(-1 => 2, 0 => 4, 1 => 2)
        P = U1Space(0 => 1, 1 => 1)
        L = 3
        Vs = fill(V, L)
        ψ_cpu = InfiniteMPS(fill(P, L), Vs)
        O_cpu = PeriodicArray([randn(rng, ComplexF64, W ⊗ P ← P ⊗ W) for _ in 1:L])
        OR_cpu = PeriodicArray([randn(rng, ComplexF64, W' ⊗ P ← P ⊗ W') for _ in 1:L])
        # Build HostEnvStorage-backed slot containers holding TensorMaps with identical spaces
        # to the transfer operands so `v` and `y` live directly in `_HOST_ENV_DEV_CACHES`.
        h_slots = [randn(rng, ComplexF64, V ⊗ W' ← V) for _ in 1:L]
        y_slots = [randn(rng, ComplexF64, V ⊗ W' ← V) for _ in 1:L]
        storage = MPSKit.HostEnvStorage(; disk = false)
        DT = typeof(adapt(CuArray{ComplexF64}, h_slots[1]))
        v_cached = MPSKit._get_dev_slot(storage, h_slots, 1, DT)
        other_cached = MPSKit._get_dev_slot(storage, h_slots, 2, DT)
        y_cached = MPSKit._get_dev_slot(storage, y_slots, 1, DT)
        # Also populate a second independent HostEnvStorage container that is NOT pinned
        # and should still be evicted on reclaim.
        cold_slots = [randn(rng, ComplexF64, V ⊗ W' ← V) for _ in 1:2]
        cold_cached = MPSKit._get_dev_slot(storage, cold_slots, 1, DT)

        A = adapt(CuArray{ComplexF64}, ψ_cpu.AL[1])
        Ab = adapt(CuArray{ComplexF64}, ψ_cpu.AL[1])
        OL = adapt(CuArray{ComplexF64}, O_cpu[1])
        OR = adapt(CuArray{ComplexF64}, OR_cpu[1])
        alloc = MPSKit.default_allocator(v_cached, MPSKit.SerialScheduler())
        bk = MPSKit.cached_cutensor_backend()

        # Reference computed with unchunked dense path
        yL_ref = adapt(CuArray{ComplexF64}, similar(h_slots[1]))
        yR_ref = adapt(CuArray{ComplexF64}, similar(h_slots[1]))
        _with_bw(:off) do
            transfer_left!(yL_ref, v_cached, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            transfer_right!(yR_ref, v_cached, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        hL_ref = Array(yL_ref.data)
        hR_ref = Array(yR_ref.data)

        # (1) Direct `_transfer_oom_reclaim!` with pinned cached operands keeps them live,
        # frees unpinned slot in the same cache, and evicts unpinned containers.
        @test !MPSKit._is_freed(v_cached.data)
        @test !MPSKit._is_freed(other_cached.data)
        @test !MPSKit._is_freed(cold_cached.data)
        @test MPSKit._transfer_oom_reclaim!((y_cached, v_cached, OL, A, Ab))
        @test !MPSKit._is_freed(v_cached.data)
        @test !MPSKit._is_freed(y_cached.data)
        @test MPSKit._is_freed(other_cached.data)
        @test MPSKit._is_freed(cold_cached.data)
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)

        # (2) Re-stage cached operands and force OOM inside the blockwise retry path
        # via `_BW_TEST_FAIL_ALLOCS` while `v` and `y` live in `_HOST_ENV_DEV_CACHES`.
        v_retry = MPSKit._get_dev_slot(storage, h_slots, 1, DT)
        y_retry = MPSKit._get_dev_slot(storage, y_slots, 1, DT)
        c0 = ext_cuda._BW_OOM_RETRY_COUNT[]
        ext_cuda._BW_TEST_FAIL_ALLOCS[] = 1
        try
            _with_bw(:always; chunks = 2) do
                transfer_right!(y_retry, v_retry, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            end
        finally
            ext_cuda._BW_TEST_FAIL_ALLOCS[] = 0
        end
        @test ext_cuda._BW_OOM_RETRY_COUNT[] - c0 == 1
        @test !MPSKit._is_freed(v_retry.data)
        @test !MPSKit._is_freed(y_retry.data)
        @test isapprox(Array(y_retry.data), hR_ref; rtol = 1.0e-12, atol = 1.0e-12)

        # (3) Simulate the exact E20 dense->blockwise OOM retry branch:
        # dense transfer throws OutOfGPUMemoryError -> `_transfer_oom_reclaim!` -> `_blockwise_transfer_right!`
        # on the SAME cache-owned `y_retry`, `v_retry`, `OR`, `A`, `Ab`.
        v_retry2 = MPSKit._get_dev_slot(storage, h_slots, 1, DT)
        y_retry2 = MPSKit._get_dev_slot(storage, y_slots, 1, DT)
        @test MPSKit._transfer_oom_reclaim!((y_retry2, v_retry2, OR, A, Ab))
        _with_bw(:always; chunks = 4) do
            transfer_right!(y_retry2, v_retry2, OR, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
            transfer_left!(y_retry2, v_retry2, OL, A, Ab, One(), Zero(); backend = bk, allocator = alloc)
        end
        @test !MPSKit._is_freed(v_retry2.data)
        @test !MPSKit._is_freed(y_retry2.data)
        @test isapprox(Array(y_retry2.data), hL_ref; rtol = 1.0e-12, atol = 1.0e-12)

        # (4) Prepare OOM reclaim also preserves pinned cached operands.
        v_prep = MPSKit._get_dev_slot(storage, h_slots, 1, DT)
        y_prep = MPSKit._get_dev_slot(storage, y_slots, 1, DT)
        @test MPSKit._prepare_oom_reclaim!((y_prep, v_prep))
        @test !MPSKit._is_freed(v_prep.data)
        @test !MPSKit._is_freed(y_prep.data)
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)

        MPSKit.reclaim_gpu_caches!()
        @test isempty(ext_cuda._HOST_ENV_DEV_CACHES)
        @test isempty(MPSKit._RECLAIM_PINNED_BUFFERS)
    end
end
