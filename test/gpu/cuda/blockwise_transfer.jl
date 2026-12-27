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
        @test true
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
                withenv("MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => "1e-12") do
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
end
