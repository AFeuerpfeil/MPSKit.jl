println("
----------------------------------------
|  CUDA Blockwise Derivative Tests     |
----------------------------------------
")

using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using BlockTensorKit
using KrylovKit
using TensorKit
using TensorOperations
using MPSKit
using MPSKit: Defaults, MemoryStorage, release_environments!,
    MPO_C_Hamiltonian, MPO_AC_Hamiltonian, MPO_AC2_Hamiltonian

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const _BWD_ATTR_HIGH = let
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
const _BWD_ATTR_CUR = let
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

function _bwd_ensure_pool()
    tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(tmp)
    CUDA.synchronize()
    return CUDA.memory_pool(CUDA.device())
end

function _bwd_reset_hw!()
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_BWD_ATTR_HIGH) || CUDA.attribute!(pool, _BWD_ATTR_HIGH, UInt64(0))
    return pool
end

function _bwd_read_hw()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_BWD_ATTR_HIGH) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _BWD_ATTR_HIGH))
end

function _bwd_read_cur()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_BWD_ATTR_CUR) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _BWD_ATTR_CUR))
end

function _bwd_settle!()
    CUDA.synchronize()
    GC.gc(true)
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

function _with_bw_deriv(f::Function, mode::Symbol; chunks::Int = 8, min_bytes::Int = 0, frac::Float64 = 0.25)
    old_m = Defaults.derivative_blockwise[]
    old_k = Defaults.derivative_blockwise_chunks[]
    old_b = Defaults.derivative_blockwise_min_bytes[]
    old_f = Defaults.derivative_blockwise_vram_fraction[]
    Defaults.set_derivative_blockwise!(mode)
    Defaults.set_derivative_chunk_count!(chunks)
    Defaults.set_derivative_min_bytes!(min_bytes)
    Defaults.set_derivative_blockwise_vram_fraction!(frac)
    try
        return f()
    finally
        Defaults.set_derivative_blockwise!(old_m)
        Defaults.set_derivative_chunk_count!(old_k)
        Defaults.set_derivative_min_bytes!(old_b)
        Defaults.set_derivative_blockwise_vram_fraction!(old_f)
    end
end
_with_bw_deriv(mode::Symbol; kwargs...) = f -> _with_bw_deriv(f, mode; kwargs...)

function _make_u1_bond(chi::Int, max_q::Int)
    qs = -max_q:max_q
    ws = [exp(-0.5 * (q / max(1.0, max_q / 2.5))^2) for q in qs]
    ws ./= sum(ws)
    ds = [max(1, round(Int, w * chi)) for w in ws]
    return U1Space((q => d for (q, d) in zip(qs, ds))...)
end

function _relerr_gpu(a, b)
    aa = Array(a.data)
    bb = Array(b.data)
    nb = norm(bb)
    return nb == 0 ? norm(aa - bb) : norm(aa - bb) / nb
end

@testset "CUDA blockwise derivative peak & parity" begin
    _bwd_ensure_pool()

    @testset "AC single application peak & parity (U1, ComplexF32)" begin
        T = ComplexF32
        rng = MersenneTwister(2026)
        V = _make_u1_bond(512, 8)
        Wsp = _make_u1_bond(128, 4)
        P = U1Space(0 => 1, 1 => 1)

        GL = adapt(CuArray{T}, randn(rng, T, V ⊗ Wsp ← V))
        GR = adapt(CuArray{T}, randn(rng, T, V ⊗ Wsp ← V))
        W = adapt(CuArray{T}, randn(rng, T, Wsp' ⊗ P ← P ⊗ Wsp))
        x = adapt(CuArray{T}, randn(rng, T, V ⊗ P ← V))
        alloc = MPSKit.default_allocator(x, MPSKit.SerialScheduler())
        bk = MPSKit.cached_cutensor_backend()
        H = MPO_AC_Hamiltonian(GL, W, GR, bk, alloc)
        v_bytes = Int64(length(GL.data) * sizeof(T))
        out_bytes = Int64(length(x.data) * sizeof(T))

        # Warmup
        y_off = _with_bw_deriv(:off)(() -> H(x))
        y_bw = _with_bw_deriv(:on; chunks = 16)(() -> H(x))
        CUDA.synchronize()
        @test _relerr_gpu(y_bw, y_off) <= 1.0f-4
        y_ref = Array(y_off.data)
        y_off = nothing
        y_bw = nothing
        _bwd_settle!()

        # Measure unchunked peak (above GL + GR + x)
        base_off = _bwd_read_cur()
        _bwd_reset_hw!()
        yo = _with_bw_deriv(:off)(() -> H(x))
        CUDA.synchronize()
        dpeak_off = _bwd_read_hw() - base_off
        yo = nothing
        _bwd_settle!()

        # Measure chunked K=8 and K=16 peak (above GL + GR + x + out)
        peaks = Dict{Int, Int64}()
        for k in (4, 8, 16)
            # Warmup K
            yw = _with_bw_deriv(:on; chunks = k)(() -> H(x))
            CUDA.synchronize()
            @test norm(Array(yw.data) - y_ref) / norm(y_ref) <= 1.0f-4
            yw = nothing
            _bwd_settle!()

            base_k = _bwd_read_cur()
            _bwd_reset_hw!()
            yk = _with_bw_deriv(:on; chunks = k)(() -> H(x))
            CUDA.synchronize()
            dpeak_k = _bwd_read_hw() - base_k
            peaks[k] = dpeak_k
            yk = nothing
            _bwd_settle!()
        end

        extra_k16 = peaks[16] - out_bytes
        extra_k8 = peaks[8] - out_bytes
        extra_off = dpeak_off - out_bytes
        @info "CUDA AC peak (U1, ComplexF32)" v_MiB = v_bytes / 2^20 off_v = extra_off / v_bytes k4_v = (peaks[4] - out_bytes) / v_bytes k8_v = extra_k8 / v_bytes k16_v = extra_k16 / v_bytes
        # Peak temp above GL+GR+x+out must be ≤ ~0.5v when chunked and strictly smaller than unchunked
        @test extra_k16 <= Int64(ceil(0.5 * v_bytes))
        @test extra_k8 < extra_off

        # Also verify TensorOperations.DefaultBackend() (no cuTENSOR) peak and parity
        H_def = MPO_AC_Hamiltonian(GL, W, GR, TensorOperations.DefaultBackend(), alloc)
        yd = _with_bw_deriv(:on; chunks = 16)(() -> H_def(x))
        CUDA.synchronize()
        @test norm(Array(yd.data) - y_ref) / norm(y_ref) <= 1.0f-4
        yd = nothing
        _bwd_settle!()
        base_d = _bwd_read_cur()
        _bwd_reset_hw!()
        yd = _with_bw_deriv(:on; chunks = 16)(() -> H_def(x))
        CUDA.synchronize()
        dpeak_d = _bwd_read_hw() - base_d - out_bytes
        yd = nothing
        @info "CUDA AC peak DefaultBackend K=16" dpeak_d_v = dpeak_d / v_bytes
        @test dpeak_d <= Int64(ceil(0.5 * v_bytes))
    end

    _fast_tests || @testset "C, AC, AC2 parity (F64 & F32) + JordanMPO [1, D, 1] + Z2 split" begin
        for (T, rtol) in ((ComplexF64, 1.0e-12), (ComplexF32, 1.0f-4))
            rng = MersenneTwister(303)
            V = _make_u1_bond(64, 4)
            Wsp = _make_u1_bond(16, 2)
            P = U1Space(0 => 1, 1 => 1)
            GL = adapt(CuArray{T}, randn(rng, T, V ⊗ Wsp ← V))
            GR = adapt(CuArray{T}, randn(rng, T, V ⊗ Wsp ← V))
            GR_c = adapt(CuArray{T}, randn(rng, T, V ⊗ Wsp' ← V))
            W = adapt(CuArray{T}, randn(rng, T, Wsp' ⊗ P ← P ⊗ Wsp))
            W1 = adapt(CuArray{T}, randn(rng, T, Wsp' ⊗ P ← P ⊗ Wsp))
            W2 = adapt(CuArray{T}, randn(rng, T, Wsp ⊗ P ← P ⊗ Wsp))
            xc = adapt(CuArray{T}, randn(rng, T, V ← V))
            xac = adapt(CuArray{T}, randn(rng, T, V ⊗ P ← V))
            xac2 = adapt(CuArray{T}, randn(rng, T, V ⊗ P ← V ⊗ P'))
            alloc = MPSKit.default_allocator(xac, MPSKit.SerialScheduler())

            Hc = MPO_C_Hamiltonian(GL, GR_c, TensorOperations.DefaultBackend(), alloc)
            @test _relerr_gpu(_with_bw_deriv(:on; chunks = 4)(() -> Hc(xc)), _with_bw_deriv(:off)(() -> Hc(xc))) <= rtol

            Hac = MPO_AC_Hamiltonian(GL, W, GR, TensorOperations.DefaultBackend(), alloc)
            @test _relerr_gpu(_with_bw_deriv(:on; chunks = 4)(() -> Hac(xac)), _with_bw_deriv(:off)(() -> Hac(xac))) <= rtol

            Hac2 = MPO_AC2_Hamiltonian(GL, W1, W2, GR, TensorOperations.DefaultBackend(), alloc)
            @test _relerr_gpu(_with_bw_deriv(:on; chunks = 4)(() -> Hac2(xac2)), _with_bw_deriv(:off)(() -> Hac2(xac2))) <= rtol

            # Z2 degeneracy-range split on GPU
            Vz = Z2Space(0 => 24, 1 => 20)
            Wz = Z2Space(0 => 6, 1 => 4)
            Pz = Z2Space(0 => 1, 1 => 1)
            GLz = adapt(CuArray{T}, randn(rng, T, Vz ⊗ Wz ← Vz))
            GRz = adapt(CuArray{T}, randn(rng, T, Vz ⊗ Wz ← Vz))
            Wz_op = adapt(CuArray{T}, randn(rng, T, Wz' ⊗ Pz ← Pz ⊗ Wz))
            xz = adapt(CuArray{T}, randn(rng, T, Vz ⊗ Pz ← Vz))
            Hz = MPO_AC_Hamiltonian(GLz, Wz_op, GRz, TensorOperations.DefaultBackend(), alloc)
            @test _relerr_gpu(_with_bw_deriv(:on; chunks = 6)(() -> Hz(xz)), _with_bw_deriv(:off)(() -> Hz(xz))) <= rtol
        end
    end

    _fast_tests || @testset "JordanMPO_AC_Hamiltonian unprepared + :auto engagement on GPU" begin
        T = ComplexF32
        P = U1Space(0 => 1, 1 => 1)
        Sz = TensorMap(T[-0.5 0; 0 0.5], P ← P)
        h_nn = randn(MersenneTwister(99), T, P ⊗ P ← P ⊗ P)
        h_nn = (h_nn + h_nn') / 2
        L = 2
        terms = Pair[]
        for i in 1:L
            push!(terms, (i,) => T(0.3) * Sz)
            for r in 1:3
                push!(terms, (i, i + r) => T(0.7^r) * h_nn)
            end
        end
        H_cpu = changebonds(InfiniteMPOHamiltonian(PeriodicVector(fill(P, L)), terms...), SvdCut(; trunc = trunctol(; rtol = 1.0e-5)))
        V = _make_u1_bond(64, 3)
        Random.seed!(42)
        ψ = adapt(CuArray{T}, InfiniteMPS(rand, T, fill(P, L), fill(V, L); tol = 1.0f-4, maxiter = 10))
        H = adapt(CuArray{T}, H_cpu)
        envs = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 4, maxiter = 2)
        alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
        Hac = MPSKit.AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :never, allocator = alloc)
        y_off = _with_bw_deriv(:off)(() -> Hac(ψ.AC[1]))
        # Force :auto with tiny VRAM fraction so it selects chunking automatically
        y_auto = _with_bw_deriv(:auto; min_bytes = 0, frac = 1.0e-6)(() -> Hac(ψ.AC[1]))
        @test _relerr_gpu(y_auto, y_off) <= 1.0f-4
        # In-place JordanMPO_AC_Hamiltonian
        y_ip = similar(y_off)
        _with_bw_deriv(:on; chunks = 4) do
            @test KrylovKit._supports_inplace_apply(Hac, ψ.AC[1])
            w = KrylovKit._apply_inplace!(y_ip, Hac, ψ.AC[1])
            @test w === y_ip
        end
        @test _relerr_gpu(y_ip, y_off) <= 1.0f-4
        release_environments!(envs)
    end
end
