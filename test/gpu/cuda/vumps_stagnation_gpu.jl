println("
----------------------------------------------
|  CUDA VUMPS stagnation L-BFGS smoke tests  |
----------------------------------------------
")

using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using TensorKit
using MPSKit
using MPSKit: HostEnvStorage, MemoryStorage, VUMPSStagnation, vumps_lbfgs_memory_bytes,
    reclaim_device_memory!, GrassmannMPS, OptimKit

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

# Method-error trap verifying device-backed Grassmann operations never reach the scalar-indexing
# `TensorKitManifolds.Grassmann._sincosSV` or `_lmul!` fallbacks. Uses strictly more-specific
# `CuArray` tensor signatures gated by `_VS_GRASSMANN_TRAP_ON` (zero overwrite warnings, zero
# effect on CPU tensors or when disabled).
const _VSCuTM = Union{
    TensorMap{<:Any, <:Any, <:Any, <:Any, <:CuArray},
    DiagonalTensorMap{<:Any, <:Any, <:CuArray},
}
const _VS_GRASSMANN_TRAP_ON = Ref(false)

struct _VSGrassmannTrapError <: Exception
    fn::Symbol
end
Base.showerror(io::IO, e::_VSGrassmannTrapError) =
    print(io, "unexpected call to TensorKitManifolds.Grassmann.$(e.fn) on CuArray-backed tensor")

for (Ts, Tv) in ((:_VSCuTM, :_VSCuTM), (:_VSCuTM, :AbstractTensorMap), (:AbstractTensorMap, :_VSCuTM))
    @eval function GrassmannMPS.Grassmann._sincosSV(α::Real, S::$Ts, V::$Tv)
        _VS_GRASSMANN_TRAP_ON[] && throw(_VSGrassmannTrapError(:_sincosSV))
        return invoke(GrassmannMPS.Grassmann._sincosSV, Tuple{Real, AbstractTensorMap, AbstractTensorMap}, α, S, V)
    end
    @eval function GrassmannMPS.Grassmann._lmul!(S::$Ts, V::$Tv)
        _VS_GRASSMANN_TRAP_ON[] && throw(_VSGrassmannTrapError(:_lmul!))
        return invoke(GrassmannMPS.Grassmann._lmul!, Tuple{AbstractTensorMap, AbstractTensorMap}, S, V)
    end
end

function _vs_pool_attr(names::Tuple)
    for mod in (CUDA, isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA)
        for nm in names
            isdefined(mod, nm) && return getfield(mod, nm)
        end
    end
    return nothing
end

const _VS_ATTR_HIGH = _vs_pool_attr((:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH))
const _VS_ATTR_CUR = _vs_pool_attr((:MEMPOOL_ATTR_USED_MEM_CURRENT, :CU_MEMPOOL_ATTR_USED_MEM_CURRENT))

function _vs_ensure_pool!()
    tmp = CUDA.zeros(Float32, 16)
    CUDA.unsafe_free!(tmp)
    CUDA.synchronize()
    return CUDA.memory_pool(CUDA.device())
end

function _vs_reset_hw!()
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_VS_ATTR_HIGH) || CUDA.attribute!(pool, _VS_ATTR_HIGH, UInt64(0))
    return pool
end

function _vs_read_hw()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_VS_ATTR_HIGH) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _VS_ATTR_HIGH))
end

function _vs_read_cur()::Int64
    CUDA.synchronize()
    pool = CUDA.memory_pool(CUDA.device())
    isnothing(_VS_ATTR_CUR) && return Int64(coalesce(CUDA.used_memory(), 0))
    return Int64(CUDA.attribute(UInt64, pool, _VS_ATTR_CUR))
end

function _vs_settle!()
    CUDA.synchronize()
    GC.gc(true)
    MPSKit.reclaim_gpu_caches!()
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

function _vs_j1j2_yc4_u1(::Type{T}; J1::Real = 1.0, J2::Real = 0.5) where {T}
    P = U1Space(1 // 2 => 1, -1 // 2 => 1)
    h_ex = zeros(T, 2, 2, 2, 2)
    h_ex[1, 1, 1, 1] = T(0.25); h_ex[2, 2, 2, 2] = T(0.25)
    h_ex[1, 2, 1, 2] = T(-0.25); h_ex[2, 1, 2, 1] = T(-0.25)
    h_ex[1, 2, 2, 1] = T(0.5); h_ex[2, 1, 1, 2] = T(0.5)
    H2 = TensorMap(h_ex, P ⊗ P ← P ⊗ P)
    W = 4
    idx(x, y) = (x - 1) * W + mod1(y, W)
    terms = Pair{Tuple{Int, Int}, typeof(H2)}[]
    for y in 1:W
        i = idx(1, y)
        push!(terms, (i, idx(2, y)) => T(J1) * H2)
        push!(terms, (i, idx(1, y + 1)) => T(J1) * H2)
        push!(terms, (i, idx(2, y + 1)) => T(J2) * H2)
        push!(terms, (i, idx(2, y - 1)) => T(J2) * H2)
    end
    canon = map(terms) do (p, op)
        p[1] > p[2] ? ((p[2], p[1]) => permute(op, ((2, 1), (4, 3)))) : (p => op)
    end
    return InfiniteMPOHamiltonian(PeriodicArray(fill(P, W)), canon...), P
end

function _vs_make_u1_init(::Type{T}, P, W::Int, D_per_sec::Int; seed::Int = 42) where {T}
    Random.seed!(seed)
    V = Vector{typeof(P)}(undef, W)
    for i in 1:W
        if isodd(i)
            V[i] = U1Space(
                -2 => D_per_sec ÷ 2, -1 => D_per_sec ÷ 2, 0 => D_per_sec,
                1 => D_per_sec ÷ 2, 2 => D_per_sec ÷ 2,
            )
        else
            V[i] = U1Space(
                -3 // 2 => D_per_sec ÷ 2, -1 // 2 => D_per_sec,
                1 // 2 => D_per_sec, 3 // 2 => D_per_sec ÷ 2,
            )
        end
    end
    return InfiniteMPS(randn, T, fill(P, W), V)
end

@testset "CUDA VUMPS stagnation L-BFGS hand-off & VRAM accounting" begin
    CUDA.allowscalar(false)
    _vs_ensure_pool!()

    T = ComplexF64
    W = 4
    D_per_sec = 24 # χ = 72 across U(1) sectors (matches E5a YC4 benchmark)
    H_cpu, P = _vs_j1j2_yc4_u1(T; J1 = 1.0, J2 = 0.5)
    ψ_cpu = _vs_make_u1_init(T, P, W, D_per_sec; seed = 42)
    H = adapt(CuArray{T}, H_cpu)
    ψ0 = adapt(CuArray{T}, ψ_cpu)

    # Confirm device residency and predicted LBFGS(m=4) memory
    @test all(t -> TensorKit.storagetype(t) <: CuArray, ψ0.AC)
    est_bytes = vumps_lbfgs_memory_bytes(ψ0; m = 4)
    @test est_bytes == vumps_lbfgs_memory_bytes(ψ0)
    @test est_bytes > 0

    # Build HostEnvStorage environments on GPU
    envs0 = environments(ψ0, H, ψ0; storage = HostEnvStorage())
    @test envs0.storage isa HostEnvStorage

    # Warmup (compile kernels & populate cuTENSOR/CUBLAS plans before measuring VRAM)
    stag_warm = VUMPSStagnation(; window = 1, factor = 0.1, min_iter = 1, enable_sequential = false, enable_lbfgs = true, lbfgs_m = 4)
    let
        ψ_w, e_w, info_w = find_groundstate(
            copy(ψ0), H,
            VUMPS(; tol = 1.0e-12, maxiter = 3, verbosity = 0, stagnation = stag_warm),
            deepcopy(envs0),
        )
        @test haskey(info_w, :stagnated) && info_w.stagnated === true
        @test info_w.stagnation_stage === :lbfgs
        @test all(t -> TensorKit.storagetype(t) <: CuArray, ψ_w.AC)
        @test e_w.storage isa HostEnvStorage
    end
    _vs_settle!()

    # 1. Measure baseline VRAM peak for pure VUMPS (stagnation = :off)
    cur_base0 = _vs_read_cur()
    _vs_reset_hw!()
    let
        ψ_off, e_off, info_off = find_groundstate(
            copy(ψ0), H,
            VUMPS(; tol = 1.0e-12, maxiter = 8, verbosity = 0, stagnation = :off),
            deepcopy(envs0),
        )
        @test !haskey(info_off, :stagnated)
        @test isfinite(info_off.galerkin)
        @test all(t -> TensorKit.storagetype(t) <: CuArray, ψ_off.AC)
        @test e_off.storage isa HostEnvStorage
    end
    hw_off = _vs_read_hw()
    _vs_settle!()
    cur_base1 = _vs_read_cur()

    # 2. Force stagnation hand-off to LBFGS(m=4) and measure peak + post-exit release
    stag = VUMPSStagnation(;
        window = 2, factor = 0.5, min_iter = 2,
        enable_sequential = false, enable_lbfgs = true, lbfgs_m = 4,
    )
    cur_before = _vs_read_cur()
    _vs_reset_hw!()
    gal_out = Ref(NaN)
    e_out = Ref(NaN)
    let
        _VS_GRASSMANN_TRAP_ON[] = true
        try
            ψ_lb, e_lb, info_lb = find_groundstate(
                copy(ψ0), H,
                VUMPS(; tol = 1.0e-12, maxiter = 10, verbosity = 0, stagnation = stag),
                deepcopy(envs0),
            )
            @test haskey(info_lb, :stagnated) && info_lb.stagnated === true
            @test info_lb.stagnation_stage === :lbfgs
            @test info_lb.lbfgs_iter >= 1
            @test info_lb.vumps_iter + info_lb.lbfgs_iter == info_lb.numiter
            @test all(t -> TensorKit.storagetype(t) <: CuArray, ψ_lb.AC)
            @test e_lb.storage isa HostEnvStorage
            gal_out[] = info_lb.galerkin
            e_out[] = real(expectation_value(ψ_lb, H, e_lb))
            @test isfinite(gal_out[])
            @test isfinite(e_out[])
        finally
            _VS_GRASSMANN_TRAP_ON[] = false
        end
    end
    hw_lbfgs = _vs_read_hw()
    _vs_settle!()
    cur_after = _vs_read_cur()

    extra_peak_bytes = max(Int64(0), hw_lbfgs - hw_off)
    delta_lbfgs_above_base = hw_lbfgs - cur_before
    retained_after_exit = cur_after - cur_before

    @info "CUDA VUMPS L-BFGS stagnation smoke test" χ = maximum(dim, left_virtualspace(ψ0)) est_lbfgs_MiB = round(est_bytes / 2^20; digits = 2) hw_vumps_MiB = round(hw_off / 2^20; digits = 2) hw_lbfgs_MiB = round(hw_lbfgs / 2^20; digits = 2) extra_peak_MiB = round(extra_peak_bytes / 2^20; digits = 2) delta_above_base_MiB = round(delta_lbfgs_above_base / 2^20; digits = 2) retained_after_exit_MiB = round(retained_after_exit / 2^20; digits = 2) gal = gal_out[] energy = e_out[]

    # Peak extra VRAM over baseline VUMPS:
    # - `est_bytes = vumps_lbfgs_memory_bytes(ψ0; m=4)` models the resident L-BFGS working set
    #   (`(2m + 7) * sizeof(AC) + 2 * sizeof(state)` ≈ 3.1 MiB at χ=72, ComplexF64, L=4).
    # - On CUDA with `CUDA.MEMPOOL_ATTR_USED_MEM_HIGH`, un-GC'd transient tensors across
    #   HagerZhang line-search steps (`retract`, `transport!`, `precondition`, `fg` env rebuilds)
    #   accumulate in the CUDA stream-ordered memory pool until Julia GC triggers (typically
    #   ~50–65 MiB above baseline VUMPS on an 80 GB A100 before GC fires; all freed on exit,
    #   verified by `retained_after_exit` below).
    # Allow `2 * est_bytes + 64 MiB` for transient pool/cuTENSOR/cuSOLVER workspace before GC.
    @test extra_peak_bytes <= 2 * est_bytes + 64 * 2^20

    # VRAM allocated during L-BFGS hand-off must be freed on exit (no leak of tangent history).
    @test retained_after_exit <= max(est_bytes ÷ 4, 4 * 2^20)
    @test abs(cur_base1 - cur_base0) <= max(est_bytes ÷ 4, 4 * 2^20)
end

_fast_tests || @testset "CUDA GrassmannMPS retract/transport/GradientGrassmann parity vs CPU" begin
    CUDA.allowscalar(false)

    # Confirm the method-error trap itself fires on direct CuArray-backed calls.
    let
        S_d = adapt(CuArray{Float64}, DiagonalTensorMap(ones(Float64, 4), ℂ^4))
        V_d = adapt(CuArray{ComplexF64}, TensorMap(ones(ComplexF64, 4, 4), ℂ^4 ← ℂ^4))
        _VS_GRASSMANN_TRAP_ON[] = true
        try
            @test_throws _VSGrassmannTrapError GrassmannMPS.Grassmann._sincosSV(0.1, S_d, V_d)
            @test_throws _VSGrassmannTrapError GrassmannMPS.Grassmann._lmul!(S_d, copy(V_d))
        finally
            _VS_GRASSMANN_TRAP_ON[] = false
        end
    end

    T = ComplexF64
    W = 4
    D_per_sec = 8 # small U(1) J1-J2 YC4 for fast exact F64 parity check
    H_cpu, P = _vs_j1j2_yc4_u1(T; J1 = 1.0, J2 = 0.5)
    ψ_cpu = _vs_make_u1_init(T, P, W, D_per_sec; seed = 107)
    H_gpu = adapt(CuArray{T}, H_cpu)
    ψ_gpu = adapt(CuArray{T}, ψ_cpu)

    # 1. Direct retract, transport!, precondition, and inner parity vs CPU (< 1e-10 in F64)
    envs_cpu = environments(ψ_cpu, H_cpu, ψ_cpu; storage = MemoryStorage())
    envs_gpu = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage())

    _VS_GRASSMANN_TRAP_ON[] = true
    try
        f_cpu, g_cpu = GrassmannMPS.fg(ψ_cpu, H_cpu, envs_cpu)
        f_gpu, g_gpu = GrassmannMPS.fg(ψ_gpu, H_gpu, envs_gpu)
        @test abs(f_gpu - f_cpu) ≤ 1.0e-11
        for i in 1:W
            @test norm(adapt(Array, g_gpu[i].Z) - g_cpu[i].Z) ≤ 1.0e-10 * max(1.0, norm(g_cpu[i].Z))
        end

        # Precondition & inner parity
        pg_cpu = GrassmannMPS.precondition(ψ_cpu, g_cpu)
        pg_gpu = GrassmannMPS.precondition(ψ_gpu, g_gpu)
        @test abs(GrassmannMPS.inner(ψ_gpu, g_gpu, pg_gpu) - GrassmannMPS.inner(ψ_cpu, g_cpu, pg_cpu)) ≤
            1.0e-10 * max(1.0, abs(GrassmannMPS.inner(ψ_cpu, g_cpu, pg_cpu)))

        # Retract parity
        α = -0.05
        ψr_cpu, hr_cpu = GrassmannMPS.retract(ψ_cpu, pg_cpu, α)
        ψr_gpu, hr_gpu = GrassmannMPS.retract(ψ_gpu, pg_gpu, α)
        @test all(t -> TensorKit.storagetype(t) <: CuArray, ψr_gpu.AL)
        for i in 1:W
            @test norm(adapt(Array, ψr_gpu.AL[i]) - ψr_cpu.AL[i]) ≤ 1.0e-10
            @test norm(adapt(Array, hr_gpu[i].Z) - hr_cpu[i].Z) ≤ 1.0e-10 * max(1.0, norm(hr_cpu[i].Z))
        end

        # Transport parity
        t_cpu = GrassmannMPS.transport!(deepcopy(g_cpu), ψ_cpu, pg_cpu, α, ψr_cpu)
        t_gpu = GrassmannMPS.transport!(deepcopy(g_gpu), ψ_gpu, pg_gpu, α, ψr_gpu)
        for i in 1:W
            @test norm(adapt(Array, t_gpu[i].Z) - t_cpu[i].Z) ≤ 1.0e-10 * max(1.0, norm(t_cpu[i].Z))
        end

        # 2. Full GradientGrassmann(LBFGS(4)) energy & gradient-norm parity vs CPU
        gg = GradientGrassmann(; method = OptimKit.LBFGS(4; maxiter = 6, gradtol = 1.0e-10, verbosity = 0))
        ψg_cpu, eg_cpu, info_cpu = find_groundstate(copy(ψ_cpu), H_cpu, gg, deepcopy(envs_cpu))
        ψg_gpu, eg_gpu, info_gpu = find_groundstate(copy(ψ_gpu), H_gpu, gg, deepcopy(envs_gpu))

        E_cpu = real(expectation_value(ψg_cpu, H_cpu, eg_cpu))
        E_gpu = real(expectation_value(ψg_gpu, H_gpu, eg_gpu))
        @test all(t -> TensorKit.storagetype(t) <: CuArray, ψg_gpu.AC)
        @test eg_gpu.storage isa HostEnvStorage
        @test abs(E_gpu - E_cpu) ≤ 1.0e-10 * max(1.0, abs(E_cpu))
        @test abs(info_gpu.gradientnorm - info_cpu.gradientnorm) ≤ 1.0e-9 * max(1.0, info_cpu.gradientnorm)
    finally
        _VS_GRASSMANN_TRAP_ON[] = false
    end
end
