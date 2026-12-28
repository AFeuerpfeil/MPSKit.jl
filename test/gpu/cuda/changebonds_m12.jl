println("
-------------------------------------
|   CUDA Changebonds M12 tests      |
-------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: MemoryStorage, HostEnvStorage, release_environments!, recalculate!
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, nonzero_values
using CUDA, cuTENSOR
using Adapt
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

_m12_tensor_bytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_m12_tensor_bytes(t::BlockTensorMap) = sum(_m12_tensor_bytes, parent(t); init = Int64(0))
_m12_tensor_bytes(t::SparseBlockTensorMap) = sum(_m12_tensor_bytes, nonzero_values(t); init = Int64(0))
_m12_env_bytes(envs) =
    sum(_m12_tensor_bytes, envs.GLs; init = Int64(0)) +
    sum(_m12_tensor_bytes, envs.GRs; init = Int64(0))

function _pool_high_water_attr()
    isdefined(CUDA, :MEMPOOL_ATTR_USED_MEM_HIGH) && return CUDA.MEMPOOL_ATTR_USED_MEM_HIGH
    isdefined(CUDA, :CU_MEMPOOL_ATTR_USED_MEM_HIGH) && return CUDA.CU_MEMPOOL_ATTR_USED_MEM_HIGH
    if isdefined(CUDA, :CUDACore)
        cc = CUDA.CUDACore
        isdefined(cc, :MEMPOOL_ATTR_USED_MEM_HIGH) && return cc.MEMPOOL_ATTR_USED_MEM_HIGH
        isdefined(cc, :CU_MEMPOOL_ATTR_USED_MEM_HIGH) && return cc.CU_MEMPOOL_ATTR_USED_MEM_HIGH
    end
    return nothing
end

function _reset_pool_high_water!()
    CUDA.synchronize()
    attr = _pool_high_water_attr()
    isnothing(attr) && return nothing
    pool = CUDA.memory_pool(CUDA.device())
    CUDA.attribute!(pool, attr, UInt64(0))
    return nothing
end

function _read_pool_high_water()::Int64
    CUDA.synchronize()
    attr = _pool_high_water_attr()
    if !isnothing(attr)
        pool = CUDA.memory_pool(CUDA.device())
        return Int64(CUDA.attribute(UInt64, pool, attr))
    end
    used = CUDA.used_memory()
    return ismissing(used) ? Int64(0) : Int64(used)
end

function _settle_gpu!()
    CUDA.synchronize()
    GC.gc(true)
    MPSKit.reclaim_gpu_caches!()
    CUDA.reclaim()
    CUDA.synchronize()
    return nothing
end

# Build an InfiniteMPOHamiltonian with SumSpace virtual space [1, D, 1] and a nonzero middle
# diagonal block (exponentially decaying long-range couplings compressed via SvdCut or directly
# constructed via JordanMPOTensor), so the middle level triggers a real GMRES linsolve.
function _make_sumspace_ham_gpu(T, L::Int, range_max::Int)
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
    H_cpu = changebonds(H_cpu, SvdCut(; trunc = trunctol(; rtol = 1.0e-6)))
    return adapt(CuArray{T}, H_cpu)
end

@testset "M12 OptimalExpand GPU correctness and uncapped peak residency" begin
    T = ComplexF32
    L = 2
    χ = 64
    add_χ = 32
    Random.seed!(2026)

    H = _make_sumspace_ham_gpu(T, L, 12)
    ψ_cpu = InfiniteMPS(rand, T, fill(ℂ^2, L), fill(ℂ^χ, L))
    ψ₀ = adapt(CuArray{T}, ψ_cpu)
    alg = OptimalExpand(; trunc = truncrank(add_χ))

    # Warmup compilation before measuring
    let ψw = adapt(CuArray{T}, ψ_cpu),
        ew = environments(ψw, H, ψw; storage = MemoryStorage())
        ψw_b, ew_b = changebonds(ψw, H, alg, ew; envs_policy = :build)
        release_environments!(ew_b)
        release_environments!(ew)
        ew2 = environments(ψw, H, ψw; storage = MemoryStorage())
        changebonds!(ψw, H, alg, ew2)
        release_environments!(ew2)
        ψw3 = adapt(CuArray{T}, ψ_cpu)
        ew3 = environments(ψw3, H, ψw3; storage = MemoryStorage())
        changebonds!(ψw3, H, alg, ew3; envs_policy = :none)
        release_environments!(ew3)
    end
    _settle_gpu!()

    # Reference environment sizes E (old χ) and E' (new χ) and unit v (one GL tensor at old χ)
    envs_ref = environments(ψ₀, H, ψ₀; storage = MemoryStorage())
    E_old = _m12_env_bytes(envs_ref)
    v_old = _m12_tensor_bytes(envs_ref.GLs[1])
    E0_val = real(sum(expectation_value(ψ₀, H, envs_ref)))
    release_environments!(envs_ref)
    _settle_gpu!()

    # 1) Non-mutating :build (holds old E + new E' simultaneously)
    ψ_b = adapt(CuArray{T}, ψ_cpu)
    envs_b_in = environments(ψ_b, H, ψ_b; storage = MemoryStorage())
    _settle_gpu!()
    base_b = Int64(CUDA.used_memory())
    _reset_pool_high_water!()
    ψ_b_out, envs_b_out = changebonds(ψ_b, H, alg, envs_b_in; envs_policy = :build)
    peak_build = _read_pool_high_water()
    E_new = _m12_env_bytes(envs_b_out)
    @test dim(left_virtualspace(ψ_b_out, 1)) == χ + add_χ
    @test real(sum(expectation_value(ψ_b, H, envs_b_in))) ≈ E0_val rtol = 1.0e-4
    @test real(sum(expectation_value(ψ_b_out, H, envs_b_out))) ≈
        real(sum(expectation_value(ψ_b_out, H))) rtol = 1.0e-4
    release_environments!(envs_b_in)
    release_environments!(envs_b_out)
    _settle_gpu!()

    # 2) In-place changebonds! (:reuse_inplace — releases old E before allocating new E')
    ψ_i = adapt(CuArray{T}, ψ_cpu)
    envs_i = environments(ψ_i, H, ψ_i; storage = MemoryStorage())
    _settle_gpu!()
    base_i = Int64(CUDA.used_memory())
    _reset_pool_high_water!()
    ψ_i_out, envs_i_out = changebonds!(ψ_i, H, alg, envs_i)
    peak_inplace = _read_pool_high_water()
    @test ψ_i_out === ψ_i && envs_i_out === envs_i
    @test abs(dot(ψ_i, ψ_b_out)) ≈ 1 atol = 1.0e-4
    @test real(sum(expectation_value(ψ_i, H, envs_i))) ≈
        real(sum(expectation_value(ψ_i, H))) rtol = 1.0e-4
    release_environments!(envs_i)
    _settle_gpu!()

    # 3) In-place changebonds! (:none — skips trailing rebuild and releases old E)
    ψ_n = adapt(CuArray{T}, ψ_cpu)
    envs_n = environments(ψ_n, H, ψ_n; storage = MemoryStorage())
    _settle_gpu!()
    base_n = Int64(CUDA.used_memory())
    _reset_pool_high_water!()
    ψ_n_out, envs_n_out = changebonds!(ψ_n, H, alg, envs_n; envs_policy = :none)
    peak_none = _read_pool_high_water()
    @test ψ_n_out === ψ_n && envs_n_out === envs_n
    @test isempty(envs_n.GLs) && isempty(envs_n.GRs)
    @test abs(dot(ψ_n, ψ_b_out)) ≈ 1 atol = 1.0e-4
    recalculate!(envs_n, ψ_n, H, ψ_n)
    @test real(sum(expectation_value(ψ_n, H, envs_n))) ≈
        real(sum(expectation_value(ψ_n, H))) rtol = 1.0e-4
    release_environments!(envs_n)
    _settle_gpu!()

    @info "M12 OptimalExpand GPU uncapped pool high-water mark (χ=$χ → $(χ + add_χ), L=$L)" E_old_MiB = E_old / 2^20 E_new_MiB = E_new / 2^20 v_old_MiB = v_old / 2^20 base_build_MiB = base_b / 2^20 peak_build_MiB = peak_build / 2^20 peak_inplace_MiB = peak_inplace / 2^20 peak_none_MiB = peak_none / 2^20 peak_build_in_E = peak_build / E_old peak_inplace_in_E = peak_inplace / E_old peak_none_in_E = peak_none / E_old

    if !isnothing(_pool_high_water_attr())
        @test peak_none < peak_build
        @test peak_inplace ≤ peak_build
    end
end

_fast_tests || @testset "M12 GPU multi-alg, HostEnvStorage & device-MemoryStorage non-mutation" begin
    T = ComplexF32
    Random.seed!(2027)
    P = ℂ^2
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    H_f32 = InfiniteMPOHamiltonian(
        PeriodicVector([P, P]),
        (1,) => T(1.5) * X, (2,) => T(1.5) * X,
        (1, 2) => -one(T) * (Z ⊗ Z), (2, 3) => -one(T) * (Z ⊗ Z),
    )
    H = adapt(CuArray{T}, H_f32)
    ψ_cpu = InfiniteMPS(rand, T, fill(P, 2), fill(ℂ^6, 2))
    ψ₀ = adapt(CuArray{T}, ψ_cpu)
    envs₀ = environments(ψ₀, H, ψ₀; storage = MemoryStorage())
    E₀ = real(sum(expectation_value(ψ₀, H, envs₀)))

    # SvdCut, RandExpand, UnionAlg on GPU (exercises _free_temps_gpu! & _free_non_aliasing_gpu_tensor!)
    for alg in (
            SvdCut(; trunc = truncrank(4)),
            RandExpand(; trunc = truncrank(2)),
            OptimalExpand(; trunc = truncrank(2)) & SvdCut(; trunc = truncrank(6)),
        )
        ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀; envs_policy = :build)
        @test real(sum(expectation_value(ψ₀, H, envs₀))) ≈ E₀ rtol = 1.0e-4
        @test real(sum(expectation_value(ψ_b, H, envs_b))) ≈
            real(sum(expectation_value(ψ_b, H))) rtol = 1.0e-4
        release_environments!(envs_b)

        ψ_i = copy(ψ₀)
        envs_i = environments(ψ_i, H, ψ_i; storage = MemoryStorage())
        changebonds!(ψ_i, H, alg, envs_i)
        @test real(sum(expectation_value(ψ_i, H, envs_i))) ≈
            real(sum(expectation_value(ψ_i, H))) rtol = 1.0e-4
        release_environments!(envs_i)
    end

    # Regression test (mk-env-slots semantics): 4-arg non-mutating SVD3SExpand & SketchedExpand
    # on device MemoryStorage must NOT overwrite or free caller's envs₀ slots.
    gl_ref = [adapt(Array, envs₀.GLs[i]) for i in 1:2]
    gr_ref = [adapt(Array, envs₀.GRs[i]) for i in 1:2]
    for (alg, kw) in (
            (SVD3SExpand(; add_rank = 2, oversampling = 1, noisefactor = 1.0e-4), NamedTuple()),
            (SketchedExpand(; trunc = truncrank(2)), (; style = :three_s, noisefactor = 1.0e-4)),
        )
        ψ_b, envs_b = changebonds(ψ₀, H, alg, envs₀; envs_policy = :build, kw...)
        @test real(sum(expectation_value(ψ₀, H, envs₀))) ≈ E₀ rtol = 1.0e-4
        for i in 1:2
            @test adapt(Array, envs₀.GLs[i]) ≈ gl_ref[i] rtol = 1.0e-5
            @test adapt(Array, envs₀.GRs[i]) ≈ gr_ref[i] rtol = 1.0e-5
        end
        @test real(sum(expectation_value(ψ_b, H, envs_b))) ≈
            real(sum(expectation_value(ψ_b, H))) rtol = 1.0e-3
        release_environments!(envs_b)

        ψ_i = copy(ψ₀)
        envs_i = environments(ψ_i, H, ψ_i; storage = MemoryStorage())
        changebonds!(ψ_i, H, alg, envs_i; kw...)
        @test real(sum(expectation_value(ψ_i, H, envs_i))) ≈
            real(sum(expectation_value(ψ_i, H))) rtol = 1.0e-3
        release_environments!(envs_i)
    end
    release_environments!(envs₀)

    # HostEnvStorage on GPU
    envs_h = environments(ψ₀, H, ψ₀; storage = HostEnvStorage(MemoryStorage()))
    ψ_hi = copy(ψ₀)
    changebonds!(ψ_hi, H, OptimalExpand(; trunc = truncrank(2)), envs_h)
    @test real(sum(expectation_value(ψ_hi, H, envs_h))) ≈
        real(sum(expectation_value(ψ_hi, H))) rtol = 1.0e-4
    release_environments!(envs_h)
    _settle_gpu!()

    # E6 default on GPU: 4-arg changebonds defaults to :reuse_inplace (single env set)
    ψ_d = copy(ψ₀)
    envs_d = environments(ψ_d, H, ψ_d; storage = MemoryStorage())
    @test MPSKit._default_envs_policy(ψ_d, envs_d) === :reuse_inplace
    ψ_d_out, envs_d_out = changebonds(ψ_d, H, OptimalExpand(; trunc = truncrank(2)), envs_d)
    @test envs_d_out === envs_d
    @test MPSKit.issamespace(envs_d_out, ψ_d_out, H, ψ_d_out)
    @test real(sum(expectation_value(ψ_d_out, H, envs_d_out))) ≈
        real(sum(expectation_value(ψ_d_out, H))) rtol = 1.0e-4
    release_environments!(envs_d_out)
    _settle_gpu!()
end
