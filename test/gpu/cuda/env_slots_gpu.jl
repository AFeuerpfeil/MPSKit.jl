println("
-------------------------------------
|   CUDA Environment Slot Tests     |
-------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: MemoryStorage, recalculate!, setslot!, update_slot!,
    has_halves, release_environments!, TransferMatrix
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, nonzero_values
using CUDA, cuTENSOR
using Adapt
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

_slot_tbytes(t::TensorMap) = Int64(length(t.data) * sizeof(eltype(t.data)))
_slot_tbytes(t::BlockTensorMap) = sum(_slot_tbytes, parent(t); init = Int64(0))
_slot_tbytes(t::SparseBlockTensorMap) = sum(_slot_tbytes, nonzero_values(t); init = Int64(0))
_slot_ebytes(envs) =
    sum(_slot_tbytes, envs.GLs; init = Int64(0)) + sum(_slot_tbytes, envs.GRs; init = Int64(0))

function _pool_used_no_gc()::Int64
    CUDA.synchronize()
    return Int64(CUDA.used_memory())
end

function _pool_used_gc()::Int64
    CUDA.synchronize()
    GC.gc(true)
    CUDA.reclaim()
    return Int64(CUDA.used_memory())
end

@testset "CUDA Environment Slot Ownership & No Double-Residency" begin
    CUDA.allowscalar(false)

    @testset "setslot!/update_slot! aliasing safety on GPU MemoryStorage" begin
        Random.seed!(201)
        V = ℂ^32
        P = ℂ^2
        t1 = adapt(CuVecCF32, randn(ComplexF32, V ← V))
        t2 = adapt(CuVecCF32, randn(ComplexF32, V ← V))
        t1_ref = Array(t1.data)
        # Shared tensor in two slots: replacing slot 2 must NOT free slot 1
        slots = [t1, t1]
        setslot!(MemoryStorage(), slots, 2, t2)
        @test slots[1] === t1
        @test Array(slots[1].data) == t1_ref

        # Self-assignment must NOT free
        t2_ref = Array(t2.data)
        setslot!(MemoryStorage(), slots, 2, t2)
        @test Array(slots[2].data) == t2_ref

        # Replacing unaliased slot eagerly frees old GPU buffer (no GC)
        big1 = adapt(CuVecCF32, randn(ComplexF32, ℂ^256 ← ℂ^256))
        big2 = adapt(CuVecCF32, randn(ComplexF32, ℂ^256 ← ℂ^256))
        nb = _slot_tbytes(big1)
        bslots = [big1]
        before = _pool_used_no_gc()
        setslot!(MemoryStorage(), bslots, 1, big2)
        after = _pool_used_no_gc()
        @test before - after >= nb ÷ 2
        @test MPSKit._is_freed(big1.data)

        # MPSKIT_ENV_EAGER_FREE=false disables eager freeing on device MemoryStorage
        big3 = adapt(CuVecCF32, randn(ComplexF32, ℂ^128 ← ℂ^128))
        big3_ref = Array(big3.data)
        big4 = adapt(CuVecCF32, randn(ComplexF32, ℂ^128 ← ℂ^128))
        cslots = [big3]
        withenv_config("MPSKIT_ENV_EAGER_FREE" => "false") do
            setslot!(MemoryStorage(), cslots, 1, big4)
        end
        @test !MPSKit._is_freed(big3.data)
        @test Array(big3.data) == big3_ref
    end

    @testset "FiniteEnvironments: no PreparedHalves on GPU & release_environments!" begin
        Random.seed!(202)
        L = 8
        D = 48
        P = ℂ^2
        X = S_x(ComplexF32, Trivial; spin = 1 // 2) * ComplexF32(2)
        ZZ = S_z_S_z(ComplexF32, Trivial; spin = 1 // 2) * ComplexF32(4)
        H = adapt(
            CuVecCF32,
            FiniteMPOHamiltonian(fill(P, L), (i,) => ComplexF32(-1.5) * X for i in 1:L) +
                FiniteMPOHamiltonian(fill(P, L), (i, i + 1) => -ZZ for i in 1:(L - 1))
        )
        ψ = adapt(CuVecCF32, FiniteMPS(randn, ComplexF32, L, P, ℂ^D))
        envs = environments(ψ, H, ψ; storage = MemoryStorage())
        @test !has_halves(envs)

        expectation_value(ψ, H, envs)
        E = _slot_ebytes(envs)
        @test E > 0
        before = _pool_used_no_gc()
        release_environments!(envs)
        after = _pool_used_no_gc()
        @test isempty(envs.GLs) && isempty(envs.GRs)
        @test before - after >= E ÷ 2
        release_environments!(envs) # idempotent
    end

    _fast_tests || @testset "Finite DMRG2 sweep GPU pool stays <= 1E + small (no forced GC)" begin
        Random.seed!(203)
        L = 12
        D = 96
        P = ℂ^2
        X = S_x(ComplexF32, Trivial; spin = 1 // 2) * ComplexF32(2)
        ZZ = S_z_S_z(ComplexF32, Trivial; spin = 1 // 2) * ComplexF32(4)
        H = adapt(
            CuVecCF32,
            FiniteMPOHamiltonian(fill(P, L), (i,) => ComplexF32(-1.5) * X for i in 1:L) +
                FiniteMPOHamiltonian(fill(P, L), (i, i + 1) => -ZZ for i in 1:(L - 1))
        )
        ψ = adapt(CuVecCF32, FiniteMPS(randn, ComplexF32, L, P, ℂ^D))
        envs = environments(ψ, H, ψ; storage = MemoryStorage())
        alg = DMRG2(; trunc = truncrank(D), maxiter = 1, tol = 1.0f-3, verbosity = 0)
        # Warmup sweep to compile and populate initial slots
        ψ, envs, _ = find_groundstate(ψ, H, alg, envs)
        E = _slot_ebytes(envs)
        old_GLs = copy(envs.GLs)
        old_GRs = copy(envs.GRs)
        base = _pool_used_gc()

        ψ, envs, _ = find_groundstate(ψ, H, alg, envs)
        delta_no_gc = _pool_used_no_gc() - base

        # Deterministic per-slot check: every replaced, non-aliased interior GL/GR block must
        # already be freed (or reused in place) without forced GC.
        live_slots = Any[]
        for Gs in (envs.GLs, envs.GRs), i in eachindex(Gs)
            isassigned(Gs, i) && push!(live_slots, Gs[i])
        end
        n_freed = 0
        n_reused = 0
        n_shared = 0
        n_leaked = 0
        for (old_Gs, cur_Gs) in ((old_GLs, envs.GLs), (old_GRs, envs.GRs)), i in 2:L
            old_t = old_Gs[i]
            if isassigned(cur_Gs, i) && old_t === cur_Gs[i]
                n_reused += 1
                continue
            end
            leaves = old_t isa TensorMap ? (old_t,) :
                old_t isa BlockTensorMap ? parent(old_t) :
                old_t isa SparseBlockTensorMap ? nonzero_values(old_t) : ()
            for blk in leaves
                blk isa TensorMap || continue
                if MPSKit._is_freed(blk.data)
                    n_freed += 1
                elseif MPSKit._tensor_aliases_data(blk, live_slots)
                    n_shared += 1
                else
                    n_leaked += 1
                end
            end
        end
        empty!(old_GLs)
        empty!(old_GRs)
        empty!(live_slots)
        delta_gc = _pool_used_gc() - base

        # On L=12 spin-1/2 TFIM, FiniteMPS caps D_max = 2^(L/2) = 64 (not 96) and the sparse
        # Dmpo=3 environment set is only E ≈ 0.33 MB, whereas 2*(L-1) two-site DMRG2 updates
        # leave ~4.89 MB of unrelated un-GC'd solver temporaries (AC2 Lanczos vectors, tsvd!
        # U/S/V, and replaced AL/AR/AC/C site tensors; delta_gc = 0.0 MB after GC; verified
        # scales 4x from L=10 D_max=32: E=0.08 MB, delta_no_gc=1.19 MB -> 4.76 MB at L=12).
        # The exact slot-residency invariant is enforced by `n_leaked == 0` above; `slack`
        # bounds unrelated pre-GC solver temporaries (8 MiB floor vs 4.89 MB measured).
        slack = max(Int64(8 << 20), E ÷ 4)
        @info "GPU DMRG2 sweep (no GC)" E_MB = round(E / 1e6; digits = 2) delta_MB = round(delta_no_gc / 1e6; digits = 2) delta_gc_MB = round(delta_gc / 1e6; digits = 2) n_freed n_reused n_shared n_leaked
        @test n_freed + n_reused > 0
        @test n_leaked == 0
        @test delta_no_gc <= E + slack
        @test delta_gc <= max(Int64(256 << 10), E ÷ 4)
    end

    _fast_tests || @testset "InfiniteMPO recalculate! GPU pool stays <= 1E + small (no forced GC)" begin
        Random.seed!(204)
        L = 4
        D = 128
        D_mpo = 16
        P = ℂ^2
        O_cpu = InfiniteMPO(
            PeriodicArray([randn(ComplexF32, ℂ^D_mpo ⊗ P ← P ⊗ ℂ^D_mpo) for _ in 1:L])
        )
        for i in 1:L
            O_cpu[i] = O_cpu[i] / norm(O_cpu[i])
        end
        ψ_cpu = InfiniteMPS(
            randn, ComplexF32, fill(P, L), fill(ℂ^D, L); tol = 1.0f-4, maxiter = 20
        )
        O = adapt(CuVecCF32, O_cpu)
        ψ = adapt(CuVecCF32, ψ_cpu)
        alg = MPSKit.Arnoldi(; tol = 1.0f-3, krylovdim = 6, maxiter = 1, eager = true)
        envs = environments(ψ, O, ψ, alg; storage = MemoryStorage())
        E = _slot_ebytes(envs)
        base = _pool_used_gc()

        recalculate!(envs, ψ, O, ψ, alg)
        d1 = _pool_used_no_gc() - base
        recalculate!(envs, ψ, O, ψ, alg)
        d2 = _pool_used_no_gc() - base
        slack = max(Int64(4 << 20), E ÷ 4)
        @info "GPU InfiniteMPO recalculate! (no GC)" E_MB = round(E / 1e6; digits = 2) d1_MB = round(d1 / 1e6; digits = 2) d2_MB = round(d2 / 1e6; digits = 2)
        @test d1 <= E + slack
        @test d2 <= E + slack
    end
end
