println("
----------------------------------------------
|   Prepare operator peak & blockwise tests  |
----------------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: AC_hamiltonian, AC2_hamiltonian, C_hamiltonian,
    prepare_operator_left, prepare_operator_right, _fuse_env,
    _should_prepare_device, _prepare_vram_fraction, _estimated_prepared_env_bytes
using TensorKit
using TensorOperations
using TensorOperations: DefaultBackend, DefaultAllocator
using BlockTensorKit
using LinearAlgebra: norm
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _pp_dense_prepare_left_ref(GL, O)
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(O))
    GL_O = TensorOperations.tensoralloc_contract(
        TC, GL, ((1, 3), (2,)), false, O, ((1,), (2, 3, 4)), false,
        ((1, 3, 5), (2, 4)), Val(true), DefaultAllocator()
    )
    MPSKit.@plansor backend = DefaultBackend() allocator = DefaultAllocator() begin
        GL_O[-1 -2 -3; -4 -5] = GL[-1 1; -4] * O[1 -2; -5 -3]
    end
    if GL_O isa BlockTensorKit.AbstractBlockTensorMap
        TT = TensorKit.tensormaptype(spacetype(GL_O), numout(GL_O), numin(GL_O), storagetype(GL_O))
        S = spacetype(GL_O)
        V = ProductSpace{S, numout(GL_O)}(BlockTensorKit.oplus.(codomain(GL_O).spaces)) ←
            ProductSpace{S, numin(GL_O)}(BlockTensorKit.oplus.(domain(GL_O).spaces))
        tdense = TensorOperations.tensoralloc(TT, V, Val(true), DefaultAllocator())
        BlockTensorKit.issparse(GL_O) && zerovector!(tdense)
        BlockTensorKit._copy_subblocks!(tdense, GL_O)
    else
        tdense = GL_O
    end
    return repartition(MPSKit.fuse_legs(tdense, 1, 2), 2, 2; copy = true)
end

function _pp_dense_prepare_right_val2_ref(GR, O)
    TC = TensorOperations.promote_contract(scalartype(O), scalartype(GR))
    O_GR = TensorOperations.tensoralloc_contract(
        TC, O, ((1, 2, 3), (4,)), false, GR, ((2,), (1, 3)), false,
        ((4, 3), (5, 2, 1)), Val(true), DefaultAllocator()
    )
    MPSKit.@plansor backend = DefaultBackend() allocator = DefaultAllocator() begin
        O_GR[-1 -2; -4 -5 -3] = O[-3 -5; -2 1] * GR[-1 1; -4]
    end
    if O_GR isa BlockTensorKit.AbstractBlockTensorMap
        TT = TensorKit.tensormaptype(spacetype(O_GR), numout(O_GR), numin(O_GR), storagetype(O_GR))
        S = spacetype(O_GR)
        V = ProductSpace{S, numout(O_GR)}(BlockTensorKit.oplus.(codomain(O_GR).spaces)) ←
            ProductSpace{S, numin(O_GR)}(BlockTensorKit.oplus.(domain(O_GR).spaces))
        tdense = TensorOperations.tensoralloc(TT, V, Val(true), DefaultAllocator())
        BlockTensorKit.issparse(O_GR) && zerovector!(tdense)
        BlockTensorKit._copy_subblocks!(tdense, O_GR)
    else
        tdense = O_GR
    end
    return repartition(MPSKit.fuse_legs(tdense, 2, 1), 2, 2; copy = true)
end

struct _PPInjectedFault <: Exception end

# Counting / fault-injecting allocator: tracks live temporary (`Val(true)`) arrays, their
# high-water mark and foreign/double frees, and throws on the `fail_at`-th temporary alloc
# requested directly by `mpo_derivatives.jl` (TensorKit contraction kernels are not
# exception-safe w.r.t. their own scratch, so faults are not injected inside them).
mutable struct _PPCountingAllocator
    live::IdDict{Any, Nothing}
    max_live::Int
    nalloc::Int
    nowned::Int
    bad_free::Int
    fail_at::Int
end
_PPCountingAllocator(fail_at::Int = 0) = _PPCountingAllocator(IdDict{Any, Nothing}(), 0, 0, 0, 0, fail_at)

function _pp_alloc_owned_by_mpskit()::Bool
    for sf in stacktrace()
        # Skip TensorOperations/TensorKit allocator forwarding frames (e.g. TK's
        # `_tensoralloc_storage`), stopping at the first real caller frame so scratch
        # allocations from contraction kernels (`_blas_contract!`, etc.) stay excluded.
        sf.func in (
            :tensoralloc, :tensoralloc_add, :tensoralloc_contract,
            :_tensoralloc_storage, :_pp_alloc_owned_by_mpskit,
        ) && continue
        f = String(sf.file)
        endswith(f, "prepare_peak.jl") && continue
        return endswith(f, "mpo_derivatives.jl")
    end
    return false
end

function TensorOperations.tensoralloc(
        ::Type{A}, structure, ::Val{istemp}, a::_PPCountingAllocator
    ) where {A <: AbstractArray, istemp}
    istemp || return TensorOperations.tensoralloc(A, structure, Val(false))
    a.nalloc += 1
    if _pp_alloc_owned_by_mpskit()
        a.nowned += 1
        a.nowned == a.fail_at && throw(_PPInjectedFault())
    end
    x = TensorOperations.tensoralloc(A, structure, Val(false))
    a.live[x] = nothing
    a.max_live = max(a.max_live, length(a.live))
    return x
end
function TensorOperations.tensorfree!(x::AbstractArray, a::_PPCountingAllocator)
    haskey(a.live, x) ? delete!(a.live, x) : (a.bad_free += 1)
    return nothing
end

@testset "CPU bitwise identity (==) of single-block fast path vs dense path" begin
    for T in (Float64, ComplexF64)
        rng = Random.MersenneTwister(77)
        P = U1Space(0 => 1, 1 => 1)
        V = U1Space(-1 => 4, 0 => 6, 1 => 4)
        V_mid = U1Space(-1 => 2, 0 => 4, 1 => 2)
        V_triv = U1Space(0 => 1)
        V_sum = SumSpace(V_triv, V_mid, V_triv)
        Ws = map(1:2) do _
            W = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
            h_loc = randn(rng, T, P ← P)
            W[1, 1, 1, 3] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
            W[1, 1, 1, 2] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ V_mid)
            W[2, 1, 1, 3] = 0.02 * randn(rng, T, V_mid ⊗ P ← P ⊗ V_triv)
            W[2, 1, 1, 2] = 0.01 * randn(rng, T, V_mid ⊗ P ← P ⊗ V_mid)
            W
        end
        H = InfiniteMPOHamiltonian(Ws)
        ψ = InfiniteMPS((t, s) -> randn(rng, t, s), T, fill(P, 2), fill(V, 2))
        envs = environments(ψ, H, ψ; krylovdim = 8)

        GL_b = envs.GLs[1][2:(end - 1)]
        GR_b1 = envs.GRs[1][2:(end - 1)]
        GR_b2 = envs.GRs[2][2:(end - 1)]
        O1 = H[1].A
        O2 = H[2].A

        L_fast = prepare_operator_left(Val(1), GL_b, O1, DefaultBackend(), DefaultAllocator())
        L_ref = _pp_dense_prepare_left_ref(GL_b, O1)
        R1_fast = prepare_operator_right(Val(1), GR_b1, O1, DefaultBackend(), DefaultAllocator())
        R1_ref = TensorMap(GR_b1)
        R2_fast = prepare_operator_right(Val(2), GR_b2, O2, DefaultBackend(), DefaultAllocator())
        R2_ref = _pp_dense_prepare_right_val2_ref(GR_b2, O2)

        @test L_fast.data == L_ref.data
        @test R1_fast.data == R1_ref.data
        @test R2_fast.data == R2_ref.data

        Hac_fast = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
        A_ref_ac = MPSKit.PrecomputedACDerivative{T, spacetype(ψ), Vector{T}, DefaultBackend, DefaultAllocator}(
            L_ref, R1_ref, DefaultBackend(), DefaultAllocator()
        )
        Hac_ref = MPSKit.JordanMPO_AC_Hamiltonian{
            typeof(Hac_fast.D), typeof(Hac_fast.C), typeof(A_ref_ac), DefaultBackend, DefaultAllocator,
        }(
            Hac_fast.D, Hac_fast.I, Hac_fast.E, Hac_fast.C, Hac_fast.B, A_ref_ac,
            Hac_fast.GL_I, Hac_fast.GR_E, Hac_fast._C_perm, DefaultBackend(), DefaultAllocator()
        )
        @test Hac_fast(ψ.AC[1]).data == Hac_ref(ψ.AC[1]).data

        AC2 = MPSKit._transpose_front(ψ.AC[1]) * MPSKit._transpose_tail(ψ.AR[2])
        Hac2_fast = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
        A_ref_ac2 = MPSKit.PrecomputedAC2Derivative{T, spacetype(ψ), Vector{T}, DefaultBackend, DefaultAllocator}(
            L_ref, R2_ref, DefaultBackend(), DefaultAllocator()
        )
        @test Hac2_fast.AA(AC2).data == A_ref_ac2(AC2).data
    end
end

@testset "E18 chunked prepare (multi-block U1 Jordan) matches dense path" begin
    for T in (Float64, ComplexF64)
        rng = Random.MersenneTwister(1818)
        P = U1Space(0 => 1, 1 => 1)
        V = U1Space(-1 => 4, 0 => 6, 1 => 4)
        Vc = U1Space(-1 => 1, 0 => 2, 1 => 1)
        V_triv = U1Space(0 => 1)
        V_sum = SumSpace(V_triv, Vc, Vc, Vc, V_triv)
        Ws = map(1:2) do _
            W = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
            h_loc = randn(rng, T, P ← P)
            W[1, 1, 1, 5] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
            for k in 2:4
                W[1, 1, 1, k] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ Vc)
                W[k, 1, 1, 5] = 0.02 * randn(rng, T, Vc ⊗ P ← P ⊗ V_triv)
            end
            # A-block sparsity: A column 3 (W column 4) and A row 2 (W row 3) stay empty
            # so the chunked build exercises structurally-zero chunks.
            for (i, j) in ((2, 2), (2, 3), (4, 2), (4, 3))
                W[i, 1, 1, j] = 0.01 * randn(rng, T, Vc ⊗ P ← P ⊗ Vc)
            end
            W
        end
        H = InfiniteMPOHamiltonian(Ws)
        ψ = InfiniteMPS((t, s) -> randn(rng, t, s), T, fill(P, 2), fill(V, 2))
        envs = environments(ψ, H, ψ; krylovdim = 8)
        GL_b = envs.GLs[1][2:(end - 1)]
        GR_b2 = envs.GRs[2][2:(end - 1)]
        O1, O2 = H[1].A, H[2].A
        @test size(O1, 4) == 3 && size(O2, 1) == 3

        L_ch, R_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
            @test MPSKit._prepare_chunk_eligible(GL_b, O1, 4, 1)
            (
                prepare_operator_left(Val(1), GL_b, O1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_b2, O2, DefaultBackend(), DefaultAllocator()),
            )
        end
        L_un, R_un = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
            (
                prepare_operator_left(Val(1), GL_b, O1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_b2, O2, DefaultBackend(), DefaultAllocator()),
            )
        end
        L_ref = _pp_dense_prepare_left_ref(GL_b, O1)
        R_ref = _pp_dense_prepare_right_val2_ref(GR_b2, O2)

        @test space(L_ch) == space(L_ref) && space(R_ch) == space(R_ref)
        tolL = 8 * eps(real(T)) * max(norm(L_ref), 1)
        tolR = 8 * eps(real(T)) * max(norm(R_ref), 1)
        @test norm(L_ch - L_ref) <= tolL
        @test norm(R_ch - R_ref) <= tolR
        @test norm(L_ch - L_un) <= tolL
        @test norm(R_ch - R_un) <= tolR

        # Direct JordanMPOTensor with scalar identity entries in `W.scalars`
        # (including diagonal corners and interior identity scalars): must match unchunked
        # within 8*eps. Note: in production, `AC_hamiltonian`/`AC2_hamiltonian` pass `W.A`
        # (a `SparseBlockTensorMap` with materialized identities).
        W1_id = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
        h_id = randn(rng, T, P ← P)
        W1_id[1, 1, 1, 5] = MPSKit.add_util_leg(0.05 * (h_id + h_id'))
        W1_id[1, 1, 1, 2] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ Vc)
        W1_id[2, 1, 1, 2] = convert(T, 0.5)
        W1_id[2, 1, 1, 3] = convert(T, 0.3)
        W1_id[3, 1, 1, 2] = 0.01 * randn(rng, T, Vc ⊗ P ← P ⊗ Vc)
        W1_id[3, 1, 1, 3] = convert(T, -0.25)
        W1_id[3, 1, 1, 5] = 0.02 * randn(rng, T, Vc ⊗ P ← P ⊗ V_triv)
        H_id = InfiniteMPOHamiltonian([W1_id, copy(W1_id)])
        envs_id = environments(ψ, H_id, ψ; krylovdim = 8)
        GL_full = envs_id.GLs[1]
        GR_full = envs_id.GRs[2]
        W_j1, W_j2 = H_id[1], H_id[2]
        @test MPSKit._prepared_braiding_cache_bytes(W_j1, T, 1) == MPSKit._space_dim_bytes(P ← P, T)
        @test MPSKit._fast_ac_prepare_upper_bytes(GL_full, W_j1, GR_full) >=
            _estimated_prepared_env_bytes(MPSKit.MPO_AC_Hamiltonian(GL_full, W_j1, GR_full, DefaultBackend(), DefaultAllocator()))
        @test MPSKit._fast_ac2_prepare_upper_bytes(GL_full, W_j1, W_j2, GR_full) >=
            _estimated_prepared_env_bytes(MPSKit.MPO_AC2_Hamiltonian(GL_full, W_j1, W_j2, GR_full, DefaultBackend(), DefaultAllocator()))
        LJ_ch, RJ_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
            @test MPSKit._prepare_chunk_eligible(GL_full, W_j1, 4, 1)
            (
                prepare_operator_left(Val(1), GL_full, W_j1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_full, W_j2, DefaultBackend(), DefaultAllocator()),
            )
        end
        LJ_un, RJ_un = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
            (
                prepare_operator_left(Val(1), GL_full, W_j1, DefaultBackend(), DefaultAllocator()),
                prepare_operator_right(Val(2), GR_full, W_j2, DefaultBackend(), DefaultAllocator()),
            )
        end
        @test norm(LJ_ch - LJ_un) <= 8 * eps(real(T)) * max(norm(LJ_un), 1)
        @test norm(RJ_ch - RJ_un) <= 8 * eps(real(T)) * max(norm(RJ_un), 1)

        LJ_man, RJ_man = MPSKit.with_prepare_chunk_min_bytes(0) do
            (
                prepare_operator_left(Val(1), GL_full, W_j1, DefaultBackend(), TensorOperations.ManualAllocator()),
                prepare_operator_right(Val(2), GR_full, W_j2, DefaultBackend(), TensorOperations.ManualAllocator()),
            )
        end
        @test norm(LJ_man - LJ_un) <= 8 * eps(real(T)) * max(norm(LJ_un), 1)
        @test norm(RJ_man - RJ_un) <= 8 * eps(real(T)) * max(norm(RJ_un), 1)

        buf_alloc = MPSKit.default_allocator(GL_full, MPSKit.SerialScheduler())
        LJ_buf, RJ_buf = MPSKit.with_prepare_chunk_min_bytes(0) do
            (
                prepare_operator_left(Val(1), GL_full, W_j1, DefaultBackend(), buf_alloc),
                prepare_operator_right(Val(2), GR_full, W_j2, DefaultBackend(), buf_alloc),
            )
        end
        @test norm(LJ_buf - LJ_un) <= 8 * eps(real(T)) * max(norm(LJ_un), 1)
        @test norm(RJ_buf - RJ_un) <= 8 * eps(real(T)) * max(norm(RJ_un), 1)

        # Mixed eltype (`ComplexF64` env with `Float64` JordanMPOTensor and vice versa)
        if T == Float64
            GL_c = complex(GL_full)
            GR_c = complex(GR_full)
            L_mix1, R_mix1 = MPSKit.with_prepare_chunk_min_bytes(0) do
                (
                    prepare_operator_left(Val(1), GL_c, W_j1, DefaultBackend(), TensorOperations.ManualAllocator()),
                    prepare_operator_right(Val(2), GR_c, W_j2, DefaultBackend(), TensorOperations.ManualAllocator()),
                )
            end
            L_mix1_ref, R_mix1_ref = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
                (
                    prepare_operator_left(Val(1), GL_c, W_j1, DefaultBackend(), DefaultAllocator()),
                    prepare_operator_right(Val(2), GR_c, W_j2, DefaultBackend(), DefaultAllocator()),
                )
            end
            @test scalartype(L_mix1) == ComplexF64 && scalartype(R_mix1) == ComplexF64
            @test norm(L_mix1 - L_mix1_ref) <= 8 * eps(Float64) * max(norm(L_mix1_ref), 1)
            @test norm(R_mix1 - R_mix1_ref) <= 8 * eps(Float64) * max(norm(R_mix1_ref), 1)

            W_c1, W_c2 = complex(W_j1), complex(W_j2)
            L_mix2, R_mix2 = MPSKit.with_prepare_chunk_min_bytes(0) do
                (
                    prepare_operator_left(Val(1), GL_full, W_c1, DefaultBackend(), TensorOperations.ManualAllocator()),
                    prepare_operator_right(Val(2), GR_full, W_c2, DefaultBackend(), TensorOperations.ManualAllocator()),
                )
            end
            L_mix2_ref, R_mix2_ref = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
                (
                    prepare_operator_left(Val(1), GL_full, W_c1, DefaultBackend(), DefaultAllocator()),
                    prepare_operator_right(Val(2), GR_full, W_c2, DefaultBackend(), DefaultAllocator()),
                )
            end
            @test scalartype(L_mix2) == ComplexF64 && scalartype(R_mix2) == ComplexF64
            @test norm(L_mix2 - L_mix2_ref) <= 8 * eps(Float64) * max(norm(L_mix2_ref), 1)
            @test norm(R_mix2 - R_mix2_ref) <= 8 * eps(Float64) * max(norm(R_mix2_ref), 1)
        end

        # Non-Jordan SparseBlockTensorMap{AbstractTensorMap} containing BraidingTensor entries
        # (including cache reuse and adjoint=true/false) through prepare_operator_left/right
        P1_nb = U1Space(0 => 1, 1 => 1)
        P2_nb = U1Space(0 => 1, 1 => 2)
        V_nb = SumSpace(V_triv, Vc, Vc, V_triv)
        V_mps_nb = U1Space(-1 => 2, 0 => 3, 1 => 2)
        GL_nb = BlockTensorMap(randn(rng, T, V_mps_nb ⊗ V_nb' ← V_mps_nb))
        GR_nb = BlockTensorMap(randn(rng, T, V_mps_nb ⊗ V_nb ← V_mps_nb))
        O_nb = SparseBlockTensorMap{AbstractTensorMap{T, typeof(P1_nb), 2, 2}}(undef, V_nb ⊗ P1_nb ← P1_nb ⊗ V_nb)
        O_nb[1, 1, 1, 2] = TensorMap(randn(rng, T, V_triv ⊗ P1_nb ← P1_nb ⊗ Vc))
        O_nb[2, 1, 1, 2] = TensorKit.BraidingTensor{T}(P1_nb, Vc, false) # idP cache init
        O_nb[3, 1, 1, 2] = TensorKit.BraidingTensor{T}(P1_nb, Vc, false) # idP cache reuse
        O_nb[3, 1, 1, 3] = TensorKit.BraidingTensor{T}(Vc, P1_nb, true)  # adjoint=true
        O_nb[1, 1, 1, 4] = TensorMap(randn(rng, T, V_triv ⊗ P1_nb ← P1_nb ⊗ V_triv))
        @test MPSKit._prepared_braiding_cache_bytes(O_nb, T, 1) > 0
        @test MPSKit._fast_ac_prepare_upper_bytes(GL_nb, O_nb, GR_nb) >=
            _estimated_prepared_env_bytes(MPSKit.MPO_AC_Hamiltonian(GL_nb, O_nb, GR_nb, DefaultBackend(), DefaultAllocator()))
        O_nb_dense = TensorMap(O_nb)
        L_nb_ref = _pp_dense_prepare_left_ref(TensorMap(GL_nb), O_nb_dense)
        R_nb_ref = _pp_dense_prepare_right_val2_ref(TensorMap(GR_nb), O_nb_dense)
        for alloc_nb in (DefaultAllocator(), TensorOperations.ManualAllocator())
            L_nb_ch, R_nb_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
                @test MPSKit._prepare_chunk_eligible(GL_nb, O_nb, 4, 0)
                @test MPSKit._prepare_chunk_eligible(GR_nb, O_nb, 1, 0)
                (
                    prepare_operator_left(Val(1), GL_nb, O_nb, DefaultBackend(), alloc_nb),
                    prepare_operator_right(Val(2), GR_nb, O_nb, DefaultBackend(), alloc_nb),
                )
            end
            @test norm(L_nb_ch - L_nb_ref) <= 8 * eps(real(T)) * max(norm(L_nb_ref), 1)
            @test norm(R_nb_ch - R_nb_ref) <= 8 * eps(real(T)) * max(norm(R_nb_ref), 1)
        end

        # Multi-block physical space (size(O, 2) > 1): ineligible for chunking -> falls back to unchunked,
        # while `_update_idP_cache!` evicts & frees previous `idP` when key changes.
        P_nb = SumSpace(P1_nb, P2_nb)
        O_nb_ev = SparseBlockTensorMap{AbstractTensorMap{T, typeof(P1_nb), 2, 2}}(undef, V_nb ⊗ P_nb ← P_nb ⊗ V_nb)
        O_nb_ev[2, 1, 1, 2] = TensorKit.BraidingTensor{T}(P1_nb, Vc, false)
        O_nb_ev[2, 2, 2, 2] = TensorKit.BraidingTensor{T}(Vc, P2_nb, true)
        O_nb_ev[3, 1, 1, 2] = TensorKit.BraidingTensor{T}(P1_nb, Vc, false)
        @test !MPSKit._prepare_chunk_eligible(GL_nb, O_nb_ev, 4, 0)
        @test !MPSKit._prepare_chunk_eligible(GR_nb, O_nb_ev, 1, 0)
        O_nb_ev_dense = TensorMap(O_nb_ev)
        L_ev_ch = prepare_operator_left(Val(1), GL_nb, O_nb_ev, DefaultBackend(), TensorOperations.ManualAllocator())
        R_ev_ch = prepare_operator_right(Val(2), GR_nb, O_nb_ev, DefaultBackend(), TensorOperations.ManualAllocator())
        L_ev_ref = _pp_dense_prepare_left_ref(TensorMap(GL_nb), O_nb_ev_dense)
        R_ev_ref = _pp_dense_prepare_right_val2_ref(TensorMap(GR_nb), O_nb_ev_dense)
        @test norm(L_ev_ch - L_ev_ref) <= 8 * eps(real(T)) * max(norm(L_ev_ref), 1)
        @test norm(R_ev_ch - R_ev_ref) <= 8 * eps(real(T)) * max(norm(R_ev_ref), 1)
        let ca = _PPCountingAllocator()
            TT_id_ev = TensorKit.tensormaptype(typeof(P1_nb), 1, 1, Vector{T})
            V_id1 = P1_nb ← P1_nb
            V_id2 = P2_nb ← P2_nb
            id1 = MPSKit._alloc_idP(V_id1, TT_id_ev, ca)
            c_ev = MPSKit._SingleTensorCache(V_id1, id1)
            @test (@inferred MPSKit._update_idP_cache!(c_ev, V_id1, TT_id_ev, ca)) === id1
            id2 = @inferred MPSKit._update_idP_cache!(c_ev, V_id2, TT_id_ev, ca)
            @test id2 !== id1 && c_ev.key == V_id2 && c_ev.has
            @test ca.nalloc == 2 && ca.max_live == 1 && length(ca.live) == 1
            MPSKit._free_single_cache!(c_ev, ca)
            @test !c_ev.has && isempty(ca.live) && ca.bad_free == 0
            # Injected throw on the eviction re-alloc: old entry already freed, cache left empty.
            ca_f = _PPCountingAllocator(2)
            c_f = MPSKit._SingleTensorCache(V_id1, MPSKit._alloc_idP(V_id1, TT_id_ev, ca_f))
            @test_throws _PPInjectedFault MPSKit._update_idP_cache!(c_f, V_id2, TT_id_ev, ca_f)
            @test !c_f.has && isempty(ca_f.live) && ca_f.bad_free == 0 && ca_f.max_live == 1
        end

        # Non-Bosonic (FermionParity) 4-leg BraidingTensor chunk materialization:
        # exercises _prepare_*_chunk_braiding_mat_loop!, cache reuse, eviction on adjoint change
        Pf1 = Vect[FermionParity](0 => 1, 1 => 1)
        Vf_triv = Vect[FermionParity](0 => 1)
        Vf_c = Vect[FermionParity](0 => 1, 1 => 1)
        Vf_sum = SumSpace(Vf_triv, Vf_c, Vf_c, Vf_c, Vf_triv)
        V_mps_f = Vect[FermionParity](0 => 2, 1 => 2)
        GL_f = BlockTensorMap(randn(rng, T, V_mps_f ⊗ Vf_sum' ← V_mps_f))
        GR_f = BlockTensorMap(randn(rng, T, V_mps_f ⊗ Vf_sum ← V_mps_f))
        O_f = SparseBlockTensorMap{AbstractTensorMap{T, typeof(Pf1), 2, 2}}(undef, Vf_sum ⊗ Pf1 ← Pf1 ⊗ Vf_sum)
        O_f[1, 1, 1, 2] = TensorMap(randn(rng, T, Vf_triv ⊗ Pf1 ← Pf1 ⊗ Vf_c))
        O_f[2, 1, 1, 2] = TensorKit.BraidingTensor{T}(Pf1, Vf_c, false) # cache init
        O_f[3, 1, 1, 2] = TensorKit.BraidingTensor{T}(Pf1, Vf_c, false) # cache reuse
        O_f[4, 1, 1, 2] = TensorKit.BraidingTensor{T}(Vf_c, Pf1, true)  # adjoint change -> eviction
        O_f[2, 1, 1, 3] = TensorKit.BraidingTensor{T}(Pf1, Vf_c, false)
        O_f[2, 1, 1, 4] = TensorKit.BraidingTensor{T}(Vf_c, Pf1, true)
        O_f[3, 1, 1, 5] = TensorMap(randn(rng, T, Vf_c ⊗ Pf1 ← Pf1 ⊗ Vf_triv))
        @test MPSKit._prepared_braiding_cache_bytes(O_f, T, 1) > 0
        O_f_dense = TensorMap(O_f)
        L_f_ref = _pp_dense_prepare_left_ref(TensorMap(GL_f), O_f_dense)
        R_f_ref = _pp_dense_prepare_right_val2_ref(TensorMap(GR_f), O_f_dense)
        L_f_ch = MPSKit._prepare_env_chunked(Val(:left), GL_f, O_f, DefaultBackend(), TensorOperations.ManualAllocator())
        R_f_ch = MPSKit._prepare_env_chunked(Val(:right), GR_f, O_f, DefaultBackend(), TensorOperations.ManualAllocator())
        @test norm(L_f_ch - L_f_ref) <= 8 * eps(real(T)) * max(norm(L_f_ref), 1)
        @test norm(R_f_ch - R_f_ref) <= 8 * eps(real(T)) * max(norm(R_f_ref), 1)

        # Counting / fault-injecting allocator through the chunked idP (O_nb) and 4-leg O_mat
        # (O_f) paths: no leaked or foreign-freed temporaries after completion or any injected throw.
        for (G_c, O_c, sd) in (
                (GL_nb, O_nb, Val(:left)), (GR_nb, O_nb, Val(:right)),
                (GL_f, O_f, Val(:left)), (GR_f, O_f, Val(:right)),
            )
            ca = _PPCountingAllocator()
            MPSKit._prepare_env_chunked(sd, G_c, O_c, DefaultBackend(), ca)
            @test isempty(ca.live) && ca.bad_free == 0 && ca.nowned > 0
            leak_free = map(1:ca.nowned) do k
                ca_k = _PPCountingAllocator(k)
                threw = try
                    MPSKit._prepare_env_chunked(sd, G_c, O_c, DefaultBackend(), ca_k)
                    false
                catch e
                    e isa _PPInjectedFault
                end
                threw && isempty(ca_k.live) && ca_k.bad_free == 0
            end
            @test findall(!, leak_free) == Int[]
        end

        # Deterministic chunk order: braiding-first (`GL_O_in === nothing`) vs dense-first.
        let bk = DefaultBackend(), ca = _PPCountingAllocator()
            kd, kb1, kb2 = CartesianIndex(1, 1, 1, 2), CartesianIndex(2, 1, 1, 2), CartesianIndex(3, 1, 1, 2)
            for (G_c, O_c) in ((GL_nb, O_nb), (GL_f, O_f))
                L_bf = MPSKit._prepare_left_chunk(G_c, O_c, [kb1, kb2, kd], T, bk, ca)
                L_df = MPSKit._prepare_left_chunk(G_c, O_c, [kd, kb1, kb2], T, bk, ca)
                @test norm(L_bf - L_df) <= 8 * eps(real(T)) * max(norm(L_df), 1)
            end
            kr_b, kr_d = CartesianIndex(3, 1, 1, 2), CartesianIndex(3, 1, 1, 5)
            R_bf = MPSKit._prepare_right_chunk(GR_f, O_f, [kr_b, kr_d], T, bk, ca)
            R_df = MPSKit._prepare_right_chunk(GR_f, O_f, [kr_d, kr_b], T, bk, ca)
            @test norm(R_bf - R_df) <= 8 * eps(real(T)) * max(norm(R_df), 1)
            # Type-stable 4-leg loop barrier, with eviction on the adjoint change at (4, 1, 1, 2).
            GLi0 = MPSKit._env_block_or_nothing(GL_f, CartesianIndex(1, 2, 1))
            O0, c0 = MPSKit._jordan_entry(O_f, kb1)
            O4, _ = MPSKit._jordan_entry(O_f, CartesianIndex(4, 1, 1, 2))
            TT4 = TensorKit.tensormaptype(spacetype(GLi0), 2, 2, TensorKit.similarstoragetype(storagetype(GLi0), T))
            c_m = MPSKit._SingleTensorCache((space(O0), O0.adjoint), MPSKit._alloc_braiding_mat(O0, TT4, ca))
            GL_O = MPSKit._alloc_contract_left(GLi0, c_m.val, c0, T, bk, ca)
            keys_m = [kb2, CartesianIndex(4, 1, 1, 2), kd]
            @test (@inferred MPSKit._prepare_left_chunk_braiding_mat_loop!(GL_O, GL_f, O_f, keys_m, 1, c_m, TT4, bk, ca)) === GL_O
            @test c_m.has && c_m.key == (space(O4), true)
            MPSKit._free_single_cache!(c_m, ca)
            MPSKit._free_prepare_tmp!(GL_O, ca)
            @test isempty(ca.live) && ca.bad_free == 0
        end

        # Braiding-cache estimator edge cases: align 1/512, scalar types, empty / braiding-free maps.
        for O_e in (W_j1, O_nb, O_f)
            d_p = Float64(dim(codomain(O_e)[2])) * Float64(dim(domain(O_e)[1]))
            D_in, D_out = Float64(dim(codomain(O_e)[1])), Float64(dim(domain(O_e)[2]))
            b1 = MPSKit._prepared_braiding_cache_bytes(O_e, T, 1)
            for al in (1, 512)
                b = @inferred MPSKit._prepared_braiding_cache_bytes(O_e, T, al)
                f = @inferred MPSKit._fast_braiding_cache_upper_bytes(O_e, d_p, D_in, D_out, Float64(sizeof(T)), al)
                @test b == MPSKit._align_up_bytes(b1, al)
                @test f >= b > 0
            end
            b64 = MPSKit._prepared_braiding_cache_bytes(O_e, Float64, 1)
            @test 2 * MPSKit._prepared_braiding_cache_bytes(O_e, Float32, 1) == b64
            @test MPSKit._prepared_braiding_cache_bytes(O_e, ComplexF64, 1) == 2 * b64
        end
        W_e = MPSKit.JordanMPOTensor{T}(undef, V_sum ⊗ P ← P ⊗ V_sum)
        W_e[1, 1, 1, 2] = 0.02 * randn(rng, T, V_triv ⊗ P ← P ⊗ Vc)
        empty!(W_e.scalars) # drop the constructor's corner identities
        @test isempty(W_e.scalars) && MPSKit._prepared_braiding_cache_bytes(W_e, T, 512) == 0
        O_nobr = SparseBlockTensorMap{AbstractTensorMap{T, typeof(P1_nb), 2, 2}}(undef, V_nb ⊗ P1_nb ← P1_nb ⊗ V_nb)
        O_nobr[1, 1, 1, 2] = TensorMap(randn(rng, T, V_triv ⊗ P1_nb ← P1_nb ⊗ Vc))
        @test MPSKit._may_contain_braiding(O_nobr) && MPSKit._prepared_braiding_cache_bytes(O_nobr, T, 512) == 0
        for (G_l, O_c, G_r) in ((GL_f, O_f, GR_f), (GL_nb, O_nb, GR_nb), (complex(GL_nb), O_nb, GR_nb))
            @test MPSKit._fast_ac_prepare_upper_bytes(G_l, O_c, G_r) >=
                _estimated_prepared_env_bytes(MPSKit.MPO_AC_Hamiltonian(G_l, O_c, G_r, DefaultBackend(), DefaultAllocator()))
            @test MPSKit._fast_ac2_prepare_upper_bytes(G_l, O_c, O_c, G_r) >=
                _estimated_prepared_env_bytes(MPSKit.MPO_AC2_Hamiltonian(G_l, O_c, O_c, G_r, DefaultBackend(), DefaultAllocator()))
        end

        # Real multi-block bosonic U1 FiniteMPOHamiltonian driving the production AC/AC2
        # chunked prepare path: `W.A` is a `SparseBlockTensorMap{<:TensorMap}` (identities
        # already materialized by `getproperty(:A)`), so the `TensorMap` branch runs.
        h_nn = TestSetup.S_plus_S_min(T, U1Irrep; spin = 1) + TestSetup.S_min_S_plus(T, U1Irrep; spin = 1)
        P_spin = space(h_nn, 1)
        L_real = 6
        H_real = FiniteMPOHamiltonian(
            fill(P_spin, L_real),
            ((i, i + 1) => h_nn for i in 1:(L_real - 1))...,
            (1, 4) => h_nn, (2, 5) => h_nn, (3, 6) => h_nn,
            (1, 5) => h_nn, (2, 6) => h_nn,
        )
        ψ_real = FiniteMPS(randn, T, L_real, P_spin, V)
        W3 = H_real[3]
        @test W3.A isa SparseBlockTensorMap
        @test all(v -> !(v isa TensorKit.BraidingTensor), BlockTensorKit.nonzero_values(W3.A))
        @test size(W3.A, 4) > 1
        envs_real_raw = environments(ψ_real, H_real, ψ_real)
        GL2 = MPSKit.leftenv(envs_real_raw, 2, ψ_real)
        GL3 = MPSKit.leftenv(envs_real_raw, 3, ψ_real)
        GR3 = MPSKit.rightenv(envs_real_raw, 3, ψ_real)
        MPSKit.with_prepare_chunk_min_bytes(0) do
            @test MPSKit._prepare_chunk_eligible(GL2[2:(end - 1)], H_real[2].A, 4, 0)
            @test MPSKit._prepare_chunk_eligible(GL3[2:(end - 1)], W3.A, 4, 0)
            @test MPSKit._prepare_chunk_eligible(GR3[2:(end - 1)], W3.A, 1, 0)
        end

        envs_real_ch = environments(ψ_real, H_real, ψ_real)
        envs_real_un = environments(ψ_real, H_real, ψ_real)
        Hac_real_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
            AC_hamiltonian(3, ψ_real, H_real, ψ_real, envs_real_ch; prepare = :always)
        end
        Hac_real_un = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
            AC_hamiltonian(3, ψ_real, H_real, ψ_real, envs_real_un; prepare = :always)
        end
        Hac_real_ref = AC_hamiltonian(3, ψ_real, H_real, ψ_real, envs_real_raw; prepare = :never)
        @test Hac_real_ch.A isa MPSKit.PrecomputedDerivative
        @test Hac_real_un.A isa MPSKit.PrecomputedDerivative
        y_ch = Hac_real_ch(ψ_real.AC[3])
        y_un = Hac_real_un(ψ_real.AC[3])
        y_ref = Hac_real_ref(ψ_real.AC[3])
        tol_real = 8 * eps(real(T)) * max(norm(y_ref), 1)
        @test norm(y_ch - y_un) <= tol_real
        @test norm(y_ch - y_ref) <= tol_real

        Hac2_real_ch = MPSKit.with_prepare_chunk_min_bytes(0) do
            AC2_hamiltonian(2, ψ_real, H_real, ψ_real, envs_real_ch; prepare = :always)
        end
        Hac2_real_un = MPSKit.with_prepare_chunk_min_bytes(typemax(Int)) do
            AC2_hamiltonian(2, ψ_real, H_real, ψ_real, envs_real_un; prepare = :always)
        end
        Hac2_real_ref = AC2_hamiltonian(2, ψ_real, H_real, ψ_real, envs_real_raw; prepare = :never)
        @test Hac2_real_ch.AA isa MPSKit.PrecomputedDerivative
        @test Hac2_real_un.AA isa MPSKit.PrecomputedDerivative
        ac2_real = MPSKit._transpose_front(ψ_real.AC[2]) * MPSKit._transpose_tail(ψ_real.AR[3])
        y2_ch = Hac2_real_ch(ac2_real)
        y2_un = Hac2_real_un(ac2_real)
        y2_ref = Hac2_real_ref(ac2_real)
        tol2_real = 8 * eps(real(T)) * max(norm(y2_ref), 1)
        @test norm(y2_ch - y2_un) <= tol2_real
        @test norm(y2_ch - y2_ref) <= tol2_real
    end
end

@testset "Single-block fast path & Rank-6 prepare_operator_right" begin
    rng = Random.MersenneTwister(1234)
    P = U1Space(0 => 1, 1 => 1)
    V = U1Space(-1 => 4, 0 => 6, 1 => 4)
    V_mid = U1Space(-1 => 2, 0 => 4, 1 => 2)
    V_triv = U1Space(0 => 1)
    V_sum = SumSpace(V_triv, V_mid, V_triv)

    Ws = map(1:2) do _
        W = MPSKit.JordanMPOTensor{ComplexF64}(undef, V_sum ⊗ P ← P ⊗ V_sum)
        h_loc = randn(rng, ComplexF64, P ← P)
        W[1, 1, 1, 3] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        W[1, 1, 1, 2] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ V_mid)
        W[2, 1, 1, 3] = 0.02 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_triv)
        W[2, 1, 1, 2] = 0.01 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_mid)
        W
    end
    H = InfiniteMPOHamiltonian(Ws)
    ψ = InfiniteMPS((t, s) -> randn(rng, t, s), ComplexF64, fill(P, 2), fill(V, 2))
    envs = environments(ψ, H, ψ; krylovdim = 8)

    # Rank-6: prepare_operator_right(::Val{1}, GR_single_block, ...) reuses underlying block without copying
    GR_bulk = envs.GRs[1][2:(end - 1)]
    @test GR_bulk isa AbstractBlockTensorMap
    @test length(GR_bulk) == 1
    R_prep = prepare_operator_right(Val(1), GR_bulk, H[1].A, DefaultBackend(), DefaultAllocator())
    @test R_prep isa TensorMap
    @test R_prep === only(GR_bulk)
    @test R_prep == TensorMap(GR_bulk)

    # Parity of AC_hamiltonian and AC2_hamiltonian prepared vs unprepared
    Hac_p = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    Hac_u = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = false)
    y_p = Hac_p(ψ.AC[1])
    y_u = Hac_u(ψ.AC[1])
    @test norm(y_p - y_u) / norm(y_u) < 1e-12

    AC2 = MPSKit._transpose_front(ψ.AC[1]) * MPSKit._transpose_tail(ψ.AR[2])
    Hac2_p = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    Hac2_u = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = false)
    y2_p = Hac2_p(AC2)
    y2_u = Hac2_u(AC2)
    @test norm(y2_p - y2_u) / norm(y2_u) < 1e-12

    # Multi-block SumSpace [1, D1, D2, 1] parity (tests multi-block free-as-you-go path)
    V_sum2 = SumSpace(V_triv, V_mid, V_mid, V_triv)
    Ws2 = map(1:2) do _
        W = MPSKit.JordanMPOTensor{ComplexF64}(undef, V_sum2 ⊗ P ← P ⊗ V_sum2)
        h_loc = randn(rng, ComplexF64, P ← P)
        W[1, 1, 1, 4] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        for b in 2:3
            W[1, 1, 1, b] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ V_mid)
            W[b, 1, 1, 4] = 0.02 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_triv)
            for b2 in 2:3
                W[b, 1, 1, b2] = 0.01 * randn(rng, ComplexF64, V_mid ⊗ P ← P ⊗ V_mid)
            end
        end
        W
    end
    H2 = InfiniteMPOHamiltonian(Ws2)
    envs2 = environments(ψ, H2, ψ; krylovdim = 8)
    @test norm(AC_hamiltonian(1, ψ, H2, ψ, envs2; prepare = true)(ψ.AC[1]) -
               AC_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(ψ.AC[1])) /
          norm(AC_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(ψ.AC[1])) < 1e-12
    @test norm(AC2_hamiltonian(1, ψ, H2, ψ, envs2; prepare = true)(AC2) -
               AC2_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(AC2)) /
          norm(AC2_hamiltonian(1, ψ, H2, ψ, envs2; prepare = false)(AC2)) < 1e-12
end

@testset "Device VRAM prepare policy env parsing & CPU invariance" begin
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => nothing) do
        @test _prepare_vram_fraction() == 0.25
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "0.0") do
        @test _prepare_vram_fraction() == 0.0
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "Inf") do
        @test isinf(_prepare_vram_fraction())
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "-0.1") do
        @test_throws ArgumentError _prepare_vram_fraction()
    end
    withenv_config("MPSKIT_PREPARE_VRAM_FRACTION" => "notanumber") do
        @test_throws ArgumentError _prepare_vram_fraction()
    end
end

@testset "No method ambiguities in _free_prepared! and _may_alias_conservative" begin
    ambs = Test.detect_ambiguities(MPSKit)
    relevant = filter(ambs) do (m1, m2)
        m1.name in (:_free_prepared!, :_may_alias_conservative) ||
            m2.name in (:_free_prepared!, :_may_alias_conservative)
    end
    @test isempty(relevant)
end

_fast_tests || @testset "Transient peak estimator, unknown-memory fail-closed, perms skip & OOM fallback" begin
    rng = Random.MersenneTwister(99)
    P = U1Space(0 => 1, 1 => 1)
    V = U1Space(-2 => 2, -1 => 4, 0 => 12, 1 => 8, 2 => 2)
    V_triv = U1Space(0 => 1)
    # Skewed D_in != D_out (D1=6, D2=12)
    V_sum1 = SumSpace(V_triv, U1Space(-1 => 1, 0 => 3, 1 => 2), V_triv)
    V_sum2 = SumSpace(V_triv, U1Space(-1 => 2, 0 => 6, 1 => 4), V_triv)
    Ws = map(1:2) do i
        Vl = i == 1 ? V_sum1 : V_sum2
        Vr = i == 1 ? V_sum2 : V_sum1
        W = MPSKit.JordanMPOTensor{ComplexF64}(undef, Vl ⊗ P ← P ⊗ Vr)
        h_loc = randn(rng, ComplexF64, P ← P)
        W[1, 1, 1, 3] = MPSKit.add_util_leg(0.05 * (h_loc + h_loc'))
        W[1, 1, 1, 2] = 0.02 * randn(rng, ComplexF64, V_triv ⊗ P ← P ⊗ Vr[2])
        W[2, 1, 1, 3] = 0.02 * randn(rng, ComplexF64, Vl[2] ⊗ P ← P ⊗ V_triv)
        W[2, 1, 1, 2] = 0.01 * randn(rng, ComplexF64, Vl[2] ⊗ P ← P ⊗ Vr[2])
        W
    end
    H = InfiniteMPOHamiltonian(Ws)
    ψ = InfiniteMPS((t, s) -> randn(rng, t, s), ComplexF64, fill(P, 2), fill(V, 2))
    envs = environments(ψ, H, ψ; krylovdim = 8)

    # 1. Exact target byte size & transient peak estimate
    Hac_u = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :never)
    Hac_p = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :always)
    Hac2_u = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :never)
    Hac2_p = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :always)
    Hc_u = C_hamiltonian(1, ψ, H, ψ, envs; prepare = :never)

    L_ac_bytes = length(Hac_p.A.leftenv.data) * sizeof(ComplexF64)
    L_ac2_bytes = length(Hac2_p.AA.leftenv.data) * sizeof(ComplexF64)
    R_ac2_bytes = length(Hac2_p.AA.rightenv.data) * sizeof(ComplexF64)
    @test MPSKit._estimated_prepared_left_bytes(Hac_u.A.leftenv, only(Hac_u.A.operators)) == L_ac_bytes
    @test MPSKit._estimated_prepared_left_bytes(Hac2_u.AA.leftenv, Hac2_u.AA.operators[1]) == L_ac2_bytes
    @test MPSKit._estimated_prepared_right_bytes(Hac2_u.AA.rightenv, Hac2_u.AA.operators[2]) == R_ac2_bytes

    est_ac = _estimated_prepared_env_bytes(Hac_u.A)
    est_ac2 = _estimated_prepared_env_bytes(Hac2_u.AA)
    est_c = _estimated_prepared_env_bytes(Hc_u)
    @test est_ac >= 2 * L_ac_bytes
    @test est_ac2 >= max(2 * L_ac2_bytes, L_ac2_bytes + 2 * R_ac2_bytes)
    @test est_c > 0
    # Jordan estimator includes _C_perm / _CA_perm / _AB_perm
    @test _estimated_prepared_env_bytes(Hac_u) >= est_ac
    @test _estimated_prepared_env_bytes(Hac2_u) >= est_ac2
    # Fast overflow-free upper bounds dominate exact estimates
    @test MPSKit._fast_ac_prepare_upper_bytes(leftenv(envs, 1, ψ), H[1], rightenv(envs, 1, ψ)) >=
        _estimated_prepared_env_bytes(Hac_u)
    @test MPSKit._fast_ac2_prepare_upper_bytes(leftenv(envs, 1, ψ), H[1], H[2], rightenv(envs, 2, ψ)) >=
        _estimated_prepared_env_bytes(Hac2_u)
    @test MPSKit._fast_c_prepare_upper_bytes(leftenv(envs, 2, ψ), rightenv(envs, 1, ψ)) >= est_c
    if !ismissing(Hac_u.C)
        @test _estimated_prepared_env_bytes(Hac_u) == est_ac + MPSKit._tensor_storage_bytes(Hac_u.C)
    end
    if !ismissing(Hac2_u.CA) && !ismissing(Hac2_u.AB)
        @test _estimated_prepared_env_bytes(Hac2_u) ==
            est_ac2 + MPSKit._tensor_storage_bytes(Hac2_u.CA) + MPSKit._tensor_storage_bytes(Hac2_u.AB)
    end

    # 2. Unknown free-memory query fails closed for large estimates, allows tiny estimates
    lim = MPSKit._UNKNOWN_MEM_PREPARE_LIMIT_BYTES
    @test MPSKit._should_prepare_with_free(1024, 0.25, nothing) === true
    @test MPSKit._should_prepare_with_free(lim, 0.25, nothing) === true
    @test MPSKit._should_prepare_with_free(lim + 1, 0.25, nothing) === false
    @test MPSKit._should_prepare_with_free(lim + 1, Inf, nothing) === true
    @test MPSKit._should_prepare_with_free(0, 0.0, nothing) === false

    # 3. Budget skip also skips _C_perm / _CA_perm / _AB_perm
    withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "0") do
        Hac_s = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto)
        Hac2_s = AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto)
        @test !(Hac_s.A isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac_s._C_perm)
        @test !(Hac2_s.AA isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac2_s._CA_perm) && ismissing(Hac2_s._AB_perm)
        @test norm(Hac_s(ψ.AC[1]) - Hac_p(ψ.AC[1])) / norm(Hac_p(ψ.AC[1])) < 1e-12
        ac2 = MPSKit._transpose_front(ψ.AC[1]) * MPSKit._transpose_tail(ψ.AR[2])
        @test norm(Hac2_s(ac2) - Hac2_p(ac2)) / norm(Hac2_p(ac2)) < 1e-12
    end

    # 4. Forced OOM fallback via _PREPARE_OOM_HOOK (logs once per op_tag, returns valid unprepared op)
    MPSKit._reset_decision_log!()
    calls = Ref(0)
    old_hook = MPSKit._PREPARE_OOM_HOOK[]
    try
        MPSKit._PREPARE_OOM_HOOK[] = tag -> begin
            calls[] += 1
            throw(OutOfMemoryError())
        end
        logs, (Hac_fb1, Hac_fb2, Hac2_fb, Hc_fb) = MPSKit.Defaults._with_test_hooks() do
            Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
                (
                    AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                    AC_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                    AC2_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                    C_hamiltonian(1, ψ, H, ψ, envs; prepare = :auto),
                )
            end
        end
        @test calls[] == 4
        @test !(Hac_fb1.A isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac_fb1._C_perm)
        @test !(Hac2_fb.AA isa MPSKit.PrecomputedDerivative)
        @test ismissing(Hac2_fb._CA_perm) && ismissing(Hac2_fb._AB_perm)
        @test !(Hc_fb isa MPSKit.PrecomputedDerivative)
        @test norm(Hac_fb1(ψ.AC[1]) - Hac_p(ψ.AC[1])) / norm(Hac_p(ψ.AC[1])) < 1e-12
        # Logged once per (op_tag, is_dev): 3 distinct tags (:jordan_ac, :jordan_ac2, :jordan_c)
        oom_warns = filter(r -> occursin("Operator preparation hit OOM", r.message), logs)
        @test length(oom_warns) == 3
    finally
        MPSKit._PREPARE_OOM_HOOK[] = old_hook
        MPSKit._reset_decision_log!()
    end

    # 5. _free_prepared! on JordanMPO_AC2_Hamiltonian is a safe no-op on CPU
    @test MPSKit._free_prepared!(Hac2_p, true, envs.GLs, envs.GRs) === nothing
    @test MPSKit._free_prepared!(Hac2_p, envs.GLs, envs.GRs) === nothing

    # 6. Non-integer quantum dimensions (FibonacciAnyon) must not throw InexactError in estimator/gate
    Pfib = Vect[FibonacciAnyon](:I => 1, :τ => 1)
    Vfib = Vect[FibonacciAnyon](:I => 2, :τ => 2)
    h_fib = randn(rng, ComplexF64, Pfib ⊗ Pfib ← Pfib ⊗ Pfib)
    h_fib = h_fib + h_fib'
    H_fib_ham = FiniteMPOHamiltonian(fill(Pfib, 4), [(i, i + 1) => h_fib for i in 1:3])
    ψ_fib = FiniteMPS(randn, ComplexF64, 4, Pfib, Vfib)
    envs_fib = environments(ψ_fib, H_fib_ham, ψ_fib)
    # Dense FiniteMPO with FibonacciAnyon (exercises MPO_AC/AC2/C directly)
    Vm_fib = Vect[FibonacciAnyon](:I => 1, :τ => 2)
    Vt_fib = oneunit(Pfib)
    W_fib_mpo = [
        randn(rng, ComplexF64, Vt_fib ⊗ Pfib ← Pfib ⊗ Vm_fib),
        randn(rng, ComplexF64, Vm_fib ⊗ Pfib ← Pfib ⊗ Vm_fib),
        randn(rng, ComplexF64, Vm_fib ⊗ Pfib ← Pfib ⊗ Vm_fib),
        randn(rng, ComplexF64, Vm_fib ⊗ Pfib ← Pfib ⊗ Vt_fib),
    ]
    O_fib = FiniteMPO(W_fib_mpo)
    envs_ofib = environments(ψ_fib, O_fib, ψ_fib)
    Hac_fib_u = AC_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :never)
    Hac2_fib_u = AC2_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :never)
    Hc_fib_u = C_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :never)
    @test _estimated_prepared_env_bytes(Hac_fib_u) > 0
    @test _estimated_prepared_env_bytes(Hac2_fib_u) > 0
    @test _estimated_prepared_env_bytes(Hc_fib_u) > 0
    # Tiny positive RAM fraction forces the exact estimator path (bypasses frac==0 and fast upper bound)
    withenv_config("MPSKIT_PREPARE_RAM_FRACTION" => "1e-18") do
        @test !(AC_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :auto) isa MPSKit.PrecomputedDerivative)
        @test !(AC2_hamiltonian(2, ψ_fib, O_fib, ψ_fib, envs_ofib; prepare = :auto) isa MPSKit.PrecomputedDerivative)
        @test AC_hamiltonian(2, ψ_fib, H_fib_ham, ψ_fib, envs_fib; prepare = :auto) !== nothing
        @test AC2_hamiltonian(2, ψ_fib, H_fib_ham, ψ_fib, envs_fib; prepare = :auto) !== nothing
    end

    # 7. Non-Jordan shape (multi-block SumSpace on legs 1 & 3, and multi-block FiniteMPO operators):
    # pairwise-distinct SumSpace lengths (including a non-SumSpace leg and distinct contracted vs
    # uncontracted legs), fast >= detailed >= CPU exact transient bytes, and shared padding helper.
    P_nj = U1Space(0 => 1)
    Vb1 = U1Space(0 => 1, 1 => 1)
    Vb2 = U1Space(0 => 1)
    mk_sum(n) = SumSpace(ntuple(i -> isodd(i) ? Vb1 : Vb2, n)...)
    # Left legs: l1=2, l2=3 (contracted), l3=4, p1_in=1 (non-SumSpace), p1_out=5, o1=7
    V_l1 = mk_sum(2)
    V_l2 = mk_sum(3)
    V_l3 = mk_sum(4)
    V_p1_in = P_nj
    V_p1_out = SumSpace(ntuple(_ -> P_nj, 5)...)
    V_o1 = mk_sum(7)
    # Right legs: r1=2, rc=5 (contracted), r3=4, o1=7, p2_in=1 (non-SumSpace), p2_out=3
    V_r1 = mk_sum(2)
    V_rc = mk_sum(5)
    V_r3 = mk_sum(4)
    V_p2_in = P_nj
    V_p2_out = SumSpace(ntuple(_ -> P_nj, 3)...)

    GL_nj = BlockTensorMap(randn(rng, ComplexF64, V_l1 ⊗ V_l2' ← V_l3))
    O1_nj = BlockTensorMap(randn(rng, ComplexF64, V_l2 ⊗ V_p1_in ← V_p1_out ⊗ V_o1))
    GR_ac_nj = BlockTensorMap(randn(rng, ComplexF64, V_r1 ⊗ V_o1 ← V_r3))
    GR_nj = BlockTensorMap(randn(rng, ComplexF64, V_r1 ⊗ V_rc ← V_r3))
    O2_nj = BlockTensorMap(randn(rng, ComplexF64, V_o1 ⊗ V_p2_in ← V_p2_out ⊗ V_rc))

    # CPU alignment = 1 stays exact: zero alignment padding and exact leg block counts
    @test MPSKit._prepare_align_pad_components(Val(:left), GL_nj, O1_nj, 1) == (0.0, 0.0)
    @test MPSKit._prepare_align_pad_components(Val(:right), GR_nj, O2_nj, 1) == (0.0, 0.0)
    @test MPSKit._prepared_output_align_pad(Val(:left), GL_nj, O1_nj, 1) == 0
    @test MPSKit._prepared_output_align_pad(Val(:right), GR_nj, O2_nj, 1) == 0
    @test MPSKit._output_block_count(Val(:left), GL_nj, O1_nj) == Int128(2 * 4 * 1 * 5 * 7)
    @test MPSKit._output_block_count(Val(:right), GR_nj, O2_nj) == Int128(2 * 4 * 7 * 1 * 3)

    Hac_nj = MPSKit.MPO_AC_Hamiltonian(GL_nj, O1_nj, GR_ac_nj, DefaultBackend(), DefaultAllocator())
    Hac2_nj = MPSKit.MPO_AC2_Hamiltonian(GL_nj, O1_nj, O2_nj, GR_nj, DefaultBackend(), DefaultAllocator())
    L_nj = prepare_operator_left(Val(1), GL_nj, O1_nj, DefaultBackend(), DefaultAllocator())
    R2_nj = prepare_operator_right(Val(2), GR_nj, O2_nj, DefaultBackend(), DefaultAllocator())
    L_nj_bytes = length(L_nj.data) * sizeof(ComplexF64)
    R2_nj_bytes = length(R2_nj.data) * sizeof(ComplexF64)
    @test MPSKit._estimated_prepared_left_bytes(GL_nj, O1_nj) == L_nj_bytes
    @test MPSKit._estimated_prepared_right_bytes(GR_nj, O2_nj) == R2_nj_bytes

    est_nj_ac = _estimated_prepared_env_bytes(Hac_nj)
    est_nj_ac2 = _estimated_prepared_env_bytes(Hac2_nj)
    fast_nj_ac = MPSKit._fast_ac_prepare_upper_bytes(GL_nj, O1_nj, GR_ac_nj)
    fast_nj_ac2 = MPSKit._fast_ac2_prepare_upper_bytes(GL_nj, O1_nj, O2_nj, GR_nj)
    R_copy_nj = MPSKit._needs_dense_copy(GR_ac_nj) ? MPSKit._dense_tensor_bytes(GR_ac_nj) : 0
    cpu_transient_min_ac = max(
        2 * L_nj_bytes + MPSKit._tensor_storage_bytes(GL_nj) + MPSKit._tensor_storage_bytes(O1_nj),
        L_nj_bytes + R_copy_nj,
    )
    cpu_transient_min_ac2 = max(
        2 * L_nj_bytes + MPSKit._tensor_storage_bytes(GL_nj) + MPSKit._tensor_storage_bytes(O1_nj),
        L_nj_bytes + 2 * R2_nj_bytes + MPSKit._tensor_storage_bytes(GR_nj) + MPSKit._tensor_storage_bytes(O2_nj),
    )
    @test est_nj_ac == cpu_transient_min_ac
    @test est_nj_ac2 == cpu_transient_min_ac2
    @test fast_nj_ac >= est_nj_ac >= cpu_transient_min_ac
    @test fast_nj_ac2 >= est_nj_ac2 >= cpu_transient_min_ac2
    cpu_alloc_left = @allocated prepare_operator_left(Val(1), GL_nj, O1_nj, DefaultBackend(), DefaultAllocator())
    @test cpu_alloc_left >= L_nj_bytes

    # Shared helper with device alignment = 512 across Val(:left)/Val(:right), BlockTensorMap,
    # TensorMap, mixed TensorMap+BlockTensorMap, SparseBlockTensorMap, and typemax clamp.
    align = MPSKit._GPU_ALLOC_ALIGN_BYTES
    in_pad_l, out_pad_l = MPSKit._prepare_align_pad_components(Val(:left), GL_nj, O1_nj, align)
    det_in_pad_l = (MPSKit._prepared_input_scratch_bytes(GL_nj, align) - MPSKit._tensor_storage_bytes(GL_nj)) +
        (MPSKit._prepared_input_scratch_bytes(O1_nj, align) - MPSKit._tensor_storage_bytes(O1_nj))
    @test in_pad_l >= det_in_pad_l
    @test out_pad_l == MPSKit._output_align_pad(Val(:left), GL_nj, O1_nj, align)
    @test out_pad_l == MPSKit._prepared_output_align_pad(Val(:left), GL_nj, O1_nj, align)
    @test out_pad_l == 2.0 * Float64(2 * 4 * 1 * 5 * 7) * (align - 1)

    in_pad_r, out_pad_r = MPSKit._prepare_align_pad_components(Val(:right), GR_nj, O2_nj, align)
    det_in_pad_r = (MPSKit._prepared_input_scratch_bytes(GR_nj, align) - MPSKit._tensor_storage_bytes(GR_nj)) +
        (MPSKit._prepared_input_scratch_bytes(O2_nj, align) - MPSKit._tensor_storage_bytes(O2_nj))
    @test in_pad_r >= det_in_pad_r
    @test out_pad_r == MPSKit._output_align_pad(Val(:right), GR_nj, O2_nj, align)
    @test out_pad_r == MPSKit._prepared_output_align_pad(Val(:right), GR_nj, O2_nj, align)
    @test out_pad_r == 2.0 * Float64(2 * 4 * 7 * 1 * 3) * (align - 1)

    tm_GL = TensorMap(GL_nj)
    tm_O1 = TensorMap(O1_nj)
    tm_O2 = TensorMap(O2_nj)
    @test MPSKit._prepare_align_pad_components(Val(:left), tm_GL, tm_O1, align) == (2.0 * (align - 1), 2.0 * (align - 1))
    @test MPSKit._prepare_align_pad_components(Val(:left), tm_GL, O1_nj, align) ==
        ((1 + BlockTensorKit.nonzero_length(O1_nj)) * Float64(align - 1), 2.0 * Float64(1 * 5 * 7) * (align - 1))
    @test MPSKit._prepare_align_pad_components(Val(:right), GR_nj, tm_O2, align) ==
        ((BlockTensorKit.nonzero_length(GR_nj) + 1) * Float64(align - 1), 2.0 * Float64(2 * 4) * (align - 1))

    GL_sp = SparseBlockTensorMap{eltype(GL_nj)}(undef, space(GL_nj))
    GL_sp[1, 1, 1] = GL_nj[1, 1, 1]
    O1_sp = SparseBlockTensorMap{eltype(O1_nj)}(undef, space(O1_nj))
    O1_sp[1, 1, 1, 1] = O1_nj[1, 1, 1, 1]
    O1_sp[2, 1, 2, 3] = O1_nj[2, 1, 2, 3]
    in_pad_sp, out_pad_sp = MPSKit._prepare_align_pad_components(Val(:left), GL_sp, O1_sp, align)
    @test in_pad_sp == 3.0 * (align - 1)
    @test in_pad_sp < Float64(length(GL_sp) + length(O1_sp)) * (align - 1)
    @test out_pad_sp == out_pad_l

    @test MPSKit._prepared_output_align_pad(Val(:left), GL_nj, O1_nj, typemax(Int) ÷ 2) ==
        ceil(Int, Float64(typemax(Int) ÷ 4))
end
