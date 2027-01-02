println("
-------------------------------------
|   CPU Eager-Free (M9) tests       |
-------------------------------------
")

using .TestSetup
using Test
using MPSKit
using MPSKit: _may_alias_conservative, _free_prepared!, _free_prepared_precomputed!,
    _free_gpu_if_unaliased!, _is_device_tensor, _clear_env_dev_caches!,
    with_scratch_copy, _apply_chain, TransferMatrix, DefaultAllocator,
    AC2_projection, regauge!, MemoryStorage
using TensorKit
using BlockTensorKit: BlockTensorMap, SparseBlockTensorMap, SumSpace
using KrylovKit
using LinearAlgebra

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

struct _CpuOpaqueWrapper{T}
    inner::T
end

struct _UnknownG4Env <: MPSKit.AbstractMPSEnvironments end

struct _ThrowingPreparedOp
    err::Exception
end
struct _CustomCleanupError <: Exception end
struct _DummyDeviceCleanupError <: Exception end
struct _CleanupErrorBackend <: MPSKit.AbstractDeviceBackend end
MPSKit.device_is_device_error(::_CleanupErrorBackend, ::_DummyDeviceCleanupError)::Bool = true
MPSKit._free_prepared!(op::_ThrowingPreparedOp, ::Bool, keep...) = throw(op.err)

@testset "CPU Eager Free (M9) — alias, ambiguity & multi-env VUMPS" begin
    @testset "Zero method ambiguities on eager-free helpers" begin
        ambs = Test.detect_ambiguities(MPSKit)
        ef_syms = Set([
            :_may_alias_conservative, :_free_prepared!, :_free_prepared_precomputed!,
            :_free_gpu_if_unaliased!, :_is_device_tensor, :_clear_env_dev_caches!,
            :_cleanup_prepared!,
        ])
        ef_ambs = filter(ambs) do (m1, m2)
            m1.name in ef_syms || m2.name in ef_syms
        end
        @test isempty(ef_ambs)
    end

    @testset "_may_alias_conservative semantics on CPU" begin
        a = randn(ComplexF64, ℂ^4 ← ℂ^4)
        b = randn(ComplexF64, ℂ^4 ← ℂ^4)
        @test _may_alias_conservative(a, a)
        @test !_may_alias_conservative(b, a)
        @test !_may_alias_conservative(nothing, a)
        @test !_may_alias_conservative(missing, a)
        @test !_may_alias_conservative(1.0, a)
        @test !_may_alias_conservative(:foo, a)
        @test _may_alias_conservative(adjoint(a), a)
        @test !_may_alias_conservative(adjoint(b), a)
        @test _may_alias_conservative(a, adjoint(a))
        @test _may_alias_conservative((b, a), a)
        @test !_may_alias_conservative((b, nothing), a)
        @test _may_alias_conservative([b, a], a)
        @test !_may_alias_conservative([b], a)
        @test _may_alias_conservative(a.data, a)
        @test _may_alias_conservative(view(a.data, 2:5), a)
        @test !_may_alias_conservative(b.data, a)
        @test _may_alias_conservative(_CpuOpaqueWrapper(b), a)
        @test _may_alias_conservative(a, _CpuOpaqueWrapper(b))
        @test _may_alias_conservative(KrylovKit.ConvergenceInfo(1, a, 0.0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, b, 0.0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, missing, 0.0, 1, 1), a)
        @test _may_alias_conservative(KrylovKit.ConvergenceInfo(1, [b, a], 0.0, 1, 1), a)
        @test !_may_alias_conservative(KrylovKit.ConvergenceInfo(1, [b], 0.0, 1, 1), a)

        # SparseBlockTensorMap with undef/empty blocks must never throw
        V = SumSpace(ℂ^2, ℂ^2)
        sb = SparseBlockTensorMap{TensorMap{ComplexF64, ComplexSpace, 1, 1, Vector{ComplexF64}}}(undef, V ← V)
        @test !_may_alias_conservative(sb, a)
        @test !_may_alias_conservative(a, sb)
    end

    _fast_tests || @testset "VUMPS on MultilineEnvironments (leading_boundary)" begin
        O = classical_ising()
        ψ = MultilineMPS(fill(ℂ^2, 1, 1), fill(ℂ^4, 1, 1))
        ψ_out, envs, _ = leading_boundary(ψ, MultilineMPO([O]), VUMPS(; maxiter = 3, tol = 1e-4, verbosity = 0))
        @test envs isa MPSKit.MultilineEnvironments
        @test isfinite(abs(leading_eigenvalue(ψ_out, MultilineMPO([O]), envs)))
    end

    @testset "Multiline IDMRG/IDMRG2 _cleanup_prepared! & leading_boundary" begin
        O1 = classical_ising(; β = 0.5)
        O2 = MultilineMPO([repeat(O1, 2), repeat(O1, 2)])
        ψ2 = MultilineMPS(fill(ℂ^2, 2, 2), fill(ℂ^4, 2, 2))
        envs2 = environments(ψ2, O2, ψ2; storage = MemoryStorage())
        Hac = MPSKit.AC_hamiltonian(1, ψ2, O2, ψ2, envs2; prepare = :always)
        Hac2 = MPSKit.AC2_hamiltonian(1, ψ2, O2, ψ2, envs2; prepare = :always)
        @test MPSKit._cleanup_prepared!(Hac, envs2, ψ2.AC[:, 1], nothing, false) === nothing
        @test MPSKit._cleanup_prepared!(Hac, envs2, ψ2.AC[:, 1], ψ2.AC[:, 1], true) === nothing
        ac2 = MPSKit.AC2(ψ2, 1)
        @test MPSKit._cleanup_prepared!(Hac2, envs2, ac2, ac2, true) === nothing

        # #9: _cleanup_prepared! rethrows InterruptException, OOM, device errors, and errors
        # under _with_test_hooks / JULIA_DEBUG, while warning once for other unexpected errors.
        H1 = transverse_field_ising(; g = 1.1)
        ψ1 = InfiniteMPS(ℂ^2, ℂ^4)
        envs1 = environments(ψ1, H1, ψ1; storage = MemoryStorage())
        @test_throws InterruptException MPSKit._cleanup_prepared!(
            _ThrowingPreparedOp(InterruptException()), envs1, ψ1.AC[1], ψ1.AC[1], true
        )
        @test_throws OutOfMemoryError MPSKit._cleanup_prepared!(
            _ThrowingPreparedOp(OutOfMemoryError()), envs1, ψ1.AC[1], ψ1.AC[1], true
        )
        prev_backend = MPSKit.active_device_backend()
        try
            MPSKit._register_device_backend!(_CleanupErrorBackend(); force = true)
            @test_throws _DummyDeviceCleanupError MPSKit._cleanup_prepared!(
                _ThrowingPreparedOp(_DummyDeviceCleanupError()), envs1, ψ1.AC[1], ψ1.AC[1], true
            )
        finally
            MPSKit._register_device_backend!(prev_backend; force = true)
        end
        @test_throws _CustomCleanupError MPSKit.Defaults._with_test_hooks() do
            MPSKit._cleanup_prepared!(
                _ThrowingPreparedOp(_CustomCleanupError()), envs1, ψ1.AC[1], ψ1.AC[1], true
            )
        end
        withenv("JULIA_DEBUG" => "MPSKit") do
            @test_throws _CustomCleanupError MPSKit._cleanup_prepared!(
                _ThrowingPreparedOp(_CustomCleanupError()), envs1, ψ1.AC[1], ψ1.AC[1], true
            )
        end
        withenv("JULIA_DEBUG" => nothing) do
            @lock MPSKit._CLEANUP_PREPARED_WARN_LOCK delete!(MPSKit._CLEANUP_PREPARED_WARNED, _CustomCleanupError)
            @test (@test_logs (:warn, r"Failed to eagerly free prepared derivative operator") MPSKit._cleanup_prepared!(
                _ThrowingPreparedOp(_CustomCleanupError()), envs1, ψ1.AC[1], ψ1.AC[1], true
            )) === nothing
            # Second occurrence of the same exception type does not re-warn
            @test (@test_logs MPSKit._cleanup_prepared!(
                _ThrowingPreparedOp(_CustomCleanupError()), envs1, ψ1.AC[1], ψ1.AC[1], true
            )) === nothing
        end

        ψ_1, e_1, _ = leading_boundary(ψ2, O2, IDMRG(; maxiter = 2, tol = 1e-4, verbosity = 0, prepare = :auto))
        @test isfinite(abs(leading_eigenvalue(ψ_1, O2, e_1)))
        ψ_2, e_2, _ = leading_boundary(
            ψ2, O2, IDMRG2(; maxiter = 2, tol = 1e-4, verbosity = 0, trunc = truncrank(6), prepare = :auto)
        )
        @test isfinite(abs(leading_eigenvalue(ψ_2, O2, e_2)))
    end

    _fast_tests || @testset "VUMPS on MultipleEnvironments (LazySum) and LinearCombination" begin
        H1 = transverse_field_ising(; g = 1.0)
        H2 = transverse_field_ising(; g = 0.5)
        ψ = InfiniteMPS(ℂ^2, ℂ^6)

        H_lazy = LazySum([H1, H2])
        ψ_ls, envs_ls, _ = find_groundstate(ψ, H_lazy, VUMPS(; maxiter = 3, tol = 1e-4, verbosity = 0))
        @test envs_ls isa MPSKit.MultipleEnvironments
        @test isfinite(real(expectation_value(ψ_ls, H_lazy, envs_ls)))

        H_lc = MPSKit.LinearCombination((H1, H2), (0.6, 0.4))
        envs_lc = environments(ψ, H_lc; storage = MemoryStorage())
        @test envs_lc isa MPSKit.LazyLincoCache
        # Verify VUMPS cleanup helpers never access `.GLs`/`.GRs` on LazyLincoCache
        # (including on the `is_dev = true` code path).
        @test MPSKit._vumps_cleanup_prepared!(nothing, envs_lc, ψ.AC[1], ψ.AC[1], true) === nothing
        @test MPSKit._clear_env_dev_caches!(envs_lc) === nothing
    end

    _fast_tests || @testset "VUMPS on released environments matches fresh run (M12 interop)" begin
        H = transverse_field_ising(; g = 1.1)
        ψ0 = InfiniteMPS(ℂ^2, ℂ^6)
        alg = VUMPS(; maxiter = 4, tol = 1e-6, verbosity = 0)
        ψ_fresh, envs_fresh, _ = find_groundstate(copy(ψ0), H, alg)
        e_fresh = real(expectation_value(ψ_fresh, H, envs_fresh))

        envs_rel = environments(ψ0, H, ψ0; storage = MemoryStorage())
        MPSKit.release_environments!(envs_rel)
        @test !MPSKit.issamespace(envs_rel, ψ0, H, ψ0)
        ψ_rel, envs_rel_out, _ = find_groundstate(copy(ψ0), H, alg, envs_rel)
        e_rel = real(expectation_value(ψ_rel, H, envs_rel_out))
        @test isapprox(e_rel, e_fresh; rtol = 1e-6, atol = 1e-6)
    end

    @testset "C6 with_temp_tensors / with_temp_scope on CPU" begin
        a = randn(ComplexF64, ℂ^2 ← ℂ^2)
        b = randn(ComplexF64, ℂ^2 ← ℂ^2)
        @test MPSKit.with_temp_tensors(() -> a + b, a; protect = (b,)) == a + b
        @test MPSKit.with_temp_tensors(() -> a + b, (a, nothing); protect = (b,)) == a + b
        res = MPSKit.with_temp_scope(false) do ts
            @test ts === nothing
            t = MPSKit._track!(ts, a)
            MPSKit._keep!(ts, b)
            MPSKit._free_now!(ts, t)
            t + b
        end
        @test res == a + b
    end

    @testset "G4 twopass eager-free regression on CPU" begin
        H = repeat(transverse_field_ising(; g = 1.5), 2)
        ψ0 = InfiniteMPS(randn, ComplexF64, fill(ℂ^2, 2), fill(ℂ^4, 2))
        e0 = real(expectation_value(ψ0, H))
        ψ1, envs1 = changebonds(ψ0, H, SVD3SExpand(; add_rank = 2))
        @test dim(right_virtualspace(ψ1, 1)) >= dim(right_virtualspace(ψ0, 1))
        @test isapprox(real(expectation_value(ψ1, H, envs1)), e0; atol = 1e-6)
    end

    @testset "G4 SvdCut FiniteMPS/FiniteMPO eager-free regression on CPU" begin
        ψ = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^8)
        ψ_cut = changebonds(ψ, SvdCut(; trunc = truncrank(4)))
        @test all(i -> dim(right_virtualspace(ψ_cut, i)) <= 4, 1:5)
        @test isapprox(norm(ψ_cut), 1.0; atol = 1e-12)

        W = [randn(ComplexF64, (i == 1 ? ℂ^1 : ℂ^6) ⊗ ℂ^2 ← ℂ^2 ⊗ (i == 5 ? ℂ^1 : ℂ^6)) for i in 1:5]
        mpo = FiniteMPO(W)
        mpo_cut = changebonds(mpo, SvdCut(; trunc = truncrank(3)))
        @test all(i -> dim(right_virtualspace(mpo_cut, i)) <= 3, 1:4)
        @test isfinite(norm(mpo_cut))
    end

    @testset "G4 Zipup eager-free regression on CPU" begin
        ϕ = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^6)
        W = [randn(ComplexF64, (i == 1 ? ℂ^1 : ℂ^3) ⊗ ℂ^2 ← ℂ^2 ⊗ (i == 6 ? ℂ^1 : ℂ^3)) for i in 1:6]
        O = FiniteMPO(W)
        ψ_lr, _ = approximate((O, ϕ), Zipup(; trunc = (truncrank(18), truncrank(18)), left_to_right = true))
        ψ_rl, _ = approximate((O, ϕ), Zipup(; trunc = (truncrank(18), truncrank(18)), left_to_right = false))
        @test isapprox(abs(dot(ψ_lr, ψ_rl)) / (norm(ψ_lr) * norm(ψ_rl)), 1.0; atol = 1e-10)
        # In-place aliasing `ψ === ϕ`
        ϕ_copy = copy(ϕ)
        approximate!(ϕ_copy, (O, ϕ_copy), Zipup(; trunc = truncrank(6), left_to_right = true))
        @test isfinite(norm(ϕ_copy))
    end

    @testset "G4 fvomps DMRG/DMRG2 eager-free regression on CPU" begin
        ϕ = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^6)
        W = [randn(ComplexF64, (i == 1 ? ℂ^1 : ℂ^2) ⊗ ℂ^2 ← ℂ^2 ⊗ (i == 6 ? ℂ^1 : ℂ^2)) for i in 1:6]
        O = FiniteMPO(W)
        ψ1 = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^6)
        ψ1, _, info1 = approximate!(ψ1, (O, ϕ), DMRG(; maxiter = 2, verbosity = 0))
        @test isfinite(norm(ψ1)) && info1.numiter == 2
        ψ2 = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^6)
        ψ2, _, info2 = approximate!(ψ2, (O, ϕ), DMRG2(; maxiter = 2, trunc = truncrank(6), verbosity = 0))
        @test isfinite(norm(ψ2)) && info2.numiter == 2
    end

    @testset "G4 ChepigaAnsatz2 cached-cutensor & _resolve_svd_alg regression on CPU" begin
        H = transverse_field_ising(; g = 1.5, L = 6)
        ψ0 = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^6)
        ψ_gs, envs, _ = find_groundstate(ψ0, H, DMRG(; maxiter = 5, tol = 1e-6, verbosity = 0))
        Es, ψs = excitations(H, ChepigaAnsatz2(; trunc = truncrank(6), tol = 1e-5, krylovdim = 12), ψ_gs, envs; num = 1)
        @test length(Es) >= 1 && isfinite(real(Es[1]))
        @test length(ψs) == length(Es) && isapprox(norm(ψs[1]), 1.0; atol = 1e-10)
    end

    @testset "G4 DMRG2 Galerkin, TDVP1/2, expval & ED allocator release regression on CPU" begin
        H = transverse_field_ising(; g = 1.5, L = 6)
        ψ0 = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^6)

        # DMRG2 (63d0073d) + expectation_value owned/borrowed allocator
        ψ_gs, envs, _ = find_groundstate(copy(ψ0), H, DMRG2(; maxiter = 2, trunc = truncrank(6), verbosity = 0))
        e_own = expectation_value(ψ_gs, H)
        alloc = MPSKit.default_allocator(ψ_gs, MPSKit.SerialScheduler())
        e_borrow = try
            expectation_value(ψ_gs, H; allocator = alloc)
        finally
            MPSKit._release_allocator!(alloc)
        end
        @test isapprox(e_own, e_borrow; atol = 1e-12)
        @test isapprox(real(e_own), real(expectation_value(ψ_gs, H, envs)); atol = 1e-12)

        # Finite TDVP1/2 (ec439bdb)
        ψ_t1, _ = timestep(copy(ψ_gs), H, 0.0, 0.05, TDVP())
        ψ_t2, _ = timestep(copy(ψ_gs), H, 0.0, 0.05, TDVP2(; trunc = truncrank(6)))
        @test isfinite(real(expectation_value(ψ_t1, H)))
        @test isfinite(real(expectation_value(ψ_t2, H)))

        # exact_diagonalization allocator release
        H4 = transverse_field_ising(; g = 1.5, L = 4)
        vals, vecs, _ = exact_diagonalization(H4; num = 1)
        @test length(vals) == 1 && isfinite(real(vals[1]))
        @test isapprox(real(expectation_value(vecs[1], H4)), real(vals[1]); atol = 1e-10)
    end

    @testset "G4 WindowMPS left_gs/right_gs slot protection regression on CPU" begin
        ψ_inf = InfiniteMPS(randn, ComplexF64, ℂ^2, ℂ^4)
        w = WindowMPS(ψ_inf, 4)
        slots = MPSKit._finite_state_slots(w)
        @test length(slots) == 12
        @test slots[1:4] === (w.window.ALs, w.window.ARs, w.window.ACs, w.window.Cs)
        @test slots[5:8] === (w.left_gs.AL, w.left_gs.AR, w.left_gs.AC, w.left_gs.C)
        @test slots[9:12] === (w.right_gs.AL, w.right_gs.AR, w.right_gs.AC, w.right_gs.C)
        # Verify shallow aliasing from WindowMPS(ψ_inf, L) is protected across all 8 boundary arrays
        for arr in (
            w.left_gs.AL, w.left_gs.AR, w.left_gs.AC, w.left_gs.C,
            w.right_gs.AL, w.right_gs.AR, w.right_gs.AC, w.right_gs.C,
        )
            @test MPSKit._may_alias_conservative(slots, arr[1])
        end

        w1 = changebonds!(WindowMPS(ψ_inf, 4), SvdCut(; trunc = truncrank(4)))
        @test isfinite(norm(w1))

        # approximate! DMRG & DMRG2 on WindowMPS
        O_w = make_time_mpo(repeat(transverse_field_ising(; g = 1.5), 4), 0.05, WII())
        w_dmrg = WindowMPS(ψ_inf, 4)
        w_dmrg, _, _ = approximate!(w_dmrg, (O_w, WindowMPS(ψ_inf, 4)), DMRG(; maxiter = 1, verbosity = 0))
        @test isfinite(norm(w_dmrg))
        w_dmrg2 = WindowMPS(ψ_inf, 4)
        w_dmrg2, _, _ = approximate!(w_dmrg2, (O_w, WindowMPS(ψ_inf, 4)), DMRG2(; maxiter = 1, trunc = truncrank(4), verbosity = 0))
        @test isfinite(norm(w_dmrg2))

        # _env_dependency_slots fails closed on unknown envs and collects recursively
        ψ_f = FiniteMPS(randn, ComplexF64, 4, ℂ^2, ℂ^4)
        H1 = transverse_field_ising(; g = 1.0, L = 4)
        H2 = transverse_field_ising(; g = 0.5, L = 4)
        e1 = environments(ψ_f, H1; storage = MemoryStorage())
        e2 = environments(ψ_f, H2; storage = MemoryStorage())
        @test MPSKit._env_dependency_slots(e1) === (e1.ldependencies, e1.rdependencies)
        e_ls = MPSKit.MultipleEnvironments([e1, e2])
        @test MPSKit._env_dependency_slots(e_ls) === (
            e1.ldependencies, e1.rdependencies, e2.ldependencies, e2.rdependencies,
        )
        H_lc = MPSKit.LinearCombination((H1, H2), (0.6, 0.4))
        e_lc = MPSKit.LazyLincoCache(H_lc, (e1, e2))
        @test MPSKit._env_dependency_slots(e_lc) === (
            e1.ldependencies, e1.rdependencies, e2.ldependencies, e2.rdependencies,
        )
        @test MPSKit._env_dependency_slots(_UnknownG4Env()) === nothing
        @test MPSKit._env_dependency_slots(MPSKit.MultipleEnvironments([_UnknownG4Env()])) === nothing
        @test MPSKit._env_dependency_slots(MPSKit.LazyLincoCache(H_lc, (e1, _UnknownG4Env()))) === nothing

        # _free_gpu_if_unaliased! is a safe CPU no-op for leaf, diagonal, multi-block, and protected inputs
        t_leaf = randn(ComplexF64, ℂ^2 ← ℂ^2)
        t_diag = DiagonalTensorMap(randn(ComplexF64, 2), ℂ^2)
        V_sum = SumSpace(ℂ^2, ℂ^2)
        t_blk = BlockTensorMap{TensorMap{ComplexF64, ComplexSpace, 1, 1, Vector{ComplexF64}}}(randn, V_sum ← V_sum)
        @test _free_gpu_if_unaliased!(nothing, t_leaf) === nothing
        @test _free_gpu_if_unaliased!(t_leaf) === nothing
        @test _free_gpu_if_unaliased!(t_leaf, t_leaf) === nothing
        @test _free_gpu_if_unaliased!(t_diag) === nothing
        @test _free_gpu_if_unaliased!(t_diag, t_diag) === nothing
        @test _free_gpu_if_unaliased!(t_blk) === nothing
        @test _free_gpu_if_unaliased!(t_blk, t_blk) === nothing
    end
end
