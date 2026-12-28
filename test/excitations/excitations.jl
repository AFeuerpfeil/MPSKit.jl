println("
-----------------------------
|   Excitations tests       |
-----------------------------
")

using .TestSetup
using Test, TestExtras
using Random
using MPSKit
using TensorKit
using TensorKit: ℙ

verbosity_conv = 1

@testset "excitations" verbose = true begin
    @testset "infinite (ham)" begin
        H = repeat(force_planar(heisenberg_XXX()), 2)
        ψ = InfiniteMPS([ℙ^3, ℙ^3], [ℙ^48, ℙ^48])
        ψ, envs, _ = find_groundstate(
            ψ, H; maxiter = 400, verbosity = verbosity_conv, tol = 1.0e-10
        )
        energies, ϕs = @testinferred excitations(
            H, QuasiparticleAnsatz(), Float64(pi), ψ, envs
        )
        @test energies[1] ≈ 0.41047925 atol = 1.0e-4
        @test variance(ϕs[1], H) < 1.0e-8
    end
    fast_tests || @testset "infinite sector convention" begin
        g = 4
        H = repeat(transverse_field_ising(ComplexF64, Z2Irrep; g), 2)
        V = Z2Space(0 => 24, 1 => 24)
        ψ = InfiniteMPS(physicalspace(H), [V, V])
        ψ, envs = find_groundstate(ψ, H, VUMPS(; tol = 1.0e-10, maxiter = 400))

        # testing istrivial and istopological
        momentum = 0
        exc0, qp0 = excitations(H, QuasiparticleAnsatz(), momentum, ψ; sector = Z2Irrep(0))
        exc1, qp1 = excitations(H, QuasiparticleAnsatz(), momentum, ψ; sector = Z2Irrep(1))
        @test isapprox(first(exc1), abs(2 * (g - 1)); atol = 1.0e-6) # charged excitation lower in energy
        @test first(exc0) > 2 * first(exc1)
        @test variance(qp1[1], H) < 1.0e-8
    end
    @testset "infinite (mpo)" begin
        H = repeat(sixvertex(), 2)
        ψ = InfiniteMPS([ℂ^2, ℂ^2], [ℂ^10, ℂ^10])
        ψ, envs, _ = leading_boundary(
            ψ, H, VUMPS(; maxiter = 400, verbosity = verbosity_conv, tol = 1.0e-10)
        )
        energies, ϕs = @testinferred excitations(
            H, QuasiparticleAnsatz(), [0.0, Float64(pi / 2)], ψ, envs; verbosity = 0
        )
        @test abs(energies[1]) > abs(energies[2]) # has a minimum at pi/2
    end

    @testset "infinite (mpo) - quasiparticle input" begin
        # regression test: handing an `InfiniteQP` to an `InfiniteMPO`, rather than a
        # momentum, used to build the effective Hamiltonian out of the (still undefined)
        # `H_eff` instead of `H`, so every call through this entry point threw an
        # `UndefVarError`. The momentum entry point is unaffected, as it converts to a
        # `MultilineMPO` first. The classical Ising transfer matrix is used here (rather than
        # the six-vertex model above) because its quasiparticle eigenproblem is well enough
        # conditioned to compare the two entry points at tight tolerance.
        H = classical_ising(; β = 0.4)
        ψ = InfiniteMPS([ℂ^2], [ℂ^12])
        ψ, envs, = leading_boundary(ψ, H, VUMPS(; maxiter = 400, verbosity = 0, tol = 1.0e-12))

        alg = QuasiparticleAnsatz(; tol = 1.0e-10)
        for momentum in (0.0, Float64(pi / 2))
            ϕ₀ = MPSKit.LeftGaugedQP(rand, ψ, ψ; momentum)
            Es, ϕs = excitations(H, alg, ϕ₀, envs, envs; num = 1)

            # same spectrum as the momentum entry point, which routes through MultilineMPO
            Es_momentum, = excitations(H, alg, momentum, ψ, envs; num = 1)
            @test Es[1] ≈ Es_momentum[1] atol = 1.0e-8

            # the operator really is `H`: the result is an eigenpair of the corresponding
            # effective excitation Hamiltonian
            E = MPSKit.effective_excitation_renormalization_energy(H, ϕs[1], envs, envs)
            H_eff = MPSKit.EffectiveExcitationHamiltonian(H, envs, envs, E)
            @test norm(H_eff(ϕs[1], alg.alg_environments) - Es[1] * ϕs[1]) < 1.0e-8
        end
    end

    @testset "finite" begin
        verbosity = verbosity_conv
        H_inf = force_planar(transverse_field_ising())
        ψ_inf = InfiniteMPS([ℙ^2], [ℙ^10])
        ψ_inf, envs, _ = find_groundstate(ψ_inf, H_inf; maxiter = 400, verbosity, tol = 1.0e-9)
        energies, ϕs = @inferred excitations(H_inf, QuasiparticleAnsatz(), 0.0, ψ_inf, envs)
        inf_en = energies[1]

        fin_en = map([20, 10]) do len
            H = force_planar(transverse_field_ising(; L = len))
            ψ = FiniteMPS(rand, ComplexF64, len, ℙ^2, ℙ^10)
            ψ, envs, = find_groundstate(ψ, H; verbosity)

            # find energy with quasiparticle ansatz
            energies_QP, ϕs = @testinferred excitations(H, QuasiparticleAnsatz(), ψ, envs)
            @test variance(ϕs[1], H) < 1.0e-6

            # find energy with normal dmrg
            for gsalg in (
                    DMRG(; verbosity, tol = 1.0e-6),
                    DMRG2(; verbosity, tol = 1.0e-6, trunc = trunctol(; atol = 1.0e-4)),
                )
                energies_dm, _ = @testinferred excitations(H, FiniteExcited(; gsalg), ψ; num = 3)
                @test energies_dm[1] ≈ energies_QP[1] + expectation_value(ψ, H, envs) atol = 1.0e-4
                @test issorted(real.(energies_dm))
            end

            # find energy with Chepiga ansatz
            energies_ch, _ = @testinferred excitations(H, ChepigaAnsatz(), ψ, envs)
            @test energies_ch[1] ≈ energies_QP[1] + expectation_value(ψ, H, envs) atol = 1.0e-4
            energies_ch2, _ = @testinferred excitations(H, ChepigaAnsatz2(), ψ, envs)
            @test energies_ch2[1] ≈ energies_QP[1] + expectation_value(ψ, H, envs) atol = 1.0e-4
            return energies_QP[1]
        end

        @test issorted(abs.(fin_en .- inf_en))
    end

    @testset "Bosonic JordanMPOTensor local apply parity & zero Core.Box" begin
        L = 6
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 2, 1 => 4, 2 => 4, 3 => 2)
        R = U1Space(3 => 1)
        pairs_nnn = [(i, i + 1) for i in 1:(L - 1)] ∪ [(i, i + 2) for i in 1:(L - 2)]
        rng = Random.MersenneTwister(321)
        h2 = randn(rng, ComplexF64, P ⊗ P ← P ⊗ P)
        h2 = (h2 + h2') / 2
        H = FiniteMPOHamiltonian(fill(P, L), p => h2 for p in pairs_nnn)
        ψ = FiniteMPS(randn, ComplexF64, L, P, D; right = R)
        envs = environments(ψ, H, ψ; storage = MPSKit.MemoryStorage())
        ϕ = LeftGaugedQP(randn, ψ, ψ; sector = U1Irrep(0))
        E = MPSKit.effective_excitation_renormalization_energy(H, ϕ, envs, envs)

        # Verify factorized `_jordan_qp_local_apply!` matches generic `@tensor` fallback at every site
        alloc = MPSKit.default_allocator(ψ, MPSKit.SerialScheduler())
        GBL, step = MPSKit.left_qp_sweep(ϕ, H, MPSKit.DefaultAlgorithm(); lenvs = envs, allocator = alloc)
        qp_envs = MPSKit.right_qp_environments(ϕ, H, MPSKit.DefaultAlgorithm(); lenvs = envs, renvs = envs, allocator = alloc)
        fallback_sig = Tuple{
            TensorKit.Bosonic, Any, Any, Any, Any, Any, Any, Any, Bool, Any, Any, Bool, Any, Any,
        }
        gbl = GBL
        for site in 1:L
            B = ϕ[site]
            GL = leftenv(qp_envs.leftenvs, site, ϕ.left_gs)
            GR = rightenv(qp_envs.rightenvs, site, ϕ.right_gs)
            W = H[site]
            has_left = site > 1
            has_right = site < L
            AR = ϕ.right_gs.AR[site]
            AL = ϕ.left_gs.AL[site]
            GBR = qp_envs.rightBenvs[site]
            B_jordan = MPSKit.scale(B, -E[site])
            B_ref = MPSKit.scale(B, -E[site])
            MPSKit._local_apply_hamiltonian_terms!(
                TensorKit.Bosonic(), B_jordan, B, GL, GR, W, gbl, AR, has_left, GBR, AL, has_right,
                MPSKit.DefaultBackend(), alloc
            )
            invoke(
                MPSKit._local_apply_hamiltonian_terms!, fallback_sig,
                TensorKit.Bosonic(), B_ref, B, GL, GR, W, gbl, AR, has_left, GBR, AL, has_right,
                MPSKit.DefaultBackend(), alloc
            )
            @test B_jordan ≈ B_ref rtol = 1.0e-12 atol = 1.0e-12
            site < L && (gbl = step(gbl, site))
        end

        # Verify SerialScheduler vs DynamicScheduler EffectiveExcitationHamiltonian parity
        Heff = MPSKit.EffectiveExcitationHamiltonian(H, envs, envs, E; storage = MPSKit.MemoryStorage())
        y_ser = Heff(ϕ; scheduler = MPSKit.SerialScheduler())
        y_dyn = Heff(ϕ; scheduler = MPSKit.DynamicScheduler())
        @test norm(y_ser - y_dyn) < 1.0e-12 * max(1.0, norm(y_ser))

        # Verify zero Core.Box in the keyword body of compute_rightenvs!(..., InfiniteQP, InfiniteMPO, ...)
        m_cr = only(methods(
            MPSKit.compute_rightenvs!,
            Tuple{MPSKit.AbstractRightQPEnvironments, MPSKit.InfiniteQP, InfiniteMPO, Any, Any},
        ))
        body_fn = Base.bodyfunction(m_cr)
        @test !isnothing(body_fn)
        body_ast = Base.uncompressed_ast(only(methods(body_fn)))
        n_boxes = count(s -> occursin("Core.Box", string(s)), body_ast.code)
        @test n_boxes == 0
    end

    @testset "explicit OrthonormalBasisSpec preserved in QP environments under MPSKIT_KRYLOV_BASIS_STORAGE=1" begin
        if !MPSKit.REFCOUNTED_MMAP
            @info "Skipping DiskStorage OrthonormalBasisSpec test: memory-mapped storage requires Julia 1.11+ on Unix"
            mktempdir() do dir
                @test_throws ArgumentError MPSKit.DiskStorage(; dir, threshold = 0, fallback = false)
            end
        else
            H = force_planar(transverse_field_ising())
            ψ = InfiniteMPS([ℙ^2], [ℙ^6])
            ψ, lenvs = find_groundstate(ψ, H; maxiter = 100, verbosity = 0, tol = 1.0e-8)
            exci = LeftGaugedQP(rand, ψ, ψ; momentum = 0.0)
            old_val = MPSKit.Defaults.krylov_basis_storage_mode()
            mktempdir() do dir
                ds = MPSKit.DiskStorage(; dir, threshold = 0, fallback = false)
                withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
                    MPSKit.Defaults.set_krylov_basis_storage!(true)
                    try
                        # Resolving `DefaultAlgorithm(; basis = OrthonormalBasisSpec())` once keeps OrthonormalBasisSpec
                        alg_def = MPSKit.DefaultAlgorithm(; basis = MPSKit.KrylovKit.OrthonormalBasisSpec())
                        s_once = MPSKit.resolve_environment_solver(alg_def, exci, H, exci; storage = ds)
                        @test s_once.basis isa MPSKit.KrylovKit.OrthonormalBasisSpec

                        # Re-resolving the already-resolved GMRES would overwrite OrthonormalBasisSpec -> MmapBasisSpec
                        # (regression guard for the double-resolve bug in `environments(exci::InfiniteQP, ...)`).
                        s_twice = MPSKit.resolve_environment_solver(s_once, exci, H, exci; storage = ds)
                        @test s_twice.basis isa MPSKit.MmapBasisSpec

                        # Outer `environments(exci, H, exci; storage = ds, basis = OrthonormalBasisSpec())`
                        # must execute cleanly and keep OrthonormalBasisSpec (passing `DefaultAlgorithm` through).
                        qpenvs_mem = environments(
                            exci, H, exci; lenvs, renvs = lenvs, storage = MPSKit.MemoryStorage(),
                            basis = MPSKit.KrylovKit.OrthonormalBasisSpec(),
                        )
                        qpenvs_disk = environments(
                            exci, H, exci; lenvs, renvs = lenvs, storage = ds,
                            basis = MPSKit.KrylovKit.OrthonormalBasisSpec(),
                        )
                        @test qpenvs_disk.storage isa MPSKit.DiskStorage
                        for i in 1:length(exci)
                            @test qpenvs_disk.leftBenvs[i] ≈ qpenvs_mem.leftBenvs[i] rtol = 1.0e-7
                            @test qpenvs_disk.rightBenvs[i] ≈ qpenvs_mem.rightBenvs[i] rtol = 1.0e-7
                        end
                        # Verify zero mmap basis files created when explicit OrthonormalBasisSpec is respected
                        @test isempty(filter(f -> occursin("basis", lowercase(f)), readdir(dir)))
                    finally
                        MPSKit.Defaults.set_krylov_basis_storage!(old_val)
                    end
                end
            end
        end
    end
end
