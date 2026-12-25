println("
------------------------------------
|   QP Krylov flat-storage basis   |
------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: MemoryStorage, MmapBasisSpec, MmapBasis, REFCOUNTED_MMAP, live_mappings
using TensorKit
using KrylovKit
using LinearAlgebra
using Random

@testset "QP Krylov flat-storage traits & bases" verbose = true begin
    @testset "Flat-storage traits & weighted inner product ($label, $T)" for (label, P, D, R, sec, T) in (
            ("Trivial", ℂ^2, ℂ^6, nothing, Trivial(), Float64),
            ("Trivial", ℂ^2, ℂ^6, nothing, Trivial(), ComplexF64),
            ("U1Irrep", U1Space(0 => 1, 1 => 1), U1Space(0 => 2, 1 => 3, 2 => 3, 3 => 2), U1Space(3 => 1), U1Irrep(0), ComplexF64),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2), Rep[SU₂](0 => 1), SU2Irrep(0), Float64),
            ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2), Rep[SU₂](0 => 1), SU2Irrep(0), ComplexF64),
        )
        L = 6
        rng = MersenneTwister(1234)
        ψ = isnothing(R) ? FiniteMPS(randn, T, L, P, D) : FiniteMPS(randn, T, L, P, D; right = R)
        normalize!(ψ)

        for QPCtor in (LeftGaugedQP, RightGaugedQP)
            ϕ1 = QPCtor(randn, ψ, ψ; sector = sec)
            ϕ2 = QPCtor(randn, ψ, ψ; sector = sec)

            f1 = KrylovKit.flatstorage(ϕ1)
            f2 = KrylovKit.flatstorage(ϕ2)
            @test f1 !== nothing
            @test f2 !== nothing
            @test f1 isa Vector{T}
            @test length(f1) == sum(x -> length(x.data), ϕ1.Xs)
            @test KrylovKit.flatcompatible(ϕ1, ϕ2)
            @test !KrylovKit.flatcompatible(ϕ1, randn(T, length(f1)))

            # Zero-copy aliasing: wrapflat(qp, flatstorage(qp)) ≈ qp and aliases memory
            ϕ1_wrapped = KrylovKit.wrapflat(ϕ1, copy(f1))
            @test typeof(ϕ1_wrapped) === typeof(ϕ1)
            @test norm(ϕ1_wrapped - ϕ1) == 0
            @test dot(ϕ1_wrapped, ϕ2) ≈ dot(ϕ1, ϕ2) rtol = 1e-13

            # Non-contiguous manually constructed QP still works via flatstorage
            sep_Xs = [copy(x) for x in ϕ1.Xs]
            ϕ_sep = QPCtor === LeftGaugedQP ?
                LeftGaugedQP(ϕ1.left_gs, ϕ1.right_gs, ϕ1.VLs, sep_Xs, ϕ1.momentum) :
                RightGaugedQP(ϕ1.left_gs, ϕ1.right_gs, sep_Xs, ϕ1.VRs, ϕ1.momentum)
            f_sep = KrylovKit.flatstorage(ϕ_sep)
            @test f_sep !== nothing
            @test f_sep == f1

            # Weighted inner product matches dot(ϕ1, ϕ2) and inner(ϕ1, ϕ2) exactly
            w = KrylovKit.innerweights(ϕ1)
            if TensorKit.FusionStyle(TensorKit.sectortype(ϕ1)) isa TensorKit.UniqueFusion
                @test w === nothing
                @test dot(f1, f2) ≈ dot(ϕ1, ϕ2) rtol = 1e-13
                @test dot(f1, f2) ≈ inner(ϕ1, ϕ2) rtol = 1e-13
            else
                @test w !== nothing
                @test eltype(w) === real(T)
                @test length(w) == length(f1)
                @test any(!isone, w)
                @test dot(f1, w .* f2) ≈ dot(ϕ1, ϕ2) rtol = 1e-13
                @test dot(f1, w .* f2) ≈ inner(ϕ1, ϕ2) rtol = 1e-13
            end

            # StridedBasisSpec actually allocates StridedBasis (NOT OrthonormalBasis!)
            b_str = KrylovKit.allocate_basis(StridedBasisSpec(), ϕ1, 6)
            @test b_str isa KrylovKit.StridedBasis
            @test length(b_str) == 0
            push!(b_str, ϕ1)
            push!(b_str, ϕ2)
            @test length(b_str) == 2
            @test norm(b_str[1] - ϕ1) == 0
            @test norm(b_str[2] - ϕ2) == 0

            # project!! & unproject!! on StridedBasis match OrthonormalBasis
            q = QPCtor(randn, ψ, ψ; sector = sec)
            y_str = Vector{T}(undef, 2)
            KrylovKit.project!!(y_str, b_str, q)
            @test y_str[1] ≈ inner(ϕ1, q) rtol = 1e-12
            @test y_str[2] ≈ inner(ϕ2, q) rtol = 1e-12

            z_str = zerovector(q)
            KrylovKit.unproject!!(z_str, b_str, y_str)
            z_ref = y_str[1] * ϕ1 + y_str[2] * ϕ2
            @test norm(z_str - z_ref) <= 1e-12 * max(1.0, norm(z_ref))
        end
    end

    if REFCOUNTED_MMAP
        @testset "MmapBasisSpec allocates MmapBasis for CPU QP (U1 & SU2)" begin
            for (label, P, D, R, sec) in (
                    ("U1Irrep", U1Space(0 => 1, 1 => 1), U1Space(0 => 2, 1 => 3, 2 => 3, 3 => 2), U1Space(3 => 1), U1Irrep(0)),
                    ("SU2Irrep", Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2), Rep[SU₂](0 => 1), SU2Irrep(0)),
                )
                L = 6
                ψ = FiniteMPS(randn, ComplexF64, L, P, D; right = R)
                normalize!(ψ)
                ϕ1 = LeftGaugedQP(randn, ψ, ψ; sector = sec)
                ϕ2 = LeftGaugedQP(randn, ψ, ψ; sector = sec)
                q = LeftGaugedQP(randn, ψ, ψ; sector = sec)

                GC.gc(true)
                GC.gc(true)
                base_mappings = live_mappings()
                mktempdir() do dir
                    spec = MmapBasisSpec(; dir, threshold = 0, fallback = false)
                    b = KrylovKit.allocate_basis(spec, ϕ1, 6)
                    @test b isa MmapBasis
                    @test b.storage !== nothing
                    @test b.storage.handle !== nothing
                    @test live_mappings() > base_mappings

                    push!(b, ϕ1)
                    push!(b, ϕ2)
                    @test length(b) == 2
                    @test norm(b[1] - ϕ1) == 0
                    @test norm(b[2] - ϕ2) == 0

                    y = Vector{ComplexF64}(undef, 2)
                    KrylovKit.project!!(y, b, q)
                    @test y[1] ≈ inner(ϕ1, q) rtol = 1e-12
                    @test y[2] ≈ inner(ϕ2, q) rtol = 1e-12

                    # Exercise basistransform! (allocates preallocated mmap buf)
                    U = ComplexF64[1.0 0.0; 0.0 1.0]
                    KrylovKit.basistransform!(b, U)
                    @test b.buf_storage !== nothing
                    @test norm(b[1] - ϕ1) <= 1e-12 * max(1.0, norm(ϕ1))
                    @test norm(b[2] - ϕ2) <= 1e-12 * max(1.0, norm(ϕ2))

                    # pop! copies out an owned QP
                    popped = pop!(b)
                    @test norm(popped - ϕ2) <= 1e-12 * max(1.0, norm(ϕ2))
                    @test length(b) == 1
                end
                # Two GC passes after the closure returns (so `b` is no longer rooted on the
                # stack frame): pass 1 finalizes carved `Xs[i].data` Memories (releasing
                # `_PINNED_QP_BUFS` refs to `col_vec`); pass 2 finalizes `col_vec` Memories
                # (releasing `MmapHandle` refs and calling `munmap`).
                GC.gc(true)
                GC.gc(true)
                @test live_mappings() <= base_mappings
            end
        end
    end

    @testset "eigsolve parity on EffectiveExcitationHamiltonian (U1 & SU2): Strided & Mmap vs Orthonormal" begin
        for (label, H, P, D, R, sec) in (
                (
                    "Finite Heisenberg U1",
                    heisenberg_XXX(ComplexF64, U1Irrep; spin = 1, L = 6),
                    U1Space(-1 => 1, 0 => 1, 1 => 1),
                    U1Space(-1 => 2, 0 => 3, 1 => 2),
                    U1Space(0 => 1),
                    U1Irrep(0),
                ),
                (
                    "Finite Heisenberg SU2",
                    heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1 // 2, L = 6),
                    Rep[SU₂](1 // 2 => 1),
                    Rep[SU₂](0 => 2, 1 // 2 => 3, 1 => 2),
                    Rep[SU₂](0 => 1),
                    SU2Irrep(0),
                ),
            )
            ψ0 = FiniteMPS(randn, ComplexF64, 6, P, D; right = R)
            ψ, envs, _ = find_groundstate(
                ψ0, H, DMRG(; tol = 1e-10, maxiter = 30, verbosity = 0)
            )
            ϕ0 = LeftGaugedQP(randn, ψ, ψ; sector = sec)
            E0 = MPSKit.effective_excitation_renormalization_energy(H, ϕ0, envs, envs)
            H_eff = MPSKit.EffectiveExcitationHamiltonian(H, envs, envs, E0; storage = MemoryStorage())

            alg_orth = Lanczos(; tol = 1e-11, krylovdim = 20, maxiter = 40, verbosity = 0)
            alg_str = Lanczos(; tol = 1e-11, krylovdim = 20, maxiter = 40, verbosity = 0, basis = StridedBasisSpec())

            vals_orth, vecs_orth, info_orth = eigsolve(H_eff, ϕ0, 2, :SR, alg_orth)
            vals_str, vecs_str, info_str = eigsolve(H_eff, ϕ0, 2, :SR, alg_str)
            @test info_orth.converged >= 2 && info_str.converged >= 2
            @test vals_str[1] ≈ vals_orth[1] atol = 1e-10
            @test vals_str[2] ≈ vals_orth[2] atol = 1e-10
            @test abs(inner(vecs_str[1], vecs_orth[1])) ≈ 1.0 atol = 1e-9

            if REFCOUNTED_MMAP
                mktempdir() do dir
                    alg_mmap = Lanczos(;
                        tol = 1e-11, krylovdim = 20, maxiter = 40, verbosity = 0,
                        basis = MmapBasisSpec(; dir, threshold = 0, fallback = false),
                    )
                    vals_mm, vecs_mm, info_mm = eigsolve(H_eff, ϕ0, 2, :SR, alg_mmap)
                    @test info_mm.converged >= 2
                    @test vals_mm[1] ≈ vals_orth[1] atol = 1e-10
                    @test vals_mm[2] ≈ vals_orth[2] atol = 1e-10
                    @test abs(inner(vecs_mm[1], vecs_orth[1])) ≈ 1.0 atol = 1e-9
                end
            end
        end
    end
end
