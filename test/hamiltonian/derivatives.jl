println("
----------------------------
|   Derivative operators    |
----------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: C_hamiltonian, AC_hamiltonian, AC2_hamiltonian
using MPSKit: _transpose_front, _transpose_tail
using TensorKit
using TensorKit: ℙ
using BlockTensorKit: nonzero_length
using Random

Random.seed!(1234)

# `JordanMPO_AC(2)_Hamiltonian` has two construction paths: a fast one, taken when every
# block already has the storagetype of the environments, and a converting one
# this converting path is reached when `scalartype(H) != scalartype(ψ)` and an on-site D block is passed
# nearest-neighbour models have an ending B block on every site (but the first)

@testset "Jordan block structure of the long-range models" begin
    H = long_range_ising(Float64; L = 4)
    Hi = long_range_ising_infinite(Float64; L = 3)

    # nothing ends before the far end of the (long-range) bond
    @test all(i -> nonzero_length(H[i].B) == 0, 1:3)
    @test nonzero_length(H[4].B) == 1
    @test all(i -> nonzero_length(Hi[i].B) == 0, 1:2)
    @test nonzero_length(Hi[3].B) == 1

    # while the left virtual space is non-trivial everywhere but on the first site of
    # the finite chain, so `E` is present exactly where `B` is not
    @test size(H[1], 1) == 1
    @test all(i -> size(H[i], 1) > 1, 2:4)
    @test all(i -> size(Hi[i], 1) > 1, 1:3)

    # every site carries an on-site term, which is what forces the converting constructor
    @test all(i -> nonzero_length(H[i].D) == 1, 1:4)
    @test all(i -> nonzero_length(Hi[i].D) == 1, 1:3)
end

@testset "MPOHamiltonian derivatives: real operator, complex state" verbose = true begin
    D = 8
    L_inf, L_fin = 3, 4
    ψ_inf = InfiniteMPS(randn, ComplexF64, fill(ℂ^2, L_inf), fill(ℂ^D, L_inf))
    ψ_fin = FiniteMPS(randn, ComplexF64, L_fin, ℂ^2, ℂ^D)
    models = [
        "FiniteMPS, long-range" => (long_range_ising(Float64; L = L_fin), ψ_fin),
        "FiniteMPS, nearest-neighbour" => (transverse_field_ising(Float64; g = 4.0, L = L_fin), ψ_fin),
        "InfiniteMPS, long-range" => (long_range_ising_infinite(Float64; L = L_inf), ψ_inf),
        "InfiniteMPS, nearest-neighbour" => (repeat(transverse_field_ising(Float64; g = 4.0), 3), ψ_inf),
    ]

    @testset "$name" for (name, (H, ψ)) in models
        @test scalartype(H) <: Real
        @test scalartype(ψ) <: Complex

        # `complex(H)` takes the fast path, `H` the converting one: both must agree
        Hc = complex(H)
        @test scalartype(Hc) <: Complex
        envs = environments(ψ, H, ψ)
        envs_c = environments(ψ, Hc, ψ)
        @test expectation_value(ψ, H, envs) ≈ expectation_value(ψ, Hc, envs_c)

        L = length(ψ)
        bonds = isfinite(H) ? (1:(L - 1)) : (1:L)

        @testset "AC" begin
            for site in 1:L
                AC = ψ.AC[site]
                @test AC_hamiltonian(site, ψ, H, ψ, envs)(AC) ≈
                    AC_hamiltonian(site, ψ, Hc, ψ, envs_c)(AC)
            end
        end

        @testset "AC2" begin
            for site in bonds
                AC2 = _transpose_front(ψ.AC[site]) * _transpose_tail(ψ.AR[site + 1])
                @test AC2_hamiltonian(site, ψ, H, ψ, envs)(AC2) ≈
                    AC2_hamiltonian(site, ψ, Hc, ψ, envs_c)(AC2)
            end
        end

        @testset "C" begin
            for site in bonds
                C = ψ.C[site]
                @test C_hamiltonian(site, ψ, H, ψ, envs)(C) ≈
                    C_hamiltonian(site, ψ, Hc, ψ, envs_c)(C)
            end
        end
    end
end

@testset "FiniteMPS derivatives reproduce the expectation value" verbose = true begin
    # in mixed gauge the derivative operators contract everything but the center site(s),
    # so their expectation value is the full energy, independent of where we sit
    D = 8
    L = 10
    models = [
        "long-range" => long_range_ising(Float64; L = L),
        "nearest-neighbour" => transverse_field_ising(Float64; g = 4.0, L = L),
    ]

    @testset "$name" for (name, H) in models
        for T in (Float64, ComplexF64)
            ψ = normalize!(FiniteMPS(randn, T, L, ℂ^2, ℂ^D))
            envs = environments(ψ, H, ψ)
            E = expectation_value(ψ, H, envs)

            for site in 1:L
                AC = ψ.AC[site]
                @test dot(AC, AC_hamiltonian(site, ψ, H, ψ, envs)(AC)) ≈ E
            end
            for site in 1:(L - 1)
                AC2 = _transpose_front(ψ.AC[site]) * _transpose_tail(ψ.AR[site + 1])
                @test dot(AC2, AC2_hamiltonian(site, ψ, H, ψ, envs)(AC2)) ≈ E
            end
        end
    end
end

two_site_window(ψ, site) = _transpose_front(ψ.AC[site]) * _transpose_tail(ψ.AR[site + 1])

@testset "FiniteMPS derivatives follow changes to the state" verbose = true begin
    L = 6
    H1, H2 = transverse_field_ising(; g = 2.0, L), long_range_ising(Float64; g = 1.0, L)
    models = [
        "nearest-neighbour" => (H1, ℂ^3),
        "long-range" => (H2, ℂ^3),
        "three-site" => (three_site_ising(; L), ℂ^3),
        "planar" => (force_planar(three_site_ising(; L)), ℙ^3),
        "SU2" => (long_range_heisenberg(; L), Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1)),
        "FiniteMPO" => (FiniteMPO(three_site_ising(; L)), ℂ^3),
        "LazySum" => (LazySum([H1, MultipliedOperator(H2, 1.3)]), ℂ^3),
    ]

    @testset "$name" for (name, (H, V)) in models
        P = physicalspace(H isa LazySum ? first(H) : H, 1)
        ψ = FiniteMPS(randn, ComplexF64, L, P, V)
        envs = environments(ψ, H, ψ)
        for k in (nothing, 3, 1, L)
            isnothing(k) || (ψ.AC[k] = randn(scalartype(ψ), space(ψ.AC[k])))
            for site in (5, 1, 4, 2, 3)
                AC = ψ.AC[site]
                @test AC_hamiltonian(site, ψ, H, ψ, envs)(AC) ≈
                    AC_hamiltonian(site, ψ, H, ψ, envs; prepare = false)(AC)
                AC2 = two_site_window(ψ, site)
                @test AC2_hamiltonian(site, ψ, H, ψ, envs)(AC2) ≈
                    AC2_hamiltonian(site, ψ, H, ψ, envs; prepare = false)(AC2)
            end
        end
    end

    @testset "WindowMPS" begin
        H = force_planar(transverse_field_ising(; g = 2.0))
        ψ = WindowMPS(InfiniteMPS(randn, ComplexF64, [ℙ^2], [ℙ^3]), 4)
        Hw = WindowMPOHamiltonian(H, 1:4)
        envs = environments(ψ, Hw)
        for site in 1:3
            AC2 = two_site_window(ψ, site)
            @test AC2_hamiltonian(site, ψ, Hw, ψ, envs)(AC2) ≈
                AC2_hamiltonian(site, ψ, Hw, ψ, envs; prepare = false)(AC2)
        end
    end
end

@testset "FiniteMPS derivatives with different bra and ket" verbose = true begin
    L = 6
    models = [
        "nearest-neighbour" => (transverse_field_ising(; g = 2.0, L), ℂ^2, ℂ^3),
        "long-range" => (long_range_ising(Float64; g = 2.0, L), ℂ^2, ℂ^3),
        "three-site" => (three_site_ising(; L), ℂ^2, ℂ^3),
        "planar" => (force_planar(three_site_ising(; L)), ℙ^2, ℙ^3),
        "real" => (transverse_field_ising(Float64; g = 2.0, L), ℂ^2, ℂ^3),
        "fermionic" => (kitaev_model(ComplexF64, Trivial; L), Vect[FermionParity](0 => 2, 1 => 2), Vect[FermionParity](0 => 3, 1 => 3)),
        "SU2" => (long_range_heisenberg(; L), Rep[SU₂](0 => 2, 1 // 2 => 2), Rep[SU₂](0 => 3, 1 // 2 => 3)),
    ]

    @testset "$name" for (name, (H, Vbra, Vket)) in models
        T, P = scalartype(H), physicalspace(H, 1)
        bra = FiniteMPS(randn, T, L, P, Vbra)
        ket = FiniteMPS(randn, T, L, P, Vket)
        envs = environments(bra, H, ket)
        # dense MPOs make no assumptions about the bra and ket
        reference = environments(bra, FiniteMPO(H), ket)
        for site in 1:L
            AC = ket.AC[site]
            y = AC_hamiltonian(site, bra, FiniteMPO(H), ket, reference; prepare = false)(AC)
            @test AC_hamiltonian(site, bra, H, ket, envs; prepare = false)(AC) ≈ y
            @test AC_hamiltonian(site, bra, H, ket, envs)(AC) ≈ y
        end
        for site in 1:(L - 1)
            AC2 = two_site_window(ket, site)
            y = AC2_hamiltonian(site, bra, FiniteMPO(H), ket, reference; prepare = false)(AC2)
            @test AC2_hamiltonian(site, bra, H, ket, envs; prepare = false)(AC2) ≈ y
            @test AC2_hamiltonian(site, bra, H, ket, envs)(AC2) ≈ y
        end
    end
end

@testset "JordanMPO_C_Hamiltonian parity & edge cases" verbose = true begin
    L = 6
    models = [
        ("Trivial", Float64, heisenberg_XXX(Float64, Trivial; spin = 1 // 2, L), ℂ^2, ℂ^4, ℂ^3),
        ("Trivial Float32", Float32, heisenberg_XXX(Float32, Trivial; spin = 1 // 2, L), ℂ^2, ℂ^4, ℂ^3),
        (
            "U1Irrep", ComplexF64,
            heisenberg_XXX(ComplexF64, U1Irrep; spin = 1, L),
            U1Space(-1 => 1, 0 => 1, 1 => 1),
            U1Space(-1 => 2, 0 => 3, 1 => 2),
            U1Space(-1 => 1, 0 => 3, 1 => 1),
        ),
        (
            "SU2Irrep", Float64,
            long_range_heisenberg(Float64; L),
            Rep[SU₂](1 // 2 => 1),
            Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1),
            Rep[SU₂](0 => 1, 1 // 2 => 2, 1 => 1),
        ),
        (
            "FermionParity", ComplexF64,
            kitaev_model(ComplexF64, Trivial; L),
            Vect[FermionParity](0 => 1, 1 => 1),
            Vect[FermionParity](0 => 2, 1 => 2),
            Vect[FermionParity](0 => 3, 1 => 3),
        ),
    ]

    @testset "$label" for (label, T, H, P, Vbra, Vket) in models
        tol = real(T) === Float32 ? 1.0f-5 : 1.0e-12
        ψ = FiniteMPS(randn, T, L, P, Vket)
        envs = environments(ψ, H, ψ; storage = MPSKit.MemoryStorage())
        H_dense = FiniteMPO(H)
        envs_dense = environments(ψ, H_dense, ψ; storage = MPSKit.MemoryStorage())

        # Same-state across all bonds including boundary sites 0, 1, L-1, L
        for pos in (0, 1, 2, L - 1, L)
            GL_pos = MPSKit.leftenv(envs, pos + 1, ψ)
            GR_pos = MPSKit.rightenv(envs, pos, ψ)
            Hc_p = MPSKit.prepare_operator!!(MPSKit.JordanMPO_C_Hamiltonian(GL_pos, GR_pos; samestate = true))
            Hc_r = MPSKit.JordanMPO_C_Hamiltonian(GL_pos, GR_pos; samestate = true)
            Hc_disp = C_hamiltonian(pos, ψ, H, ψ, envs; prepare = true)
            Hc_ref = C_hamiltonian(pos, ψ, H_dense, ψ, envs_dense; prepare = false)
            if length(GL_pos) <= 2 || length(GL_pos) >= 8
                @test Hc_disp isa MPSKit.JordanMPO_C_Hamiltonian
            else
                @test Hc_disp isa MPSKit.PrecomputedCDerivative
            end
            x = pos == 0 ? randn(T, left_virtualspace(ψ, 1) ← left_virtualspace(ψ, 1)) :
                pos == L ? randn(T, right_virtualspace(ψ, L) ← right_virtualspace(ψ, L)) :
                ψ.C[pos]
            y_ref = Hc_ref(x)
            @test Hc_p(x) ≈ y_ref rtol = tol atol = tol
            @test Hc_r(x) ≈ y_ref rtol = tol atol = tol
            @test Hc_disp(x) ≈ y_ref rtol = tol atol = tol

            scratch = MPSKit.BufferAllocator()
            MPSKit.apply_into_scratch(Hc_p, x, scratch)
            empty!(scratch)
            y_scr = MPSKit.apply_into_scratch(Hc_p, x, scratch)
            @test y_scr ≈ y_ref rtol = tol atol = tol
            @test MPSKit.in_scratch(y_scr, scratch)
        end

        # Different bra and ket (non-identity GL[1] and GR[end])
        bra = FiniteMPS(randn, T, L, P, Vbra)
        envs_bk = environments(bra, H, ψ; storage = MPSKit.MemoryStorage())
        envs_bk_dense = environments(bra, H_dense, ψ; storage = MPSKit.MemoryStorage())
        for pos in (0, 1, L ÷ 2, L - 1, L)
            GL_bk = MPSKit.leftenv(envs_bk, pos + 1, bra)
            GR_bk = MPSKit.rightenv(envs_bk, pos, bra)
            Hc_bk = MPSKit.prepare_operator!!(MPSKit.JordanMPO_C_Hamiltonian(GL_bk, GR_bk; samestate = false))
            Hc_bk_raw = MPSKit.JordanMPO_C_Hamiltonian(GL_bk, GR_bk; samestate = false)
            Hc_bk_disp = C_hamiltonian(pos, bra, H, ψ, envs_bk; prepare = true)
            Hc_bk_ref = C_hamiltonian(pos, bra, H_dense, ψ, envs_bk_dense; prepare = false)
            x_bk = pos == 0 ? randn(T, left_virtualspace(ψ, 1) ← left_virtualspace(ψ, 1)) :
                pos == L ? randn(T, right_virtualspace(ψ, L) ← right_virtualspace(ψ, L)) :
                ψ.C[pos]
            y_bk_ref = Hc_bk_ref(x_bk)
            @test Hc_bk(x_bk) ≈ y_bk_ref rtol = tol atol = tol
            @test Hc_bk_raw(x_bk) ≈ y_bk_ref rtol = tol atol = tol
            @test Hc_bk_disp(x_bk) ≈ y_bk_ref rtol = tol atol = tol
        end

        # Non-trivial / non-zero boundary environments via direct constructor
        GL_rand = copy(MPSKit.leftenv(envs_bk, 3, ψ))
        GR_rand = copy(MPSKit.rightenv(envs_bk, 2, ψ))
        for b in 1:length(GL_rand)
            GL_rand[b] = randn(T, space(GL_rand[b]))
            GR_rand[b] = randn(T, space(GR_rand[b]))
        end
        H_direct = MPSKit.prepare_operator!!(
            MPSKit.JordanMPO_C_Hamiltonian(GL_rand, GR_rand; samestate = false)
        )
        H_direct_ref = MPSKit.MPO_C_Hamiltonian(GL_rand, GR_rand)
        x_d = randn(T, space(ψ.C[2]))
        @test H_direct(x_d) ≈ H_direct_ref(x_d) rtol = tol atol = tol
    end

    # D_w == 2 (zero bulk channels) onsite Hamiltonian
    @testset "Onsite-only D_w == 2" begin
        Z = TensorMap(ComplexF64[1 0; 0 -1], ℂ^2 ← ℂ^2)
        H_onsite = FiniteMPOHamiltonian(fill(ℂ^2, 4), i => Z for i in 1:4)
        ψ_o = FiniteMPS(randn, ComplexF64, 4, ℂ^2, ℂ^4)
        envs_o = environments(ψ_o, H_onsite, ψ_o; storage = MPSKit.MemoryStorage())
        envs_o_ref = environments(ψ_o, FiniteMPO(H_onsite), ψ_o; storage = MPSKit.MemoryStorage())
        Hc_o = C_hamiltonian(2, ψ_o, H_onsite, ψ_o, envs_o; prepare = true)
        @test Hc_o isa MPSKit.JordanMPO_C_Hamiltonian
        @test ismissing(Hc_o.A)
        @test Hc_o(ψ_o.C[2]) ≈ C_hamiltonian(2, ψ_o, FiniteMPO(H_onsite), ψ_o, envs_o_ref)(ψ_o.C[2]) rtol = 1.0e-12
    end

    # WindowMPS and InfiniteMPS C_hamiltonian + TDVP parity
    @testset "WindowMPS & InfiniteMPS & TDVP parity" begin
        H_inf = heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1 // 2)
        ψ_inf = InfiniteMPS([Rep[SU₂](1 // 2 => 1)], [Rep[SU₂](0 => 2, 1 // 2 => 2)])
        envs_inf = environments(ψ_inf, H_inf, ψ_inf; storage = MPSKit.MemoryStorage())
        GL_i = MPSKit.leftenv(envs_inf, 2, ψ_inf)
        GR_i = MPSKit.rightenv(envs_inf, 1, ψ_inf)
        Hc_inf = MPSKit.prepare_operator!!(MPSKit.JordanMPO_C_Hamiltonian(GL_i, GR_i; samestate = true))
        @test Hc_inf(ψ_inf.C[1]) ≈ MPSKit.MPO_C_Hamiltonian(GL_i, GR_i)(ψ_inf.C[1]) rtol = 1.0e-12

        H_w_base = force_planar(transverse_field_ising(; g = 2.0))
        ψ_w = WindowMPS(InfiniteMPS(randn, ComplexF64, [ℙ^2], [ℙ^3]), 4)
        Hw = WindowMPOHamiltonian(H_w_base, 1:4)
        envs_w = environments(ψ_w, Hw; storage = MPSKit.MemoryStorage())
        for site in 1:3
            GL_w = MPSKit.leftenv(envs_w, site + 1, ψ_w)
            GR_w = MPSKit.rightenv(envs_w, site, ψ_w)
            Hc_w = MPSKit.prepare_operator!!(MPSKit.JordanMPO_C_Hamiltonian(GL_w, GR_w; samestate = true))
            @test Hc_w(ψ_w.C[site]) ≈ MPSKit.MPO_C_Hamiltonian(GL_w, GR_w)(ψ_w.C[site]) rtol = 1.0e-12
        end

        # TDVP parity vs FiniteMPO across symmetries
        for (H_t, P_t, D_t) in (
                (heisenberg_XXX(ComplexF64, Trivial; spin = 1 // 2, L = 6), ℂ^2, ℂ^4),
                (heisenberg_XXX(ComplexF64, U1Irrep; spin = 1, L = 6), U1Space(-1 => 1, 0 => 1, 1 => 1), U1Space(-1 => 2, 0 => 3, 1 => 2)),
                (heisenberg_XXX(ComplexF64, SU2Irrep; spin = 1 // 2, L = 6), Rep[SU₂](1 // 2 => 1), Rep[SU₂](0 => 2, 1 // 2 => 2)),
                (kitaev_model(ComplexF64, Trivial; L = 6), Vect[FermionParity](0 => 1, 1 => 1), Vect[FermionParity](0 => 2, 1 => 2)),
            )
            ψ0 = FiniteMPS(randn, ComplexF64, 6, P_t, D_t)
            ψ_j, _ = timestep(copy(ψ0), H_t, 0.0, 0.05, TDVP())
            ψ_m, _ = timestep(copy(ψ0), FiniteMPO(H_t), 0.0, 0.05, TDVP())
            @test abs(dot(ψ_j, ψ_m)) ≈ norm(ψ_j) * norm(ψ_m) rtol = 1.0e-10
        end
    end
end
