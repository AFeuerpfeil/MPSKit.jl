println("
----------------------------
|   Krylov routing tests   |
----------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: BufferAllocator, DefaultAllocator, DefaultBackend, in_scratch,
    _KrylovRawOp, _RoutableMPSOp, _can_graph_capture, _supports_scratch_output,
    _operator_allocator, _eval_t, _unwrap_krylov_vec, detach_scratch,
    DerivativeOrMultiplied
using TensorKit
using TensorOperations
using KrylovKit
using Aqua
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

struct _OffsetTestVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_OffsetTestVec) = size(v.data)
Base.axes(v::_OffsetTestVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_OffsetTestVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_OffsetTestVec, val, i::Int) = (v.data[i + 1] = val; v)
Base.similar(v::_OffsetTestVec, ::Type{S}, dims::Tuple{Base.OneTo{Int}}) where {S} =
    _OffsetTestVec(Vector{S}(undef, length(dims[1])))
Base.similar(v::_OffsetTestVec, ::Type{S}, axs::Tuple{UnitRange{Int}}) where {S} =
    _OffsetTestVec(Vector{S}(undef, length(axs[1])))

struct _RoutingTestHermitianOp{M <: TensorMap} <: MPSKit.DerivativeOperator
    mat::M
end
(op::_RoutingTestHermitianOp)(x::TensorMap) = op.mat * x
(op::_RoutingTestHermitianOp)(x::TensorMap, flag::Val{false}) = op.mat * x
(op::_RoutingTestHermitianOp)(x::TensorMap, flag::Val{true}) = op.mat' * x
MPSKit.VectorInterface.scalartype(::Type{_RoutingTestHermitianOp{M}}) where {M} =
    MPSKit.VectorInterface.scalartype(M)

@testset "Zero-overhead Krylov routing & ambiguity/piracy checks" begin
    @testset "Ambiguities & Piracies" begin
        ambs = filter(
            a -> any(m -> m.module === MPSKit, a) && any(m -> m.module === KrylovKit, a),
            Test.detect_ambiguities(MPSKit, KrylovKit),
        )
        @test isempty(ambs)
        Aqua.test_piracies(MPSKit)
    end

    rng = MersenneTwister(2027)
    L = 4
    H = heisenberg_XXX(ComplexF64, Trivial; spin = 1 // 2, L)
    H_mpo = FiniteMPO(H)
    ψ = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^8)
    envs = environments(ψ, H, ψ; storage = MPSKit.MemoryStorage())
    envs_mpo = environments(ψ, H_mpo, ψ; storage = MPSKit.MemoryStorage())
    buf = BufferAllocator()

    Hc = MPSKit.C_hamiltonian(2, ψ, H_mpo, ψ, envs_mpo; allocator = buf)
    Hac = MPSKit.AC_hamiltonian(2, ψ, H_mpo, ψ, envs_mpo; allocator = buf)
    Hac2 = MPSKit.AC2_hamiltonian(2, ψ, H, ψ, envs; allocator = buf)
    @test Hc isa MPSKit.PrecomputedCDerivative
    @test Hac isa MPSKit.PrecomputedACDerivative
    @test Hac2 isa MPSKit.JordanMPO_AC2_Hamiltonian
    @test Hc isa _RoutableMPSOp
    @test Hac isa _RoutableMPSOp
    @test Hac2 isa _RoutableMPSOp

    c0 = copy(ψ.C[2])
    ac0 = copy(ψ.AC[2])
    ac2_0 = MPSKit.AC2(ψ, 2; kind = :ACAR)

    @testset "CPU compile-time dead-code elimination & 0-byte routing overhead" begin
        @test !_can_graph_capture(typeof(Hc), typeof(c0))
        @test !_can_graph_capture(typeof(Hac), typeof(ac0))
        @test !_can_graph_capture(typeof(Hac2), typeof(ac2_0))
        @test (@allocated _can_graph_capture(typeof(Hc), typeof(c0))) == 0

        # Numeric array fast paths & Vector{TensorMap} zero-alloc pass-through
        v_num = [1.0, 2.0, 3.0]
        v_tm = [copy(c0), copy(c0)]
        @test _unwrap_krylov_vec(v_num) === v_num
        @test detach_scratch(v_num, buf) === v_num
        @test _unwrap_krylov_vec(v_tm) === v_tm
        @test detach_scratch(v_tm, buf) === v_tm
        @test (@allocated _unwrap_krylov_vec(v_num)) == 0
        @test (@allocated detach_scratch(v_num, buf)) == 0
        @test (@allocated _unwrap_krylov_vec(v_tm)) == 0
        @test (@allocated detach_scratch(v_tm, buf)) == 0

        # Heterogeneous & non-1-based AbstractVector handling in `_map_krylov_result` / `detach_scratch`
        c0_scr = TensorOperations.tensoralloc(typeof(c0), space(c0), Val(true), buf)
        copy!(c0_scr, c0)
        @test in_scratch(c0_scr, buf)
        try
            het1 = Any[nothing, c0_scr]
            out1 = detach_scratch(het1, buf)
            @test out1[1] === nothing && out1[2] ≈ c0 && !in_scratch(out1[2], buf)

            het2 = Any[c0_scr, nothing]
            out2 = detach_scratch(het2, buf)
            @test out2[1] ≈ c0 && !in_scratch(out2[1], buf) && out2[2] === nothing

            het3 = Any[nothing, c0_scr, "tag"]
            out3 = detach_scratch(het3, buf)
            @test out3[1] === nothing && out3[2] ≈ c0 && !in_scratch(out3[2], buf) && out3[3] == "tag"

            het4 = Union{Nothing, typeof(c0)}[nothing, c0_scr]
            out4 = detach_scratch(het4, buf)
            @test out4[1] === nothing && out4[2] ≈ c0 && !in_scratch(out4[2], buf)

            # Offset 0-based AbstractVector (both homogeneous type-changing and heterogeneous)
            ov = _OffsetTestVec(Any[nothing, c0_scr])
            out_ov = detach_scratch(ov, buf)
            @test axes(out_ov) == (0:1,)
            @test out_ov[0] === nothing && out_ov[1] ≈ c0 && !in_scratch(out_ov[1], buf)

            ov_hom = _OffsetTestVec([copy(c0), c0_scr])
            out_ov_hom = detach_scratch(ov_hom, buf)
            @test axes(out_ov_hom) == (0:1,)
            @test out_ov_hom[0] === ov_hom[0] && out_ov_hom[1] ≈ c0 && !in_scratch(out_ov_hom[1], buf)

            # Type-changing map on 0-based AbstractVector
            ov_map = _OffsetTestVec(Any[nothing, :a])
            out_ov_map = MPSKit._map_krylov_result(x -> x isa Symbol ? string(x) : x, ov_map)
            @test axes(out_ov_map) == (0:1,) && out_ov_map[0] === nothing && out_ov_map[1] == "a"
        finally
            TensorOperations.tensorfree!(c0_scr, buf)
            empty!(buf)
        end

        # Exact-match allocation parity between raw KrylovKit and routed KrylovKit on CPU
        Hc_def = MPSKit.C_hamiltonian(2, ψ, H_mpo, ψ, envs_mpo; allocator = DefaultAllocator())
        alg_exp = KrylovKit.Lanczos(; tol = 1e-10, krylovdim = 8, maxiter = 1)
        raw_op = _KrylovRawOp(Hc_def)
        # Warmup
        y_raw, _ = KrylovKit.exponentiate(raw_op, -0.05im, c0, alg_exp)
        y_routed, _ = KrylovKit.exponentiate(Hc_def, -0.05im, c0, alg_exp)
        @test y_routed ≈ y_raw rtol = 1e-12

        a_raw = @allocated KrylovKit.exponentiate(raw_op, -0.05im, c0, alg_exp)
        a_routed = @allocated KrylovKit.exponentiate(Hc_def, -0.05im, c0, alg_exp)
        @test a_routed <= a_raw

        # Scratch routing saves allocations relative to DefaultAllocator
        y_scr, _ = KrylovKit.exponentiate(Hc, -0.05im, c0, alg_exp)
        @test y_scr ≈ y_raw rtol = 1e-12
        a_scr = @allocated KrylovKit.exponentiate(Hc, -0.05im, c0, alg_exp)
        @test a_scr <= a_raw
    end

    @testset "@inferred across KrylovKit solvers & MPSKit wrappers" begin
        alg_lan = KrylovKit.Lanczos(; tol = 1e-10, krylovdim = 10, maxiter = 5)
        alg_arn = KrylovKit.Arnoldi(; tol = 1e-10, krylovdim = 10, maxiter = 5)
        alg_gmres = KrylovKit.GMRES(; tol = 1e-10, krylovdim = 10, maxiter = 5)
        alg_bicg = KrylovKit.BiCGStab(; tol = 1e-10, maxiter = 20)
        alg_cg = KrylovKit.CG(; tol = 1e-10, maxiter = 20)

        # eigsolve (Lanczos, Arnoldi, BlockLanczos)
        vals_l, vecs_l, _ = @inferred KrylovKit.eigsolve(Hc, c0, 1, :SR, alg_lan)
        vals_a, vecs_a, _ = @inferred KrylovKit.eigsolve(Hc, c0, 1, :SR, alg_arn)
        @test vals_l[1] ≈ vals_a[1] rtol = 1e-10
        @test !in_scratch(vecs_l[1], buf)

        c1 = randn(rng, ComplexF64, space(c0))
        blk = KrylovKit.Block([copy(c0), c1])
        alg_blk = KrylovKit.BlockLanczos(; tol = 1e-8, krylovdim = 12, maxiter = 5)
        vals_b, vecs_b, _ = @inferred KrylovKit.eigsolve(Hc, blk, 1, :SR, alg_blk)
        @test vals_b[1] ≈ vals_l[1] rtol = 1e-8
        @test !in_scratch(vecs_b[1], buf)

        # schursolve (Arnoldi)
        TT, vecs_s, vals_s, _ = @inferred KrylovKit.schursolve(Hc, c0, 1, :SR, alg_arn)
        @test vals_s[1] ≈ vals_l[1] rtol = 1e-10
        @test !in_scratch(vecs_s[1], buf)

        # exponentiate & expintegrator (Lanczos, Arnoldi)
        y_el, _ = @inferred KrylovKit.exponentiate(Hc, -0.05im, c0, alg_lan)
        y_ea, _ = @inferred KrylovKit.exponentiate(Hc, -0.05im, c0, alg_arn)
        @test y_el ≈ y_ea rtol = 1e-10
        @test !in_scratch(y_el, buf)

        y_eil, _ = @inferred KrylovKit.expintegrator(Hc, -0.05im, (c0, 0.1 * c1), alg_lan)
        y_eia, _ = @inferred KrylovKit.expintegrator(Hc, -0.05im, (c0, 0.1 * c1), alg_arn)
        @test y_eil ≈ y_eia rtol = 1e-10
        @test !in_scratch(y_eil, buf)

        # linsolve (GMRES, BiCGStab, CG)
        shift = 50.0
        x_gm, info_gm = @inferred KrylovKit.linsolve(Hc, c0, c0, alg_gmres, shift, -1.0)
        x_bi, info_bi = @inferred KrylovKit.linsolve(Hc, c0, c0, alg_bicg, shift, -1.0)
        x_cg, info_cg = @inferred KrylovKit.linsolve(Hc, c0, c0, alg_cg, shift, -1.0)
        @test info_gm.converged == 1 && info_bi.converged == 1 && info_cg.converged == 1
        @test x_gm ≈ x_bi rtol = 1e-8
        @test x_gm ≈ x_cg rtol = 1e-8
        @test !in_scratch(x_gm, buf) && !in_scratch(x_bi, buf) && !in_scratch(x_cg, buf)

        # lssolve (LSMR)
        M_pos = randn(rng, ComplexF64, space(c0))
        M_pos = M_pos * M_pos' + 2.0 * id(space(c0).codomain)
        op_ls = _RoutingTestHermitianOp(M_pos)
        alg_lsmr = KrylovKit.LSMR(; tol = 1e-10, maxiter = 30)
        x_ls, info_ls = @inferred KrylovKit.lssolve(op_ls, c0, alg_lsmr)
        @test info_ls.converged == 1
        @test M_pos * x_ls ≈ c0 rtol = 1e-8

        # fixedpoint, integrate, linsolve_scratch
        λ_fp, v_fp, _ = @inferred MPSKit.fixedpoint(Hac, ac0, :SR, alg_lan, buf)
        @test !in_scratch(v_fp, buf)
        y_int = @inferred MPSKit.integrate(Hac, ac0, 0.0, 0.05, alg_lan, buf)
        @test !in_scratch(y_int, buf)
        x_lss, info_lss = @inferred MPSKit.linsolve_scratch(Hc, c0, c0, alg_gmres, shift, -1.0, buf)
        @test info_lss.converged == 1
        @test x_lss ≈ x_gm rtol = 1e-8
        @test !in_scratch(x_lss, buf)
    end

    _fast_tests || @testset "TimedOperator, LazySum _eval_t, TransferMatrix, LinearCombination & Fix1/Fix2" begin
        alg_lan = KrylovKit.Lanczos(; tol = 1e-10, krylovdim = 10, maxiter = 5)
        alg_arn = KrylovKit.Arnoldi(; tol = 1e-10, krylovdim = 10, maxiter = 5)
        alg_gmres = KrylovKit.GMRES(; tol = 1e-10, krylovdim = 10, maxiter = 5)

        # TimedOperator + UntimedOperator + LazySum{DerivativeOrMultiplied}
        t_op = MultipliedOperator(Hac, t -> 1.0 + 0.5 * cos(t))
        u_op = MultipliedOperator(Hac, 0.25)
        Hac_unprep = MPSKit.AC_hamiltonian(2, ψ, H_mpo, ψ, envs_mpo; prepare = false)
        ls_hom = LazySum{DerivativeOrMultiplied}([t_op, Hac])
        ls_het = LazySum{DerivativeOrMultiplied}([t_op, Hac_unprep])

        ev_t = _eval_t(t_op, 0.3)
        ev_u = _eval_t(u_op, 0.3)
        ev_hom = _eval_t(ls_hom, 0.3)
        ev_het = _eval_t(ls_het, 0.3)
        @test ev_t isa MultipliedOperator{<:MPSKit.DerivativeOperator, Float64}
        @test ev_u === u_op
        @test ev_hom isa LazySum{<:DerivativeOrMultiplied}
        @test ev_het isa LazySum{<:DerivativeOrMultiplied}
        @test ev_hom isa _RoutableMPSOp
        @test ev_het isa _RoutableMPSOp

        y_hom = MPSKit.integrate(ls_hom, ac0, 0.2, 0.1, alg_arn)
        y_het = MPSKit.integrate(ls_het, ac0, 0.2, 0.1, alg_arn)
        @test y_hom ≈ y_het rtol = 1e-11

        # LinearCombination (1, 2, and 3 terms, `*` and functor call, inferred)
        lc1 = MPSKit.LinearCombination((Hac,), (0.7,))
        lc = MPSKit.LinearCombination((Hac, Hac_unprep), (0.6, 0.4))
        lc3 = MPSKit.LinearCombination((Hac, Hac_unprep, Hac), (0.5, 0.3, 0.2))
        @test lc isa _RoutableMPSOp
        @test @inferred(lc1 * ac0) ≈ 0.7 * (Hac * ac0)
        @test @inferred(lc1(ac0)) ≈ 0.7 * Hac(ac0)
        @test @inferred(lc * ac0) ≈ 0.6 * (Hac * ac0) + 0.4 * (Hac_unprep * ac0)
        @test @inferred(lc(ac0)) ≈ 0.6 * Hac(ac0) + 0.4 * Hac_unprep(ac0)
        @test @inferred(lc3 * ac0) ≈ 0.7 * (Hac * ac0) + 0.3 * (Hac_unprep * ac0)
        @test @inferred(lc3(ac0)) ≈ 0.7 * Hac(ac0) + 0.3 * Hac_unprep(ac0)
        x_lc, info_lc = KrylovKit.linsolve(lc, ac0, ac0, alg_gmres, 50.0, -1.0)
        @test info_lc.converged == 1

        # TransferMatrix & RegTransferMatrix
        ψ_inf = InfiniteMPS([ℂ^2], [ℂ^4])
        tm = MPSKit.TransferMatrix(ψ_inf.AL, ψ_inf.AL; allocator = buf)
        reg_tm = MPSKit.regularize(tm, l_LL(ψ_inf), r_LL(ψ_inf))
        @test tm isa _RoutableMPSOp
        @test reg_tm isa _RoutableMPSOp
        @test _operator_allocator(tm) === buf
        @test _operator_allocator(reg_tm) === buf
        vals_tm, _, _ = KrylovKit.eigsolve(tm, copy(ψ_inf.C[1]), 1, :LM, alg_arn)
        @test abs(vals_tm[1]) ≈ 1.0 rtol = 1e-8
        x_reg, info_reg = KrylovKit.linsolve(reg_tm, copy(ψ_inf.C[1]), copy(ψ_inf.C[1]), alg_gmres, 1.0, -0.5)
        @test info_reg.converged == 1

        # Explicit scratch::BufferAllocator override on DefaultAllocator operator
        Hac_def = MPSKit.AC_hamiltonian(2, ψ, H_mpo, ψ, envs_mpo; allocator = DefaultAllocator())
        @test _operator_allocator(Hac_def) isa DefaultAllocator
        buf_explicit = BufferAllocator()
        _, v_exp, _ = MPSKit.fixedpoint(Hac_def, ac0, :SR, alg_lan, buf_explicit)
        @test !in_scratch(v_exp, buf_explicit)
        @test buf_explicit.max_offset > 0

        buf_int = BufferAllocator()
        y_exp_int = MPSKit.integrate(Hac_def, ac0, 0.0, 0.05, alg_lan, buf_int)
        @test !in_scratch(y_exp_int, buf_int)
        @test buf_int.max_offset > 0

        # Non-_RoutableMPSOp callables (Base.Fix1 and Base.Fix2)
        T_mat = ψ.C[2] * ψ.C[2]'
        vals_f1, _, _ = MPSKit.fixedpoint(Base.Fix1(*, T_mat), copy(c0), :LM, alg_arn)
        @test length(vals_f1) >= 1
        y_f2 = MPSKit.integrate((v, t) -> (1 + t) * Hac_def(v), ac0, 0.0, 0.05, alg_arn)
        @test norm(y_f2) ≈ norm(ac0) rtol = 1e-8

        # JordanMPO cached halves reuse pre-permuted tensors (non-missing, heap-backed) across assemblies
        H_lr = long_range_heisenberg(ComplexF64, Trivial; L = 6)
        ψ_lr = FiniteMPS(randn, ComplexF64, 6, ℂ^2, ℂ^4)
        envs_lr = environments(ψ_lr, H_lr, ψ_lr; storage = MPSKit.MemoryStorage())
        Hac_j1 = MPSKit.AC_hamiltonian(2, ψ_lr, H_lr, ψ_lr, envs_lr; allocator = buf)
        Hac_j2 = MPSKit.AC_hamiltonian(2, ψ_lr, H_lr, ψ_lr, envs_lr; allocator = buf)
        @test !ismissing(Hac_j1._C_perm) && !in_scratch(Hac_j1._C_perm, buf) && Hac_j1._C_perm === Hac_j2._C_perm
        Hac2_j1 = MPSKit.AC2_hamiltonian(2, ψ_lr, H_lr, ψ_lr, envs_lr; allocator = buf)
        Hac2_j2 = MPSKit.AC2_hamiltonian(2, ψ_lr, H_lr, ψ_lr, envs_lr; allocator = buf)
        @test !ismissing(Hac2_j1._CA_perm) && !in_scratch(Hac2_j1._CA_perm, buf) && Hac2_j1._CA_perm === Hac2_j2._CA_perm
        @test !ismissing(Hac2_j1._AB_perm) && !in_scratch(Hac2_j1._AB_perm, buf) && Hac2_j1._AB_perm === Hac2_j2._AB_perm
    end
end
