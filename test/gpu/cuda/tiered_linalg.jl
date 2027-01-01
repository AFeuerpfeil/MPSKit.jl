using Test
using LinearAlgebra
using Random
using Adapt
using CUDA
using TensorKit
using TensorOperations
using BlockTensorKit
using MatrixAlgebraKit
using MatrixAlgebraKit: TruncatedAlgorithm, DefaultAlgorithm, Householder, Jacobi, PolarViaSVD,
    truncrank, trunctol, notrunc, svd_trunc!, svd_trunc, svd_trunc_no_error!,
    left_orth!, right_orth!, left_orth, right_orth
using MPSKit
using MPSKit: TieredGPUSVD, TieredGPUQR, _resolve_svd_alg, _resolve_orth_alg

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

_make_test_spaces() = (
    ("Trivial", ComplexSpace(6) ⊗ ComplexSpace(5) ← ComplexSpace(4) ⊗ ComplexSpace(7)),
    ("U1Irrep", (U1Space(-1 => 2, 0 => 3, 1 => 2) ⊗ U1Space(-1 => 2, 0 => 2, 1 => 2)) ← (U1Space(-1 => 2, 0 => 3, 1 => 2) ⊗ U1Space(-1 => 2, 0 => 2, 1 => 2))),
    ("SU2Irrep", (SU2Space(0 => 2, 1 // 2 => 3, 1 => 2) ⊗ SU2Space(1 // 2 => 2)) ← (SU2Space(0 => 2, 1 // 2 => 3, 1 => 2) ⊗ SU2Space(1 // 2 => 2))),
)
_make_large_gram_space(s) = s == "Trivial" ? (ComplexSpace(40) ← ComplexSpace(56)) :
    s == "U1Irrep" ? (U1Space(-1 => 20, 0 => 40, 1 => 12, 2 => 10) ← U1Space(-1 => 24, 0 => 48, 1 => 16, 2 => 14)) :
    (SU2Space(0 => 16, 1 // 2 => 40, 1 => 20, 3 // 2 => 8) ← SU2Space(0 => 20, 1 // 2 => 48, 1 => 24, 3 // 2 => 10))
_make_tall_space(s) = s == "Trivial" ? (ComplexSpace(64) ← ComplexSpace(40)) :
    s == "U1Irrep" ? (U1Space(-1 => 36, 0 => 48, 1 => 36) ← U1Space(-1 => 20, 0 => 36, 1 => 20)) :
    (SU2Space(0 => 40, 1 // 2 => 44, 1 => 36) ← SU2Space(0 => 24, 1 // 2 => 36, 1 => 20))
_make_wide_space(s) = s == "Trivial" ? (ComplexSpace(40) ← ComplexSpace(64)) :
    s == "U1Irrep" ? (U1Space(-1 => 20, 0 => 36, 1 => 20) ← U1Space(-1 => 36, 0 => 48, 1 => 36)) :
    (SU2Space(0 => 24, 1 // 2 => 36, 1 => 20) ← SU2Space(0 => 40, 1 // 2 => 44, 1 => 36))
_rand_cpu_tensor(rng, T, W) = (t = TensorMap{T}(undef, W); randn!(rng, t.data); t)
_check_pos_diag(M, tol) = for (_, b) in blocks(M), j in 1:min(size(b)...)
    @test real(b[j, j]) >= -tol && abs(imag(b[j, j])) <= tol
end
_to_host_tm(t) = TensorMap(Array(t.data), space(t))
_to_host_diag(d) = DiagonalTensorMap(Array(d.data), d.domain)
_to_host_any(t::TensorKit.AdjointTensorMap) = adjoint(_to_host_any(parent(t)))
_to_host_any(t::DiagonalTensorMap) = _to_host_diag(t)
_to_host_any(t::TensorMap) = _to_host_tm(t)
_svd_svs_sorted(S) = sort!([Float64(abs(v)) for (_, b) in blocks(S) for v in diag(b)]; rev = true)

function _make_spec_mat(rng, ::Type{T}, m::Int, n::Int, kind::Symbol) where {T}
    T64 = T <: Complex ? ComplexF64 : Float64
    p = min(m, n)
    if kind === :well_cond
        return randn(rng, T, m, n)
    elseif kind === :decay_1e8 || kind === :decay_1e12
        exp_max = kind === :decay_1e8 ? -8.0 : -12.0
        M64 = zeros(T64, m, n)
        for i in 1:p
            M64[i, i] = T64(10.0^(exp_max * (i - 1) / max(p - 1, 1)))
        end
        for k in 1:2:(p - 1)
            c, s = cos(0.37 * k), sin(0.37 * k)
            ph = T64 <: Complex ? cis(0.53 * k) : one(T64)
            G = T64[c -s * ph; s * conj(ph) c]
            M64[k:(k + 1), k:(k + 1)] = G * M64[k:(k + 1), k:(k + 1)] * G'
        end
        A = T.(M64[randperm(rng, m), randperm(rng, n)])
        dr = T <: Complex ? T.(cis.(2pi .* rand(rng, m))) : T.(rand(rng, (-one(real(T)), one(real(T))), m))
        dc = T <: Complex ? T.(cis.(2pi .* rand(rng, n))) : T.(rand(rng, (-one(real(T)), one(real(T))), n))
        return Diagonal(dr) * A * Diagonal(dc)
    elseif kind === :rank0
        return zeros(T, m, n)
    elseif kind === :rank1
        return randn(rng, T, m, 1) * randn(rng, T, 1, n)
    else # :rank_half
        r = max(1, p ÷ 2)
        u = Matrix(qr!(randn(rng, T64, m, r)).Q)
        v = Matrix(qr!(randn(rng, T64, n, r)).Q)
        return T.(u * Diagonal(10.0 .^ range(0.0, -3.0; length = r)) * v')
    end
end

function _make_graded_tensor(rng, ::Type{T}, W) where {T}
    T64 = T <: Complex ? ComplexF64 : Float64
    t64 = TensorMap{T64}(undef, W)
    for (idx, (_, b)) in enumerate(blocks(t64))
        m, n = size(b); k = min(m, n)
        Q1 = Matrix(qr(randn(rng, T64, m, k)).Q)
        Q2 = Matrix(qr(randn(rng, T64, n, k)).Q)
        # Distinct per-sector scale prevents artificial exact inter-sector ties at `truncrank` cutoffs
        scale = 1.0 / (1.0 + 0.13 * (idx - 1))
        sv = k == 1 ? [scale] : scale .* (10.0 .^ range(0.0, -5.0; length = k))
        copyto!(b, Q1 * Diagonal(sv) * Q2')
    end
    t = T === T64 ? t64 : TensorMap(T.(t64.data), W)
    t_as64 = T === T64 ? t64 : TensorMap(T64.(t.data), W)
    return t, t_as64
end

function _heisenberg_two_site(::Type{T}, ::Type{Trivial}) where {T}
    P = ComplexSpace(2)
    h = zeros(T, 2, 2, 2, 2)
    # S⋅S = Sx⊗Sx + Sy⊗Sy + Sz⊗Sz (spin-1/2)
    h[1, 1, 1, 1] = T(0.25); h[2, 2, 2, 2] = T(0.25)
    h[1, 2, 1, 2] = T(-0.25); h[2, 1, 2, 1] = T(-0.25)
    h[1, 2, 2, 1] = T(0.5); h[2, 1, 1, 2] = T(0.5)
    return P, TensorMap(h, P ⊗ P ← P ⊗ P)
end

function _heisenberg_two_site(::Type{T}, ::Type{U1Irrep}) where {T}
    P = U1Space(-1 // 2 => 1, 1 // 2 => 1)
    h = zeros(T, P ⊗ P ← P ⊗ P)
    block(h, U1Irrep(1)) .= T(0.25)
    block(h, U1Irrep(-1)) .= T(0.25)
    b0 = block(h, U1Irrep(0))
    b0[1, 1] = T(-0.25); b0[2, 2] = T(-0.25)
    b0[1, 2] = T(0.5); b0[2, 1] = T(0.5)
    return P, h
end

function _heisenberg_two_site(::Type{T}, ::Type{SU2Irrep}) where {T}
    P = SU2Space(1 // 2 => 1)
    h = zeros(T, P ⊗ P ← P ⊗ P)
    # S1⋅S2 = -3/4 on singlet (J=0), +1/4 on triplet (J=1)
    block(h, SU2Irrep(0)) .= T(-0.75)
    block(h, SU2Irrep(1)) .= T(0.25)
    return P, h
end

function _heisenberg_chain(::Type{T}, sym::Type{<:Sector}, L::Int) where {T}
    P, h2 = _heisenberg_two_site(T, sym)
    lattice = fill(P, L)
    H = FiniteMPOHamiltonian(lattice, (i, i + 1) => h2 for i in 1:(L - 1))
    V = if sym === Trivial
        ComplexSpace(6)
    elseif sym === U1Irrep
        U1Space(-1 => 2, -1 // 2 => 2, 0 => 3, 1 // 2 => 2, 1 => 2)
    else
        SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
    end
    return H, P, V
end

@testset "TieredGPUSVD / TieredGPUQR: API, CPU fallback, zero piracy & zero ambiguity" begin
    @test TieredGPUSVD().cpu_max_elems == 65536
    @test TieredGPUSVD().cpu_total_max == 131072
    @test TieredGPUSVD().gram_max_dim == 1024
    @test TieredGPUSVD().cond_guard === nothing
    @test TieredGPUSVD().promote_f64 === true
    @test TieredGPUSVD().tier1_promote_f64 === false
    @test TieredGPUSVD().adaptive_f64 === true
    @test TieredGPUSVD(; adaptive_f64 = false).adaptive_f64 === false
    @test TieredGPUSVD(; tier1_promote_f64 = true).tier1_promote_f64 === true
    @test_throws ArgumentError TieredGPUSVD(; cpu_max_elems = -1)
    @test_throws ArgumentError TieredGPUSVD(; cpu_total_max = -1)
    @test_throws ArgumentError TieredGPUSVD(; gram_max_dim = -1)
    @test_throws ArgumentError TieredGPUSVD(; cond_guard = -0.1)
    @test_throws ArgumentError TieredGPUSVD(; cond_guard = Inf)

    @test TieredGPUQR().cpu_max_dim == 64
    @test TieredGPUQR().cpu_total_max == 131072
    @test TieredGPUQR().use_cholesky_qr2 === true
    @test TieredGPUQR().positive === true
    @test TieredGPUQR().promote_f64 === true
    @test TieredGPUQR().adaptive_f64 === true
    @test TieredGPUQR(; adaptive_f64 = false).adaptive_f64 === false
    @test_throws ArgumentError TieredGPUQR(; cpu_max_dim = -1)
    @test_throws ArgumentError TieredGPUQR(; cpu_total_max = -1)
    @test MPSKit.gpu_fp32_to_fp64_ratio() isa Float64
    @test isfinite(MPSKit.gpu_fp32_to_fp64_ratio()) && MPSKit.gpu_fp32_to_fp64_ratio() > 0.0

    # Zero method ambiguities involving TieredGPUSVD / TieredGPUQR
    ambs = Test.detect_ambiguities(MPSKit, MatrixAlgebraKit, TensorKit, BlockTensorKit)
    tiered_ambs = filter(ambs) do (m1, m2)
        s = string(m1, m2)
        occursin("TieredGPUSVD", s) || occursin("TieredGPUQR", s)
    end
    @test isempty(tiered_ambs)

    rng = MersenneTwister(42)
    for (_, W) in _make_test_spaces()
        for T in (Float32, ComplexF32, Float64, ComplexF64)
            tol = real(T) === Float64 ? 1.0e-12 : 1.0e-5
            t, t64 = _make_graded_tensor(rng, T, W)
            tr = truncrank(8) & trunctol(; atol = 1.0e-4)

            # CPU resolvers are no-ops
            @test _resolve_svd_alg(DefaultAlgorithm(), t) === DefaultAlgorithm()
            @test _resolve_svd_alg(TruncatedAlgorithm(DefaultAlgorithm(), tr), t) == TruncatedAlgorithm(DefaultAlgorithm(), tr)
            @test _resolve_orth_alg(Householder(; positive = true), t) == Householder(; positive = true)

            for t1_f64 in (false, true)
                U, S, Vh, ϵ = svd_trunc!(copy(t); alg = TieredGPUSVD(; tier1_promote_f64 = t1_f64), trunc = tr)
                U0, S0, Vh0, ϵ0 = svd_trunc!(copy(t64); trunc = tr)
                @test scalartype(U) === T && scalartype(S) === real(T) && scalartype(Vh) === T
                @test norm(U' * U - id(domain(U))) <= tol
                @test norm(Vh * Vh' - id(codomain(Vh))) <= tol
                @test isapprox(_svd_svs_sorted(S), _svd_svs_sorted(S0); rtol = tol * 5, atol = tol * 5)
                @test abs(Float64(ϵ) - Float64(ϵ0)) <= tol * 5 * max(norm(t64), 1.0)
            end
            U, S, Vh, ϵ = svd_trunc!(copy(t); alg = TieredGPUSVD(), trunc = tr)

            U_ne, S_ne, Vh_ne = svd_trunc_no_error!(copy(t), TruncatedAlgorithm(TieredGPUSVD(), tr))
            @test isapprox(_svd_svs_sorted(S_ne), _svd_svs_sorted(S); rtol = tol, atol = tol)

            for pf in (true, false)
                tol_q = real(T) === Float64 ? 1.0e-12 : (pf ? 5.0e-6 : 5.0e-5)
                Q, R = left_orth!(copy(t); alg = TieredGPUQR(; positive = true, promote_f64 = pf))
                @test norm(Q * R - t) <= tol_q * max(norm(t), one(real(T)))
                @test norm(Q' * Q - id(domain(Q))) <= tol_q
                _check_pos_diag(R, tol_q)

                L, Qr = right_orth!(copy(t); alg = TieredGPUQR(; positive = true, promote_f64 = pf))
                @test norm(L * Qr - t) <= tol_q * max(norm(t), one(real(T)))
                @test norm(Qr * Qr' - id(codomain(Qr))) <= tol_q
                _check_pos_diag(L, tol_q)
            end

            Qs, Cs = left_orth(t; alg = TieredGPUSVD())
            @test norm(Qs * Cs - t) <= tol * 5 * max(norm(t), one(real(T)))
            @test norm(Qs' * Qs - id(domain(Qs))) <= tol * 5
            Cs2, Qsr = right_orth(t; alg = TieredGPUSVD())
            @test norm(Cs2 * Qsr - t) <= tol * 5 * max(norm(t), one(real(T)))
            @test norm(Qsr * Qsr' - id(codomain(Qsr))) <= tol * 5
        end
    end

    # CPU AdjointTensorMap & BlockTensorMap disambiguation
    h_a = _rand_cpu_tensor(rng, ComplexF32, ComplexSpace(6) ← ComplexSpace(4))
    h_adj = adjoint(h_a)
    Ua, Sa, Vha, _ = svd_trunc!(copy(h_adj); alg = TieredGPUSVD(), trunc = truncrank(3))
    @test norm(Ua' * Ua - id(domain(Ua))) <= 1.0e-5
    @test norm(Vha * Vha' - id(codomain(Vha))) <= 1.0e-5
    Qa, Ra = left_orth!(copy(h_adj); alg = TieredGPUQR(; positive = true))
    @test norm(Qa * Ra - h_adj) <= 1.0e-5 * max(norm(h_adj), 1.0f0)
    La, Qra = right_orth!(copy(h_adj); alg = TieredGPUQR(; positive = true))
    @test norm(La * Qra - h_adj) <= 1.0e-5 * max(norm(h_adj), 1.0f0)

    Vsum = SumSpace(ComplexSpace(3), ComplexSpace(3))
    bt = BlockTensorMap(randn(ComplexF64, Vsum ← Vsum))
    @test bt isa BlockTensorKit.AbstractBlockTensorMap
    Qb, Rb = left_orth!(copy(bt); alg = TieredGPUQR(; positive = true))
    @test norm(Qb * Rb - bt) <= 1.0e-12 * max(norm(bt), 1.0)
    Lb, Qrb = right_orth!(copy(bt); alg = TieredGPUQR(; positive = true))
    @test norm(Lb * Qrb - bt) <= 1.0e-12 * max(norm(bt), 1.0)
end

if CUDA.functional()
    CUDA.allowscalar(false)
    @test Base.get_extension(MPSKit, :MPSKitCUDAExt) !== nothing

    @testset "CUDA: Zero-piracy & resolver dispatch on GPU tensors" begin
        ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(123)
            ambs_gpu = Test.detect_ambiguities(MPSKit, ext, MatrixAlgebraKit, TensorKit, BlockTensorKit)
            tiered_ambs_gpu = filter(ambs_gpu) do (m1, m2)
                s = string(m1, m2)
                occursin("TieredGPUSVD", s) || occursin("TieredGPUQR", s)
            end
            @test isempty(tiered_ambs_gpu)

            W = ComplexSpace(8) ← ComplexSpace(8)
            for T in (Float32, ComplexF32, Float64, ComplexF64)
                d_t = TensorMap(CuVector{T}(randn(rng, T, dim(W))), W)
                d_adj = adjoint(d_t)
                # Zero piracy: MAK.default_algorithm must NOT return TieredGPUSVD / TieredGPUQR
                @test !(MatrixAlgebraKit.default_algorithm(svd_compact!, typeof(d_t)) isa TieredGPUSVD)
                @test !(MatrixAlgebraKit.select_algorithm(svd_trunc!, d_t; trunc = truncrank(4)).alg isa TieredGPUSVD)
                @test !(MatrixAlgebraKit.default_algorithm(qr_compact!, typeof(d_t)) isa TieredGPUQR)
                # Resolvers substitute defaults on GPU TensorMap and AdjointTensorMap
                for x in (d_t, d_adj)
                    @test _resolve_svd_alg(DefaultAlgorithm(), x) isa TieredGPUSVD
                    tr = truncrank(4)
                    rt = _resolve_svd_alg(TruncatedAlgorithm(DefaultAlgorithm(), tr), x)
                    @test rt isa TruncatedAlgorithm{TieredGPUSVD} && rt.trunc == tr
                    # Explicit user SVD algorithm is never overridden
                    @test _resolve_svd_alg(Jacobi(), x) === Jacobi()
                    @test _resolve_svd_alg(TruncatedAlgorithm(Jacobi(), tr), x).alg === Jacobi()
                    # Orth resolvers substitute plain Householder and preserve positive flag
                    @test _resolve_orth_alg(Householder(; positive = true), x) == TieredGPUQR(; positive = true)
                    @test _resolve_orth_alg(Householder(; positive = false), x) == TieredGPUQR(; positive = false)
                    @test _resolve_orth_alg(Householder(), x) == TieredGPUQR(; positive = true)
                    # Unsupported Householder kwargs or explicit non-Householder orth algs preserved
                    @test _resolve_orth_alg(Householder(; pivoted = true), x) == Householder(; pivoted = true)
                    @test _resolve_orth_alg(Householder(; blocksize = 32), x) == Householder(; blocksize = 32)
                    @test _resolve_orth_alg(Householder(; driver = MatrixAlgebraKit.CUSOLVER()), x) ==
                        Householder(; driver = MatrixAlgebraKit.CUSOLVER())
                    @test _resolve_orth_alg(PolarViaSVD(Jacobi()), x) === PolarViaSVD(Jacobi())
                end
            end
        end

    @testset "CUDA: Tier 0 rank-1 edge cases (Float32/ComplexF32/Float64/ComplexF64)" begin
        rng = MersenneTwister(124)
            alg0 = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0)
            for W in (ComplexSpace(1) ← ComplexSpace(12), ComplexSpace(12) ← ComplexSpace(1), ComplexSpace(1) ← ComplexSpace(1))
                for T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float64 ? 1.0e-12 : 1.0e-5
                    h_t = _rand_cpu_tensor(rng, T, W)
                    d_t = TensorMap(CuVector{T}(h_t.data), W)
                    U, S, Vh, ϵ = svd_trunc!(copy(d_t); alg = alg0, trunc = notrunc())
                    Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                    @test norm(Uh * Sh * Vhh - h_t) <= tol * max(norm(h_t), one(real(T)))
                    @test norm(Uh' * Uh - id(domain(Uh))) <= tol
                    @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= tol
                    @test ϵ == 0

                    dz = TensorMap(CUDA.zeros(T, dim(W)), W)
                    Uz, Sz, Vhz, ϵz = svd_trunc!(dz; alg = alg0, trunc = notrunc())
                    Uzh, Szh, Vhzh = _to_host_tm(Uz), _to_host_diag(Sz), _to_host_tm(Vhz)
                    @test norm(Szh) == 0 && ϵz == 0
                    @test norm(Uzh' * Uzh - id(domain(Uzh))) <= tol
                    @test norm(Vhzh * Vhzh' - id(codomain(Vhzh))) <= tol
                end
            end
        end

    @testset "CUDA: Tier 1 CPU-hybrid SVD & QR across symmetries, dtypes & MT parity" begin
        rng = MersenneTwister(125)
            for (_, W) in _make_test_spaces()
                for T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float64 ? 1.0e-12 : 5.0e-5
                    h_t, h_t64 = _make_graded_tensor(rng, T, W)
                    d_t = TensorMap(CuVector{T}(h_t.data), W)
                    for (label, tr) in (
                            ("truncrank", truncrank(8)),
                            ("intersection", truncrank(10) & trunctol(; atol = 1.0e-3)),
                            ("notrunc", notrunc()),
                        )
                        U, S, Vh, ϵ = svd_trunc!(copy(d_t); alg = TieredGPUSVD(), trunc = tr)
                        @test U.data isa CuVector{T} && S.data isa CuVector{real(T)} && Vh.data isa CuVector{T}
                        Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                        _, S0, _, ϵ0 = svd_trunc!(copy(h_t64); trunc = tr)
                        @test norm(Uh' * Uh - id(domain(Uh))) <= tol
                        @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= tol
                        @test isapprox(_svd_svs_sorted(Sh), _svd_svs_sorted(S0); rtol = tol * 10, atol = tol * 10)
                        @test abs(Float64(ϵ) - Float64(ϵ0)) <= tol * 10 * max(norm(h_t64), 1.0)
                        label == "notrunc" && @test norm(Uh * Sh * Vhh - h_t64) <= tol * max(norm(h_t64), 1.0)
                    end

                    for pf in (true, false)
                        tol_q = real(T) === Float64 ? 1.0e-12 : (pf ? 5.0e-6 : 5.0e-5)
                        Q, R = left_orth!(copy(d_t); alg = TieredGPUQR(; positive = true, promote_f64 = pf))
                        Qh, Rh = _to_host_tm(Q), _to_host_tm(R)
                        @test norm(Qh * Rh - h_t64) <= tol_q * max(norm(h_t64), 1.0)
                        @test norm(Qh' * Qh - id(domain(Qh))) <= tol_q
                        _check_pos_diag(Rh, tol_q)

                        L, Qr = right_orth!(copy(d_t); alg = TieredGPUQR(; positive = true, promote_f64 = pf))
                        Lh, Qrh = _to_host_tm(L), _to_host_tm(Qr)
                        @test norm(Lh * Qrh - h_t64) <= tol_q * max(norm(h_t64), 1.0)
                        @test norm(Qrh * Qrh' - id(codomain(Qrh))) <= tol_q
                        _check_pos_diag(Lh, tol_q)
                    end
                end
            end

            # U1Irrep χ=128 Tier 1 MT (BLAS=1) vs serial (BLAS=2) parity
            V128 = U1Space(-2 => 8, -1 => 30, 0 => 52, 1 => 30, 2 => 8)
            P = U1Space(0 => 1, 1 => 1)
            W128 = (V128 ⊗ P) ← (V128 ⊗ P)
            prev_blas = LinearAlgebra.BLAS.get_num_threads()
            try
                LinearAlgebra.BLAS.set_num_threads(1)
                t32, t64 = _make_graded_tensor(rng, ComplexF32, W128)
                d32 = TensorMap(CuVector{ComplexF32}(t32.data), W128)
                Up, Sp, Vhp, ϵp = svd_trunc!(copy(d32); alg = TieredGPUSVD(), trunc = truncrank(128))
                LinearAlgebra.BLAS.set_num_threads(2)
                Us, Ss, Vhs, ϵs = svd_trunc!(copy(d32); alg = TieredGPUSVD(), trunc = truncrank(128))
                LinearAlgebra.BLAS.set_num_threads(1)
                Uph, Sph, Vhph = _to_host_tm(Up), _to_host_diag(Sp), _to_host_tm(Vhp)
                Ush, Ssh, Vhsh = _to_host_tm(Us), _to_host_diag(Ss), _to_host_tm(Vhs)
                @test isapprox(_svd_svs_sorted(Sph), _svd_svs_sorted(Ssh); rtol = 1.0e-6, atol = 1.0e-6)
                @test norm(Uph * Sph * Vhph - Ush * Ssh * Vhsh) < 5.0e-6 * max(norm(t64), 1.0)
                @test abs(Float64(ϵp) - Float64(ϵs)) < 5.0e-6 * max(norm(t64), 1.0)
            finally
                LinearAlgebra.BLAS.set_num_threads(prev_blas)
            end
        end

    _fast_tests || @testset "CUDA: Tier 2 Batched Gram & Tier 3 Xgesvdp (κ=1e8, κ=1e12, rank-0/1/half, tall & wide)" begin
        rng = MersenneTwister(126)
            alg_t2 = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 1024)
            alg_t3 = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 0)

            for sym in ("Trivial", "U1Irrep", "SU2Irrep")
                W = _make_large_gram_space(sym)
                for T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float64 ? 1.0e-11 : 5.0e-4
                    h_t = _rand_cpu_tensor(rng, T, W)
                    Tref = T <: Complex ? ComplexF64 : Float64
                    h_t64 = TensorMap(Tref.(h_t.data), W)
                    d_t = TensorMap(CuVector{T}(h_t.data), W)
                    tr = truncrank(16) & trunctol(; atol = 1.0e-2)
                    U, S, Vh, ϵ = svd_trunc!(copy(d_t); alg = alg_t2, trunc = tr)
                    Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                    U0, S0, Vh0, ϵ0 = svd_trunc!(copy(h_t64); trunc = tr)
                    @test norm(Uh' * Uh - id(domain(Uh))) <= tol
                    @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= tol
                    @test norm(Uh * Sh * Vhh - U0 * S0 * Vh0) <= tol * 5 * max(norm(h_t64), 1.0)
                    @test isapprox(_svd_svs_sorted(Sh), _svd_svs_sorted(S0); rtol = tol * 5, atol = tol * 5)
                    @test abs(Float64(ϵ) - ϵ0) <= tol * 5 * max(norm(h_t64), 1.0)
                end
            end

            # Decaying κ = 1e8 & κ = 1e12, rank-0, rank-1, rank-half across tall, wide & multi-sector
            P_u1 = U1Space(0 => 1, 1 => 1)
            W_multi = (U1Space(-1 => 16, 0 => 36, 1 => 16) ⊗ P_u1) ←
                U1Space(-1 => 16, 0 => 36, 1 => 16)
            for Wspec in (
                    ComplexSpace(80) ← ComplexSpace(64),
                    ComplexSpace(64) ← ComplexSpace(80),
                    ComplexSpace(24) ← ComplexSpace(32),
                    W_multi,
                )
                for T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float64 ? 1.0e-11 : 1.0e-5
                    T64 = T <: Complex ? ComplexF64 : Float64
                    for kind in (:decay_1e8, :decay_1e12, :rank0, :rank1, :rank_half)
                        t = TensorMap{T}(undef, Wspec)
                        for (_, b) in blocks(t)
                            copyto!(b, _make_spec_mat(rng, T, size(b, 1), size(b, 2), kind))
                        end
                        t64 = T === T64 ? t : TensorMap(T64.(t.data), Wspec)
                        d = TensorMap(CuVector{T}(t.data), Wspec)
                        U, S, Vh, _ = svd_trunc!(copy(d); alg = alg_t2, trunc = notrunc())
                        Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                        _, Sref, _, _ = svd_trunc!(copy(t64); trunc = notrunc())
                        @test norm(Uh' * Uh - id(domain(Uh))) <= tol
                        @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= tol
                        @test norm(Uh * Sh * Vhh - t64) <= tol * max(norm(t64), 1.0)
                        @test isapprox(_svd_svs_sorted(Sh), _svd_svs_sorted(Sref); rtol = tol, atol = tol)
                    end
                end
            end

            # Tier 3 direct Xgesvdp (m*n > 16384) for tall & wide across all 4 dtypes + Jacobi fallback
            for (m, n) in ((160, 128), (128, 160)), T in (Float32, ComplexF32, Float64, ComplexF64)
                tol = real(T) === Float64 ? 1.0e-11 : 1.0e-5
                W = ComplexSpace(m) ← ComplexSpace(n)
                T64 = T <: Complex ? ComplexF64 : Float64
                for kind in (:decay_1e8, :decay_1e12, :rank1)
                    A = _make_spec_mat(rng, T, m, n, kind)
                    t64 = TensorMap(T64.(vec(A)), W)
                    d = TensorMap(CuVector{T}(vec(A)), W)
                    U, S, Vh, ϵ = svd_trunc!(copy(d); alg = alg_t3, trunc = truncrank(64))
                    Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                    _, Sref, _, ϵref = svd_trunc!(copy(t64); trunc = truncrank(64))
                    @test norm(Uh' * Uh - id(domain(Uh))) <= tol
                    @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= tol
                    @test isapprox(_svd_svs_sorted(Sh), _svd_svs_sorted(Sref); rtol = tol, atol = tol)
                    @test abs(Float64(ϵ) - ϵref) <= tol * max(norm(t64), 1.0)
                end
            end

            # Tier-2 f64 Gram bucket merging for SU2Irrep-like block dims ([7, 53, 125, 150, 229] -> 1 batch)
            ext_svd = Base.get_extension(MPSKit, :MPSKitCUDAExt)
            su2_descs = [ext_svd._BlockDesc(i, m, m, m, 0, m * m) for (i, m) in enumerate((7, 53, 125, 150, 229))]
            b_su2 = ext_svd._bucket_tier2_gram_f64(collect(1:5), su2_descs)
            @test length(b_su2) == 1 && sort(b_su2[1]) == [1, 2, 3, 4, 5]
            all_single_descs = [ext_svd._BlockDesc(i, m, m, m, 0, m * m) for (i, m) in enumerate((7, 53, 125, 229))]
            b_as = ext_svd._bucket_tier2_gram_f64(collect(1:4), all_single_descs)
            @test length(b_as) == 1 && sort(b_as[1]) == [1, 2, 3, 4]
            mixed_gt256 = [ext_svd._BlockDesc(i, m, m, m, 0, m * m) for (i, m) in enumerate((7, 53, 300))]
            b_gt = ext_svd._bucket_tier2_gram_f64(collect(1:3), mixed_gt256)
            @test length(b_gt) == 2 && sort(b_gt[1]) == [1, 2] && b_gt[2] == [3]

            # Tier-3 fallback helpers: full-buffer Xgesvdp, QR-based Xgesvd (m >= n & m < n),
            # retry orchestrator (synthetic CUSOLVERError + non-finite guard), and min(m,n) > 1024
            sc_fb = ext_svd._checkout_svd_f64_scratch(CUDA.CUDACore.DeviceMemory)
            try
                for (m, n) in ((160, 128), (128, 160)), T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float64 ? 1.0e-11 : 1.0e-5
                    T64 = T <: Complex ? ComplexF64 : Float64
                    p = min(m, n)
                    for kind in (:decay_1e8, :decay_1e12, :rank1)
                        A = _make_spec_mat(rng, T, m, n, kind)
                        A_d = CuMatrix{T}(A)
                        U_d = CuMatrix{T}(undef, m, p)
                        Vh_d = CuMatrix{T}(undef, p, n)
                        try
                            _, Sref, _ = svd!(Matrix{T64}(A))
                            S_full = ext_svd._svd_gesvdp_f64_fullbuf!(A_d, U_d, Vh_d, sc_fb)
                            Uh, Vhh = Array(U_d), Array(Vh_d)
                            @test norm(Uh' * Uh - I) <= tol
                            @test norm(Vhh * Vhh' - I) <= tol
                            @test norm(Uh * Diagonal(S_full) * Vhh - Matrix{T64}(A)) <= tol * max(norm(A), 1.0)
                            @test isapprox(Float64.(S_full), Sref; rtol = tol, atol = tol)

                            S_qr = ext_svd._svd_gesvd_f64!(A_d, U_d, Vh_d, sc_fb)
                            Uh, Vhh = Array(U_d), Array(Vh_d)
                            @test norm(Uh' * Uh - I) <= tol
                            @test norm(Vhh * Vhh' - I) <= tol
                            @test norm(Uh * Diagonal(S_qr) * Vhh - Matrix{T64}(A)) <= tol * max(norm(A), 1.0)
                            @test isapprox(Float64.(S_qr), Sref; rtol = tol, atol = tol)
                        finally
                            CUDA.unsafe_free!(Vh_d); CUDA.unsafe_free!(U_d); CUDA.unsafe_free!(A_d)
                        end
                    end
                end
                # Exercise _svd_tier3_gpu_retry! with synthetic CUSOLVER_STATUS_EXECUTION_FAILED
                A_syn = _make_spec_mat(rng, Float32, 160, 128, :decay_1e12)
                syn_err = CUDA.cuSOLVER.CUSOLVERError(CUDA.cuSOLVER.CUSOLVER_STATUS_EXECUTION_FAILED)
                A_syn_d = CuMatrix{Float32}(A_syn)
                U_syn_d = CuMatrix{Float32}(undef, 160, 128)
                Vh_syn_d = CuMatrix{Float32}(undef, 128, 128)
                try
                    S_syn = ext_svd._svd_tier3_gpu_retry!(A_syn_d, U_syn_d, Vh_syn_d, sc_fb, syn_err)
                    @test norm(Array(U_syn_d) * Diagonal(S_syn) * Array(Vh_syn_d) - Float64.(A_syn)) <= 1.0e-5 * max(norm(A_syn), 1.0)
                finally
                    CUDA.unsafe_free!(Vh_syn_d); CUDA.unsafe_free!(U_syn_d); CUDA.unsafe_free!(A_syn_d)
                end

                # Non-finite input (real and complex imaginary part) must fail fast with ArgumentError
                A_nan = copy(A_syn); A_nan[3, 5] = NaN32
                A_nan_d = CuMatrix{Float32}(A_nan)
                U_nan_d = CuMatrix{Float32}(undef, 160, 128)
                Vh_nan_d = CuMatrix{Float32}(undef, 128, 128)
                try
                    @test_throws ArgumentError ext_svd._svd_tier3_gpu_retry!(A_nan_d, U_nan_d, Vh_nan_d, sc_fb, syn_err)
                finally
                    CUDA.unsafe_free!(Vh_nan_d); CUDA.unsafe_free!(U_nan_d); CUDA.unsafe_free!(A_nan_d)
                end
                A_cnan = zeros(ComplexF64, 16, 16); A_cnan[2, 3] = ComplexF64(1.0, NaN)
                A_cnan_d = CuMatrix{ComplexF64}(A_cnan)
                U_cnan_d = CuMatrix{ComplexF64}(undef, 16, 16)
                Vh_cnan_d = CuMatrix{ComplexF64}(undef, 16, 16)
                try
                    @test_throws ArgumentError ext_svd._svd_tier3_gpu_retry!(A_cnan_d, U_cnan_d, Vh_cnan_d, sc_fb, syn_err)
                finally
                    CUDA.unsafe_free!(Vh_cnan_d); CUDA.unsafe_free!(U_cnan_d); CUDA.unsafe_free!(A_cnan_d)
                end

                # Large Tier-3 block min(m,n) > 1024 (tall, wide) through svd_trunc! & fallbacks
                for (m, n) in ((1280, 1100), (1100, 1280))
                    A_big = _make_spec_mat(rng, Float32, m, n, :decay_1e12)
                    W_big = ComplexSpace(m) ← ComplexSpace(n)
                    d_big = TensorMap(CuVector{Float32}(vec(A_big)), W_big)
                    Ub, Sb, Vhb, _ = svd_trunc!(copy(d_big); alg = alg_t3, trunc = truncrank(128))
                    @test norm(_to_host_tm(Ub)' * _to_host_tm(Ub) - id(domain(Ub))) <= 1.0e-5
                    @test norm(_to_host_tm(Vhb) * _to_host_tm(Vhb)' - id(codomain(Vhb))) <= 1.0e-5
                    p_big = min(m, n)
                    A_big_d = CuMatrix{Float32}(A_big)
                    U_big_d = CuMatrix{Float32}(undef, m, p_big)
                    Vh_big_d = CuMatrix{Float32}(undef, p_big, n)
                    try
                        S_big_f = ext_svd._svd_gesvdp_f64_fullbuf!(A_big_d, U_big_d, Vh_big_d, sc_fb)
                        Uf, Vhf = Array(U_big_d), Array(Vh_big_d)
                        @test norm(Uf' * Uf - I) <= 1.0e-5
                        @test norm(Vhf * Vhf' - I) <= 1.0e-5
                        S_big_q = ext_svd._svd_gesvd_f64!(A_big_d, U_big_d, Vh_big_d, sc_fb)
                        Uq, Vhq = Array(U_big_d), Array(Vh_big_d)
                        @test norm(Uq' * Uq - I) <= 1.0e-5
                        @test norm(Vhq * Vhq' - I) <= 1.0e-5
                        @test isapprox(Float64.(S_big_f), Float64.(S_big_q); rtol = 1.0e-5, atol = 1.0e-5)
                    finally
                        CUDA.unsafe_free!(Vh_big_d); CUDA.unsafe_free!(U_big_d); CUDA.unsafe_free!(A_big_d)
                    end
                end

                # Direct test of CPU Float64 LAPACK fallback helper
                A_cpu_d = CuMatrix{Float32}(A_syn)
                try
                    kind_c, Uc, Sc, Vhc = ext_svd._cpu_exact_svd_block_f64(A_cpu_d)
                    @test kind_c === :cpu
                    @test norm(Uc * Diagonal(Sc) * Vhc - Float64.(A_syn)) <= 1.0e-5 * max(norm(A_syn), 1.0)
                finally
                    CUDA.unsafe_free!(A_cpu_d)
                end
            finally
                ext_svd._checkin_svd_f64_scratch!(sc_fb)
            end

            # promote_f64 = false Jacobi fallback
            W_jac = ComplexSpace(160) ← ComplexSpace(128)
            A_jac = randn(rng, Float32, 160, 128)
            h_jac = TensorMap(vec(A_jac), W_jac)
            Uj, Sj, Vhj, _ = svd_trunc!(
                TensorMap(CuVector{Float32}(vec(A_jac)), W_jac);
                alg = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 0, promote_f64 = false),
                trunc = notrunc(),
            )
            @test norm(_to_host_tm(Uj) * _to_host_diag(Sj) * _to_host_tm(Vhj) - h_jac) <= 1.0e-3 * norm(h_jac)
        end

    @testset "CUDA: TieredGPUQR (CholeskyQR2, k>256, non-PD, fallbacks & mixed split-tier U1Irrep χ=256)" begin
        rng = MersenneTwister(127)
            alg_cqr = TieredGPUQR(; cpu_max_dim = 0, cpu_total_max = 0, use_cholesky_qr2 = true, positive = true)
            for sym in ("Trivial", "U1Irrep", "SU2Irrep")
                Wt, Ww = _make_tall_space(sym), _make_wide_space(sym)
                for T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float64 ? 1.0e-11 : 5.0e-4
                    h_t = _rand_cpu_tensor(rng, T, Wt)
                    Q, R = left_orth!(TensorMap(CuVector{T}(h_t.data), Wt); alg = alg_cqr)
                    Qh, Rh = _to_host_tm(Q), _to_host_tm(R)
                    @test norm(Qh * Rh - h_t) <= tol * max(norm(h_t), one(real(T)))
                    @test norm(Qh' * Qh - id(domain(Qh))) <= tol
                    _check_pos_diag(Rh, tol)

                    h_w = _rand_cpu_tensor(rng, T, Ww)
                    L, Qr = right_orth!(TensorMap(CuVector{T}(h_w.data), Ww); alg = alg_cqr)
                    Lh, Qrh = _to_host_tm(L), _to_host_tm(Qr)
                    @test norm(Lh * Qrh - h_w) <= tol * max(norm(h_w), one(real(T)))
                    @test norm(Qrh * Qrh' - id(codomain(Qrh))) <= tol
                    _check_pos_diag(Lh, tol)
                end
            end

            # k > 256 (well-conditioned + ill-conditioned at index 270)
            Wk = ComplexSpace(300) ← ComplexSpace(280)
            sv = ones(Float32, 280); sv[270] = 1.0f-4
            Qk, _ = qr(randn(rng, Float32, 300, 280))
            A_ill = Matrix(Qk) * Diagonal(sv)
            for A_k in (randn(rng, Float32, 300, 280), A_ill)
                h_k = TensorMap(vec(A_k), Wk)
                Q, R = left_orth!(TensorMap(CuVector{Float32}(vec(A_k)), Wk); alg = alg_cqr)
                Qh, Rh = _to_host_tm(Q), _to_host_tm(R)
                @test norm(Qh * Rh - h_k) <= 1.0e-3 * max(norm(h_k), 1.0f0)
                @test norm(Qh' * Qh - id(domain(Qh))) <= 1.0e-3
                _check_pos_diag(Rh, 1.0e-3)
            end

            # Non-PD zero, wide QR & tall LQ fallbacks
            Wz = ComplexSpace(48) ← ComplexSpace(40)
            Q0, _ = left_orth!(TensorMap(CUDA.zeros(Float32, dim(Wz)), Wz); alg = alg_cqr)
            @test norm(_to_host_tm(Q0)' * _to_host_tm(Q0) - id(domain(Q0))) <= 1.0e-5
            Wwide = ComplexSpace(40) ← ComplexSpace(64)
            hw = _rand_cpu_tensor(rng, Float32, Wwide)
            Qw, Rw = left_orth!(TensorMap(CuVector{Float32}(hw.data), Wwide); alg = alg_cqr)
            @test norm(_to_host_tm(Qw) * _to_host_tm(Rw) - hw) <= 5.0e-4 * max(norm(hw), 1.0f0)
            Wtall = ComplexSpace(64) ← ComplexSpace(40)
            ht = _rand_cpu_tensor(rng, Float32, Wtall)
            Lt, Qtl = right_orth!(TensorMap(CuVector{Float32}(ht.data), Wtall); alg = alg_cqr)
            @test norm(_to_host_tm(Lt) * _to_host_tm(Qtl) - ht) <= 5.0e-4 * max(norm(ht), 1.0f0)

            # Adversarial conditioning: unit-diagonal shear & Kahan (80×80 embedded in 128×80)
            # where dmin == dmax == 1 hides κ(R) ≫ 1 unless off-diagonal Frobenius norm & Pass 2 are checked
            W_adv_qr = ComplexSpace(128) ← ComplexSpace(80)
            W_adv_lq = ComplexSpace(80) ← ComplexSpace(128)
            for T in (Float32, ComplexF32, Float64, ComplexF64)
                tol_orth = real(T) === Float64 ? 1.0e-12 : 1.0e-4
                tol_rec = real(T) === Float64 ? 1.0e-12 : 1.0e-4
                # 1. Shear matrix: R = I + c * e_1 e_2^T (dmin = dmax = 1, offdiag = c)
                c_vals = real(T) === Float64 ? (1.0e6, 1.0e7) : (1.0e6,)
                for c_shear in c_vals
                    A_sh = zeros(T, 128, 80)
                    for i in 1:80
                        A_sh[i, i] = one(T)
                    end
                    A_sh[1, 2] = T(c_shear)
                    h_sh_qr = TensorMap(vec(A_sh), W_adv_qr)
                    Q_sh, R_sh = left_orth!(TensorMap(CuVector{T}(vec(A_sh)), W_adv_qr); alg = alg_cqr)
                    Qh_sh, Rh_sh = _to_host_tm(Q_sh), _to_host_tm(R_sh)
                    @test norm(Qh_sh' * Qh_sh - id(domain(Qh_sh))) <= tol_orth
                    @test norm(Qh_sh * Rh_sh - h_sh_qr) <= tol_rec * norm(h_sh_qr)
                    _check_pos_diag(Rh_sh, tol_orth)

                    A_sh_lq = Matrix{T}(A_sh')
                    h_sh_lq = TensorMap(vec(A_sh_lq), W_adv_lq)
                    L_sh, Qr_sh = right_orth!(TensorMap(CuVector{T}(vec(A_sh_lq)), W_adv_lq); alg = alg_cqr)
                    Lh_sh, Qrh_sh = _to_host_tm(L_sh), _to_host_tm(Qr_sh)
                    @test norm(Qrh_sh * Qrh_sh' - id(codomain(Qrh_sh))) <= tol_orth
                    @test norm(Lh_sh * Qrh_sh - h_sh_lq) <= tol_rec * norm(h_sh_lq)
                    _check_pos_diag(Lh_sh, tol_orth)
                end

                # 2. Unscaled & scaled Kahan 80×80 embedded in 128×80 (and adjoint for LQ)
                A_kahan_unit = zeros(T, 128, 80)
                A_kahan_scaled = zeros(T, 128, 80)
                s_k, c_k = sin(1.2), cos(1.2)
                for j in 1:80, i in 1:j
                    A_kahan_unit[i, j] = i == j ? one(T) : T(-0.285)
                    sc_i = s_k^(i - 1)
                    A_kahan_scaled[i, j] = i == j ? T(sc_i) : T(-c_k * sc_i)
                end
                for A_k in (A_kahan_unit, A_kahan_scaled)
                    h_k_qr = TensorMap(vec(A_k), W_adv_qr)
                    Q_k, R_k = left_orth!(TensorMap(CuVector{T}(vec(A_k)), W_adv_qr); alg = alg_cqr)
                    Qh_k, Rh_k = _to_host_tm(Q_k), _to_host_tm(R_k)
                    @test norm(Qh_k' * Qh_k - id(domain(Qh_k))) <= tol_orth
                    @test norm(Qh_k * Rh_k - h_k_qr) <= tol_rec * norm(h_k_qr)
                    _check_pos_diag(Rh_k, tol_orth)

                    A_k_lq = Matrix{T}(A_k')
                    h_k_lq = TensorMap(vec(A_k_lq), W_adv_lq)
                    L_k, Qr_k = right_orth!(TensorMap(CuVector{T}(vec(A_k_lq)), W_adv_lq); alg = alg_cqr)
                    Lh_k, Qrh_k = _to_host_tm(L_k), _to_host_tm(Qr_k)
                    @test norm(Qrh_k * Qrh_k' - id(codomain(Qrh_k))) <= tol_orth
                    @test norm(Lh_k * Qrh_k - h_k_lq) <= tol_rec * norm(h_k_lq)
                    _check_pos_diag(Lh_k, tol_orth)
                end
            end

            # Mixed split-tier U1Irrep χ=256 (subset CPU + subset GPU CholeskyQR2 in one tensor)
            P_u1 = U1Space(0 => 1, 1 => 1)
            V256 = U1Space(-3 => 4, -2 => 20, -1 => 56, 0 => 96, 1 => 56, 2 => 20, 3 => 4)
            W256_qr = (V256 ⊗ P_u1) ← V256
            W256_lq = V256 ← (V256 ⊗ P_u1)
            for T in (Float32, ComplexF32, Float64, ComplexF64)
                tol = real(T) === Float64 ? 1.0e-11 : 5.0e-4
                Tref = T <: Complex ? ComplexF64 : Float64
                ht_q = _rand_cpu_tensor(rng, T, W256_qr)
                ht_q64 = TensorMap(Tref.(ht_q.data), W256_qr)
                dt_q = TensorMap(CuVector{T}(ht_q.data), W256_qr)
                for alg_q in (TieredGPUQR(), TieredGPUQR(; cpu_max_dim = 128))
                    Q, R = left_orth!(copy(dt_q); alg = alg_q)
                    Qh, Rh = _to_host_tm(Q), _to_host_tm(R)
                    @test norm(Qh' * Qh - id(domain(Qh))) <= tol
                    @test norm(Qh * Rh - ht_q64) <= tol * max(norm(ht_q64), 1.0)
                    _check_pos_diag(Rh, tol)
                end

                ht_l = _rand_cpu_tensor(rng, T, W256_lq)
                ht_l64 = TensorMap(Tref.(ht_l.data), W256_lq)
                dt_l = TensorMap(CuVector{T}(ht_l.data), W256_lq)
                for alg_l in (TieredGPUQR(), TieredGPUQR(; cpu_max_dim = 128))
                    L, Qr = right_orth!(copy(dt_l); alg = alg_l)
                    Lh, Qrh = _to_host_tm(L), _to_host_tm(Qr)
                    @test norm(Qrh * Qrh' - id(codomain(Qrh))) <= tol
                    @test norm(Lh * Qrh - ht_l64) <= tol * max(norm(ht_l64), 1.0)
                    _check_pos_diag(Lh, tol)
                end
            end
        end

    @testset "CUDA: AdjointTensorMap on GPU & _PinnedHostBuf lifecycle cleanup" begin
        ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(128)
            Wd = SU2Space(0 => 4, 1 // 2 => 6, 1 => 4) ← SU2Space(0 => 4, 1 // 2 => 6, 1 => 4)
            ha = _rand_cpu_tensor(rng, ComplexF32, Wd)
            da_adj = adjoint(TensorMap(CuVector{ComplexF32}(ha.data), Wd))
            t_h = _to_host_any(da_adj)
            Ua, Sa, Vha, _ = svd_trunc!(copy(da_adj); alg = TieredGPUSVD(), trunc = truncrank(6))
            @test norm(_to_host_any(Ua)' * _to_host_any(Ua) - id(domain(Ua))) <= 1.0e-4
            @test norm(_to_host_any(Vha) * _to_host_any(Vha)' - id(codomain(Vha))) <= 1.0e-4
            Qa, Ra = left_orth!(copy(da_adj); alg = TieredGPUQR(; positive = true))
            @test norm(_to_host_any(Qa) * _to_host_any(Ra) - t_h) <= 5.0e-4 * max(norm(t_h), 1.0f0)
            Qs, Cs = left_orth(da_adj; alg = TieredGPUSVD())
            @test norm(_to_host_any(Qs) * _to_host_any(Cs) - t_h) <= 1.0e-4 * max(norm(t_h), 1.0f0)

            # PinnedHostBuf growth, reclaim, and reuse
            ext._reclaim_host_scratch!()
            ext._reclaim_svd_params!()
            @test isempty(ext._HOST_SCRATCH)
            @test isempty(ext._SVD_PARAMS)
            Wsmall = ComplexSpace(4) ← ComplexSpace(4)
            Wmed = ComplexSpace(16) ← ComplexSpace(16)
            left_orth!(TensorMap(CuVector{Float32}(randn(rng, Float32, dim(Wsmall))), Wsmall); alg = TieredGPUQR())
            @test !isempty(ext._HOST_SCRATCH)
            # Trigger reallocation growth of pinned buffer
            left_orth!(TensorMap(CuVector{Float32}(randn(rng, Float32, dim(Wmed))), Wmed); alg = TieredGPUQR())
            sc_entries = collect(values(ext._HOST_SCRATCH))
            bufs = Any[getfield(sc, s) for sc in sc_entries for s in (:in_buf, :out1_buf, :out2_buf) if getfield(sc, s) !== nothing]
            @test !isempty(bufs)
            ext._reclaim_host_scratch!()
            ext._reclaim_svd_params!()
            @test isempty(ext._HOST_SCRATCH)
            @test isempty(ext._SVD_PARAMS)
            @test all(b -> b.freed, bufs)
            # Reuse after reclaim works cleanly (including _QrScratch pool reclaim)
            Q_after, R_after = left_orth!(TensorMap(CuVector{Float32}(randn(rng, Float32, dim(Wsmall))), Wsmall); alg = TieredGPUQR())
            @test norm(_to_host_tm(Q_after)' * _to_host_tm(Q_after) - id(domain(Q_after))) <= 1.0e-5
            Wqr_pool = ComplexSpace(96) ← ComplexSpace(72)
            Q_pool, R_pool = left_orth!(TensorMap(CuVector{Float32}(randn(rng, Float32, dim(Wqr_pool))), Wqr_pool); alg = TieredGPUQR())
            @test norm(_to_host_tm(Q_pool)' * _to_host_tm(Q_pool) - id(domain(Q_pool))) <= 1.0e-5
            @test !isempty(ext._QR_POOL)
            MPSKit.reclaim_gpu_caches!()
            @test isempty(ext._QR_POOL)
            ext._reclaim_host_scratch!()
        end

    _fast_tests || @testset "CUDA: Zero-kwarg out-of-the-box GPU DMRG2 & TDVP across Trivial / U1Irrep / SU2Irrep" begin
        ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
            L = 4
            for (sym_name, sym, Tgpu) in (
                    ("Trivial/ComplexF32", Trivial, ComplexF32),
                    ("Trivial/ComplexF64", Trivial, ComplexF64),
                    ("U1Irrep/ComplexF32", U1Irrep, ComplexF32),
                    ("SU2Irrep/ComplexF32", SU2Irrep, ComplexF32),
                )
                H_cpu, P, V = _heisenberg_chain(ComplexF64, sym, L)
                Random.seed!(101)
                ψ0_cpu = FiniteMPS(L, P, V)

                # Reference CPU DMRG2
                alg_dmrg2 = DMRG2(; trunc = truncrank(8), tol = 1.0e-10, maxiter = 15, verbosity = 0)
                ψ_ref, _, _ = find_groundstate(ψ0_cpu, H_cpu, alg_dmrg2)
                E_ref = real(expectation_value(ψ_ref, H_cpu))

                # Adapt to GPU and run ZERO alg_svd/alg_orth kwarg DMRG2
                ψ0_gpu = adapt(CuVector{Tgpu}, ψ0_cpu)
                H_gpu = adapt(CuVector{Tgpu}, H_cpu)
                ext._reclaim_host_scratch!()
                @test isempty(ext._HOST_SCRATCH)
                tol_dmrg = real(Tgpu) === Float64 ? 1.0e-9 : 1.0e-5
                alg_gpu_dmrg2 = DMRG2(; trunc = truncrank(8), tol = tol_dmrg, maxiter = 6, verbosity = 0)
                ψ_gs_gpu, _, _ = find_groundstate(ψ0_gpu, H_gpu, alg_gpu_dmrg2)
                # Confirm TieredGPUSVD/TieredGPUQR engaged automatically via host scratch usage
                @test !isempty(ext._HOST_SCRATCH)
                E_gpu = real(expectation_value(ψ_gs_gpu, H_gpu))
                @test abs(Float64(E_gpu) - Float64(E_ref)) < 5.0e-6

                # Zero-kwarg TDVP (1-site, engages TieredGPUQR)
                dt = 0.05
                t0_gpu = zero(real(Tgpu))
                dt_gpu = real(Tgpu)(dt)
                ψ_tdvp_ref, _ = timestep(ψ0_cpu, H_cpu, 0.0, dt, TDVP())
                E_t0 = real(expectation_value(ψ0_cpu, H_cpu))
                ext._reclaim_host_scratch!()
                ψ_tdvp_gpu, _ = timestep(ψ0_gpu, H_gpu, t0_gpu, dt_gpu, TDVP())
                @test !isempty(ext._HOST_SCRATCH)
                @test abs(Float64(real(expectation_value(ψ_tdvp_gpu, H_gpu))) - Float64(E_t0)) < 5.0e-6
                ov_tdvp = abs(dot(adapt(Vector{ComplexF64}, ψ_tdvp_gpu), ψ_tdvp_ref)) /
                    (norm(ψ_tdvp_gpu) * norm(ψ_tdvp_ref))
                @test abs(1.0 - ov_tdvp) < 5.0e-6

                # Also exercise zero-kwarg 1-site DMRG (TieredGPUQR) & 2-site TDVP2 (TieredGPUSVD)
                if Tgpu === ComplexF32 && sym === Trivial
                    ext._reclaim_host_scratch!()
                    ψ_gs1_gpu, _, _ = find_groundstate(
                        ψ_gs_gpu, H_gpu, DMRG(; tol = tol_dmrg, maxiter = 3, verbosity = 0)
                    )
                    @test !isempty(ext._HOST_SCRATCH)
                    @test abs(Float64(real(expectation_value(ψ_gs1_gpu, H_gpu))) - Float64(E_ref)) < 5.0e-6

                    ψ_tdvp2_ref, _ = timestep(ψ0_cpu, H_cpu, 0.0, dt, TDVP2(; trunc = truncrank(8)))
                    ext._reclaim_host_scratch!()
                    ψ_tdvp2_gpu, _ = timestep(ψ0_gpu, H_gpu, t0_gpu, dt_gpu, TDVP2(; trunc = truncrank(8)))
                    @test !isempty(ext._HOST_SCRATCH)
                    ov_tdvp2 = abs(dot(adapt(Vector{ComplexF64}, ψ_tdvp2_gpu), ψ_tdvp2_ref)) /
                        (norm(ψ_tdvp2_gpu) * norm(ψ_tdvp2_ref))
                    @test abs(1.0 - ov_tdvp2) < 5.0e-6
                end
            end
        ext._reclaim_host_scratch!()
        ext._reclaim_svd_params!()
    end

    @testset "CUDA: Runtime FP32/FP64 probe & adaptive low-FP64 F32-first escalation" begin
        ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
        rng = MersenneTwister(129)
        dev_id = Int(CUDA.deviceid(CUDA.device()))

        # Hardware probe returns a finite positive Float64 and caches consistently
        ext._reset_gpu_fp64_probe_cache!()
        r1 = MPSKit.gpu_fp32_to_fp64_ratio()
        r2 = MPSKit.gpu_fp32_to_fp64_ratio()
        @test r1 isa Float64 && isfinite(r1) && r1 > 0.0
        @test r1 == r2
        @test haskey(ext._GPU_FP64_RATIO_CACHE, dev_id)
        @test ext._GPU_FP64_RATIO_CACHE[dev_id] == r1

        # Env override validation & precedence
        @test_throws ArgumentError ext._set_gpu_fp64_ratio_override!(0.0)
        @test_throws ArgumentError ext._set_gpu_fp64_ratio_override!(NaN)
        prev_env = get(ENV, "MPSKIT_GPU_FP64_MODE", nothing)
        try
            ENV["MPSKIT_GPU_FP64_MODE"] = "low_fp64"
            @test MPSKit.gpu_fp32_to_fp64_ratio() == 64.0
            @test ext._gpu_is_low_fp64(dev_id) === true
            ENV["MPSKIT_GPU_FP64_MODE"] = "always"
            @test MPSKit.gpu_fp32_to_fp64_ratio() == 1.0
            @test ext._gpu_is_low_fp64(dev_id) === false
            # Internal override takes precedence over ENV
            ext._set_gpu_fp64_ratio_override!(32.0)
            @test MPSKit.gpu_fp32_to_fp64_ratio() == 32.0
            @test ext._gpu_is_low_fp64(dev_id) === true

            # Clear internal override before testing fast-FP64 ENV mode
            ext._set_gpu_fp64_ratio_override!(nothing)
            ENV["MPSKIT_GPU_FP64_MODE"] = "always"
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(), Float32, 4, 256, dev_id) === false
            @test ext._gpu_prefer_f32_first_qr(TieredGPUQR(), Float32, dev_id) === false

            # Re-enable low-FP64 override for policy & escalation tests
            ext._set_gpu_fp64_ratio_override!(32.0)

            # Policy predicates: fast-FP64, low-FP64, explicit promote_f64=false, adaptive_f64=false, huge single block
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(), Float32, 4, 256, dev_id) === true
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(), Float32, 1, 256, dev_id) === true
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(), Float32, 1, 768, dev_id) === false
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(), Float64, 4, 256, dev_id) === false
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(; adaptive_f64 = false), Float32, 4, 256, dev_id) === false
            @test ext._gpu_prefer_f32_first_svd(TieredGPUSVD(; promote_f64 = false), Float32, 4, 256, dev_id) === false
            @test ext._gpu_prefer_f32_first_qr(TieredGPUQR(), Float32, dev_id) === true
            @test ext._gpu_prefer_f32_first_qr(TieredGPUQR(), Float64, dev_id) === false
            @test ext._gpu_prefer_f32_first_qr(TieredGPUQR(; adaptive_f64 = false), Float32, dev_id) === false
            @test ext._gpu_prefer_f32_first_qr(TieredGPUQR(; promote_f64 = false), Float32, dev_id) === false

            # Simulated low-FP64 GPU: F32-first Gram SVD + automatic per-block F64 escalation
            # on ill-conditioned decay_1e8 multi-sector & single-block tensors (ortho & recon < 1e-5)
            alg_adapt = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 1024, adaptive_f64 = true)
            alg_forced_f64 = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 1024, adaptive_f64 = false)
            P_u1 = U1Space(0 => 1, 1 => 1)
            W_multi = (U1Space(-1 => 16, 0 => 36, 1 => 16) ⊗ P_u1) ← U1Space(-1 => 16, 0 => 36, 1 => 16)
            for (lbl, Wspec) in (
                    ("decay_1e8_tall", ComplexSpace(80) ← ComplexSpace(64)),
                    ("decay_1e8_multi", W_multi),
                )
                for T in (Float32, ComplexF32)
                    T64 = T <: Complex ? ComplexF64 : Float64
                    t = TensorMap{T}(undef, Wspec)
                    for (_, b) in blocks(t)
                        copyto!(b, _make_spec_mat(rng, T, size(b, 1), size(b, 2), :decay_1e8))
                    end
                    t64 = TensorMap(T64.(t.data), Wspec)
                    d = TensorMap(CuVector{T}(t.data), Wspec)
                    _, Sref, _, _ = svd_trunc!(copy(t64); trunc = notrunc())
                    for alg_s in (alg_adapt, alg_forced_f64)
                        U, S, Vh, _ = svd_trunc!(copy(d); alg = alg_s, trunc = notrunc())
                        Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                        @test norm(Uh' * Uh - id(domain(Uh))) <= 1.0e-5
                        @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= 1.0e-5
                        @test norm(Uh * Sh * Vhh - t64) <= 1.0e-5 * max(norm(t64), 1.0)
                        @test isapprox(_svd_svs_sorted(Sh), _svd_svs_sorted(Sref); rtol = 1.0e-5, atol = 1.0e-5)
                    end
                end
            end

            # Simulated low-FP64 GPU: rank-2-like ill-conditioned block triggers F64 escalation
            # (singular values [1, 1e-6, 0, ...])
            W_r2 = ComplexSpace(64) ← ComplexSpace(64)
            for T in (Float32, ComplexF32)
                T64 = T <: Complex ? ComplexF64 : Float64
                Q1 = Matrix(qr(randn(rng, T64, 64, 64)).Q)
                Q2 = Matrix(qr(randn(rng, T64, 64, 64)).Q)
                sv = zeros(Float64, 64); sv[1] = 1.0; sv[2] = 1.0e-6
                A = T.(Q1 * Diagonal(sv) * Q2')
                t64 = TensorMap(T64.(vec(A)), W_r2)
                d = TensorMap(CuVector{T}(vec(A)), W_r2)
                U, S, Vh, _ = svd_trunc!(copy(d); alg = alg_adapt, trunc = truncrank(2))
                Uh, Sh, Vhh = _to_host_tm(U), _to_host_diag(S), _to_host_tm(Vh)
                @test norm(Uh' * Uh - id(domain(Uh))) <= 1.0e-5
                @test norm(Vhh * Vhh' - id(codomain(Vhh))) <= 1.0e-5
                @test norm(Uh * Sh * Vhh - t64) <= 1.0e-5 * max(norm(t64), 1.0)
            end

            # Simulated low-FP64 GPU: F32 Gram noise-floor tail guards for trunctol cutoff & error
            W_tail = ComplexSpace(64) ← ComplexSpace(64)
            for T in (Float32, ComplexF32)
                T64 = T <: Complex ? ComplexF64 : Float64
                Q1 = Matrix(qr(randn(rng, T64, 64, 64)).Q)
                Q2 = Matrix(qr(randn(rng, T64, 64, 64)).Q)

                # Counterexample 1: σ = [1.0, 2e-4, 0...] with trunctol(atol = 1e-4) must keep rank 2
                sv_cut = zeros(Float64, 64); sv_cut[1] = 1.0; sv_cut[2] = 2.0e-4
                A_cut = T.(Q1 * Diagonal(sv_cut) * Q2')
                t64_cut = TensorMap(T64.(vec(A_cut)), W_tail)
                d_cut = TensorMap(CuVector{T}(vec(A_cut)), W_tail)
                tr_cut = trunctol(; atol = 1.0e-4)
                U_c, S_c, Vh_c, ϵ_c = svd_trunc!(copy(d_cut); alg = alg_adapt, trunc = tr_cut)
                _, S_cref, _, ϵ_cref = svd_trunc!(copy(t64_cut); trunc = tr_cut)
                svs_c = _svd_svs_sorted(_to_host_diag(S_c))
                svs_cref = _svd_svs_sorted(S_cref)
                @test length(svs_c) == 2 && length(svs_cref) == 2
                @test isapprox(svs_c, svs_cref; rtol = 1.0e-3, atol = 1.0e-6)
                @test abs(Float64(ϵ_c) - ϵ_cref) <= 1.0e-5

                # Counterexample 2: σ = [1.0, 0.05, 1e-5, 1e-6...] with trunctol(atol = 1e-3)
                # must report accurate truncation error matching F64 reference (not inflated ~1e-3)
                sv_err = zeros(Float64, 64)
                sv_err[1] = 1.0; sv_err[2] = 0.05
                for j in 3:64
                    sv_err[j] = 1.0e-5 * 10.0^(-(j - 3) / 10.0)
                end
                A_err = T.(Q1 * Diagonal(sv_err) * Q2')
                t64_err = TensorMap(T64.(vec(A_err)), W_tail)
                d_err = TensorMap(CuVector{T}(vec(A_err)), W_tail)
                tr_err = trunctol(; atol = 1.0e-3)
                U_e, S_e, Vh_e, ϵ_e = svd_trunc!(copy(d_err); alg = alg_adapt, trunc = tr_err)
                _, S_eref, _, ϵ_eref = svd_trunc!(copy(t64_err); trunc = tr_err)
                @test length(_svd_svs_sorted(_to_host_diag(S_e))) == 2
                @test abs(Float64(ϵ_e) - ϵ_eref) <= 1.0e-5
                @test norm(_to_host_tm(U_e)' * _to_host_tm(U_e) - id(domain(U_e))) <= 1.0e-5
                @test norm(_to_host_tm(Vh_e) * _to_host_tm(Vh_e)' - id(codomain(Vh_e))) <= 1.0e-5
            end

            # Simulated low-FP64 GPU: F32-first CholeskyQR2 escalates to F64 CholeskyQR2 on ill-conditioned QR/LQ
            W_qr = ComplexSpace(128) ← ComplexSpace(80)
            W_lq = ComplexSpace(80) ← ComplexSpace(128)
            alg_qr_adapt = TieredGPUQR(; cpu_max_dim = 0, cpu_total_max = 0, use_cholesky_qr2 = true, positive = true, adaptive_f64 = true)
            alg_qr_f64 = TieredGPUQR(; cpu_max_dim = 0, cpu_total_max = 0, use_cholesky_qr2 = true, positive = true, adaptive_f64 = false)
            for T in (Float32, ComplexF32)
                T64 = T <: Complex ? ComplexF64 : Float64
                A_sh = zeros(T, 128, 80)
                for i in 1:80
                    A_sh[i, i] = one(T)
                end
                A_sh[1, 2] = T(1.0e6)
                h_qr = TensorMap(T64.(vec(A_sh)), W_qr)
                d_qr = TensorMap(CuVector{T}(vec(A_sh)), W_qr)
                A_lq = Matrix{T}(A_sh')
                h_lq = TensorMap(T64.(vec(A_lq)), W_lq)
                d_lq = TensorMap(CuVector{T}(vec(A_lq)), W_lq)
                for alg_q in (alg_qr_adapt, alg_qr_f64)
                    Q, R = left_orth!(copy(d_qr); alg = alg_q)
                    Qh, Rh = _to_host_tm(Q), _to_host_tm(R)
                    @test norm(Qh' * Qh - id(domain(Qh))) <= 1.0e-4
                    @test norm(Qh * Rh - h_qr) <= 1.0e-4 * norm(h_qr)
                    _check_pos_diag(Rh, 1.0e-4)

                    L, Qr = right_orth!(copy(d_lq); alg = alg_q)
                    Lh, Qrh = _to_host_tm(L), _to_host_tm(Qr)
                    @test norm(Qrh * Qrh' - id(codomain(Qrh))) <= 1.0e-4
                    @test norm(Lh * Qrh - h_lq) <= 1.0e-4 * norm(h_lq)
                    _check_pos_diag(Lh, 1.0e-4)
                end
            end

            # Regression test (A9): second F32-first escalation pass must preserve `block_strict`
            # so rank-deficient blocks with tight `atol` route to exact `gesvd` instead of `gesvdp`.
            # Construct 2 U1 sectors where block 0 triggers F64 escalation on pass 1 and its
            # corrected spectrum shifts `truncrank` / `inds` to expose block 1 on pass 2.
            ext._set_gpu_fp64_ratio_override!(64.0)
            W_esc = U1Space(0 => 140, 1 => 140) ← U1Space(0 => 140, 1 => 140)
            t_esc = TensorMap{Float32}(undef, W_esc)
            Q0a = Matrix(qr(randn(rng, Float64, 140, 140)).Q)
            Q0b = Matrix(qr(randn(rng, Float64, 140, 140)).Q)
            # Block 0: σ1=1, σ2..3=1e-6 (below F32 gram floor), rest 0 -> escalates on pass 1
            sv0 = zeros(Float64, 140); sv0[1] = 1.0; sv0[2] = 1.0e-6; sv0[3] = 5.0e-7
            copyto!(block(t_esc, U1Irrep(0)), Float32.(Q0a * Diagonal(sv0) * Q0b'))
            Q1a = Matrix(qr(randn(rng, Float64, 140, 140)).Q)
            Q1b = Matrix(qr(randn(rng, Float64, 140, 140)).Q)
            # Block 1: σ1=0.5, σ2=2e-6 (strictly rank-2 with tight atol), rest 0
            sv1 = zeros(Float64, 140); sv1[1] = 0.5; sv1[2] = 2.0e-6
            copyto!(block(t_esc, U1Irrep(1)), Float32.(Q1a * Diagonal(sv1) * Q1b'))
            d_esc = TensorMap(CuVector{Float32}(t_esc.data), W_esc)
            # Also verify `escalate_f64_gram` second-pass call directly threads `block_strict`
            alg_esc = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 1024, adaptive_f64 = true)
            tr_esc = trunctol(; atol = 1.0e-7)
            Ue, Se, Vhe, _ = svd_trunc!(copy(d_esc); alg = alg_esc, trunc = tr_esc)
            _, Seref, _, _ = svd_trunc!(TensorMap(Float64.(t_esc.data), W_esc); trunc = tr_esc)
            @test length(_svd_svs_sorted(_to_host_diag(Se))) == length(_svd_svs_sorted(Seref))
            @test norm(_to_host_tm(Ue)' * _to_host_tm(Ue) - id(domain(Ue))) <= 1.0e-5
            @test norm(_to_host_tm(Vhe) * _to_host_tm(Vhe)' - id(codomain(Vhe))) <= 1.0e-5
            # Verify via source-level check that the second-pass call passes `block_strict` (not 5-arg default)
            # and that `_CAPTURE_STREAM_POOL` is bounded & drained by `reclaim_gpu_caches!` (A8).
            svd_src = read(joinpath(pkgdir(MPSKit), "ext", "mpskit_gpu_svd.jl"), String)
            @test !occursin("_exact_fallback_block!(A_c, d, cpu_fb_thresh, salg.promote_f64, f64_sc)", svd_src)

            # Regression test (A8): `_CAPTURE_STREAM_POOL` is bounded and drained by `reclaim_gpu_caches!`
            ext.reclaim_gpu_caches!()
            ctx = ext._cuda_ctx()
            cid = ext._gemm_ctx_id(ctx)
            cap_limit = ext._CAPTURE_STREAM_POOL_MAX_PER_CTX
            streams = [CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) for _ in 1:(cap_limit + 5)]
            for s in streams
                ext._checkin_capture_stream!(ctx, cid, s)
            end
            @test length(ext._CAPTURE_STREAM_POOL[cid]) == cap_limit
            ext.reclaim_gpu_caches!()
            @test !haskey(ext._CAPTURE_STREAM_POOL, cid) || isempty(ext._CAPTURE_STREAM_POOL[cid])

            # Regression test (B11): `_with_cached_cutensor` narrowed to `_CuGemmTensor` (CPU returns identity, zero allocs)
            t_cpu_b11 = TensorMap(randn(rng, ComplexF64, 4, 4), ComplexSpace(4) ← ComplexSpace(4))
            bk_def = TensorOperations.DefaultBackend()
            @test MPSKit._with_cached_cutensor(bk_def, t_cpu_b11) === bk_def
            @test (@allocated MPSKit._with_cached_cutensor(bk_def, t_cpu_b11)) == 0
            t_gpu_b11 = TensorMap(CuVector{ComplexF64}(t_cpu_b11.data), space(t_cpu_b11))
            @test MPSKit._with_cached_cutensor(bk_def, t_gpu_b11) === MPSKit.cached_cutensor_backend()
            @test MPSKit._with_cached_cutensor(bk_def, t_gpu_b11') === MPSKit.cached_cutensor_backend()

            # Explicit promote_f64 = false never escalates in low-FP64 mode
            ext._set_gpu_fp64_ratio_override!(64.0)
            alg_no_f64 = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 0, promote_f64 = false, adaptive_f64 = true)
            W_jac = ComplexSpace(160) ← ComplexSpace(128)
            A_jac = randn(rng, Float32, 160, 128)
            h_jac = TensorMap(vec(A_jac), W_jac)
            Uj, Sj, Vhj, _ = svd_trunc!(TensorMap(CuVector{Float32}(vec(A_jac)), W_jac); alg = alg_no_f64, trunc = notrunc())
            @test norm(_to_host_tm(Uj) * _to_host_diag(Sj) * _to_host_tm(Vhj) - h_jac) <= 1.0e-3 * norm(h_jac)

            # Regression test (VG-04): multi-bucket _run_tier2_gram! (small_le32 + single + batched)
            W_mb = U1Space(0 => 16, 1 => 24, 2 => 40, 3 => 48, 4 => 48, 5 => 64) ←
                U1Space(0 => 20, 1 => 28, 2 => 44, 3 => 52, 4 => 52, 5 => 68)
            h_mb = randn(rng, ComplexF64, W_mb)
            d_mb = TensorMap(CuVector{ComplexF64}(h_mb.data), W_mb)
            alg_mb = TieredGPUSVD(; cpu_max_elems = 0, cpu_total_max = 0, gram_max_dim = 256, promote_f64 = false)
            Umb, Smb, Vmb, _ = svd_trunc!(copy(d_mb); alg = alg_mb, trunc = truncrank(180))
            Umb_r, Smb_r, Vmb_r, _ = svd_trunc!(h_mb; trunc = truncrank(180))
            @test maximum(abs.(_svd_svs_sorted(_to_host_diag(Smb)) .- _svd_svs_sorted(Smb_r))) <= 1.0e-11
            @test norm(_to_host_tm(Umb) * _to_host_diag(Smb) * _to_host_tm(Vmb) - Umb_r * Smb_r * Vmb_r) <= 1.0e-10

            # Fault-injection test (VG-05): _exact_fallback_block! (promote_f64 = false) & _recover_gram_block!
            # free all allocated GPU temporaries on exception without GC.gc().
            A_fi = CUDA.randn(Float32, 64, 64)
            d_bad = ext._BlockDesc(1, 48, 48, 48, 0, 48 * 48) # mismatched size triggers exception in svd_compact!
            CUDA.synchronize()
            u0 = CUDA.used_memory()
            @test_throws Exception ext._exact_fallback_block!(A_fi, d_bad, 0, false)
            CUDA.synchronize()
            @test CUDA.used_memory() == u0
            eig_fi = CUDA.randn(Float32, 8, 8, 1)
            U_bad = CUDA.zeros(Float32, 16, 2)
            Vh_bad = CUDA.zeros(Float32, 2, 16)
            A_rec = CUDA.randn(Float32, 8, 8)
            CUDA.synchronize()
            u0 = CUDA.used_memory()
            @test_throws Exception ext._recover_gram_block!(U_bad, Vh_bad, A_rec, eig_fi, Int32(1), Int32(8), [1, 3], Float32[1.0, 0.5], true)
            CUDA.synchronize()
            @test CUDA.used_memory() == u0
            ext._safe_unsafe_free!(A_fi); ext._safe_unsafe_free!(eig_fi)
            ext._safe_unsafe_free!(U_bad); ext._safe_unsafe_free!(Vh_bad); ext._safe_unsafe_free!(A_rec)

            # Fault-injection test (VG-03): _to_bt_pair! releases both factors on exception in 1st or 2nd conversion.
            V_ok = U1Space(0 => 32, 1 => 32)
            V_half = U1Space(0 => 16, 1 => 16)
            W_ok = V_ok ← V_ok
            S_ok1 = SumSpace(V_ok) ← SumSpace(V_ok)
            S_ok2 = SumSpace(V_half, V_half) ← SumSpace(V_half, V_half)
            S_bad = SumSpace(Z2Space(0 => 16), Z2Space(0 => 16)) ← SumSpace(Z2Space(0 => 16), Z2Space(0 => 16))
            CUDA.synchronize()
            u_base = CUDA.used_memory()
            for (S1, S2) in ((S_bad, S_ok1), (S_ok1, S_bad), (S_ok2, S_bad))
                f1_t = adapt(CuVector{ComplexF32}, randn(rng, ComplexF32, W_ok))
                f2_t = adapt(CuVector{ComplexF32}, randn(rng, ComplexF32, W_ok))
                @test_throws Exception ext._to_bt_pair!(f1_t, S1, f2_t, S2, ())
                CUDA.synchronize()
                @test CUDA.used_memory() == u_base
            end

            # Regression test (VG-02): _unpin_cutensor_graph_stream! frees idle matching workspace when stream is given,
            # while leaving `in_use > 0` entries and `stream === nothing` calls intact.
            cache_vg2 = MPSKit.cached_cutensor_backend().cache
            s_vg2 = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
            ctx_vg2 = ext._cuda_ctx()
            sid_vg2 = ext._gemm_stream_id(s_vg2)
            wk_vg2 = (ext._gemm_ctx_id(ctx_vg2), sid_vg2)
            buf_vg2 = CUDA.CuVector{UInt8, CUDA.DeviceMemory}(undef, 4 * 1024 * 1024)
            w_vg2 = ext._SharedCuTensorWorkspace(ctx_vg2, sid_vg2, buf_vg2, 0, true, WeakRef(s_vg2), CUDA.CuVector{UInt8, CUDA.DeviceMemory}[])
            lock(() -> (cache_vg2.shared_workspaces[wk_vg2] = w_vg2), cache_vg2.lock)
            ext._unpin_cutensor_graph_stream!(sid_vg2, nothing)
            @test haskey(cache_vg2.shared_workspaces, wk_vg2) && !w_vg2.pinned_for_graph
            w_vg2.pinned_for_graph = true; w_vg2.pinned_stream = WeakRef(s_vg2); w_vg2.in_use = 1
            ext._unpin_cutensor_graph_stream!(sid_vg2, s_vg2)
            @test haskey(cache_vg2.shared_workspaces, wk_vg2) && !w_vg2.pinned_for_graph
            w_vg2.pinned_for_graph = true; w_vg2.pinned_stream = WeakRef(s_vg2); w_vg2.in_use = 0
            CUDA.synchronize(s_vg2)
            u0 = CUDA.used_memory()
            ext._unpin_cutensor_graph_stream!(sid_vg2, s_vg2)
            @test !haskey(cache_vg2.shared_workspaces, wk_vg2)
            CUDA.synchronize(s_vg2)
            @test CUDA.used_memory() < u0
        finally
            ext._set_gpu_fp64_ratio_override!(nothing)
            if prev_env === nothing
                delete!(ENV, "MPSKIT_GPU_FP64_MODE")
            else
                ENV["MPSKIT_GPU_FP64_MODE"] = prev_env
            end
        end
    end
end
