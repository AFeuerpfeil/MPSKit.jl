println("
------------------------------------------------------------
|  CUDA TieredGPUSVD truncation accuracy (wide σ spectrum)  |
------------------------------------------------------------
")

# Regression for the "Gram squares κ(A)" concern: a tensor whose singular values span 1 .. 1e-12 is
# truncated on device with `trunctol` / `truncrank` cutoffs that keep σ far below `sqrt(eps) σ_max`.
# Both the default device routing (`_resolve_svd_alg`) and a direct `TruncatedAlgorithm{TieredGPUSVD}`
# call (Gram path forced, relying on its internal conditioning guard) must reproduce the exact CPU
# LAPACK kept singular values to `~1e3 eps σ_max` (a pure Gram `eigh` would be off by
# `~eps σ_max² / σ`, i.e. ≳ 1e-8 at σ = 1e-9 in Float64).

using Test
using LinearAlgebra
using Random
using Adapt
using CUDA
using TensorKit
using MatrixAlgebraKit
using MatrixAlgebraKit: TruncatedAlgorithm, truncrank, trunctol, svd_trunc
using MPSKit
using MPSKit: TieredGPUSVD

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

_tsa_host(t::TensorMap) = TensorMap(Array(t.data), space(t))
_tsa_host(d::DiagonalTensorMap) = DiagonalTensorMap(Array(d.data), d.domain)

# Fill every block with `U diag(σ) Vᴴ`, σ log-spaced over `[smax, smax * 1e-12]` (per-block scale).
function _tsa_wide_spectrum_tensor(rng, ::Type{T}, W) where {T}
    t = zeros(T, W)
    for (k, (c, b)) in enumerate(blocks(t))
        m, n = size(b)
        r = min(m, n)
        σ = (1.0 / k) .* 10.0 .^ range(0, -12; length = r)
        U = Matrix(qr(randn(rng, ComplexF64, m, r)).Q)[:, 1:r]
        V = Matrix(qr(randn(rng, ComplexF64, n, r)).Q)[:, 1:r]
        A = U * Diagonal(σ) * V'
        copyto!(b, T <: Real ? real.(A) : A)
    end
    return t
end

function _tsa_compare(Sg, Sc, Ug, Vg, Uc, Vc, tol_abs)
    sg = sort(_tsa_host(Sg).data; rev = true)
    sc = sort(Sc.data; rev = true)
    @test length(sg) == length(sc)
    length(sg) == length(sc) || return
    @test maximum(abs.(sg .- sc)) <= tol_abs
    # Truncated reconstruction (gauge invariant) must agree too.
    @test norm(_tsa_host(Ug) * _tsa_host(Sg) * _tsa_host(Vg) - Uc * Sc * Vc) <= tol_abs * sqrt(length(sc))
    return
end

_fast_tests || @testset "TieredGPUSVD kept σ ≪ sqrt(eps) σ_max: $T, $name" for T in
    (Float64, ComplexF64, Float32, ComplexF32), (name, W) in (
        ("Trivial", ComplexSpace(320) ← ComplexSpace(300)),
        ("U1Irrep", U1Space(0 => 300, 1 => 280) ← U1Space(0 => 290, 1 => 300)),
    )
    CUDA.allowscalar(false)
    R = real(T)
    rng = MersenneTwister(20261228)
    t_cpu = _tsa_wide_spectrum_tensor(rng, T, W)
    t_gpu = adapt(CuArray{T}, t_cpu)
    tol_abs = 1.0e3 * Float64(eps(R))
    # `trunctol` compares singular values (`σ`, not weights `σ²`) against `atol`.
    atol = R === Float64 ? 1.0e-9 : 1.0e-5           # Float64: the TEPS = 1e-9 field case
    # truncrank keeping σ down to ~1e-11.6 σ_max (Float64) or ~1e-6 σ_max (Float32 data noise floor)
    ndrop(r) = R === Float64 ? 10 : r ÷ 2
    k = sum(min(size(b)...) - ndrop(min(size(b)...)) for (_, b) in blocks(t_cpu))
    truncs = (
        "trunctol" => trunctol(; atol),
        "truncrank" => truncrank(k),
        "truncrank&trunctol" => truncrank(k) & trunctol(; atol),
    )
    for (tname, trunc) in truncs
        Uc, Sc, Vc, _ = svd_trunc(t_cpu; trunc)
        @testset "$tname default routing" begin
            Ug, Sg, Vg, _ = svd_trunc(t_gpu; trunc)
            _tsa_compare(Sg, Sc, Ug, Vg, Uc, Vc, tol_abs)
        end
        @testset "$tname forced TieredGPUSVD (Gram guard)" begin
            Ug, Sg, Vg, _ = MatrixAlgebraKit.svd_trunc!(copy(t_gpu), nothing, TruncatedAlgorithm(TieredGPUSVD(), trunc))
            _tsa_compare(Sg, Sc, Ug, Vg, Uc, Vc, tol_abs)
        end
        @testset "$tname with MPSKIT_EXACT_SVD_TOL = 1e-10 override" begin
            Ug, Sg, Vg, _ = MPSKit.Defaults.with_config(; exact_svd_tol = 1.0e-10) do
                svd_trunc(t_gpu; trunc)
            end
            _tsa_compare(Sg, Sc, Ug, Vg, Uc, Vc, tol_abs)
        end
    end
end
