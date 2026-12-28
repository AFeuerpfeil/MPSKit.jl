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
using Serialization

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

# Minimal custom `DenseVector` subtype (not `Vector` or `CuVector`) to verify opt-in packing
# never attempts `SubArray` carving on unknown `DenseVector` backends.
struct _CustomDenseVec{T} <: DenseVector{T}
    data::Vector{T}
end
_CustomDenseVec{T}(::UndefInitializer, n::Integer) where {T} =
    _CustomDenseVec{T}(Vector{T}(undef, n))
Base.size(v::_CustomDenseVec) = size(v.data)
Base.IndexStyle(::Type{<:_CustomDenseVec}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::_CustomDenseVec, i::Int) = v.data[i]
Base.@propagate_inbounds Base.setindex!(v::_CustomDenseVec, x, i::Int) = (v.data[i] = x; v)
Base.similar(v::_CustomDenseVec, ::Type{S}, dims::Dims{1}) where {S} =
    _CustomDenseVec{S}(Vector{S}(undef, dims[1]))
Base.copyto!(dst::_CustomDenseVec, src::_CustomDenseVec) = (copyto!(dst.data, src.data); dst)
Base.pointer(v::_CustomDenseVec) = pointer(v.data)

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
            @static if VERSION >= v"1.11"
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

                # Non-contiguous manually constructed QP must NOT be mutated by flatstorage
                # and must safely return `nothing` (falling back to OrthonormalBasis).
                sep_Xs = [copy(x) for x in ϕ1.Xs]
                ϕ_sep = QPCtor === LeftGaugedQP ?
                    LeftGaugedQP(ϕ1.left_gs, ϕ1.right_gs, ϕ1.VLs, sep_Xs, ϕ1.momentum) :
                    RightGaugedQP(ϕ1.left_gs, ϕ1.right_gs, sep_Xs, ϕ1.VRs, ϕ1.momentum)
                first_nz = findfirst(x -> !isempty(x.data), ϕ_sep.Xs)
                x_orig = ϕ_sep.Xs[first_nz]
                @test KrylovKit.flatstorage(ϕ_sep) === nothing
                @test ϕ_sep.Xs[first_nz] === x_orig
                @test !KrylovKit.flatcompatible(ϕ1, ϕ_sep)
                @test KrylovKit.allocate_basis(StridedBasisSpec(), ϕ_sep, 4) isa KrylovKit.OrthonormalBasis

                # Disambiguation: flatcompatible(qp, TensorMap) & (TensorMap, qp) are unambiguous `false`
                @test !KrylovKit.flatcompatible(ϕ1, ϕ1.Xs[first_nz])
                @test !KrylovKit.flatcompatible(ϕ1.Xs[first_nz], ϕ1)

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
            else
                @test f1 === nothing
                @test f2 === nothing
                @test !KrylovKit.flatcompatible(ϕ1, ϕ2)
                @test KrylovKit.allocate_basis(StridedBasisSpec(), ϕ1, 6) isa KrylovKit.OrthonormalBasis
            end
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

    _fast_tests || @testset "GC rooting, non-mutation, zero-channel, non-bits & serialization regressions ($QPCtor)" for QPCtor in (LeftGaugedQP, RightGaugedQP)
        ψ = FiniteMPS(randn, Float64, 6, ℂ^2, ℂ^6)
        normalize!(ψ)
        qp = QPCtor(randn, ψ)
        idx = findfirst(x -> !isempty(x.data), qp.Xs)
        @test idx !== nothing

        @static if VERSION >= v"1.11"
            collectgc() = foreach(_ -> GC.gc(true), 1:4)

            # 1. Retained X stays valid after dropping parent QP
            @noinline function _detached_x(src, site)
                q = copy(src)
                x = q.Xs[site]
                w = WeakRef(x.data.ref.mem)
                return (x, w, copy(x.data))
            end
            x_det, w_det, ref_det = _detached_x(qp, idx)
            collectgc()
            @test w_det.value !== nothing
            @test x_det.data == ref_det
            @test copy(x_det).data == ref_det
            @test deepcopy(x_det).data == ref_det

            # 2. flatstorage span stays rooted even if qp.Xs[idx] is replaced afterward
            @noinline function _replaced_x_span(src, site)
                q = copy(src)
                f = KrylovKit.flatstorage(q)
                w = WeakRef(q.Xs[site].data.ref.mem)
                ref = copy(f)
                q.Xs[site] = copy(q.Xs[site])
                f2 = KrylovKit.flatstorage(q)
                return (w, f, ref, f2)
            end
            w_rep, f_rep, ref_rep, f2_rep = _replaced_x_span(qp, idx)
            @test f2_rep === nothing
            GC.@preserve f_rep begin
                collectgc()
                @test w_rep.value !== nothing
                @test f_rep == ref_rep
            end

            # 3. wrapflat roots col.ref.mem (not resizable col::Vector), so sizehint! cannot UAF
            @noinline function _wrapped_col_sizehint(src, site)
                col = copy(KrylovKit.flatstorage(src))
                q = KrylovKit.wrapflat(src, col)
                w = WeakRef(col.ref.mem)
                old_ptr = pointer(col)
                ref = copy(q.Xs[site].data)
                sizehint!(col, 100_000)
                return (w, q, old_ptr != pointer(col), old_ptr == pointer(q.Xs[site].data), ref)
            end
            w_col, q_col, moved, eq_ptr, ref_col = _wrapped_col_sizehint(qp, idx)
            GC.@preserve q_col begin
                collectgc()
                @test moved
                @test eq_ptr
                @test w_col.value !== nothing
                @test q_col.Xs[idx].data == ref_col
            end
        end

        # 4. Arithmetic (`+`, `-`, `scale`, `add`, `with_momentum`) yields contiguous QPs on >= 1.11,
        #    never detaches an existing X alias, and rejects mismatched length/space.
        q_sum = qp + qp
        q_diff = qp - qp
        @test norm(q_diff) == 0.0
        @static if VERSION >= v"1.11"
            @test MPSKit._qp_check_contiguous(q_sum.Xs)[1]
            x_alias = q_sum.Xs[idx]
            f_sum = KrylovKit.flatstorage(q_sum)
            @test f_sum !== nothing
            @test x_alias === q_sum.Xs[idx]
            x_alias.data[1] += 2.0
            @test f_sum[1] == x_alias.data[1]
            @test MPSKit._qp_check_contiguous(q_diff.Xs)[1]
        else
            @test KrylovKit.flatstorage(q_sum) === nothing
        end

        # Length and space mismatch checks on `+` and `-` (no silent zip truncation),
        # including bond-1 unequal-length FiniteMPS QPs (lengths 2 vs 3) for both gauges.
        ψ_len2 = FiniteMPS(randn, Float64, 2, ℂ^2, ℂ^1)
        ψ_len3 = FiniteMPS(randn, Float64, 3, ℂ^2, ℂ^1)
        qp_len2 = QPCtor(randn, ψ_len2)
        qp_len3 = QPCtor(randn, ψ_len3)
        @test_throws DimensionMismatch qp_len2 + qp_len3
        @test_throws DimensionMismatch qp_len3 - qp_len2
        ψ_short = FiniteMPS(randn, Float64, 4, ℂ^2, ℂ^6)
        qp_short = QPCtor(randn, ψ_short)
        @test_throws DimensionMismatch qp + qp_short
        @test_throws DimensionMismatch qp - qp_short
        ψ_other = FiniteMPS(randn, Float64, 6, ℂ^2, ℂ^4)
        qp_other = QPCtor(randn, ψ_other)
        @test_throws SpaceMismatch qp + qp_other
        @test_throws SpaceMismatch qp - qp_other

        # 5. copy, deepcopy, serialization & arithmetic
        io = IOBuffer()
        serialize(io, qp)
        seekstart(io)
        q_ser = deserialize(io)
        x_axpy = copy(qp)
        axpy!(2.0, qp, x_axpy)
        @test norm(copy(qp) - qp) == 0.0
        @test norm(deepcopy(qp) - qp) == 0.0
        @test norm(q_ser - qp) == 0.0
        @test norm(x_axpy - 3 * qp) <= 1e-13 * max(1.0, norm(qp))
        @test norm(zerovector(qp)) == 0.0
        @test @inferred(similar(qp)) isa typeof(qp)

        # 6. Zero-channel QP (`U1Irrep(100)`): total == 0 must not fail with SubArray MethodError
        ψ_u1 = FiniteMPS(randn, ComplexF64, 4, U1Space(0 => 1, 1 => 1), U1Space(0 => 2, 1 => 2); right = U1Space(1 => 1))
        r_zero = QPCtor(randn, ψ_u1; sector = U1Irrep(100))
        f_zero = KrylovKit.flatstorage(r_zero)
        @static if VERSION >= v"1.11"
            @test f_zero !== nothing
            @test length(f_zero) == 0
            @test f_zero isa Vector{ComplexF64}
            w_zero = KrylovKit.wrapflat(r_zero, f_zero)
            @test typeof(w_zero) === typeof(r_zero)
            @test length(w_zero) == length(r_zero)
        else
            @test f_zero === nothing
            @test KrylovKit.allocate_basis(StridedBasisSpec(), r_zero, 4) isa KrylovKit.OrthonormalBasis
        end

        # 7. Non-bits scalar type (`BigFloat`): falls back to canonical TensorKit initialization
        q_big = similar(qp, BigFloat)
        @test isassigned(q_big.Xs[idx].data, 1)
        @test KrylovKit.flatstorage(q_big) === nothing
        @test KrylovKit.allocate_basis(StridedBasisSpec(), q_big, 4) isa KrylovKit.OrthonormalBasis

        # 8. Mixed scalar types (Float32 ground state, ComplexF32 QP)
        ψ_f32 = FiniteMPS(randn, Float32, 6, ℂ^2, ℂ^6)
        r_f32 = QPCtor(randn, ψ_f32)
        c_f32 = similar(r_f32, ComplexF32)
        f_cf32 = KrylovKit.flatstorage(c_f32)
        @static if VERSION >= v"1.11"
            @test f_cf32 !== nothing
            @test eltype(f_cf32) === ComplexF32
            f_cf32 .= ComplexF32(1, 1)
            b_cf32 = KrylovKit.wrapflat(c_f32, f_cf32)
            @test typeof(b_cf32) === typeof(c_f32)
            @test dot(b_cf32, b_cf32) ≈ dot(f_cf32, f_cf32) rtol = 1e-6
            @test b_cf32.momentum == c_f32.momentum
        else
            @test f_cf32 === nothing
            @test KrylovKit.allocate_basis(StridedBasisSpec(), c_f32, 4) isa KrylovKit.OrthonormalBasis
        end

        # 9. Flatcompatible disambiguation against TensorMap
        @test !KrylovKit.flatcompatible(qp, qp.Xs[idx])
        @test !KrylovKit.flatcompatible(qp.Xs[idx], qp)

        # 10. Custom unknown `DenseVector` storage: opt-in packing skips it cleanly (no SubArray MethodError)
        custom_Xs = [TensorMap(_CustomDenseVec(copy(x.data)), space(x)) for x in qp.Xs]
        qp_custom = QPCtor === LeftGaugedQP ?
            LeftGaugedQP(qp.left_gs, qp.right_gs, qp.VLs, custom_Xs, qp.momentum) :
            RightGaugedQP(qp.left_gs, qp.right_gs, custom_Xs, qp.VRs, qp.momentum)
        @test !MPSKit._qp_can_pack_storage(_CustomDenseVec{Float64}, Float64)
        qp_custom_sim = similar(qp_custom)
        @test typeof(qp_custom_sim) === typeof(qp_custom)
        @test KrylovKit.flatstorage(qp_custom) === nothing
        @test KrylovKit.allocate_basis(StridedBasisSpec(), qp_custom, 4) isa KrylovKit.OrthonormalBasis

        # 11. Threaded refcount cleanup: `_PINNED_QP_MEMS` returns to baseline after GC
        @static if VERSION >= v"1.11"
            collectgc()
            n_before = @lock MPSKit._PINNED_QP_MEMS_LOCK length(MPSKit._PINNED_QP_MEMS)
            Threads.@threads for _ in 1:200
                x = copy(qp)
                f = KrylovKit.flatstorage(x)
                @assert KrylovKit.flatstorage(KrylovKit.wrapflat(x, f)) == f
            end
            collectgc()
            n_after = @lock MPSKit._PINNED_QP_MEMS_LOCK length(MPSKit._PINNED_QP_MEMS)
            @test n_after <= n_before
        end
    end
end
