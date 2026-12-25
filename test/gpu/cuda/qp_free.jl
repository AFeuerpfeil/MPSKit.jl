using Test
using LinearAlgebra
using Random: MersenneTwister
using Adapt
using CUDA
using KrylovKit
using TensorKit
using MPSKit
using MPSKit: LeftGaugedQP, RightGaugedQP, FiniteMPS

const ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)

@testset "CUDA owned QP deterministic free & DataRef release" begin
    @assert CUDA.functional()
    @assert ext !== nothing
    CUDA.allowscalar(false)

    function _pool_used()
        CUDA.synchronize()
        return Int(CUDA.pool_used())
    end

    # Use a large enough bond dimension so the QP buffer is unmistakably above pool rounding noise.
    @testset "Multi-site & 1-site owned packed QP (_free_temp_qp_xs!)" begin
        P = ℂ^2
        D = ℂ^64
        for L in (1, 2, 4)
            rng = MersenneTwister(100 + L)
            ψ_cpu = FiniteMPS(randn, ComplexF64, L, P, D)
            ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
            qp = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
            nonempty = filter(x -> !isempty(x.data), qp.Xs)
            @test length(nonempty) == L
            total_len = sum(x -> length(x.data), nonempty)
            total_bytes = total_len * sizeof(ComplexF64)
            @test total_bytes >= 64 * 1024

            # Claim 2 regression: packing buffer's own DataRef MUST already be released, so the
            # underlying RefCounted count equals the exact number of non-empty site views (NOT +1).
            rc = nonempty[1].data.data.rc
            @test all(x -> x.data.data.rc === rc, nonempty)
            @test rc.count[] == length(nonempty)

            # For L >= 2, per-site views are still classified as derived (StridedBasis guard intact).
            if L >= 2
                @test all(x -> ext._is_derived_cu_vec(x.data), nonempty)
            end

            # Verify flatstorage sees one contiguous buffer and increments refcount while alive,
            # then releasing flatstorage restores count to length(nonempty).
            f = KrylovKit.flatstorage(qp)
            @test f isa CuVector{ComplexF64}
            @test length(f) == total_len
            @test rc.count[] == length(nonempty) + 1
            CUDA.unsafe_free!(f)
            @test rc.count[] == length(nonempty)

            # Verify deterministic free WITHOUT calling GC.gc().
            used_before = _pool_used()
            MPSKit._free_temp_qp_xs!(qp)
            used_after = _pool_used()
            @test all(x -> x.data.data.freed, nonempty)
            @test rc.count[] == 0
            freed_bytes = used_before - used_after
            @info "QP free L=$L: total_bytes=$total_bytes freed_bytes=$freed_bytes"
            @test freed_bytes >= total_bytes

            # Idempotency: calling again is a safe no-op.
            MPSKit._free_temp_qp_xs!(qp)
            @test all(x -> x.data.data.freed, nonempty)
            @test rc.count[] == 0
        end
    end

    @testset "Direct _qp_pack_contiguous_xs releases buf DataRef" begin
        V = ℂ^16 ← ℂ^16
        spaces = [V, V, V]
        proto = CUDA.zeros(ComplexF64, 1)
        Xs, buf = MPSKit._qp_pack_contiguous_xs(spaces, proto, ComplexF64)
        @test buf.data.freed
        rc = Xs[1].data.data.rc
        @test rc.count[] == 3
        for x in Xs
            @test !x.data.data.freed
            CUDA.unsafe_free!(x.data)
        end
        @test rc.count[] == 0
    end

    @testset "Live flatstorage span prevents premature reclamation" begin
        ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, 3, ℂ^2, ℂ^16))
        qp = RightGaugedQP(randn, ψ_gpu, ψ_gpu)
        nonempty = filter(x -> !isempty(x.data), qp.Xs)
        rc = nonempty[1].data.data.rc
        f = KrylovKit.flatstorage(qp)
        ref_host = Array(f)
        @test rc.count[] == length(nonempty) + 1
        MPSKit._free_temp_qp_xs!(qp)
        @test all(x -> x.data.data.freed, nonempty)
        @test rc.count[] == 1
        # Flatstorage span must still be readable and intact!
        @test Array(f) == ref_host
        CUDA.unsafe_free!(f)
        @test rc.count[] == 0
    end

    @testset "StridedBasis column views are NOT freed by _free_temp_qp_xs!" begin
        ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, 3, ℂ^2, ℂ^16))
        qp1 = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        qp2 = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        b_str = KrylovKit.allocate_basis(StridedBasisSpec(), qp1, 3)
        push!(b_str, qp1)
        push!(b_str, qp2)
        col1 = b_str[1]
        col2 = b_str[2]
        snap1 = Array(KrylovKit.flatstorage(col1))
        snap2 = Array(KrylovKit.flatstorage(col2))

        MPSKit._free_temp_qp_xs!(col1)
        MPSKit._free_temp_qp_xs!(col2)

        # Neither column view nor shared StridedBasis matrix may be freed!
        @test all(x -> !x.data.data.freed, col1.Xs)
        @test all(x -> !x.data.data.freed, col2.Xs)
        @test Array(KrylovKit.flatstorage(b_str[1])) == snap1
        @test Array(KrylovKit.flatstorage(b_str[2])) == snap2
    end

    @testset "Unpacked QP fallback frees per-site owned buffers" begin
        ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, 3, ℂ^2, ℂ^16))
        qp_packed = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        qp_unpacked = LeftGaugedQP(
            qp_packed.left_gs, qp_packed.right_gs, qp_packed.VLs,
            [copy(x) for x in qp_packed.Xs], qp_packed.momentum,
        )
        nonempty = filter(x -> !isempty(x.data), qp_unpacked.Xs)
        @test length(nonempty) == 3
        @test all(x -> !ext._is_derived_cu_vec(x.data), nonempty)
        used_before = _pool_used()
        MPSKit._free_temp_qp_xs!(qp_unpacked)
        used_after = _pool_used()
        @test all(x -> x.data.data.freed, nonempty)
        total_bytes = sum(x -> length(x.data) * sizeof(ComplexF64), nonempty)
        @test used_before - used_after >= total_bytes
        MPSKit._free_temp_qp_xs!(qp_unpacked)
    end
end
