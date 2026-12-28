using Test
using LinearAlgebra
using Random: MersenneTwister
using Adapt
using CUDA
using KrylovKit
using TensorKit
using MPSKit
using MPSKit: LeftGaugedQP, RightGaugedQP, FiniteMPS

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
const _GPUArrays = isdefined(CUDA, :GPUArrays) ? CUDA.GPUArrays : CUDA.CUDACore.GPUArrays

@testset "CUDA owned QP deterministic free & DataRef release" begin
    @assert CUDA.functional()
    @assert ext !== nothing
    CUDA.allowscalar(false)

    function _used_bytes()
        CUDA.synchronize()
        u = CUDA.used_memory()
        return ismissing(u) ? missing : Int(u)
    end

    function _check_freed_bytes(used_before, used_after, min_bytes, label)
        if !ismissing(used_before) && !ismissing(used_after)
            freed_bytes = used_before - used_after
            @info "$label: total_bytes=$min_bytes freed_bytes=$freed_bytes"
            @test freed_bytes >= min_bytes
        end
        return nothing
    end

    @testset "Multi-site & 1-site owned packed QP (_free_temp_qp_xs!)" begin
        # Choose geometries with non-trivial left_null spaces:
        #  - L=1, P=ℂ^2, D=ℂ^64 -> 1 non-empty site (16 B)
        #  - L=5, P=ℂ^4, D=ℂ^16 -> >=2 non-empty sites
        #  - L=7, P=ℂ^4, D=ℂ^64 -> >=3 non-empty sites (>=64 KiB)
        for (L, P, D, min_sites, min_bytes) in (
                (1, ℂ^2, ℂ^64, 1, 16),
                (5, ℂ^4, ℂ^16, 2, 4 * 1024),
                (7, ℂ^4, ℂ^64, 3, 64 * 1024),
            )
            ψ_cpu = FiniteMPS(randn, ComplexF64, L, P, D)
            ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
            qp = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
            nonempty = filter(x -> !isempty(x.data), qp.Xs)
            @test length(nonempty) >= min_sites
            total_len = sum(x -> length(x.data), nonempty)
            total_bytes = total_len * sizeof(ComplexF64)
            @test total_bytes >= min_bytes

            # Claim 2 regression (plus fill_data! derived-view leak fix):
            # the underlying RefCounted count MUST equal the exact number of non-empty site views.
            rc = nonempty[1].data.data.rc
            @test all(x -> x.data.data.rc === rc, nonempty)
            @test rc.count[] == length(nonempty)

            # For >=2 non-empty sites, per-site views are still classified as derived (StridedBasis guard intact).
            if length(nonempty) >= 2
                @test all(x -> ext._is_derived_cu_vec(x.data), nonempty)
            end

            # Verify flatstorage sees one contiguous buffer and increments refcount while alive,
            # then releasing flatstorage restores count to length(nonempty) (even for 1-site QPs).
            f = KrylovKit.flatstorage(qp)
            @test f isa CuVector{ComplexF64}
            @test length(f) == total_len
            @test rc.count[] == length(nonempty) + 1
            CUDA.unsafe_free!(f)
            @test rc.count[] == length(nonempty)

            # Verify deterministic free WITHOUT calling GC.gc().
            used_before = _used_bytes()
            MPSKit._free_temp_qp_xs!(qp)
            used_after = _used_bytes()
            @test all(x -> x.data.data.freed, nonempty)
            @test rc.count[] == 0
            _check_freed_bytes(used_before, used_after, total_bytes, "QP free L=$L nonempty=$(length(nonempty))")

            # Idempotency: calling again is a safe no-op.
            MPSKit._free_temp_qp_xs!(qp)
            @test all(x -> x.data.data.freed, nonempty)
            @test rc.count[] == 0
        end
    end

    @testset "Direct _qp_pack_contiguous_xs releases buf DataRef (1-site & 3-site)" begin
        V = ℂ^64 ← ℂ^64
        proto = CUDA.zeros(ComplexF64, 1)
        for nsites in (1, 3)
            spaces = fill(V, nsites)
            used_before_alloc = _used_bytes()
            Xs, buf = MPSKit._qp_pack_contiguous_xs(spaces, proto, ComplexF64)
            @test buf.data.freed
            rc = Xs[1].data.data.rc
            @test rc.count[] == nsites
            total_bytes = nsites * 64 * 64 * sizeof(ComplexF64)
            used_before_free = _used_bytes()
            if !ismissing(used_before_alloc) && !ismissing(used_before_free)
                @test used_before_free - used_before_alloc >= total_bytes
            end
            for x in Xs
                @test !x.data.data.freed
                CUDA.unsafe_free!(x.data)
            end
            used_after_free = _used_bytes()
            @test rc.count[] == 0
            _check_freed_bytes(used_before_free, used_after_free, total_bytes, "Direct pack free nsites=$nsites")
        end
    end

    @testset "Live flatstorage span prevents premature reclamation (1-site & multi-site)" begin
        for (L, P, D, min_sites) in ((1, ℂ^2, ℂ^64, 1), (5, ℂ^4, ℂ^16, 2))
            ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, L, P, D))
            qp = RightGaugedQP(randn, ψ_gpu, ψ_gpu)
            nonempty = filter(x -> !isempty(x.data), qp.Xs)
            @test length(nonempty) >= min_sites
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
    end

    @testset "StridedBasis column views are NOT freed (maxdim=3 and maxdim=1, L=1 & L=5)" begin
        for (L, P, D) in ((1, ℂ^2, ℂ^64), (5, ℂ^4, ℂ^16))
            ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, L, P, D))
            qp1 = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
            qp2 = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)

            # maxdim = 1: column 1 has offset == 0 and total_bytes == maxsize, yet MUST NOT be freed!
            b_one = KrylovKit.allocate_basis(StridedBasisSpec(), qp1, 1)
            push!(b_one, qp1)
            c1 = b_one[1]
            snap_one = Array(KrylovKit.flatstorage(c1))
            MPSKit._free_temp_qp_xs!(c1)
            @test all(x -> isempty(x.data) || !x.data.data.freed, c1.Xs)
            @test Array(KrylovKit.flatstorage(b_one[1])) == snap_one

            # maxdim = 3: multiple columns backed by shared CuMatrix
            b_str = KrylovKit.allocate_basis(StridedBasisSpec(), qp1, 3)
            push!(b_str, qp1)
            push!(b_str, qp2)
            col1 = b_str[1]
            col2 = b_str[2]
            snap1 = Array(KrylovKit.flatstorage(col1))
            snap2 = Array(KrylovKit.flatstorage(col2))

            MPSKit._free_temp_qp_xs!(col1)
            MPSKit._free_temp_qp_xs!(col2)

            @test all(x -> isempty(x.data) || !x.data.data.freed, col1.Xs)
            @test all(x -> isempty(x.data) || !x.data.data.freed, col2.Xs)
            @test Array(KrylovKit.flatstorage(b_str[1])) == snap1
            @test Array(KrylovKit.flatstorage(b_str[2])) == snap2
        end
    end

    @testset "HostStagedBasis stage-ring slots and proto are NOT freed" begin
        ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, 5, ℂ^4, ℂ^16))
        qp1 = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        snap1 = Array(KrylovKit.flatstorage(qp1))
        hs_spec = MPSKit.HostStagedBasisSpec(; threshold = 0, pool_slots = 3)
        b_hs = KrylovKit.allocate_basis(hs_spec, qp1, 4)
        @test occursin("HostStagedBasis", string(nameof(typeof(b_hs))))
        push!(b_hs, qp1)

        # Calling _free_temp_qp_xs! on b_hs.proto must NOT free it.
        MPSKit._free_temp_qp_xs!(b_hs.proto)
        @test all(x -> isempty(x.data) || !x.data.data.freed, b_hs.proto.Xs)
        @test Array(KrylovKit.flatstorage(b_hs.proto)) == snap1

        # Calling _free_temp_qp_xs! on a fetched stage-ring slot must NOT free it.
        slot_v = b_hs[1]
        @test Array(KrylovKit.flatstorage(slot_v)) == snap1
        MPSKit._free_temp_qp_xs!(slot_v)
        @test all(x -> isempty(x.data) || !x.data.data.freed, slot_v.Xs)
        @test Array(KrylovKit.flatstorage(slot_v)) == snap1
        # Subsequent getindex still works cleanly.
        @test Array(KrylovKit.flatstorage(b_hs[1])) == snap1
    end

    @testset "Unpacked QP fallback, mixed pack, partial free, all-empty, CPU QP" begin
        ψ_cpu = FiniteMPS(randn, ComplexF64, 5, ℂ^4, ℂ^16)
        qp_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu)
        snap_cpu = [copy(x.data) for x in qp_cpu.Xs]
        # CPU QP with CUDA loaded: strict no-op (and data untouched).
        @test MPSKit._free_temp_qp_xs!(qp_cpu) === nothing
        @test all(i -> qp_cpu.Xs[i].data == snap_cpu[i], eachindex(snap_cpu))

        ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
        qp_packed = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        nonempty_packed = filter(x -> !isempty(x.data), qp_packed.Xs)
        @test length(nonempty_packed) >= 2

        # Unpacked QP fallback frees independent per-site owned buffers.
        qp_unpacked = LeftGaugedQP(
            qp_packed.left_gs, qp_packed.right_gs, qp_packed.VLs,
            [copy(x) for x in qp_packed.Xs], qp_packed.momentum,
        )
        nonempty_unp = filter(x -> !isempty(x.data), qp_unpacked.Xs)
        @test all(x -> !ext._is_derived_cu_vec(x.data), nonempty_unp)
        used_before = _used_bytes()
        MPSKit._free_temp_qp_xs!(qp_unpacked)
        used_after = _used_bytes()
        @test all(x -> x.data.data.freed, nonempty_unp)
        total_bytes = sum(x -> length(x.data) * sizeof(ComplexF64), nonempty_unp)
        _check_freed_bytes(used_before, used_after, total_bytes, "Unpacked QP fallback")
        MPSKit._free_temp_qp_xs!(qp_unpacked)

        # Partial free on a packed QP: freeing one site manually causes _free_temp_qp_xs! to refuse
        # touching the remaining sites.
        qp_partial = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        ne_part = filter(x -> !isempty(x.data), qp_partial.Xs)
        @test length(ne_part) >= 2
        CUDA.unsafe_free!(ne_part[1].data)
        @test ne_part[1].data.data.freed
        @test !ne_part[2].data.data.freed
        MPSKit._free_temp_qp_xs!(qp_partial)
        @test all(x -> !x.data.data.freed, ne_part[2:end])
        for x in ne_part[2:end]
            CUDA.unsafe_free!(x.data)
        end

        # Mixed pack: replace one non-empty site of a packed QP with an independent copy.
        # The independent site is freed by per-site fallback; the remaining derived packed sites
        # are skipped by `_is_derived_cu_vec` (no crash, no double-free).
        qp_mixed = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
        ne_idx = findall(x -> !isempty(x.data), qp_mixed.Xs)
        @test length(ne_idx) >= 2
        orig_first = qp_mixed.Xs[ne_idx[1]]
        indep = copy(orig_first)
        qp_mixed.Xs[ne_idx[1]] = indep
        MPSKit._free_temp_qp_xs!(qp_mixed)
        @test indep.data.data.freed
        @test all(i -> !qp_mixed.Xs[i].data.data.freed, ne_idx[2:end])
        CUDA.unsafe_free!(orig_first.data)
        for i in ne_idx[2:end]
            CUDA.unsafe_free!(qp_mixed.Xs[i].data)
        end

        # All-empty QP (all Xs have empty data): safe no-op.
        V_empty = Vect[U1Irrep](10 => 1) ← Vect[U1Irrep](0 => 1)
        empty_Xs = [TensorMap(CUDA.zeros(ComplexF64, 0), V_empty) for _ in 1:3]
        qp_empty = LeftGaugedQP(qp_packed.left_gs, qp_packed.right_gs, qp_packed.VLs, empty_Xs, 0.0)
        @test all(x -> isempty(x.data), qp_empty.Xs)
        @test MPSKit._free_temp_qp_xs!(qp_empty) === nothing
    end

    @testset "Adapt.adapt(CuArray, qp_cpu) registers pack and frees deterministically" begin
        ψ_cpu = FiniteMPS(randn, ComplexF64, 5, ℂ^4, ℂ^16)
        qp_cpu = LeftGaugedQP(randn, ψ_cpu, ψ_cpu)
        qp_ad = Adapt.adapt(CuArray, qp_cpu)
        nonempty = filter(x -> !isempty(x.data), qp_ad.Xs)
        @test length(nonempty) >= 2
        rc = nonempty[1].data.data.rc
        @test all(x -> x.data.data.rc === rc, nonempty)
        @test rc.count[] == length(nonempty)
        total_bytes = sum(x -> length(x.data) * sizeof(ComplexF64), nonempty)
        used_before = _used_bytes()
        MPSKit._free_temp_qp_xs!(qp_ad)
        used_after = _used_bytes()
        @test all(x -> x.data.data.freed, nonempty)
        @test rc.count[] == 0
        _check_freed_bytes(used_before, used_after, total_bytes, "Adapt.adapt(CuArray, qp_cpu)")
    end

    @testset "Multi-block (U1 & SU2) fill_data! preserves exact refcounts" begin
        rng = MersenneTwister(42)
        for (L, sec_name, P, D, sec) in (
                (
                    4, "U1",
                    U1Space(1 // 2 => 1, -1 // 2 => 1),
                    U1Space(0 => 4, 1 // 2 => 4, -1 // 2 => 4, 1 => 2, -1 => 2),
                    U1Irrep(0),
                ),
                (
                    6, "SU2",
                    SU2Space(1 // 2 => 1),
                    SU2Space(0 => 3, 1 // 2 => 3, 1 => 2),
                    SU2Irrep(0),
                ),
            )
            ψ_cpu = FiniteMPS((T, V) -> randn(rng, T, V), ComplexF32, L, P, D)
            ψ_gpu = Adapt.adapt(CuArray, ψ_cpu)
            qp = LeftGaugedQP(randn, ψ_gpu, ψ_gpu; sector = sec)
            nonempty = filter(x -> !isempty(x.data), qp.Xs)
            @test length(nonempty) >= 2
            # Verify multi-block structure is actually exercised.
            @test any(x -> length(TensorKit.blockstructure(space(x))) >= 2, nonempty)
            rc = nonempty[1].data.data.rc
            @test all(x -> x.data.data.rc === rc, nonempty)
            @test rc.count[] == length(nonempty)
            total_bytes = sum(x -> length(x.data) * sizeof(ComplexF32), nonempty)
            used_before = _used_bytes()
            MPSKit._free_temp_qp_xs!(qp)
            used_after = _used_bytes()
            @test all(x -> x.data.data.freed, nonempty)
            @test rc.count[] == 0
            _check_freed_bytes(used_before, used_after, total_bytes, "Multi-block $sec_name (L=$L)")
        end
    end

    _fast_tests || @testset "GPUArrays.AllocCache recycling does not poison StridedBasis(maxdim=1) (L=1 & L=5)" begin
        for (L, P, D) in ((1, ℂ^2, ℂ^64), (5, ℂ^4, ℂ^16))
            ψ_gpu = Adapt.adapt(CuArray, FiniteMPS(randn, ComplexF64, L, P, D))
            qp_proto = LeftGaugedQP(randn, ψ_gpu, ψ_gpu)
            cache = _GPUArrays.AllocCache()
            try
                cached_rc = nothing
                # First pass: allocate a packed QP under AllocCache (buf.data.cached == true).
                # Its rc must NOT be registered in _OWNED_QP_PACKS, and _free_temp_qp_xs! must be a no-op.
                _GPUArrays.@cached cache begin
                    qp_cached = similar(qp_proto)
                    copy!(qp_cached, qp_proto)
                    ne = filter(x -> !isempty(x.data), qp_cached.Xs)
                    @test !isempty(ne)
                    cached_rc = ne[1].data.data.rc
                    @test any(
                        pool -> any(ref -> ref.rc === cached_rc && ref.cached, pool),
                        values(cache.busy),
                    )
                    is_reg = @lock ext._OWNED_QP_PACKS_LOCK haskey(ext._OWNED_QP_PACKS, cached_rc)
                    @test !is_reg
                    MPSKit._free_temp_qp_xs!(qp_cached)
                    @test all(x -> !x.data.data.freed, ne)
                end
                # Second pass: recycle the same AllocCache buffer for a StridedBasis(maxdim=1)
                # column view via wrapflat. Calling _free_temp_qp_xs! must NOT free or poison it.
                _GPUArrays.@cached cache begin
                    b_one = KrylovKit.allocate_basis(StridedBasisSpec(), qp_proto, 1)
                    push!(b_one, qp_proto)
                    c1 = b_one[1]
                    if isdefined(b_one, :data) && b_one.data isa CuArray
                        @test b_one.data.data.cached
                        if b_one.data.data.rc === cached_rc
                            @test b_one.data.data.rc === cached_rc
                        end
                    end
                    snap = Array(KrylovKit.flatstorage(c1))
                    MPSKit._free_temp_qp_xs!(c1)
                    @test all(x -> isempty(x.data) || !x.data.data.freed, c1.Xs)
                    @test Array(KrylovKit.flatstorage(b_one[1])) == snap
                end
            finally
                CUDA.unsafe_free!(cache)
            end
        end
    end

    @testset "CUDA _device_free_vram_bytes (CUDA v6 free_memory)" begin
        v_any = MPSKit._device_free_vram_bytes(CuArray)
        @test v_any isa Integer
        @test v_any > 0
        v_vec = MPSKit._device_free_vram_bytes(CuVector{ComplexF32, CUDA.DeviceMemory})
        @test v_vec isa Integer
        @test v_vec > 0
    end
end
