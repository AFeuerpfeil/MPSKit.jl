using Test
using Random
using Adapt
using CUDA, cuTENSOR
using KrylovKit
using TensorKit
using TensorOperations
using MPSKit
using MPSKit: default_allocator, SerialScheduler, DefaultAllocator

const _CuVecCF32_TDH = CuVector{ComplexF32, CUDA.DeviceMemory}

@testset "Transfer device-path helpers: return_types and CPU parity" begin
    Random.seed!(2026)
    ψ_cpu = InfiniteMPS(randn, ComplexF32, [ℂ^2, ℂ^2], [ℂ^4, ℂ^4])
    ψ_gpu = adapt(_CuVecCF32_TDH, ψ_cpu)
    alloc_gpu = default_allocator(ψ_gpu, SerialScheduler())
    @test !(alloc_gpu isa DefaultAllocator)

    tm_cpu = MPSKit.TransferMatrix(ψ_cpu.AL, ψ_cpu.AL)
    tm_gpu_2 = MPSKit.TransferMatrix(ψ_gpu.AL, ψ_gpu.AL; allocator = alloc_gpu)
    x_cpu = copy(ψ_cpu.C[1])
    x_gpu = adapt(_CuVecCF32_TDH, x_cpu)

    # Exact concrete `Base.return_types` on device storage (`CuVector{ComplexF32, DeviceMemory}`)
    alloc_t = typeof(alloc_gpu)
    x_t = typeof(x_gpu)
    tms_t = typeof(tm_gpu_2.tms)
    V_x = space(x_gpu)

    for fn in (MPSKit._apply_buffered_device, MPSKit._apply_buffered_impl)
        rt = Base.return_types(
            fn,
            (tms_t, x_t, alloc_t, Nothing, typeof(V_x), Type{ComplexF32}, Type{_CuVecCF32_TDH}),
        )
        @test length(rt) == 1
        @test rt[1] === x_t
    end
    for fn in (MPSKit._apply_inplace_product_device!, MPSKit._apply_inplace_product_impl!)
        rt = Base.return_types(
            fn,
            (x_t, tms_t, x_t, alloc_t, Type{ComplexF32}, Type{_CuVecCF32_TDH}),
        )
        @test length(rt) == 1
        @test rt[1] === x_t
    end
    rt_out = Base.return_types(
        MPSKit._alloc_transfer_buffered_out,
        (Type{_CuVecCF32_TDH}, Type{x_t}, typeof(V_x), Type{ComplexF32}, Nothing, Tuple{tms_t, x_t}),
    )
    @test length(rt_out) == 1
    @test rt_out[1] === x_t

    rt_tmp = Base.return_types(
        MPSKit._alloc_transfer_tmp,
        (Type{_CuVecCF32_TDH}, Symbol, typeof(V_x), Type{x_t}, Type{ComplexF32}, alloc_t, Tuple{tms_t, x_t, x_t, Nothing, Nothing}),
    )
    @test length(rt_tmp) == 1
    @test rt_tmp[1] === x_t

    # Direct `_alloc_transfer_buffered_out` and `_alloc_transfer_tmp` GPU smoke + cleanup
    t_out = MPSKit._alloc_transfer_buffered_out(
        _CuVecCF32_TDH, x_t, V_x, ComplexF32, nothing, (tm_gpu_2.tms, x_gpu)
    )
    @test t_out isa x_t && space(t_out) == V_x
    CUDA.unsafe_free!(t_out.data)

    cp = MPSKit.allocator_checkpoint!(alloc_gpu)
    t_tmp = MPSKit._alloc_transfer_tmp(
        _CuVecCF32_TDH, :apply_buffered_tmp, V_x, x_t, ComplexF32, alloc_gpu,
        (tm_gpu_2.tms, x_gpu, x_gpu, nothing, nothing),
    )
    @test t_tmp isa x_t && space(t_tmp) == V_x
    MPSKit._free_temp_tensor!(t_tmp, alloc_gpu)
    MPSKit.allocator_reset!(alloc_gpu, cp)

    # Parity against CPU reference across 1-site, 2-site, and 4-site chains
    tm1_cpu = [tm_cpu.tms[1]]
    tm1_gpu = [tm_gpu_2.tms[1]]
    tm4_cpu = vcat(tm_cpu.tms, tm_cpu.tms)
    tm4_gpu = vcat(tm_gpu_2.tms, tm_gpu_2.tms)

    for (tms_c, tms_g) in (
            (tm1_cpu, tm1_gpu),
            (tm_cpu.tms, tm_gpu_2.tms),
            (tm4_cpu, tm4_gpu),
        )
        ref_h = Array(foldr((a, b) -> a(b), tms_c; init = x_cpu).data)

        y_buf = MPSKit._apply_buffered(tms_g, x_gpu, alloc_gpu, nothing)
        @test Array(y_buf.data) ≈ ref_h rtol = 1.0f-4 atol = 1.0f-5
        CUDA.unsafe_free!(y_buf.data)

        y_dev = MPSKit._apply_buffered_device(
            tms_g, x_gpu, alloc_gpu, nothing, V_x, ComplexF32, _CuVecCF32_TDH
        )
        @test Array(y_dev.data) ≈ ref_h rtol = 1.0f-4 atol = 1.0f-5
        CUDA.unsafe_free!(y_dev.data)

        dst1 = similar(x_gpu)
        w1 = KrylovKit._apply_inplace!(dst1, MPSKit.ProductTransferMatrix(tms_g), x_gpu)
        @test w1 === dst1
        @test Array(dst1.data) ≈ ref_h rtol = 1.0f-4 atol = 1.0f-5
        CUDA.unsafe_free!(dst1.data)

        dst2 = similar(x_gpu)
        w2 = MPSKit._apply_inplace_product_device!(
            dst2, tms_g, x_gpu, alloc_gpu, ComplexF32, _CuVecCF32_TDH
        )
        @test w2 === dst2
        @test Array(dst2.data) ≈ ref_h rtol = 1.0f-4 atol = 1.0f-5
        CUDA.unsafe_free!(dst2.data)
    end
end

@testset "MPSKitCUDAExt _foreach_sector_mt! & _hs_foreach_rows early-stop under CUDA" begin
    cuda_ext = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test cuda_ext !== nothing
    if cuda_ext !== nothing && Threads.nthreads() >= 2
        nsectors_mt = max(6, 2 * Threads.nthreads() + 2)
        descs = [cuda_ext._BlockDesc(i, 1, 1, 1, 0, 1) for i in 1:nsectors_mt]
        started_mt = Threads.Atomic{Int}(0)
        completed_mt = Threads.Atomic{Int}(0)
        failed_mt = Threads.Atomic{Bool}(false)
        sib_mt_ev = Base.Event()
        fail_mt_ev = Base.Event()
        ext_caught = try
            cuda_ext._foreach_sector_mt!(descs) do _idx
                if !Threads.atomic_cas!(failed_mt, false, true)
                    wait(sib_mt_ev)
                    try
                        error("sector-boom")
                    finally
                        notify(fail_mt_ev)
                    end
                end
                Threads.atomic_add!(started_mt, 1)
                notify(sib_mt_ev)
                wait(fail_mt_ev)
                sleep(0.02)
                Threads.atomic_add!(completed_mt, 1)
            end
            nothing
        catch err
            err
        finally
            notify(sib_mt_ev)
            notify(fail_mt_ev)
        end
        @test ext_caught isa TaskFailedException
        @test occursin("sector-boom", sprint(showerror, ext_caught.task.exception))
        @test started_mt[] >= 1
        @test completed_mt[] == started_mt[]
        @test started_mt[] + 1 < length(descs)

        if cuda_ext._hs_scheduler_max_tasks() >= 2
            prior_sweeps = cuda_ext._HS_ACTIVE_ROW_SWEEPS[]
            started_hs = Threads.Atomic{Int}(0)
            completed_hs = Threads.Atomic{Int}(0)
            sib_hs_ev = Base.Event()
            fail_hs_ev = Base.Event()
            ext_hs_caught = try
                cuda_ext._hs_foreach_rows(64, 2) do t, _lo, _hi
                    if t == 1
                        wait(sib_hs_ev)
                        try
                            error("rows-boom")
                        finally
                            notify(fail_hs_ev)
                        end
                    end
                    Threads.atomic_add!(started_hs, 1)
                    notify(sib_hs_ev)
                    wait(fail_hs_ev)
                    sleep(0.02)
                    Threads.atomic_add!(completed_hs, 1)
                end
                nothing
            catch err
                err
            finally
                notify(sib_hs_ev)
                notify(fail_hs_ev)
            end
            @test ext_hs_caught isa TaskFailedException
            @test occursin("rows-boom", sprint(showerror, ext_hs_caught.task.exception))
            @test started_hs[] == 1
            @test completed_hs[] == started_hs[]
            @test cuda_ext._HS_ACTIVE_ROW_SWEEPS[] == prior_sweeps
        else
            @test_skip "_hs_foreach_rows requires scheduler_max_tasks >= 2"
        end
    else
        @test_skip "MPSKitCUDAExt mt tests require Threads.nthreads() >= 2"
    end
end
