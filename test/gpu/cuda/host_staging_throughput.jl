using Test
using Random
using LinearAlgebra
using Adapt
using CUDA, cuTENSOR
using TensorKit
using VectorInterface
using MPSKit
using MPSKit: HostEnvStorage, MemoryStorage, DiskStorage, Defaults,
    compact_environments!, release_environments!, recalculate!

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const CuVecF32 = CuVector{Float32, CUDA.DeviceMemory}
const CuVecCF32 = CuVector{ComplexF32, CUDA.DeviceMemory}

function _make_u1_nn_ham_cpu(rng, L, P, ::Type{T}) where {T}
    h2 = randn(rng, T, P ⊗ P ← P ⊗ P)
    h2 = (h2 + h2') / T(2)
    terms = Pair{Tuple{Vararg{Int}}, typeof(h2)}[(i, i + 1) => h2 for i in 1:L]
    return InfiniteMPOHamiltonian(PeriodicVector(fill(P, L)), terms...)
end

_fast_tests || @testset "CUDA HostEnvStorage Hybrid Staging Throughput, Registration & BLAS Check" begin
    CUDA.allowscalar(false)
    ext_cuda = Base.get_extension(MPSKit, :MPSKitCUDAExt)
    @test !isnothing(ext_cuda)

    disk_modes = MPSKit.REFCOUNTED_MMAP ? (false, true) : (false,)

    _fast_tests || @testset "Throughput floor & bit-exact parity (disk = $disk)" for disk in disk_modes
        MPSKit.reclaim_gpu_caches!()
        ext_cuda._drain_retired_host_registrations!()
        CUDA.synchronize()

        host_lim = Int64(Defaults._host_memory_limit_bytes())
        gpu_tot = Int64(CUDA.total_memory())
        # Choose a slot size large enough to saturate PCIe and trigger multi-threaded ping-pong
        # (512 MiB triggers 8 MT tasks when nthreads >= 8, > 64 MiB max_pinned_bytes).
        use_large = (host_lim >= Int64(12) * 1024^3) && (gpu_tot >= Int64(12) * 1024^3)
        V = use_large ? (ℂ^4096 ⊗ ℂ^8 ← ℂ^4096) : (ℂ^4096 ⊗ ℂ^2 ← ℂ^4096)
        TT_host = TensorMap{Float32, ComplexSpace, 2, 1, Vector{Float32}}
        TT_dev = TensorMap{Float32, ComplexSpace, 2, 1, CuVecF32}
        L = 3
        nrounds = 2

        mktempdir() do dir
            storage = HostEnvStorage(; disk, dir)
            slots = MPSKit.PeriodicVector([
                MPSKit.allocate_tensor(storage.backing, TT_host, V) for _ in 1:L
            ])
            rng = MersenneTwister(1601)
            refs = Vector{Vector{Float32}}(undef, L)
            for i in 1:L
                randn!(rng, slots[i].data)
                refs[i] = copy(slots[i].data)
            end
            slot_bytes = Int64(sizeof(slots[1].data))
            x_dev = TT_dev(undef, V)

            try
                # Warmup all L slots (registers Path A or faults mmap + allocs sync_pinned for Path B).
                for i in 1:L
                    copyto!(x_dev.data, refs[i])
                    CUDA.synchronize()
                    MPSKit._set_dev_slot!(storage, slots, i, x_dev)
                end
                for i in 1:L
                    g = MPSKit._get_dev_slot(storage, slots, i, TT_dev)
                    @test Array(g.data) == refs[i]
                end
                CUDA.synchronize()

                # Measure steady-state D2H (`setslot!`) across L * nrounds slots.
                st0 = ext_cuda._host_env_stage_stats()
                t_d2h0 = time_ns()
                for _ in 1:nrounds
                    for i in 1:L
                        MPSKit._set_dev_slot!(storage, slots, i, x_dev)
                    end
                end
                CUDA.synchronize()
                dt_d2h_wall = Float64(time_ns() - t_d2h0) * 1.0e-9
                st1 = ext_cuda._host_env_stage_stats()

                d2h_b = st1.d2h_bytes - st0.d2h_bytes
                d2h_ns = st1.d2h_ns - st0.d2h_ns
                d2h_dir = st1.d2h_direct_bytes - st0.d2h_direct_bytes
                d2h_wall_gbps = Float64(L * nrounds * slot_bytes) / dt_d2h_wall / 1.0e9
                d2h_cnt_gbps = d2h_ns > 0 ? (Float64(d2h_b) / Float64(d2h_ns)) : 0.0

                @test d2h_b == Int64(L * nrounds) * slot_bytes
                if !disk
                    @test d2h_dir == d2h_b
                else
                    @test d2h_dir == 0
                end

                # Measure steady-state H2D (`_get_dev_slot` with 2-slot cache 100% miss pattern 1,2,3).
                # Since slots 2 and 3 are currently cached, reading 1->2->3 misses on every read,
                # and `slot_bytes > 64 MiB` ensures prefetch stays inactive.
                st2 = ext_cuda._host_env_stage_stats()
                t_h2d0 = time_ns()
                for _ in 1:nrounds
                    for i in 1:L
                        MPSKit._get_dev_slot(storage, slots, i, TT_dev)
                    end
                end
                CUDA.synchronize()
                dt_h2d_wall = Float64(time_ns() - t_h2d0) * 1.0e-9
                st3 = ext_cuda._host_env_stage_stats()

                h2d_b = st3.h2d_bytes - st2.h2d_bytes
                h2d_ns = st3.h2d_ns - st2.h2d_ns
                h2d_dir = st3.h2d_direct_bytes - st2.h2d_direct_bytes
                h2d_wall_gbps = Float64(L * nrounds * slot_bytes) / dt_h2d_wall / 1.0e9
                h2d_cnt_gbps = h2d_ns > 0 ? (Float64(h2d_b) / Float64(h2d_ns)) : 0.0

                @test h2d_b == Int64(L * nrounds) * slot_bytes
                if !disk
                    @test h2d_dir == h2d_b
                else
                    @test h2d_dir == 0
                end

                # Verify bit-exact data after round-trip D2H -> H2D.
                for i in 1:L
                    copyto!(x_dev.data, refs[i])
                    CUDA.synchronize()
                    MPSKit._set_dev_slot!(storage, slots, i, x_dev)
                end
                for i in 1:L
                    g = MPSKit._get_dev_slot(storage, slots, i, TT_dev)
                    @test Array(g.data) == refs[i]
                end

                @info "HostEnvStorage staging throughput" host = gethostname() gpu = CUDA.name(CUDA.device()) nthreads = Threads.nthreads() disk slot_MiB = round(slot_bytes / 1024^2; digits = 1) h2d_wall_gbps = round(h2d_wall_gbps; digits = 2) h2d_cnt_gbps = round(h2d_cnt_gbps; digits = 2) d2h_wall_gbps = round(d2h_wall_gbps; digits = 2) d2h_cnt_gbps = round(d2h_cnt_gbps; digits = 2)

                floor_gbps = (!disk || Threads.nthreads() >= 2) ? 5.0 : 3.0
                @test h2d_cnt_gbps >= floor_gbps
                @test d2h_cnt_gbps >= floor_gbps
                @test h2d_wall_gbps >= 0.8 * floor_gbps
                @test d2h_wall_gbps >= 0.8 * floor_gbps
            finally
                MPSKit._free_temp_gpu_tensor!(x_dev)
                MPSKit._clear_host_env_dev_caches!(MPSKit.tensor_slots(slots))
                MPSKit._reset_disk_storage!(storage)
                empty!(parent(slots))
                MPSKit.reclaim_gpu_caches!()
            end
        end
    end

    @testset "Unregister on free (no leaked cuMemHostRegister ranges)" begin
        MPSKit.reclaim_gpu_caches!()
        ext_cuda._drain_retired_host_registrations!()
        @test ext_cuda._host_env_registered_count() == 0
        @test ext_cuda._host_env_registered_bytes() == 0

        rng = MersenneTwister(1602)
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 48, 1 => 64, 2 => 48) # χ = 160 -> blocks well above 64 KiB min threshold
        L = 3
        H_gpu = adapt(CuVecCF32, _make_u1_nn_ham_cpu(rng, L, P, ComplexF32))
        ψ_gpu = adapt(CuVecCF32, InfiniteMPS(randn, ComplexF32, fill(P, L), fill(D, L)))

        # 1. Routine `_clear_host_env_dev_caches!` preserves registrations (E2a), while
        #    explicit `release_environments!` clears all registrations immediately
        envs1 = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(; disk = false))
        for i in 1:L
            MPSKit.leftenv(envs1, i, ψ_gpu)
            MPSKit.rightenv(envs1, i, ψ_gpu)
        end
        CUDA.synchronize()
        reg_before_clear = ext_cuda._host_env_registered_count()
        @test reg_before_clear > 0
        @test ext_cuda._host_env_registered_bytes() > 0

        MPSKit._clear_host_env_dev_caches!(MPSKit.tensor_slots(envs1.GLs, envs1.GRs))
        @test ext_cuda._host_env_registered_count() == reg_before_clear
        @test ext_cuda._host_env_registered_bytes() > 0

        release_environments!(envs1)
        @test ext_cuda._host_env_registered_count() == 0
        @test ext_cuda._host_env_registered_bytes() == 0

        # 2. GC drop without `release_environments!` drains registrations cleanly on finalization
        @noinline function _alloc_and_touch!(ψg, Hg, L)
            e = environments(ψg, Hg, ψg; storage = HostEnvStorage(; disk = false))
            for i in 1:L
                MPSKit.leftenv(e, i, ψg)
            end
            CUDA.synchronize()
            return ext_cuda._host_env_registered_count()
        end
        reg_during = _alloc_and_touch!(ψ_gpu, H_gpu, L)
        @test reg_during > 0
        GC.gc(true); GC.gc(true)
        MPSKit.reclaim_gpu_caches!()
        ext_cuda._drain_retired_host_registrations!()
        @test ext_cuda._host_env_registered_count() == 0
        @test ext_cuda._host_env_registered_bytes() == 0
    end

    _fast_tests || @testset "MEMLOG throughput & host_breakdown fields present on GPU HostEnvStorage" begin
        MPSKit.reclaim_gpu_caches!()
        rng = MersenneTwister(1603)
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 32, 1 => 64, 2 => 32)
        L = 3
        H_gpu = adapt(CuVecCF32, _make_u1_nn_ham_cpu(rng, L, P, ComplexF32))
        ψ_gpu = adapt(CuVecCF32, InfiniteMPS(randn, ComplexF32, fill(P, L), fill(D, L)))

        tmp = tempname() * ".jsonl"
        old_memlog = Defaults.memlog[]
        had_env = haskey(ENV, "MPSKIT_MEMLOG")
        old_env = had_env ? ENV["MPSKIT_MEMLOG"] : ""
        try
            had_env && delete!(ENV, "MPSKIT_MEMLOG")
            MPSKit.reload_config!()
            Defaults.set_memlog!(tmp)
            envs = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(; disk = false))
            recalculate!(envs, ψ_gpu, H_gpu, ψ_gpu)
            release_environments!(envs)

            lines = filter(!isempty, readlines(tmp))
            recalc_lines = filter(
                l -> occursin("\"event\":\"phase_end\"", l) && occursin("\"phase\":\"recalculate\"", l),
                lines,
            )
            @test !isempty(recalc_lines)
            rl = last(recalc_lines)
            for key in (
                    "\"h2d_bytes\":", "\"h2d_time_s\":", "\"h2d_gbps\":", "\"h2d_direct_bytes\":",
                    "\"d2h_bytes\":", "\"d2h_time_s\":", "\"d2h_gbps\":", "\"d2h_direct_bytes\":",
                )
                @test occursin(key, rl)
            end
            mh2d = match(r"\"h2d_bytes\":(\d+)", rl)
            md2h = match(r"\"d2h_bytes\":(\d+)", rl)
            @test mh2d !== nothing && parse(Int64, mh2d.captures[1]) > 0
            @test md2h !== nothing && parse(Int64, md2h.captures[1]) > 0

            hb_lines = filter(
                l -> occursin("\"event\":\"host_breakdown\"", l) && occursin("\"phase\":\"recalculate\"", l),
                lines,
            )
            @test !isempty(hb_lines)
            hb = last(hb_lines)
            for key in (
                    "\"host_rss_bytes\":", "\"host_hwm_bytes\":", "\"host_anon_bytes\":",
                    "\"host_file_rss_bytes\":", "\"pinned_pool_bytes\":", "\"pinned_staging_bytes\":",
                    "\"registered_host_bytes\":", "\"registered_host_count\":",
                    "\"host_slot_mem_bytes\":", "\"host_slot_disk_bytes\":",
                    "\"host_slot_disk_resident_bytes\":", "\"mmap_total_bytes\":",
                    "\"krylov_basis_host_bytes\":", "\"prepared_op_host_bytes\":",
                    "\"buffer_allocator_bytes\":", "\"live_heap_bytes\":",
                    "\"malloc_allocated_bytes\":", "\"malloc_free_arena_bytes\":", "\"malloc_mmap_bytes\":",
                )
                @test occursin(key, hb)
            end
        finally
            Defaults.set_memlog!(old_memlog)
            if had_env
                ENV["MPSKIT_MEMLOG"] = old_env
            else
                delete!(ENV, "MPSKIT_MEMLOG")
            end
            MPSKit.reload_config!()
            isfile(tmp) && rm(tmp; force = true)
            MPSKit.reclaim_gpu_caches!()
        end
    end

    @testset "End-to-end recalculate! timing (MT/hybrid vs 1-thread baseline, BLAS check)" begin
        MPSKit.reclaim_gpu_caches!()
        rng = MersenneTwister(1604)
        P = U1Space(0 => 1, 1 => 1)
        D = U1Space(0 => 48, 1 => 64, 2 => 48)
        L = 4
        H_gpu = adapt(CuVecCF32, _make_u1_nn_ham_cpu(rng, L, P, ComplexF32))
        ψ_gpu = adapt(CuVecCF32, InfiniteMPS(randn, ComplexF32, fill(P, L), fill(D, L)))

        old_reg = ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[]
        old_thr = ext_cuda._HOST_ENV_STAGING_THREADS_OVERRIDE[]
        try
            for disk in disk_modes
                mktempdir() do dir
                    envs = environments(ψ_gpu, H_gpu, ψ_gpu; storage = HostEnvStorage(; disk, dir))
                    # Warmup solve
                    recalculate!(envs, ψ_gpu, H_gpu, ψ_gpu)
                    CUDA.synchronize()

                    # Hybrid / MT staging (default)
                    ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = nothing
                    ext_cuda._HOST_ENV_STAGING_THREADS_OVERRIDE[] = -1
                    t0 = time_ns()
                    recalculate!(envs, ψ_gpu, H_gpu, ψ_gpu)
                    CUDA.synchronize()
                    t_hybrid = Float64(time_ns() - t0) * 1.0e-9

                    # 1-thread unregistered baseline
                    MPSKit._clear_host_env_dev_caches!(MPSKit.tensor_slots(envs.GLs, envs.GRs); unregister_host = true)
                    ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = false
                    ext_cuda._HOST_ENV_STAGING_THREADS_OVERRIDE[] = 1
                    t1 = time_ns()
                    recalculate!(envs, ψ_gpu, H_gpu, ψ_gpu)
                    CUDA.synchronize()
                    t_1t = Float64(time_ns() - t1) * 1.0e-9

                    @info "End-to-end recalculate! timing" disk nthreads = Threads.nthreads() blas_threads = LinearAlgebra.BLAS.get_num_threads() t_hybrid_s = round(t_hybrid; digits = 3) t_1t_s = round(t_1t; digits = 3)
                    @test t_hybrid <= 1.25 * t_1t + 0.25
                    release_environments!(envs)
                end
            end
        finally
            ext_cuda._HOST_ENV_REGISTER_MODE_OVERRIDE[] = old_reg
            ext_cuda._HOST_ENV_STAGING_THREADS_OVERRIDE[] = old_thr
            MPSKit.reclaim_gpu_caches!()
        end
    end
end
