println("
-------------------------------------
|   CPU Eager Free & In-Place Apply |
-------------------------------------
")

using Test
using Random
using LinearAlgebra
using TensorKit
using KrylovKit
using TensorOperations: DefaultAllocator, BufferAllocator, ManualAllocator
using MPSKit
using MPSKit: Defaults, TransferMatrix, AC_hamiltonian, C_hamiltonian,
    _release_allocator!, _free_temp_tensor!, _free_non_aliasing_tensor!,
    _KrylovRawOp, ScratchOutputOperator, MemoryStorage, recalculate!

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _withenv_config(f, pairs...)
    try
        return withenv(pairs...) do
            MPSKit.reload_config!()
            return f()
        end
    finally
        MPSKit.reload_config!()
    end
end

@testset "Defaults validation: cpu_buffer_trim & cpu_temp_allocator" begin
    old_trim = Defaults.cpu_buffer_trim[]
    old_alloc = Defaults.cpu_temp_allocator[]
    try
        @test Defaults.cpu_buffer_trim_mode() === :auto
        @test Defaults.cpu_temp_allocator_mode() === :auto

        @test Defaults.set_cpu_buffer_trim!(:off) === :off
        @test Defaults.cpu_buffer_trim_mode() === :off
        @test Defaults.set_cpu_buffer_trim!("AUTO") === :auto
        @test Defaults.cpu_buffer_trim_mode() === :auto
        @test_throws ArgumentError Defaults.set_cpu_buffer_trim!(:invalid)

        _withenv_config("MPSKIT_CPU_BUFFER_TRIM" => "off") do
            @test Defaults.cpu_buffer_trim_mode() === :off
        end
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM" => "bogus") do
            @test_throws ArgumentError Defaults.cpu_buffer_trim_mode()
        end

        @test Defaults.set_cpu_temp_allocator!(:manual) === :manual
        @test Defaults.cpu_temp_allocator_mode() === :manual
        @test Defaults.set_cpu_temp_allocator!("gc") === :gc
        @test Defaults.cpu_temp_allocator_mode() === :gc
        @test_throws ArgumentError Defaults.set_cpu_temp_allocator!(:nope)

        _withenv_config("MPSKIT_CPU_TEMP_ALLOCATOR" => "manual") do
            @test Defaults.cpu_temp_allocator_mode() === :manual
        end
        _withenv_config("MPSKIT_CPU_TEMP_ALLOCATOR" => "bogus") do
            @test_throws ArgumentError Defaults.cpu_temp_allocator_mode()
        end
    finally
        Defaults.cpu_buffer_trim[] = old_trim
        Defaults.cpu_temp_allocator[] = old_alloc
    end
end

@testset "CPU _release_allocator! trims idle BufferAllocator (gated by threshold)" begin
    old_trim = Defaults.cpu_buffer_trim[]
    try
        buf = BufferAllocator(; sizehint = 1 << 20)
        resize!(buf, 1 << 20)
        buf.max_offset = 1 << 20
        @test length(buf) >= (1 << 20)

        # When :off, _release_allocator! is a no-op
        Defaults.set_cpu_buffer_trim!(:off)
        _release_allocator!(buf)
        @test length(buf) >= (1 << 20)
        @test buf.max_offset == (1 << 20)

        # B2: When :auto and below threshold (default 256 MiB), idle buffer is retained for reuse
        Defaults.set_cpu_buffer_trim!(:auto)
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => nothing) do
            _release_allocator!(buf)
            @test length(buf) >= (1 << 20)
            @test buf.max_offset == (1 << 20)
        end

        # Explicit force=true or lowering threshold trims backing buffer to 0 and resets max_offset
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do
            _release_allocator!(buf)
            @test length(buf) == 0
            @test buf.max_offset == 0
        end

        resize!(buf, 1 << 20)
        buf.max_offset = 1 << 20
        _release_allocator!(buf; force = true)
        @test length(buf) == 0
        @test buf.max_offset == 0

        # Non-empty (active) allocator is never resized even when above threshold or forced
        resize!(buf, 4096)
        buf.offset = 128
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do
            _release_allocator!(buf; force = true)
            @test length(buf) == 4096
        end
        buf.offset = 0
        _release_allocator!(buf; force = true)
        @test length(buf) == 0

        # B2: effective trim & growth thresholds scale with host RAM / cgroup limit:
        # min(env_or_default, limit ÷ 50)
        gib = Int64(1024)^3
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => nothing) do
            @test MPSKit._cpu_buffer_trim_threshold_bytes(2 * gib) == (2 * gib) ÷ 50
            @test MPSKit._cpu_buffer_trim_threshold_bytes(64 * gib) == 256 * 1024 * 1024
        end
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => string(10 * gib)) do
            @test MPSKit._cpu_buffer_trim_threshold_bytes(4 * gib) == (4 * gib) ÷ 50
        end
        _withenv_config("MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES" => nothing) do
            @test MPSKit._host_malloc_trim_growth_bytes(2 * gib) == (2 * gib) ÷ 50
            @test MPSKit._host_malloc_trim_growth_bytes(64 * gib) == Int64(256 * 1024 * 1024)
        end
        @test MPSKit._host_rss_under_pressure(Int64(ceil(0.70 * 4 * gib)), 4 * gib) === true
        @test MPSKit._host_rss_under_pressure(Int64(floor(0.69 * 4 * gib)), 4 * gib) === false

        # B2: _maybe_host_gc_trim! is gated on RSS growth / pressure (returns false on steady RSS)
        if Sys.islinux()
            MPSKit._HOST_TRIM_LAST_RSS[] = Int64(0)
            _withenv_config("MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES" => string(Int64(1024)^4)) do
                @test MPSKit._maybe_host_gc_trim!() === false
                @test MPSKit._maybe_host_gc_trim!() === false
            end
        end

        # DefaultAllocator / ManualAllocator are safe no-ops
        @test _release_allocator!(DefaultAllocator()) === nothing
        @test _release_allocator!(ManualAllocator()) === nothing
    finally
        Defaults.cpu_buffer_trim[] = old_trim
    end
end

@testset "Process-wide retained CPU scratch budget, Disk/HostEnv zero retention & reload reset" begin
    old_trim = Defaults.cpu_buffer_trim[]
    try
        Defaults.set_cpu_buffer_trim!(:auto)
        gib = Int64(1024)^3
        mib = Int64(1024)^2

        # Global budget formula: min(env_or_default, limit ÷ 20), default 1 GiB
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => nothing) do
            @test MPSKit._cpu_buffer_global_trim_budget_bytes(4 * gib) == (4 * gib) ÷ 20
            @test MPSKit._cpu_buffer_global_trim_budget_bytes(64 * gib) == gib
        end
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => string(10 * gib)) do
            @test MPSKit._cpu_buffer_global_trim_budget_bytes(4 * gib) == (4 * gib) ÷ 20
        end
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => "bogus") do
            @test_throws ArgumentError MPSKit._cpu_buffer_global_trim_budget_bytes(64 * gib)
        end
        @test Defaults.with_config(; cpu_buffer_trim_global_bytes = Int64(16 * mib)) do
            MPSKit._cpu_buffer_global_trim_budget_bytes(64 * gib)
        end == Int64(16 * mib)

        # #8: _HOST_TRIM_MEM_LIMIT_CACHE resets on reload_config!() and _reset_host_trim_caches!()
        total = Int64(Sys.total_memory())
        if total >= gib
            _withenv_config(
                "SLURM_MEM_PER_NODE" => "1024",
                "SLURM_MEM_PER_CPU" => nothing,
                "SLURM_CPUS_ON_NODE" => nothing,
            ) do
                lim1 = MPSKit._cached_host_memory_limit_bytes()
                @test lim1 <= gib
                withenv("SLURM_MEM_PER_NODE" => "512") do
                    # Cached before reload_config!()
                    @test MPSKit._cached_host_memory_limit_bytes() == lim1
                    MPSKit.reload_config!()
                    @test MPSKit._cached_host_memory_limit_bytes() <= 512 * mib
                end
            end
            MPSKit._reset_host_trim_caches!()
            @test MPSKit._HOST_TRIM_MEM_LIMIT_CACHE[] == Int64(0)
            @test MPSKit._cached_host_memory_limit_bytes() > 0
        end

        # #5: N=40 large BufferAllocators stay strictly within process-wide retained-bytes budget
        GC.gc(true)
        _withenv_config(
            "MPSKIT_CPU_BUFFER_TRIM_BYTES" => string(64 * mib),
        ) do
            base_retained = MPSKit._retained_host_buffer_bytes()
            alloc_budget = Int64(8 * mib)
            eff_alloc_budget = alloc_budget + base_retained
            _withenv_config("MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => string(eff_alloc_budget)) do
                allocs = [BufferAllocator(; sizehint = Int(mib)) for _ in 1:40]
                try
                    for a in allocs
                        resize!(a, Int(mib))
                        a.max_offset = Int(mib)
                        _release_allocator!(a)
                    end
                    total_bytes = sum(a -> Int64(length(a)), allocs)
                    retained_cnt = count(a -> length(a) >= Int(mib), allocs)
                    trimmed_cnt = count(a -> length(a) == 0, allocs)
                    @test total_bytes <= alloc_budget
                    @test MPSKit._retained_host_buffer_bytes() <= eff_alloc_budget
                    @test retained_cnt == 8
                    @test trimmed_cnt == 32
                finally
                    foreach(a -> _release_allocator!(a; force = true), allocs)
                end
                @test MPSKit._retained_host_buffer_bytes() <= base_retained
            end
        end

        # #5: N=40 MemoryStorage envs stay within process-wide retained-bytes budget
        GC.gc(true)
        budget = Int64(64 * 1024) # 64 KiB tight global cap (< 40 * 2 * ~12 KiB)
        L = 4
        H_fin = transverse_field_ising(; g = 1.5, L)
        ψ_fin = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^12)
        _withenv_config(
            "MPSKIT_CPU_BUFFER_TRIM_BYTES" => string(64 * mib),
            "MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => string(budget),
        ) do
            base_retained = MPSKit._retained_host_buffer_bytes()
            eff_budget = budget + base_retained
            _withenv_config("MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => string(eff_budget)) do
                envs_list = [
                    environments(ψ_fin, H_fin, ψ_fin; storage = MemoryStorage()) for _ in 1:40
                ]
                try
                    for e in envs_list
                        # Force recalculation of both halves
                        MPSKit.poison!(e, 2)
                        MPSKit.leftenv(e, L, ψ_fin)
                        MPSKit.rightenv(e, 1, ψ_fin)
                    end
                    total_shell_bytes = sum(envs_list) do e
                        isnothing(e.scratch.halves) ? Int64(0) :
                            sum(a -> a isa BufferAllocator ? Int64(length(a)) : Int64(0), e.scratch.halves)
                    end
                    @test total_shell_bytes <= eff_budget
                    @test MPSKit._retained_host_buffer_bytes() <= eff_budget
                    # Ensure at least some shells were retained and some were trimmed by the cap
                    retained_count = count(envs_list) do e
                        !isnothing(e.scratch.halves) &&
                            any(a -> a isa BufferAllocator && length(a) > 0, e.scratch.halves)
                    end
                    trimmed_count = count(envs_list) do e
                        !isnothing(e.scratch.halves) &&
                            any(a -> a isa BufferAllocator && length(a) == 0, e.scratch.halves)
                    end
                    @test retained_count > 0
                    @test trimmed_count > 0
                finally
                    foreach(MPSKit.release_environments!, envs_list)
                end
                @test MPSKit._retained_host_buffer_bytes() <= base_retained
            end
        end

        # #5: DiskStorage and HostEnvStorage NEVER retain idle CPU scratch (always 0 bytes)
        _withenv_config(
            "MPSKIT_CPU_BUFFER_TRIM_BYTES" => string(64 * mib),
            "MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => string(512 * mib),
        ) do
            if MPSKit.REFCOUNTED_MMAP
                mktempdir() do dir
                    ds = MPSKit.DiskStorage(; dir, threshold = 0, fallback = false)
                    e_disk = environments(ψ_fin, H_fin, ψ_fin; storage = ds)
                    MPSKit.leftenv(e_disk, L, ψ_fin)
                    MPSKit.rightenv(e_disk, 1, ψ_fin)
                    @test !isnothing(e_disk.scratch.halves)
                    @test all(
                        a -> !(a isa BufferAllocator) || (length(a) == 0 && a.max_offset == 0),
                        e_disk.scratch.halves,
                    )
                    MPSKit.release_environments!(e_disk)
                end
            end
            for disk_flag in (false, MPSKit.REFCOUNTED_MMAP)
                mktempdir() do dir
                    hs = MPSKit.HostEnvStorage(; disk = disk_flag, dir, threshold = 0, fallback = false)
                    e_host = environments(ψ_fin, H_fin, ψ_fin; storage = hs)
                    MPSKit.leftenv(e_host, L, ψ_fin)
                    MPSKit.rightenv(e_host, 1, ψ_fin)
                    @test !isnothing(e_host.scratch.halves)
                    @test all(
                        a -> !(a isa BufferAllocator) || (length(a) == 0 && a.max_offset == 0),
                        e_host.scratch.halves,
                    )
                    MPSKit.release_environments!(e_host)
                end
            end
        end

        # #7: Rate-limited zero-allocation RSS reader & 0 B/call fast path
        if Sys.islinux()
            rss_ref = Defaults._self_rss_bytes()
            rss_fast = MPSKit._read_self_rss_bytes_fast()
            @test rss_ref > 0
            @test rss_fast > 0
            @test abs(rss_fast - rss_ref) <= max(Int64(64 * mib), rss_ref ÷ 4)

            _alloc_rss_fast() = (MPSKit._read_self_rss_bytes_fast(); @allocated MPSKit._read_self_rss_bytes_fast())
            @test _alloc_rss_fast() == 0

            MPSKit._reset_host_trim_caches!()
            r1 = MPSKit._cached_self_rss_bytes()
            ts1 = MPSKit._HOST_TRIM_RSS_CACHE_NS[]
            @test r1 > 0 && ts1 > 0
            r2 = MPSKit._cached_self_rss_bytes()
            ts2 = MPSKit._HOST_TRIM_RSS_CACHE_NS[]
            @test r2 == r1
            @test ts2 == ts1 # rate-limited: did not re-probe within 250 ms

            _alloc_cached_rss() = (MPSKit._cached_self_rss_bytes(); @allocated MPSKit._cached_self_rss_bytes())
            @test _alloc_cached_rss() == 0

            _withenv_config("MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES" => string(Int64(1024)^4)) do
                MPSKit._HOST_TRIM_LAST_RSS[] = Int64(0)
                MPSKit._maybe_host_gc_trim!() # seed baseline
                _alloc_gc_trim() = (MPSKit._maybe_host_gc_trim!(); @allocated MPSKit._maybe_host_gc_trim!())
                @test _alloc_gc_trim() == 0
            end

            buf = BufferAllocator(; sizehint = 2 * Int(mib))
            resize!(buf, 2 * Int(mib))
            buf.max_offset = 2 * Int(mib)
            _withenv_config(
                "MPSKIT_CPU_BUFFER_TRIM_BYTES" => string(64 * mib),
                "MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES" => string(512 * mib),
            ) do
                _release_allocator!(buf) # first call registers and retains
                @test length(buf) >= 2 * Int(mib)
                _alloc_rel(b) = (_release_allocator!(b); @allocated _release_allocator!(b))
                @test _alloc_rel(buf) == 0
                _release_allocator!(buf; force = true)
            end
        end
    finally
        Defaults.cpu_buffer_trim[] = old_trim
        MPSKit._reset_host_trim_caches!()
    end
end

@testset "Allocator-aware eager free helpers on CPU" begin
    t = TensorMap(randn(ComplexF64, 4, 4), ℂ^4 ← ℂ^4)
    # Safe no-ops for GC-managed CPU tensors across all allocators
    @test _free_temp_tensor!(t, DefaultAllocator()) === nothing
    @test _free_temp_tensor!(t, BufferAllocator()) === nothing
    @test _free_temp_tensor!(t, ManualAllocator()) === nothing
    @test _free_non_aliasing_tensor!(t, ManualAllocator(), t) === nothing
    @test _free_non_aliasing_tensor!(t, DefaultAllocator()) === nothing
    @test _free_non_aliasing_tensor!(nothing, ManualAllocator()) === nothing

    # ManualAllocator malloc-backed temporary is freed safely without touching GC tensor
    m = MPSKit.TensorOperations.tensoralloc(typeof(t), space(t), Val(true), ManualAllocator())
    fill!(m.data, 1.0)
    @test _free_non_aliasing_tensor!(m, ManualAllocator(), t) === nothing
end

_fast_tests || @testset "KrylovKit _apply_inplace! overwrites NaN and matches apply bit-identically" begin
    Random.seed!(7)
    L = 2
    P = ℂ^2
    X = TensorMap(ComplexF64[0 1; 1 0], P ← P)
    Z = TensorMap(ComplexF64[1 0; 0 -1], P ← P)
    H = InfiniteMPOHamiltonian(fill(P, L), ((i, i + 1) => X ⊗ X + 0.7 * (Z ⊗ Z) for i in 1:L)...)
    ψ = InfiniteMPS(randn, ComplexF64, fill(P, L), fill(ℂ^8, L))
    envs = environments(ψ, H, ψ; storage = MemoryStorage())

    # SingleTransferMatrix & ProductTransferMatrix & RegTransferMatrix
    tm1 = TransferMatrix(ψ.AL[1], ψ.AL[1])
    tm2 = flip(TransferMatrix(ψ.AL, ψ.AL))
    tmr = MPSKit.regularize(tm2, MPSKit.r_LL(ψ, L), MPSKit.l_LL(ψ, 1))
    v = TensorMap(randn(ComplexF64, 8, 8), ℂ^8 ← ℂ^8)

    for op in (tm1, flip(tm1), tm2, tmr)
        @test KrylovKit._supports_inplace_apply(op, v)
        ref = op(v)
        y = similar(ref)
        fill!(y.data, complex(NaN, NaN))
        ret = KrylovKit._apply_inplace!(y, op, v)
        @test ret === y
        @test y == ref
        @test KrylovKit._supports_inplace_apply(_KrylovRawOp(op), v)
        fill!(y.data, complex(Inf, -Inf))
        @test KrylovKit._apply_inplace!(y, _KrylovRawOp(op), v) === y
        @test y == ref
    end

    # Derivative operators (AC, C, prepared PrecomputedAC/C)
    Hac = AC_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    Hc = C_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    for (op, x) in ((Hac, ψ.AC[1]), (Hc, ψ.C[1]))
        @test KrylovKit._supports_inplace_apply(op, x)
        ref = op(x)
        y = similar(ref)
        fill!(y.data, complex(NaN, NaN))
        @test KrylovKit._apply_inplace!(y, op, x) === y
        @test y == ref
        S = ScratchOutputOperator(op, BufferAllocator(), 4)
        @test KrylovKit._supports_inplace_apply(S, x)
        fill!(y.data, complex(NaN, NaN))
        @test KrylovKit._apply_inplace!(y, S, x) === y
        @test y == ref
    end

    # Environment recalculate! retains CPU scratch buffers below threshold (B2),
    # and trims when MPSKIT_CPU_BUFFER_TRIM_BYTES=0
    old_trim = Defaults.cpu_buffer_trim[]
    try
        Defaults.set_cpu_buffer_trim!(:auto)
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do
            recalculate!(envs, ψ, H, ψ)
            @test !isnothing(envs.scratch.halves)
            @test all(a -> !(a isa BufferAllocator) || (length(a) == 0 && a.max_offset == 0), envs.scratch.halves)
        end
        prev_halves = envs.scratch.halves
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => nothing) do
            recalculate!(envs, ψ, H, ψ)
            @test envs.scratch.halves === prev_halves
            @test any(a -> a isa BufferAllocator && length(a) > 0, envs.scratch.halves)
        end
    finally
        Defaults.cpu_buffer_trim[] = old_trim
    end

    # Bit-identity of environments with cpu_buffer_trim :auto vs :off
    Defaults.set_cpu_buffer_trim!(:off)
    e_off = environments(ψ, H, ψ; storage = MemoryStorage())
    Defaults.set_cpu_buffer_trim!(:auto)
    e_auto = environments(ψ, H, ψ; storage = MemoryStorage())
    @test expectation_value(ψ, H, e_auto) == expectation_value(ψ, H, e_off)
    @test e_auto.GLs[1] == e_off.GLs[1]
    @test e_auto.GRs[1] == e_off.GRs[1]
end

_fast_tests || @testset "G5 owned allocator release & caller-owned preservation" begin
    Random.seed!(19)
    L = 4
    H_fin = transverse_field_ising(; g = 1.2, L)
    ψ_fin = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^4)
    envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MemoryStorage())
    old_trim = Defaults.cpu_buffer_trim[]
    try
        Defaults.set_cpu_buffer_trim!(:auto)
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do
            # Caller-owned BufferAllocator must NOT be trimmed or reset by callee
            custom_buf = BufferAllocator(; sizehint = 1 << 20)
            resize!(custom_buf, 1 << 20)
            custom_buf.max_offset = 1 << 20
            init_len = length(custom_buf)
            init_max = custom_buf.max_offset
            init_ptr = pointer(custom_buf.buffer)

            v1 = variance(ψ_fin, H_fin; allocator = custom_buf)
            @test isfinite(v1)
            @test length(custom_buf) == init_len
            @test custom_buf.max_offset == init_max
            @test pointer(custom_buf.buffer) == init_ptr

            ψ_opt = copy(ψ_fin)
            MPSKit.changebond!(1, Val(:right), ψ_opt, H_fin, OptimalExpand(; trunc = truncrank(1)), envs_fin; allocator = custom_buf)
            @test length(custom_buf) == init_len
            @test custom_buf.max_offset == init_max
            @test pointer(custom_buf.buffer) == init_ptr

            ψ_sk = copy(ψ_fin)
            MPSKit.changebond!(1, Val(:right), ψ_sk, H_fin, SketchedExpand(; trunc = truncrank(1)), envs_fin; allocator = custom_buf)
            @test length(custom_buf) == init_len
            @test custom_buf.max_offset == init_max
            @test pointer(custom_buf.buffer) == init_ptr

            exci_fin = MPSKit.LeftGaugedQP(rand, ψ_fin, ψ_fin)
            qp_envs = environments(exci_fin, H_fin; lenvs = envs_fin, allocators = (custom_buf,), storage = MemoryStorage())
            @test qp_envs isa MPSKit.AbstractRightQPEnvironments
            @test length(custom_buf) == init_len
            @test custom_buf.max_offset == init_max
            @test pointer(custom_buf.buffer) == init_ptr

            # Owned-allocator paths succeed cleanly under aggressive trim and retain 0 extra bytes
            sβ = sqrt(sinh(0.5))
            cβ = sqrt(cosh(0.5))
            W = reshape([cβ sβ; cβ -sβ], 2, 2)
            T_data = zeros(ComplexF64, 2, 2, 2, 2)
            for i in 1:2, j in 1:2, k in 1:2, l in 1:2, s in 1:2
                T_data[i, j, k, l] += W[s, i] * W[s, j] * W[s, k] * W[s, l]
            end
            O_ml = MultilineMPO([InfiniteMPO([TensorMap(T_data, ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)])])
            ψ_ml = MultilineMPS([InfiniteMPS(randn, ComplexF64, [ℂ^2], [ℂ^4])])
            envs_ml = environments(ψ_ml, O_ml, ψ_ml; storage = MemoryStorage())

            GC.gc(true)
            base_retained = MPSKit._retained_host_buffer_bytes()
            base_tracked = MPSKit._tracked_host_buffer_allocator_bytes()

            @test isfinite(real(dot(ψ_fin, H_fin, ψ_fin, envs_fin)))
            @test isapprox(variance(ψ_fin, H_fin), v1; rtol = 1e-12)
            x_g, _, _ = linear_solve(ψ_fin, H_fin, ψ_fin, DMRGSolve(; maxiter = 1, verbosity = 0); a₀ = 10.0)
            @test norm(x_g) > 0
            x_ls, _, _ = linear_solve(ψ_fin, H_fin, ψ_fin, DMRGSolve(; formulation = LeastSquares(), maxiter = 1, verbosity = 0); a₀ = 10.0)
            @test norm(x_ls) > 0
            vals_ed, _, _ = exact_diagonalization(H_fin; num = 1)
            @test isfinite(real(vals_ed[1]))
            ψ_bug, _ = timestep(copy(ψ_fin), H_fin, 0.0, 0.05, BUG())
            @test norm(ψ_bug) > 0
            ψ_sk2, _ = changebonds(ψ_fin, H_fin, SketchedExpand(; trunc = truncrank(1)))
            @test norm(ψ_sk2) ≈ norm(ψ_fin)
            ψ_ml′, _ = changebonds(ψ_ml, O_ml, OptimalExpand(; trunc = truncrank(1)), envs_ml)
            @test ψ_ml′ isa InfiniteMultilineMPS

            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked
        end
    finally
        Defaults.set_cpu_buffer_trim!(old_trim)
    end
end

_fast_tests || @testset "G6 owned allocator release & exception safety" begin
    Random.seed!(23)
    L = 4
    P = ℂ^2
    H_fin = transverse_field_ising(; g = 1.2, L)
    ψ_fin = FiniteMPS(randn, ComplexF64, L, P, ℂ^4)
    envs_fin = environments(ψ_fin, H_fin, ψ_fin; storage = MemoryStorage())

    X = TensorMap(ComplexF64[0 1; 1 0], P ← P)
    Z = TensorMap(ComplexF64[1 0; 0 -1], P ← P)
    H_inf = InfiniteMPOHamiltonian(fill(P, 2), ((i, i + 1) => X ⊗ X + 0.7 * (Z ⊗ Z) for i in 1:2)...)
    ψ_inf = InfiniteMPS(randn, ComplexF64, fill(P, 2), fill(ℂ^4, 2))
    envs_inf = environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())

    old_trim = Defaults.cpu_buffer_trim[]
    try
        Defaults.set_cpu_buffer_trim!(:auto)
        _withenv_config("MPSKIT_CPU_BUFFER_TRIM_BYTES" => "0") do
            GC.gc(true)
            base_retained = MPSKit._retained_host_buffer_bytes()
            base_tracked = MPSKit._tracked_host_buffer_allocator_bytes()

            # 1. time_evolve / time_evolve! happy path and throwing finalize on step 1
            ψ_te, _, _ = time_evolve(ψ_fin, H_fin, [0.0, 0.05, 0.1], TDVP())
            @test norm(ψ_te) > 0
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked

            ψ_te2 = copy(ψ_fin)
            envs_te2 = environments(ψ_te2, H_fin, ψ_te2; storage = MemoryStorage())
            MPSKit.time_evolve!(ψ_te2, H_fin, [0.0, 0.05], TDVP(), envs_te2)
            @test norm(ψ_te2) > 0
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked

            boom = (_, _, _, _) -> error("boom finalize")
            @test_throws ErrorException time_evolve(ψ_fin, H_fin, [0.0, 0.05], TDVP(; finalize = boom))
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked

            # 2. Infinite timestep! / _timestep_infinite!
            ψ_inf_t, _, _ = timestep!(copy(ψ_inf), H_inf, 0.0, 0.05, TDVP(), environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage()))
            @test norm(ψ_inf_t) ≈ 1.0
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked

            # 3. VUMPS normal exit (maxiter = 1) and throwing finalize cleanup of vumps_scratch
            # (check_miniter requires 1 ≤ miniter ≤ maxiter)
            _, _, info_v1 = find_groundstate(ψ_inf, H_inf, VUMPS(; maxiter = 1, verbosity = 0), environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage()))
            @test info_v1.numiter == 1
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked

            @test_throws ErrorException find_groundstate(
                ψ_inf, H_inf, VUMPS(; maxiter = 2, verbosity = 0, finalize = boom), environments(ψ_inf, H_inf, ψ_inf; storage = MemoryStorage())
            )
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked

            # Verify _release_vumps_scratch! drains/releases both serial and pairs without losing entries
            sc = MPSKit.vumps_scratch(VUMPS(; verbosity = 0), ψ_inf, MPSKit.SerialScheduler())
            resize!(sc.serial, 1 << 16)
            sc.serial.max_offset = 1 << 16
            p = take!(sc.pairs)
            resize!(p[1], 1 << 16); p[1].max_offset = 1 << 16
            resize!(p[2], 1 << 16); p[2].max_offset = 1 << 16
            put!(sc.pairs, p)
            npairs_before = Base.n_avail(sc.pairs)
            MPSKit._release_vumps_scratch!(sc)
            @test length(sc.serial) == 0 && sc.serial.max_offset == 0
            @test Base.n_avail(sc.pairs) == npairs_before
            p2 = take!(sc.pairs)
            @test length(p2[1]) == 0 && length(p2[2]) == 0
            put!(sc.pairs, p2)

            # 4. excitation_scratch! length mismatch releases displaced allocators
            ex_s = MPSKit.ExcitationScratch()
            ϕ2 = MPSKit.LeftGaugedQP(rand, ψ_inf, ψ_inf)
            MPSKit.excitation_scratch!(ex_s, ϕ2)
            old_halves = ex_s.halves
            old_sites = ex_s.sites
            for a in (old_halves..., old_sites...)
                resize!(a, 1 << 14)
                a.max_offset = 1 << 14
            end
            ψ_inf4 = InfiniteMPS(randn, ComplexF64, fill(P, 4), fill(ℂ^4, 4))
            ϕ4 = MPSKit.LeftGaugedQP(rand, ψ_inf4, ψ_inf4)
            MPSKit.excitation_scratch!(ex_s, ϕ4)
            @test length(ex_s.sites) == 4
            @test all(a -> length(a) == 0 && a.max_offset == 0, old_halves)
            @test all(a -> length(a) == 0 && a.max_offset == 0, old_sites)
            MPSKit.release!(ex_s)

            # 5. propagator(::Jeckelmann)
            g_j, x_j = propagator(ψ_fin, 0.5 + 0.5im, H_fin, DynamicalDMRG(; flavour = Jeckelmann(), maxiter = 1, verbosity = 0))
            @test isfinite(g_j) && norm(x_j) > 0
            @test MPSKit._retained_host_buffer_bytes() <= base_retained
            @test MPSKit._tracked_host_buffer_allocator_bytes() <= base_tracked
        end
    finally
        Defaults.set_cpu_buffer_trim!(old_trim)
    end
end
