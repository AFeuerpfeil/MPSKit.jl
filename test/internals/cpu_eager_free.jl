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
