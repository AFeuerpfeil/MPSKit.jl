using Test
using MPSKit
using TensorKit
using MPSKit: MemoryStorage, DiskStorage, HostEnvStorage, EnvironmentStorage,
    allocate_slot, getslot, setslot!, set_slot_block!, zero_slot_block!,
    update_slot!, add_to_slot!, commit_slot!, release_slot!, trim_cache!,
    prefetch!, with_solve_scope, finalize_sweep!, release_storage!,
    needs_eager_release

@testset "EnvironmentStorage hook protocol (C8)" begin
    @testset "No inline storage-type branches in env files" begin
        env_dir = joinpath(pkgdir(MPSKit), "src", "environments")
        targets = (
            "finite_envs.jl",
            "infinite_envs.jl",
            "qp_envs.jl",
            "multiline_envs.jl",
            "multiple_envs.jl",
            "lazylincocache.jl",
        )
        forbidden = (
            "isa MemoryStorage",
            "isa DiskStorage",
            "isa HostEnvStorage",
            "isa Union{DiskStorage",
            "_is_device_storage(",
            "_has_device_storage(",
            "_clear_host_env_dev_caches!(",
            "_trim_host_env_dev_cache!(",
            "_invalidate_host_env_dev_slot!(",
            "_with_host_env_solve_scope(",
            "_set_slot_block!(",
            "_zero_slot_block!(",
            "_reset_disk_storage!(",
        )
        offenders = String[]
        for rel in targets
            path = joinpath(env_dir, rel)
            for (lineno, line) in enumerate(eachline(path))
                s = strip(line)
                startswith(s, "#") && continue
                for pat in forbidden
                    if occursin(pat, line)
                        push!(offenders, "$rel:$lineno: matched `$pat` in `$s`")
                    end
                end
            end
        end
        @test isempty(offenders)
    end

    @testset "MemoryStorage defaults and trivial hooks" begin
        mem = MemoryStorage()
        t = randn(ComplexF64, ℂ^2 ← ℂ^2)
        slots = [allocate_slot(mem, typeof(t), space(t)) for _ in 1:2]
        copy!(slots[1], t)
        @test getslot(mem, slots, 1, t) === slots[1]

        t2 = randn(ComplexF64, ℂ^2 ← ℂ^2)
        setslot!(mem, slots, 2, t2)
        @test slots[2] === t2
        @test set_slot_block!(mem, slots, 2, 0, t2) === t2
        @test set_slot_block!(mem, slots, 2, 1, t2) === t2
        @test release_slot!(mem, slots, 1) === nothing
        @test trim_cache!(mem, slots) === nothing
        @test trim_cache!(mem, slots; keep = 1) === nothing
        @test trim_cache!(mem, slots; keep = nothing) === nothing
        @test prefetch!(mem, slots, 1, t) === nothing
        @test with_solve_scope(() -> 42, mem) == 42

        d = randn(ComplexF64, ℂ^2 ← ℂ^2)
        ref = slots[1] + d
        add_to_slot!(mem, slots, 1, d)
        @test slots[1] ≈ ref

        t3 = randn(ComplexF64, ℂ^2 ← ℂ^2)
        commit_slot!(mem, slots, 1, t3)
        @test slots[1] === t3

        scratch = MPSKit.EnvironmentScratch()
        @test release_storage!(mem, scratch, slots) === nothing
        @test isempty(slots)

        ψ_cpu = FiniteMPS(4, ℂ^2, ℂ^4)
        @test !needs_eager_release(mem, ψ_cpu)
        @test !needs_eager_release(mem, ψ_cpu, ψ_cpu)
        @test !needs_eager_release(HostEnvStorage(), ψ_cpu)
        if MPSKit.REFCOUNTED_MMAP
            mktempdir() do dir
                ds = DiskStorage(; dir, threshold = 1 << 20)
                @test needs_eager_release(ds, ψ_cpu)
                @test needs_eager_release(HostEnvStorage(ds), ψ_cpu)
            end
        end
    end

    @testset "HostEnvStorage whole-slot sync and solve scope" begin
        hs = HostEnvStorage()
        t = randn(ComplexF64, ℂ^2 ← ℂ^2)
        slots = [allocate_slot(hs, typeof(t), space(t)) for _ in 1:2]
        copy!(slots[1], t)
        @test set_slot_block!(hs, slots, 1, 0, t) === t
        @test with_solve_scope(() -> 7, hs) == 7
        @test trim_cache!(hs, slots) === nothing
        @test trim_cache!(hs, slots; keep = 1) === nothing
        @test release_slot!(hs, slots, 1) === nothing
        @test prefetch!(hs, slots, 1, t) === nothing
    end
end
