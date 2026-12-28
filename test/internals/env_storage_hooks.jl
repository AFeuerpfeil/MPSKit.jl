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

    @testset "FiniteEnvironments type stability & function barrier" begin
        L = 6
        X = TensorMap(ComplexF64[0 1; 1 0], ℂ^2 ← ℂ^2)
        Z = TensorMap(ComplexF64[1 0; 0 -1], ℂ^2 ← ℂ^2)
        H = open_boundary_conditions(InfiniteMPOHamiltonian(Z ⊗ Z) + 2.0 * InfiniteMPOHamiltonian(X), L)
        ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)

        # Explicit storage with 2-arg form (above = nothing): fully concrete return type
        e2_mem = @inferred environments(ψ, H; storage = MemoryStorage())
        @test isconcretetype(typeof(e2_mem))
        @test fieldtype(typeof(e2_mem), :above) === Nothing
        @test fieldtype(typeof(e2_mem), :storage) === MemoryStorage
        @test !(fieldtype(typeof(e2_mem), :halves) === Nothing)

        # Explicit above = nothing: fully concrete return type
        e_none_mem = @inferred environments(ψ, H, nothing; storage = MemoryStorage())
        @test isconcretetype(typeof(e_none_mem))
        @test typeof(e_none_mem) === typeof(e2_mem)

        # Distinct bra/ket with explicit storage: fully concrete (no Union) when above != below
        e_mem = environments(ψ, H, ψ; storage = MemoryStorage())
        @test isconcretetype(typeof(e_mem))
        @test fieldtype(typeof(e_mem), :above) === Nothing
        @test fieldtype(typeof(e_mem), :storage) === MemoryStorage
        @test isconcretetype(fieldtype(typeof(e_mem), :halves))

        # 3-arg return type with concrete storage has concrete halves and storage params
        rts_mem = Base.return_types(
            Core.kwcall,
            (NamedTuple{(:storage,), Tuple{MemoryStorage}}, typeof(environments), typeof(ψ), typeof(H), typeof(ψ)),
        )
        @test length(rts_mem) == 1
        rt_mem = only(rts_mem)
        @test rt_mem isa Union
        for T in Base.uniontypes(rt_mem)
            @test isconcretetype(T)
            @test fieldtype(T, :storage) === MemoryStorage
            @test isconcretetype(fieldtype(T, :halves))
        end

        if MPSKit.REFCOUNTED_MMAP
            e2_disk = @inferred environments(ψ, H; storage = DiskStorage())
            @test isconcretetype(typeof(e2_disk))
            @test fieldtype(typeof(e2_disk), :above) === Nothing
            @test fieldtype(typeof(e2_disk), :halves) === Nothing
            @test fieldtype(typeof(e2_disk), :storage) === DiskStorage
        end

        # Default storage (runtime disk/memory choice): 2-arg form keeps concrete above=Nothing
        e2_def = environments(ψ, H)
        @test fieldtype(typeof(e2_def), :above) === Nothing
        @test isconcretetype(fieldtype(typeof(e2_def), :halves))
        @test isconcretetype(fieldtype(typeof(e2_def), :storage))
        # Return type of default 2-arg environments is a clean 2-way Union of concrete types (never UnionAll)
        rts_def2 = Base.return_types(environments, (typeof(ψ), typeof(H)))
        @test length(rts_def2) == 1
        for T in Base.uniontypes(only(rts_def2))
            @test isconcretetype(T)
            @test fieldtype(T, :above) === Nothing
        end
    end
end
