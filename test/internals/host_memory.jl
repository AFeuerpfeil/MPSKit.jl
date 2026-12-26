println("
---------------------------------------------
|  Host memory limits & mmap page release   |
---------------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: DiskStorage, MemoryStorage, allocate_tensor
using MPSKit.Defaults: _host_memory_limit_bytes, _host_available_memory_bytes,
    _cgroup_memory_limit_bytes, _slurm_memory_limit_bytes, _CGROUP_ROOT, _PROC_SELF_CGROUP
using TensorKit
using BlockTensorKit
using Random

function with_mock_cgroup(f, root::AbstractString, proc_cgroup::AbstractString)
    old_root, old_proc = _CGROUP_ROOT[], _PROC_SELF_CGROUP[]
    _CGROUP_ROOT[] = root
    _PROC_SELF_CGROUP[] = proc_cgroup
    try
        return f()
    finally
        _CGROUP_ROOT[] = old_root
        _PROC_SELF_CGROUP[] = old_proc
    end
end

function vmrss_bytes()::Int
    for line in eachline("/proc/self/status")
        startswith(line, "VmRSS:") && return parse(Int, split(line)[2]) * 1024
    end
    return 0
end

const GiB = Int64(1024)^3
const MiB = Int64(1024)^2

@testset "_host_memory_limit_bytes parsing (mocked cgroup / SLURM)" begin
    total = Int64(Sys.total_memory())
    nolimit_env = ("SLURM_MEM_PER_NODE" => nothing, "SLURM_MEM_PER_CPU" => nothing, "SLURM_CPUS_ON_NODE" => nothing)
    mktempdir() do dir
        # cgroup v2: leaf `memory.max = max`, parent job cgroup sets the limit
        root = joinpath(dir, "cg2")
        leaf = joinpath(root, "system.slice", "slurmstepd.scope", "job_1", "step_0")
        mkpath(leaf)
        write(joinpath(leaf, "memory.max"), "max\n")
        write(joinpath(dirname(leaf), "memory.max"), "$(2 * GiB)\n")
        write(joinpath(leaf, "memory.current"), "$(512 * MiB)\n")
        write(joinpath(root, "memory.max"), "max\n")
        proc = joinpath(dir, "proc_cgroup_v2")
        write(proc, "0::/system.slice/slurmstepd.scope/job_1/step_0\n")
        withenv(nolimit_env...) do
            with_mock_cgroup(root, proc) do
                @test _cgroup_memory_limit_bytes() == 2 * GiB
                @test _host_memory_limit_bytes() == min(total, 2 * GiB)
                if total > 2 * GiB
                    @test 0 <= _host_available_memory_bytes() <= 2 * GiB - 512 * MiB
                end
            end
        end

        # cgroup v1 `memory.limit_in_bytes`, unlimited sentinel ignored
        root1 = joinpath(dir, "cg1")
        mkpath(joinpath(root1, "memory", "slurm", "uid_1", "job_2"))
        write(joinpath(root1, "memory", "memory.limit_in_bytes"), "9223372036854771712\n")
        write(joinpath(root1, "memory", "slurm", "uid_1", "job_2", "memory.limit_in_bytes"), "$(3 * GiB)\n")
        proc1 = joinpath(dir, "proc_cgroup_v1")
        write(proc1, "12:cpu,cpuacct:/slurm/uid_1/job_2\n11:memory:/slurm/uid_1/job_2\n")
        withenv(nolimit_env...) do
            with_mock_cgroup(root1, proc1) do
                @test _cgroup_memory_limit_bytes() == 3 * GiB
                @test _host_memory_limit_bytes() == min(total, 3 * GiB)
            end
        end

        # no cgroup files at all: falls back to Sys.total_memory, unless SLURM sets a limit
        empty_root = joinpath(dir, "none")
        mkpath(empty_root)
        with_mock_cgroup(empty_root, joinpath(dir, "missing")) do
            withenv(nolimit_env...) do
                @test _cgroup_memory_limit_bytes() === nothing
                @test _slurm_memory_limit_bytes() === nothing
                @test _host_memory_limit_bytes() == total
                @test _host_available_memory_bytes() >= 0
            end
            withenv(nolimit_env..., "SLURM_MEM_PER_NODE" => "1024") do
                @test _slurm_memory_limit_bytes() == GiB
                @test _host_memory_limit_bytes() == min(total, GiB)
            end
            withenv(nolimit_env..., "SLURM_MEM_PER_CPU" => "256", "SLURM_CPUS_ON_NODE" => "2") do
                @test _slurm_memory_limit_bytes() == 512 * MiB
            end
            withenv(nolimit_env..., "SLURM_MEM_PER_NODE" => "junk") do
                @test _slurm_memory_limit_bytes() === nothing
            end
        end

        # min(cgroup, SLURM)
        withenv(nolimit_env..., "SLURM_MEM_PER_NODE" => "1024") do
            with_mock_cgroup(root, proc) do
                @test _host_memory_limit_bytes() == min(total, GiB)
            end
        end
    end
end

@testset "MPSKIT_HOST_ENV_DROP_PAGES parsing" begin
    withenv("MPSKIT_HOST_ENV_DROP_PAGES" => nothing) do
        @test MPSKit._host_env_drop_pages_mode() === :sync
    end
    for (raw, m) in (("sync", :sync), ("ASYNC", :async), ("off", :off), ("0", :off))
        withenv("MPSKIT_HOST_ENV_DROP_PAGES" => raw) do
            @test MPSKit._host_env_drop_pages_mode() === m
        end
    end
    withenv("MPSKIT_HOST_ENV_DROP_PAGES" => "bogus") do
        @test_throws ArgumentError MPSKit._host_env_drop_pages_mode()
    end
end

# The RSS measurement relies on Linux `/proc/self/status` and refcounted mmap.
if Sys.islinux() && MPSKit.REFCOUNTED_MMAP
    @testset "mmap page release drops RSS, keeps data (Linux)" begin
        mktempdir() do dir
            nbytes = 256 * MiB
            n = isqrt(nbytes ÷ sizeof(Float64))
            V = ℂ^n
            storage = DiskStorage(; dir, sizehint = nbytes + 64 * 1024)
            t = allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
            randn!(Random.MersenneTwister(1234), t.data)
            ref_hash = hash(t.data)
            ref_sum = sum(t.data)
            GC.gc()
            rss_before = vmrss_bytes()
            @test MPSKit._release_host_tensor_pages!(t, :off) == 0
            released = MPSKit._release_host_tensor_pages!(t, :sync)
            @test released == sizeof(t.data)
            rss_after = vmrss_bytes()
            drop = rss_before - rss_after
            @info "mmap release" tensor = Base.format_bytes(sizeof(t.data)) rss_before = Base.format_bytes(rss_before) rss_after = Base.format_bytes(rss_after) drop = Base.format_bytes(drop)
            # tolerant: at least half of the tensor's pages left RSS
            @test drop >= sizeof(t.data) ÷ 2
            # contents are bit-identical after refault
            @test hash(t.data) == ref_hash
            @test sum(t.data) === ref_sum
            # async mode: rewrite (dirty all pages), release, data still intact
            t.data .*= 2
            ref2 = hash(t.data)
            rss_dirty = vmrss_bytes()
            @test MPSKit._release_host_tensor_pages!(t, :async) == sizeof(t.data)
            @test rss_dirty - vmrss_bytes() >= sizeof(t.data) ÷ 2
            @test hash(t.data) == ref2

            # BlockTensorMap with blocks in the mapping
            W = SumSpace(ℂ^8, ℂ^8)
            bt = allocate_tensor(
                storage, BlockTensorKit.blocktensormaptype(ComplexSpace, 1, 1, Vector{Float64}),
                W ← W
            )
            for b in parent(bt)
                randn!(b.data)
            end
            bt_ref = [copy(b.data) for b in parent(bt)]
            @test MPSKit._release_host_tensor_pages!(bt, :sync) == sum(b -> sizeof(b.data), parent(bt))
            @test all(i -> parent(bt)[i].data == bt_ref[i], eachindex(bt_ref))

            # heap memory is NEVER touched (MADV_DONTNEED would zero anonymous pages)
            th = randn(Float64, ℂ^64 ← ℂ^64)
            th_ref = copy(th.data)
            @test MPSKit._release_host_tensor_pages!(th, :sync) == 0
            @test th.data == th_ref
            tm = allocate_tensor(MemoryStorage(), typeof(th), space(th))
            copy!(tm, th)
            @test MPSKit._release_host_tensor_pages!(tm, :sync) == 0
            @test tm.data == th_ref
        end
    end
end
