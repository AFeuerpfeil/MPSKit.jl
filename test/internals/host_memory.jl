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

@testset "MPSKIT_HOST_ENV_DROP_PAGES parsing & resident fraction" begin
    withenv("MPSKIT_HOST_ENV_DROP_PAGES" => nothing) do
        @test MPSKit._host_env_drop_pages_mode() === :auto
    end
    for (raw, m) in (("auto", :auto), ("AUTO", :auto), ("sync", :sync), ("ASYNC", :async), ("off", :off), ("0", :off))
        withenv("MPSKIT_HOST_ENV_DROP_PAGES" => raw) do
            @test MPSKit._host_env_drop_pages_mode() === m
        end
    end
    withenv("MPSKIT_HOST_ENV_DROP_PAGES" => "bogus") do
        @test_throws ArgumentError MPSKit._host_env_drop_pages_mode()
    end
    withenv("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => nothing) do
        @test MPSKit._host_env_resident_fraction() == 0.5
    end
    withenv("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => "0.35") do
        @test MPSKit._host_env_resident_fraction() == 0.35
    end
    for bad in ("-0.1", "1.5", "NaN", "bogus")
        withenv("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => bad) do
            @test_throws ArgumentError MPSKit._host_env_resident_fraction()
        end
    end
end

@testset "Defaults.envdir_configured, fstype detection, and tmpdir aliases" begin
    using MPSKit.Defaults: envdir, envdir_configured, envdir_fstype,
        envdir_usable_for_auto_disk, _classify_statfs_magic,
        _FS_MAGIC_TMPFS, _FS_MAGIC_RAMFS, _FS_MAGIC_NFS, _FS_MAGIC_LUSTRE,
        _FS_MAGIC_CEPH, _FS_MAGIC_GPFS, _FS_MAGIC_CIFS, _FS_MAGIC_SMB2,
        _ENVDIR_FSTYPE_OVERRIDE, _ENVDIR_FSTYPE_CACHE, ENVDIR_PREFERENCE

    # statfs magic classification
    @test _classify_statfs_magic(_FS_MAGIC_TMPFS) === :tmpfs
    @test _classify_statfs_magic(_FS_MAGIC_RAMFS) === :tmpfs
    @test _classify_statfs_magic(_FS_MAGIC_NFS) === :network
    @test _classify_statfs_magic(_FS_MAGIC_LUSTRE) === :network
    @test _classify_statfs_magic(_FS_MAGIC_CEPH) === :network
    @test _classify_statfs_magic(_FS_MAGIC_GPFS) === :network
    @test _classify_statfs_magic(_FS_MAGIC_CIFS) === :network
    @test _classify_statfs_magic(_FS_MAGIC_SMB2) === :network
    @test _classify_statfs_magic(Int64(0xef53)) === :local # ext4
    @test _classify_statfs_magic(Int64(0x58465342)) === :local # xfs

    # public unexported aliases match Defaults.envdir
    @test MPSKit.default_tmpdir_path() == envdir()
    @test isdefined(MPSKit, :set_default_tmpdir_path!)

    old_pref = ENVDIR_PREFERENCE[]
    old_ov = _ENVDIR_FSTYPE_OVERRIDE[]
    old_cache = _ENVDIR_FSTYPE_CACHE[]
    try
        # Unconfigured: envdir_configured() is false; usable_for_auto_disk depends on fstype
        ENVDIR_PREFERENCE[] = ""
        withenv("MPSKIT_ENV_DIR" => nothing) do
            @test !envdir_configured()
            @test envdir() == tempdir()
            @test MPSKit.default_tmpdir_path() == tempdir()
            _ENVDIR_FSTYPE_OVERRIDE[] = :local
            @test envdir_usable_for_auto_disk()
            @test !MPSKit._host_env_disk_default() # HostEnvStorage() stays memory when unconfigured
            _ENVDIR_FSTYPE_OVERRIDE[] = :network
            @test !envdir_usable_for_auto_disk()
            _ENVDIR_FSTYPE_OVERRIDE[] = :tmpfs
            @test !envdir_usable_for_auto_disk()
        end

        # Preference-only (no env var): envdir_configured() is true, HostEnvStorage() auto-engages unless tmpfs
        ENVDIR_PREFERENCE[] = "/mock/pref/dir"
        withenv("MPSKIT_ENV_DIR" => nothing, "MPSKIT_HOST_ENV_DISK" => nothing) do
            @test envdir_configured()
            @test envdir() == "/mock/pref/dir"
            @test MPSKit.default_tmpdir_path() == "/mock/pref/dir"
            _ENVDIR_FSTYPE_OVERRIDE[] = :local
            @test envdir_usable_for_auto_disk()
            @test MPSKit._host_env_disk_default() == MPSKit.REFCOUNTED_MMAP
            _ENVDIR_FSTYPE_OVERRIDE[] = :network
            @test envdir_usable_for_auto_disk()
            @test MPSKit._host_env_disk_default() == MPSKit.REFCOUNTED_MMAP
            _ENVDIR_FSTYPE_OVERRIDE[] = :tmpfs
            @test !envdir_usable_for_auto_disk()
            @test !MPSKit._host_env_disk_default()
        end

        # Env var overrides preference
        withenv("MPSKIT_ENV_DIR" => "/mock/env/dir", "MPSKIT_HOST_ENV_DISK" => nothing) do
            @test envdir_configured()
            @test envdir() == "/mock/env/dir"
            _ENVDIR_FSTYPE_OVERRIDE[] = :local
            @test envdir_usable_for_auto_disk()
            @test MPSKit._host_env_disk_default() == MPSKit.REFCOUNTED_MMAP
        end

        # Real Linux statfs on /tmp and /dev/shm (when present)
        if Sys.islinux()
            _ENVDIR_FSTYPE_OVERRIDE[] = nothing
            _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
            @test envdir_fstype(tempdir()) in (:local, :tmpfs, :network)
            if isdir("/dev/shm")
                _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
                fs = @test_logs (:warn, r"tmpfs") envdir_fstype("/dev/shm")
                @test fs === :tmpfs
            end
        end
    finally
        ENVDIR_PREFERENCE[] = old_pref
        _ENVDIR_FSTYPE_OVERRIDE[] = old_ov
        _ENVDIR_FSTYPE_CACHE[] = old_cache
    end
end

# The RSS measurement relies on Linux `/proc/self/status` and refcounted mmap.
if Sys.islinux() && MPSKit.REFCOUNTED_MMAP
    @testset "HostEnvStorage LRU eviction, budget & active-slot protection" begin
        mktempdir() do dir
            nbytes = 16 * MiB
            n = isqrt(nbytes ÷ sizeof(Float64))
            V = ℂ^n
            storage = DiskStorage(; dir, sizehint = 5 * nbytes + 64 * 1024)
            slots = [
                allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
                for _ in 1:4
            ]
            refs = UInt64[]
            for (i, t) in enumerate(slots)
                randn!(Random.MersenneTwister(100 + i), t.data)
                push!(refs, hash(t.data))
            end
            slot_b = Int64(sizeof(slots[1].data))
            old_lim = MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[]
            old_use = MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[]
            old_bud = MPSKit._HOST_ENV_BUDGET_OVERRIDE[]
            old_cgl = MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[]
            old_cgu = MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[]
            try
                MPSKit._host_env_lru_reset!()
                # Budget holds 2 slots comfortably; 3rd triggers eviction of coldest non-active slot.
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = 10 * slot_b
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = 0
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = 2 * slot_b + slot_b ÷ 2
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = -1
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = -1

                withenv("MPSKIT_HOST_ENV_DROP_PAGES" => "auto") do
                    # Touch slots 1, 2 -> resident == 2 slots, zero evictions
                    MPSKit._host_env_after_read!(slots, 1, slots[1])
                    MPSKit._host_env_after_read!(slots, 2, slots[2])
                    st = MPSKit._host_env_lru_stats()
                    @test st.mode === :auto
                    @test st.resident_slots == 2
                    @test st.resident_bytes == 2 * slot_b
                    @test st.evictions == 0
                    @test st.msyncs == 0

                    # Touch slot 1 again so slot 2 is now LRU (coldest)
                    MPSKit._host_env_after_read!(slots, 1, slots[1])
                    # Write slot 3 -> over budget -> evicts slot 2 (NOT slot 1), zero msync!
                    slots[3].data .*= 1.5
                    ref3 = hash(slots[3].data)
                    MPSKit._host_env_after_write!(slots, 3, slots[3])
                    st = MPSKit._host_env_lru_stats()
                    @test st.resident_slots == 2
                    @test st.evictions == 1
                    @test st.msyncs == 0
                    @test haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(slots), 1))
                    @test haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(slots), 3))
                    @test !haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(slots), 2))
                    # Data integrity after MADV_DONTNEED
                    @test hash(slots[2].data) == refs[2]
                    @test hash(slots[3].data) == ref3

                    # Protect slots 1 & 3, write slot 4 -> nothing evicted (slot 4 is auto-protected too)
                    active = Set{Tuple{UInt, Int}}([(objectid(slots), 1), (objectid(slots), 3)])
                    MPSKit._host_env_after_write!(slots, 4, slots[4]; active_keys = active)
                    st = MPSKit._host_env_lru_stats()
                    @test st.resident_slots == 3
                    @test st.evictions == 1

                    # Unprotect slot 1 and simulate >90% cgroup pressure -> escalates to msync + pageout
                    MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = 10 * slot_b
                    MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = Int64(9.5 * slot_b)
                    ev = MPSKit._host_env_evict_if_needed!(; active_keys = Set([(objectid(slots), 3), (objectid(slots), 4)]))
                    @test ev.evicted >= 1
                    @test ev.msyncs >= 1
                    @test ev.pageouts >= 1
                    @test hash(slots[1].data) == refs[1]

                    # Budget subtracts pinned staging bytes
                    MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = -1
                    MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = 100 * MiB
                    withenv("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => "0.5") do
                        @test MPSKit._host_env_resident_budget_bytes(0) == 50 * MiB
                        @test MPSKit._host_env_resident_budget_bytes(10 * MiB) == 40 * MiB
                    end

                    # MADV_WILLNEED readahead on registered mmap succeeds and leaves data intact
                    @test MPSKit._willneed_host_tensor_pages!(slots[1]) == slot_b
                    @test hash(slots[1].data) == refs[1]
                end

                # Drop owner clears all entries cleanly
                MPSKit._host_env_lru_drop_owner!(slots)
                @test MPSKit._host_env_lru_stats().resident_slots == 0
                @test MPSKit._host_env_lru_stats().resident_bytes == 0
            finally
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = old_lim
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = old_use
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = old_bud
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = old_cgl
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = old_cgu
                MPSKit._host_env_lru_reset!()
            end
        end
    end

    @testset "DONTNEED write->drop->read integrity (ext4 & tmpfs if available)" begin
        test_dirs = Tuple{String, String}[("tempdir", tempdir())]
        if isdir("/dev/shm")
            push!(test_dirs, ("tmpfs", "/dev/shm"))
        end
        for (label, base) in test_dirs
            mktempdir(base) do dir
                nbytes = 32 * MiB
                n = isqrt(nbytes ÷ sizeof(Float64))
                V = ℂ^n
                storage = DiskStorage(; dir, sizehint = nbytes + 64 * 1024)
                t = allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
                randn!(Random.MersenneTwister(5678), t.data)
                ref_hash = hash(t.data)
                ref_sum = sum(t.data)
                GC.gc()
                rss_before = vmrss_bytes()
                released = MPSKit._release_host_tensor_pages!(t, :dontneed)
                @test released == sizeof(t.data)
                rss_after = vmrss_bytes()
                @info "DONTNEED check ($label)" drop = Base.format_bytes(rss_before - rss_after)
                @test rss_before - rss_after >= sizeof(t.data) ÷ 2
                @test hash(t.data) == ref_hash
                @test sum(t.data) === ref_sum
            end
        end
    end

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
