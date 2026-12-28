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

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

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

function proc_io_read_bytes()::Union{Nothing, Int64}
    isfile("/proc/self/io") || return nothing
    try
        for line in eachline("/proc/self/io")
            if startswith(line, "read_bytes:")
                return parse(Int64, strip(split(line, ':'; limit = 2)[2]))
            end
        end
    catch
    end
    return nothing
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
    withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => nothing) do
        @test MPSKit._host_env_drop_pages_mode() === :auto
    end
    for (raw, m) in (("auto", :auto), ("AUTO", :auto), ("sync", :sync), ("ASYNC", :async), ("off", :off), ("0", :off))
        withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => raw) do
            @test MPSKit._host_env_drop_pages_mode() === m
        end
    end
    withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => "bogus") do
        @test_throws ArgumentError MPSKit._host_env_drop_pages_mode()
    end
    withenv_config("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => nothing) do
        @test MPSKit._host_env_resident_fraction() == 0.5
    end
    withenv_config("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => "0.35") do
        @test MPSKit._host_env_resident_fraction() == 0.35
    end
    for bad in ("-0.1", "1.5", "NaN", "bogus")
        withenv_config("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => bad) do
            @test_throws ArgumentError MPSKit._host_env_resident_fraction()
        end
    end
end

@testset "Defaults.envdir_configured, fstype detection, and tmpdir aliases" begin
    using MPSKit.Defaults: envdir, envdir_configured, envdir_fstype, envdir_fs_subtype,
        envdir_usable_for_auto_disk, _classify_statfs_magic, _classify_mountinfo_fstype,
        _mountinfo_fstype,
        _FS_MAGIC_TMPFS, _FS_MAGIC_RAMFS, _FS_MAGIC_NFS, _FS_MAGIC_LUSTRE,
        _FS_MAGIC_CEPH, _FS_MAGIC_GPFS, _FS_MAGIC_CIFS, _FS_MAGIC_SMB2, _FS_MAGIC_FUSE,
        _ENVDIR_FSTYPE_OVERRIDE, _ENVDIR_FSTYPE_CACHE, _ENVDIR_FSSUBTYPE_CACHE,
        _STATFS_F_TYPE_OVERRIDE, _PROC_SELF_MOUNTINFO, ENVDIR_PREFERENCE

    # statfs magic classification (including FUSE / fuseblk = 0x65735546 -> :network)
    @test _classify_statfs_magic(_FS_MAGIC_TMPFS) === :tmpfs
    @test _classify_statfs_magic(_FS_MAGIC_RAMFS) === :tmpfs
    @test _classify_statfs_magic(_FS_MAGIC_NFS) === :network
    @test _classify_statfs_magic(_FS_MAGIC_LUSTRE) === :network
    @test _classify_statfs_magic(_FS_MAGIC_CEPH) === :network
    @test _classify_statfs_magic(_FS_MAGIC_GPFS) === :network
    @test _classify_statfs_magic(_FS_MAGIC_CIFS) === :network
    @test _classify_statfs_magic(_FS_MAGIC_SMB2) === :network
    @test _classify_statfs_magic(_FS_MAGIC_FUSE) === :network
    @test _FS_MAGIC_FUSE == Int64(0x65735546)
    @test _classify_statfs_magic(Int64(0xef53)) === :local # ext4
    @test _classify_statfs_magic(Int64(0x58465342)) === :local # xfs

    # mountinfo fstype classification (FUSE subtypes, fuseblk, ceph, nfs4, tmpfs, local)
    @test _classify_mountinfo_fstype("fuse.ceph-fuse") === :network
    @test _classify_mountinfo_fstype("fuseblk") === :network
    @test _classify_mountinfo_fstype("fuse") === :network
    @test _classify_mountinfo_fstype("fuse.sshfs") === :network
    @test _classify_mountinfo_fstype("ceph") === :network
    @test _classify_mountinfo_fstype("nfs4") === :network
    @test _classify_mountinfo_fstype("lustre") === :network
    @test _classify_mountinfo_fstype("tmpfs") === :tmpfs
    @test _classify_mountinfo_fstype("ext4") === nothing
    @test _classify_mountinfo_fstype("xfs") === nothing

    # E13: mocked statfs + /proc/self/mountinfo fixture
    mktempdir() do dir
        mi = joinpath(dir, "mountinfo")
        write(
            mi,
            """
            20 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw
            30 20 0:25 / /dev/shm rw,nosuid,nodev - tmpfs tmpfs rw
            40 20 0:42 / /mnt/ceph rw,relatime shared:2 - fuse.ceph-fuse ceph-fuse rw,allow_other
            41 40 8:2 / /mnt/ceph/local\\040bind rw,relatime - xfs /dev/nvme0n1 rw
            42 20 8:3 / /mnt/win rw,relatime - fuseblk /dev/sdb1 rw
            43 20 0:50 / /mnt/nvme rw,relatime - ext4 /dev/nvme1n1 rw
            """,
        )
        old_ov = _ENVDIR_FSTYPE_OVERRIDE[]
        old_sf = _STATFS_F_TYPE_OVERRIDE[]
        old_mi = _PROC_SELF_MOUNTINFO[]
        old_cache = _ENVDIR_FSTYPE_CACHE[]
        old_sub = _ENVDIR_FSSUBTYPE_CACHE[]
        try
            _ENVDIR_FSTYPE_OVERRIDE[] = nothing
            _PROC_SELF_MOUNTINFO[] = mi

            # FUSE magic + mountinfo fuse.ceph-fuse -> :network with subtype
            _STATFS_F_TYPE_OVERRIDE[] = _FS_MAGIC_FUSE
            _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
            @test envdir_fstype("/mnt/ceph/scratch/job1") === :network
            @test envdir_fs_subtype("/mnt/ceph/scratch/job1") == "fuse.ceph-fuse"

            # mountinfo fuse.ceph-fuse alone classifies as :network even if statfs returns local or nothing
            for mock_ft in (Int64(0xef53), (p -> nothing))
                _STATFS_F_TYPE_OVERRIDE[] = mock_ft
                _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
                @test envdir_fstype("/mnt/ceph/scratch/job2") === :network
                @test envdir_fs_subtype("/mnt/ceph/scratch/job2") == "fuse.ceph-fuse"
            end

            # fuseblk mountinfo entry -> :network
            _STATFS_F_TYPE_OVERRIDE[] = _FS_MAGIC_FUSE
            _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
            @test envdir_fstype("/mnt/win/tmp") === :network
            @test envdir_fs_subtype("/mnt/win/tmp") == "fuseblk"

            # Local ext4 mount -> :local with subtype "ext4"
            _STATFS_F_TYPE_OVERRIDE[] = Int64(0xef53)
            _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
            @test envdir_fstype("/mnt/nvme/work") === :local
            @test envdir_fs_subtype("/mnt/nvme/work") == "ext4"

            # Longest-prefix nested local xfs mount with octal-escaped space beats parent fuse.ceph-fuse
            _STATFS_F_TYPE_OVERRIDE[] = Int64(0x58465342)
            _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
            @test envdir_fstype("/mnt/ceph/local bind/run1") === :local
            @test envdir_fs_subtype("/mnt/ceph/local bind/run1") == "xfs"

            # FUSE magic alone with empty mountinfo still classifies as :network
            mi_empty = joinpath(dir, "mountinfo_empty")
            write(mi_empty, "")
            _PROC_SELF_MOUNTINFO[] = mi_empty
            _STATFS_F_TYPE_OVERRIDE[] = _FS_MAGIC_FUSE
            _ENVDIR_FSTYPE_CACHE[] = ("", :uninit)
            @test envdir_fstype("/some/fuse/dir") === :network
            @test envdir_fs_subtype("/some/fuse/dir") == ""
        finally
            _ENVDIR_FSTYPE_OVERRIDE[] = old_ov
            _STATFS_F_TYPE_OVERRIDE[] = old_sf
            _PROC_SELF_MOUNTINFO[] = old_mi
            _ENVDIR_FSTYPE_CACHE[] = old_cache
            _ENVDIR_FSSUBTYPE_CACHE[] = old_sub
        end
    end

    # public unexported aliases match Defaults.envdir
    @test MPSKit.default_tmpdir_path() == envdir()
    @test isdefined(MPSKit, :set_default_tmpdir_path!)

    old_pref = ENVDIR_PREFERENCE[]
    old_ov = _ENVDIR_FSTYPE_OVERRIDE[]
    old_cache = _ENVDIR_FSTYPE_CACHE[]
    try
        # Unconfigured: envdir_configured() is false; usable_for_auto_disk depends on fstype
        ENVDIR_PREFERENCE[] = ""
        withenv_config("MPSKIT_ENV_DIR" => nothing) do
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
        withenv_config("MPSKIT_ENV_DIR" => nothing, "MPSKIT_HOST_ENV_DISK" => nothing) do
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
        withenv_config("MPSKIT_ENV_DIR" => "/mock/env/dir", "MPSKIT_HOST_ENV_DISK" => nothing) do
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

                withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => "auto") do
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
                    withenv_config("MPSKIT_HOST_ENV_RESIDENT_FRACTION" => "0.5") do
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

            # BlockTensorMap with sub-page blocks: A4 inward alignment never drops shared boundary pages
            W = SumSpace(ℂ^8, ℂ^8)
            bt = allocate_tensor(
                storage, BlockTensorKit.blocktensormaptype(ComplexSpace, 1, 1, Vector{Float64}),
                W ← W
            )
            for b in parent(bt)
                randn!(b.data)
            end
            bt_ref = [copy(b.data) for b in parent(bt)]
            @test MPSKit._release_host_tensor_pages!(bt, :sync) == 0
            @test all(i -> parent(bt)[i].data == bt_ref[i], eachindex(bt_ref))

            # BlockTensorMap with multi-page blocks (32 KiB each) releases wholly-contained pages
            W_big = SumSpace(ℂ^64, ℂ^64)
            bt_big = allocate_tensor(
                storage, BlockTensorKit.blocktensormaptype(ComplexSpace, 1, 1, Vector{Float64}),
                W_big ← W_big
            )
            for b in parent(bt_big)
                randn!(b.data)
            end
            bt_big_ref = [copy(b.data) for b in parent(bt_big)]
            @test MPSKit._release_host_tensor_pages!(bt_big, :sync) == sum(b -> sizeof(b.data), parent(bt_big))
            @test all(i -> parent(bt_big)[i].data == bt_big_ref[i], eachindex(bt_big_ref))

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

    @testset "E13: auto mode on :network/FUSE skips MADV_DONTNEED until cgroup > 95% + MEMLOG drop stats" begin
        mktempdir() do dir
            nbytes = 8 * MiB
            n = isqrt(nbytes ÷ sizeof(Float64))
            V = ℂ^n
            storage = DiskStorage(; dir, sizehint = 4 * nbytes + 64 * 1024)
            slots = [
                allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
                for _ in 1:3
            ]
            refs = UInt64[]
            for (i, t) in enumerate(slots)
                randn!(Random.MersenneTwister(300 + i), t.data)
                push!(refs, hash(t.data))
            end
            slot_b = Int64(sizeof(slots[1].data))

            old_ov = MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[]
            old_lim = MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[]
            old_use = MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[]
            old_bud = MPSKit._HOST_ENV_BUDGET_OVERRIDE[]
            old_cgl = MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[]
            old_cgu = MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[]
            try
                MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[] = :network
                MPSKit._host_env_lru_reset!()
                # Tight budget (1 slot) and 92% cgroup usage (>90% msync threshold, <95% network-drop threshold)
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = 10 * slot_b
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = round(Int64, 9.2 * slot_b)
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = slot_b
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = 10 * slot_b
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = round(Int64, 9.2 * slot_b)

                withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => "auto") do
                    # Touch all 3 slots -> over budget, yet on :network (<95% cgroup) ZERO DONTNEED & ZERO warnings
                    @test_logs min_level = Base.CoreLogging.Warn begin
                        for i in 1:3
                            MPSKit._host_env_after_write!(slots, i, slots[i])
                        end
                        ev = MPSKit._host_env_evict_if_needed!()
                        @test ev.evicted == 0
                        @test ev.msyncs == 0
                        @test ev.bytes == 0
                    end
                    st = MPSKit._host_env_lru_stats()
                    @test st.mode === :auto
                    @test st.evictions == 0
                    @test st.msyncs == 0
                    @test st.released_bytes == 0
                    @test st.drop_time_ns == 0
                    # Direct :auto release and :willneed also refuse on :network below 95%
                    @test MPSKit._release_host_tensor_pages!(slots[1], :auto) == 0
                    @test MPSKit._willneed_host_tensor_pages!(slots[1]) == 0

                    # Cross 95% of cgroup hard limit -> warns once and drops cold slots to avoid OOM
                    MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = round(Int64, 9.6 * slot_b)
                    MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = round(Int64, 9.6 * slot_b)
                    logs_crit, ev_crit = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
                        MPSKit._host_env_evict_if_needed!(; active_keys = ((objectid(slots), 3),))
                    end
                    @test !isempty(logs_crit)
                    @test any(r -> occursin(r"network/FUSE.*95%.*slow"s, r.message) && get(r.kwargs, :maxlog, 0) == 1, logs_crit)
                    @test ev_crit.evicted >= 1
                    @test ev_crit.msyncs >= 1
                    @test ev_crit.bytes >= slot_b
                    st_crit = MPSKit._host_env_lru_stats()
                    @test st_crit.released_bytes >= slot_b
                    @test st_crit.drop_time_ns > 0
                    @test st_crit.phase_released_bytes >= slot_b
                    @test st_crit.phase_drop_time_ns > 0
                    @test hash(slots[1].data) == refs[1]
                end

                # MEMLOG reports drop mode, released bytes, and msync/madvise time per phase
                tmp_log = tempname() * ".jsonl"
                try
                    withenv_config("MPSKIT_MEMLOG" => tmp_log, "MPSKIT_HOST_ENV_DROP_PAGES" => "auto") do
                        MPSKit._with_memlog(:e13_drop_phase; is_dev = false) do
                            return nothing
                        end
                    end
                    lines = filter(!isempty, readlines(tmp_log))
                    @test length(lines) == 1
                    l = lines[1]
                    @test occursin("\"host_env_drop_mode\":\"auto\"", l)
                    @test occursin("\"host_env_phase_released_bytes\":", l)
                    @test occursin("\"host_env_phase_drop_time_s\":", l)
                    @test occursin("\"host_env_drop_time_s\":", l)
                    @test occursin("\"envdir_fstype\":\"network\"", l)
                    # Phase counters were drained by MEMLOG
                    st_post = MPSKit._host_env_lru_stats()
                    @test st_post.phase_released_bytes == 0
                    @test st_post.phase_drop_time_ns == 0
                finally
                    isfile(tmp_log) && rm(tmp_log; force = true)
                end
            finally
                MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[] = old_ov
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = old_lim
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = old_use
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = old_bud
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = old_cgl
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = old_cgu
                MPSKit._host_env_lru_reset!()
            end
        end
    end

    _fast_tests || @testset "E16: solve-scope protection & multi-site recalculate! zero-eviction counter test" begin
        mktempdir() do dir
            # Part 1: Solve-scope protects all slots touched in the current solve over other containers
            nbytes = 4 * MiB
            n = isqrt(nbytes ÷ sizeof(Float64))
            V = ℂ^n
            storage = DiskStorage(; dir, sizehint = 10 * nbytes + 64 * 1024)
            GLs = [
                allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
                for _ in 1:4
            ]
            GRs = [
                allocate_tensor(storage, TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, V ← V)
                for _ in 1:4
            ]
            for (i, t) in enumerate(GLs)
                randn!(Random.MersenneTwister(400 + i), t.data)
            end
            for (i, t) in enumerate(GRs)
                randn!(Random.MersenneTwister(500 + i), t.data)
            end
            slot_b = Int64(sizeof(GLs[1].data))

            old_ov = MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[]
            old_lim = MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[]
            old_use = MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[]
            old_bud = MPSKit._HOST_ENV_BUDGET_OVERRIDE[]
            old_cgl = MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[]
            old_cgu = MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[]
            try
                MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[] = :local
                MPSKit._host_env_lru_reset!()
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = 20 * slot_b
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = 0
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = -1
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = -1
                # Budget fits 4.5 slots: holds all 4 GLs slots, NOT GLs + GRs (8 slots)
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = 4 * slot_b + slot_b ÷ 2

                withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => "auto") do
                    # Seed GRs first (outside solve scope)
                    for i in 1:4
                        MPSKit._host_env_after_write!(GRs, i, GRs[i])
                    end
                    # Enter solve scope and sweep GLs[1..4] repeatedly (only 2 active GPU slots at a time)
                    MPSKit._with_host_env_solve_scope() do
                        for sweep in 1:3
                            for i in 1:4
                                prev_i = mod1(i - 1, 4)
                                active = ((objectid(GLs), i), (objectid(GLs), prev_i))
                                MPSKit._host_env_after_read!(GLs, i, GLs[i]; active_keys = active)
                                MPSKit._host_env_after_write!(GLs, i, GLs[i]; active_keys = active)
                            end
                        end
                        # All 4 GLs slots stayed resident (zero evictions of GLs); GRs were evicted instead!
                        for i in 1:4
                            @test haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(GLs), i))
                        end
                        @test count(i -> haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(GRs), i)), 1:4) == 0

                        # Tighten budget below GLs working set (2.5 slots): Stage B evicts cold GLs slots
                        MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = 2 * slot_b + slot_b ÷ 2
                        ev = MPSKit._host_env_evict_if_needed!(; active_keys = ((objectid(GLs), 3), (objectid(GLs), 4)))
                        @test ev.evicted >= 2
                        @test haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(GLs), 3))
                        @test haskey(MPSKit._HOST_ENV_LRU.entries, (objectid(GLs), 4))
                    end
                end

                # Part 2: Multi-site recalculate! with generous budget -> 0 evictions & ~0 disk read_bytes
                MPSKit._host_env_lru_reset!()
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = 16 * GiB
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = 0
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = 8 * GiB
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = -1
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = -1

                L = 4
                H = repeat(transverse_field_ising(; g = 1.5), L)
                Random.seed!(1616)
                ψ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^8, L))
                withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => "auto", "MPSKIT_ENV_DIR" => dir) do
                    st_env = MPSKit.HostEnvStorage(; disk = true, dir, sizehint = 4 * MiB)
                    envs = environments(ψ, H, ψ; storage = st_env)
                    # Warmup recalculate! so compilation and page allocation settle
                    MPSKit.recalculate!(envs, ψ, H, ψ)
                    MPSKit._host_env_lru_reset!()
                    io_before = proc_io_read_bytes()
                    MPSKit.recalculate!(envs, ψ, H, ψ)
                    # Also simulate multi-site staging touches across GLs & GRs under generous budget
                    MPSKit._with_host_env_solve_scope(envs.storage) do
                        for _ in 1:3, site in 1:L
                            MPSKit._host_env_after_read!(parent(envs.GLs), site, envs.GLs[site])
                            MPSKit._host_env_after_write!(parent(envs.GLs), site, envs.GLs[site])
                            MPSKit._host_env_after_read!(parent(envs.GRs), site, envs.GRs[site])
                            MPSKit._host_env_after_write!(parent(envs.GRs), site, envs.GRs[site])
                        end
                    end
                    io_after = proc_io_read_bytes()
                    st = MPSKit._host_env_lru_stats()
                    @test st.evictions == 0
                    @test st.msyncs == 0
                    @test st.released_bytes == 0
                    if io_before !== nothing && io_after !== nothing
                        # `recalculate!` + 3*L staging touches span ~2*L*sizeof(slot) (here >100 KiB);
                        # Swift compute nodes occasionally observe 2×4 KiB (8192 B) read_bytes noise
                        # from ext4/metadata/readahead even with 0 evictions & 0 msyncs.
                        slot_bytes = sum(t -> length(t.data) * sizeof(eltype(t.data)), envs.GLs) +
                            sum(t -> length(t.data) * sizeof(eltype(t.data)), envs.GRs)
                        io_delta = io_after - io_before
                        io_tol = max(8192, min(slot_bytes ÷ 4, 65536))
                        @test io_delta <= io_tol
                    end
                end
            finally
                MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[] = old_ov
                MPSKit._HOST_ENV_MEMORY_LIMIT_OVERRIDE[] = old_lim
                MPSKit._HOST_ENV_MEMORY_USAGE_OVERRIDE[] = old_use
                MPSKit._HOST_ENV_BUDGET_OVERRIDE[] = old_bud
                MPSKit._HOST_ENV_CGROUP_LIMIT_OVERRIDE[] = old_cgl
                MPSKit._HOST_ENV_CGROUP_USAGE_OVERRIDE[] = old_cgu
                MPSKit._host_env_lru_reset!()
            end
        end
    end
end

@testset "E15: MPSKIT_ENV_STORAGE=memory disables HostEnvStorage disk default, conflict warning, & env storage logging" begin
    mktempdir() do dir
        old_ov = MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[]
        old_pref = MPSKit.Defaults.ENV_STORAGE_PREFERENCE[]
        try
            MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[] = :local
            MPSKit.Defaults.ENV_STORAGE_PREFERENCE[] = "disk"

            # MPSKIT_ENV_STORAGE=memory forces disk=false for HostEnvStorage under unset/auto
            for auto_val in (nothing, "", "auto", "AUTO")
                withenv_config(
                    "MPSKIT_ENV_DIR" => dir,
                    "MPSKIT_ENV_STORAGE" => "memory",
                    "MPSKIT_HOST_ENV_DISK" => auto_val,
                ) do
                    @test MPSKit._host_env_disk_default() === false
                    @test MPSKit.HostEnvStorage() isa MPSKit.HostEnvStorage{MemoryStorage}
                end
            end

            # Preference-based env_storage=:memory also forces disk=false
            MPSKit.Defaults.ENV_STORAGE_PREFERENCE[] = "memory"
            withenv_config(
                "MPSKIT_ENV_DIR" => dir,
                "MPSKIT_ENV_STORAGE" => nothing,
                "MPSKIT_HOST_ENV_DISK" => nothing,
            ) do
                @test MPSKit._host_env_disk_default() === false
                @test MPSKit.HostEnvStorage() isa MPSKit.HostEnvStorage{MemoryStorage}
            end
            MPSKit.Defaults.ENV_STORAGE_PREFERENCE[] = "disk"

            # Explicit MPSKIT_HOST_ENV_DISK=0 with MPSKIT_ENV_STORAGE=memory -> false, NO warning
            withenv_config(
                "MPSKIT_ENV_DIR" => dir,
                "MPSKIT_ENV_STORAGE" => "memory",
                "MPSKIT_HOST_ENV_DISK" => "0",
            ) do
                @test_logs min_level = Base.CoreLogging.Warn begin
                    @test MPSKit._host_env_disk_default() === false
                end
            end

            # Explicit MPSKIT_HOST_ENV_DISK=1 with MPSKIT_ENV_STORAGE=memory -> warns (maxlog=1) & honors disk=true
            withenv_config(
                "MPSKIT_ENV_DIR" => dir,
                "MPSKIT_ENV_STORAGE" => "memory",
                "MPSKIT_HOST_ENV_DISK" => "1",
            ) do
                logs_conf, r1 = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
                    MPSKit._host_env_disk_default()
                end
                @test r1 === true
                @test length(logs_conf) == 1
                @test occursin(r"Conflicting environment storage.*MPSKIT_ENV_STORAGE=memory.*MPSKIT_HOST_ENV_DISK"s, logs_conf[1].message)
                @test get(logs_conf[1].kwargs, :maxlog, 0) == 1
                if MPSKit.REFCOUNTED_MMAP
                    st_conf = @test_logs (:warn, r"Conflicting environment storage") begin
                        MPSKit.HostEnvStorage()
                    end
                    @test st_conf isa MPSKit.HostEnvStorage{DiskStorage}
                end
            end

            # Per-environment storage logging: silent at default verbosity + MEMLOG off, logged at verbosity >= 2 or MEMLOG
            H = transverse_field_ising(; g = 1.5, L = 4)
            ψ = FiniteMPS(4, ℂ^2, ℂ^4)
            withenv_config("MPSKIT_MEMLOG" => nothing, "MPSKIT_VERBOSITY" => nothing) do
                logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
                    environments(ψ, H, ψ; storage = MPSKit.HostEnvStorage(; disk = false))
                end
                @test isempty(filter(r -> r.message == "Environment storage", logs))
            end
            withenv_config("MPSKIT_MEMLOG" => nothing, "MPSKIT_VERBOSITY" => "2") do
                logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
                    environments(ψ, H, ψ; storage = MPSKit.HostEnvStorage(; disk = false))
                end
                es_logs = filter(r -> r.message == "Environment storage", logs)
                @test length(es_logs) == 1
                @test es_logs[1].kwargs[:env_kind] === :finite
                @test es_logs[1].kwargs[:storage] === :host_memory
                @test es_logs[1].kwargs[:disk] === false
            end
            tmp_log = tempname() * ".jsonl"
            try
                withenv_config("MPSKIT_MEMLOG" => tmp_log, "MPSKIT_VERBOSITY" => nothing) do
                    logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Info) do
                        environments(ψ, H, ψ; storage = MemoryStorage())
                    end
                    es_logs = filter(r -> r.message == "Environment storage", logs)
                    @test length(es_logs) == 1
                    @test es_logs[1].kwargs[:storage] === :memory
                end
                blob = read(tmp_log, String)
                @test occursin("\"event\":\"env_storage\"", blob)
                @test occursin("\"env_kind\":\"finite\"", blob)
                @test occursin("\"storage\":\"memory\"", blob)
            finally
                isfile(tmp_log) && rm(tmp_log; force = true)
            end
        finally
            MPSKit.Defaults._ENVDIR_FSTYPE_OVERRIDE[] = old_ov
            MPSKit.Defaults.ENV_STORAGE_PREFERENCE[] = old_pref
        end
    end
end
