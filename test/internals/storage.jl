println("
---------------------------
|  Environment storage    |
---------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: MmapStorage, EnvironmentStorage, MemoryStorage, DiskStorage, allocate_tensor,
    materialize, compact!, tensor_slots, isoverflowed, inbuffer
using MPSKit: TensorOperations as TO, BufferAllocator
using TensorKit
using BlockTensorKit
using BlockTensorKit: nonzero_values

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

# stand-in for a storage type in device memory
struct FakeDeviceVector{T} <: DenseVector{T} end

# whether the array `a` lies within the memory of `s`
function inmapping(a::Array, s::MmapStorage)
    lo = UInt(pointer(s))
    p = UInt(pointer(a))
    return lo ≤ p && p + sizeof(a) ≤ lo + length(s)
end
blocks(t::TensorMap) = (t,)
blocks(t::AbstractBlockTensorMap) = collect(nonzero_values(t))
all_inbuffer(t, storage::DiskStorage) = all(b -> inbuffer(b, storage.buffer), blocks(t))

# a tensor whose storage has moved on twice, and which was left behind
@noinline function tensor_outliving_storage(dir, TT, space, nbytes)
    s = DiskStorage(; dir, sizehint = nbytes + 64)
    t = randn!(allocate_tensor(s, TT, space))
    handle = s.buffer.buffer.handle
    other = [randn!(allocate_tensor(s, TT, space))]
    for _ in 1:3
        compact!(s, tensor_slots(other); force = true)
    end
    @assert !inbuffer(t, s.buffer) && s.retired.buffer.handle !== handle
    return t, handle
end
# in a function of its own, such that the tensor is not kept alive by the caller
@noinline function use_tensor_outliving_storage(dir, TT, space, nbytes)
    t, handle = tensor_outliving_storage(dir, TT, space, nbytes)
    ref = copy(t)
    for _ in 1:3
        GC.gc(true)
    end
    alive = (@atomic handle.refs) ≥ 1
    valid = t == ref && permute(t, ((2, 1), (3,))) ≈ permute(ref, ((2, 1), (3,)))
    return handle, alive, valid
end

# a storage whose retired buffer is the mapping `h1`, which nothing else refers to
@noinline function storage_with_retired_buffer(dir, TT, space, nbytes)
    s = DiskStorage(; dir, sizehint = nbytes + 64)
    xs = [randn!(allocate_tensor(s, TT, space))]
    h1 = s.buffer.buffer.handle
    compact!(s, tensor_slots(xs); force = true)
    @assert s.retired.buffer.handle === h1 && !any(t -> inbuffer(t, s.retired), xs)
    return s, xs, h1
end

# Run `f()` while the free disk space of a scratch directory is reported as `available(dir)`, by
# temporarily adding a more specific method for `String` directories, which is removed afterwards.
const DISK_AVAILABLE = Ref{Any}(nothing)
function with_disk_available(f, available)
    DISK_AVAILABLE[] = available
    Core.eval(MPSKit, :(_disk_available_bytes(dir::String) = UInt64($DISK_AVAILABLE[](dir))))
    try
        return Base.invokelatest(f)
    finally
        Base.delete_method(which(MPSKit._disk_available_bytes, (String,)))
        DISK_AVAILABLE[] = nothing
    end
end

const V_U1 = U1Space(0 => 3, 1 => 2, -1 => 2)
const V_F = Vect[FermionParity ⊠ U1Irrep ⊠ SU2Irrep](
    (0, 0, 0) => 2, (1, 1, 1 // 2) => 1, (1, -1, 1 // 2) => 1, (0, 2, 0) => 1
)

if !MPSKit.REFCOUNTED_MMAP
    @testset "unsupported platform" begin
        @test_throws ArgumentError DiskStorage()
        @test_throws ArgumentError MmapStorage(undef, 16)
        @test allocate_tensor(MemoryStorage(), tensormaptype(ComplexSpace, 1, 1, Float64), ℂ^2 ← ℂ^2) isa TensorMap
        dir = mktempdir()
        ds = @test_logs (:warn, r"keeping them in memory") DiskStorage(; dir, fallback = true)
        @test ds.failed
        @test length(ds.buffer) == 0
        @test_logs begin
            t = allocate_tensor(ds, tensormaptype(ComplexSpace, 1, 1, Float64), ℂ^2 ← ℂ^2)
            @test t isa TensorMap
            @test !MPSKit.compact!(ds, MPSKit.tensor_slots([t]); force = true)
            @test MPSKit.owned_storage(ds).failed
        end
    end
else

    @testset "MmapStorage" begin
        dir = mktempdir()
        s = MmapStorage(undef, 1000; dir)
        @test s isa DenseVector{UInt8}
        @test length(s) == 1000 && size(s) == (1000,)
        @test s.dir == dir
        @test isempty(readdir(dir)) # unlinked right away
        s[1] = 0x05
        s[end] = 0x07
        @test s[1] == 0x05 && s[1000] == 0x07
        fill!(s, 0x01)
        @test all(==(0x01), s)
        @test sum(s) == 1000
        @test pointer(s) == pointer(s.data)
        @test Base.unsafe_convert(Ptr{UInt8}, s) == pointer(s)
        @test unsafe_load(pointer(s), 2) == 0x01
        @test Base.elsize(s) == 1
        @test strides(s) == (1,)

        s2 = similar(s, 4096)
        @test s2 isa MmapStorage && length(s2) == 4096 && s2.dir == dir
        @test pointer(s2) != pointer(s)
        @test copy(s) isa MmapStorage && copy(s) == s

        s0 = MmapStorage(undef, 0; dir)
        @test isempty(s0)
        @test similar(s0, 16) isa MmapStorage

        # eager disk-block reservation via `preallocate = true`
        sp = MmapStorage(undef, 4096; dir, preallocate = true)
        @test sp isa MmapStorage && length(sp) == 4096 && isempty(readdir(dir))
        sp[1] = 0x2a
        sp[end] = 0x7f
        @test sp[1] == 0x2a && sp[end] == 0x7f
        @test isempty(MmapStorage(undef, 0; dir, preallocate = true))
        # Only on file systems that reject a file this large up front (`EFBIG`/`ENOSPC`): others,
        # such as XFS, or `posix_fallocate` emulated through `pwrite`, could fill up the disk.
        fstype = try
            readchomp(`stat -f -c %T $dir`)
        catch
            ""
        end
        if Sys.islinux() && fstype in ("ext2/ext3", "tmpfs")
            @test_throws SystemError MmapStorage(undef, typemax(Int64) ÷ 2; dir, preallocate = true)
            @test isempty(readdir(dir)) # failed preallocation still cleans up scratch file
        end

        # `preallocate = true` reserves the disk blocks, while the default file stays sparse
        if Sys.islinux() && fstype in ("ext2/ext3", "tmpfs")
            n = 1 << 20
            path, io = mktemp(dir)
            MPSKit._reserve_scratch_file!(io, n, dir, true)
            path0, io0 = mktemp(dir)
            MPSKit._reserve_scratch_file!(io0, n, dir, false)
            @test filesize(path) == n && filesize(path0) == n
            @test stat(path).blocks * 512 ≥ n
            @test stat(path0).blocks * 512 < n
            close(io)
            close(io0)
            rm(path)
            rm(path0)
        end

        # the default directory comes from the environment
        withenv_config("MPSKIT_ENV_DIR" => dir) do
            @test MPSKit.Defaults.envdir() == dir
            @test MmapStorage(undef, 16).dir == dir
            @test DiskStorage().dir == dir
        end
        @test MPSKit.Defaults.envdir() isa String
    end

    @testset "BufferAllocator{MmapStorage}" begin
        dir = mktempdir()
        buffer = BufferAllocator{MmapStorage}()
        buffer.buffer = MmapStorage(undef, 1024; dir)

        # buffer-backed temporaries are regular arrays
        @test @constinferred(TO.buffer_arraytype(Vector{Float64}, buffer)) === Vector{Float64}
        @test TO.buffer_arraytype(Matrix{ComplexF64}, buffer) === Matrix{ComplexF64}

        a = TO.tensoralloc(Vector{Float64}, 10, Val(true), buffer)
        @test a isa Vector{Float64} && length(a) == 10
        @test inmapping(a, buffer.buffer)
        b = TO.tensoralloc(Matrix{ComplexF64}, (3, 4), Val(true), buffer)
        @test b isa Matrix{ComplexF64} && size(b) == (3, 4)
        @test inmapping(b, buffer.buffer)
        a .= 1:10
        b .= 2
        @test a == 1:10 && all(==(2), b)

        # non-temporaries never come from the buffer
        c = TO.tensoralloc(Vector{Float64}, 10, Val(false), buffer)
        @test !inmapping(c, buffer.buffer)

        # overflow falls back on the heap, but is recorded
        d = TO.tensoralloc(Vector{Float64}, 1000, Val(true), buffer)
        @test d isa Vector{Float64} && length(d) == 1000
        @test !inmapping(d, buffer.buffer)
        @test buffer.max_offset > length(buffer)
        required = buffer.max_offset

        # an empty buffer grows to the recorded size, in the same directory
        old = buffer.buffer
        empty!(buffer)
        e = TO.tensoralloc(Vector{Float64}, 10, Val(true), buffer)
        @test length(buffer) ≥ required
        @test buffer.buffer !== old
        @test buffer.buffer isa MmapStorage && buffer.buffer.dir == dir
        @test inmapping(e, buffer.buffer)
    end

    @testset "allocate_tensor ($(sectortype(V)))" for V in (V_U1, V_F)
        W = SumSpace(V, oneunit(V))
        TT = tensormaptype(spacetype(V), 2, 1, ComplexF64)
        BT = blocktensormaptype(spacetype(V), 2, 1, ComplexF64)
        dir = mktempdir()
        disk = DiskStorage(; dir, sizehint = 1 << 20)
        mem = MemoryStorage()
        @test disk isa EnvironmentStorage && mem isa EnvironmentStorage

        for (T, sp) in ((TT, V ⊗ V ← V), (BT, W ⊗ W ← W))
            t_mem = allocate_tensor(mem, T, sp)
            t_disk = allocate_tensor(disk, T, sp)
            @test typeof(t_mem) == typeof(T(undef, sp))
            @test typeof(t_disk) == typeof(t_mem)
            @test space(t_disk) == sp
            @test all_inbuffer(t_disk, disk)
            @test all(b -> b.data isa Vector{ComplexF64}, blocks(t_disk))
            # TensorKit assumes that data vectors start at the beginning of their memory
            @static if isdefined(Core, :Memory)
                @test all(b -> Base.memoryrefoffset(b.data.ref) == 1, blocks(t_disk))
            end
            @test !isoverflowed(disk)

            # contractions work, and agree between storages
            x = randn!(t_disk)
            y = copy!(t_mem, x)
            @test x == y
            M = randn(ComplexF64, domain(sp)[1] ← domain(sp)[1])
            N = randn(ComplexF64, codomain(sp)[1] ← codomain(sp)[1])
            @plansor z_disk[-1 -2; -3] := N[-1; 1] * x[1 -2; 2] * M[2; -3]
            @plansor z_mem[-1 -2; -3] := N[-1; 1] * y[1 -2; 2] * M[2; -3]
            @test z_disk ≈ z_mem
            @test permute(x, ((2, 1), (3,))) ≈ permute(y, ((2, 1), (3,)))

            # also when writing into a tensor on disk
            out = allocate_tensor(disk, T, sp)
            @plansor out[-1 -2; -3] = N[-1; 1] * x[1 -2; 2] * M[2; -3]
            @test out ≈ z_mem
            @test all_inbuffer(out, disk)

            # materialize
            for storage in (mem, disk)
                x′ = materialize(storage, z_mem)
                @test typeof(x′) == typeof(z_mem)
                @test x′ == z_mem
                @test all(b -> b.data !== z_mem.data, blocks(x′))
                storage isa DiskStorage && @test all_inbuffer(x′, storage)
            end
        end
        @test disk.live_bytes > 0

        # sparse block tensors are materialized blockwise
        S = SparseBlockTensorMap(randn(ComplexF64, W ⊗ W ← W))
        for I in collect(eachindex(S))[1:2:end]
            delete!(S.data, I)
        end
        S′ = materialize(disk, S)
        @test S′ isa SparseBlockTensorMap && S′ == S
        @test all_inbuffer(S′, disk)
    end

    @testset "unsupported tensors" begin
        V = ℂ^2
        TT = TensorMap{Float64, ComplexSpace, 1, 1, FakeDeviceVector{Float64}}
        @test_throws ArgumentError allocate_tensor(DiskStorage(; dir = mktempdir()), TT, V ← V)
        TB = tensormaptype(ComplexSpace, 1, 1, BigFloat)
        @test_throws ArgumentError allocate_tensor(DiskStorage(; dir = mktempdir()), TB, V ← V)
        @test allocate_tensor(MemoryStorage(), TB, V ← V) isa TB
    end

    @testset "compact!" begin
        V = U1Space(0 => 4, 1 => 3, -1 => 3)
        TT = tensormaptype(spacetype(V), 2, 1, Float64)
        space = V ⊗ V ← V
        nbytes = dim(space) * sizeof(Float64)
        dir = mktempdir()

        # a buffer that holds about three tensors
        storage = DiskStorage(; dir, sizehint = 3 * nbytes + 64)
        gen1 = storage.buffer
        ts = [randn!(allocate_tensor(storage, TT, space)) for _ in 1:8]
        refs = copy.(ts)
        @test isoverflowed(storage)
        @test any(g -> g === gen1, storage.earlier) # the full buffer was replaced, not left for the heap
        @test count(t -> inbuffer(t, storage.buffer), ts) < length(ts)
        last = storage.buffer # the buffer that is retired by the compaction

        @testset "growth" begin
            @test compact!(storage, tensor_slots(ts))
            @test storage.buffer !== last
            @test storage.retired === last
            @test isempty(storage.earlier)
            @test length(storage.buffer) ≥ 8 * nbytes
            @test !isoverflowed(storage)
            @test all(t -> inbuffer(t, storage.buffer), ts)
            @test ts == refs
            @test storage.live_bytes == 8 * nbytes
            # nothing left to do
            @test !compact!(storage, tensor_slots(ts))
            @test storage.retired === last
        end
        gen2 = storage.buffer

        @testset "dead space" begin
            # dropping a few tensors is not worth a compaction
            alive = ts[1:6]
            @test !compact!(storage, tensor_slots(alive))
            # dropping most of them is
            alive = ts[1:4:end]
            @test compact!(storage, tensor_slots(alive))
            @test storage.buffer !== gen2
            @test storage.retired === gen2 # the previous generation is released
            @test length(storage.buffer) < length(gen2)
            @test all(t -> inbuffer(t, storage.buffer), alive)
            @test alive == refs[1:4:end]
            ts = alive
            refs = refs[1:4:end]
        end

        @testset "foreign tensors and aliasing" begin
            heap = randn(Float64, space)
            container = Any[ts..., heap, ts[1], nothing]
            @test compact!(storage, tensor_slots(container))
            @test inbuffer(container[end - 2], storage.buffer)
            @test container[end - 2] == heap
            @test container[end - 1] === container[1] # aliases stay aliases
            @test container[end] === nothing
            @test storage.live_bytes == (length(ts) + 1) * nbytes
            # `force` compacts regardless
            old = storage.buffer
            @test compact!(storage, tensor_slots(container); force = true)
            @test storage.retired === old
            @test container[1:length(ts)] == refs
        end

        @testset "block tensors" begin
            W = SumSpace(V, oneunit(V))
            BT = blocktensormaptype(spacetype(V), 2, 1, Float64)
            bstorage = DiskStorage(; dir, sizehint = 64)
            bts = [randn!(allocate_tensor(bstorage, BT, W ⊗ W ← W)) for _ in 1:3]
            sparse = materialize(bstorage, SparseBlockTensorMap(bts[1]))
            brefs = copy.(bts)
            objs = copy(bts)
            @test isoverflowed(bstorage)
            envs = Dict(:GL => bts, :sparse => [sparse], :alias => [bts[2]])
            @test compact!(bstorage, tensor_slots(envs[:GL], envs[:sparse], envs[:alias]))
            @test envs[:alias][1] === bts[2]
            @test bstorage.live_bytes == sum(MPSKit.data_bytes, bts) + MPSKit.data_bytes(sparse)
            @test all(i -> bts[i] === objs[i], eachindex(bts)) # blocks are rebound in place
            @test all(t -> all_inbuffer(t, bstorage), bts)
            @test all_inbuffer(sparse, bstorage)
            @test bts == brefs
            @test sparse == brefs[1]
        end

        @testset "MemoryStorage" begin
            @test !compact!(MemoryStorage(), tensor_slots(ts))
            @test !isoverflowed(MemoryStorage())
        end

        @testset "padding is not dead space" begin
            small = tensormaptype(ComplexSpace, 1, 1, Float32)
            s = DiskStorage(; dir, sizehint = 4096)
            xs = [randn!(allocate_tensor(s, small, ℂ^1 ← ℂ^1)) for _ in 1:20]
            @test !compact!(s, tensor_slots(xs))
        end

        @testset "shared data on different spaces" begin
            s = DiskStorage(; dir, sizehint = 4096)
            x = randn!(allocate_tensor(s, tensormaptype(ComplexSpace, 2, 0, Float64), ℂ^2 ⊗ ℂ^3 ← one(ℂ^1)))
            y = TensorMap(x.data, ℂ^6 ← one(ℂ^1))
            @test y.data === x.data
            xs = Any[x, y]
            @test compact!(s, (c for c in tensor_slots(xs)); force = true) # any iterable
            @test TensorKit.space(xs[1]) == TensorKit.space(x) && TensorKit.space(xs[2]) == TensorKit.space(y)
            @test xs[1].data === xs[2].data
            @test xs[1] == x && xs[2] == y
            @test inbuffer(xs[1], s.buffer)
        end

        @testset "deepcopy" begin
            s = DiskStorage(; dir, sizehint = 4 * nbytes)
            xs = [randn!(allocate_tensor(s, TT, space))]
            s′, xs′ = deepcopy((s, xs))
            @test s′ !== s && s′.dir == s.dir
            @test xs′ == xs && !inbuffer(xs′[1], s.buffer)
            @test compact!(s′, tensor_slots(xs′))
            @test inbuffer(xs′[1], s′.buffer) && xs′ == xs
            m = copyto!(MmapStorage(undef, 8; dir), 1:8)
            m′ = deepcopy(m)
            @test m′ == m && pointer(m′) != pointer(m) && m′.handle !== m.handle
        end

        @testset "tensors keep their mapping alive" begin
            handle, alive, valid = use_tensor_outliving_storage(dir, TT, space, nbytes)
            @test alive # the storage is gone, but the tensor is not
            @test valid
            # the mapping is released once its last tensor is
            for _ in 1:10
                GC.gc(true)
                iszero(@atomic handle.refs) && break
            end
            @test iszero(@atomic handle.refs)
        end

        @testset "retired buffer released when live == 0" begin
            s = DiskStorage(; dir, sizehint = nbytes + 64)
            t = randn!(allocate_tensor(s, TT, space))
            @test compact!(s, tensor_slots([t]); force = true)
            @test !isnothing(s.retired)
            @test length(s.buffer) > 0
            # dropping all live tensors empties the buffer and retires the old one
            @test compact!(s, ())
            @test length(s.buffer) == 0
            @test !isnothing(s.retired)
            # compacting again with live == 0 and empty buffer releases `retired`
            @test !compact!(s, ())
            @test isnothing(s.retired)
        end

        @testset "JordanMPOTensor keeps lazy scalar identities" begin
            H = transverse_field_ising(Float64; L = 3)
            W = H[2]
            @assert W isa MPSKit.JordanMPOTensor && !isempty(W.scalars)
            scalars_before = copy(W.scalars)
            s = DiskStorage(; dir, sizehint = 64)
            @test compact!(s, tensor_slots([W]); force = true)
            @test W.scalars == scalars_before
            @test all(k -> !haskey(W.tensors, k), keys(scalars_before))
            @test all(b -> inbuffer(b, s.buffer), MPSKit.nonzero_values(W.tensors))
        end

        @testset "retired buffer released outside the lock before newbuffer allocation" begin
            s, xs, h1 = storage_with_retired_buffer(dir, TT, space, nbytes)
            @test (@atomic h1.refs) > 0
            # (references to the retired mapping, whether `s` is locked) whenever the free disk
            # space is queried; 64 MiB is enough for the new buffer, but less than the headroom,
            # such that a full garbage collection is requested
            seen = Tuple{Int, Bool}[]
            ok = with_disk_available(
                _ -> (push!(seen, ((@atomic h1.refs), islocked(s.lock))); UInt64(64 << 20))
            ) do
                compact!(s, tensor_slots(xs); force = true)
            end
            @test ok
            @test first(seen)[1] > 0 && first(seen)[2] # still mapped when compaction starts
            @test any(((_, locked),) -> !locked, seen) # garbage collected outside of the lock
            # the last query precedes the allocation of the new buffer: the retired mapping must be
            # released by then, which it is not when collecting garbage under the lock, as a held
            # `ReentrantLock` defers finalizers
            @test seen[end] == (0, true)
            @test iszero(@atomic h1.refs)
            @test all(t -> inbuffer(t, s.buffer), xs)
        end

        @testset "compact! skips or throws when the disk is full" begin
            fdir = mktempdir() # of its own, as the warnings are only logged once per directory
            # with a buffer to keep the tensors in, the compaction is skipped
            s, xs, _ = storage_with_retired_buffer(fdir, TT, space, nbytes)
            refs = copy.(xs)
            old_buf = s.buffer
            res = with_disk_available(_ -> UInt64(0)) do
                @test_logs (:warn, r"need .* but only") compact!(s, tensor_slots(xs); force = true)
            end
            @test res === false
            @test isnothing(s.retired) && s.buffer === old_buf && !s.failed
            @test xs == refs && all(t -> inbuffer(t, old_buf), xs)

            # without one, `fallback = false` throws, and `fallback = true` stays on the heap
            for fallback in (false, true)
                s = DiskStorage(; dir = fdir, threshold = typemax(Int), fallback)
                ys = [randn!(allocate_tensor(s, TT, space))]
                @test length(s.buffer) == 0
                if fallback
                    res = with_disk_available(_ -> UInt64(0)) do
                        @test_logs (:warn, r"could not create a scratch file") compact!(
                            s, tensor_slots(ys); force = true
                        )
                    end
                    @test res === false && s.failed
                else
                    err = with_disk_available(_ -> UInt64(0)) do
                        try
                            compact!(s, tensor_slots(ys); force = true)
                        catch e
                            e
                        end
                    end
                    @test err isa SystemError && err.errnum == Libc.ENOSPC
                    @test !s.failed
                end
            end
        end

        @testset "unusable scratch directory: fallback = $fallback" for fallback in (true, false)
            bad_dir = mktempdir()
            s = DiskStorage(; dir = bad_dir, sizehint = 2 * nbytes + 64, fallback)
            xs = [randn!(allocate_tensor(s, TT, space)) for _ in 1:2]
            @test compact!(s, tensor_slots(xs); force = true)
            @test !isnothing(s.retired)
            refs = copy.(xs)
            old_buf = s.buffer
            # replace the directory by a regular file, such that no scratch file can be created in it
            rm(bad_dir; recursive = true, force = true)
            write(bad_dir, "blocker")
            try
                if fallback
                    # not a full disk: skipped with a warning of its own
                    res = @test_logs (:warn, r"could not create a new scratch file") begin
                        compact!(s, tensor_slots(xs); force = true)
                    end
                    @test res === false
                else
                    # errors other than a full disk are rethrown
                    err = try
                        compact!(s, tensor_slots(xs); force = true)
                    catch e
                        e
                    end
                    @test err isa Union{SystemError, Base.IOError}
                    @test !MPSKit._is_enospc(err)
                end
                @test isnothing(s.retired) # released before the allocation was attempted
                @test s.buffer === old_buf
                @test !s.failed
                @test xs == refs
                @test all(t -> inbuffer(t, old_buf), xs)
            finally
                rm(bad_dir; force = true)
            end
        end
    end

end # if MPSKit.REFCOUNTED_MMAP

@testset "_apply_buffered edge cases" begin
    # empty `tms` returns a copy (or copies into `outalloc`) instead of uninitialized memory
    v = randn(Float64, ℂ^2 ← ℂ^2)
    alloc = BufferAllocator()
    empty_tms = MPSKit.SingleTransferMatrix[]
    r1 = MPSKit._apply_buffered(empty_tms, v, alloc)
    @test r1 == v && r1 !== v
    @test !MPSKit.in_scratch(r1, alloc)

    r2 = MPSKit._apply_buffered(empty_tms, v, alloc, alloc)
    @test r2 == v && MPSKit.in_scratch(r2, alloc)
    r3 = MPSKit.apply_into_scratch(MPSKit.ProductTransferMatrix(empty_tms), v, alloc)
    @test r3 == v

    # non-symmetric braiding (FibonacciAnyon) promotes real scalar types via `promote_permute`
    Vf = Vect[FibonacciAnyon](:τ => 2)
    Af = randn(Float64, Vf ⊗ Vf ← Vf)
    vf = randn(Float64, Vf ← Vf)
    T = MPSKit.TransferMatrix([Af, Af], [Af, Af]; allocator = alloc)
    expected = foldr((a, b) -> a(b), T.tms; init = vf)
    actual = T(vf)
    @test scalartype(actual) === ComplexF64
    @test actual ≈ expected

    # non-integer quantum dimension (FibonacciAnyon) in transfer-matrix byte sizing must not throw InexactError
    Pfib = Vect[FibonacciAnyon](:I => 1, :τ => 1)
    Vfib = Vect[FibonacciAnyon](:I => 1, :τ => 2)
    Wfib = Vect[FibonacciAnyon](:I => 1, :τ => 1)
    v_fib = randn(ComplexF64, Vfib ⊗ Wfib' ← Vfib)
    O_fib = randn(ComplexF64, Wfib ⊗ Pfib ← Pfib ⊗ Wfib)
    A_fib = randn(ComplexF64, Vfib ⊗ Pfib ← Vfib)
    @test !isinteger(TensorKit.dim(Pfib))
    @test MPSKit._transfer_space_bytes(Pfib, ComplexF64) ==
        ceil(Int64, Float64(TensorKit.dim(Pfib)) * sizeof(ComplexF64))
    @test MPSKit._transfer_space_bytes(space(v_fib), ComplexF64) == length(v_fib.data) * sizeof(ComplexF64)
    @test MPSKit._select_blockwise_chunks_oop_with_out(Val(:left), v_fib, O_fib, A_fib, A_fib) == 0
    @test isfinite(norm(MPSKit.transfer_left(v_fib, O_fib, A_fib, A_fib)))
end

@testset "detach_scratch on AbstractVector and BlockTensorMap" begin
    buffer = BufferAllocator()
    TT = tensormaptype(ComplexSpace, 1, 1, Float64)
    sp = ℂ^2 ← ℂ^2
    # warm up `buffer` so subsequent scratch allocations land in `buffer.buffer` rather than falling back to the heap
    cp = MPSKit.allocator_checkpoint!(buffer)
    TO.tensoralloc(TT, ℂ^4 ← ℂ^4, Val(true), buffer)
    MPSKit.allocator_reset!(buffer, cp)
    t_buf = randn!(TO.tensoralloc(TT, sp, Val(true), buffer))
    t_heap = randn(Float64, sp)
    @test MPSKit.in_scratch(t_buf, buffer)
    @test !MPSKit.in_scratch(t_heap, buffer)

    # AbstractVector: detaches only once per element and preserves identity when nothing is in scratch
    v_mix = [t_buf, t_heap]
    v_det = MPSKit.detach_scratch(v_mix, buffer)
    @test v_det !== v_mix
    @test v_det[1] == t_buf && v_det[1] !== t_buf && !MPSKit.in_scratch(v_det[1], buffer)
    @test v_det[2] === t_heap
    v_clean = [t_heap]
    @test MPSKit.detach_scratch(v_clean, buffer) === v_clean

    # BlockTensorMap & SparseBlockTensorMap
    W = SumSpace(ℂ^1, ℂ^1)
    BT = blocktensormaptype(ComplexSpace, 1, 1, Float64)
    bt_buf = randn!(TO.tensoralloc(BT, W ← W, Val(true), buffer))
    @test MPSKit.in_scratch(bt_buf, buffer)
    bt_det = MPSKit.detach_scratch(bt_buf, buffer)
    @test bt_det !== bt_buf && bt_det == bt_buf && !MPSKit.in_scratch(bt_det, buffer)

    bt_heap = BlockTensorMap(randn(Float64, W ← W))
    @test MPSKit.detach_scratch(bt_heap, buffer) === bt_heap

    sp_buf = SparseBlockTensorMap{TT}(undef_blocks, W ← W)
    sp_buf[1, 1] = randn!(TO.tensoralloc(TT, ℂ^1 ← ℂ^1, Val(true), buffer))
    @test MPSKit.in_scratch(sp_buf, buffer)
    sp_det = MPSKit.detach_scratch(sp_buf, buffer)
    @test sp_det !== sp_buf && sp_det == sp_buf && !MPSKit.in_scratch(sp_det, buffer)
end

if MPSKit.REFCOUNTED_MMAP
    _fast_tests || @testset "W1 storage regressions: A1, A4, A5, A6, B4, B5" begin
        # A1: _HOST_ENV_LRU.resident_bytes is atomic and safe to read concurrently without lock
        MPSKit._host_env_lru_reset!()
        @test (@atomic MPSKit._HOST_ENV_LRU.resident_bytes) == Int64(0)

        # A4: outward alignment for msync vs inward alignment for MADV_DONTNEED / MADV_PAGEOUT
        ps = UInt(MPSKit.Mmap.PAGESIZE)
        base_aligned = ps * UInt(100)
        # Sub-page range: outward covers 1 page, inward returns length 0 (must not touch neighbors)
        out_p, out_len = MPSKit._mmap_page_align(base_aligned + UInt(64), 128)
        in_p, in_len = MPSKit._mmap_page_align_inward(base_aligned + UInt(64), 128)
        @test out_p == Ptr{Cvoid}(base_aligned) && out_len == Csize_t(ps)
        @test in_len == Csize_t(0)
        # Range spanning 3 pages with unaligned start/end: inward covers ONLY the middle full page
        p_span = base_aligned + UInt(128)
        nb_span = Int(2 * ps)
        out_p2, out_len2 = MPSKit._mmap_page_align(p_span, nb_span)
        in_p2, in_len2 = MPSKit._mmap_page_align_inward(p_span, nb_span)
        @test out_p2 == Ptr{Cvoid}(base_aligned) && out_len2 == Csize_t(3 * ps)
        @test in_p2 == Ptr{Cvoid}(base_aligned + ps) && in_len2 == Csize_t(ps)
        # Exact page-aligned range matches identically
        in_p3, in_len3 = MPSKit._mmap_page_align_inward(base_aligned, Int(2 * ps))
        @test in_p3 == Ptr{Cvoid}(base_aligned) && in_len3 == Csize_t(2 * ps)

        # A4 runtime: adjacent tensors sharing a page are preserved on MADV_DONTNEED
        if Sys.islinux()
            mktempdir() do dir
                buf_sz = Int(4 * ps)
                s = DiskStorage(; dir, sizehint = buf_sz)
                # Force a small sub-page tensor; _release_mmap_range! must return false (0 full pages)
                t_small = allocate_tensor(s, tensormaptype(ComplexSpace, 1, 1, Float64), ℂ^4 ← ℂ^4)
                fill!(t_small.data, 3.14)
                @test MPSKit._release_host_tensor_pages!(t_small, :dontneed) == 0
                @test all(==(3.14), t_small.data)
            end
        end

        # A5: MmapStorage cleans up registry & LIVE_MAPPINGS if wrap_mapping fails
        @noinline function _check_mmap_registry_b5(dir, live_before, reg_before)
            s_ok = MmapStorage(undef, 4096; dir)
            @test MPSKit.live_mappings() == live_before + 1
            @test MPSKit._MMAP_REGISTRY_COUNT[] == reg_before + 1
            # Test binary search lookup (B5) across multiple mappings
            s_ok2 = MmapStorage(undef, 8192; dir)
            s_ok3 = MmapStorage(undef, 4096; dir)
            @test MPSKit._MMAP_REGISTRY_COUNT[] == reg_before + 3
            p1 = UInt(pointer(s_ok))
            p2 = UInt(pointer(s_ok2))
            p3 = UInt(pointer(s_ok3))
            @test MPSKit._registered_mmap_dir(p1, 4096) == dir
            @test MPSKit._registered_mmap_dir(p1 + 64, 128) == dir
            @test MPSKit._registered_mmap_dir(p1, 4097) === nothing
            @test MPSKit._registered_mmap_dir(p2, 8192) == dir
            @test MPSKit._registered_mmap_dir(p3 + 4095, 1) == dir
            @test MPSKit._registered_mmap_dir(p3 + 4095, 2) === nothing
            @test MPSKit._registered_mmap_dir(UInt(0x1000), 64) === nothing
            # Confirm registry vector is strictly sorted by base address
            lock(MPSKit._MMAP_REGISTRY_LOCK)
            try
                bases = [e.base for e in MPSKit._MMAP_REGISTRY_SORTED]
                @test issorted(bases)
            finally
                unlock(MPSKit._MMAP_REGISTRY_LOCK)
            end
            return nothing
        end
        mktempdir() do dir
            GC.gc(true); GC.gc(true)
            live_before = MPSKit.live_mappings()
            reg_before = MPSKit._MMAP_REGISTRY_COUNT[]
            _check_mmap_registry_b5(dir, live_before, reg_before)
            GC.gc(true); GC.gc(true)
            @test MPSKit.live_mappings() == live_before
            @test MPSKit._MMAP_REGISTRY_COUNT[] == reg_before
        end

        # A6: compact!(::HostEnvStorage) preserves LRU entries when compaction is skipped
        if Sys.islinux()
            mktempdir() do dir
                TT = tensormaptype(ComplexSpace, 1, 1, Float64)
                st = MPSKit.HostEnvStorage(; disk = true, dir, sizehint = Int(64 * ps))
                t1 = randn!(allocate_tensor(st, TT, ℂ^16 ← ℂ^16))
                slots = [t1]
                MPSKit._host_env_lru_reset!()
                withenv_config("MPSKIT_HOST_ENV_DROP_PAGES" => "auto") do
                    @test MPSKit._host_env_touch_slot!(slots, 1, t1) > 0
                    @test MPSKit._host_env_lru_stats().resident_slots == 1
                    # No overflow, no outside tensors, no fragmentation -> compaction skipped
                    compacted = compact!(st, tensor_slots(slots))
                    @test compacted === false
                    @test MPSKit._host_env_lru_stats().resident_slots == 1
                    # Force compaction -> entries dropped so stale pointers are not retained
                    compacted_f = compact!(st, tensor_slots(slots); force = true)
                    @test compacted_f === true
                    @test MPSKit._host_env_lru_stats().resident_slots == 0

                    # B5: zero-allocation fast path on warm LRU hit and on heap tensor (explicit mode
                    # avoids per-call ENV parsing, which B1 caches separately)
                    _touch_alloc(s, idx, t) = @allocated MPSKit._host_env_touch_slot!(s, idx, t; mode = :auto)
                    MPSKit._host_env_touch_slot!(slots, 1, slots[1]; mode = :auto)
                    _touch_alloc(slots, 1, slots[1]) # warmup
                    alloc_hit = _touch_alloc(slots, 1, slots[1])
                    @test alloc_hit == 0
                    t_heap = randn(Float64, ℂ^16 ← ℂ^16)
                    MPSKit._host_env_touch_slot!(slots, 2, t_heap; mode = :auto) # warmup
                    _touch_alloc(slots, 2, t_heap) # warmup
                    alloc_heap = _touch_alloc(slots, 2, t_heap)
                    @test alloc_heap == 0
                end
                MPSKit._host_env_lru_reset!()
            end
        end

        # B4: FiniteEnvironments reuses BufferAllocator shells across recalculations on DiskStorage
        mktempdir() do dir
            H = transverse_field_ising(; g = 1.5, L = 4)
            ψ = FiniteMPS(4, ℂ^2, ℂ^6)
            envs = environments(ψ, H, ψ; storage = DiskStorage(; dir, sizehint = 1 << 16))
            leftenv(envs, 4, ψ)
            rightenv(envs, 1, ψ)
            halves1 = envs.scratch.halves
            @test !isnothing(halves1)
            a1_l, a1_r = halves1
            # Mutate state reference to force recalculation
            ψ2 = copy(ψ)
            leftenv(envs, 4, ψ2)
            rightenv(envs, 1, ψ2)
            halves2 = envs.scratch.halves
            @test halves2 === halves1
            @test halves2[1] === a1_l
            @test halves2[2] === a1_r
        end
    end
end
