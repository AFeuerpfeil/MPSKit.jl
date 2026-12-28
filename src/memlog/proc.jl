# Linux `/proc` parsing and glibc `mallinfo2` inspection for `MPSKit.MemLog`.

# Read Linux VmRSS / VmHWM from /proc/self/status (bytes); falls back to Sys.maxrss().
function _read_proc_status_bytes()::Tuple{Int64, Int64}
    rss, hwm = if isfile("/proc/self/status")
        try
            open("/proc/self/status", "r") do io
                r = Int64(0)
                h = Int64(0)
                for line in eachline(io)
                    if startswith(line, "VmRSS:")
                        parts = split(line)
                        if length(parts) >= 2
                            v = tryparse(Int64, parts[2])
                            v !== nothing && (r = v * Int64(1024))
                        end
                    elseif startswith(line, "VmHWM:")
                        parts = split(line)
                        if length(parts) >= 2
                            v = tryparse(Int64, parts[2])
                            v !== nothing && (h = v * Int64(1024))
                        end
                    end
                    (r > 0 && h > 0) && break
                end
                return (r, h)
            end
        catch
            (Int64(0), Int64(0))
        end
    else
        (Int64(0), Int64(0))
    end
    if hwm == 0
        hwm = try
            Int64(Sys.maxrss())
        catch
            Int64(0)
        end
    end
    return rss, hwm
end

# Best-effort Linux anonymous vs file RSS from `/proc/self/smaps_rollup` and glibc `mallinfo2`
# (never uses slow `Base.summarysize`; < 0.2 ms, only called when MEMLOG is enabled).
const _MALLINFO2_SYM = Ref{Ptr{Cvoid}}(Ptr{Cvoid}(-1))

function _read_glibc_mallinfo2()
    @static if Sys.islinux()
        ptr = _MALLINFO2_SYM[]
        if ptr == Ptr{Cvoid}(-1)
            ptr = try
                h = Libdl.dlopen_e("libc.so.6")
                h == C_NULL ? C_NULL : Libdl.dlsym_e(h, :mallinfo2)
            catch
                C_NULL
            end
            _MALLINFO2_SYM[] = ptr
        end
        ptr == C_NULL && return (; allocated_bytes = Int64(0), free_arena_bytes = Int64(0), mmap_bytes = Int64(0))
        return try
            # glibc struct mallinfo2 has 10 Csize_t fields:
            # (arena, ordblks, smblks, hblks, hblkhd, usmblks, fsmblks, uordblks, fordblks, keepcost)
            mi = ccall(ptr, NTuple{10, Csize_t}, ())
            (; allocated_bytes = Int64(mi[8]), free_arena_bytes = Int64(mi[9]), mmap_bytes = Int64(mi[5]))
        catch
            (; allocated_bytes = Int64(0), free_arena_bytes = Int64(0), mmap_bytes = Int64(0))
        end
    else
        return (; allocated_bytes = Int64(0), free_arena_bytes = Int64(0), mmap_bytes = Int64(0))
    end
end

function _read_proc_smaps_anon_bytes()::Int64
    @static if Sys.islinux()
        isfile("/proc/self/smaps_rollup") || return Int64(0)
        return try
            open("/proc/self/smaps_rollup", "r") do io
                for line in eachline(io)
                    if startswith(line, "Anonymous:")
                        parts = split(line)
                        if length(parts) >= 2
                            v = tryparse(Int64, parts[2])
                            v !== nothing && return v * Int64(1024)
                        end
                    end
                end
                return Int64(0)
            end
        catch
            Int64(0)
        end
    else
        return Int64(0)
    end
end

function _mmap_registry_total_bytes()::Int64
    MPSKit._MMAP_REGISTRY_COUNT[] > 0 || return Int64(0)
    total = Int64(0)
    lock(MPSKit._MMAP_REGISTRY_LOCK)
    try
        for e in MPSKit._MMAP_REGISTRY_SORTED
            total += Int64(e.len)
        end
    finally
        unlock(MPSKit._MMAP_REGISTRY_LOCK)
    end
    return total
end
