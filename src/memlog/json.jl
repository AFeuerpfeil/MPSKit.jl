# Minimal zero-dependency JSON-lines writer for `MPSKit.MemLog`.

function _json_escape(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif UInt32(c) < 0x20
            print(io, "\\u", lpad(string(UInt32(c); base = 16), 4, '0'))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return nothing
end

function _json_write_val(io::IO, v)
    if v === nothing || v === missing
        print(io, "null")
    elseif v isa Bool
        print(io, v ? "true" : "false")
    elseif v isa Integer
        print(io, v)
    elseif v isa AbstractFloat
        if isfinite(v)
            print(io, v)
        else
            print(io, "null")
        end
    elseif v isa Symbol
        _json_escape(io, String(v))
    elseif v isa AbstractString
        _json_escape(io, v)
    else
        _json_escape(io, string(v))
    end
    return nothing
end

function _append_memlog_json(path::AbstractString, pairs)
    buf = IOBuffer()
    print(buf, '{')
    first_item = true
    for (k, v) in pairs
        first_item || print(buf, ',')
        first_item = false
        _json_escape(buf, String(k))
        print(buf, ':')
        _json_write_val(buf, v)
    end
    print(buf, "}\n")
    line = String(take!(buf))
    @lock _MEMLOG_LOCK begin
        dir = dirname(path)
        if !isempty(dir) && !isdir(dir)
            mkpath(dir)
        end
        open(path, "a") do io
            write(io, line)
            flush(io)
        end
    end
    return nothing
end
