# Minimal zero-dependency JSON serializer & parser (supports objects, arrays,
# strings, numbers, booleans, null; handles scientific notation & escapes).

module ForkGateJSON

using Printf

export json_dumps, json_loads

function _json_escape(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\b'
            print(io, "\\b")
        elseif c == '\f'
            print(io, "\\f")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif UInt32(c) < 0x20
            @printf(io, "\\u%04x", UInt32(c))
        else
            print(io, c)
        end
    end
    return print(io, '"')
end

function _json_write(io::IO, x, indent::Int, level::Int)
    if x === nothing || x === missing
        print(io, "null")
    elseif x isa Bool
        print(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, x)
    elseif x isa AbstractFloat
        if isfinite(x)
            print(io, repr(Float64(x)))
        else
            print(io, "null")
        end
    elseif x isa AbstractString || x isa Symbol
        _json_escape(io, string(x))
    elseif x isa AbstractVector || x isa Tuple
        if isempty(x)
            print(io, "[]")
        else
            nl = indent > 0
            print(io, '[')
            for (i, v) in enumerate(x)
                i > 1 && print(io, ',')
                if nl
                    print(io, '\n', ' '^(indent * (level + 1)))
                end
                _json_write(io, v, indent, level + 1)
            end
            if nl
                print(io, '\n', ' '^(indent * level))
            end
            print(io, ']')
        end
    elseif x isa AbstractDict
        if isempty(x)
            print(io, "{}")
        else
            nl = indent > 0
            ks = sort!(collect(keys(x)); by = string)
            print(io, '{')
            for (i, k) in enumerate(ks)
                i > 1 && print(io, ',')
                if nl
                    print(io, '\n', ' '^(indent * (level + 1)))
                end
                _json_escape(io, string(k))
                print(io, nl ? ": " : ":")
                _json_write(io, x[k], indent, level + 1)
            end
            if nl
                print(io, '\n', ' '^(indent * level))
            end
            print(io, '}')
        end
    else
        error("Unsupported JSON value type: $(typeof(x))")
    end
    return nothing
end

function json_dumps(x; indent::Int = 2)::String
    io = IOBuffer()
    _json_write(io, x, indent, 0)
    indent > 0 && print(io, '\n')
    return String(take!(io))
end

mutable struct _JsonParser
    const bytes::Vector{UInt8}
    pos::Int
end

_jp_eof(p::_JsonParser) = p.pos > length(p.bytes)
_jp_peek(p::_JsonParser) = p.bytes[p.pos]
function _jp_skipws!(p::_JsonParser)
    while !_jp_eof(p)
        b = _jp_peek(p)
        (b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d) || break
        p.pos += 1
    end
    return nothing
end

function _jp_parse_string!(p::_JsonParser)::String
    _jp_peek(p) == UInt8('"') || error("Expected '\"' at byte $(p.pos)")
    p.pos += 1
    io = IOBuffer()
    while !_jp_eof(p)
        b = _jp_peek(p)
        p.pos += 1
        if b == UInt8('"')
            return String(take!(io))
        elseif b == UInt8('\\')
            _jp_eof(p) && error("Unterminated escape in JSON string")
            e = _jp_peek(p)
            p.pos += 1
            if e == UInt8('"') || e == UInt8('\\') || e == UInt8('/')
                write(io, e)
            elseif e == UInt8('b')
                write(io, 0x08)
            elseif e == UInt8('f')
                write(io, 0x0c)
            elseif e == UInt8('n')
                write(io, 0x0a)
            elseif e == UInt8('r')
                write(io, 0x0d)
            elseif e == UInt8('t')
                write(io, 0x09)
            elseif e == UInt8('u')
                p.pos + 3 <= length(p.bytes) || error("Truncated \\u escape")
                hex = String(p.bytes[p.pos:(p.pos + 3)])
                p.pos += 4
                print(io, Char(parse(UInt16, hex; base = 16)))
            else
                error("Invalid JSON escape: \\$(Char(e))")
            end
        else
            write(io, b)
        end
    end
    error("Unterminated JSON string")
end

function _jp_parse_number!(p::_JsonParser)
    start = p.pos
    is_float = false
    while !_jp_eof(p)
        b = _jp_peek(p)
        if b == UInt8('.') || b == UInt8('e') || b == UInt8('E')
            is_float = true
            p.pos += 1
        elseif (b >= UInt8('0') && b <= UInt8('9')) || b == UInt8('-') || b == UInt8('+')
            p.pos += 1
        else
            break
        end
    end
    s = String(p.bytes[start:(p.pos - 1)])
    return is_float ? parse(Float64, s) : parse(Int64, s)
end

function _jp_parse_value!(p::_JsonParser)
    _jp_skipws!(p)
    _jp_eof(p) && error("Unexpected EOF in JSON")
    b = _jp_peek(p)
    if b == UInt8('{')
        p.pos += 1
        d = Dict{String, Any}()
        _jp_skipws!(p)
        if _jp_peek(p) == UInt8('}')
            p.pos += 1
            return d
        end
        while true
            _jp_skipws!(p)
            k = _jp_parse_string!(p)
            _jp_skipws!(p)
            _jp_peek(p) == UInt8(':') || error("Expected ':' at byte $(p.pos)")
            p.pos += 1
            d[k] = _jp_parse_value!(p)
            _jp_skipws!(p)
            sep = _jp_peek(p)
            p.pos += 1
            sep == UInt8('}') && return d
            sep == UInt8(',') || error("Expected ',' or '}' at byte $(p.pos - 1)")
        end
    elseif b == UInt8('[')
        p.pos += 1
        arr = Any[]
        _jp_skipws!(p)
        if _jp_peek(p) == UInt8(']')
            p.pos += 1
            return arr
        end
        while true
            push!(arr, _jp_parse_value!(p))
            _jp_skipws!(p)
            sep = _jp_peek(p)
            p.pos += 1
            sep == UInt8(']') && return arr
            sep == UInt8(',') || error("Expected ',' or ']' at byte $(p.pos - 1)")
        end
    elseif b == UInt8('"')
        return _jp_parse_string!(p)
    elseif b == UInt8('t') && p.pos + 3 <= length(p.bytes) && String(p.bytes[p.pos:(p.pos + 3)]) == "true"
        p.pos += 4
        return true
    elseif b == UInt8('f') && p.pos + 4 <= length(p.bytes) && String(p.bytes[p.pos:(p.pos + 4)]) == "false"
        p.pos += 5
        return false
    elseif b == UInt8('n') && p.pos + 3 <= length(p.bytes) && String(p.bytes[p.pos:(p.pos + 3)]) == "null"
        p.pos += 4
        return nothing
    else
        return _jp_parse_number!(p)
    end
end

function json_loads(s::AbstractString)
    p = _JsonParser(Vector{UInt8}(codeunits(s)), 1)
    return _jp_parse_value!(p)
end

end # module
