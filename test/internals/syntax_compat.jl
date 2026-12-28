println("
----------------------------
|   Syntax compat tests    |
----------------------------
")

using Test
using MPSKit

const _ALL_UNDERSCORE_RE = r"^_+$"

_is_all_underscore(x) = x isa Symbol && occursin(_ALL_UNDERSCORE_RE, String(x))

function _arg_has_all_underscore(arg)
    _is_all_underscore(arg) && return true
    arg isa Expr || return false
    if arg.head === :(::)
        return length(arg.args) == 2 && _arg_has_all_underscore(arg.args[1])
    elseif arg.head === :(...)
        return length(arg.args) == 1 && _arg_has_all_underscore(arg.args[1])
    elseif arg.head === :tuple || arg.head === :parameters
        return any(_arg_has_all_underscore, arg.args)
    elseif arg.head === :kw
        return _arg_has_all_underscore(arg.args[1])
    end
    return false
end

function _expr_refs_all_underscore(ex)
    _is_all_underscore(ex) && return true
    ex isa Expr || return false
    ex.head in (:quote, :inert, :line, :meta) && return false
    if ex.head === :-> || ex.head === :(=) || ex.head === :kw
        return _expr_refs_all_underscore(ex.args[2])
    elseif ex.head === :generator || ex.head === :comprehension
        _expr_refs_all_underscore(ex.args[1]) && return true
        for it in @view ex.args[2:end]
            if it isa Expr && it.head === :(=)
                _expr_refs_all_underscore(it.args[2]) && return true
            elseif _expr_refs_all_underscore(it)
                return true
            end
        end
        return false
    elseif ex.head === :do
        return _expr_refs_all_underscore(ex.args[1]) || _expr_refs_all_underscore(ex.args[2])
    end
    return any(_expr_refs_all_underscore, ex.args)
end

function _unwrap_call_signature(sig)
    while sig isa Expr && (sig.head === :where || sig.head === :(::))
        sig = sig.args[1]
    end
    return (sig isa Expr && sig.head === :call) ? sig : nothing
end

function _check_signature!(violations::Vector{String}, file::AbstractString, line::Int, sig)
    call = _unwrap_call_signature(sig)
    call === nothing && return nothing
    params = nothing
    pos_start = 2
    if length(call.args) >= 2 && call.args[2] isa Expr && call.args[2].head === :parameters
        params = call.args[2]
        pos_start = 3
    end
    seen_underscore = false
    for a in @view call.args[pos_start:end]
        if a isa Expr && a.head === :kw
            if seen_underscore
                push!(
                    violations,
                    "$file:$line: all-underscore positional argument followed by defaulted argument: $a",
                )
            end
            if _expr_refs_all_underscore(a.args[2])
                push!(
                    violations,
                    "$file:$line: default argument value references all-underscore identifier: $a",
                )
            end
            if _arg_has_all_underscore(a.args[1])
                seen_underscore = true
            end
        else
            if _arg_has_all_underscore(a)
                seen_underscore = true
            end
        end
    end
    if params !== nothing
        for kw in params.args
            if kw isa Expr && kw.head === :kw && _expr_refs_all_underscore(kw.args[2])
                push!(
                    violations,
                    "$file:$line: keyword default value references all-underscore identifier: $kw",
                )
            end
        end
    end
    return nothing
end

function _scan_expr!(violations::Vector{String}, file::AbstractString, ex, line::Int)
    ex isa Expr || return line
    ex.head in (:quote, :inert) && return line
    if ex.head === :function && length(ex.args) == 2
        _check_signature!(violations, file, line, ex.args[1])
        return _scan_expr!(violations, file, ex.args[2], line)
    elseif ex.head === :(=) && length(ex.args) == 2
        _check_signature!(violations, file, line, ex.args[1])
        return _scan_expr!(violations, file, ex.args[2], line)
    end
    for a in ex.args
        if a isa LineNumberNode
            line = a.line
        elseif a isa Expr
            line = _scan_expr!(violations, file, a, line)
        end
    end
    return line
end

function _scan_source(text::AbstractString, file::AbstractString = "<string>")
    violations = String[]
    ast = Meta.parseall(text; filename = file)
    _scan_expr!(violations, file, ast, 1)
    return violations
end

@testset "Julia 1.12 underscore-argument compatibility" begin
    # Self-tests for the detector
    bad_cases = [
        "_release_host_tensor_pages!(_, ::Symbol = :off)::Int = 0",
        "f(_, x = 1) = x",
        "f(__, x = 1) = x",
        "f(_::Int, x = 1) = x",
        "f((a, _), x = 1) = a",
        "f(_ = 1, x = 2) = x",
        "f(x, y = _) = x",
        "f(x; y = _) = x",
        "@inline f(_, x = 1) = x",
        "function f(_, x = 1) where {T}\n    return x\nend",
    ]
    for code in bad_cases
        @test !isempty(_scan_source(code))
    end

    good_cases = [
        "_release_host_tensor_pages!(x, ::Symbol = :off)::Int = 0",
        "f(_) = 0",
        "f(_, _) = false",
        "f(x, _ = 1) = x",
        "f(_x, y = 1) = y",
        "f(x; y = (a, _) -> a) = x",
        "f(x; y = [a for (a, _) in ((1, 2),)]) = x",
    ]
    for code in good_cases
        @test isempty(_scan_source(code))
    end

    # Scan all package sources and extensions
    repo_root = something(pkgdir(MPSKit), normpath(joinpath(@__DIR__, "..", "..")))
    violations = String[]
    scanned = 0
    for sub in ("src", "ext")
        dir = joinpath(repo_root, sub)
        @test isdir(dir)
        isdir(dir) || continue
        for (root, _, files) in walkdir(dir)
            for f in files
                endswith(f, ".jl") || continue
                scanned += 1
                path = joinpath(root, f)
                rel = relpath(path, repo_root)
                append!(violations, _scan_source(read(path, String), rel))
            end
        end
    end
    @test scanned > 0
    @test isempty(violations)
    isempty(violations) || @error "Underscore-argument default violations found" violations
end
