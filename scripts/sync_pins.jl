#!/usr/bin/env julia
"""
    scripts/sync_pins.jl --check | --apply | --strip [options] [Project.toml ...]

Single-source-of-truth manager for fork `[sources]` pins defined in `pins.toml`
at the MPSKit repository root. Pure Julia using only the `TOML` stdlib.

Modes:
  --check   Verify that every target Project.toml's `[sources]` entries for pinned
            packages match `pins.toml` (exits 0 on match, 1 on drift).
  --apply   Rewrite `[sources]` entries for pinned packages in each target
            Project.toml to match `pins.toml` (preserves unrelated local `{path = ...}`
            entries and all other sections/formatting).
  --strip   Emit an upstream-clean copy of a Project.toml with `[sources]` removed
            and fork-only `[compat]` lower bounds relaxed to General-registry-available
            versions (pass `--no-relax-compat` to keep `[compat]` untouched) to stdout
            (or to `--out=PATH` / `-o PATH`).

Options:
  --pins=PATH        Path to `pins.toml` (default: `<repo_root>/pins.toml`).
  --out=PATH         Output path for `--strip` (default: stdout).
  --no-relax-compat  Keep `[compat]` entries unchanged during `--strip`.
  --help, -h         Print this usage message.

Default targets (when no Project.toml paths are given):
  - `--check` / `--apply`: `<repo_root>/Project.toml`, `<repo_root>/test/Project.toml`
  - `--strip`:             `<repo_root>/Project.toml`
"""

using TOML

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_PINS_PATH = joinpath(REPO_ROOT, "pins.toml")

function load_pins(pins_path::AbstractString)
    isfile(pins_path) || error("pins.toml not found: $pins_path")
    raw = TOML.parsefile(pins_path)
    tbl = haskey(raw, "pins") ? raw["pins"] : raw
    pins = Dict{String, NamedTuple{(:url, :rev), Tuple{String, String}}}()
    for (pkg, entry) in tbl
        entry isa AbstractDict || error("Invalid pin entry for $pkg in $pins_path")
        url = get(entry, "url", nothing)
        rev = get(entry, "rev", nothing)
        (url isa AbstractString && rev isa AbstractString) ||
            error("Pin entry for $pkg must specify string `url` and `rev`")
        pins[String(pkg)] = (url = String(url), rev = String(rev))
    end
    return pins
end

function format_source_line(pkg::AbstractString, entry::AbstractDict)
    parts = String[]
    for key in ("url", "rev", "path", "subdir")
        if haskey(entry, key)
            push!(parts, "$key = $(repr(String(entry[key])))")
        end
    end
    for key in sort!(collect(keys(entry)))
        key in ("url", "rev", "path", "subdir") && continue
        val = entry[key]
        push!(parts, "$key = $(val isa AbstractString ? repr(String(val)) : string(val))")
    end
    return "$pkg = {$(join(parts, ", "))}"
end

"""
    split_sources_section(text) -> (before, section_found, after)

Locate the `[sources]` table header and the start of the next `[section]` header
(or EOF) so we can rewrite or strip `[sources]` without disturbing the rest of
the Project.toml file.
"""
function split_sources_section(text::AbstractString)
    lines = split(text, '\n'; keepempty = true)
    src_idx = nothing
    for (i, line) in pairs(lines)
        if strip(line) == "[sources]"
            src_idx = i
            break
        end
    end
    src_idx === nothing && return (text, false, "")

    end_idx = length(lines) + 1
    for i in (src_idx + 1):length(lines)
        s = strip(lines[i])
        if startswith(s, "[") && endswith(s, "]")
            end_idx = i
            break
        end
    end

    before_lines = lines[1:(src_idx - 1)]
    after_lines = end_idx <= length(lines) ? lines[end_idx:end] : String[]
    return (join(before_lines, '\n'), true, join(after_lines, '\n'))
end

function strip_sources_text(text::AbstractString)
    before, found, after = split_sources_section(text)
    found || return String(text)
    b = rstrip(before, '\n')
    a = lstrip(after, '\n')
    if isempty(a)
        return isempty(b) ? "" : b * "\n"
    elseif isempty(b)
        return a
    else
        return b * "\n\n" * a
    end
end

# General-registry-available [compat] baselines for upstream-clean `--strip` output.
# Fork `[sources]` pin newer unreleased commits (e.g. KrylovKit 0.10.7 ahead of General <= 0.10.4).
# Match upstream MPSKit.jl's registered lower bounds so `--strip` stays resolvable against General.
const UPSTREAM_COMPAT_RELAX = Dict{String, String}(
    "KrylovKit" => "0.10",
    "BlockTensorKit" => "0.3.19",
    "TensorKit" => "0.17.1",
)

function relax_compat_text(text::AbstractString, compat_overrides::AbstractDict = UPSTREAM_COMPAT_RELAX)
    lines = split(text, '\n'; keepempty = true)
    compat_idx = findfirst(l -> strip(l) == "[compat]", lines)
    compat_idx === nothing && return String(text)
    end_idx = length(lines) + 1
    for i in (compat_idx + 1):length(lines)
        s = strip(lines[i])
        if startswith(s, "[") && endswith(s, "]")
            end_idx = i
            break
        end
    end
    for i in (compat_idx + 1):(end_idx - 1)
        m = match(r"^([A-Za-z0-9_]+)\s*=\s*\"([^\"]*)\"", lines[i])
        m === nothing && continue
        pkg = String(m.captures[1])
        haskey(compat_overrides, pkg) || continue
        lines[i] = "$(pkg) = $(repr(String(compat_overrides[pkg])))"
    end
    return join(lines, '\n')
end

"""
    expected_sources_for_project(parsed, pins) -> Dict{String, Dict{String, Any}}

Compute the expected `[sources]` table for `parsed` Project.toml:
- Keeps any existing `[sources]` entries that use `path` (local package overrides)
  or packages not present in `pins`.
- For every package present in `pins` that is in `[deps]`, `[weakdeps]`, `[extras]`,
  or already listed in `[sources]` (without `path`), sets `{url, rev}` from `pins`.
"""
function expected_sources_for_project(parsed::AbstractDict, pins::AbstractDict)
    existing = haskey(parsed, "sources") ? parsed["sources"] : Dict{String, Any}()
    known_pkgs = Set{String}()
    for sec in ("deps", "weakdeps", "extras")
        if haskey(parsed, sec) && parsed[sec] isa AbstractDict
            union!(known_pkgs, keys(parsed[sec]))
        end
    end
    pkg_name = get(parsed, "name", nothing)

    expected = Dict{String, Dict{String, Any}}()
    for (k, v) in existing
        v isa AbstractDict || continue
        expected[String(k)] = Dict{String, Any}(String(kk) => vv for (kk, vv) in v)
    end

    for (pkg, pin) in pins
        pkg == pkg_name && continue
        has_local_path = haskey(expected, pkg) && haskey(expected[pkg], "path")
        has_local_path && continue
        if (pkg in known_pkgs) || haskey(expected, pkg)
            expected[pkg] = Dict{String, Any}("url" => pin.url, "rev" => pin.rev)
        end
    end
    return expected
end

function render_sources_block(sources::AbstractDict)
    isempty(sources) && return ""
    # Keep pinned remote entries sorted first, then local path entries sorted.
    remote_keys = sort!([k for (k, v) in sources if !haskey(v, "path")])
    local_keys = sort!([k for (k, v) in sources if haskey(v, "path")])
    ordered = vcat(remote_keys, local_keys)
    lines = String["[sources]"]
    for k in ordered
        push!(lines, format_source_line(k, sources[k]))
    end
    return join(lines, '\n')
end

function apply_pins_to_file(path::AbstractString, pins::AbstractDict)
    text = read(path, String)
    parsed = TOML.parse(text)
    expected = expected_sources_for_project(parsed, pins)
    block = render_sources_block(expected)

    before, found, after = split_sources_section(text)
    if found
        b = rstrip(before, '\n')
        a = lstrip(after, '\n')
        new_text = if isempty(block)
            strip_sources_text(text)
        elseif isempty(a)
            (isempty(b) ? "" : b * "\n\n") * block * "\n"
        else
            (isempty(b) ? "" : b * "\n\n") * block * "\n\n" * a
        end
    else
        isempty(block) && return false
        # Insert before [compat] if present, otherwise append at end.
        lines = split(text, '\n'; keepempty = true)
        compat_idx = findfirst(l -> strip(l) == "[compat]", lines)
        if compat_idx === nothing
            new_text = rstrip(text, '\n') * "\n\n" * block * "\n"
        else
            b = rstrip(join(lines[1:(compat_idx - 1)], '\n'), '\n')
            a = lstrip(join(lines[compat_idx:end], '\n'), '\n')
            new_text = b * "\n\n" * block * "\n\n" * a
        end
    end

    if new_text != text
        write(path, new_text)
        return true
    end
    return false
end

function check_file(path::AbstractString, pins::AbstractDict)
    isfile(path) || return ["$path: file not found"]
    parsed = TOML.parsefile(path)
    actual = haskey(parsed, "sources") ? parsed["sources"] : Dict{String, Any}()
    expected = expected_sources_for_project(parsed, pins)
    diffs = String[]

    for pkg in sort!(collect(union(keys(actual), keys(expected))))
        a = get(actual, pkg, nothing)
        e = get(expected, pkg, nothing)
        if a === nothing
            push!(diffs, "$path: missing [sources] entry for $pkg (expected url=$(e["url"]), rev=$(e["rev"]))")
        elseif e === nothing
            push!(diffs, "$path: unexpected [sources] entry for $pkg")
        elseif haskey(e, "path")
            continue
        else
            a_url = get(a, "url", nothing)
            a_rev = get(a, "rev", nothing)
            if a_url != e["url"] || a_rev != e["rev"]
                push!(
                    diffs,
                    "$path: $pkg mismatch: actual=(url=$a_url, rev=$a_rev) vs pins.toml=(url=$(e["url"]), rev=$(e["rev"]))",
                )
            end
        end
    end
    return diffs
end

function parse_cli(args::Vector{String})
    mode = nothing
    pins_path = DEFAULT_PINS_PATH
    out_path = nothing
    relax_compat = true
    targets = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--check", "--apply", "--strip")
            mode === nothing || error("Specify only one of --check, --apply, --strip")
            mode = Symbol(a[3:end])
        elseif a in ("--help", "-h")
            println(@doc(@__MODULE__))
            return (mode = :help, pins_path = pins_path, out_path = out_path, relax_compat = relax_compat, targets = targets)
        elseif a == "--no-relax-compat"
            relax_compat = false
        elseif startswith(a, "--pins=")
            pins_path = split(a, '='; limit = 2)[2]
        elseif a == "--pins"
            i += 1
            i <= length(args) || error("--pins requires a path")
            pins_path = args[i]
        elseif startswith(a, "--out=")
            out_path = split(a, '='; limit = 2)[2]
        elseif a in ("--out", "-o")
            i += 1
            i <= length(args) || error("$a requires a path")
            out_path = args[i]
        elseif startswith(a, "-")
            error("Unknown option: $a")
        else
            push!(targets, a)
        end
        i += 1
    end
    mode === nothing && error("Must specify one of --check, --apply, or --strip")
    if isempty(targets)
        if mode === :strip
            targets = [joinpath(REPO_ROOT, "Project.toml")]
        else
            targets = [
                joinpath(REPO_ROOT, "Project.toml"),
                joinpath(REPO_ROOT, "test", "Project.toml"),
            ]
        end
    end
    return (mode = mode, pins_path = pins_path, out_path = out_path, relax_compat = relax_compat, targets = targets)
end

function main(args::Vector{String} = ARGS)
    opts = parse_cli(args)
    opts.mode === :help && return 0

    if opts.mode === :strip
        length(opts.targets) == 1 || error("--strip accepts a single Project.toml path")
        stripped = strip_sources_text(read(opts.targets[1], String))
        if opts.relax_compat
            stripped = relax_compat_text(stripped)
        end
        if opts.out_path === nothing
            print(stdout, stripped)
        else
            write(opts.out_path, stripped)
        end
        return 0
    end

    pins = load_pins(opts.pins_path)
    if opts.mode === :check
        all_diffs = String[]
        for path in opts.targets
            append!(all_diffs, check_file(path, pins))
        end
        if isempty(all_diffs)
            println("sync_pins: OK ($(length(opts.targets)) file(s) match $(opts.pins_path))")
            return 0
        else
            for d in all_diffs
                println(stderr, "ERROR: ", d)
            end
            return 1
        end
    elseif opts.mode === :apply
        changed = 0
        for path in opts.targets
            if apply_pins_to_file(path, pins)
                println("sync_pins: updated $path")
                changed += 1
            else
                println("sync_pins: unchanged $path")
            end
        end
        return 0
    end
    return 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
