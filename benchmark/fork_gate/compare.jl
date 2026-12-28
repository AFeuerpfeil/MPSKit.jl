#!/usr/bin/env julia
# Compare two fork-gate benchmark JSON files (or summarize one) as a Markdown table.
#
# Usage:
#   julia benchmark/fork_gate/compare.jl <baseline.json> <candidate.json> [--out <md>] [--threshold 2.0]
#   julia benchmark/fork_gate/compare.jl --summary <baseline.json> [--out <md>]
#   julia benchmark/fork_gate/compare.jl --merge <out.json> <in1.json> <in2.json> [...]

include(joinpath(@__DIR__, "json_io.jl"))
using .ForkGateJSON
using Printf

function pct_delta(base::Real, cand::Real)::Float64
    base == 0 && return cand == 0 ? 0.0 : Inf
    return 100.0 * (Float64(cand) - Float64(base)) / Float64(base)
end

function fmt_mib(bytes::Real)::String
    return @sprintf("%.1f MiB", Float64(bytes) / 1024^2)
end

function fmt_summary_md(doc::Dict{String, Any})::String
    io = IOBuffer()
    meta = get(doc, "meta", Dict{String, Any}())
    cases = get(doc, "cases", Dict{String, Any}())
    println(io, "# MPSKit fork_gate benchmark baseline (`", get(meta, "ref", "unknown"), "`)")
    println(io)
    println(io, "- Timestamp (UTC): `", get(meta, "timestamp_utc", ""), "`")
    println(io, "- Julia: `", get(meta, "julia_version", ""), "`")
    println(io)
    println(io, "| Case | Dev | Host | Threads | Min (s) | Median (s) | Alloc | Energy | Energy (hex) | Peak RSS | Peak VRAM |")
    println(io, "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for k in sort!(collect(keys(cases)))
        c = cases[k]
        @printf(
            io, "| `%s` | %s | `%s` | %d | %.4f | %.4f | %s | %.12f | `0x%s` | %s | %s |\n",
            k, c["device"], get(c, "host", ""), get(c, "threads", 0),
            c["wall_s_min"], c["wall_s_median"],
            fmt_mib(c["alloc_bytes_min"]),
            c["energy"], c["energy_hex"],
            fmt_mib(c["peak_rss_bytes"]),
            c["device"] == "gpu" ? fmt_mib(c["peak_vram_bytes"]) : "—",
        )
    end
    return String(take!(io))
end

function fmt_compare_md(base::Dict{String, Any}, cand::Dict{String, Any}; threshold::Float64 = 2.0)::Tuple{String, Bool}
    io = IOBuffer()
    bm = get(base, "meta", Dict{String, Any}())
    cm = get(cand, "meta", Dict{String, Any}())
    bc = get(base, "cases", Dict{String, Any}())
    cc = get(cand, "cases", Dict{String, Any}())
    all_keys = sort!(collect(union(keys(bc), keys(cc))))

    println(io, "# MPSKit fork_gate comparison: `", get(bm, "ref", "base"), "` vs `", get(cm, "ref", "cand"), "`")
    println(io)
    println(io, "- Regression gate threshold: `+", @sprintf("%.1f", threshold), "%` on wall time and allocations")
    println(io)
    println(io, "| Case | Dev | Base (s) | Cand (s) | Δtime | Base Alloc | Cand Alloc | Δalloc | ΔE | Bit-exact? | Peak Mem (B → C) | Status |")
    println(io, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- |")

    any_regress = false
    for k in all_keys
        if !haskey(bc, k) || !haskey(cc, k)
            side = haskey(bc, k) ? "only in base" : "only in cand"
            println(io, "| `", k, "` | — | — | — | — | — | — | — | — | — | — | ", side, " |")
            continue
        end
        b = bc[k]
        c = cc[k]
        dt = pct_delta(b["wall_s_min"], c["wall_s_min"])
        da = pct_delta(b["alloc_bytes_min"], c["alloc_bytes_min"])
        de = Float64(c["energy"]) - Float64(b["energy"])
        hex_ok = string(b["energy_hex"]) == string(c["energy_hex"])
        extra_ok = get(b, "extra_energies_hex", Any[]) == get(c, "extra_energies_hex", Any[])
        bit_exact = hex_ok && extra_ok
        mem_key = b["device"] == "gpu" ? "peak_vram_bytes" : "peak_rss_bytes"
        mem_tag = b["device"] == "gpu" ? "VRAM" : "RSS"
        flags = String[]
        if dt > threshold
            push!(flags, "TIME_REGRESS")
            any_regress = true
        end
        if da > threshold
            push!(flags, "ALLOC_REGRESS")
            any_regress = true
        end
        if b["device"] == "cpu" && !bit_exact
            push!(flags, "CPU_BIT_DIFF")
            any_regress = true
        end
        status = isempty(flags) ? "PASS" : join(flags, ",")
        @printf(
            io, "| `%s` | %s | %.4f | %.4f | %+.2f%% | %s | %s | %+.2f%% | %.3e | %s | %s: %s → %s | %s |\n",
            k, b["device"],
            b["wall_s_min"], c["wall_s_min"], dt,
            fmt_mib(b["alloc_bytes_min"]), fmt_mib(c["alloc_bytes_min"]), da,
            de, bit_exact ? "YES" : "NO",
            mem_tag, fmt_mib(b[mem_key]), fmt_mib(c[mem_key]),
            status,
        )
    end
    return String(take!(io)), any_regress
end

function main()
    args = copy(ARGS)
    out = ""
    threshold = 2.0
    fail_on_regress = false

    # Extract flags
    pos = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--out" && i < length(args)
            out = args[i + 1]; i += 2
        elseif a == "--threshold" && i < length(args)
            threshold = parse(Float64, args[i + 1]); i += 2
        elseif a == "--fail-on-regression"
            fail_on_regress = true; i += 1
        elseif a == "--summary"
            push!(pos, a); i += 1
        elseif a == "--merge"
            push!(pos, a); i += 1
        else
            push!(pos, a); i += 1
        end
    end

    if length(pos) >= 2 && pos[1] == "--summary"
        doc = json_loads(read(pos[2], String))
        md = fmt_summary_md(doc)
        if isempty(out)
            print(md)
        else
            mkpath(dirname(abspath(out)))
            write(out, md)
            println("Wrote $out")
        end
    elseif length(pos) >= 3 && pos[1] == "--merge"
        target = pos[2]
        inputs = pos[3:end]
        merged_cases = Dict{String, Any}()
        merged_meta = Dict{String, Any}()
        for p in inputs
            d = json_loads(read(p, String))
            if isempty(merged_meta) && haskey(d, "meta")
                merged_meta = d["meta"]
            end
            for (k, v) in get(d, "cases", Dict{String, Any}())
                merged_cases[String(k)] = v
            end
        end
        payload = Dict{String, Any}(
            "schema" => "mpskit.fork_gate.v1",
            "meta" => merged_meta,
            "cases" => merged_cases,
        )
        mkpath(dirname(abspath(target)))
        write(target, json_dumps(payload; indent = 2))
        println("Merged $(length(inputs)) files -> $target ($(length(merged_cases)) cases)")
    elseif length(pos) == 2
        base = json_loads(read(pos[1], String))
        cand = json_loads(read(pos[2], String))
        md, any_regress = fmt_compare_md(base, cand; threshold)
        if isempty(out)
            print(md)
        else
            mkpath(dirname(abspath(out)))
            write(out, md)
            println("Wrote $out")
        end
        (fail_on_regress && any_regress) && exit(1)
    else
        error("Usage:\n  compare.jl <base.json> <cand.json> [--out md] [--threshold 2.0]\n  compare.jl --summary <file.json> [--out md]\n  compare.jl --merge <out.json> <in1.json> <in2.json> ...")
    end
    return nothing
end

main()
