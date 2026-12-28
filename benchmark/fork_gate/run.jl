#!/usr/bin/env julia
# Runner for the MPSKit fork-gate benchmark suite.
#
# Usage:
#   julia --project=<env> benchmark/fork_gate/run.jl --ref <sha> --out <json> \
#       [--mode cpu|gpu|all] [--cases c1,c2] [--repeats 3] [--warmup 1] [--merge <other.json>]

include(joinpath(@__DIR__, "suite.jl"))
using .ForkGateSuite
using Printf

function parse_cli(args::Vector{String})
    ref = "unknown"
    out = ""
    mode = "all"
    cases_str = ""
    repeats = 3
    warmup = 1
    merge_path = ""

    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--ref" && i < length(args)
            ref = args[i + 1]; i += 2
        elseif a == "--out" && i < length(args)
            out = args[i + 1]; i += 2
        elseif a == "--mode" && i < length(args)
            mode = lowercase(args[i + 1]); i += 2
        elseif a == "--cases" && i < length(args)
            cases_str = args[i + 1]; i += 2
        elseif a == "--repeats" && i < length(args)
            repeats = parse(Int, args[i + 1]); i += 2
        elseif a == "--warmup" && i < length(args)
            warmup = parse(Int, args[i + 1]); i += 2
        elseif a == "--merge" && i < length(args)
            merge_path = args[i + 1]; i += 2
        elseif a == "-h" || a == "--help"
            println("Usage: run.jl --ref <sha> --out <json> [--mode cpu|gpu|all] [--cases a,b] [--repeats N] [--warmup N] [--merge other.json]")
            exit(0)
        else
            error("Unknown or incomplete argument: $a")
        end
    end
    isempty(out) && error("Missing required --out <json>")
    mode in ("cpu", "gpu", "all") || error("Invalid --mode $mode (expected cpu|gpu|all)")
    return (; ref, out, mode, cases_str, repeats, warmup, merge_path)
end

function main(opts)
    selected = String[]
    if !isempty(opts.cases_str)
        append!(selected, filter(!isempty, strip.(split(opts.cases_str, ','))))
    else
        if opts.mode == "cpu" || opts.mode == "all"
            append!(selected, CASES_CPU)
        end
        if opts.mode == "gpu" || opts.mode == "all"
            if detect_gpu_available()
                append!(selected, CASES_GPU)
            elseif opts.mode == "gpu"
                error("GPU mode requested but CUDA is not functional on this host")
            else
                @info "Skipping GPU cases (CUDA not functional on $(gethostname()))"
            end
        end
    end

    results = Dict{String, Any}()
    if !isempty(opts.merge_path) && isfile(opts.merge_path)
        prev = json_loads(read(opts.merge_path, String))
        if haskey(prev, "cases") && prev["cases"] isa AbstractDict
            for (k, v) in prev["cases"]
                results[String(k)] = v
            end
        end
    end

    println("=== MPSKit fork_gate benchmark (ref=$(opts.ref), mode=$(opts.mode), repeats=$(opts.repeats), warmup=$(opts.warmup)) ===")
    println("Host: $(gethostname()) | Julia: $(VERSION) | Threads: $(Threads.nthreads()) | Cases: $(join(selected, ", "))")
    flush(stdout)

    for name in selected
        @printf("-> Running %-26s ... ", name)
        flush(stdout)
        res = run_case(name; warmup = opts.warmup, repeats = opts.repeats)
        results[name] = res
        mem_label = res["device"] == "gpu" ?
            @sprintf("VRAM=%.1f MiB", res["peak_vram_bytes"] / 1024^2) :
            @sprintf("RSS=%.1f MiB", res["peak_rss_bytes"] / 1024^2)
        @printf(
            "min=%.4fs  alloc=%.1f MiB  E=%.12f (0x%s)  %s\n",
            res["wall_s_min"], res["alloc_bytes_min"] / 1024^2,
            res["energy"], res["energy_hex"], mem_label,
        )
        flush(stdout)
    end

    payload = Dict{String, Any}(
        "schema" => "mpskit.fork_gate.v1",
        "meta" => env_metadata(; ref = opts.ref),
        "cases" => results,
    )
    mkpath(dirname(abspath(opts.out)))
    write(opts.out, json_dumps(payload; indent = 2))
    println("Wrote $(opts.out)")
    return nothing
end

const _OPTS = parse_cli(ARGS)
if _OPTS.mode != "cpu"
    try
        @eval import CUDA, Adapt
    catch
    end
end
Base.invokelatest(main, _OPTS)
