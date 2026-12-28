# Self-contained deterministic benchmark suite for the MPSKit fork gate.
# No extra unregistered dependencies: uses only MPSKit, TensorKit, and Julia stdlibs
# (plus optional CUDA/Adapt when running the GPU case).

module ForkGateSuite

using LinearAlgebra
using Printf
using Random
using Dates
using TensorKit
using MPSKit
using MPSKit: MemoryStorage

export CASES_CPU, CASES_GPU, run_case, make_xxz_hamiltonian_inf, make_xxz_hamiltonian_fin,
    make_u1_init_inf, make_u1_init_fin, read_peak_rss_bytes, json_dumps, json_loads,
    energy_hex, detect_gpu_available, env_metadata

const CASES_CPU = ("cpu_vumps_xxz_u1", "cpu_dmrg2_xxz_u1", "cpu_qp_xxz_u1", "cpu_tdvp_xxz_u1")
const CASES_GPU = ("gpu_vumps_xxz_u1_f32",)

include(joinpath(@__DIR__, "json_io.jl"))
using .ForkGateJSON: json_dumps, json_loads

# ---------------------------------------------------------------------------
# System & numeric helpers
# ---------------------------------------------------------------------------

energy_hex(e::Real)::String = string(reinterpret(UInt64, Float64(e)); base = 16, pad = 16)

function read_peak_rss_bytes()::Int64
    if Sys.islinux() && isfile("/proc/self/status")
        for line in eachline("/proc/self/status")
            if startswith(line, "VmHWM:")
                m = match(r"(\d+)", line)
                isnothing(m) || return parse(Int64, m.captures[1]) * Int64(1024)
            end
        end
    end
    return Int64(Sys.maxrss())
end

function env_metadata(; ref::String = "unknown")::Dict{String, Any}
    return Dict{String, Any}(
        "ref" => ref,
        "timestamp_utc" => string(Dates.now(Dates.UTC)),
        "host" => gethostname(),
        "julia_version" => string(VERSION),
        "threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "mpskit_version" => string(pkgversion(MPSKit)),
    )
end

# ---------------------------------------------------------------------------
# Deterministic U(1)-symmetric spin-1/2 XXZ model builders (zero extra deps)
# ---------------------------------------------------------------------------

function _xxz_two_site_op(::Type{T}; Δ::Real = 1.0) where {T <: Number}
    P = U1Space(1 // 2 => 1, -1 // 2 => 1)
    h_arr = zeros(T, 2, 2, 2, 2)
    h_arr[1, 1, 1, 1] = T(0.25 * Δ)
    h_arr[2, 2, 2, 2] = T(0.25 * Δ)
    h_arr[1, 2, 1, 2] = T(-0.25 * Δ)
    h_arr[2, 1, 2, 1] = T(-0.25 * Δ)
    h_arr[1, 2, 2, 1] = T(0.5)
    h_arr[2, 1, 1, 2] = T(0.5)
    return TensorMap(h_arr, P ⊗ P ← P ⊗ P), P
end

function make_xxz_hamiltonian_inf(::Type{T}; W::Int = 2, Δ::Real = 1.0) where {T <: Number}
    h2, P = _xxz_two_site_op(T; Δ)
    lat = PeriodicArray(fill(P, W))
    return InfiniteMPOHamiltonian(lat, (i, i + 1) => h2 for i in 1:W), P
end

function make_xxz_hamiltonian_fin(::Type{T}, L::Int; Δ::Real = 1.0) where {T <: Number}
    h2, P = _xxz_two_site_op(T; Δ)
    lat = fill(P, L)
    return FiniteMPOHamiltonian(lat, (i, i + 1) => h2 for i in 1:(L - 1)), P
end

function _u1_bond_spaces(P, W::Int, d_scale::Int)
    V = Vector{typeof(P)}(undef, W)
    d_outer = max(1, d_scale ÷ 2)
    for i in 1:W
        if isodd(i)
            V[i] = U1Space(
                -2 => d_outer, -1 => d_scale, 0 => d_scale, 1 => d_scale, 2 => d_outer,
            )
        else
            V[i] = U1Space(
                -3 // 2 => d_outer, -1 // 2 => d_scale, 1 // 2 => d_scale, 3 // 2 => d_outer,
            )
        end
    end
    return V
end

function make_u1_init_inf(::Type{T}, P, W::Int, d_scale::Int; seed::Int = 42) where {T <: Number}
    Random.seed!(seed)
    V = _u1_bond_spaces(P, W, d_scale)
    return InfiniteMPS(randn, T, fill(P, W), V)
end

function make_u1_init_fin(::Type{T}, P, L::Int, d_scale::Int; seed::Int = 42) where {T <: Number}
    Random.seed!(seed)
    # Build an interior virtual space capped so that site-1 and site-L map to trivial charge 0.
    d_outer = max(1, d_scale ÷ 2)
    V_even = U1Space(-1 => d_outer, 0 => d_scale, 1 => d_outer)
    V_odd = U1Space(-1 // 2 => d_scale, 1 // 2 => d_scale)
    V_int = [isodd(i) ? V_odd : V_even for i in 1:(L - 1)]
    return FiniteMPS(randn, T, fill(P, L), V_int)
end

# ---------------------------------------------------------------------------
# Case definitions
# ---------------------------------------------------------------------------

function _prepare_cpu_vumps()
    H, P = make_xxz_hamiltonian_inf(ComplexF64; W = 2, Δ = 1.0)
    # χ = 4*(16) + 2*(8) = 80 on odd bonds, 2*(16) + 2*(8) = 48 on even bonds (d_scale=16 => max χ=80).
    # d_scale=20 => odd χ=100, even χ=60; right inside 64..128!
    ψ0 = make_u1_init_inf(ComplexF64, P, 2, 20; seed = 42)
    envs0 = environments(ψ0, H, ψ0; storage = MemoryStorage())
    alg = VUMPS(; tol = 1.0e-14, maxiter = 10, miniter = 10, verbosity = 0, stagnation = false)
    # Unconverged fixed-iteration case (stops at iter=10, galerkin ≈ 3.5e-4): its energy
    # depends on the subproblem tolerance schedule while g >= 1e-2 (e.g. ΔE ≈ 4.7e-12 vs
    # legacy floor scheduling), so allow energy_rtol = 1e-10 instead of 100·eps(T).
    return (; H, ψ0, envs0, alg, params = Dict{String, Any}("W" => 2, "Δ" => 1.0, "d_scale" => 20, "max_chi" => maximum(dim, left_virtualspace(ψ0)), "iters" => 10, "T" => "ComplexF64", "energy_rtol" => 1.0e-10))
end

function _exec_cpu_vumps(ctx)
    ψ, envs, info = find_groundstate(copy(ctx.ψ0), ctx.H, ctx.alg, deepcopy(ctx.envs0))
    e = real(sum(expectation_value(ψ, ctx.H, envs)) / length(ψ))
    return Float64(e), Float64[], Dict{String, Any}("numiter" => info.numiter, "galerkin" => Float64(info.galerkin))
end

function _prepare_cpu_dmrg2()
    L = 40
    H, P = make_xxz_hamiltonian_fin(ComplexF64, L; Δ = 1.0)
    ψ0 = make_u1_init_fin(ComplexF64, P, L, 8; seed = 43)
    envs0 = environments(ψ0, H, ψ0; storage = MemoryStorage())
    alg = DMRG2(; tol = 1.0e-14, maxiter = 3, miniter = 3, verbosity = 0, trunc = truncrank(32))
    return (; H, ψ0, envs0, alg, params = Dict{String, Any}("L" => L, "Δ" => 1.0, "max_chi" => 32, "sweeps" => 3, "T" => "ComplexF64"))
end

function _exec_cpu_dmrg2(ctx)
    ψ, envs, info = find_groundstate(copy(ctx.ψ0), ctx.H, ctx.alg, deepcopy(ctx.envs0))
    e = real(expectation_value(ψ, ctx.H, envs))
    return Float64(e), Float64[], Dict{String, Any}("numiter" => info.numiter)
end

function _prepare_cpu_qp()
    H, P = make_xxz_hamiltonian_inf(ComplexF64; W = 2, Δ = 1.0)
    ψ_init = make_u1_init_inf(ComplexF64, P, 2, 8; seed = 44)
    # Fixed small ground-state solve once outside timing so QP runs on a clean physical state.
    ψ, envs, _ = find_groundstate(
        ψ_init, H,
        VUMPS(; tol = 1.0e-9, maxiter = 80, verbosity = 0, stagnation = false),
    )
    momenta = [0.0, Float64(π / 4), Float64(π / 2)]
    alg = QuasiparticleAnsatz(; tol = 1.0e-8, krylovdim = 20, maxiter = 50, verbosity = 0)
    return (; H, ψ, envs, momenta, alg, params = Dict{String, Any}("W" => 2, "Δ" => 1.0, "d_scale" => 8, "max_chi" => maximum(dim, left_virtualspace(ψ)), "momenta" => momenta, "T" => "ComplexF64", "vumps_tol" => 1.0e-9, "qp_tol" => 1.0e-8, "energy_rtol" => 1.0e-8))
end

function _exec_cpu_qp(ctx)
    Random.seed!(1234)
    Es, _ = excitations(ctx.H, ctx.alg, ctx.momenta, ctx.ψ, ctx.envs; num = 1, verbosity = 0, sector = U1Irrep(0))
    es_vec = [Float64(real(Es[i, 1])) for i in 1:length(ctx.momenta)]
    return sum(es_vec), es_vec, Dict{String, Any}("n_momenta" => length(ctx.momenta))
end

function _prepare_cpu_tdvp()
    L = 20
    H, P = make_xxz_hamiltonian_fin(ComplexF64, L; Δ = 1.0)
    ψ_init = make_u1_init_fin(ComplexF64, P, L, 8; seed = 45)
    ψ0, envs0, _ = find_groundstate(ψ_init, H, DMRG(; tol = 1.0e-14, maxiter = 2, miniter = 2, verbosity = 0))
    dt = 0.05
    nsteps = 4
    alg = TDVP()
    return (; H, ψ0, envs0, dt, nsteps, alg, params = Dict{String, Any}("L" => L, "Δ" => 1.0, "max_chi" => maximum(dim, left_virtualspace(ψ0)), "dt" => dt, "nsteps" => nsteps, "T" => "ComplexF64"))
end

function _exec_cpu_tdvp(ctx)
    t_span = range(0.0; step = ctx.dt, length = ctx.nsteps + 1)
    ψ, envs, info = time_evolve(copy(ctx.ψ0), ctx.H, t_span, ctx.alg, deepcopy(ctx.envs0))
    e = real(expectation_value(ψ, ctx.H, envs))
    return Float64(e), Float64[], Dict{String, Any}("nsteps" => info.numiter)
end

# ---------------------------------------------------------------------------
# GPU helper (loaded by run.jl at top level before invoking main so Julia
# 1.12+/1.13 world ages include CUDA/Adapt cleanly with zero warnings).
# ---------------------------------------------------------------------------

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")
const _ADAPT_PKGID = Base.PkgId(Base.UUID("79e6a3ab-5dfb-504d-930d-738a2a938a0e"), "Adapt")

function _load_cuda_modules()
    cuda_mod = get(Base.loaded_modules, _CUDA_PKGID, nothing)
    adapt_mod = get(Base.loaded_modules, _ADAPT_PKGID, nothing)
    if isnothing(cuda_mod)
        cuda_mod = Base.require(_CUDA_PKGID)
    end
    if isnothing(adapt_mod)
        adapt_mod = Base.require(_ADAPT_PKGID)
    end
    return cuda_mod, adapt_mod
end

function detect_gpu_available()::Bool
    try
        CUDA_mod, _ = _load_cuda_modules()
        return Base.invokelatest(CUDA_mod.functional)
    catch
        return false
    end
end

function _gpu_pool_attr(CUDA_mod, names::Tuple)
    mods = (CUDA_mod, isdefined(CUDA_mod, :CUDACore) ? getfield(CUDA_mod, :CUDACore) : CUDA_mod)
    for m in mods, nm in names
        isdefined(m, nm) && return getfield(m, nm)
    end
    return nothing
end

function _gpu_reset_hw!(CUDA_mod, attr_high)
    CUDA_mod.synchronize()
    pool = CUDA_mod.memory_pool(CUDA_mod.device())
    isnothing(attr_high) || CUDA_mod.attribute!(pool, attr_high, UInt64(0))
    return nothing
end

function _gpu_read_hw(CUDA_mod, attr_high)::Int64
    CUDA_mod.synchronize()
    pool = CUDA_mod.memory_pool(CUDA_mod.device())
    isnothing(attr_high) && return Int64(coalesce(CUDA_mod.used_memory(), 0))
    return Int64(CUDA_mod.attribute(UInt64, pool, attr_high))
end

function _prepare_gpu_vumps_f32()
    CUDA_mod, Adapt_mod = _load_cuda_modules()
    CUDA_mod.functional() || error("CUDA is not functional on this host")
    CUDA_mod.allowscalar(false)
    attr_high = _gpu_pool_attr(CUDA_mod, (:MEMPOOL_ATTR_USED_MEM_HIGH, :CU_MEMPOOL_ATTR_USED_MEM_HIGH))
    # Touch pool so attributes are initialized.
    tmp = CUDA_mod.zeros(Float32, 16)
    CUDA_mod.unsafe_free!(tmp)
    CUDA_mod.synchronize()

    H_cpu, P = make_xxz_hamiltonian_inf(ComplexF32; W = 2, Δ = 1.0f0)
    # d_scale = 20 => odd bond χ = 100, even bond χ = 60.
    ψ_cpu = make_u1_init_inf(ComplexF32, P, 2, 20; seed = 42)
    CuArr = CUDA_mod.CuArray{ComplexF32}
    H = Adapt_mod.adapt(CuArr, H_cpu)
    ψ0 = Adapt_mod.adapt(CuArr, ψ_cpu)
    envs0 = environments(ψ0, H, ψ0; storage = MemoryStorage())
    alg = VUMPS(; tol = 1.0f-12, maxiter = 8, miniter = 8, verbosity = 0, stagnation = false)
    dev_name = string(CUDA_mod.name(CUDA_mod.device()))
    return (;
        CUDA_mod, attr_high, H, ψ0, envs0, alg,
        params = Dict{String, Any}(
            "W" => 2, "Δ" => 1.0, "d_scale" => 20,
            "max_chi" => maximum(dim, left_virtualspace(ψ0)),
            "iters" => 8, "T" => "ComplexF32", "device" => dev_name,
        ),
    )
end

function _exec_gpu_vumps_f32(ctx)
    CUDA_mod = ctx.CUDA_mod
    ψ, envs, info = find_groundstate(copy(ctx.ψ0), ctx.H, ctx.alg, deepcopy(ctx.envs0))
    CUDA_mod.synchronize()
    e = real(sum(expectation_value(ψ, ctx.H, envs)) / length(ψ))
    CUDA_mod.synchronize()
    return Float64(e), Float64[], Dict{String, Any}("numiter" => info.numiter, "galerkin" => Float64(info.galerkin))
end

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

function _median(v::Vector{Float64})::Float64
    s = sort(v)
    n = length(s)
    return isodd(n) ? s[(n + 1) ÷ 2] : 0.5 * (s[n ÷ 2] + s[n ÷ 2 + 1])
end

function run_case(name::String; warmup::Int = 1, repeats::Int = 3)::Dict{String, Any}
    is_gpu = name in CASES_GPU
    ctx, exec = if name == "cpu_vumps_xxz_u1"
        _prepare_cpu_vumps(), _exec_cpu_vumps
    elseif name == "cpu_dmrg2_xxz_u1"
        _prepare_cpu_dmrg2(), _exec_cpu_dmrg2
    elseif name == "cpu_qp_xxz_u1"
        _prepare_cpu_qp(), _exec_cpu_qp
    elseif name == "cpu_tdvp_xxz_u1"
        _prepare_cpu_tdvp(), _exec_cpu_tdvp
    elseif name == "gpu_vumps_xxz_u1_f32"
        _prepare_gpu_vumps_f32(), _exec_gpu_vumps_f32
    else
        error("Unknown benchmark case: $name")
    end

    for _ in 1:warmup
        exec(ctx)
    end
    GC.gc(true)
    if is_gpu
        ctx.CUDA_mod.reclaim()
    end

    times = Float64[]
    allocs = Int64[]
    gctimes = Float64[]
    peak_vrams = Int64[]
    last_energy = NaN
    last_extra_e = Float64[]
    last_info = Dict{String, Any}()

    for _ in 1:repeats
        GC.gc(false)
        if is_gpu
            _gpu_reset_hw!(ctx.CUDA_mod, ctx.attr_high)
        end
        t = @timed exec(ctx)
        e, extra_e, info = t.value
        push!(times, Float64(t.time))
        push!(allocs, Int64(t.bytes))
        push!(gctimes, Float64(t.gctime))
        push!(peak_vrams, is_gpu ? _gpu_read_hw(ctx.CUDA_mod, ctx.attr_high) : Int64(0))
        last_energy = e
        last_extra_e = extra_e
        last_info = info
    end

    peak_rss = read_peak_rss_bytes()
    return Dict{String, Any}(
        "name" => name,
        "device" => is_gpu ? "gpu" : "cpu",
        "params" => ctx.params,
        "repeats" => repeats,
        "warmup" => warmup,
        "wall_s_min" => minimum(times),
        "wall_s_median" => _median(times),
        "wall_s_all" => times,
        "alloc_bytes_min" => minimum(allocs),
        "alloc_bytes_all" => allocs,
        "gc_s_min" => minimum(gctimes),
        "energy" => last_energy,
        "energy_hex" => energy_hex(last_energy),
        "extra_energies" => last_extra_e,
        "extra_energies_hex" => [energy_hex(x) for x in last_extra_e],
        "peak_rss_bytes" => peak_rss,
        "peak_vram_bytes" => maximum(peak_vrams),
        "info" => last_info,
        "host" => gethostname(),
        "threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
    )
end

end # module
