"""
    module Defaults

Some default values and settings for MPSKit.
"""
module Defaults

import KrylovKit: KrylovKit, GMRES, CG, Arnoldi, Lanczos
using OhMyThreads
using ..MPSKit: DynamicTol, AdaptiveKrylov
import ..MPSKit
using Preferences: Preferences, @load_preference, @set_preferences!
using TensorKit: TensorKit
using TensorOperations: DefaultBackend
using MatrixAlgebraKit: DefaultAlgorithm, Householder

const VERBOSE_NONE = 0
const VERBOSE_WARN = 1
const VERBOSE_CONV = 2
const VERBOSE_ITER = 3
const VERBOSE_ALL = 4

const eltype = ComplexF64
const maxiter = 200
const tolgauge = 1.0e-13
const tol = 1.0e-10
const verbosity = VERBOSE_ITER
const dynamic_tols = true
const tol_min = 1.0e-14
const tol_max = 1.0e-4
const eigs_tolfactor = 1.0e-3
const gauge_tolfactor = 1.0e-6
const envs_tolfactor = 1.0e-4
const krylovdim = 30
const device_krylovdim = 10

"""
    default_tol(T = Defaults.eltype) -> Float64

Precision-aware default solver tolerance: `1e-10` for `Float64`/`ComplexF64`, and
`max(Float64(eps(real(T))^(3/4)), Float64(100 * eps(real(T))))` for other scalar types
(e.g. `~1.19e-5` for `Float32`, ensuring `default_tol(T) >= default_tol_min(T)`).
"""
default_tol(::Type{T} = eltype) where {T <: Number} =
    real(T) === Float64 ? tol : max(Float64(eps(real(T))^(3 / 4)), Float64(100 * eps(real(T))))

"""
    default_tol_min(T = Defaults.eltype) -> Float64

Precision-aware minimum dynamic tolerance: `1e-14` for `Float64`/`ComplexF64`, and
`Float64(100 * eps(real(T)))` for other scalar types (e.g. `~1.19e-5` for `Float32`,
reachable at large `χ` / GPU reductions).
"""
default_tol_min(::Type{T} = eltype) where {T <: Number} =
    real(T) === Float64 ? tol_min : Float64(100 * eps(real(T)))

"""
    default_tolgauge(T = Defaults.eltype) -> Float64

Precision-aware default gauge tolerance: `1e-13` for `Float64`/`ComplexF64`, and
`Float64(100 * eps(real(T)))` for other scalar types (e.g. `~1.19e-5` for `Float32`,
reachable at large `χ` / GPU reductions).
"""
default_tolgauge(::Type{T} = eltype) where {T <: Number} =
    real(T) === Float64 ? tolgauge : Float64(100 * eps(real(T)))

_finalize(iter, state, opp, envs) = (state, envs)

const linearsolver = GMRES(; tol, maxiter)
const eigsolver = Arnoldi(; tol, maxiter, eager = true)

# Default algorithms
# ------------------

alg_svd() = DefaultAlgorithm()
alg_orth() = Householder(; positive = true)

"""
    backend()

The default backend for tensor contractions and index manipulations.

`TensorOperations.DefaultBackend` is a placeholder rather than a CPU backend: the actual
implementation is selected from the types of the tensors involved, so this is already the right
choice for GPU-backed states.
"""
backend() = DefaultBackend()

function alg_gauge(
        ::Type{T} = eltype;
        tol = default_tolgauge(T), maxiter = maxiter, verbosity = VERBOSE_WARN,
        alg_orth = alg_orth(),
        dynamic_tols = dynamic_tols, tol_min = default_tol_min(T), tol_max = tol_max,
        tol_factor = gauge_tolfactor
    ) where {T <: Number}
    alg = (; tol, maxiter, verbosity, alg_orth)
    return dynamic_tols ? DynamicTol(alg, tol_min, max(tol_max, tol_min), tol_factor) : alg
end

function alg_eigsolve(
        ::Type{T} = eltype;
        ishermitian = true, tol = default_tol(T), maxiter = maxiter, verbosity = 0,
        eager = true, krylovdim = krylovdim, dynamic_tols = dynamic_tols,
        tol_min = default_tol_min(T), tol_max = tol_max, tol_factor = eigs_tolfactor,
        basis = KrylovKit.KrylovDefaults.basis,
        adaptive = false, adaptive_kwargs...
    ) where {T <: Number}
    adaptive && return AdaptiveKrylov(T; ishermitian, basis, adaptive_kwargs...)
    alg = ishermitian ? Lanczos(; tol, maxiter, eager, krylovdim, verbosity, basis) :
        Arnoldi(; tol, maxiter, eager, krylovdim, verbosity, basis)
    return dynamic_tols ? DynamicTol(alg, tol_min, max(tol_max, tol_min), tol_factor) : alg
end

function alg_linsolve(
        ::Type{T} = eltype;
        isposdef = false, tol = default_tol(T), maxiter = maxiter,
        krylovdim = krylovdim, verbosity = 0, dynamic_tols = dynamic_tols,
        tol_min = default_tol_min(T), tol_max = tol_max, tol_factor = eigs_tolfactor,
        truncation_factor = 1.0e-1,
        basis = KrylovKit.KrylovDefaults.basis
    ) where {T <: Number}
    # KrylovKit has no `linsolve` for `MINRES`, so the hermitian-indefinite case also uses GMRES
    base = isposdef ? CG(; tol, maxiter, verbosity) :
        GMRES(; tol, maxiter, krylovdim, verbosity, basis)
    return dynamic_tols ? DynamicTol(base, tol_min, max(tol_max, tol_min), tol_factor, truncation_factor) : base
end

"""
    alg_environments(T = eltype; tol = default_tol(T), maxiter = maxiter, verbosity = 0,
                     krylovdim = nothing, eager = true, dynamic_tols = dynamic_tols,
                     tol_min = default_tol_min(T), tol_max = tol_max, tol_factor = envs_tolfactor,
                     basis = nothing)

Default solver configuration for infinite and quasiparticle environment solves.

When `krylovdim` is omitted (`nothing`), [`MPSKit.environment_alg`](@ref) picks
[`Defaults.krylovdim`](@ref) (`30`) on CPU and [`Defaults.device_krylovdim`](@ref) (`10`) on
device-backed (e.g. `CuArray`) states to bound VRAM usage (`(krylovdim + 1)v` per solve).
When `basis` is omitted (`nothing`), [`MPSKit.resolve_environment_solver`](@ref) selects
`KrylovKit.OrthonormalBasisSpec()` on both CPU and device-backed states by default. Opt in to
`KrylovKit.StridedBasisSpec()` on device-backed states via `MPSKIT_DEVICE_KRYLOV_BASIS=strided`,
[`set_device_krylov_basis!`](@ref), or an explicit `basis = KrylovKit.StridedBasisSpec()`.

!!! note "Basis precedence"
    In [`MPSKit.resolve_environment_solver`](@ref), an explicit `basis` passed via
    `alg_environments(; basis = ...)`, `environments(...; basis = ...)`,
    `recalculate!(...; basis = ...)`, or a concrete solver (e.g. `GMRES(; basis = ...)`) always
    takes precedence over `MPSKIT_KRYLOV_BASIS_STORAGE` and the device default (`OrthonormalBasisSpec()`).

!!! note "GPU VRAM usage"
    With `krylovdim = 10` on GPU, the device-resident `StridedBasis` allocates one contiguous
    `(n, krylovdim + 1)` buffer reused across GMRES restarts. Pass an explicit smaller
    `krylovdim` (via `alg_environments(; krylovdim = K)` so `VUMPS` rebuilds also honor `K`) to
    lower peak VRAM further. To offload the Krylov basis to pinned host memory
    ([`HostStagedBasisSpec`](@ref MPSKit.HostStagedBasisSpec)), both the toggle
    (`MPSKIT_KRYLOV_BASIS_STORAGE=1` / [`set_krylov_basis_storage!`](@ref)) **and** environments
    built with `storage = HostEnvStorage(...)` are required; the default `DiskStorage` selects
    `MmapBasisSpec`, which falls back to `OrthonormalBasisSpec` for device vectors.
"""
function alg_environments(
        ::Type{T} = eltype;
        tol = default_tol(T), maxiter = maxiter, verbosity = 0, krylovdim = nothing, eager = true,
        dynamic_tols = dynamic_tols, tol_min = default_tol_min(T), tol_max = tol_max,
        tol_factor = envs_tolfactor, basis = nothing
    ) where {T <: Number}
    kw = (; tol, maxiter, verbosity, eager)
    isnothing(krylovdim) || (kw = (; kw..., krylovdim))
    isnothing(basis) || (kw = (; kw..., basis))
    alg = DefaultAlgorithm(; kw...)
    return dynamic_tols ? DynamicTol(alg, tol_min, max(tol_max, tol_min), tol_factor) : alg
end

function alg_expsolve(
        ::Type{T} = eltype;
        tol = default_tol(T), maxiter = maxiter, verbosity = 0, ishermitian = true,
        eager::Bool = true, krylovdim = krylovdim
    ) where {T <: Number}
    return ishermitian ? Lanczos(; tol, maxiter, krylovdim, eager, verbosity) :
        Arnoldi(; tol, maxiter, krylovdim, eager, verbosity)
end

"""
   const scheduler

The current settings for multi-threading, typically used to parallelize over unitcells.
This value is best controlled using [`set_scheduler!`](@ref).
"""
const scheduler = Ref{Scheduler}()

"""
    set_scheduler!([scheduler]; kwargs...)

Set the `OhMyThreads` multi-threading scheduler parameters.

The function either accepts a `scheduler` as an `OhMyThreads.Scheduler` or as a symbol where the corresponding parameters are specified as keyword arguments.
For a detailed description of all schedulers and their keyword arguments consult the [`OhMyThreads` documentation](https://juliafolds2.github.io/OhMyThreads.jl/stable/refs/api/#Schedulers).
"""
function set_scheduler!(sc = OhMyThreads.Implementation.NotGiven(); kwargs...)
    if isempty(kwargs) && sc isa OhMyThreads.Implementation.NotGiven
        # default value: Serial if single-threaded, Dynamic otherwise
        scheduler[] = Threads.nthreads() == 1 ? SerialScheduler() : DynamicScheduler()
    else
        scheduler[] = OhMyThreads.Implementation._scheduler_from_userinput(sc; kwargs...)
    end
    return scheduler[]
end

"""
    const buffering

Whether local updates serve their scratch space from a dedicated allocator.

This is a compile-time preference, best controlled using [`set_buffering!`](@ref).
"""
const buffering = @load_preference("buffering", true)::Bool

"""
    set_buffering!(b::Bool)

Enable or disable dedicated scratch space for local updates.

When enabled - the default - the tensor contractions of a local update serve their intermediates
from an allocator that bypasses Julia's memory manager, which cuts both the allocation count and the
garbage-collection time substantially. Disabling it trades that back for lower memory use, which is
worthwhile when memory rather than time is the binding constraint.

This only affects CPU host memory (`BufferAllocator`). When `MPSKitCUDAExt` is loaded,
`CuArray` storage always uses the stateless `TensorOperations.CUDAAllocator{M, M, M}()`
under every scheduler regardless of `buffering`, freeing temporaries eagerly via
`unsafe_free!`; graph-captured operators use their own dedicated `CUDABufferAllocator`s.
See [`MPSKit.default_allocator`](@ref).

!!! note
    This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml` and is
    read when MPSKit is compiled, so Julia has to be restarted for a change to take effect.
"""
function set_buffering!(b::Bool)
    @set_preferences!("buffering" => b)
    @info "Buffering set to $b; restart Julia for this to take effect."
    return b
end

include("knobs.jl")
include("runtime_config.jl")
include("sysinfo.jl")

end
