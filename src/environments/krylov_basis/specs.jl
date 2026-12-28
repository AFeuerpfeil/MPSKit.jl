# Storage-driven Krylov bases (MmapBasisSpec / MmapBasis, HostStagedBasisSpec)
# ----------------------------------------------------------------------------
# Provides `KrylovKit.AbstractBasisSpec` implementations that place Krylov basis vectors into
# memory-mapped scratch files (`MmapBasisSpec`) or pinned host memory (`HostStagedBasisSpec`,
# whose GPU execution lives in `ext/MPSKitCUDAExt.jl`), matching MPSKit's `EnvironmentStorage`
# hierarchy (`MemoryStorage`, `DiskStorage`, `HostEnvStorage`).

"""
    MmapBasisSpec(; dir = Defaults.envdir(), threshold = Defaults.environment_threshold, fallback = true)
        <: KrylovKit.AbstractBasisSpec

Krylov basis specification that allocates a preallocated, memory-mapped `(n, maxdim)` column
matrix in `dir` backed by [`MmapStorage`](@ref) with `preallocate = true` (eager disk block
reservation via `posix_fallocate` / space check so out-of-space raises a catchable error rather
than `SIGBUS`).

If `KrylovKit.flatstorage(v) === nothing`, `v` is not host-backed (`!(fv isa DenseVector)` or
not a bits scalar type), `REFCOUNTED_MMAP` is unavailable, or `sizeof(eltype(fv)) * length(fv) *
maxdim < threshold`, `KrylovKit.allocate_basis` falls back to `OrthonormalBasisSpec()`.

When `fallback = true` (the default), `SystemError` / `Base.IOError` during scratch file
creation or preallocation logs a warning (at most once per directory) and falls back to
`OrthonormalBasisSpec()`. When `fallback = false`, those errors are rethrown.

!!! warning
    `dir` should reside on a real, preferably node-local disk. A `tmpfs` filesystem (such as
    `/tmp` on many Linux systems) is backed by RAM and provides no memory relief; a one-time
    warning is logged when `dir` is detected to be on `tmpfs`.

!!! warning
    Memory-mapped Krylov bases are **not fork-safe**: do not `fork()` while an `MmapBasis` is
    live.
"""
struct MmapBasisSpec <: KrylovKit.AbstractBasisSpec
    dir::String
    threshold::Int
    fallback::Bool
end
function MmapBasisSpec(;
        dir::AbstractString = Defaults.envdir(),
        threshold::Integer = Defaults.environment_threshold,
        fallback::Bool = true,
    )
    threshold >= 0 || throw(ArgumentError("threshold must be non-negative, got $threshold"))
    return MmapBasisSpec(String(dir), Int(threshold), fallback)
end

"""
    HostStagedBasisSpec(;
        threshold = Defaults.environment_threshold,
        pool_slots = 2,
        fallback = true,
        disk = false,
        dir = Defaults.envdir(),
        orth = :host,
        chunk_bytes = 0,
    ) <: KrylovKit.AbstractBasisSpec

Krylov basis specification that stores GPU Krylov basis vectors (`TensorMap{<:CuVector}` or
`GPUKrylovVec`) in pinned host memory (`disk = false`, default) or a file-backed mmap scratch
file under `dir` (`disk = true`, reusing `MmapStorage` / `MmapHandle`) while operator
applications run on the GPU.

On CPU vectors (or when `MPSKitCUDAExt` is not loaded), `KrylovKit.allocate_basis` falls back to
`OrthonormalBasisSpec()`. In `MPSKitCUDAExt`, `allocate_basis(::HostStagedBasisSpec, v, maxdim)`
returns a `HostStagedBasis <: KrylovKit.Basis{typeof(v)}` using async device↔host copies with
`CuEvent` synchronization, a deterministic round-robin device staging ring of `pool_slots` slots
(default `2`, matching the peak live `getindex` count of single-vector
`GMRES`/`Arnoldi`/`Lanczos`/`GKL`/`GolubYe` recurrences; a vector returned by `getindex` remains
valid until `pool_slots - 1` subsequent `getindex` calls, and `push!(b, ::KrylovKit.Block)`
automatically grows the ring to `>= 2 * length(blk) + 2` slots for block solvers), and
`Float64`-accumulated reductions for `Float32`/`ComplexF32` vectors.

Disk mode (`disk = true`):
- Backs the `(n, maxdim)` basis matrix with an unlinked preallocated `MmapStorage` file in `dir`
  (reclaimed immediately on `release_basis!` / finalizer).
- Keeps only a small pinned staging buffer (`scratch_vec`, `1v`) for H2D/D2H transfers instead of
  pinning `(K + 2)v` of host RAM.
- `orth = :host` (default): streams over mmap columns on the host with BLAS-2 `gemv` (CGS/CGS2).
- `orth = :device`: streams column chunks of size `chunk_bytes` (default `0` → `2v`) H2D into a
  reusable device buffer and performs `gemv` on the GPU. This rarely beats `orth = :host` unless
  PCIe bandwidth meets or exceeds host DRAM-mmap bandwidth.

Memory & bandwidth trade-off for Krylov dimension `K` and vector size `v`:
- `disk = false` pinned host RAM: `(K + 2)v` (an `(n, K + 1)` basis matrix plus one length-`n`
  pinned staging vector `scratch_vec`, unswappable).
- `disk = true` pinned host RAM: `1v` (`scratch_vec` only; basis columns live in reclaimable
  file-backed mmap pages under `dir`).
- Device VRAM saved vs. a device-resident basis: `(K - 1)v` when `pool_slots = 2` (or
  `(K + 1 - pool_slots)v` in general).
- PCIe traffic per GMRES step: `<= 2v` (one D2H into `scratch_vec` in `orthogonalize!!`, direct
  host-side normalization into the next basis column on `pushscaled!`/`push!`, and reuse of the
  device copy of the normalized vector for the next matvec / `last(V)` without an extra H2D).

Pair with `HostEnvStorage(; disk = true)` (and `MPSKIT_ENV_DIR` on a real node-local disk) so
converged environment halves are paged out to disk rather than competing with the Krylov basis
for host RAM.
"""
struct HostStagedBasisSpec <: KrylovKit.AbstractBasisSpec
    threshold::Int
    pool_slots::Int
    fallback::Bool
    disk::Bool
    dir::String
    orth::Symbol
    chunk_bytes::Int
end
function HostStagedBasisSpec(;
        threshold::Integer = Defaults.environment_threshold,
        pool_slots::Integer = 2,
        fallback::Bool = true,
        disk::Bool = false,
        dir::AbstractString = Defaults.envdir(),
        orth::Symbol = :host,
        chunk_bytes::Integer = 0,
    )
    threshold >= 0 || throw(ArgumentError("threshold must be non-negative, got $threshold"))
    pool_slots >= 2 || throw(ArgumentError("pool_slots must be at least 2, got $pool_slots"))
    orth in (:host, :device) || throw(ArgumentError("orth must be :host or :device, got $(repr(orth))"))
    chunk_bytes >= 0 || throw(ArgumentError("chunk_bytes must be non-negative, got $chunk_bytes"))
    return HostStagedBasisSpec(
        Int(threshold), Int(pool_slots), fallback, disk, String(dir), orth, Int(chunk_bytes)
    )
end

# Default fallback when CUDA extension is not loaded or vector is on CPU.
function KrylovKit.allocate_basis(::HostStagedBasisSpec, v, maxdim::Int)
    return KrylovKit.allocate_basis(KrylovKit.OrthonormalBasisSpec(), v, maxdim)
end

# ----------------------------------------------------------------------------
# Storage → Krylov basis selection helper (auto/on/off via Defaults.krylov_basis_storage_mode())
# ----------------------------------------------------------------------------

@inline _state_uses_device_storage(x) = try
    _is_device_storage(TensorKit.storagetype(x))
catch
    false
end

# Default Krylov basis for device-backed environment solves (`ext/MPSKitCUDAExt.jl` overrides
# for `Type{<:CuArray}` to select `KrylovKit.StridedBasisSpec()` unless opted out).
@inline _device_default_basis_spec(::Type) = KrylovKit.OrthonormalBasisSpec()

# Estimate the size `v` (in bytes) of one environment Krylov vector from `(below, operator, above)`.
# For an MPS `below` with bond dimension χ and MPO `operator` with virtual dimension D,
# one GL/GR block has dense upper bound χ²·D·sizeof(T); when symmetric, `dim(V)` over-estimates
# dense size slightly or we compute exact `dim(left_virtualspace(bra, i) ⊗ left_virtualspace(mpo, i)' ← left_virtualspace(ket, i))`.
# For `InfiniteQP`, each vector holds the sitewise `Xs` tensors (`sum(length(x.data) for x in Xs)`).
function _estimated_env_vec_bytes(below, operator, above)::Int
    try
        T = Base.promote_type(scalartype(below), scalartype(operator), scalartype(above))
        esz = sizeof(T)
        if below isa QP
            total = 0
            for x in below.Xs
                total += length(x.data) * esz
            end
            return total
        end
        if below isa AbstractMPS && operator isa AbstractMPO && above isa AbstractMPS
            max_bytes = 0
            L = length(operator)
            for i in 1:L
                vl = left_virtualspace(below, i)
                vm = left_virtualspace(operator, i)
                vk = left_virtualspace(above, i)
                nb = if vm isa BlockTensorKit.SumSpace
                    # For an `InfiniteMPOHamiltonian` with SumSpace `[1, D, 1]`, the largest Krylov
                    # vector is the largest single virtual block (e.g. the middle level `GL[2]`).
                    s = 0
                    for vmi in vm.spaces
                        s = max(s, TensorKit.dim(vl ⊗ vmi' ← vk))
                    end
                    s * esz
                else
                    TensorKit.dim(vl ⊗ vm' ← vk) * esz
                end
                nb > max_bytes && (max_bytes = nb)
            end
            return max_bytes
        end
        return 0
    catch
        return 0
    end
end

# Reserve headroom for the two environment slots (GL/GR) and transfer temporaries still needed
# on device during the environment Krylov solve before sizing the device Krylov basis.
const _KRYLOV_BASIS_ENV_RESERVE_SLOTS = 2
const _KRYLOV_BASIS_TRANSFER_TEMP_SLOTS = 4

"""
    _krylov_basis_reserved_bytes(krylovdim, vec_bytes; tier=:device, pool_slots=Defaults.krylov_basis_pool_slots()) -> Int64
    _krylov_basis_reserved_bytes(alg, vec_bytes) -> Int64
    _krylov_basis_reserved_bytes(alg, below, operator, above) -> Int64
    _krylov_basis_reserved_bytes() -> Int64

Return the estimated device VRAM (in bytes) reserved for a Krylov basis of dimension `krylovdim`
and vector size `vec_bytes`: `(krylovdim + 2) * vec_bytes` for a device-resident basis (covering
the `krylovdim + 1` basis vectors plus one active working/residual vector), or
`pool_slots * vec_bytes` for a host-staged basis. The zero-argument form returns the active
task-local reservation set by [`_with_krylov_basis_reservation`](@ref) (`0` outside a solve).
"""
function _krylov_basis_reserved_bytes(
        krylovdim::Integer, vec_bytes::Integer;
        tier::Symbol = :device,
        pool_slots::Integer = Defaults.krylov_basis_pool_slots(),
    )::Int64
    (krylovdim <= 0 || vec_bytes <= 0) && return Int64(0)
    slots = tier === :device ? (Int64(krylovdim) + Int64(2)) : max(Int64(pool_slots), Int64(0))
    return slots * Int64(vec_bytes)
end

function _krylov_basis_reserved_bytes(alg, vec_bytes::Integer)::Int64
    vec_bytes <= 0 && return Int64(0)
    kdim = hasproperty(alg, :krylovdim) ? Int(alg.krylovdim) : Defaults.device_krylovdim
    if hasproperty(alg, :basis) && alg.basis isa HostStagedBasisSpec
        return _krylov_basis_reserved_bytes(kdim, vec_bytes; tier = :host_ram, pool_slots = alg.basis.pool_slots)
    end
    return _krylov_basis_reserved_bytes(kdim, vec_bytes; tier = :device)
end

function _krylov_basis_reserved_bytes(alg, below, operator, above)::Int64
    return _krylov_basis_reserved_bytes(alg, _estimated_env_vec_bytes(below, operator, above))
end

@inline function _krylov_basis_reserved_bytes()::Int64
    tls = current_task().storage
    tls === nothing && return Int64(0)
    return get(tls, :mpskit_krylov_basis_reserved_bytes, Int64(0))::Int64
end

@inline function _with_krylov_basis_reservation(f::F, bytes::Integer) where {F}
    b = Int64(bytes)
    b <= 0 && return f()
    return task_local_storage(f, :mpskit_krylov_basis_reserved_bytes, b)
end

# Pure 3-tier decision function (unit-testable with mocked sizes):
# Given `mode ∈ (:auto, :on, :off, :disk)`, `krylovdim`, estimated vector bytes `vec_bytes`,
# `free_vram_bytes` (or `nothing`), `host_fraction`, `free_ram_bytes` (or `nothing`),
# `ram_fraction`, `env_dir_set::Bool`, `env_is_disk::Bool`, `env_reserve_bytes`, and
# `transfer_temp_bytes`, returns one of:
#   - `:device`    — keep device `OrthonormalBasisSpec()`
#   - `:host_ram`  — use `HostStagedBasisSpec(; disk = false)`
#   - `:host_disk` — use `HostStagedBasisSpec(; disk = true)`
#   - `:host_ram_warn` — RAM is tight and `MPSKIT_ENV_DIR` is not set; use `disk = false` with warning
#
# Under `:auto`, reserves `env_reserve_bytes` (default `2v` for GL/GR slots) plus
# `transfer_temp_bytes` (default `4v` for transfer intermediates/workspace) from `free_vram_bytes`
# before checking whether `(krylovdim + 2) * v <= host_fraction * effective_free_vram` (and that
# the basis plus reserved headroom fit in `free_vram_bytes`).
function _select_krylov_basis_tier(
        mode::Symbol, krylovdim::Int, vec_bytes::Int,
        free_vram_bytes::Union{Nothing, Integer}, host_fraction::Float64;
        free_ram_bytes::Union{Nothing, Integer} = nothing,
        ram_fraction::Float64 = Defaults._DEFAULT_KRYLOV_BASIS_RAM_FRACTION,
        env_dir_set::Bool = Defaults.envdir_usable_for_auto_disk(),
        env_is_disk::Bool = false,
        env_reserve_bytes::Integer = Int64(_KRYLOV_BASIS_ENV_RESERVE_SLOTS) * Int64(max(vec_bytes, 0)),
        transfer_temp_bytes::Integer = Int64(_KRYLOV_BASIS_TRANSFER_TEMP_SLOTS) * Int64(max(vec_bytes, 0)),
    )::Symbol
    mode === :off && return :device
    mode === :disk && return :host_disk
    if mode === :on
        return :host_ram
    end
    # mode === :auto
    free_vram_bytes === nothing && return :device
    vec_bytes <= 0 && return :device
    krylovdim <= 0 && return :device
    isinf(host_fraction) && return :device
    fits_vram = if host_fraction <= 0.0
        false
    else
        free_f = Float64(free_vram_bytes)
        basis_f = Float64(krylovdim + 2) * Float64(vec_bytes)
        headroom_f = Float64(max(Int64(env_reserve_bytes), Int64(0))) +
            Float64(max(Int64(transfer_temp_bytes), Int64(0)))
        eff_free = free_f - headroom_f
        eff_free > 0.0 && basis_f <= host_fraction * eff_free && (basis_f + headroom_f) <= free_f
    end
    fits_vram && return :device

    # Basis does not comfortably fit in VRAM -> choose host RAM vs disk-backed mmap.
    if free_ram_bytes !== nothing && !isinf(ram_fraction)
        ram_f = Float64(free_ram_bytes)
        need_ram = Float64(krylovdim + 2) * Float64(vec_bytes)
        # Prefer disk slightly earlier when environments themselves use HostEnvStorage(disk=true)
        # so the pinned basis does not starve OS page cache / working set.
        eff_ram_frac = env_is_disk ? min(ram_fraction, 0.35) : ram_fraction
        if ram_f <= 0.0 || eff_ram_frac <= 0.0 || need_ram > eff_ram_frac * ram_f
            return env_dir_set ? :host_disk : :host_ram_warn
        end
    end
    return :host_ram
end

# Legacy boolean wrapper kept for unit tests and internal callers.
function _should_host_stage_basis(
        mode::Symbol, krylovdim::Int, vec_bytes::Int,
        free_vram_bytes::Union{Nothing, Integer}, host_fraction::Float64,
    )::Bool
    return _select_krylov_basis_tier(mode, krylovdim, vec_bytes, free_vram_bytes, host_fraction) !== :device
end

function _device_host_staged_spec(
        storage::EnvironmentStorage; disk::Bool = false, orth::Symbol = :host, chunk_bytes::Int = 0
    )::HostStagedBasisSpec
    if storage isa HostEnvStorage
        backing = storage.backing
        threshold = backing isa DiskStorage ? backing.threshold : Defaults.environment_threshold
        fallback = backing isa DiskStorage ? backing.fallback : true
        dir = backing isa DiskStorage ? backing.dir : Defaults.envdir()
    elseif storage isa DiskStorage
        threshold = storage.threshold
        fallback = storage.fallback
        dir = storage.dir
    else
        threshold = Defaults.environment_threshold
        fallback = true
        dir = Defaults.envdir()
    end
    pool_slots = Defaults.krylov_basis_pool_slots()
    return HostStagedBasisSpec(; threshold, pool_slots, fallback, disk, dir, orth, chunk_bytes)
end

@inline function _storage_uses_disk_backing(storage::EnvironmentStorage)::Bool
    storage isa DiskStorage && return !storage.failed
    storage isa HostEnvStorage && return _storage_uses_disk_backing(storage.backing)
    return false
end

_storage_basis_spec(::MemoryStorage, below, operator, above) = KrylovKit.OrthonormalBasisSpec()
function _storage_basis_spec(storage::DiskStorage, below, operator, above)
    mode = Defaults.krylov_basis_storage_mode()
    (mode === :on || mode === :disk) || return KrylovKit.OrthonormalBasisSpec()
    storage.failed && return KrylovKit.OrthonormalBasisSpec()
    return MmapBasisSpec(; dir = storage.dir, threshold = storage.threshold, fallback = storage.fallback)
end
function _storage_basis_spec(storage::HostEnvStorage, below, operator, above)
    mode = Defaults.krylov_basis_storage_mode()
    (mode === :on || mode === :disk) || return KrylovKit.OrthonormalBasisSpec()
    if _state_uses_device_storage(below) || _state_uses_device_storage(above)
        return _device_host_staged_spec(storage; disk = (mode === :disk))
    end
    return _storage_basis_spec(storage.backing, below, operator, above)
end

function _maybe_warn_krylov_basis_off_override(
        kdim::Int, vbytes::Int, free_vram_bytes::Union{Nothing, Integer},
        hfrac::Float64;
        free_ram_bytes::Union{Nothing, Integer} = nothing,
        ram_fraction::Float64 = Defaults._DEFAULT_KRYLOV_BASIS_RAM_FRACTION,
        env_dir_set::Bool = Defaults.envdir_usable_for_auto_disk(),
        env_is_disk::Bool = false,
    )::Bool
    raw = get(ENV, "MPSKIT_KRYLOV_BASIS_STORAGE", "")
    isempty(raw) && return false
    auto_tier = _select_krylov_basis_tier(
        :auto, kdim, vbytes, free_vram_bytes, hfrac;
        free_ram_bytes, ram_fraction, env_dir_set, env_is_disk,
    )
    auto_tier === :device && return false
    @warn(
        "MPSKIT_KRYLOV_BASIS_STORAGE=$(repr(raw)) explicitly disables automatic host-staged Krylov basis selection (overrides `:auto`, which would have chosen :$(auto_tier) for this solve because the basis exceeds the VRAM budget). This solve may OOM; unset MPSKIT_KRYLOV_BASIS_STORAGE or set it to `auto` to enable automatic offloading.",
        _id = :mpskit_krylov_basis_off_override,
        maxlog = 1,
    )
    return true
end

function _attach_storage_basis(
        alg, storage::EnvironmentStorage, below, operator, above;
        explicit_basis::Bool = false, allow_strided_override::Bool = false
    )
    explicit_basis && return alg
    mode = Defaults.krylov_basis_storage_mode()
    if mode === :off
        is_dev_off = _state_uses_device_storage(below) || _state_uses_device_storage(above)
        if is_dev_off && !isempty(get(ENV, "MPSKIT_KRYLOV_BASIS_STORAGE", "")) && hasproperty(alg, :basis)
            M = _state_uses_device_storage(below) ? TensorKit.storagetype(below) :
                TensorKit.storagetype(above)
            free_vram = _device_free_vram_bytes(M)
            free_ram = try
                Int(Sys.free_memory())
            catch
                nothing
            end
            kdim = hasproperty(alg, :krylovdim) ? Int(alg.krylovdim) : Defaults.device_krylovdim
            vbytes = _estimated_env_vec_bytes(below, operator, above)
            hfrac = Defaults.krylov_basis_host_fraction()
            rfrac = Defaults.krylov_basis_ram_fraction()
            env_dir_set = Defaults.envdir_usable_for_auto_disk()
            env_is_disk = _storage_uses_disk_backing(storage)
            _maybe_warn_krylov_basis_off_override(
                kdim, vbytes, free_vram, hfrac;
                free_ram_bytes = free_ram, ram_fraction = rfrac, env_dir_set, env_is_disk,
            )
        end
        return alg
    end
    hasproperty(alg, :basis) || return alg
    # Only replace the default `OrthonormalBasisSpec`, or the implicit device default
    # (`StridedBasisSpec` chosen by `environment_alg` when `allow_strided_override = true`).
    # Any explicit user basis (via `alg_environments(; basis = ...)`, `environments(...; basis = ...)`,
    # or a concrete solver like `GMRES(; basis = StridedBasisSpec())`) is always preserved.
    is_replaceable = alg.basis isa KrylovKit.OrthonormalBasisSpec ||
        (allow_strided_override && alg.basis isa KrylovKit.StridedBasisSpec)
    is_replaceable || return alg
    if mode === :auto
        # Adaptive 3-tier default applies strictly to device-backed solves; CPU and small/medium
        # GPU runs remain unchanged.
        is_dev = _state_uses_device_storage(below) || _state_uses_device_storage(above)
        if !is_dev
            _log_tier_decision(
                :krylov_basis_tier, (:device, :cpu, mode, typeof(alg.basis)),
                "Krylov basis tier";
                tier = :device, reason = :cpu_default, mode,
                spec = typeof(alg.basis), is_device = false,
            )
            return alg
        end
        M = _state_uses_device_storage(below) ? TensorKit.storagetype(below) :
            TensorKit.storagetype(above)
        free_vram = _device_free_vram_bytes(M)
        free_ram = try
            Int(Defaults._host_available_memory_bytes())
        catch
            nothing
        end
        kdim = hasproperty(alg, :krylovdim) ? Int(alg.krylovdim) : Defaults.device_krylovdim
        vbytes = _estimated_env_vec_bytes(below, operator, above)
        hfrac = Defaults.krylov_basis_host_fraction()
        rfrac = Defaults.krylov_basis_ram_fraction()
        env_dir_set = Defaults.envdir_usable_for_auto_disk()
        env_is_disk = _storage_uses_disk_backing(storage)
        tier = _select_krylov_basis_tier(
            mode, kdim, vbytes, free_vram, hfrac;
            free_ram_bytes = free_ram, ram_fraction = rfrac,
            env_dir_set, env_is_disk,
        )
        out_spec = tier === :device ? alg.basis : _device_host_staged_spec(
            storage; disk = (tier === :host_disk)
        )
        basis_bytes = _krylov_basis_reserved_bytes(kdim, vbytes; tier)
        headroom_bytes = Int64(_KRYLOV_BASIS_ENV_RESERVE_SLOTS + _KRYLOV_BASIS_TRANSFER_TEMP_SLOTS) * Int64(max(vbytes, 0))
        _log_tier_decision(
            :krylov_basis_tier, (tier, kdim, vbytes, mode, env_is_disk),
            "Krylov basis tier";
            tier, mode, spec = typeof(out_spec), is_device = true,
            krylovdim = kdim, vec_bytes = vbytes,
            basis_bytes, headroom_bytes,
            free_vram_bytes = free_vram, free_ram_bytes = free_ram,
            host_fraction = hfrac, ram_fraction = rfrac,
            env_is_disk, env_dir_set,
        )
        tier === :device && return alg
        if tier === :host_ram_warn
            @warn "Krylov basis exceeds MPSKIT_KRYLOV_BASIS_RAM_FRACTION ($(rfrac)) of free host RAM, and no usable non-tmpfs envdir is configured; staying on pinned host RAM. Set MPSKIT_ENV_DIR (or `MPSKit.set_default_tmpdir_path!(dir)`) to a node-local disk (on SLURM, `TMPDIR` usually points to node-local scratch), or set MPSKIT_KRYLOV_BASIS_STORAGE=disk." _id = :mpskit_host_staged_ram_tight maxlog = 1
        end
        return Accessors.@set alg.basis = out_spec
    end
    spec = _storage_basis_spec(storage, below, operator, above)
    tier_explicit = spec isa KrylovKit.OrthonormalBasisSpec ? :device :
        (spec isa MmapBasisSpec ? :host_mmap : (spec.disk ? :host_disk : :host_ram))
    is_dev_exp = _state_uses_device_storage(below) || _state_uses_device_storage(above)
    _log_tier_decision(
        :krylov_basis_tier, (tier_explicit, mode, typeof(spec), is_dev_exp),
        "Krylov basis tier";
        tier = tier_explicit, mode, spec = typeof(spec), is_device = is_dev_exp,
    )
    spec isa KrylovKit.OrthonormalBasisSpec && return alg
    return Accessors.@set alg.basis = spec
end

# Guard against aliasing/premature free: `_free_temp_gpu_tensor!` and
# `_free_non_aliasing_gpu_tensor!` are no-ops on CPU tensors and non-TensorMap values (e.g.
# `Nothing`). In `compute_leftenvs!`/`compute_rightenvs!`, `prev`, `x`, and `convhist.residual`
# (including vector residuals from `eigsolve`/`schursolve`) are only freed for elements/blocks
# whose backing buffers do not alias stored environment slots or protected outputs (using
# canonical `_tensor_aliases_data` in `src/utility/allocator.jl`); see `infinite_envs.jl`.
