# Single source of truth for MPSKit runtime configuration knobs and preferences (C9 / E2).
#
# Every `MPSKIT_*` environment variable read in `src/` or `ext/` is declared here in `KNOBS`.
# `docs/make_knob_docs.jl` renders `docs/src/man/configuration.md` directly from this table,
# and `test/internals/config_cache.jl` asserts that no undocumented `MPSKIT_*` literal exists
# in `src/` or `ext/`.

"""
    KnobSpec

Metadata describing a single MPSKit configuration knob (environment variable, `Preferences.jl`
key, or compile-time preference).

Fields:
- `name`: canonical Julia name (`Symbol`).
- `env`: primary environment variable name (e.g. `"MPSKIT_ENV_STORAGE"`), or `nothing` for
  preference-only knobs.
- `env_aliases`: deprecated/legacy environment variable names accepted as fallbacks.
- `pref`: `Preferences.jl` key in `LocalPreferences.toml`, or `nothing`.
- `type`: parsed Julia value type.
- `default`: default value used when unset (human-readable representation for dynamic defaults).
- `parser`: parser kind (`:mode`, `:bool`, `:int`, `:float`, `:string`, `:memlog`, or `nothing`).
- `modes`: canonical allowed `Symbol` modes for `:mode` knobs (empty otherwise).
- `mode_aliases`: `old => canonical` pairs accepted with a one-time deprecation warning.
- `hot`: `true` if read in hot/per-iteration paths (cached via `_CachedConfig`; refreshed automatically on `ENV` change at coarse algorithm/environment boundaries or via `reload_config!()`). Cold knobs (`hot = false`) read `ENV` directly on every call.
- `overridable`: `true` if the knob can be overridden dynamically via `with_config` (`false` for compile-time preferences such as `:buffering` and `:precompile_workload`).
- `test_only`: `true` if gated behind the internal test-hook switch (`_with_test_hooks`).
- `category`: logical grouping used when rendering documentation.
- `doc`: concise description of behavior and defaults.
"""
struct KnobSpec
    name::Symbol
    env::Union{Nothing, String}
    env_aliases::Tuple{Vararg{String}}
    pref::Union{Nothing, String}
    type::Type
    default::Any
    parser::Union{Nothing, Symbol}
    modes::Tuple{Vararg{Symbol}}
    mode_aliases::Tuple{Vararg{Pair{Symbol, Symbol}}}
    hot::Bool
    overridable::Bool
    test_only::Bool
    category::Symbol
    doc::String
end

function KnobSpec(;
        name::Symbol,
        env::Union{Nothing, String} = nothing,
        env_aliases::Tuple{Vararg{String}} = (),
        pref::Union{Nothing, String} = nothing,
        type::Type = Any,
        default::Any = nothing,
        parser::Union{Nothing, Symbol} = nothing,
        modes::Tuple{Vararg{Symbol}} = (),
        mode_aliases::Tuple{Vararg{Pair{Symbol, Symbol}}} = (),
        hot::Bool = false,
        overridable::Bool = true,
        test_only::Bool = false,
        category::Symbol = :general,
        doc::String = "",
    )
    return KnobSpec(
        name, env, env_aliases, pref, type, default, parser, modes, mode_aliases,
        hot, overridable, test_only, category, doc,
    )
end

const _DEFAULT_KRYLOV_BASIS_RAM_FRACTION = 0.5
const _DEFAULT_KRYLOV_BASIS_HOST_FRACTION = 0.35
const _DEFAULT_STRIDED_BASIS_CHUNK_COLS = 1
const _DEFAULT_TRANSFER_CHUNKS = 8
const _DEFAULT_TRANSFER_MIN_BYTES = 1 << 20
const _DEFAULT_TRANSFER_VRAM_FRACTION = 0.5
const _DEFAULT_DERIVATIVE_CHUNKS = 8
const _DEFAULT_DERIVATIVE_MIN_BYTES = 1 << 20
const _DEFAULT_DERIVATIVE_VRAM_FRACTION = 0.25
const _DEFAULT_PREPARE_VRAM_FRACTION = 0.25
const _DEFAULT_PREPARE_RAM_FRACTION = 0.25
const _DEFAULT_TK_CACHE_TRIM_BYTES = 256 * 1024 * 1024
const _DEFAULT_TK_DEVICE_CACHE_TRIM_BYTES = 256 * 1024 * 1024
const _DEFAULT_CPU_BUFFER_TRIM_BYTES = 256 * 1024 * 1024
const _DEFAULT_CPU_BUFFER_TRIM_GLOBAL_BYTES = Int64(1024) * 1024 * 1024
const _DEFAULT_HOST_MALLOC_TRIM_GROWTH_BYTES = Int64(256 * 1024 * 1024)
const _DEFAULT_CUTENSOR_CACHE_BYTES = 256 * 1024 * 1024
const _DEFAULT_HOST_ENV_RESIDENT_FRACTION = 0.5
const _DEFAULT_HOST_ENV_MAX_PINNED_BYTES = 64 * 1024 * 1024

const KNOBS = KnobSpec[
    # -- Storage & Host Environments ------------------------------------------
    KnobSpec(;
        name = :buffering,
        pref = "buffering",
        type = Bool,
        default = true,
        parser = :bool,
        hot = false,
        overridable = false,
        category = :storage,
        doc = "Compile-time preference enabling dedicated CPU `BufferAllocator` scratch space for local updates. Restart Julia after changing via `Defaults.set_buffering!`.",
    ),
    KnobSpec(;
        name = :env_dir,
        env = "MPSKIT_ENV_DIR",
        pref = "envdir",
        type = String,
        default = "tempdir()",
        parser = :string,
        hot = false,
        category = :storage,
        doc = "Directory where `DiskStorage` and disk-backed `HostEnvStorage` / `MmapBasisSpec` create scratch files. Prefer a node-local disk (not `tmpfs`).",
    ),
    KnobSpec(;
        name = :env_storage,
        env = "MPSKIT_ENV_STORAGE",
        pref = "env_storage",
        type = Symbol,
        default = :disk,
        parser = :mode,
        modes = (:disk, :memory),
        hot = false,
        category = :storage,
        doc = "Default environment storage backend returned by `Defaults.environment_storage()` (`:disk` when supported, else `:memory`).",
    ),
    KnobSpec(;
        name = :env_eager_free,
        env = "MPSKIT_ENV_EAGER_FREE",
        pref = "env_eager_free",
        type = Bool,
        default = true,
        parser = :bool,
        hot = true,
        category = :storage,
        doc = "Whether device-backed `MemoryStorage` eagerly frees or overwrites replaced environment slot tensors in `setslot!` / `update_slot!`.",
    ),
    KnobSpec(;
        name = :host_env_disk,
        env = "MPSKIT_HOST_ENV_DISK",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :on, :off),
        mode_aliases = (Symbol("1") => :on, Symbol("true") => :on, :yes => :on, Symbol("0") => :off, Symbol("false") => :off, :no => :off),
        hot = false,
        category = :storage,
        doc = "Default `disk` setting for `HostEnvStorage`: `:auto` uses disk when `envdir` is explicitly configured on a non-`tmpfs` filesystem and `env_storage !== :memory`; `:on` forces disk; `:off` forces host RAM.",
    ),
    KnobSpec(;
        name = :host_env_drop_pages,
        env = "MPSKIT_HOST_ENV_DROP_PAGES",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :sync, :async, :off),
        mode_aliases = (Symbol("1") => :sync, Symbol("true") => :sync, :yes => :sync, :on => :sync, Symbol("0") => :off, Symbol("false") => :off, :no => :off),
        hot = true,
        category = :storage,
        doc = "Host page-cache eviction policy for disk-backed `HostEnvStorage` slots: `:auto` (LRU-budgeted `MADV_DONTNEED`), `:sync` (legacy per-access `msync(MS_SYNC)` + `MADV_PAGEOUT` + `MADV_DONTNEED`), `:async` (`MS_ASYNC` + `MADV_DONTNEED`), or `:off`.",
    ),
    KnobSpec(;
        name = :host_env_resident_fraction,
        env = "MPSKIT_HOST_ENV_RESIDENT_FRACTION",
        type = Float64,
        default = _DEFAULT_HOST_ENV_RESIDENT_FRACTION,
        parser = :float,
        hot = true,
        category = :storage,
        doc = "Fraction in `[0.0, 1.0]` of the host memory limit (minus pinned staging buffers) kept resident for disk-backed `HostEnvStorage` slots under `MPSKIT_HOST_ENV_DROP_PAGES=auto`.",
    ),
    KnobSpec(;
        name = :host_env_max_pinned_bytes,
        env = "MPSKIT_HOST_ENV_MAX_PINNED_BYTES",
        type = Int,
        default = "min(64 MiB, limit ÷ 512)",
        parser = :int,
        hot = false,
        category = :storage,
        doc = "Maximum byte size of each individual pinned staging buffer in `HostEnvStorage` (clamped to `limit ÷ 8`).",
    ),
    KnobSpec(;
        name = :host_env_register,
        env = "MPSKIT_HOST_ENV_REGISTER",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :on, :off),
        mode_aliases = (Symbol("1") => :on, Symbol("true") => :on, :yes => :on, Symbol("0") => :off, Symbol("false") => :off, :no => :off),
        hot = false,
        category = :storage,
        doc = "Controls lazy `cuMemHostRegister(PORTABLE)` direct DMA on heap-backed `HostEnvStorage` slots.",
    ),
    KnobSpec(;
        name = :host_env_max_registered_bytes,
        env = "MPSKIT_HOST_ENV_MAX_REGISTERED_BYTES",
        type = Int64,
        default = "min(limit ÷ 4, 64 GiB)",
        parser = :int,
        hot = false,
        category = :storage,
        doc = "Upper bound on total host bytes registered via `cuMemHostRegister(PORTABLE)` (clamped to `limit ÷ 2`).",
    ),
    KnobSpec(;
        name = :host_env_staging_threads,
        env = "MPSKIT_HOST_ENV_STAGING_THREADS",
        type = Int,
        default = "auto (1..16)",
        parser = :int,
        hot = false,
        category = :storage,
        doc = "Task count override for multithreaded pinned ping-pong H2D/D2H staging in `HostEnvStorage`.",
    ),

    # -- Krylov Basis & Scratch -----------------------------------------------
    KnobSpec(;
        name = :krylov_basis_storage,
        env = "MPSKIT_KRYLOV_BASIS_STORAGE",
        pref = "krylov_basis_storage",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :on, :off, :disk),
        mode_aliases = (Symbol("1") => :on, Symbol("true") => :on, :yes => :on, Symbol("0") => :off, Symbol("false") => :off, :no => :off),
        hot = true,
        category = :krylov,
        doc = "Storage-driven Krylov basis policy for environment solves: `:auto` (3-tier VRAM -> pinned host RAM -> disk), `:on` (always offload), `:disk` (force disk-backed), or `:off`.",
    ),
    KnobSpec(;
        name = :krylov_basis_ram_fraction,
        env = "MPSKIT_KRYLOV_BASIS_RAM_FRACTION",
        pref = "krylov_basis_ram_fraction",
        type = Float64,
        default = _DEFAULT_KRYLOV_BASIS_RAM_FRACTION,
        parser = :float,
        hot = false,
        category = :krylov,
        doc = "Fraction of available host RAM (cgroup/SLURM aware) above which `MPSKIT_KRYLOV_BASIS_STORAGE=auto` spills a host-staged GPU Krylov basis from pinned RAM to file-backed mmap.",
    ),
    KnobSpec(;
        name = :krylov_basis_host_fraction,
        env = "MPSKIT_KRYLOV_BASIS_HOST_FRACTION",
        pref = "krylov_basis_host_fraction",
        type = Float64,
        default = _DEFAULT_KRYLOV_BASIS_HOST_FRACTION,
        parser = :float,
        hot = false,
        category = :krylov,
        doc = "Fraction of free device VRAM above which `MPSKIT_KRYLOV_BASIS_STORAGE=auto` moves device-backed Krylov bases to `HostStagedBasisSpec`. `0` always stages; `Inf` disables.",
    ),
    KnobSpec(;
        name = :krylov_basis_pool_slots,
        env = "MPSKIT_KRYLOV_BASIS_POOL_SLOTS",
        pref = "krylov_basis_pool_slots",
        type = Int,
        default = 2,
        parser = :int,
        hot = false,
        category = :krylov,
        doc = "Device staging-ring slot count (`>= 2`) forwarded to `HostStagedBasisSpec` when host-staged Krylov bases are enabled on GPU.",
    ),
    KnobSpec(;
        name = :device_krylov_basis,
        env = "MPSKIT_DEVICE_KRYLOV_BASIS",
        pref = "device_krylov_basis",
        type = Symbol,
        default = :orthonormal,
        parser = :mode,
        modes = (:orthonormal, :strided),
        hot = false,
        category = :krylov,
        doc = "Default Krylov basis spec for device-backed environment solves when no explicit `basis` keyword is passed.",
    ),
    KnobSpec(;
        name = :strided_basis_chunk_cols,
        env = "MPSKIT_STRIDED_BASIS_CHUNK_COLS",
        pref = "strided_basis_chunk_cols",
        type = Int,
        default = _DEFAULT_STRIDED_BASIS_CHUNK_COLS,
        parser = :int,
        hot = false,
        category = :krylov,
        doc = "Column chunk width (`>= 0`; `0` = contiguous legacy layout) forwarded to `KrylovKit.StridedBasisSpec(; chunk_cols)` on device-backed states.",
    ),
    KnobSpec(;
        name = :krylov_scratch,
        env = "MPSKIT_KRYLOV_SCRATCH",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :off),
        hot = true,
        category = :krylov,
        doc = "Controls `BufferAllocator` scratch output wrapping (`ScratchOutputOperator`) inside `_with_krylov_context` (`:auto` or `:off`).",
    ),

    # -- Operator Preparation -------------------------------------------------
    KnobSpec(;
        name = :prepare,
        env = "MPSKIT_PREPARE",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :always, :never),
        mode_aliases = (:on => :always, :off => :never),
        hot = true,
        category = :prepare,
        doc = "Operator-preparation policy for local derivative operators (`AC`, `AC2`, `C`): `:auto` (budget-gated), `:always` (bypass budgets), or `:never` (skip preparation).",
    ),
    KnobSpec(;
        name = :prepare_vram_fraction,
        env = "MPSKIT_PREPARE_VRAM_FRACTION",
        type = Float64,
        default = _DEFAULT_PREPARE_VRAM_FRACTION,
        parser = :float,
        hot = true,
        category = :prepare,
        doc = "Fraction of free device VRAM allowed for prepared derivative operator intermediates under `MPSKIT_PREPARE=auto`.",
    ),
    KnobSpec(;
        name = :prepare_ram_fraction,
        env = "MPSKIT_PREPARE_RAM_FRACTION",
        type = Float64,
        default = _DEFAULT_PREPARE_RAM_FRACTION,
        parser = :float,
        hot = true,
        category = :prepare,
        doc = "Fraction of available host RAM allowed for prepared derivative operator intermediates under `MPSKIT_PREPARE=auto`.",
    ),

    # -- Blockwise Transfer & Derivative --------------------------------------
    KnobSpec(;
        name = :transfer_blockwise,
        env = "MPSKIT_TRANSFER_BLOCKWISE",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :always, :off),
        mode_aliases = (:on => :always,),
        hot = true,
        category = :blockwise,
        doc = "Blockwise MPO transfer policy: `:auto` (CPU unchanged; GPU chunks only when unchunked peak exceeds budget), `:always` (force chunking on CPU & GPU), or `:off`.",
    ),
    KnobSpec(;
        name = :transfer_chunks,
        env = "MPSKIT_TRANSFER_CHUNKS",
        type = Int,
        default = _DEFAULT_TRANSFER_CHUNKS,
        parser = :int,
        hot = false,
        category = :blockwise,
        doc = "Target outer-bond chunk count `K >= 1` for blockwise transfer applications under `:always` mode.",
    ),
    KnobSpec(;
        name = :transfer_min_bytes,
        env = "MPSKIT_TRANSFER_MIN_BYTES",
        type = Int,
        default = _DEFAULT_TRANSFER_MIN_BYTES,
        parser = :int,
        hot = false,
        category = :blockwise,
        doc = "Minimum input tensor size in bytes (`1 MiB`) before `:auto` blockwise transfer activates on GPU.",
    ),
    KnobSpec(;
        name = :transfer_blockwise_vram_fraction,
        env = "MPSKIT_TRANSFER_BLOCKWISE_VRAM_FRACTION",
        type = Float64,
        default = _DEFAULT_TRANSFER_VRAM_FRACTION,
        parser = :float,
        hot = false,
        category = :blockwise,
        doc = "Fraction of free device VRAM budgeted for unchunked vs chunked blockwise transfer under `:auto` mode.",
    ),
    KnobSpec(;
        name = :derivative_blockwise,
        env = "MPSKIT_DERIVATIVE_BLOCKWISE",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :on, :off),
        mode_aliases = (:always => :on,),
        hot = true,
        category = :blockwise,
        doc = "Blockwise unprepared MPO derivative policy: `:auto` (CPU unchanged; GPU chunks when peak exceeds budget), `:on` (force chunking), or `:off`.",
    ),
    KnobSpec(;
        name = :derivative_chunks,
        env = "MPSKIT_DERIVATIVE_CHUNKS",
        type = Int,
        default = _DEFAULT_DERIVATIVE_CHUNKS,
        parser = :int,
        hot = false,
        category = :blockwise,
        doc = "Target outer-bond chunk count `K >= 1` for blockwise derivative applications under `:on` mode.",
    ),
    KnobSpec(;
        name = :derivative_min_bytes,
        env = "MPSKIT_DERIVATIVE_MIN_BYTES",
        type = Int,
        default = _DEFAULT_DERIVATIVE_MIN_BYTES,
        parser = :int,
        hot = false,
        category = :blockwise,
        doc = "Minimum environment tensor size in bytes (`1 MiB`) before `:auto` blockwise derivative activates on GPU.",
    ),
    KnobSpec(;
        name = :derivative_blockwise_vram_fraction,
        env = "MPSKIT_DERIVATIVE_BLOCKWISE_VRAM_FRACTION",
        env_aliases = ("MPSKIT_DERIVATIVE_VRAM_FRACTION",),
        type = Float64,
        default = _DEFAULT_DERIVATIVE_VRAM_FRACTION,
        parser = :float,
        hot = false,
        category = :blockwise,
        doc = "Fraction of free device VRAM budgeted for unchunked vs chunked blockwise derivative execution under `:auto` mode. Legacy alias: `MPSKIT_DERIVATIVE_VRAM_FRACTION`.",
    ),

    # -- Host & TensorKit Memory Management -----------------------------------
    KnobSpec(;
        name = :cpu_buffer_trim,
        env = "MPSKIT_CPU_BUFFER_TRIM",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :off),
        hot = true,
        category = :memory,
        doc = "Controls releasing idle CPU `BufferAllocator` backing storage at phase boundaries when above threshold (`:auto` or `:off`).",
    ),
    KnobSpec(;
        name = :cpu_buffer_trim_bytes,
        env = "MPSKIT_CPU_BUFFER_TRIM_BYTES",
        type = Int,
        default = _DEFAULT_CPU_BUFFER_TRIM_BYTES,
        parser = :int,
        hot = true,
        category = :memory,
        doc = "Byte threshold (capped at `limit ÷ 50`) above which idle CPU `BufferAllocator` buffers are trimmed under `MPSKIT_CPU_BUFFER_TRIM=auto`.",
    ),
    KnobSpec(;
        name = :cpu_buffer_trim_global_bytes,
        env = "MPSKIT_CPU_BUFFER_TRIM_GLOBAL_BYTES",
        type = Int64,
        default = _DEFAULT_CPU_BUFFER_TRIM_GLOBAL_BYTES,
        parser = :int,
        hot = true,
        category = :memory,
        doc = "Process-wide retained idle byte budget (capped at `limit ÷ 20`, i.e. 5% of host/cgroup RAM) across all CPU `BufferAllocator` shells under `MPSKIT_CPU_BUFFER_TRIM=auto`; excess allocators are trimmed on release.",
    ),
    KnobSpec(;
        name = :cpu_temp_allocator,
        env = "MPSKIT_CPU_TEMP_ALLOCATOR",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :gc, :manual),
        hot = true,
        category = :memory,
        doc = "Selects CPU contraction-temporary allocator: `:auto` (default `BufferAllocator`/`ManualAllocator`), `:gc` (`DefaultAllocator`), or `:manual` (`ManualAllocator`).",
    ),
    KnobSpec(;
        name = :host_malloc_trim,
        env = "MPSKIT_HOST_MALLOC_TRIM",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :off),
        mode_aliases = (:on => :auto, Symbol("1") => :auto, Symbol("true") => :auto, :yes => :auto, Symbol("0") => :off, Symbol("false") => :off, :no => :off),
        hot = true,
        category = :memory,
        doc = "Controls gated Linux glibc `malloc_trim(0)` at major release/iteration boundaries (`:auto` enabled on Linux, or `:off`).",
    ),
    KnobSpec(;
        name = :host_malloc_trim_growth_bytes,
        env = "MPSKIT_HOST_MALLOC_TRIM_GROWTH_BYTES",
        type = Int64,
        default = _DEFAULT_HOST_MALLOC_TRIM_GROWTH_BYTES,
        parser = :int,
        hot = true,
        category = :memory,
        doc = "RSS growth threshold in bytes (capped at `limit ÷ 50`) triggering Linux `GC.gc(false)` + `malloc_trim(0)` under `MPSKIT_HOST_MALLOC_TRIM=auto`.",
    ),
    KnobSpec(;
        name = :tk_cache_trim,
        env = "MPSKIT_TK_CACHE_TRIM",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :off),
        hot = true,
        category = :memory,
        doc = "Controls automatic bounded trimming of TensorKit's KrylovKit weights cache and GPU device tree-transformer caches (`:auto` or `:off`).",
    ),
    KnobSpec(;
        name = :tk_cache_trim_bytes,
        env = "MPSKIT_TK_CACHE_TRIM_BYTES",
        type = Int,
        default = _DEFAULT_TK_CACHE_TRIM_BYTES,
        parser = :int,
        hot = false,
        category = :memory,
        doc = "Byte threshold (`256 MiB`) above which TensorKit's KrylovKit inner-product weights cache is cleared when `MPSKIT_TK_CACHE_TRIM=auto`.",
    ),
    KnobSpec(;
        name = :tk_device_cache_trim_bytes,
        env = "MPSKIT_TK_DEVICE_CACHE_TRIM_BYTES",
        type = Int,
        default = _DEFAULT_TK_DEVICE_CACHE_TRIM_BYTES,
        parser = :int,
        hot = false,
        category = :memory,
        doc = "Byte threshold (`256 MiB`) above which TensorKit's GPU device tree-transformer caches are cleared when `MPSKIT_TK_CACHE_TRIM=auto`.",
    ),
    KnobSpec(;
        name = :auto_reclaim,
        env = "MPSKIT_AUTO_RECLAIM",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :off),
        mode_aliases = (:on => :auto, Symbol("true") => :auto, Symbol("1") => :auto, Symbol("false") => :off, Symbol("0") => :off),
        hot = true,
        category = :memory,
        doc = "Controls lightweight per-round GPU cache/pool reclaim at the end of device-backed `changebonds`/`changebonds!` rounds (`:auto` or `:off`).",
    ),

    # -- Solver Policies ------------------------------------------------------
    KnobSpec(;
        name = :vumps_tol_schedule,
        env = "MPSKIT_VUMPS_TOL_SCHEDULE",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :legacy),
        hot = true,
        category = :solver,
        doc = "VUMPS subproblem tolerance schedule: `:auto` (damps coarse transient over-solving and skips redundant initial `recalculate!`) or `:legacy`.",
    ),
    KnobSpec(;
        name = :vumps_stagnation,
        env = "MPSKIT_VUMPS_STAGNATION",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :off),
        mode_aliases = (:on => :auto, Symbol("true") => :auto, Symbol("1") => :auto, Symbol("false") => :off, Symbol("0") => :off),
        hot = false,
        category = :solver,
        doc = "Default VUMPS stagnation detection and `GradientGrassmann(LBFGS(4))` escalation policy (`:auto` or `:off`).",
    ),

    # -- GPU Runtime & Linalg -------------------------------------------------
    KnobSpec(;
        name = :cuda_graph,
        env = "MPSKIT_CUDA_GRAPH",
        type = Bool,
        default = false,
        parser = :bool,
        hot = false,
        category = :gpu,
        doc = "Opt-in CUDA Graph capture inside `fixedpoint` and `integrate` for GPU operators.",
    ),
    KnobSpec(;
        name = :exact_svd_tol,
        env = "MPSKIT_EXACT_SVD_TOL",
        type = Float64,
        default = "1e-6 (F64) / 1e-4 (F32)",
        parser = :float,
        hot = true,
        category = :gpu,
        doc = "Singular-value tolerance threshold below which GPU SVD automatically switches from `TieredGPUSVD` to the machine-precision exact solver (`0` disables).",
    ),
    KnobSpec(;
        name = :gpu_fp64_mode,
        env = "MPSKIT_GPU_FP64_MODE",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :always, :low_fp64),
        hot = false,
        category = :gpu,
        doc = "Overrides the runtime GPU FP32/FP64 throughput probe: `:auto` (probe hardware), `:always` (ratio `1.0`), or `:low_fp64` (ratio `64.0`).",
    ),
    KnobSpec(;
        name = :cutensor_cache_bytes,
        env = "MPSKIT_CUTENSOR_CACHE_BYTES",
        type = Int,
        default = _DEFAULT_CUTENSOR_CACHE_BYTES,
        parser = :int,
        hot = false,
        category = :gpu,
        doc = "Maximum shared workspace byte size (`256 MiB`) for cached cuTENSOR contraction plans.",
    ),

    # -- Logging & Telemetry --------------------------------------------------
    KnobSpec(;
        name = :verbosity,
        env = "MPSKIT_VERBOSITY",
        type = Int,
        default = 1,
        parser = :int,
        hot = false,
        category = :logging,
        doc = "Default memory/sizing diagnostic verbosity level (honors task-local `with_verbosity` overrides).",
    ),
    KnobSpec(;
        name = :memlog,
        env = "MPSKIT_MEMLOG",
        type = Union{Bool, String},
        default = false,
        parser = :memlog,
        hot = true,
        category = :logging,
        doc = "Opt-in per-phase memory high-water logging and forced tier-decision logging (`false`, `true`, or path to a JSON-lines output file).",
    ),
    KnobSpec(;
        name = :memlog_host_breakdown,
        env = "MPSKIT_MEMLOG_HOST_BREAKDOWN",
        type = Symbol,
        default = :auto,
        parser = :mode,
        modes = (:auto, :all, :off),
        mode_aliases = (Symbol("1") => :all, Symbol("true") => :all, :yes => :all, :on => :all, Symbol("0") => :off, Symbol("false") => :off, :no => :off),
        hot = true,
        category = :logging,
        doc = "Controls emitting detailed `host_breakdown` records when `MPSKIT_MEMLOG` is active: `:auto` (major phases and OOM), `:all` (every phase), or `:off`.",
    ),

    # -- Precompilation -------------------------------------------------------
    KnobSpec(;
        name = :precompile_workload,
        pref = "precompile_workload",
        type = Union{Bool, String},
        default = :full,
        parser = :mode,
        modes = (:full, :full_trivial, :lean, :off),
        mode_aliases = (Symbol("true") => :full, Symbol("false") => :off),
        hot = false,
        overridable = false,
        category = :precompile,
        doc = "Compile-time preference controlling the `PrecompileTools` workload (`\"full\"` default, `\"full_trivial\"` = `\"full\"` plus `ComplexSpace(2)` `ComplexF64` `DMRG2`/`DMRG`/`VUMPS` [tradeoff: load ~12→25 s, `.so` ~258→502 MiB, `ComplexSpace` `ComplexF64` first calls ~35–147 s → <1 s and `TDVP` ~50→9 s], `\"lean\"` finite Hamiltonian/MPS/environments + expectation/SVD for faster dev precompilation, or `\"off\"`/`false`). Unknown values warn once and fall back to `\"lean\"`. Restart Julia after changing via `Preferences.set_preferences!(MPSKit, \"precompile_workload\" => ...)`.",
    ),

    # -- Internal / Test-Only Hooks -------------------------------------------
    KnobSpec(;
        name = :transfer_blockwise_vram_budget_bytes,
        env = "MPSKIT_TRANSFER_BLOCKWISE_VRAM_BUDGET_BYTES",
        type = Union{Nothing, Int64},
        default = nothing,
        parser = :int,
        hot = false,
        test_only = true,
        category = :internal,
        doc = "Test-only override forcing the free-VRAM budget (bytes) for blockwise transfer chunk selection and OOM-retry testing. Honored only inside `Defaults._with_test_hooks`.",
    ),
]

const _KNOB_BY_NAME = Dict{Symbol, KnobSpec}(k.name => k for k in KNOBS)
const _KNOB_BY_ENV = begin
    d = Dict{String, KnobSpec}()
    for k in KNOBS
        if k.env !== nothing
            d[k.env] = k
        end
        for a in k.env_aliases
            d[a] = k
        end
    end
    d
end

"""
    knob_spec(name::Symbol) -> Union{Nothing, KnobSpec}

Look up a [`KnobSpec`](@ref) entry by canonical knob name.
"""
knob_spec(name::Symbol)::Union{Nothing, KnobSpec} = get(_KNOB_BY_NAME, name, nothing)

"""
    knob_by_env(env::AbstractString) -> Union{Nothing, KnobSpec}

Look up a [`KnobSpec`](@ref) entry by primary environment variable name or alias.
"""
knob_by_env(env::AbstractString)::Union{Nothing, KnobSpec} = get(_KNOB_BY_ENV, String(env), nothing)

"""
    all_knob_env_vars() -> Set{String}

Return the set of all documented `MPSKIT_*` environment variable names (including aliases).
"""
all_knob_env_vars()::Set{String} = Set{String}(keys(_KNOB_BY_ENV))
