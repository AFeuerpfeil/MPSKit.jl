# [Environments](@id um_environments)

In many tensor network algorithms we encounter partially contracted tensor networks.
In DMRG for example, one needs to know the sum of all the Hamiltonian contributions left and right of the site that we want to optimize.
If you then optimize the neighboring site to the right, you only need to add one new contribution to the previous sum of Hamiltonian contributions.

This kind of information is stored in the environment objects.
The goal is that the user should preferably never have to deal with these objects, but being aware of the inner workings may allow you to write more efficient code.
That is why they are nonetheless included in the manual.

## Finite Environments

When you create a state and a Hamiltonian:

```julia
state = FiniteMPS(rand, ComplexF64, 20, ℂ^2, ℂ^10);
operator = nonsym_ising_ham();
```

an environment object can be created by calling
```julia
envs = environments(state, operator, state)
```

The partially contracted mpohamiltonian left of site i can then be queried using:

```julia
@time leftenv(envs, i, state)
```

This may take some time, but a subsequent call should be a lot quicker

```julia
@time leftenv(envs, i - 1, state)
```

Behind the scenes the `envs` stored all tensors it used to calculate leftenv (state.AL[1 .. i]) and when queried again, it checks if the tensors it previously used are identical (using ===). If so, it can simply return the previously stored results. If not, it will recalculate again. If you update a tensor in-place, the caches cannot know using === that the actual tensors have changed. If you do this, you have to call poison!(state,i).

As an optional argument, many algorithms allow you to pass in an environment object, and they also return an updated one. Therefore, for time evolution code, it is more efficient to give it the updated caches every time step, instead of letting it recalculate.

## Infinite Environments

Infinite Environments are very similar :
```julia
state = InfiniteMPS(ℂ^2, ℂ^10)
operator = transverse_field_ising()
envs = environments(state, operator, state)
```

There are also some notable differences. Infinite environments typically require solving linear problems or eigenvalue problems iteratively with finite precision. To find out what precision we used we can type:
```julia
(cache.tol,cache.maxiter)
```

To recalculate with a different precision :
```julia
cache.tol=1e-8;
recalculate!(cache,state)
```

Unlike their finite counterparts, recalculating is not done automatically. To get the environment for a different state one has to recalculate explicitly!
```julia
different_state = InfiniteMPS([ℂ^2],[ℂ^10]);
recalculate!(cache,different_state)
leftenv(cache,3,different_state)
```

## Environment solver defaults and `basis` precedence

`Defaults.alg_environments` accepts both `krylovdim` and `basis` keywords (defaulting to `nothing`
so `environment_alg` picks the device-appropriate default at solve time):

- **CPU states**: `krylovdim = Defaults.krylovdim` (`30`) and `basis = KrylovKit.OrthonormalBasisSpec()`
  (bit-identical default).
- **Device-backed (`CuArray`) states**: `krylovdim = Defaults.device_krylovdim` (`10`) and
  `basis = KrylovKit.OrthonormalBasisSpec()` by default (until KrylovKit `StridedBasis` VRAM fixes
  land). Opt in to `KrylovKit.StridedBasisSpec()` (single contiguous device buffer reused across
  GMRES restarts) with `MPSKIT_DEVICE_KRYLOV_BASIS=strided`,
  `MPSKit.Defaults.set_device_krylov_basis!(:strided)`, or an explicit
  `basis = KrylovKit.StridedBasisSpec()`. For non-flat / `BlockTensorMap` vectors where
  `KrylovKit.flatstorage(v) === nothing`, `StridedBasisSpec` automatically falls back to
  `OrthonormalBasis`.

`MPSKit.resolve_environment_solver` enforces the precedence:

1. Explicit `basis` passed via `alg_environments(; basis = ...)`, `environments(...; basis = ...)`,
   or a non-default basis on a concrete solver (e.g. `GMRES(; basis = StridedBasisSpec())`).
2. Storage-driven basis (`MmapBasisSpec` / `HostStagedBasisSpec`) when
   `MPSKIT_KRYLOV_BASIS_STORAGE=1` (opt-in; default `false`).
3. Device/CPU default (`OrthonormalBasisSpec()` by default on both CPU and device;
   `StridedBasisSpec()` on device when `MPSKIT_DEVICE_KRYLOV_BASIS=strided`).

When calling `find_groundstate` with `VUMPS`, pass `alg_environments = Defaults.alg_environments(; krylovdim = K, basis = B)`
so that every `recalculate!` rebuild inside VUMPS honors `K` and `B`. Passing `krylovdim` or `basis`
only to `environments(...; krylovdim = K, basis = B)` affects that initial call only.

## Storage-driven Krylov bases

For large environment solves, MPSKit provides two `KrylovKit.AbstractBasisSpec` implementations
that mirror its `EnvironmentStorage` hierarchy (`DiskStorage` → `MmapBasisSpec`, `HostEnvStorage`
on GPU → `HostStagedBasisSpec`, `MemoryStorage` → `OrthonormalBasisSpec`):

- `MPSKit.MmapBasisSpec(; dir = Defaults.envdir(), threshold = Defaults.environment_threshold, fallback = true)`:
  places the Krylov basis columns into a preallocated, memory-mapped `(n, maxdim)` scratch file
  backed by `MmapStorage(..., preallocate = true)` on host vectors. It falls back to
  `KrylovKit.OrthonormalBasisSpec()` when `!REFCOUNTED_MMAP`, `KrylovKit.flatstorage(v) === nothing`,
  `v` is device-backed / non-`DenseVector` / non-bits, `nbytes < threshold`, or (when
  `fallback = true`) allocation fails with `SystemError` / `Base.IOError` (with a one-time warning
  per directory). Copying or `deepcopy`ing a live `MmapBasis` under fallback returns a
  type-preserving heap-backed `MmapBasis` (and `basistransform!` falls back to a heap-backed buffer).
- `MPSKit.HostStagedBasisSpec(; threshold = Defaults.environment_threshold, pool_slots = 2, fallback = true)`:
  stores GPU Krylov basis columns for `TensorMap{<:CuVector}` / `GPUKrylovVec` in pinned host
  memory (`HostMemory`) with async device↔host transfers synchronized by `CuEvent` and a
  deterministic round-robin device staging ring of `pool_slots` slots (default `2`, matching the
  peak live `getindex` count of single-vector `GMRES`/`Arnoldi`/`Lanczos`/`GKL`/`GolubYe`
  recurrences; a vector returned by `getindex` remains valid until `pool_slots - 1` subsequent
  `getindex` calls, and `push!(b, ::KrylovKit.Block)` automatically grows the ring to at least
  `2 * length(blk) + 2` slots for block solvers). It falls back to `KrylovKit.OrthonormalBasisSpec()` on CPU vectors or
  when `MPSKitCUDAExt` is not loaded, for types other than `TensorMap{<:CuVector}` /
  `GPUKrylovVec`, for unsupported scalar or non-Euclidean inner products, during active CUDA graph
  capture, when `nbytes < threshold`, or on pinned-host allocation failure when `fallback = true`.

#### Memory and PCIe trade-off

For Krylov dimension `K` and one basis vector of size `v`:

- **Pinned host RAM**: `(K + 2)v` (an `(n, K + 1)` pinned host matrix plus one length-`n` pinned
  host staging vector, unswappable).
- **Device VRAM saved** vs. a device-resident basis: `(K - 1)v` at the default `pool_slots = 2`
  (in general `(K + 1 - pool_slots)v`).
- **PCIe traffic per GMRES step**: `<= 2v` (one D2H into `scratch_vec` during `orthogonalize!!`,
  direct host-side scaling into the next column during `pushscaled!`/`push!`, and reuse of the
  device copy of the normalized vector for the next matvec / `last(V)` without an extra H2D).
- **Recommended pairing**: pair `HostStagedBasisSpec` with `HostEnvStorage(; disk = true)` (and
  `MPSKIT_ENV_DIR` on a real node-local disk) so stored environment halves are backed by mmap
  scratch files rather than competing with the pinned Krylov basis for host RAM.

### Adaptive default (`auto`) and toggle

`MPSKIT_KRYLOV_BASIS_STORAGE` defaults to **`auto`** (active by default with no user code
changes) with a 3-tier policy for device-backed environment solves:

1. **Device basis** (`OrthonormalBasisSpec()`): when `(krylovdim + 1) * v <= host_fraction * free_vram`
   (default `MPSKIT_KRYLOV_BASIS_HOST_FRACTION=0.35`). CPU solves and small/medium GPU runs stay
   unchanged.
2. **Pinned host RAM** (`HostStagedBasisSpec(; disk = false)`): when the basis does not
   comfortably fit in VRAM and `(krylovdim + 2) * v <= ram_fraction * Sys.free_memory()`
   (default `MPSKIT_KRYLOV_BASIS_RAM_FRACTION=0.5`; tightened to `min(ram_fraction, 0.35)` when
   environments themselves use `HostEnvStorage(; disk = true)`).
3. **File-backed mmap** (`HostStagedBasisSpec(; disk = true)`): when host RAM is tight and
   `MPSKIT_ENV_DIR` is explicitly set (otherwise stays on pinned host RAM with a warning).

Explicit overrides:

- **`on` (`1`/`true`/`yes`/`on`)**: always attaches storage-driven bases (`MmapBasisSpec` for
  `DiskStorage`, `HostStagedBasisSpec(; disk = false)` for `HostEnvStorage` on GPU).
- **`disk`**: forces disk-backed `HostStagedBasisSpec(; disk = true)` for device solves (and
  `MmapBasisSpec` for CPU `DiskStorage`).
- **`off` (`0`/`false`/`no`/`off`)**: disables automatic storage-driven basis selection.

Any explicit `basis` specification passed by the user always takes precedence.

- Environment variable (highest precedence): `MPSKIT_KRYLOV_BASIS_STORAGE` (accepts `"auto"`,
  `"disk"`, `"true"`, `"false"`, `"1"`, `"0"`, `"yes"`, `"no"`, `"on"`, `"off"`, case-insensitive
  and trimmed).
- VRAM fraction threshold: `MPSKIT_KRYLOV_BASIS_HOST_FRACTION` (non-negative `Float64`, default
  `0.35`; preference key `"krylov_basis_host_fraction"`, runtime getter/setter
  `MPSKit.Defaults.krylov_basis_host_fraction()` / `MPSKit.Defaults.set_krylov_basis_host_fraction!`).
- Host RAM fraction threshold: `MPSKIT_KRYLOV_BASIS_RAM_FRACTION` (non-negative `Float64`, default
  `0.5`; preference key `"krylov_basis_ram_fraction"`, runtime getter/setter
  `MPSKit.Defaults.krylov_basis_ram_fraction()` / `MPSKit.Defaults.set_krylov_basis_ram_fraction!`).
- Disk-backed options on `HostStagedBasisSpec`: `disk::Bool = false`, `dir = Defaults.envdir()`,
  `orth::Symbol = :host` (`:host` streams mmap columns with host BLAS-2 `gemv`; `:device` streams
  column chunks of `chunk_bytes`, default `2v`, H2D for device `gemv` — rarely faster than `:host`
  unless PCIe bandwidth meets or exceeds host DRAM-mmap bandwidth).
- Preference key: `"krylov_basis_storage"` in `LocalPreferences.toml` (accepts `"auto"`, `"disk"`,
  `Bool`, or the same `String` forms; invalid values throw an `ArgumentError`).
- Runtime getter/setter: `MPSKit.Defaults.krylov_basis_storage_mode()` (`:auto`/`:on`/`:off`/`:disk`)
  and `MPSKit.Defaults.set_krylov_basis_storage!(mode)`. `MPSKit.Defaults.krylov_basis_storage()`
  returns `true` only when the mode is `:on`.
- Staging ring size: `MPSKIT_KRYLOV_BASIS_POOL_SLOTS` (integer `>= 2`, default `2`; preference
  key `"krylov_basis_pool_slots"`, runtime getter/setter
  `MPSKit.Defaults.krylov_basis_pool_slots()` / `MPSKit.Defaults.set_krylov_basis_pool_slots!`),
  forwarded to `HostStagedBasisSpec(; threshold, pool_slots, fallback, disk, dir, orth, chunk_bytes)`.

## `HostEnvStorage` disk backing (`MPSKIT_HOST_ENV_DISK`)

`MPSKit.HostEnvStorage()` keeps environment slots in host memory while staging at most two
active sites on the GPU. Its `disk` keyword defaults via the `MPSKIT_HOST_ENV_DISK` environment
variable (default `"auto"`):

- **`"auto"` (default when unset or empty)**: selects `disk = true` (`DiskStorage` mmap under
  `Defaults.envdir()`) whenever `MPSKIT_ENV_DIR` is explicitly set in `ENV` (and refcounted mmap
  is supported), and stays heap-backed (`disk = false`) otherwise.
- **`"1"` / `"true"` / `"yes"` / `"on"`**: always selects `disk = true` under `Defaults.envdir()`.
- **`"0"` / `"false"` / `"no"` / `"off"`**: always selects `disk = false` (memory-backed even when
  `MPSKIT_ENV_DIR` is set).
- An explicit `HostEnvStorage(; disk = ...)` keyword always overrides `MPSKIT_HOST_ENV_DISK`;
  invalid non-empty environment values throw an `ArgumentError`.

When disk-backed host environments are active, point `MPSKIT_ENV_DIR` to a **node-local SSD**
rather than a RAM-backed `tmpfs` or a network filesystem (such as Ceph/NFS). Note that Linux OS
mmap page-cache pages still count towards process RSS (`VmRSS` / cgroup file cache) until
reclaimed by the kernel under memory pressure.

### Reading host RSS with disk-backed slots

Disk-backed slots are `MAP_SHARED` file mappings. Pages that were read or written stay resident as
**file-backed page cache** and show up in `VmRSS`, `/usr/bin/time -v` "Maximum resident set size" and
the RSS high-water mark, although the kernel can drop clean pages (and write back dirty ones) under
memory pressure. A large RSS with disk-backed slots is therefore mostly reclaimable cache, not a leak.

To see the split, set `MPSKIT_MEMLOG=1 MPSKIT_MEMLOG_HOST_BREAKDOWN=1` and read the
`MEMLOG host_breakdown` records:

- `host_anon_bytes` (anonymous heap, pinned buffers, Krylov bases): memory that is not reclaimable;
  this is the number to budget for.
- `host_file_rss_bytes` (file-backed resident pages): reclaimable page cache. With disk-backed slots it
  roughly equals `host_slot_disk_resident_bytes`, the resident part of the `host_slot_disk_bytes` slot
  files.
- `pinned_pool_bytes`, `registered_host_bytes`, `krylov_basis_host_bytes`, `prepared_op_host_bytes`,
  and `malloc_*`: the main contributors to the anonymous part.

To cap the resident cache:

- Run under a cgroup memory limit (e.g. SLURM `--mem`). `Defaults._host_memory_limit_bytes()` reads the
  limit, and under `MPSKIT_HOST_ENV_DROP_PAGES=auto` (the default) MPSKit keeps a resident budget of
  `MPSKIT_HOST_ENV_RESIDENT_FRACTION` (default `0.5`) of that limit, minus pinned staging buffers.
  Least-recently-used slots beyond the budget are released with `MADV_DONTNEED` (`MADV_PAGEOUT` if usage
  is still over budget, `msync(MS_SYNC)` only above 90% of `memory.max`). Slots that are read in the
  current sweep are never dropped. The kernel also reclaims cache by itself at the cgroup limit.
- When `envdir` is on a network or FUSE file system (Ceph, NFS, Lustre, ...), `auto` does not issue
  `MADV_DONTNEED` unless the cgroup is near its limit, because every re-read of a dropped page would
  cost a network or FUSE round trip. `MPSKIT_HOST_ENV_DROP_PAGES=off` never releases pages (the kernel
  still reclaims at the cgroup limit). `sync` and `async` release pages on every access and are only
  suitable on a node-local disk.

## Device `MemoryStorage` slot lifetime

On device-backed states (e.g. `CuArray`), [`MPSKit.MemoryStorage`](@ref) adopts the same tensor
lifetime contract as [`MPSKit.HostEnvStorage`](@ref): tensors returned by `leftenv`, `rightenv`,
or direct `GLs`/`GRs` indexing are valid only until the next mutating operation on that
environments object (`recalculate!`, `leftenv`/`rightenv` after a state change, `changebonds!`, or
`release_environments!`). Replacing a slot via `setslot!`/`update_slot!` writes in place when
compatible or eagerly frees the unaliased previous GPU tensor to avoid holding two environment sets
in VRAM at once. Likewise, `InfiniteEnvironments(GLs, GRs, ::MemoryStorage)` takes ownership of the
device tensors passed to the constructor on device-backed states (they may be overwritten in place
or eagerly freed on subsequent mutations or `release_environments!`). Copy a returned or supplied
tensor explicitly if it must outlive a subsequent mutation, or
set `MPSKIT_ENV_EAGER_FREE=false` (preference `"env_eager_free"`) to revert to plain rebinding.
CPU `MemoryStorage` never frees or mutates replaced slots in place.

### Recommendation and limitations

- **Orthogonalizer**: prefer `orth = ClassicalGramSchmidt2()` with `MmapBasisSpec` or
  `HostStagedBasisSpec` to minimize repeated column passes and host↔device transfers.
- **Not fork-safe**: memory-mapped Krylov bases (`MmapBasis`) are not fork-safe; do not call
  `fork()` while an `MmapBasis` is live.
- **`tmpfs` warning**: `dir` should reside on a real, preferably node-local disk. A RAM-backed
  `tmpfs`/`ramfs` (such as `/tmp` on many Linux systems) provides no memory relief; a one-time
  warning is logged when `dir` is detected to be on `tmpfs`/`ramfs`.
- **`Float64` accumulation on `HostStagedBasis`**: reductions for `Float32`/`ComplexF32` vectors
  are accumulated in `Float64` on the pinned host matrix.
