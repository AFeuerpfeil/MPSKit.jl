module MPSKit

# Public API
# ----------
# utility:
export PeriodicArray, PeriodicVector, PeriodicMatrix
export WindowArray
export left_virtualspace, right_virtualspace, physicalspace
export braille

# states:
export FiniteMPS
export InfiniteMPS
export WindowMPS
export MultilineMPS, InfiniteMultilineMPS, FiniteMultilineMPS
export QP, LeftGaugedQP, RightGaugedQP

# operators:
export AbstractMPO
export MPO, FiniteMPO, InfiniteMPO
export JordanMPOTensor
export MPOHamiltonian, FiniteMPOHamiltonian, InfiniteMPOHamiltonian, WindowMPOHamiltonian
export MultilineMPO, InfiniteMultilineMPO, FiniteMultilineMPO
export UntimedOperator, TimedOperator, MultipliedOperator, LazySum

# environments:
export environments
export leftenv, rightenv

# algorithms:
export find_groundstate, find_groundstate!
export leading_boundary
export approximate, approximate!
export VUMPS, AcceleratedVUMPS, ToleranceSchedule, VOMPS, DMRG, DMRG2, IDMRG, IDMRG2, GradientGrassmann
export excitations
export FiniteExcited, QuasiparticleAnsatz, ChepigaAnsatz, ChepigaAnsatz2
export time_evolve, timestep, timestep!, make_time_mpo
export AlgorithmInfo, convergence_measure
export TDVP, TDVP2, BUG, WI, WII, TaylorCluster, ClusterExpansion
export changebonds, changebonds!
export VUMPSSvdCut, OptimalExpand, SvdCut, RandExpand, SketchedExpand, SVD3SExpand
export NoiseSchedule, FunctionalSchedule, ExponentialDecay, Warmup, DMRG3S
export Zipup
export propagator
export DynamicalDMRG, NaiveInvert, Jeckelmann
export linear_solve, linear_solve!
export DMRGSolve, DMRGSolve2, Galerkin, LeastSquares
export exact_diagonalization, fidelity_susceptibility

# toolbox:
export expectation_value, leading_eigenvalue, correlator, variance
export correlation_length, marek_gap, transfer_spectrum
export entropy, entanglement_spectrum
export open_boundary_conditions, periodic_boundary_conditions
export entanglementplot, transferplot
export entanglement_plot, entanglement_plot!, transfer_plot, transfer_plot!
export r_LL, l_LL, r_RR, l_RR, r_RL, r_LR, l_RL, l_LR # TODO: rename

# unexported
using Compat: @compat
@compat public DynamicTols, DynamicTol, AdaptiveKrylov
@compat public VERBOSE_NONE, VERBOSE_WARN, VERBOSE_CONV, VERBOSE_ITER, VERBOSE_ALL
@compat public IterLog, loginit!, logiter!, logfinish!, logcancel!
@compat public @log_initialization, @log_iteration, @log_convergence, @log_nonconvergence
@compat public default_allocator
@compat public graph_captured_operator, release!, cached_cutensor_backend
@compat public EnvironmentStorage, MemoryStorage, DiskStorage, HostEnvStorage
@compat public default_tmpdir_path, set_default_tmpdir_path!
@compat public MmapBasisSpec, HostStagedBasisSpec
@compat public TieredGPUSVD, TieredGPUQR, reclaim_gpu_caches!, reclaim_device_memory!, gpu_fp32_to_fp64_ratio
@compat public AbstractDeviceBackend, HostBackend, device_backend, active_device_backend, is_device
@compat public device_free!, device_reclaim!, device_reclaim_caches!, device_reclaim_pool!, device_free_bytes, device_sync!, is_capturing
@compat public reload_config!, with_config, MemLog
@compat public VUMPSStagnation

# Imports
# -------
using TensorKit
using TensorKit: BraidingTensor, promote_storagetype, similarstoragetype
using TensorKit: TupleTools as TT
using MatrixAlgebraKit
using MatrixAlgebraKit: TruncationStrategy
using BlockTensorKit
using BlockTensorKit: TensorMapSumSpace
using TensorOperations
using TensorOperations: AbstractBackend, DefaultBackend, DefaultAllocator, BufferAllocator,
    ManualAllocator, allocator_checkpoint!, allocator_reset!
using KrylovKit
using KrylovKit: KrylovAlgorithm
using OptimKit
using Base.Threads
using Base.Iterators
using VectorInterface
using Accessors
using HalfIntegers
using DocStringExtensions
using Mmap: Mmap
using Serialization: Serialization, AbstractSerializer

using LinearAlgebra: diag, Diagonal
using LinearAlgebra: LinearAlgebra
using Random
using Base: @kwdef, @propagate_inbounds
using LoggingExtras
using OhMyThreads: OhMyThreads, Scheduler, SerialScheduler, DynamicScheduler, StaticScheduler, GreedyScheduler
using PrecompileTools: @setup_workload, @compile_workload
using TimerOutputs: TimerOutput, NoTimerOutput, @timeit, timeit, print_timer

# Includes
# --------
include("algorithms/algorithm.jl")

"""
    AbstractMPSOperator

Abstract supertype for local effective and transfer operators defined by `MPSKit`
(such as [`DerivativeOperator`](@ref) and [`AbstractTransferMatrix`](@ref)).
"""
abstract type AbstractMPSOperator end

"""
    DerivativeOperator <: AbstractMPSOperator

Abstract supertype for derivative operators acting on MPS. These operators are used to represent
the effective local operators obtained from taking the partial derivative of an MPS-MPO-MPS sandwich.
"""
abstract type DerivativeOperator <: AbstractMPSOperator end

"""
    AbstractTransferMatrix <: AbstractMPSOperator

Abstract supertype for transfer matrices acting on MPS boundary vectors.
"""
abstract type AbstractTransferMatrix <: AbstractMPSOperator end

# submodules
include("utility/dynamictols.jl")
using .DynamicTols

include("config/defaults.jl")
using .Defaults: VERBOSE_NONE, VERBOSE_WARN, VERBOSE_CONV, VERBOSE_ITER, VERBOSE_ALL, reload_config!, with_config

# Config-inheriting wrappers around `OhMyThreads.tforeach` / `tmap` / `tmap!` so task-local
# `with_config` overrides propagate identically to 1-thread and N-thread worker tasks across
# Julia 1.10–1.13 (zero overhead when no `with_config` block is active).
@noinline function _tforeach_inherited(f::F, A, cfg::Dict{Symbol, Any}; kwargs...) where {F}
    return OhMyThreads.tforeach(Defaults._InheritedConfigFunc{F}(f, cfg), A; kwargs...)
end
@inline function tforeach(f::F, A; kwargs...) where {F}
    cfg = Defaults._capture_config()
    cfg === nothing && return OhMyThreads.tforeach(f, A; kwargs...)
    return _tforeach_inherited(f, A, cfg; kwargs...)
end
@noinline function _tmap_inherited(f::F, cfg::Dict{Symbol, Any}, args...; kwargs...) where {F}
    return OhMyThreads.tmap(Defaults._InheritedConfigFunc{F}(f, cfg), args...; kwargs...)
end
@inline function tmap(f::F, args...; kwargs...) where {F}
    cfg = Defaults._capture_config()
    cfg === nothing && return OhMyThreads.tmap(f, args...; kwargs...)
    return _tmap_inherited(f, cfg, args...; kwargs...)
end
@noinline function _tmap!_inherited(f::F, dest, cfg::Dict{Symbol, Any}, args...; kwargs...) where {F}
    return OhMyThreads.tmap!(Defaults._InheritedConfigFunc{F}(f, cfg), dest, args...; kwargs...)
end
@inline function tmap!(f::F, dest, args...; kwargs...) where {F}
    cfg = Defaults._capture_config()
    cfg === nothing && return OhMyThreads.tmap!(f, dest, args...; kwargs...)
    return _tmap!_inherited(f, dest, cfg, args...; kwargs...)
end
include("device_interface.jl")
include("utility/gpu_linalg.jl")
include("utility/allocator.jl")
include("utility/eager_free.jl")
include("utility/logging.jl")
using .IterativeLoggers
include("memlog/MemLog.jl")
using .MemLog: _MEMLOG_LOCK, _DECISION_LOG_LOCK, _DECISION_LOG_GLOBAL,
    _DECISION_LOG_GLOBAL_CAP, _LAST_MEMLOG_INFO, _MALLINFO2_SYM,
    _gpu_memlog_available, _gpu_memlog_reset_hwm!, _gpu_memlog_snapshot,
    _gpu_memlog_clear_oom_snapshot!, _gpu_memlog_take_oom_snapshot!,
    _gpu_memlog_stage_stats, _gpu_memlog_host_breakdown,
    _is_oom_error, _oom_requested_bytes, _memlog_innermost_callsite,
    _effective_verbosity, _with_verbosity_hint, _tier_log_enabled,
    _with_decision_log_scope, _reset_decision_log!, _should_log_decision,
    _read_proc_status_bytes, _read_glibc_mallinfo2, _read_proc_smaps_anon_bytes,
    _mmap_registry_total_bytes, _collect_host_breakdown,
    _HOST_BREAKDOWN_MAJOR_PHASES, _CACHE_HOST_BREAKDOWN, _host_breakdown_mode,
    _should_emit_host_breakdown, _emit_host_breakdown_event,
    _json_escape, _json_write_val, _append_memlog_json,
    _memlog_tensor_bytes, _memlog_v_bytes, _compute_stage_delta,
    _emit_memlog_event, _with_memlog_active, _with_memlog,
    with_phase, @phase,
    _emit_tier_decision, _log_tier_decision
include("utility/oom_retry.jl")
include("utility/iterativesolvers.jl")
include("utility/algorithminfo.jl")

include("utility/styles.jl")
include("utility/periodicarray.jl")
include("utility/windowarray.jl")
include("utility/multiline.jl")
include("utility/utility.jl") # random utility functions
include("utility/plotting.jl")
include("utility/linearcombination.jl")

# maybe we should introduce an abstract state type
include("states/abstractmps.jl")
include("states/infinitemps.jl")
include("states/finitemps.jl")
include("states/multilinemps.jl")
include("states/windowmps.jl")
include("states/orthoview.jl")
include("states/quasiparticle_state.jl")
include("states/ortho.jl")
include("utility/norm2_f64.jl")

include("operators/abstractmpo.jl")
include("operators/mpo.jl")
include("operators/jordanmpotensor.jl")
include("operators/mpohamiltonian.jl") # the mpohamiltonian objects
include("operators/windowhamiltonian.jl")
include("operators/ortho.jl")
include("operators/multilinempo.jl")
include("operators/projection.jl")
include("operators/timedependence.jl")
include("operators/multipliedoperator.jl")
include("operators/lazysum.jl")

include("transfermatrix/transfermatrix.jl")
include("transfermatrix/transfer.jl")

include("environments/storage/mmap.jl")
include("environments/storage/types.jl")
include("environments/storage/config_accessors.jl")
include("environments/storage/serialization.jl")
include("environments/storage/page_lru.jl")
include("environments/storage/compact.jl")
include("environments/storage/logging.jl")
include("environments/storage/slots.jl")
include("environments/storage/hooks.jl")
include("environments/krylov_basis/specs.jl")
include("environments/krylov_basis/mmap_basis.jl")
include("environments/krylov_basis/qp_flat.jl")
include("environments/abstract_envs.jl")
include("environments/finite_envs.jl")
include("environments/infinite_envs.jl")
include("environments/multiline_envs.jl")
include("environments/qp_envs.jl")
include("environments/multiple_envs.jl")
include("environments/lazylincocache.jl")

include("algorithms/fixedpoint.jl")
include("algorithms/derivatives/derivatives.jl")
include("algorithms/derivatives/mpo_derivatives.jl")
include("algorithms/derivatives/hamiltonian_derivatives.jl")
include("algorithms/derivatives/projection_derivatives.jl")
include("algorithms/krylov_dispatch.jl")
include("algorithms/expval.jl")
include("algorithms/toolbox.jl")
include("algorithms/transfer_spectrum.jl")
include("algorithms/grassmann.jl")
include("algorithms/correlators.jl")

include("algorithms/changebonds/changebonds.jl")
include("algorithms/changebonds/optimalexpand.jl")
include("algorithms/changebonds/vumpssvd.jl")
include("algorithms/changebonds/svdcut.jl")
include("algorithms/changebonds/randexpand.jl")
include("algorithms/changebonds/twopass.jl")
include("algorithms/changebonds/sketchedexpand.jl")
include("algorithms/changebonds/svd3sexpand.jl")

include("algorithms/post_expand/post_expand.jl")
include("algorithms/post_expand/dmrg3s.jl")

include("algorithms/timestep/tdvp.jl")
include("algorithms/timestep/bug.jl")
include("algorithms/timestep/taylorcluster.jl")
include("algorithms/timestep/wii.jl")
include("algorithms/timestep/clusterexpansion.jl")
include("algorithms/timestep/integrators.jl")
include("algorithms/timestep/time_evolve.jl")

include("algorithms/groundstate/vumps.jl")
include("algorithms/groundstate/vumps_accel.jl")
include("algorithms/groundstate/idmrg.jl")
include("algorithms/groundstate/dmrg.jl")
include("algorithms/groundstate/gradient_grassmann.jl")
include("algorithms/groundstate/find_groundstate.jl")

include("algorithms/propagator/corvector.jl")

include("algorithms/excitation/excitations.jl")
include("algorithms/excitation/quasiparticleexcitation.jl")
include("algorithms/excitation/dmrgexcitation.jl")
include("algorithms/excitation/chepigaansatz.jl")
include("algorithms/excitation/exci_transfer_system.jl")

include("algorithms/statmech/leading_boundary.jl")
include("algorithms/statmech/vomps.jl")
include("algorithms/statmech/gradient_grassmann.jl")
include("algorithms/statmech/idmrg.jl")

include("algorithms/fidelity_susceptibility.jl")

include("algorithms/approximate/approximate.jl")
include("algorithms/approximate/zipup.jl")
include("algorithms/approximate/vomps.jl")
include("algorithms/approximate/fvomps.jl")
include("algorithms/approximate/idmrg.jl")

include("algorithms/ED.jl")

include("algorithms/unionalg.jl")

include("algorithms/linear_solve/linear_solve.jl")
include("algorithms/linear_solve/flinear_solve.jl")

include("utility/show.jl")

include("precompile.jl")

function __init__()
    Defaults.reload_config!()
    Defaults.set_scheduler!()
    return nothing
end

end
