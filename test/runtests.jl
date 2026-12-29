using ParallelTestRunner
using MPSKit
using Pkg

Pkg.precompile()

# Start with autodiscovered tests
testsuite = find_tests(@__DIR__)

# remove setup code and add as init
filter!(!(startswith("setup") ∘ first), testsuite)

# only run CUDA if on buildkite
is_buildkite = get(ENV, "BUILDKITE", "false") == "true"
is_buildkite && filter!(startswith("gpu") ∘ first, testsuite)

# only run CUDA if available; gate cuTENSOR-dependent files separately
using CUDA
const _has_cutensor = try
    @eval using cuTENSOR
    Base.invokelatest(() -> cuTENSOR.functional())
catch
    false
end
if !CUDA.functional()
    filter!(!(startswith("gpu/cuda") ∘ first), testsuite)
elseif !_has_cutensor
    const _cutensor_cuda_tests = Set((
        "gpu/cuda/allocator_gpu",
        "gpu/cuda/allocator_release",
        "gpu/cuda/apply_buffered_oom_retry",
        "gpu/cuda/blockview_refcount",
        "gpu/cuda/blockwise_derivative_gpu",
        "gpu/cuda/blockwise_transfer_gpu",
        "gpu/cuda/changebonds_m12",
        "gpu/cuda/cu_adapt",
        "gpu/cuda/device_cache_trim",
        "gpu/cuda/eager_free_gpu",
        "gpu/cuda/env_liveset",
        "gpu/cuda/env_peak",
        "gpu/cuda/env_slots_gpu",
        "gpu/cuda/graph_capture",
        "gpu/cuda/grouped_gemm",
        "gpu/cuda/host_env_storage_algorithms",
        "gpu/cuda/host_env_storage_concurrency",
        "gpu/cuda/host_env_storage_core",
        "gpu/cuda/host_env_storage_reclaim_prefetch",
        "gpu/cuda/host_env_storage_vram_infinite",
        "gpu/cuda/host_staging_throughput",
        "gpu/cuda/krylov_vec",
        "gpu/cuda/memory_phases",
        "gpu/cuda/operators",
        "gpu/cuda/prepare_optout_gpu",
        "gpu/cuda/prepare_peak_gpu",
        "gpu/cuda/qp_excitations",
        "gpu/cuda/reclaim_device_memory",
        "gpu/cuda/residency_gpu",
        "gpu/cuda/residency_peak",
        "gpu/cuda/states",
        "gpu/cuda/transfer_device_helpers",
        "gpu/cuda/vumps_stagnation_gpu",
    ))
    filter!(((k, _),) -> !(k in _cutensor_cuda_tests), testsuite)
end

# only run AMDGPU if available
using AMDGPU

AMDGPU.functional() ||
    filter!(!(startswith("gpu/rocm") ∘ first), testsuite)


# parse arguments
args = parse_args(ARGS; custom = ["fast"])
fast = !isnothing(args.custom["fast"])

setup_path = joinpath(@__DIR__, "setup", "testsetup.jl")
init_worker_code = quote
    include($setup_path)
    using .TestSetup
    const fast_tests = $fast
end
const init_code = quote
    using ..TestSetup
    const fast_tests = $fast
end

ParallelTestRunner.runtests(MPSKit, args; testsuite, init_worker_code, init_code)
