using Test, TestExtras
using CUDA, cuTENSOR, TensorOperations
using MPSKit

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

const ArrType = CuArray
const expected_serial_allocator = TensorOperations.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}
const expected_dynamic_allocator = TensorOperations.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}

@testset "CUDA allocator" begin
    include(joinpath(@__DIR__, "..", "..", "setup", "gpu_allocator.jl"))
end
