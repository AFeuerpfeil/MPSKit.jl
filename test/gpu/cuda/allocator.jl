using Test, TestExtras
using CUDA, cuTENSOR
using MPSKit

const ArrType = CuArray
const expected_serial_allocator = MPSKit.Defaults.buffering ?
    MPSKit.BufferAllocator{CuArray{UInt8, 1, CUDA.DeviceMemory}} : MPSKit.DefaultAllocator

@testset "CUDA allocator" begin
    include(joinpath(@__DIR__, "..", "..", "setup", "gpu_allocator.jl"))
end
