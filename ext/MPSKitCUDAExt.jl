module MPSKitCUDAExt

using MPSKit
using CUDA
using TensorOperations

if MPSKit.Defaults.buffering
    function MPSKit.default_allocator(
            ::Type{<:CuArray{<:Any, 1, M}}, ::MPSKit.SerialScheduler
        ) where {M}
        return TensorOperations.CUDABufferAllocator(; memory = M)
    end
end

end
