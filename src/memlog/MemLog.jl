"""
    module MemLog

Opt-in per-phase memory high-water logging (E11) and once-per-solve tier decision logging (E3).
Zero-allocation fast path when `Defaults.memlog_enabled()` is `false`.
"""
module MemLog

using Base.Libc: Libdl
using TensorKit: TensorMap
using BlockTensorKit: BlockTensorKit, AbstractBlockTensorMap
import ..MPSKit
using ..MPSKit: Defaults

include("proc.jl")
include("json.jl")
include("logging.jl")

end
