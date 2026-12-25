# Float64-accumulated norm² helpers for overflow-safe expectation value normalization
# (e.g. Float32 states with |x| > 1.84e19 where `abs2(Float32(x))` overflows).
@inline _abs2_f64(x::Number) = abs2(x isa Complex ? ComplexF64(x) : Float64(x))
@inline _is_host_array(x::HostStorage) = true
@inline _is_host_array(x::SubArray) = _is_host_array(parent(x))
@inline _is_host_array(x::Base.ReshapedArray) = _is_host_array(parent(x))
@inline _is_host_array(x) = false
@inline function _block_norm2_f64(b::AbstractArray)
    return _is_host_array(b) ? mapreduce(_abs2_f64, +, b; init = 0.0) : Float64(LinearAlgebra.norm(b))^2
end
function _tensor_norm2_f64(t::TensorMap)
    TensorKit.InnerProductStyle(spacetype(t)) === TensorKit.EuclideanInnerProduct() ||
        return Float64(LinearAlgebra.norm(t))^2
    acc = 0.0
    TensorKit._foreachblock(t) do c, (b,)
        acc += Float64(dim(c)) * _block_norm2_f64(b)
    end
    return acc
end
function _tensor_norm2_f64(t::AbstractBlockTensorMap)
    TensorKit.InnerProductStyle(spacetype(t)) === TensorKit.EuclideanInnerProduct() ||
        return Float64(LinearAlgebra.norm(t))^2
    acc = 0.0
    for b in nonzero_values(t)
        acc += _tensor_norm2_f64(b)
    end
    return acc
end
_tensor_norm2_f64(t) = Float64(LinearAlgebra.norm(t))^2

function _mps_norm2_f64(ψ::FiniteMPS)
    c = ψ.center
    t = isinteger(c) ? ψ.AC[Int(c)] : ψ.C[Int(c - 1 / 2)]
    return _tensor_norm2_f64(t)
end
_mps_norm2_f64(ψ::InfiniteMPS) = _tensor_norm2_f64(ψ.AC[1])
_mps_norm2_f64(ψ::WindowMPS) = _mps_norm2_f64(ψ.window)
_mps_norm2_f64(ψ::AbstractMPS) = Float64(LinearAlgebra.norm(ψ))^2

@inline function _normalize_expval(E::Number, ψ::AbstractMPS)
    n2 = _mps_norm2_f64(ψ)
    E64 = E isa Complex ? Complex{Float64}(E) : Float64(E)
    return oftype(E, E64 / n2)
end
