struct LinearCombination{O <: Tuple, C <: Tuple}
    opps::O
    coeffs::C
end

_linco_mul(os::Tuple{Any}, cs::Tuple{Any}, v) = cs[1] * (os[1] * v)
_linco_mul(os::Tuple, cs::Tuple, v) = cs[1] * (os[1] * v) + _linco_mul(Base.tail(os), Base.tail(cs), v)
_linco_call(os::Tuple{Any}, cs::Tuple{Any}, v) = cs[1] * os[1](v)
_linco_call(os::Tuple, cs::Tuple, v) = cs[1] * os[1](v) + _linco_call(Base.tail(os), Base.tail(cs), v)

Base.:*(h::LinearCombination, v) = _linco_mul(h.opps, h.coeffs, v)
(h::LinearCombination)(v) = _linco_call(h.opps, h.coeffs, v)
