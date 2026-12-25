"""
    correlator(ψ, O1, O2, i, j)
    correlator(ψ, O12, i, j)

Compute the 2-point correlator <ψ|O1[i]O2[j]|ψ> for inserting `O1` at `i` and `O2` at `j`.
Also accepts ranges for `j`.
The sites must be ordered as `i < j`; other orderings throw an `ArgumentError`.
"""
function correlator end

function correlator(state::AbstractMPS, O₁::MPOTensor, O₂::MPOTensor, i::Int, j::Int)
    return first(correlator(state, O₁, O₂, i, j:j))
end

function correlator(
        state::AbstractMPS, O₁::MPOTensor, O₂::MPOTensor, i::Int, js::AbstractRange{Int}
    )
    first(js) > i || throw(ArgumentError("i should be smaller than j ($i, $(first(js)))"))
    S₁ = _firstspace(O₁)
    isunitspace(S₁) || throw(ArgumentError("O₁ should start with a trivial leg."))
    S₂ = _lastspace(O₂)
    S₂ == S₁' || throw(ArgumentError("O₂ should end with a trivial leg."))

    G = similar(js, scalartype(state))

    @plansor Vₗ[-1 -2; -3] := state.AC[i][2 3; -3] * removeunit(O₁, 1)[1; 3 -2] *
        conj(state.AC[i][2 1; -1])
    ctr = i + 1
    is_dev = _is_device_tensor(Vₗ)

    try
        for (k, j) in enumerate(js)
            if j > ctr
                Vₗ_next = Vₗ * TransferMatrix(state.AR[ctr:(j - 1)])
                old = Vₗ
                Vₗ = Vₗ_next
                # `old` is exclusively owned by this loop; free it once `Vₗ` has advanced
                # so `finally` can never double-free `old`.
                if is_dev && !_may_alias_conservative(Vₗ, old)
                    _free_non_aliasing_gpu_tensor!(old, Vₗ)
                end
            end
            G[k] = @plansor Vₗ[1 2; 4] * state.AR[j][4 5; 6] * removeunit(O₂, 4)[2 3; 5] *
                conj(state.AR[j][1 3; 6])
            ctr = j
        end
    finally
        is_dev && _free_temp_gpu_tensor!(Vₗ)
    end
    return G
end

function correlator(
        state::AbstractMPS, O₁₂::AbstractTensorMap{<:Any, S, 2, 2}, i::Int, j
    ) where {S}
    O₁, O₂ = decompose_localmpo(add_util_leg(O₁₂))
    return correlator(state, O₁, O₂, i, j)
end
