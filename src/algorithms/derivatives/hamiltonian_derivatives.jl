const _HAM_MPS_TYPES = Union{
    FiniteMPS{<:MPSTensor},
    WindowMPS{<:MPSTensor},
    InfiniteMPS{<:MPSTensor},
}

include("jordan_c_hamiltonian.jl")

function _prepermute_jordan(
        t::AbstractTensorMap, p,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
    )
    BraidingStyle(sectortype(t)) isa Bosonic || return missing
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, t) : backend
    return permute(t, p; backend = backend_eff, allocator)
end
_prepermute_jordan(::Missing, p, backend = DefaultBackend(), allocator = DefaultAllocator()) = missing

# Single site derivative
# ----------------------
"""
    JordanMPO_AC_Hamiltonian{O1, O2, O3}

Efficient operator for representing the single-site derivative of a `MPOHamiltonian` sandwiched between two MPSs.
In particular, this operator aims to make maximal use of the structure of the `MPOHamiltonian` to reduce the number of operations required to apply the operator to a tensor.

`GL_I` and `GR_E` are the left environment in the not-started channel and the right
environment in the finished channel. They are identities, stored as `missing`, if both MPSs
are the same.
"""
struct JordanMPO_AC_Hamiltonian{O1, O2, O3, Bk <: AbstractBackend, Al} <: DerivativeOperator
    D::Union{O1, Missing} # onsite
    I::Union{O1, Missing} # not started
    E::Union{O1, Missing} # finished
    C::Union{O2, Missing} # starting
    B::Union{O2, Missing} # ending
    A::Union{O3, Missing} # continuing
    GL_I::Union{O1, Missing} # not started, left environment
    GR_E::Union{O1, Missing} # finished, right environment
    _C_perm::Union{O2, Missing} # pre-permuted C[2 1; -2 -3] for direct BLAS contraction
    backend::Bk           # contraction backend used by the matvec
    allocator::Al         # scratch-buffer allocator used by the matvec

    function JordanMPO_AC_Hamiltonian{O1, O2, O3, Bk, Al}(
            D::Union{O1, Missing}, I::Union{O1, Missing}, E::Union{O1, Missing},
            C::Union{O2, Missing}, B::Union{O2, Missing}, A::Union{O3, Missing},
            GL_I::Union{O1, Missing}, GR_E::Union{O1, Missing},
            C_perm::Union{O2, Missing},
            backend::Bk, allocator::Al
        ) where {O1, O2, O3, Bk <: AbstractBackend, Al}
        return new{O1, O2, O3, Bk, Al}(D, I, E, C, B, A, GL_I, GR_E, C_perm, backend, allocator)
    end
    function JordanMPO_AC_Hamiltonian{O1, O2, O3, Bk, Al}(
            D::Union{O1, Missing}, I::Union{O1, Missing}, E::Union{O1, Missing},
            C::Union{O2, Missing}, B::Union{O2, Missing}, A::Union{O3, Missing},
            GL_I::Union{O1, Missing}, GR_E::Union{O1, Missing},
            backend::Bk, allocator::Al
        ) where {O1, O2, O3, Bk <: AbstractBackend, Al}
        return new{O1, O2, O3, Bk, Al}(
            D, I, E, C, B, A, GL_I, GR_E, _prepermute_jordan(C, ((3, 4), (1, 2)), backend, allocator), backend, allocator
        )
    end
end
VectorInterface.scalartype(::Type{<:JordanMPO_AC_Hamiltonian{O1}}) where {O1} = scalartype(O1)
function JordanMPO_AC_Hamiltonian{O1, O2, O3}(
        D, I, E, C, B, A, GL_I, GR_E, backend = DefaultBackend(), allocator = DefaultAllocator();
        prepermute::Bool = true,
        prepermute_backend::AbstractBackend = backend,
        prepermute_allocator = allocator,
    ) where {O1, O2, O3}
    C_conv = ismissing(C) ? C : convert(O2, C)
    return JordanMPO_AC_Hamiltonian{O1, O2, O3, typeof(backend), typeof(allocator)}(
        ismissing(D) ? D : convert(O1, D), ismissing(I) ? I : convert(O1, I),
        ismissing(E) ? E : convert(O1, E), C_conv,
        ismissing(B) ? B : convert(O2, B), ismissing(A) ? A : convert(O3, A),
        ismissing(GL_I) ? GL_I : convert(O1, GL_I), ismissing(GR_E) ? GR_E : convert(O1, GR_E),
        prepermute ? _prepermute_jordan(C_conv, ((3, 4), (1, 2)), prepermute_backend, prepermute_allocator) : missing,
        backend, allocator
    )
end
function _rebind(
        op::JordanMPO_AC_Hamiltonian{O1, O2, O3}, backend, allocator, A = op.A
    ) where {O1, O2, O3}
    O3′ = ismissing(A) ? Missing : typeof(A)
    return JordanMPO_AC_Hamiltonian{O1, O2, O3′, typeof(backend), typeof(allocator)}(
        op.D, op.I, op.E, op.C, op.B, A, op.GL_I, op.GR_E, op._C_perm, backend, allocator
    )
end

@inline function _estimated_prepared_env_bytes(H::JordanMPO_AC_Hamiltonian)::Int
    bulk = ismissing(H.A) ? 0 : _estimated_prepared_env_bytes(H.A)
    perm = (!ismissing(H.C) && ismissing(H._C_perm) && BraidingStyle(sectortype(H.C)) isa Bosonic) ?
        _tensor_storage_bytes(H.C) : 0
    return bulk + perm
end

function _estimated_jordan_ac_prepare_bytes(GL, W::JordanMPOTensor, GR)::Int
    WA = W.A
    bulk = if nonzero_length(WA) > 0
        _estimated_prepared_env_bytes(
            MPO_AC_Hamiltonian(GL[2:(end - 1)], WA, GR[2:(end - 1)], DefaultBackend(), DefaultAllocator())
        )
    else
        0
    end
    perm = 0
    if nonzero_length(W.C) > 0 && BraidingStyle(sectortype(GR)) isa Bosonic
        TC = TensorOperations.promote_contract(scalartype(W), scalartype(GR))
        S = TensorKit.check_spacetype(W, GR)
        Vc = (_collapse_sumspace(codomain(W)[2]) ⊗ _collapse_sumspace(domain(GR)[1])) ←
            (_collapse_sumspace(domain(W)[1]) ⊗ _collapse_sumspace(codomain(GR)[1]))
        perm = _space_dim_bytes(Vc, TC)
    end
    return bulk + perm
end

function AC_hamiltonian(
        site::Int, below::_HAM_MPS_TYPES, operator::MPOHamiltonian, above::_HAM_MPS_TYPES, envs;
        prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    do_prepare, force_prepare = _resolve_prepare_flag(prepare)
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    W = operator[site]
    if do_prepare && has_halves(envs)
        M = TensorKit.storagetype(GL)
        is_dev = _is_device_storage(M)
        if !_tier_log_enabled()
            allow = if force_prepare
                true
            else
                frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
                if frac == 0.0
                    false
                elseif isinf(frac) || _halves_cached(Val(1), site, envs, GL, GR)
                    true
                else
                    fast_u = _fast_ac_prepare_upper_bytes(GL, W, GR)
                    ok, free_f = _should_prepare_fast_with_budget(fast_u, frac, M, is_dev)
                    if ok
                        true
                    else
                        est = _estimated_jordan_ac_prepare_bytes(GL, W, GR)
                        ok2 = _should_prepare_with_free(est, frac, free_f)
                        ok2 && _note_host_prepare_bytes!(est, is_dev)
                        ok2
                    end
                end
            end
            if allow
                H_h = _try_hamiltonian_from_halves(:jordan_ac, Val(1), site, below, envs, backend, allocator, is_dev)
                isnothing(H_h) || return H_h
                return JordanMPO_AC_Hamiltonian(
                    GL, W, GR; samestate = below === above, fold = false, prepermute = false, backend, allocator
                )
            end
            return JordanMPO_AC_Hamiltonian(
                GL, W, GR; samestate = below === above, fold = true, prepermute = false, backend, allocator
            )
        end
        est = force_prepare ? 0 : _estimated_jordan_ac_prepare_bytes(GL, W, GR)
        if force_prepare || _should_prepare_bytes(est, M)
            reason = force_prepare ? :forced : :within_budget
            _log_tier_decision(
                :prepare_decision, (:jordan_ac, true, reason, is_dev),
                "Operator prepare decision";
                op = :jordan_ac, prepared = true, reason,
                est_bytes = est,
                fraction = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction(),
                is_device = is_dev,
            )
            H_h = _try_hamiltonian_from_halves(:jordan_ac, Val(1), site, below, envs, backend, allocator, is_dev)
            isnothing(H_h) || return H_h
            return JordanMPO_AC_Hamiltonian(
                GL, W, GR; samestate = below === above, fold = false, prepermute = false, backend, allocator
            )
        end
        _log_tier_decision(
            :prepare_decision, (:jordan_ac, false, :budget, is_dev),
            "Operator prepare decision";
            op = :jordan_ac, prepared = false, reason = :budget,
            est_bytes = est,
            fraction = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction(),
            is_device = is_dev,
        )
        return JordanMPO_AC_Hamiltonian(
            GL, W, GR; samestate = below === above, fold = true, prepermute = false, backend, allocator
        )
    end
    H_AC = JordanMPO_AC_Hamiltonian(
        GL, W, GR; samestate = below === above, fold = do_prepare, prepermute = false, backend, allocator
    )
    return do_prepare ? _prepare_jordan_ac(H_AC, force_prepare) : H_AC
end

function _prepare_jordan_ac(H::JordanMPO_AC_Hamiltonian{O1, O2, O3}, force_prepare::Bool = false) where {O1, O2, O3}
    M = TensorKit.storagetype(O1)
    is_dev = _is_device_storage(M)
    est = _estimated_prepared_env_bytes(H)
    if !force_prepare && !_should_prepare_bytes(est, M)
        if _tier_log_enabled()
            frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
            _log_tier_decision(
                :prepare_decision, (:jordan_ac, false, :budget, is_dev),
                "Operator prepare decision";
                op = :jordan_ac, prepared = false, reason = :budget,
                est_bytes = est, fraction = frac, is_device = is_dev,
            )
        end
        # Skip materializing both the prepared continuing bulk environment and `_C_perm`
        # when the combined transient estimate exceeds the VRAM / RAM budget.
        return H
    end
    if _tier_log_enabled()
        frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
        reason = force_prepare ? :forced : :within_budget
        _log_tier_decision(
            :prepare_decision, (:jordan_ac, true, reason, is_dev),
            "Operator prepare decision";
            op = :jordan_ac, prepared = true, reason,
            est_bytes = est, fraction = frac, is_device = is_dev,
        )
    end
    return _try_prepare_operator(:jordan_ac, () -> prepare_operator!!(H), () -> H, is_dev, (H,))
end

"""
    JordanMPO_AC_Hamiltonian(GL, W, GR; samestate = true, fold = true, prepermute = fold, backend, allocator)

Construct the single-site derivative from its environments. If `samestate`, the bra and ket
are the same state, whose not-started left and finished right environments are identities.
If `fold`, the smaller terms are folded into the larger ones, which only pays off for an operator
that is applied repeatedly. If `prepermute`, `_C_perm` is materialized eagerly.
"""
function JordanMPO_AC_Hamiltonian(
        GL::MPSTensor, W::JordanMPOTensor, GR::MPSTensor; samestate::Bool = true, fold::Bool = true,
        prepermute::Bool = fold,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    WA = W.A
    A = MPO_AC_Hamiltonian(GL[2:(end - 1)], WA, GR[2:(end - 1)], backend, allocator)
    L = jordan_hamiltonian_left(Val(1), GL, W, samestate, fold, backend, allocator)
    R = jordan_hamiltonian_right(Val(1), GR, W, samestate, fold, backend, allocator; prepermute)
    # specialization for nearest neighbours
    return assemble_operator_halves(L, R, nonzero_length(WA) == 0 ? missing : A, typeof(A), backend, allocator)
end

function prepare_operator!!(H::JordanMPO_AC_Hamiltonian{O1, O2, O3}) where {O1, O2, O3}
    A = ismissing(H.A) ? missing : prepare_operator!!(H.A)
    try
        C_perm = ismissing(H._C_perm) ? _prepermute_jordan(H.C, ((3, 4), (1, 2)), H.backend, H.allocator) : H._C_perm
        return JordanMPO_AC_Hamiltonian{O1, O2, prepared_operator_type(O3), typeof(H.backend), typeof(H.allocator)}(
            H.D, H.I, H.E, H.C, H.B, A, H.GL_I, H.GR_E, C_perm, H.backend, H.allocator
        )
    catch
        if !ismissing(A) && A !== H.A && A isa PrecomputedDerivative
            _free_prepared_precomputed!(A, true, H.A.leftenv, H.A.rightenv)
        end
        rethrow()
    end
end

@inline function _free_jordan_boundary_tmp!(t, allocator)
    _is_device_storage(storagetype(t)) || return nothing
    if allocator isa DefaultAllocator
        _free_temp_gpu_tensor!(t)
    else
        TensorOperations.tensorfree!(t, allocator)
    end
    return nothing
end

# Release exclusively owned device tensors built for a one-shot `JordanMPO_AC_Hamiltonian`
# (`B`, `C`, `_C_perm`, and the prepared bulk `PrecomputedACDerivative` `A`).
# Never frees `D` (owned by the MPO), `I`/`E`/`GL_I`/`GR_E` (slices of `envs`), or anything
# aliasing `keep...` (including `H.A.rightenv` when Rank-6 reuses `only(GR)` from `envs.GRs`,
# or `leftenv`/`rightenv` when `free_lr == false`, e.g. `HostEnvStorage` in VUMPS).
# WARNING: Never call `_free_prepared!` on a `JordanMPO_AC_Hamiltonian` assembled from
# cached `FiniteEnvironments` prepared halves (`PreparedHalves`), as those halves are
# shared across sweeps and owned by the environment cache, not by `H`.
# Uses the canonical freed-safe helpers from `src/utility/eager_free.jl` / `allocator.jl`.
# No-op on CPU.
function _free_prepared!(H::JordanMPO_AC_Hamiltonian, free_lr::Bool, keep...)
    protected = (H.D, H.I, H.E, H.GL_I, H.GR_E, keep...)
    if !ismissing(H.A) && H.A isa PrecomputedDerivative
        _free_prepared_precomputed!(H.A, free_lr, protected...)
    end
    if !ismissing(H._C_perm) && _is_device_tensor(H._C_perm)
        _free_gpu_if_unaliased!(H._C_perm, H.C, protected...)
    end
    if !ismissing(H.C) && _is_device_tensor(H.C)
        _free_gpu_if_unaliased!(H.C, protected...)
    end
    if !ismissing(H.B) && _is_device_tensor(H.B)
        _free_gpu_if_unaliased!(H.B, protected...)
    end
    return nothing
end
_free_prepared!(H::JordanMPO_AC_Hamiltonian, keep...) = _free_prepared!(H, false, keep...)


# Two site derivative
# -------------------
"""
    JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4}

Efficient operator for representing the two-site derivative of a `MPOHamiltonian` sandwiched between two MPSs.
In particular, this operator aims to make maximal use of the structure of the `MPOHamiltonian` to reduce the number of operations required to apply the operator to a tensor.

`GL_I` and `GR_E` are as for [`JordanMPO_AC_Hamiltonian`](@ref).
"""
struct JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4, Bk <: AbstractBackend, Al} <: DerivativeOperator
    II::Union{O1, Missing} # not_started
    IC::Union{O2, Missing} # starting right
    ID::Union{O1, Missing} # onsite right
    CB::Union{O2, Missing} # starting left - ending right
    CA::Union{O3, Missing} # starting left - continuing right
    AB::Union{O3, Missing} # continuing left - ending right
    AA::Union{O4, Missing} # continuing left - continuing right
    BE::Union{O2, Missing} # ending left
    DE::Union{O1, Missing} # onsite left
    EE::Union{O1, Missing} # finished
    GL_I::Union{O1, Missing} # not started, left environment
    GR_E::Union{O1, Missing} # finished, right environment
    _CA_perm::Union{O3, Missing} # pre-permuted CA[1 3 2; -2 -3 -4] for direct BLAS contraction
    _AB_perm::Union{O3, Missing} # pre-permuted AB[1 2 3; -1 -2 -4] for direct BLAS contraction
    backend::Bk            # contraction backend used by the matvec
    allocator::Al          # scratch-buffer allocator used by the matvec

    function JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4, Bk, Al}(
            II::Union{O1, Missing}, IC::Union{O2, Missing}, ID::Union{O1, Missing},
            CB::Union{O2, Missing}, CA::Union{O3, Missing},
            AB::Union{O3, Missing}, AA::Union{O4, Missing},
            BE::Union{O2, Missing}, DE::Union{O1, Missing}, EE::Union{O1, Missing},
            GL_I::Union{O1, Missing}, GR_E::Union{O1, Missing},
            CA_perm::Union{O3, Missing}, AB_perm::Union{O3, Missing},
            backend::Bk, allocator::Al
        ) where {O1, O2, O3, O4, Bk <: AbstractBackend, Al}
        return new{O1, O2, O3, O4, Bk, Al}(
            II, IC, ID, CB, CA, AB, AA, BE, DE, EE, GL_I, GR_E, CA_perm, AB_perm, backend, allocator
        )
    end
    function JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4, Bk, Al}(
            II::Union{O1, Missing}, IC::Union{O2, Missing}, ID::Union{O1, Missing},
            CB::Union{O2, Missing}, CA::Union{O3, Missing},
            AB::Union{O3, Missing}, AA::Union{O4, Missing},
            BE::Union{O2, Missing}, DE::Union{O1, Missing}, EE::Union{O1, Missing},
            GL_I::Union{O1, Missing}, GR_E::Union{O1, Missing},
            backend::Bk, allocator::Al
        ) where {O1, O2, O3, O4, Bk <: AbstractBackend, Al}
        return new{O1, O2, O3, O4, Bk, Al}(
            II, IC, ID, CB, CA, AB, AA, BE, DE, EE, GL_I, GR_E,
            _prepermute_jordan(CA, ((4, 6, 5), (1, 3, 2)), backend, allocator),
            _prepermute_jordan(AB, ((4, 5, 6), (1, 2, 3)), backend, allocator),
            backend, allocator
        )
    end
end
VectorInterface.scalartype(::Type{<:JordanMPO_AC2_Hamiltonian{O1}}) where {O1} = scalartype(O1)
function JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4}(
        II, IC, ID, CB, CA, AB, AA, BE, DE, EE, GL_I, GR_E,
        backend = DefaultBackend(), allocator = DefaultAllocator();
        prepermute::Bool = true,
        prepermute_backend::AbstractBackend = backend,
        prepermute_allocator = allocator,
    ) where {O1, O2, O3, O4}
    CA_conv = ismissing(CA) ? CA : convert(O3, CA)
    AB_conv = ismissing(AB) ? AB : convert(O3, AB)
    return JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4, typeof(backend), typeof(allocator)}(
        ismissing(II) ? II : convert(O1, II), ismissing(IC) ? IC : convert(O2, IC),
        ismissing(ID) ? ID : convert(O1, ID), ismissing(CB) ? CB : convert(O2, CB),
        CA_conv, AB_conv,
        ismissing(AA) ? AA : convert(O4, AA), ismissing(BE) ? BE : convert(O2, BE),
        ismissing(DE) ? DE : convert(O1, DE), ismissing(EE) ? EE : convert(O1, EE),
        ismissing(GL_I) ? GL_I : convert(O1, GL_I), ismissing(GR_E) ? GR_E : convert(O1, GR_E),
        prepermute ? _prepermute_jordan(CA_conv, ((4, 6, 5), (1, 3, 2)), prepermute_backend, prepermute_allocator) : missing,
        prepermute ? _prepermute_jordan(AB_conv, ((4, 5, 6), (1, 2, 3)), prepermute_backend, prepermute_allocator) : missing,
        backend, allocator
    )
end
function _rebind(
        op::JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4}, backend, allocator, AA = op.AA
    ) where {O1, O2, O3, O4}
    O4′ = ismissing(AA) ? Missing : typeof(AA)
    return JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4′, typeof(backend), typeof(allocator)}(
        op.II, op.IC, op.ID, op.CB, op.CA, op.AB, AA, op.BE, op.DE, op.EE,
        op.GL_I, op.GR_E, op._CA_perm, op._AB_perm, backend, allocator
    )
end

@inline function _estimated_prepared_env_bytes(H::JordanMPO_AC2_Hamiltonian)::Int
    bulk = ismissing(H.AA) ? 0 : _estimated_prepared_env_bytes(H.AA)
    perm_ca = (!ismissing(H.CA) && ismissing(H._CA_perm) && BraidingStyle(sectortype(H.CA)) isa Bosonic) ?
        _tensor_storage_bytes(H.CA) : 0
    perm_ab = (!ismissing(H.AB) && ismissing(H._AB_perm) && BraidingStyle(sectortype(H.AB)) isa Bosonic) ?
        _tensor_storage_bytes(H.AB) : 0
    return bulk + perm_ca + perm_ab
end

function _estimated_jordan_ac2_prepare_bytes(GL, W1::JordanMPOTensor, W2::JordanMPOTensor, GR)::Int
    A1, B2, C1, A2 = W1.A, W2.B, W1.C, W2.A
    rows, mids, cols = _connected_channels(A1, A2)
    bulk = if !isempty(mids)
        _estimated_prepared_env_bytes(
            MPO_AC2_Hamiltonian(
                GL[2:(end - 1)][rows],
                A1[rows, 1:1, 1:1, mids],
                A2[mids, 1:1, 1:1, cols],
                GR[2:(end - 1)][cols],
                DefaultBackend(), DefaultAllocator(),
            )
        )
    else
        0
    end
    perm = 0
    if BraidingStyle(sectortype(GL)) isa Bosonic
        S = TensorKit.check_spacetype(GL, W1)
        if nonzero_length(C1) > 0 && nonzero_length(A2) > 0
            TC = TensorOperations.promote_contract(scalartype(W1), scalartype(GR))
            Vca = (_collapse_sumspace(codomain(W1)[2]) ⊗ _collapse_sumspace(codomain(W2)[2]) ⊗ _collapse_sumspace(domain(GR)[1])) ←
                (_collapse_sumspace(domain(W1)[1]) ⊗ _collapse_sumspace(domain(W2)[1]) ⊗ _collapse_sumspace(codomain(GR)[1]))
            perm += _space_dim_bytes(Vca, TC)
        end
        if nonzero_length(A1) > 0 && nonzero_length(B2) > 0
            TC = TensorOperations.promote_contract(scalartype(GL), scalartype(W1))
            Vab = (_collapse_sumspace(codomain(GL)[1]) ⊗ _collapse_sumspace(codomain(W1)[2]) ⊗ _collapse_sumspace(codomain(W2)[2])) ←
                (_collapse_sumspace(domain(GL)[1]) ⊗ _collapse_sumspace(domain(W1)[1]) ⊗ _collapse_sumspace(domain(W2)[1]))
            perm += _space_dim_bytes(Vab, TC)
        end
    end
    return bulk + perm
end

function AC2_hamiltonian(
        site::Int, below::_HAM_MPS_TYPES, operator::MPOHamiltonian, above::_HAM_MPS_TYPES, envs;
        prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    do_prepare, force_prepare = _resolve_prepare_flag(prepare)
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site + 1, below; backend, allocator)
    W1, W2 = operator[site], operator[site + 1]
    if do_prepare && has_halves(envs)
        M = TensorKit.storagetype(GL)
        is_dev = _is_device_storage(M)
        if !_tier_log_enabled()
            allow = if force_prepare
                true
            else
                frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
                if frac == 0.0
                    false
                elseif isinf(frac) || _halves_cached(Val(2), site, envs, GL, GR)
                    true
                else
                    fast_u = _fast_ac2_prepare_upper_bytes(GL, W1, W2, GR)
                    ok, free_f = _should_prepare_fast_with_budget(fast_u, frac, M, is_dev)
                    if ok
                        true
                    else
                        est = _estimated_jordan_ac2_prepare_bytes(GL, W1, W2, GR)
                        ok2 = _should_prepare_with_free(est, frac, free_f)
                        ok2 && _note_host_prepare_bytes!(est, is_dev)
                        ok2
                    end
                end
            end
            if allow
                H_h = _try_hamiltonian_from_halves(:jordan_ac2, Val(2), site, below, envs, backend, allocator, is_dev)
                isnothing(H_h) || return H_h
                return JordanMPO_AC2_Hamiltonian(
                    GL, W1, W2, GR; samestate = below === above, fold = false, prepermute = false, backend, allocator
                )
            end
            return JordanMPO_AC2_Hamiltonian(
                GL, W1, W2, GR; samestate = below === above, fold = true, prepermute = false, backend, allocator
            )
        end
        est = force_prepare ? 0 : _estimated_jordan_ac2_prepare_bytes(GL, W1, W2, GR)
        if force_prepare || _should_prepare_bytes(est, M)
            reason = force_prepare ? :forced : :within_budget
            _log_tier_decision(
                :prepare_decision, (:jordan_ac2, true, reason, is_dev),
                "Operator prepare decision";
                op = :jordan_ac2, prepared = true, reason,
                est_bytes = est,
                fraction = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction(),
                is_device = is_dev,
            )
            H_h = _try_hamiltonian_from_halves(:jordan_ac2, Val(2), site, below, envs, backend, allocator, is_dev)
            isnothing(H_h) || return H_h
            return JordanMPO_AC2_Hamiltonian(
                GL, W1, W2, GR; samestate = below === above, fold = false, prepermute = false, backend, allocator
            )
        end
        _log_tier_decision(
            :prepare_decision, (:jordan_ac2, false, :budget, is_dev),
            "Operator prepare decision";
            op = :jordan_ac2, prepared = false, reason = :budget,
            est_bytes = est,
            fraction = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction(),
            is_device = is_dev,
        )
        return JordanMPO_AC2_Hamiltonian(
            GL, W1, W2, GR; samestate = below === above, fold = true, prepermute = false, backend, allocator
        )
    end
    H_AC2 = JordanMPO_AC2_Hamiltonian(
        GL, W1, W2, GR; samestate = below === above, fold = do_prepare, prepermute = false, backend, allocator
    )
    return do_prepare ? _prepare_jordan_ac2(H_AC2, force_prepare) : H_AC2
end

function _prepare_jordan_ac2(H::JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4}, force_prepare::Bool = false) where {O1, O2, O3, O4}
    M = TensorKit.storagetype(O1)
    is_dev = _is_device_storage(M)
    est = _estimated_prepared_env_bytes(H)
    if !force_prepare && !_should_prepare_bytes(est, M)
        if _tier_log_enabled()
            frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
            _log_tier_decision(
                :prepare_decision, (:jordan_ac2, false, :budget, is_dev),
                "Operator prepare decision";
                op = :jordan_ac2, prepared = false, reason = :budget,
                est_bytes = est, fraction = frac, is_device = is_dev,
            )
        end
        # Skip materializing both the prepared continuing bulk environment and `_CA_perm`/`_AB_perm`
        # when the combined transient estimate exceeds the VRAM / RAM budget.
        return H
    end
    if _tier_log_enabled()
        frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
        reason = force_prepare ? :forced : :within_budget
        _log_tier_decision(
            :prepare_decision, (:jordan_ac2, true, reason, is_dev),
            "Operator prepare decision";
            op = :jordan_ac2, prepared = true, reason,
            est_bytes = est, fraction = frac, is_device = is_dev,
        )
    end
    return _try_prepare_operator(:jordan_ac2, () -> prepare_operator!!(H), () -> H, is_dev, (H,))
end

for f in (:C_hamiltonian, :AC_hamiltonian, :AC2_hamiltonian)
    @eval function $f(
            site::Int, below::WindowMPS, operator::WindowMPOHamiltonian, above::WindowMPS,
            envs; kwargs...
        )
        return $f(site, below, operator.finite_ham, above, envs; kwargs...)
    end
end

"""
    _connected_channels(A1, A2) -> NTuple{3, Vector{Int}}

The continuing-channel indices that can carry a contribution across both bonds, as `(rows, mids, cols)`.
A middle channel counts only if it is reachable from some row of `A1` *and* reaches some column of `A2`,
and a row or column counts only if it meets such a middle channel.
Everything else contributes exactly zero.

Returns three empty index vectors when nothing connects, as in the nearest-neighbour case.

The channel indices are small dense integers, so reachability is tracked in flat bit-flag arrays and read
out with `findall`, which is already ascending.
That ordering is load-bearing: the three index vectors are used to slice `A1`/`A2` and the environments,
which only line up if all of them keep the original channel order.
"""
function _connected_channels(A1, A2)
    (nonzero_length(A1) == 0 || nonzero_length(A2) == 0) && return (Int[], Int[], Int[])
    keys1, keys2 = nonzero_keys(A1), nonzero_keys(A2)
    @assert size(A1, 4) == size(A2, 1) "A-blocks do not share a bond"

    # a middle channel is retained iff it is both fed from the left and feeding to the right
    FED, FEEDS, BOTH = 0x01, 0x02, 0x03
    flags = zeros(UInt8, size(A1, 4))
    for I in keys1
        @inbounds flags[I[4]] |= FED
    end
    for I in keys2
        @inbounds flags[I[1]] |= FEEDS
    end
    mids = findall(==(BOTH), flags)
    isempty(mids) && return (Int[], Int[], Int[])

    rows = falses(size(A1, 1))
    for I in keys1
        @inbounds flags[I[4]] == BOTH && (rows[I[1]] = true)
    end
    cols = falses(size(A2, 4))
    for I in keys2
        @inbounds flags[I[1]] == BOTH && (cols[I[4]] = true)
    end

    return findall(rows), mids, findall(cols)
end

function JordanMPO_AC2_Hamiltonian(
        GL::MPSTensor, W1::JordanMPOTensor, W2::JordanMPOTensor, GR::MPSTensor; samestate::Bool = true, fold::Bool = true,
        prepermute::Bool = fold,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    pair = JordanPairData(W1, W2, storagetype(GL); backend)
    # continuing - continuing, restricted to the channels that can actually contribute
    rows, mids, cols = pair.channels
    GL2, GR2 = GL[2:(end - 1)], GR[2:(end - 1)]
    O4 = typeof(MPO_AC2_Hamiltonian(GL2, pair.A1, pair.A2, GR2, backend, allocator))
    AA = isempty(mids) ? missing : MPO_AC2_Hamiltonian(GL2[rows], pair.A1, pair.A2, GR2[cols], backend, allocator)
    L = jordan_hamiltonian_left(Val(2), GL, pair, samestate, fold, backend, allocator; prepermute)
    R = jordan_hamiltonian_right(Val(2), GR, pair, samestate, fold, backend, allocator; prepermute)
    return assemble_operator_halves(L, R, AA, O4, backend, allocator)
end

function prepare_operator!!(H::JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4}) where {O1, O2, O3, O4}
    AA = ismissing(H.AA) ? missing : prepare_operator!!(H.AA)
    CA_perm = missing
    AB_perm = missing
    created_ca = false
    created_ab = false
    try
        if ismissing(H._CA_perm)
            CA_perm = _prepermute_jordan(H.CA, ((4, 6, 5), (1, 3, 2)), H.backend, H.allocator)
            created_ca = !ismissing(CA_perm)
        else
            CA_perm = H._CA_perm
        end
        if ismissing(H._AB_perm)
            AB_perm = _prepermute_jordan(H.AB, ((4, 5, 6), (1, 2, 3)), H.backend, H.allocator)
            created_ab = !ismissing(AB_perm)
        else
            AB_perm = H._AB_perm
        end
        return JordanMPO_AC2_Hamiltonian{O1, O2, O3, prepared_operator_type(O4), typeof(H.backend), typeof(H.allocator)}(
            H.II, H.IC, H.ID, H.CB, H.CA, H.AB, AA, H.BE, H.DE, H.EE, H.GL_I, H.GR_E,
            CA_perm, AB_perm, H.backend, H.allocator
        )
    catch
        if !ismissing(AA) && AA !== H.AA && AA isa PrecomputedDerivative
            _free_prepared_precomputed!(AA, true, H.AA.leftenv, H.AA.rightenv)
        end
        if created_ca && _is_device_tensor(CA_perm)
            _free_gpu_if_unaliased!(CA_perm, H.CA)
        end
        if created_ab && _is_device_tensor(AB_perm)
            _free_gpu_if_unaliased!(AB_perm, H.AB)
        end
        rethrow()
    end
end

# Release exclusively owned device tensors built for a one-shot `JordanMPO_AC2_Hamiltonian`
# (`CA`, `AB`, `IC`, `BE`, `_CA_perm`, `_AB_perm`, and the prepared bulk `PrecomputedAC2Derivative` `AA`).
# Never frees `ID`/`DE`/`CB` (owned by the MPO / `JordanPairData`), `II`/`EE`/`GL_I`/`GR_E`
# (slices of `envs`), or anything aliasing `keep...`.
# WARNING: Never call `_free_prepared!` on a `JordanMPO_AC2_Hamiltonian` assembled from
# cached `FiniteEnvironments` prepared halves (`PreparedHalves`). No-op on CPU.
function _free_prepared!(H::JordanMPO_AC2_Hamiltonian, free_lr::Bool, keep...)
    protected = (H.II, H.ID, H.CB, H.DE, H.EE, H.GL_I, H.GR_E, keep...)
    if !ismissing(H.AA) && H.AA isa PrecomputedDerivative
        _free_prepared_precomputed!(H.AA, free_lr, protected...)
    end
    if !ismissing(H._CA_perm) && _is_device_tensor(H._CA_perm)
        _free_gpu_if_unaliased!(H._CA_perm, H.CA, H.AB, protected...)
    end
    if !ismissing(H._AB_perm) && _is_device_tensor(H._AB_perm)
        _free_gpu_if_unaliased!(H._AB_perm, H.AB, H.CA, protected...)
    end
    if !ismissing(H.CA) && _is_device_tensor(H.CA)
        _free_gpu_if_unaliased!(H.CA, H.AB, protected...)
    end
    if !ismissing(H.AB) && _is_device_tensor(H.AB)
        _free_gpu_if_unaliased!(H.AB, protected...)
    end
    if !ismissing(H.IC) && _is_device_tensor(H.IC)
        _free_gpu_if_unaliased!(H.IC, H.BE, protected...)
    end
    if !ismissing(H.BE) && _is_device_tensor(H.BE)
        _free_gpu_if_unaliased!(H.BE, protected...)
    end
    return nothing
end
_free_prepared!(H::JordanMPO_AC2_Hamiltonian, keep...) = _free_prepared!(H, false, keep...)

# Actions
# -------
# Terms that start before the window act on `xL`, the ket with the not-started left
# environment applied, and terms that finish within it on `xR`, with the finished right one.
@noinline function _apply_left_boundary_bosonic(GL_I, x::MPSTensor, backend, allocator)
    return @tensor backend = backend allocator = allocator xL[-1 -2; -3] := GL_I[-1; 1] * x[1 -2; -3]
end
@noinline function _apply_left_boundary_planar(GL_I, x::MPSTensor, backend, allocator)
    return @plansor backend = backend allocator = allocator xL[-1 -2; -3] := GL_I[-1; 1] * x[1 -2; -3]
end
@noinline function _apply_right_boundary_bosonic(x::MPSTensor, GR_E, backend, allocator)
    return @tensor backend = backend allocator = allocator xR[-1 -2; -3] := x[-1 -2; 1] * GR_E[-3; 1]
end
@noinline function _apply_right_boundary_planar(x::MPSTensor, GR_E, backend, allocator)
    return @plansor backend = backend allocator = allocator xR[-1 -2; -3] := x[-1 -2; 1] * GR_E[-3; 1]
end
@noinline function _apply_left_boundary_bosonic(GL_I, x::MPOTensor, backend, allocator)
    return @tensor backend = backend allocator = allocator xL[-1 -2; -3 -4] := GL_I[-1; 1] * x[1 -2; -3 -4]
end
@noinline function _apply_left_boundary_planar(GL_I, x::MPOTensor, backend, allocator)
    return @plansor backend = backend allocator = allocator xL[-1 -2; -3 -4] := GL_I[-1; 1] * x[1 -2; -3 -4]
end
@noinline function _apply_right_boundary_bosonic(x::MPOTensor, GR_E, backend, allocator)
    return @tensor backend = backend allocator = allocator xR[-1 -2; -3 -4] := x[-1 -2; 1 -4] * GR_E[-3; 1]
end
@noinline function _apply_right_boundary_planar(x::MPOTensor, GR_E, backend, allocator)
    return @plansor backend = backend allocator = allocator xR[-1 -2; -3 -4] := x[-1 -2; 1 -4] * GR_E[-3; 1]
end

function _apply_boundaries(GL_I, x::Union{MPSTensor, MPOTensor}, GR_E, backend, allocator)
    ismissing(GL_I) && ismissing(GR_E) && return x, x
    if BraidingStyle(sectortype(x)) isa Bosonic
        xL = ismissing(GL_I) ? x : _apply_left_boundary_bosonic(GL_I, x, backend, allocator)
        xR = ismissing(GR_E) ? x : _apply_right_boundary_bosonic(x, GR_E, backend, allocator)
        return xL, xR
    else
        xL = ismissing(GL_I) ? x : _apply_left_boundary_planar(GL_I, x, backend, allocator)
        xR = ismissing(GR_E) ? x : _apply_right_boundary_planar(x, GR_E, backend, allocator)
        return xL, xR
    end
end
# The output lives on the bra, whose virtual spaces are those of `xL` on the left and `xR` on the right.
_zero_output(x, xL, xR) = xL === xR ? zerovector(x) : zerovector!(similar(x, codomain(xL) ← domain(xR)))
# with an output allocator, the zeroed output is a temporary of that allocator instead
function _zero_output(x, xL, xR, allocator)
    (isnothing(allocator) || !(x isa TensorMap)) && return _zero_output(x, xL, xR)
    V = xL === xR ? space(x) : codomain(xL) ← domain(xR)
    return zerovector!(TensorOperations.tensoralloc(typeof(x), V, Val(true), allocator))
end

# the output of the bulk part, served from `out` when given (see `apply_into_scratch`)
_apply_bulk(A, x, ::Nothing) = A(x)
_apply_bulk(A, x, out) = apply_into_scratch(A, x, out)
# Temporary identity tensor on `V` whose device storage has refcount 1 so `_free_temp_gpu_tensor!`
# frees it immediately without waiting for GC (`TensorKit.id` goes through
# `MatrixAlgebraKit.one!` -> `diagview`, leaving a derived `CuVector` ref alive until GC).
function _temp_id(::Type{M}, V::TensorKit.TensorSpace{S}) where {M, S}
    _is_device_storage(M) || return TensorKit.id(M, V)
    W = V ← V
    N = length(codomain(W))
    dst = tensormaptype(S, N, N, M)(undef, W)
    try
        fill!(dst.data, zero(scalartype(dst)))
        one_val = one(scalartype(dst))
        for (sz, r) in values(TensorKit.blockstructure(dst))
            n = min(sz[1], sz[2])
            if n > 0
                step = sz[1] + 1
                d = view(dst.data, first(r):step:(first(r) + (n - 1) * step))
                fill!(d, one_val)
            end
        end
    catch
        _free_temp_gpu_tensor!(dst)
        rethrow()
    end
    return dst
end

(H::JordanMPO_AC_Hamiltonian)(x::MPSTensor) = _jordan_apply(H, x, nothing)
apply_into_scratch(H::JordanMPO_AC_Hamiltonian, x::MPSTensor, out) = _jordan_apply(H, x, out)

@noinline function _jordan_ac_D_bosonic!(y, xLR, D, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3] += xLR[-1 1; -3] * D[-2; 1]
    return y
end
@noinline function _jordan_ac_E_bosonic!(y, xR, E, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3] += E[-1; 1] * xR[1 -2; -3]
    return y
end
@noinline function _jordan_ac_I_bosonic!(y, xL, I, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3] += xL[-1 -2; 1] * I[1; -3]
    return y
end
@noinline function _jordan_ac_C_perm!(y, xL, C_perm, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3] += xL[-1 2; 1] * C_perm[2 1; -2 -3]
    return y
end
@noinline function _jordan_ac_C_bosonic!(y, xL, C, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3] += xL[-1 2; 1] * C[-2 -3; 2 1]
    return y
end
@noinline function _jordan_ac_B_bosonic!(y, xR, B, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3] += B[-1 -2; 1 2] * xR[1 2; -3]
    return y
end

@noinline function _jordan_ac_D_planar!(y, xLR, D, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3] += xLR[-1 1; -3] * D[-2; 1]
    return y
end
@noinline function _jordan_ac_E_planar!(y, xR, E, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3] += E[-1; 1] * xR[1 -2; -3]
    return y
end
@noinline function _jordan_ac_I_planar!(y, xL, I, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3] += xL[-1 -2; 1] * I[1; -3]
    return y
end
@noinline function _jordan_ac_C_planar!(y, xL, C, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3] += xL[-1 2; 1] * C[-2 -3; 2 1]
    return y
end
@noinline function _jordan_ac_B_planar!(y, xR, B, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3] += B[-1 -2; 1 2] * xR[1 2; -3]
    return y
end

# `out` is either `nothing` (allocate the output on the heap) or the allocator to take it from;
# the output is allocated before any of the contractions below take their scratch checkpoints
function _jordan_apply(H::JordanMPO_AC_Hamiltonian, x::MPSTensor, out)
    return BraidingStyle(sectortype(x)) isa Bosonic ?
        _jordan_apply_bosonic(H, x, out) :
        _jordan_apply_planar(H, x, out)
end

function KrylovKit._supports_inplace_apply(H::JordanMPO_AC_Hamiltonian, x::MPSTensor)
    BraidingStyle(sectortype(x)) isa Bosonic || return false
    return ismissing(H.A) || KrylovKit._supports_inplace_apply(H.A, x)
end
function KrylovKit._apply_inplace!(y::MPSTensor, H::JordanMPO_AC_Hamiltonian, x::MPSTensor)
    BraidingStyle(sectortype(x)) isa Bosonic || return nothing
    backend, allocator = H.backend, H.allocator
    GL_I, GR_E, A = H.GL_I, H.GR_E, H.A
    D, E, I, C_perm, C, B = H.D, H.E, H.I, H._C_perm, H.C, H.B
    if !ismissing(A)
        w = KrylovKit._apply_inplace!(y, A, x)
        isnothing(w) && return nothing
    else
        cod_y = ismissing(GL_I) ? codomain(x)[1] : codomain(GL_I)[1]
        dom_y = ismissing(GR_E) ? domain(x)[1] : dual(codomain(GR_E)[1])
        space(y) == (cod_y ⊗ space(x, 2) ← dom_y) || return nothing
        zerovector!(y)
    end
    xL = ismissing(GL_I) ? x : _apply_left_boundary_bosonic(GL_I, x, backend, allocator)
    xR = x
    xLR = xL
    try
        xR = ismissing(GR_E) ? x : _apply_right_boundary_bosonic(x, GR_E, backend, allocator)
        if !ismissing(D)
            xLR = ismissing(GR_E) ? xL : _apply_right_boundary_bosonic(xL, GR_E, backend, allocator)
            _jordan_ac_D_bosonic!(y, xLR, D, backend, allocator)
        end
        ismissing(E) || _jordan_ac_E_bosonic!(y, xR, E, backend, allocator)
        ismissing(I) || _jordan_ac_I_bosonic!(y, xL, I, backend, allocator)
        if !ismissing(C_perm)
            _jordan_ac_C_perm!(y, xL, C_perm, backend, allocator)
        elseif !ismissing(C)
            _jordan_ac_C_bosonic!(y, xL, C, backend, allocator)
        end
        ismissing(B) || _jordan_ac_B_bosonic!(y, xR, B, backend, allocator)
        return y
    finally
        (xLR === xL || xLR === x) || _free_jordan_boundary_tmp!(xLR, allocator)
        xL === x || _free_jordan_boundary_tmp!(xL, allocator)
        xR === x || _free_jordan_boundary_tmp!(xR, allocator)
    end
end

function _jordan_apply_bosonic(H::JordanMPO_AC_Hamiltonian, x::MPSTensor, out)
    backend, allocator = H.backend, H.allocator
    GL_I, GR_E, A = H.GL_I, H.GR_E, H.A
    D, E, I, C_perm, C, B = H.D, H.E, H.I, H._C_perm, H.C, H.B
    xL = ismissing(GL_I) ? x : _apply_left_boundary_bosonic(GL_I, x, backend, allocator)
    xR = x
    xLR = xL
    try
        xR = ismissing(GR_E) ? x : _apply_right_boundary_bosonic(x, GR_E, backend, allocator)
        y = ismissing(A) ? _zero_output(x, xL, xR, out) : _apply_bulk(A, x, out)

        if !ismissing(D)
            xLR = ismissing(GR_E) ? xL : _apply_right_boundary_bosonic(xL, GR_E, backend, allocator)
            _jordan_ac_D_bosonic!(y, xLR, D, backend, allocator)
        end
        ismissing(E) || _jordan_ac_E_bosonic!(y, xR, E, backend, allocator)
        ismissing(I) || _jordan_ac_I_bosonic!(y, xL, I, backend, allocator)
        if !ismissing(C_perm)
            _jordan_ac_C_perm!(y, xL, C_perm, backend, allocator)
        elseif !ismissing(C)
            _jordan_ac_C_bosonic!(y, xL, C, backend, allocator)
        end
        ismissing(B) || _jordan_ac_B_bosonic!(y, xR, B, backend, allocator)
        return y
    finally
        # `xL`, `xR`, `xLR` are exclusively owned boundary-applied temporaries when distinct from `x`.
        (xLR === xL || xLR === x) || _free_jordan_boundary_tmp!(xLR, allocator)
        xL === x || _free_jordan_boundary_tmp!(xL, allocator)
        xR === x || _free_jordan_boundary_tmp!(xR, allocator)
    end
end

function _jordan_apply_planar(H::JordanMPO_AC_Hamiltonian, x::MPSTensor, out)
    backend, allocator = H.backend, H.allocator
    GL_I, GR_E, A = H.GL_I, H.GR_E, H.A
    D, E, I, C, B = H.D, H.E, H.I, H.C, H.B
    xL = ismissing(GL_I) ? x : _apply_left_boundary_planar(GL_I, x, backend, allocator)
    xR = x
    xLR = xL
    try
        xR = ismissing(GR_E) ? x : _apply_right_boundary_planar(x, GR_E, backend, allocator)
        y = ismissing(A) ? _zero_output(x, xL, xR, out) : _apply_bulk(A, x, out)

        if !ismissing(D)
            xLR = ismissing(GR_E) ? xL : _apply_right_boundary_planar(xL, GR_E, backend, allocator)
            _jordan_ac_D_planar!(y, xLR, D, backend, allocator)
        end
        ismissing(E) || _jordan_ac_E_planar!(y, xR, E, backend, allocator)
        ismissing(I) || _jordan_ac_I_planar!(y, xL, I, backend, allocator)
        ismissing(C) || _jordan_ac_C_planar!(y, xL, C, backend, allocator)
        ismissing(B) || _jordan_ac_B_planar!(y, xR, B, backend, allocator)
        return y
    finally
        (xLR === xL || xLR === x) || _free_jordan_boundary_tmp!(xLR, allocator)
        xL === x || _free_jordan_boundary_tmp!(xL, allocator)
        xR === x || _free_jordan_boundary_tmp!(xR, allocator)
    end
end

(H::JordanMPO_AC2_Hamiltonian)(x::MPOTensor) = _jordan_apply(H, x, nothing)
apply_into_scratch(H::JordanMPO_AC2_Hamiltonian, x::MPOTensor, out) = _jordan_apply(H, x, out)

@noinline function _jordan_ac2_II_bosonic!(y, xL, II, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 -2; 1 -4] * II[-3; 1]
    return y
end
@noinline function _jordan_ac2_IC_bosonic!(y, xL, IC, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 -2; 1 2] * IC[-4 -3; 2 1]
    return y
end
@noinline function _jordan_ac2_ID_bosonic!(y, xLR, ID, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xLR[-1 -2; -3 1] * ID[-4; 1]
    return y
end
@noinline function _jordan_ac2_CB_bosonic!(y, xLR, CB, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xLR[-1 1; -3 2] * CB[-2 -4; 1 2]
    return y
end
@noinline function _jordan_ac2_CA_perm!(y, xL, CA_perm, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 1; 3 2] * CA_perm[1 3 2; -2 -3 -4]
    return y
end
@noinline function _jordan_ac2_CA_bosonic!(y, xL, CA, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 1; 3 2] * CA[-2 -4 -3; 1 2 3]
    return y
end
@noinline function _jordan_ac2_AB_perm!(y, xR, AB_perm, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 2; -3 3] * AB_perm[1 2 3; -1 -2 -4]
    return y
end
@noinline function _jordan_ac2_AB_bosonic!(y, xR, AB, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 2; -3 3] * AB[-1 -2 -4; 1 2 3]
    return y
end
@noinline function _jordan_ac2_BE_bosonic!(y, xR, BE, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 2; -3 -4] * BE[-1 -2; 1 2]
    return y
end
@noinline function _jordan_ac2_DE_bosonic!(y, xLR, DE, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xLR[-1 1; -3 -4] * DE[-2; 1]
    return y
end
@noinline function _jordan_ac2_EE_bosonic!(y, xR, EE, backend, allocator)
    @tensor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 -2; -3 -4] * EE[-1; 1]
    return y
end

@noinline function _jordan_ac2_II_planar!(y, xL, II, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 -2; 1 -4] * II[-3; 1]
    return y
end
@noinline function _jordan_ac2_IC_planar!(y, xL, IC, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 -2; 1 2] * IC[-4 -3; 2 1]
    return y
end
@noinline function _jordan_ac2_ID_planar!(y, xLR, ID, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xLR[-1 -2; -3 1] * ID[-4; 1]
    return y
end
@noinline function _jordan_ac2_CB_planar!(y, xLR, CB, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xLR[-1 1; -3 2] * CB[-2 -4; 1 2]
    return y
end
@noinline function _jordan_ac2_CA_planar!(y, xL, CA, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xL[-1 1; 3 2] * CA[-2 -4 -3; 1 2 3]
    return y
end
@noinline function _jordan_ac2_AB_planar!(y, xR, AB, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 2; -3 3] * AB[-1 -2 -4; 1 2 3]
    return y
end
@noinline function _jordan_ac2_BE_planar!(y, xR, BE, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 2; -3 -4] * BE[-1 -2; 1 2]
    return y
end
@noinline function _jordan_ac2_DE_planar!(y, xLR, DE, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xLR[-1 1; -3 -4] * DE[-2; 1]
    return y
end
@noinline function _jordan_ac2_EE_planar!(y, xR, EE, backend, allocator)
    @plansor backend = backend allocator = allocator y[-1 -2; -3 -4] += xR[1 -2; -3 -4] * EE[-1; 1]
    return y
end

function _jordan_apply(H::JordanMPO_AC2_Hamiltonian, x::MPOTensor, out)
    return BraidingStyle(sectortype(x)) isa Bosonic ?
        _jordan_apply_bosonic(H, x, out) :
        _jordan_apply_planar(H, x, out)
end

# In-place bosonic matvec into a caller-owned `y` (e.g. a KrylovKit pool vector), mirroring the
# `JordanMPO_AC_Hamiltonian` hook; returns `nothing` (caller falls back) when `y` is unusable.
function KrylovKit._supports_inplace_apply(H::JordanMPO_AC2_Hamiltonian, x::MPOTensor)
    BraidingStyle(sectortype(x)) isa Bosonic || return false
    return ismissing(H.AA) || KrylovKit._supports_inplace_apply(H.AA, x)
end
function KrylovKit._apply_inplace!(y::MPOTensor, H::JordanMPO_AC2_Hamiltonian, x::MPOTensor)
    BraidingStyle(sectortype(x)) isa Bosonic || return nothing
    if !ismissing(H.AA)
        # the bulk hook may hand back a fresh vector instead of `y` (KrylovKit contract)
        y = KrylovKit._apply_inplace!(y, H.AA, x)
        isnothing(y) && return nothing
    else
        cod_y = ismissing(H.GL_I) ? codomain(x)[1] : codomain(H.GL_I)[1]
        dom_y = ismissing(H.GR_E) ? domain(x)[1] : dual(codomain(H.GR_E)[1])
        space(y) == (cod_y ⊗ space(x, 2) ← dom_y ⊗ domain(x)[2]) || return nothing
        zerovector!(y)
    end
    return _jordan_apply_bosonic(H, x, nothing, y)
end

# `y` (when given) already holds the bulk contribution `AA(x)` (see `_apply_inplace!` above)
function _jordan_apply_bosonic(H::JordanMPO_AC2_Hamiltonian, x::MPOTensor, out, y = nothing)
    backend, allocator = H.backend, H.allocator
    GL_I, GR_E, AA = H.GL_I, H.GR_E, H.AA
    II, IC, ID, CB = H.II, H.IC, H.ID, H.CB
    CA_perm, CA, AB_perm, AB = H._CA_perm, H.CA, H._AB_perm, H.AB
    BE, DE, EE = H.BE, H.DE, H.EE
    xL = ismissing(GL_I) ? x : _apply_left_boundary_bosonic(GL_I, x, backend, allocator)
    xR = x
    xLR = xL
    try
        xR = ismissing(GR_E) ? x : _apply_right_boundary_bosonic(x, GR_E, backend, allocator)
        if isnothing(y)
            y = ismissing(AA) ? _zero_output(x, xL, xR, out) : _apply_bulk(AA, x, out)
        end
        need_xLR = !ismissing(ID) || !ismissing(CB) || !ismissing(DE)
        xLR = (!need_xLR || ismissing(GR_E)) ? xL : _apply_right_boundary_bosonic(xL, GR_E, backend, allocator)

        ismissing(II) || _jordan_ac2_II_bosonic!(y, xL, II, backend, allocator)
        ismissing(IC) || _jordan_ac2_IC_bosonic!(y, xL, IC, backend, allocator)
        ismissing(ID) || _jordan_ac2_ID_bosonic!(y, xLR, ID, backend, allocator)
        ismissing(CB) || _jordan_ac2_CB_bosonic!(y, xLR, CB, backend, allocator)
        if !ismissing(CA_perm)
            _jordan_ac2_CA_perm!(y, xL, CA_perm, backend, allocator)
        elseif !ismissing(CA)
            _jordan_ac2_CA_bosonic!(y, xL, CA, backend, allocator)
        end
        if !ismissing(AB_perm)
            _jordan_ac2_AB_perm!(y, xR, AB_perm, backend, allocator)
        elseif !ismissing(AB)
            _jordan_ac2_AB_bosonic!(y, xR, AB, backend, allocator)
        end
        ismissing(BE) || _jordan_ac2_BE_bosonic!(y, xR, BE, backend, allocator)
        ismissing(DE) || _jordan_ac2_DE_bosonic!(y, xLR, DE, backend, allocator)
        ismissing(EE) || _jordan_ac2_EE_bosonic!(y, xR, EE, backend, allocator)
        return y
    finally
        # `xL`, `xR`, `xLR` are exclusively owned boundary-applied temporaries when distinct from `x`.
        (xLR === xL || xLR === x) || _free_jordan_boundary_tmp!(xLR, allocator)
        xL === x || _free_jordan_boundary_tmp!(xL, allocator)
        xR === x || _free_jordan_boundary_tmp!(xR, allocator)
    end
end

function _jordan_apply_planar(H::JordanMPO_AC2_Hamiltonian, x::MPOTensor, out)
    backend, allocator = H.backend, H.allocator
    GL_I, GR_E, AA = H.GL_I, H.GR_E, H.AA
    II, IC, ID, CB = H.II, H.IC, H.ID, H.CB
    CA, AB, BE, DE, EE = H.CA, H.AB, H.BE, H.DE, H.EE
    xL = ismissing(GL_I) ? x : _apply_left_boundary_planar(GL_I, x, backend, allocator)
    xR = x
    xLR = xL
    try
        xR = ismissing(GR_E) ? x : _apply_right_boundary_planar(x, GR_E, backend, allocator)
        y = ismissing(AA) ? _zero_output(x, xL, xR, out) : _apply_bulk(AA, x, out)
        need_xLR = !ismissing(ID) || !ismissing(CB) || !ismissing(DE)
        xLR = (!need_xLR || ismissing(GR_E)) ? xL : _apply_right_boundary_planar(xL, GR_E, backend, allocator)

        ismissing(II) || _jordan_ac2_II_planar!(y, xL, II, backend, allocator)
        ismissing(IC) || _jordan_ac2_IC_planar!(y, xL, IC, backend, allocator)
        ismissing(ID) || _jordan_ac2_ID_planar!(y, xLR, ID, backend, allocator)
        ismissing(CB) || _jordan_ac2_CB_planar!(y, xLR, CB, backend, allocator)
        ismissing(CA) || _jordan_ac2_CA_planar!(y, xL, CA, backend, allocator)
        ismissing(AB) || _jordan_ac2_AB_planar!(y, xR, AB, backend, allocator)
        ismissing(BE) || _jordan_ac2_BE_planar!(y, xR, BE, backend, allocator)
        ismissing(DE) || _jordan_ac2_DE_planar!(y, xLR, DE, backend, allocator)
        ismissing(EE) || _jordan_ac2_EE_planar!(y, xR, EE, backend, allocator)
        return y
    finally
        (xLR === xL || xLR === x) || _free_jordan_boundary_tmp!(xLR, allocator)
        xL === x || _free_jordan_boundary_tmp!(xL, allocator)
        xR === x || _free_jordan_boundary_tmp!(xR, allocator)
    end
end


# Left and right halves
# ---------------------
"""
    JordanPairData

Operator-only data for the adjacent sites `i` and `i + 1` with operators `W1` and `W2`: the
products `C_i * B_{i+1}`, `A_i * B_{i+1}` and `C_i * A_{i+1}`, each `missing` if absent, and
the continuing blocks restricted to the connected `channels = (rows, mids, cols)` of
`_connected_channels`.
"""
struct JordanPairData{W <: JordanMPOTensor, T <: MPOTensor, U, V, A <: MPOTensor}
    W1::W
    W2::W
    CB::Union{Missing, T}
    AB::Union{Missing, U}
    CA::Union{Missing, V}
    channels::NTuple{3, Vector{Int}}
    A1::A
    A2::A
    function JordanPairData{W, T, U, V, A}(
            W1, W2, CB, AB, CA, channels, A1, A2
        ) where {W <: JordanMPOTensor, T <: MPOTensor, U, V, A <: MPOTensor}
        return new{W, T, U, V, A}(W1, W2, CB, AB, CA, channels, A1, A2)
    end
end

Base.@assume_effects :foldable function jordan_pair_type(::Type{W}, ::Type{M}) where {W <: JordanMPOTensor, M}
    S = spacetype(W)
    T = tensormaptype(S, 2, 2, M)
    O32, O23 = tensormaptype(S, 3, 2, M), tensormaptype(S, 2, 3, M)
    U = SparseBlockTensorMap{O32, scalartype(O32), S, 3, 2, 5}
    V = SparseBlockTensorMap{O23, scalartype(O23), S, 2, 3, 5}
    A = SparseBlockTensorMap{tensormaptype(S, 2, 2, storagetype(W)), scalartype(W), S, 2, 2, 4}
    return JordanPairData{W, T, U, V, A}
end

# `backend` only steers the contractions; outputs persist, so they use the default allocator.
function JordanPairData(
        W1::JordanMPOTensor, W2::JordanMPOTensor, ::Type{M}; backend::AbstractBackend = DefaultBackend()
    ) where {M}
    # block accessors recompute a fresh `SparseBlockTensorMap` on every access
    A1, B2, C1, A2 = W1.A, W2.B, W1.C, W2.A
    is_bosonic = BraidingStyle(sectortype(W1)) isa Bosonic
    CB = if nonzero_length(C1) > 0 && nonzero_length(B2) > 0
        if is_bosonic
            @tensor backend = backend cb[-1 -2; -3 -4] := C1[-1; -3 1] * B2[1 -2; -4]
            only(cb)
        else
            @plansor backend = backend cb[-1 -2; -3 -4] := C1[-1; -3 1] * B2[1 -2; -4]
            only(cb)
        end
    else
        missing
    end
    AB = if nonzero_length(A1) > 0 && nonzero_length(B2) > 0
        if is_bosonic
            @tensor backend = backend ab[-1 -2 -3; -4 -5] := A1[-1 -2; -4 1] * B2[1 -3; -5]
        else
            @plansor backend = backend ab[-1 -2 -3; -4 -5] := A1[-1 -2; -4 1] * B2[1 -3; -5]
        end
    else
        missing
    end
    CA = if nonzero_length(C1) > 0 && nonzero_length(A2) > 0
        if is_bosonic
            @tensor backend = backend ca[-1 -2; -3 -4 -5] := C1[-1; -3 1] * A2[1 -2; -4 -5]
        else
            @plansor backend = backend ca[-1 -2; -3 -4 -5] := C1[-1; -3 1] * A2[1 -2; -4 -5]
        end
    else
        missing
    end
    channels = _connected_channels(A1, A2)
    rows, mids, cols = channels
    A1r, A2r = A1[rows, 1:1, 1:1, mids], A2[mids, 1:1, 1:1, cols]
    return jordan_pair_type(typeof(W1), M)(W1, W2, CB, AB, CA, channels, A1r, A2r)
end

_jordan_types(G) = _jordan_types(typeof(G))
function _jordan_types(::Type{G}) where {G <: AbstractTensorMap}
    S, M = spacetype(G), storagetype(G)
    return tensormaptype(S, 1, 1, M), tensormaptype(S, 2, 2, M), tensormaptype(S, 3, 3, M)
end

_onsite(W) = nonzero_length(W.D) > 0 ? only(W.D) : missing
function _ending(GL, W, backend, allocator)
    WB = W.B
    nonzero_length(WB) > 0 || return missing
    GL2 = GL[2:(end - 1)]
    if BraidingStyle(sectortype(GL)) isa Bosonic
        @tensor backend = backend allocator = allocator b[-1 -2; -3 -4] := GL2[-1 1; -3] * WB[1 -2; -4]
        return only(b)
    end
    @plansor backend = backend allocator = allocator b[-1 -2; -3 -4] := GL2[-1 1; -3] * WB[1 -2; -4]
    return only(b)
end
function _starting(GR, W, backend, allocator)
    WC = W.C
    nonzero_length(WC) > 0 || return missing
    GR2 = GR[2:(end - 1)]
    if BraidingStyle(sectortype(GR)) isa Bosonic
        @tensor backend = backend allocator = allocator c[-1 -2; -3 -4] := WC[-1; -3 1] * GR2[-4 1; -2]
        return only(c)
    end
    @plansor backend = backend allocator = allocator c[-1 -2; -3 -4] := WC[-1; -3 1] * GR2[-4 1; -2]
    return only(c)
end

# The terms of `JordanMPO_AC_Hamiltonian` and `JordanMPO_AC2_Hamiltonian` that depend on only
# one environment, excluding the continuing `A`/`AA` term, with the default backend and
# allocator. Each onsite, not-started, finished or operator-only term is assigned to one half,
# and, if `fold`, folded into the largest term of that half that applies to the same boundaries.
function _fold_jordan_ac_left!(B, GL_I, D, E, backend, allocator)
    is_dev = _is_device_tensor(B)
    is_bos = BraidingStyle(sectortype(B)) isa Bosonic
    if !ismissing(D)
        GL_I_tmp = ismissing(GL_I) ? _temp_id(storagetype(B), space(B, 1)) : nothing
        GL_I′ = isnothing(GL_I_tmp) ? GL_I : GL_I_tmp
        try
            if is_bos
                @tensor backend = backend allocator = allocator B[-1 -2; -3 -4] += GL_I′[-1; -3] * D[-2; -4]
            else
                @plansor backend = backend allocator = allocator B[-1 -2; -3 -4] += GL_I′[-1; -3] * D[-2; -4]
            end
        finally
            is_dev && !isnothing(GL_I_tmp) && _free_temp_gpu_tensor!(GL_I_tmp)
        end
    end
    if !ismissing(E)
        Id = _temp_id(storagetype(B), space(B, 2))
        try
            if is_bos
                @tensor backend = backend allocator = allocator B[-1 -2; -3 -4] += E[-1; -3] * Id[-2; -4]
            else
                @plansor backend = backend allocator = allocator B[-1 -2; -3 -4] += E[-1; -3] * Id[-2; -4]
            end
        finally
            is_dev && _free_temp_gpu_tensor!(Id)
        end
    end
    return B
end

function _fold_jordan_ac_right!(C, GR_E, D, I, backend, allocator)
    is_dev = _is_device_tensor(C)
    is_bos = BraidingStyle(sectortype(C)) isa Bosonic
    if !ismissing(D)
        GR_E_tmp = ismissing(GR_E) ? _temp_id(storagetype(C), space(C, 2)) : nothing
        GR_E′ = isnothing(GR_E_tmp) ? GR_E : GR_E_tmp
        try
            if is_bos
                @tensor backend = backend allocator = allocator C[-1 -2; -3 -4] += D[-1; -3] * GR_E′[-2; -4]
            else
                @plansor backend = backend allocator = allocator C[-1 -2; -3 -4] += D[-1; -3] * GR_E′[-2; -4]
            end
        finally
            is_dev && !isnothing(GR_E_tmp) && _free_temp_gpu_tensor!(GR_E_tmp)
        end
    end
    if !ismissing(I)
        Id = _temp_id(storagetype(C), space(C, 1))
        try
            if is_bos
                @tensor backend = backend allocator = allocator C[-1 -2; -3 -4] += Id[-1; -3] * I[-4; -2]
            else
                @plansor backend = backend allocator = allocator C[-1 -2; -3 -4] += Id[-1; -3] * I[-4; -2]
            end
        finally
            is_dev && _free_temp_gpu_tensor!(Id)
        end
    end
    return C
end

function jordan_hamiltonian_left(::Val{1}, GL, W::JordanMPOTensor, samestate::Bool, fold::Bool, backend, allocator)
    O1, O2, _ = _jordan_types(GL)
    GL_I = samestate ? missing : removeunit(GL[1], 2)
    E = size(W, 1) > 1 ? removeunit(GL[end], 2) : missing
    # without folding, or without `C` to fold it into, the onsite term stays in this half
    D = fold && nonzero_length(W.C) > 0 ? missing : _onsite(W)
    B = _ending(GL, W, backend, allocator)
    if fold && !ismissing(B)
        _fold_jordan_ac_left!(B, GL_I, D, E, backend, allocator)
        D = E = missing
    end
    return JordanMPO_AC_Hamiltonian{O1, O2, Missing}(D, missing, E, missing, B, missing, GL_I, missing; prepermute = false)
end
function jordan_hamiltonian_right(
        ::Val{1}, GR, W::JordanMPOTensor, samestate::Bool, fold::Bool, backend, allocator;
        prepermute::Bool = fold,
    )
    O1, O2, _ = _jordan_types(GR)
    GR_E = samestate ? missing : transpose(removeunit(GR[end], 2))
    I = size(W, 4) > 1 ? removeunit(GR[1], 2) : missing
    C = _starting(GR, W, backend, allocator)
    if fold && !ismissing(C)
        _fold_jordan_ac_right!(C, GR_E, _onsite(W), I, backend, allocator)
        I = missing
    end
    return JordanMPO_AC_Hamiltonian{O1, O2, Missing}(
        missing, I, missing, C, missing, missing, missing, GR_E;
        prepermute, prepermute_backend = backend, prepermute_allocator = allocator,
    )
end

function _fold_jordan_ac2_left_ab!(AB, GL_I, CB, BE, DE, EE, backend, allocator)
    is_dev = _is_device_tensor(AB)
    GL_I_tmp = nothing
    Id = nothing
    Id2 = nothing
    try
        if ismissing(GL_I) && (!ismissing(CB) || !ismissing(DE))
            GL_I_tmp = _temp_id(storagetype(AB), space(AB, 1))
        end
        GL_I′ = isnothing(GL_I_tmp) ? GL_I : GL_I_tmp
        if !ismissing(BE) || !ismissing(DE)
            Id = _temp_id(storagetype(AB), space(AB, 3))
        end
        if !ismissing(EE)
            Id2 = _temp_id(storagetype(AB), space(AB, 2) ⊗ space(AB, 3))
        end
        if BraidingStyle(sectortype(AB)) isa Bosonic
            ismissing(CB) || @tensor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += GL_I′[-1; -4] * CB[-2 -3; -5 -6]
            ismissing(BE) || @tensor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += BE[-1 -2; -4 -5] * Id[-3; -6]
            ismissing(DE) || @tensor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += GL_I′[-1; -4] * DE[-2; -5] * Id[-3; -6]
            ismissing(EE) || @tensor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += EE[-1; -4] * Id2[-2 -3; -5 -6]
        else
            ismissing(CB) || @plansor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += GL_I′[-1; -4] * CB[-2 -3; -5 -6]
            ismissing(BE) || @plansor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += BE[-1 -2; -4 -5] * Id[-3; -6]
            ismissing(DE) || @plansor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += GL_I′[-1; -4] * DE[-2; -5] * Id[-3; -6]
            ismissing(EE) || @plansor backend = backend allocator = allocator AB[-1 -2 -3; -4 -5 -6] += EE[-1; -4] * Id2[-2 -3; -5 -6]
        end
    finally
        if is_dev
            !isnothing(Id2) && _free_temp_gpu_tensor!(Id2)
            !isnothing(Id) && _free_temp_gpu_tensor!(Id)
            !isnothing(GL_I_tmp) && _free_temp_gpu_tensor!(GL_I_tmp)
        end
    end
    return AB
end

function _fold_jordan_ac2_right_ca!(CA, GR_E, CB, IC, ID, II, backend, allocator)
    is_dev = _is_device_tensor(CA)
    GR_E_tmp = nothing
    Id = nothing
    Id2 = nothing
    try
        if ismissing(GR_E) && (!ismissing(CB) || !ismissing(ID))
            GR_E_tmp = _temp_id(storagetype(CA), space(CA, 3))
        end
        GR_E′ = isnothing(GR_E_tmp) ? GR_E : GR_E_tmp
        if !ismissing(IC) || !ismissing(ID)
            Id = _temp_id(storagetype(CA), space(CA, 1))
        end
        if !ismissing(II)
            Id2 = _temp_id(storagetype(CA), space(CA, 1) ⊗ space(CA, 2))
        end
        if BraidingStyle(sectortype(CA)) isa Bosonic
            ismissing(CB) || @tensor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += CB[-1 -2; -4 -5] * GR_E′[-3; -6]
            ismissing(IC) || @tensor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += Id[-1; -4] * IC[-2 -3; -5 -6]
            ismissing(ID) || @tensor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += Id[-1; -4] * ID[-2; -5] * GR_E′[-3; -6]
            ismissing(II) || @tensor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += Id2[-1 -2; -4 -5] * II[-3; -6]
        else
            ismissing(CB) || @plansor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += CB[-1 -2; -4 -5] * GR_E′[-3; -6]
            ismissing(IC) || @plansor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += Id[-1; -4] * IC[-2 -3; -5 -6]
            ismissing(ID) || @plansor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += Id[-1; -4] * ID[-2; -5] * GR_E′[-3; -6]
            ismissing(II) || @plansor backend = backend allocator = allocator CA[-1 -2 -3; -4 -5 -6] += Id2[-1 -2; -4 -5] * II[-3; -6]
        end
    finally
        if is_dev
            !isnothing(Id2) && _free_temp_gpu_tensor!(Id2)
            !isnothing(Id) && _free_temp_gpu_tensor!(Id)
            !isnothing(GR_E_tmp) && _free_temp_gpu_tensor!(GR_E_tmp)
        end
    end
    return CA
end

function jordan_hamiltonian_left(
        ::Val{2}, GL, pair::JordanPairData, samestate::Bool, fold::Bool, backend, allocator;
        prepermute::Bool = fold,
    )
    O1, O2, O3 = _jordan_types(GL)
    W = pair.W1
    GL_I = samestate ? missing : removeunit(GL[1], 2)
    EE = size(W, 1) > 1 ? removeunit(GL[end], 2) : missing
    DE = _onsite(W)
    BE = _ending(GL, W, backend, allocator)
    # `CB` belongs to the right half if it has `CA` to fold it into.
    CB = fold && !ismissing(pair.CA) ? missing : pair.CB
    AB = if ismissing(pair.AB)
        missing
    else
        GL2 = GL[2:(end - 1)]
        if BraidingStyle(sectortype(GL)) isa Bosonic
            @tensor backend = backend allocator = allocator ab[-1 -2 -3; -4 -5 -6] := GL2[-1 1; -4] * pair.AB[1 -2 -3; -5 -6]
            only(ab)
        else
            @plansor backend = backend allocator = allocator ab[-1 -2 -3; -4 -5 -6] := GL2[-1 1; -4] * pair.AB[1 -2 -3; -5 -6]
            only(ab)
        end
    end
    CB_out, BE_out, DE_out, EE_out = if fold && !ismissing(AB)
        is_dev = _is_device_tensor(AB)
        try
            _fold_jordan_ac2_left_ab!(AB, GL_I, CB, BE, DE, EE, backend, allocator)
        finally
            is_dev && !ismissing(BE) && _free_gpu_if_unaliased!(BE, AB, GL)
        end
        (missing, missing, missing, missing)
    elseif fold && !ismissing(BE)
        _fold_jordan_ac_left!(BE, GL_I, DE, EE, backend, allocator)
        (CB, BE, missing, missing)
    else
        (CB, BE, DE, EE)
    end
    return JordanMPO_AC2_Hamiltonian{O1, O2, O3, Missing}(
        missing, missing, missing, CB_out, missing, AB, missing, BE_out, DE_out, EE_out, GL_I, missing;
        prepermute, prepermute_backend = backend, prepermute_allocator = allocator,
    )
end
function jordan_hamiltonian_right(
        ::Val{2}, GR, pair::JordanPairData, samestate::Bool, fold::Bool, backend, allocator;
        prepermute::Bool = fold,
    )
    O1, O2, O3 = _jordan_types(GR)
    W = pair.W2
    GR_E = samestate ? missing : transpose(removeunit(GR[end], 2))
    II = size(W, 4) > 1 ? transpose(removeunit(GR[1], 2)) : missing
    ID = _onsite(W)
    IC = _starting(GR, W, backend, allocator)
    CA = if ismissing(pair.CA)
        missing
    else
        GR2 = GR[2:(end - 1)]
        if BraidingStyle(sectortype(GR)) isa Bosonic
            @tensor backend = backend allocator = allocator ca[-1 -2 -3; -4 -5 -6] := pair.CA[-1 -2; -4 -5 1] * GR2[-6 1; -3]
            only(ca)
        else
            @plansor backend = backend allocator = allocator ca[-1 -2 -3; -4 -5 -6] := pair.CA[-1 -2; -4 -5 1] * GR2[-6 1; -3]
            only(ca)
        end
    end
    IC_out, ID_out, II_out = if fold && !ismissing(CA)
        is_dev = _is_device_tensor(CA)
        try
            _fold_jordan_ac2_right_ca!(CA, GR_E, pair.CB, IC, ID, II, backend, allocator)
        finally
            is_dev && !ismissing(IC) && _free_gpu_if_unaliased!(IC, CA, GR)
        end
        (missing, missing, missing)
    elseif fold && !ismissing(IC)
        _fold_jordan_ac_right!(IC, GR_E, ID, ismissing(II) ? missing : removeunit(GR[1], 2), backend, allocator)
        (IC, missing, missing)
    else
        (IC, ID, II)
    end
    return JordanMPO_AC2_Hamiltonian{O1, O2, O3, Missing}(
        II_out, IC_out, ID_out, missing, CA, missing, missing, missing, missing, missing, missing, GR_E;
        prepermute, prepermute_backend = backend, prepermute_allocator = allocator,
    )
end

function assemble_operator_halves(L::JordanMPO_AC_Hamiltonian{O1, O2}, R, A, ::Type{O3}, backend, allocator) where {O1, O2, O3}
    C_perm = ismissing(R._C_perm) ? missing : convert(O2, R._C_perm)
    return JordanMPO_AC_Hamiltonian{O1, O2, O3, typeof(backend), typeof(allocator)}(
        L.D, ismissing(R.I) ? R.I : convert(O1, R.I), L.E,
        ismissing(R.C) ? R.C : convert(O2, R.C), L.B,
        ismissing(A) ? A : convert(O3, A),
        L.GL_I, ismissing(R.GR_E) ? R.GR_E : convert(O1, R.GR_E),
        C_perm, backend, allocator,
    )
end
function assemble_operator_halves(L::JordanMPO_AC2_Hamiltonian{O1, O2, O3}, R, AA, ::Type{O4}, backend, allocator) where {O1, O2, O3, O4}
    CA_perm = ismissing(R._CA_perm) ? missing : convert(O3, R._CA_perm)
    AB_perm = ismissing(L._AB_perm) ? missing : convert(O3, L._AB_perm)
    return JordanMPO_AC2_Hamiltonian{O1, O2, O3, O4, typeof(backend), typeof(allocator)}(
        ismissing(R.II) ? R.II : convert(O1, R.II), ismissing(R.IC) ? R.IC : convert(O2, R.IC),
        ismissing(R.ID) ? R.ID : convert(O1, R.ID), L.CB,
        ismissing(R.CA) ? R.CA : convert(O3, R.CA), L.AB,
        ismissing(AA) ? AA : convert(O4, AA), L.BE, L.DE, L.EE,
        L.GL_I, ismissing(R.GR_E) ? R.GR_E : convert(O1, R.GR_E),
        CA_perm, AB_perm, backend, allocator,
    )
end

# Prepared halves for `FiniteEnvironments`
# -----------------------------------------
"""
    JordanHalf

One environment's prepared half of an effective `AC` or `AC2` Hamiltonian: the terms of
`jordan_hamiltonian_left` or `jordan_hamiltonian_right`, and `continuing`, that side's
prepared environment of the continuing term, or `missing` if absent.
"""
struct JordanHalf{H, C <: AbstractTensorMap}
    terms::H
    continuing::Union{Missing, C}
    function JordanHalf{H, C}(terms, continuing) where {H, C <: AbstractTensorMap}
        return new{H, C}(terms, continuing)
    end
end

Base.@assume_effects :foldable function jordan_halftypes(::Val{1}, ::Type{G}, ::Type{W}) where {G, W}
    O1, O2, _ = _jordan_types(G)
    H = JordanMPO_AC_Hamiltonian{O1, O2, Missing, DefaultBackend, DefaultAllocator}
    L, R = halftypes(Val(1), G, W)
    return JordanHalf{H, L}, JordanHalf{H, R}
end
Base.@assume_effects :foldable function jordan_halftypes(::Val{2}, ::Type{G}, ::Type{W}) where {G, W}
    O1, O2, O3 = _jordan_types(G)
    H = JordanMPO_AC2_Hamiltonian{O1, O2, O3, Missing, DefaultBackend, DefaultAllocator}
    L, R = halftypes(Val(2), G, W)
    return JordanHalf{H, L}, JordanHalf{H, R}
end

function environment_halves(O::MPOHamiltonian, ::Type{G}, N) where {G}
    W = eltype(O)
    (G <: MPSTensor && isconcretetype(W)) || return nothing
    L1, R1 = jordan_halftypes(Val(1), G, W)
    L2, R2 = jordan_halftypes(Val(2), G, W)
    AC = PreparedHalves{L1, R1, G}(N)
    AC2 = PreparedHalves{L2, R2, G}(N)
    pairs = fill!(Vector{Union{Nothing, jordan_pair_type(W, storagetype(G))}}(undef, max(N - 1, 0)), nothing)
    return (; AC, AC2, pairs)
end

function pair_data!(envs::FiniteEnvironments, i::Int; backend::AbstractBackend = DefaultBackend())
    pairs = envs.halves.pairs
    pair = pairs[i]
    isnothing(pair) || return pair
    O = envs.operator
    return pairs[i] = JordanPairData(O[i], O[i + 1], storagetype(eltype(envs.GLs)); backend)
end

function prepare_operator_left(n::Val{1}, O::MPOHamiltonian, envs, GL, i, backend, allocator)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, GL) : backend
    W = O[i]
    WA = W.A
    terms = jordan_hamiltonian_left(n, GL, W, isnothing(envs.above), true, backend, allocator)
    continuing = nonzero_length(WA) > 0 ? prepare_operator_left(n, GL[2:(end - 1)], WA, backend, allocator) : missing
    L, _ = jordan_halftypes(n, eltype(envs.GLs), eltype(O))
    return L(terms, continuing)
end
function prepare_operator_right(n::Val{1}, O::MPOHamiltonian, envs, GR, i, backend, allocator)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, GR) : backend
    W = O[i]
    WA = W.A
    terms = jordan_hamiltonian_right(n, GR, W, isnothing(envs.above), true, backend, allocator)
    continuing = nonzero_length(WA) > 0 ? prepare_operator_right(n, GR[2:(end - 1)], WA, backend, allocator) : missing
    _, R = jordan_halftypes(n, eltype(envs.GRs), eltype(O))
    return R(terms, continuing)
end
function prepare_operator_left(n::Val{2}, O::MPOHamiltonian, envs, GL, i, backend, allocator)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, GL) : backend
    pair = pair_data!(envs, i; backend)
    terms = jordan_hamiltonian_left(n, GL, pair, isnothing(envs.above), true, backend, allocator)
    rows, mids, _ = pair.channels
    continuing = isempty(mids) ? missing : prepare_operator_left(n, GL[2:(end - 1)][rows], pair.A1, backend, allocator)
    L, _ = jordan_halftypes(n, eltype(envs.GLs), eltype(O))
    return L(terms, continuing)
end
function prepare_operator_right(n::Val{2}, O::MPOHamiltonian, envs, GR, i, backend, allocator)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, GR) : backend
    pair = pair_data!(envs, i - 1; backend)
    terms = jordan_hamiltonian_right(n, GR, pair, isnothing(envs.above), true, backend, allocator)
    _, mids, cols = pair.channels
    continuing = isempty(mids) ? missing : prepare_operator_right(n, GR[2:(end - 1)][cols], pair.A2, backend, allocator)
    _, R = jordan_halftypes(n, eltype(envs.GRs), eltype(O))
    return R(terms, continuing)
end

function assemble_operator_halves(L::JordanHalf{<:Any, CL}, R::JordanHalf{<:Any, CR}, backend, allocator) where {CL, CR}
    P = precomputed_type(CL, CR, typeof(backend), typeof(allocator))
    A = ismissing(L.continuing) ? missing : P(L.continuing, R.continuing, backend, allocator)
    return assemble_operator_halves(L.terms, R.terms, A, P, backend, allocator)
end
