# Zero site derivative for Jordan-form MPOHamiltonians
# ----------------------------------------------------
"""
    JordanMPO_C_Hamiltonian{O1, O2}

Efficient operator for representing the zero-site (bond) derivative of an `MPOHamiltonian`
sandwiched between two MPSs. Exploits the upper-triangular Jordan structure of the MPO
environments so that corner channels `1` and `end` apply only boundary-bond matrix
multiplications and `PrecomputedCDerivative` runs solely on the `D_w - 2` bulk channels.
"""
struct JordanMPO_C_Hamiltonian{O1, O2, Bk <: AbstractBackend, Al} <: DerivativeOperator
    I::Union{O1, Missing}
    E::Union{O1, Missing}
    A::Union{O2, Missing}
    GL_I::Union{O1, Missing}
    GR_E::Union{O1, Missing}
    backend::Bk
    allocator::Al

    function JordanMPO_C_Hamiltonian{O1, O2, Bk, Al}(
            I::Union{O1, Missing}, E::Union{O1, Missing}, A::Union{O2, Missing},
            GL_I::Union{O1, Missing}, GR_E::Union{O1, Missing},
            backend::Bk, allocator::Al
        ) where {O1, O2, Bk <: AbstractBackend, Al}
        return new{O1, O2, Bk, Al}(I, E, A, GL_I, GR_E, backend, allocator)
    end
end
VectorInterface.scalartype(::Type{<:JordanMPO_C_Hamiltonian{O1}}) where {O1} = scalartype(O1)
function JordanMPO_C_Hamiltonian{O1, O2}(
        I, E, A, GL_I, GR_E, backend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {O1, O2}
    return JordanMPO_C_Hamiltonian{O1, O2, typeof(backend), typeof(allocator)}(
        ismissing(I) ? I : convert(O1, I),
        ismissing(E) ? E : convert(O1, E),
        ismissing(A) ? A : convert(O2, A),
        ismissing(GL_I) ? GL_I : convert(O1, GL_I),
        ismissing(GR_E) ? GR_E : convert(O1, GR_E),
        backend, allocator,
    )
end
function _rebind(
        op::JordanMPO_C_Hamiltonian{O1}, backend, allocator, A = op.A
    ) where {O1}
    O2′ = ismissing(A) ? Missing : typeof(A)
    return JordanMPO_C_Hamiltonian{O1, O2′, typeof(backend), typeof(allocator)}(
        op.I, op.E, A, op.GL_I, op.GR_E, backend, allocator
    )
end

@inline function _estimated_prepared_env_bytes(H::JordanMPO_C_Hamiltonian)::Int
    return ismissing(H.A) ? 0 : _estimated_prepared_env_bytes(H.A)
end

function C_hamiltonian(
        site::Int, below::_HAM_MPS_TYPES, operator::MPOHamiltonian, above::_HAM_MPS_TYPES, envs;
        prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    do_prepare, force_prepare = _resolve_prepare_flag(prepare)
    GL = leftenv(envs, site + 1, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    H_C = if GL isa AbstractBlockTensorMap && GR isa AbstractBlockTensorMap &&
            (length(GL) <= 2 || length(GL) >= 8)
        JordanMPO_C_Hamiltonian(GL, GR; samestate = below === above, backend, allocator)
    else
        MPO_C_Hamiltonian(GL, GR, backend, allocator)
    end
    do_prepare || return H_C
    M = TensorKit.storagetype(GL)
    is_dev = _is_device_storage(M)
    if !force_prepare
        verdict = _should_prepare_fast_check(_fast_c_prepare_upper_bytes(GL, GR), M, is_dev)
        verdict < 0 && return H_C
        if verdict == 0 && !_should_prepare_bytes(_estimated_prepared_env_bytes(H_C), M)
            return H_C
        end
    end
    return _try_prepare_op(:jordan_c, H_C, is_dev)
end

function JordanMPO_C_Hamiltonian(
        GL::MPSTensor, GR::MPSTensor; samestate::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    D_w = length(GL)
    @assert D_w == length(GR) "MPO bond dimensions of GL ($D_w) and GR ($(length(GR))) do not match"
    S = TensorKit.check_spacetype(GL, GR)
    T = promote_type(scalartype(GL), scalartype(GR))
    M = TensorKit.promote_storagetype(T, GL, GR)
    O1 = tensormaptype(S, 1, 1, M)
    if D_w == 1
        I_t = removeunit(GR[1], 2)
        GL_I_t = removeunit(GL[1], 2)
        return JordanMPO_C_Hamiltonian{O1, Missing}(
            I_t, missing, missing, GL_I_t, missing, backend, allocator
        )
    end
    I_t = removeunit(GR[1], 2)
    E_t = removeunit(GL[end], 2)
    GL_I_t = samestate ? missing : removeunit(GL[1], 2)
    GR_E_t = samestate ? missing : removeunit(GR[end], 2)
    GL_bulk = GL[2:(end - 1)]
    GR_bulk = GR[2:(end - 1)]
    A_proto = MPO_C_Hamiltonian(GL_bulk, GR_bulk, backend, allocator)
    O2 = typeof(A_proto)
    A = D_w > 2 ? A_proto : missing
    return JordanMPO_C_Hamiltonian{O1, O2}(I_t, E_t, A, GL_I_t, GR_E_t, backend, allocator)
end

function prepare_operator!!(H::JordanMPO_C_Hamiltonian{O1, O2}) where {O1, O2}
    A = ismissing(H.A) ? missing : prepare_operator!!(H.A)
    O2′ = O2 === Missing ? Missing : prepared_operator_type(O2)
    return JordanMPO_C_Hamiltonian{O1, O2′, typeof(H.backend), typeof(H.allocator)}(
        H.I, H.E, A, H.GL_I, H.GR_E, H.backend, H.allocator
    )
end

# For `JordanMPO_C_Hamiltonian`, `A.leftenv`/`A.rightenv` are `TensorMap(GL_bulk)` /
# `TensorMap(GR_bulk)` dense copies when `GL_bulk`/`GR_bulk` are `BlockTensorMap`s;
# pass `free_lr` through (only enabled for `MemoryStorage` device envs) and guard
# against `H.I`/`H.E`/`H.GL_I`/`H.GR_E` and `keep...` (which include env slots).
function _free_prepared!(H::JordanMPO_C_Hamiltonian, free_lr::Bool, keep...)
    if !ismissing(H.A) && H.A isa PrecomputedDerivative
        _free_prepared_precomputed!(H.A, free_lr, H.I, H.E, H.GL_I, H.GR_E, keep...)
    end
    return nothing
end
_free_prepared!(H::JordanMPO_C_Hamiltonian, keep...) = _free_prepared!(H, false, keep...)

(H::JordanMPO_C_Hamiltonian)(x::MPSBondTensor) = _jordan_apply(H, x, nothing)
apply_into_scratch(H::JordanMPO_C_Hamiltonian, x::MPSBondTensor, out) = _jordan_apply(H, x, out)

function KrylovKit._supports_inplace_apply(H::JordanMPO_C_Hamiltonian, x::MPSBondTensor)
    return ismissing(H.A) || KrylovKit._supports_inplace_apply(H.A, x)
end
function KrylovKit._apply_inplace!(y::MPSBondTensor, H::JordanMPO_C_Hamiltonian, x::MPSBondTensor)
    backend, allocator = H.backend, H.allocator
    cod_y = ismissing(H.GL_I) ? codomain(x) : codomain(H.GL_I)
    dom_y = ismissing(H.GR_E) ? (ismissing(H.I) ? domain(x) : domain(H.I)) : domain(H.GR_E)
    space(y) == (cod_y ← dom_y) || return nothing
    written = false
    if !ismissing(H.A)
        w = KrylovKit._apply_inplace!(y, H.A, x)
        isnothing(w) && return nothing
        written = true
    end
    cp = allocator_checkpoint!(allocator)
    try
        xL = if ismissing(H.GL_I)
            x
        else
            VxL = codomain(H.GL_I) ← domain(x)
            TxL = TensorOperations.promote_contract(scalartype(H.GL_I), scalartype(x))
            MxL = TensorKit.promote_storagetype(TxL, H.GL_I, x)
            buf = TensorOperations.tensoralloc(tensormaptype(spacetype(x), 1, 1, MxL), VxL, Val(true), allocator)
            _block_mul!(buf, H.GL_I, x, true, false, backend)
            buf
        end
        xR = if ismissing(H.GR_E)
            x
        else
            VxR = codomain(x) ← domain(H.GR_E)
            TxR = TensorOperations.promote_contract(scalartype(x), scalartype(H.GR_E))
            MxR = TensorKit.promote_storagetype(TxR, x, H.GR_E)
            buf = TensorOperations.tensoralloc(tensormaptype(spacetype(x), 1, 1, MxR), VxR, Val(true), allocator)
            _block_mul!(buf, x, H.GR_E, true, false, backend)
            buf
        end
        if !ismissing(H.I)
            _block_mul!(y, xL, H.I, true, written, backend)
            written = true
        end
        if !ismissing(H.E)
            _block_mul!(y, H.E, xR, true, written, backend)
            written = true
        end
        written || zerovector!(y)
        xL === x || TensorOperations.tensorfree!(xL, allocator)
        xR === x || TensorOperations.tensorfree!(xR, allocator)
    finally
        allocator_reset!(allocator, cp)
    end
    return y
end

function _jordan_apply(H::JordanMPO_C_Hamiltonian, x::MPSBondTensor, out)
    backend, allocator = H.backend, H.allocator
    y = ismissing(H.A) ? nothing : _apply_bulk(H.A, x, out)
    written = !isnothing(y)
    if isnothing(y)
        cod_y = ismissing(H.GL_I) ? codomain(x) : codomain(H.GL_I)
        dom_y = ismissing(H.GR_E) ? (ismissing(H.I) ? domain(x) : domain(H.I)) : domain(H.GR_E)
        V_y = cod_y ← dom_y
        T_y = promote_type(
            scalartype(x),
            ismissing(H.I) ? Bool : scalartype(H.I),
            ismissing(H.E) ? Bool : scalartype(H.E),
            ismissing(H.GL_I) ? Bool : scalartype(H.GL_I),
            ismissing(H.GR_E) ? Bool : scalartype(H.GR_E),
        )
        M_y = TensorKit.similarstoragetype(x, T_y)
        TT_y = tensormaptype(spacetype(x), 1, 1, M_y)
        y = isnothing(out) ? TT_y(undef, V_y) : TensorOperations.tensoralloc(TT_y, V_y, Val(true), out)
    end

    cp = allocator_checkpoint!(allocator)
    try
        xL = if ismissing(H.GL_I)
            x
        else
            VxL = codomain(H.GL_I) ← domain(x)
            TxL = TensorOperations.promote_contract(scalartype(H.GL_I), scalartype(x))
            MxL = TensorKit.promote_storagetype(TxL, H.GL_I, x)
            buf = TensorOperations.tensoralloc(tensormaptype(spacetype(x), 1, 1, MxL), VxL, Val(true), allocator)
            _block_mul!(buf, H.GL_I, x, true, false, backend)
            buf
        end
        xR = if ismissing(H.GR_E)
            x
        else
            VxR = codomain(x) ← domain(H.GR_E)
            TxR = TensorOperations.promote_contract(scalartype(x), scalartype(H.GR_E))
            MxR = TensorKit.promote_storagetype(TxR, x, H.GR_E)
            buf = TensorOperations.tensoralloc(tensormaptype(spacetype(x), 1, 1, MxR), VxR, Val(true), allocator)
            _block_mul!(buf, x, H.GR_E, true, false, backend)
            buf
        end

        if !ismissing(H.I)
            _block_mul!(y, xL, H.I, true, written, backend)
            written = true
        end
        if !ismissing(H.E)
            _block_mul!(y, H.E, xR, true, written, backend)
            written = true
        end
        written || zerovector!(y)

        xL === x || TensorOperations.tensorfree!(xL, allocator)
        xR === x || TensorOperations.tensorfree!(xR, allocator)
    finally
        allocator_reset!(allocator, cp)
    end
    return y
end
