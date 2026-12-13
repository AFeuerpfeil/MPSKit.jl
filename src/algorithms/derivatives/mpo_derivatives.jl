"""
    struct MPODerivativeOperator{L, O <: Tuple, R, B, A}

Effective local operator obtained from taking the partial derivative of an MPS-MPO-MPS sandwich.

The `backend` and `allocator` fields are the ones used by the application of the operator. They
default to `DefaultBackend()` and `DefaultAllocator()`, i.e. this operator does not hold on to
any scratch space of its own unless it is explicitly given some.
"""
struct MPODerivativeOperator{L, O <: Tuple, R, B <: AbstractBackend, A} <: DerivativeOperator
    leftenv::L
    operators::O
    rightenv::R
    backend::B
    allocator::A
end

Base.length(H::MPODerivativeOperator) = length(H.operators)

const MPO_C_Hamiltonian{L, R, B, A} = MPODerivativeOperator{L, Tuple{}, R, B, A}
MPO_C_Hamiltonian(
    GL, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
) = MPODerivativeOperator(GL, (), GR, backend, allocator)

const MPO_AC_Hamiltonian{L, O, R, B, A} = MPODerivativeOperator{L, Tuple{O}, R, B, A}
MPO_AC_Hamiltonian(
    GL, O, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
) = MPODerivativeOperator(GL, (O,), GR, backend, allocator)

const MPO_AC2_Hamiltonian{L, O₁, O₂, R, B, A} = MPODerivativeOperator{L, Tuple{O₁, O₂}, R, B, A}
MPO_AC2_Hamiltonian(
    GL, O1, O2, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
) = MPODerivativeOperator(GL, (O1, O2), GR, backend, allocator)

# Constructors
# ------------
function C_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    GL = leftenv(envs, site + 1, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    H_C = MPO_C_Hamiltonian(GL, GR, backend, allocator)
    return prepare ? prepare_operator!!(H_C) : H_C
end
function AC_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs) &&
        return hamiltonian_from_halves(Val(1), site, below, envs, backend, allocator)
    O = isnothing(operator) ? nothing : operator[site]
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    H_AC = MPO_AC_Hamiltonian(GL, O, GR, backend, allocator)
    return prepare ? prepare_operator!!(H_AC) : H_AC
end
function AC2_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs) &&
        return hamiltonian_from_halves(Val(2), site, below, envs, backend, allocator)
    O1, O2 = isnothing(operator) ? (nothing, nothing) : (operator[site], operator[site + 1])
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site + 1, below; backend, allocator)
    H_AC2 = MPO_AC2_Hamiltonian(GL, O1, O2, GR, backend, allocator)
    return prepare ? prepare_operator!!(H_AC2) : H_AC2
end

# Properties
# ----------
function TensorKit.domain(H::MPODerivativeOperator)
    V_l = right_virtualspace(H.leftenv)
    V_r = left_virtualspace(H.rightenv)
    V_o = prod(physicalspace, H.operators; init = one(V_l))
    return V_l ⊗ V_o ⊗ V_r
end
function TensorKit.codomain(H::MPODerivativeOperator)
    V_l = left_virtualspace(H.leftenv)
    V_r = right_virtualspace(H.rightenv)
    V_o = prod(physicalspace, H.operators; init = one(V_l))
    return V_l ⊗ V_o ⊗ V_r
end

# Actions
# -------
function (h::MPO_C_Hamiltonian{<:MPSBondTensor, <:MPSBondTensor})(x::MPSBondTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1; -2] ≔ h.leftenv[-1; 1] * x[1; 2] * h.rightenv[2; -2]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor})(x::MPSBondTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1; -2] ≔ h.leftenv[-1 3; 1] * x[1; 2] * h.rightenv[2 3; -2]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})(x::MPSTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3] ≔ h.leftenv[-1 5; 4] * x[4 2; 1] * h.operators[1][5 -2; 2 3] *
            h.rightenv[1 3; -3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:Number, <:MPSTensor})(x::MPSTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3] ≔ (
            h.leftenv[-1 5; 4] * x[4 6; 1] * τ[6 5; 7 -2] * h.rightenv[1 7; -3]
        ) * only(h.operators)
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_AC_Hamiltonian{<:MPSBondTensor, Nothing, <:MPSBondTensor})(x::MPSTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3] ≔ h.leftenv[-1; 2] * x[2 -2; 1] * h.rightenv[1; -3]
    end
    return y
end
# braid handedness dependent on MPO-to-MPS conversion
function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})(
        x::GenericMPSTensor{<:Any, 3}
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2 -3; -4] ≔ h.leftenv[-1 7; 6] * x[6 4 2; 1] *
            h.operators[1][7 -2; 4 5] * τ[5 -3; 2 3] * h.rightenv[1 3; -4]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

function (h::MPO_AC2_Hamiltonian{<:MPSBondTensor, Nothing, Nothing, <:MPSBondTensor})(
        x::MPOTensor
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3 -4] ≔ h.leftenv[-1; 1] * x[1 -2; 2 -4] * h.rightenv[2; -3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor})(
        x::MPOTensor
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3 -4] ≔ h.leftenv[-1 7; 6] * x[6 5; 1 3] *
            h.operators[1][7 -2; 5 4] * h.operators[2][4 -4; 3 2] * h.rightenv[1 2; -3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
# braid handedness dependent on MPO-to-MPS conversion
function (h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor})(
        x::AbstractTensorMap{<:Any, <:Any, 3, 3}
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2 -3; -4 -5 -6] ≔ h.leftenv[-1 11; 10] * x[10 8 6; 1 2 4] *
            h.rightenv[1 3; -4] * h.operators[1][11 -2; 8 9] * τ[9 -3; 6 7] *
            h.operators[2][7 -6; 4 5] * τ[5 -5; 2 3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

# prepared operators
# ------------------
_fuse_left_env(L::TensorMap{<:Any, <:Any, 2, 2}) = fuse_legs(L, 2, 1)
_fuse_left_env(L::TensorMap) = L
_fuse_right_env(R::TensorMap{<:Any, <:Any, 2, 2}) = fuse_legs(R, 1, 2)
_fuse_right_env(R::TensorMap) = R

Base.@assume_effects :foldable function _fused_left_type(
        ::Type{T}, ::Type{S}, ::Type{M}, N₁::Int, N₂::Int
    ) where {T, S, M}
    return (N₁ == 2 && N₂ == 2) ? TensorMap{T, S, 1, 2, M} : TensorMap{T, S, N₁, N₂, M}
end
Base.@assume_effects :foldable function _fused_right_type(
        ::Type{T}, ::Type{S}, ::Type{M}, N₃::Int, N₄::Int
    ) where {T, S, M}
    return (N₃ == 2 && N₄ == 2) ? TensorMap{T, S, 2, 1, M} : TensorMap{T, S, N₃, N₄, M}
end

struct _MulFrontGemmDesc
    m::Int
    k::Int
    n_cols::Int
    n_slices::Int
    strB3::Int
    strC3::Int
    offA::Int
    offB::Int
    offC::Int
end

struct _BlockMulGemmDesc
    m::Int
    n::Int
    k::Int
    offA::Int
    offB::Int
    offC::Int
end

struct _PrecomputedDerivativePlan{S <: ElementarySpace, N₁, N₄}
    V_x_fused::TensorKit.TensorMapSpace{S, 1, 1}
    V_xR::TensorKit.TensorMapSpace{S, 2, 1}
    V_LxR_fused::TensorKit.TensorMapSpace{S, 1, 1}
    V_y::TensorKit.TensorMapSpace{S, N₁, N₄}
    dim_xR::Int
    dim_LxR::Int
    mul_front_descs::Vector{_MulFrontGemmDesc}
    block_mul_descs::Vector{_BlockMulGemmDesc}
    cpu_gemm_ready::Bool
    cached_x_space::Base.RefValue{Union{Nothing, TensorKit.TensorMapSpace{S, N₁, N₄}}}
end

function _build_precomputed_plan(
        L::TensorMap{T, S, N₁, N₂, M},
        R::TensorMap{T, S, N₃, N₄, M},
        L_fused::TensorMap{T, S, <:Any, <:Any, M},
        R_fused::TensorMap{T, S, <:Any, <:Any, M},
    ) where {T, S <: ElementarySpace, M, N₁, N₂, N₃, N₄}
    V_x_fused = ProductSpace(first(domain(L_fused))) ← ProductSpace(first(codomain(R_fused)))
    V_xR = (ProductSpace(first(domain(L_fused))) ⊗ ProductSpace(codomain(R_fused).spaces[end])) ← domain(R_fused)
    V_LxR_fused = codomain(L_fused) ← domain(R_fused)
    V_y = codomain(L) ← domain(R)
    dim_xR = dim(V_xR)
    dim_LxR = dim(V_LxR_fused)

    mul_front_descs = _MulFrontGemmDesc[]
    block_mul_descs = _BlockMulGemmDesc[]
    cpu_gemm_ready = false

    if M <: HostStorage && numout(R_fused) == 2 && numin(R_fused) == 1 &&
            numout(L_fused) == 1 && numin(L_fused) == 2 &&
            domain(L_fused)[2] == codomain(R_fused)[2]
        cpu_gemm_ready = true
        x_blocks = TensorKit.blockstructure(V_x_fused)
        R_subblocks = TensorKit.subblockstructure(space(R_fused))
        ds_xR = TensorKit.degeneracystructure(V_xR)
        fts_xR = TensorKit.fusiontrees(V_xR)
        sizehint!(mul_front_descs, length(ds_xR.subblockstructure))

        for i in eachindex(ds_xR.subblockstructure)
            f₁, f₂ = TensorKit.gettokenvalue(fts_xR, i)
            szC, strC, offC = ds_xR.subblockstructure[i]
            if !_is_mat_col_2to1(szC, strC)
                cpu_gemm_ready = false
                break
            end
            u = first(f₁.uncoupled)
            foundA, tokA = TensorKit.gettoken(x_blocks, u)
            foundB, tokB = TensorKit.gettoken(R_subblocks, (f₁, f₂))
            if !foundA || !foundB
                is_contig_c = szC[3] == 1 || strC[3] == szC[1] * szC[2]
                push!(
                    mul_front_descs,
                    _MulFrontGemmDesc(
                        szC[1], 0,
                        is_contig_c ? szC[2] * szC[3] : szC[2],
                        is_contig_c ? 1 : szC[3],
                        0, strC[3], 0, 0, offC,
                    ),
                )
                continue
            end
            (m, k), rA = TensorKit.gettokenvalue(x_blocks, tokA)
            szB, strB, offB = TensorKit.gettokenvalue(R_subblocks, tokB)
            if !(szB[1] == k && szC == (m, szB[2], szB[3]) && _is_mat_col_2to1(szB, strB))
                cpu_gemm_ready = false
                break
            end
            if m == 0 || k == 0
                is_contig_c = szC[3] == 1 || strC[3] == szC[1] * szC[2]
                push!(
                    mul_front_descs,
                    _MulFrontGemmDesc(
                        szC[1], 0,
                        is_contig_c ? szC[2] * szC[3] : szC[2],
                        is_contig_c ? 1 : szC[3],
                        0, strC[3], 0, 0, offC,
                    ),
                )
                continue
            end
            offA = first(rA) - 1
            is_contig = _is_contiguous_2to1(szB, strB) && _is_contiguous_2to1(szC, strC)
            push!(
                mul_front_descs,
                _MulFrontGemmDesc(
                    m, k,
                    is_contig ? szB[2] * szB[3] : szB[2],
                    is_contig ? 1 : szB[3],
                    is_contig ? 0 : strB[3],
                    is_contig ? 0 : strC[3],
                    offA, offB, offC,
                ),
            )
        end

        if cpu_gemm_ready
            L_blocks = TensorKit.blockstructure(space(L_fused))
            xR_blocks = TensorKit.blockstructure(V_xR)
            ds_LxR = TensorKit.degeneracystructure(V_LxR_fused)
            bs_LxR = TensorKit.blocksectors(V_LxR_fused)
            sizehint!(block_mul_descs, length(ds_LxR.blockstructure))
            for (cC, ((mC, nC), rC)) in zip(bs_LxR, ds_LxR.blockstructure)
                offC = first(rC) - 1
                foundL, tokL = TensorKit.gettoken(L_blocks, cC)
                foundR, tokR = TensorKit.gettoken(xR_blocks, cC)
                if !foundL || !foundR
                    push!(block_mul_descs, _BlockMulGemmDesc(mC, nC, 0, 0, 0, offC))
                    continue
                end
                (mA, kA), rA = TensorKit.gettokenvalue(L_blocks, tokL)
                (kB, nB), rB = TensorKit.gettokenvalue(xR_blocks, tokR)
                if !(mA == mC && kA == kB && nB == nC)
                    cpu_gemm_ready = false
                    break
                end
                if kA == 0
                    push!(block_mul_descs, _BlockMulGemmDesc(mC, nC, 0, 0, 0, offC))
                else
                    push!(
                        block_mul_descs,
                        _BlockMulGemmDesc(mC, nC, kA, first(rA) - 1, first(rB) - 1, offC),
                    )
                end
            end
        end

        if !cpu_gemm_ready
            empty!(mul_front_descs)
            empty!(block_mul_descs)
        end
    end

    return _PrecomputedDerivativePlan{S, N₁, N₄}(
        V_x_fused, V_xR, V_LxR_fused, V_y, dim_xR, dim_LxR,
        mul_front_descs, block_mul_descs, cpu_gemm_ready,
        Ref{Union{Nothing, TensorKit.TensorMapSpace{S, N₁, N₄}}}(nothing),
    )
end

struct PrecomputedDerivative{
        T <: Number, S <: ElementarySpace, M <: DenseVector{T},
        N₁, N₂, N₃, N₄, B <: AbstractBackend, A,
        LF <: TensorMap{T, S, <:Any, <:Any, M},
        RF <: TensorMap{T, S, <:Any, <:Any, M},
    } <: DerivativeOperator
    leftenv::TensorMap{T, S, N₁, N₂, M}
    rightenv::TensorMap{T, S, N₃, N₄, M}
    leftenv_fused::LF
    rightenv_fused::RF
    plan::_PrecomputedDerivativePlan{S, N₁, N₄}
    backend::B
    allocator::A

    function PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
            leftenv::TensorMap{T, S, N₁, N₂, M},
            rightenv::TensorMap{T, S, N₃, N₄, M},
            leftenv_fused::LF,
            rightenv_fused::RF,
            plan::_PrecomputedDerivativePlan{S, N₁, N₄},
            backend::B,
            allocator::A,
        ) where {
            T <: Number, S <: ElementarySpace, M <: DenseVector{T},
            N₁, N₂, N₃, N₄, B <: AbstractBackend, A, LF, RF,
        }
        return new{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
            leftenv, rightenv, leftenv_fused, rightenv_fused, plan, backend, allocator
        )
    end
    function PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
            leftenv::AbstractTensorMap, rightenv::AbstractTensorMap,
            backend::B, allocator::A,
        ) where {
            T <: Number, S <: ElementarySpace, M <: DenseVector{T},
            N₁, N₂, N₃, N₄, B <: AbstractBackend, A, LF, RF,
        }
        L = convert(TensorMap{T, S, N₁, N₂, M}, leftenv)
        R = convert(TensorMap{T, S, N₃, N₄, M}, rightenv)
        leftenv_fused = _fuse_left_env(L)
        rightenv_fused = _fuse_right_env(R)
        plan = _build_precomputed_plan(L, R, leftenv_fused, rightenv_fused)
        return new{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
            L, R, leftenv_fused, rightenv_fused, plan, backend, allocator
        )
    end
end

@inline function _rebind(
        op::PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B₀, A₀, LF, RF},
        backend::B, allocator::A,
    ) where {T, S, M, N₁, N₂, N₃, N₄, B₀, A₀, LF, RF, B <: AbstractBackend, A}
    return PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
        op.leftenv, op.rightenv, op.leftenv_fused, op.rightenv_fused,
        op.plan, backend, allocator,
    )
end
function PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B, A}(
        leftenv::AbstractTensorMap, rightenv::AbstractTensorMap,
        backend::B, allocator::A,
    ) where {
        T <: Number, S <: ElementarySpace, M <: DenseVector{T},
        N₁, N₂, N₃, N₄, B <: AbstractBackend, A,
    }
    LF = _fused_left_type(T, S, M, N₁, N₂)
    RF = _fused_right_type(T, S, M, N₃, N₄)
    return PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
        leftenv, rightenv, backend, allocator
    )
end
function PrecomputedDerivative(L::AbstractTensorMap, R::AbstractTensorMap, backend, allocator)
    return precomputed_type(typeof(L), typeof(R), typeof(backend), typeof(allocator))(L, R, backend, allocator)
end
Base.@assume_effects :foldable function precomputed_type(::Type{L}, ::Type{R}, ::Type{B}, ::Type{A}) where {L, R, B, A}
    S = TensorKit.check_spacetype(L, R)
    T = TensorOperations.promote_contract(scalartype(L), scalartype(R))
    M = TensorKit.promote_storagetype(T, L, R)
    N₁, N₂, N₃, N₄ = numout(L), numin(L), numout(R), numin(R)
    LF = _fused_left_type(T, S, M, N₁, N₂)
    RF = _fused_right_type(T, S, M, N₃, N₄)
    return PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}
end

const PrecomputedCDerivative{T, S, M, B, A} = PrecomputedDerivative{
    T, S, M, 1, 2, 2, 1, B, A, TensorMap{T, S, 1, 2, M}, TensorMap{T, S, 2, 1, M},
}
const PrecomputedACDerivative{T, S, M, B, A} = PrecomputedDerivative{
    T, S, M, 2, 2, 2, 1, B, A, TensorMap{T, S, 1, 2, M}, TensorMap{T, S, 2, 1, M},
}
const PrecomputedAC2Derivative{T, S, M, B, A} = PrecomputedDerivative{
    T, S, M, 2, 2, 2, 2, B, A, TensorMap{T, S, 1, 2, M}, TensorMap{T, S, 2, 1, M},
}

VectorInterface.scalartype(::Type{<:PrecomputedDerivative{T}}) where {T} = T
TensorKit.storagetype(::Type{<:PrecomputedDerivative{T, S, M}}) where {T, S, M} = M

Base.@assume_effects :foldable function prepared_operator_type(
        ::Type{<:MPO_C_Hamiltonian{L, R, B, A}}
    ) where {L, R, B, A}
    T = TensorOperations.promote_contract(scalartype(L), scalartype(R))
    S = TensorKit.check_spacetype(L, R)
    M = TensorKit.promote_storagetype(T, L, R)
    return PrecomputedCDerivative{T, S, M, B, A}
end
Base.@assume_effects :foldable function prepared_operator_type(
        ::Type{<:MPO_AC_Hamiltonian{L, O, R, B, A}}
    ) where {L, O, R, B, A}
    T = TensorOperations.promote_contract(scalartype(L), scalartype(O), scalartype(R))
    S = TensorKit.check_spacetype(L, O, R)
    M = TensorKit.promote_storagetype(T, L, O, R)
    return PrecomputedACDerivative{T, S, M, B, A}
end
Base.@assume_effects :foldable function prepared_operator_type(
        ::Type{<:MPO_AC2_Hamiltonian{L, O₁, O₂, R, B, A}}
    ) where {L, O₁, O₂, R, B, A}
    T = TensorOperations.promote_contract(scalartype(L), scalartype(O₁), scalartype(O₂), scalartype(R))
    S = TensorKit.check_spacetype(L, O₁, O₂, R)
    M = TensorKit.promote_storagetype(T, L, O₁, O₂, R)
    return PrecomputedAC2Derivative{T, S, M, B, A}
end

function prepare_operator!!(H::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor})
    leftenv = _transpose_tail(H.leftenv isa TensorMap ? H.leftenv : TensorMap(H.leftenv))
    rightenv = H.rightenv isa TensorMap ? H.rightenv : TensorMap(H.rightenv)
    return prepared_operator_type(typeof(H))(leftenv, rightenv, H.backend, H.allocator)
end

# Only the repartitioned result of `prepare_operator!!`'s environment-operator contraction is
# kept, so the contraction itself and its dense copy are taken from the allocator and freed here.
@inline function _fuse_env(t::TensorMap, N₁::Int, N₂::Int, backend, allocator)
    return repartition(fuse_legs(t, N₁, N₂), 2, 2; copy = true, backend, allocator)
end
@inline function _fuse_env(t::AbstractBlockTensorMap, N₁::Int, N₂::Int, backend, allocator)
    TT = TensorKit.tensormaptype(spacetype(t), numout(t), numin(t), storagetype(t))
    S = spacetype(t)
    Nout, Nin = numout(t), numin(t)
    V = ProductSpace{S, Nout}(BlockTensorKit.oplus.(codomain(t).spaces)) ←
        ProductSpace{S, Nin}(BlockTensorKit.oplus.(domain(t).spaces))

    tdense = TensorOperations.tensoralloc(TT, V, Val(true), allocator)
    BlockTensorKit.issparse(t) && zerovector!(tdense)
    BlockTensorKit._copy_subblocks!(tdense, t)

    env = repartition(fuse_legs(tdense, N₁, N₂), 2, 2; copy = true, backend, allocator)
    TensorOperations.tensorfree!(tdense, allocator)

    return env
end

# The prepared left and right environments of a `PrecomputedDerivative` of an `N`-site window:
# a single-site operator is absorbed into the left one, and each operator of a two-site window
# into its own side.
function prepare_operator_left(::Val, GL, O, backend, allocator)
    cp = allocator_checkpoint!(allocator)

    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(O))
    GL_O = TensorOperations.tensoralloc_contract(
        TC,
        GL, ((1, 3), (2,)), false,
        O, ((1,), (2, 3, 4)), false,
        ((1, 3, 5), (2, 4)), Val(true), allocator
    )
    @plansor backend = backend allocator = allocator begin
        GL_O[-1 -2 -3; -4 -5] = GL[-1 1; -4] * O[1 -2; -5 -3]
    end
    leftenv = _fuse_env(GL_O, 1, 2, backend, allocator)

    TensorOperations.tensorfree!(GL_O, allocator)
    allocator_reset!(allocator, cp)

    return leftenv
end

prepare_operator_right(::Val{1}, GR, O, backend, allocator) = GR isa TensorMap ? GR : TensorMap(GR)
function prepare_operator_right(::Val{2}, GR, O, backend, allocator)
    cp = allocator_checkpoint!(allocator)

    TC = TensorOperations.promote_contract(scalartype(O), scalartype(GR))
    O_GR = TensorOperations.tensoralloc_contract(
        TC,
        O, ((1, 2, 3), (4,)), false,
        GR, ((2,), (1, 3)), false,
        ((4, 3), (5, 2, 1)), Val(true), allocator
    )
    @plansor backend = backend allocator = allocator begin
        O_GR[-1 -2; -4 -5 -3] = O[-3 -5; -2 1] * GR[-1 1; -4]
    end
    rightenv = _fuse_env(O_GR, 2, 1, backend, allocator)

    TensorOperations.tensorfree!(O_GR, allocator)
    allocator_reset!(allocator, cp)

    return rightenv
end

function prepare_operator!!(H::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})
    backend, allocator = H.backend, H.allocator
    O = only(H.operators)
    L = prepare_operator_left(Val(1), H.leftenv, O, backend, allocator)
    R = prepare_operator_right(Val(1), H.rightenv, O, backend, allocator)
    return prepared_operator_type(typeof(H))(L, R, backend, allocator)
end

function prepare_operator!!(
        H::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor}
    )
    backend, allocator = H.backend, H.allocator
    L = prepare_operator_left(Val(2), H.leftenv, H.operators[1], backend, allocator)
    R = prepare_operator_right(Val(2), H.rightenv, H.operators[2], backend, allocator)
    return prepared_operator_type(typeof(H))(L, R, backend, allocator)
end

# `out` is either `nothing`, to allocate the output on the heap, or the allocator to take the
# output from as a temporary (see `apply_into_scratch`). The output is allocated before the
# checkpoint of the scratch space, so that the reset below leaves it intact even when `out`
# and `H.allocator` are the same buffer.
(H::PrecomputedCDerivative)(x::MPSBondTensor) = _precomputed_apply(H, x, nothing)
(H::PrecomputedACDerivative)(x::MPSTensor) = _precomputed_apply(H, x, nothing)
(H::PrecomputedAC2Derivative)(x::MPOTensor) = _precomputed_apply(H, x, nothing)
apply_into_scratch(H::PrecomputedCDerivative, x::MPSBondTensor, out) = _precomputed_apply(H, x, out)
apply_into_scratch(H::PrecomputedACDerivative, x::MPSTensor, out) = _precomputed_apply(H, x, out)
apply_into_scratch(H::PrecomputedAC2Derivative, x::MPOTensor, out) = _precomputed_apply(H, x, out)

@inline _block_mul(L, xR, backend) = L * xR
@inline _block_mul!(LxR, L, xR, backend) = mul!(LxR, L, xR)

function _run_mul_front_cpu!(
        C::DenseVector{T}, A::DenseVector{T}, B::DenseVector{T},
        descs::Vector{_MulFrontGemmDesc},
    ) where {T}
    @inbounds for d in descs
        if d.k == 0
            if d.n_slices == 1
                fill!(view(C, (d.offC + 1):(d.offC + d.m * d.n_cols)), zero(T))
            else
                mn = d.m * d.n_cols
                for s in 0:(d.n_slices - 1)
                    off = d.offC + s * d.strC3
                    fill!(view(C, (off + 1):(off + mn)), zero(T))
                end
            end
        elseif d.n_slices == 1
            a = reshape(view(A, (d.offA + 1):(d.offA + d.m * d.k)), d.m, d.k)
            b = reshape(view(B, (d.offB + 1):(d.offB + d.k * d.n_cols)), d.k, d.n_cols)
            c = reshape(view(C, (d.offC + 1):(d.offC + d.m * d.n_cols)), d.m, d.n_cols)
            LinearAlgebra.mul!(c, a, b, true, false)
        else
            a = reshape(view(A, (d.offA + 1):(d.offA + d.m * d.k)), d.m, d.k)
            kn = d.k * d.n_cols
            mn = d.m * d.n_cols
            for s in 0:(d.n_slices - 1)
                ob = d.offB + s * d.strB3
                oc = d.offC + s * d.strC3
                b = reshape(view(B, (ob + 1):(ob + kn)), d.k, d.n_cols)
                c = reshape(view(C, (oc + 1):(oc + mn)), d.m, d.n_cols)
                LinearAlgebra.mul!(c, a, b, true, false)
            end
        end
    end
    return C
end

function _run_block_mul_cpu!(
        C::DenseVector{T}, A::DenseVector{T}, B::DenseVector{T},
        descs::Vector{_BlockMulGemmDesc},
    ) where {T}
    @inbounds for d in descs
        if d.k == 0
            fill!(view(C, (d.offC + 1):(d.offC + d.m * d.n)), zero(T))
        else
            a = reshape(view(A, (d.offA + 1):(d.offA + d.m * d.k)), d.m, d.k)
            b = reshape(view(B, (d.offB + 1):(d.offB + d.k * d.n)), d.k, d.n)
            c = reshape(view(C, (d.offC + 1):(d.offC + d.m * d.n)), d.m, d.n)
            LinearAlgebra.mul!(c, a, b, true, false)
        end
    end
    return C
end

@inline function _fused_x(
        H::PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄}, x::TensorMap
    ) where {T, S, M, N₁, N₂, N₃, N₄}
    plan = H.plan
    cached = plan.cached_x_space[]
    sx = space(x)
    if !isnothing(cached) && sx == cached
        return TensorMap{scalartype(x), S, 1, 1, typeof(x.data)}(x.data, plan.V_x_fused)
    end
    x_fused = fuse_legs(x, Val(N₁), Val(N₄))
    space(x_fused) == plan.V_x_fused && (plan.cached_x_space[] = sx)
    return x_fused
end

function _precomputed_apply_with_plan(
        H::PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄},
        x_fused::TensorMap,
        out,
    ) where {T, S, M, N₁, N₂, N₃, N₄}
    plan = H.plan
    backend, allocator = H.backend, H.allocator
    L_fused, R_fused = H.leftenv_fused, H.rightenv_fused
    Tx = scalartype(x_fused)
    same_eltype = Tx === T
    space_ok = space(x_fused) == plan.V_x_fused

    if plan.cpu_gemm_ready && backend isa DefaultBackend && same_eltype && space_ok &&
            x_fused.data isa HostStorage
        y_data = isnothing(out) ?
            TensorOperations.tensoralloc(M, plan.dim_LxR, Val(false), DefaultAllocator()) :
            TensorOperations.tensoralloc(M, plan.dim_LxR, Val(true), out)
        cp = allocator_checkpoint!(allocator)
        xR_data = TensorOperations.tensoralloc(M, plan.dim_xR, Val(true), allocator)
        try
            _run_mul_front_cpu!(xR_data, x_fused.data, R_fused.data, plan.mul_front_descs)
            _run_block_mul_cpu!(y_data, L_fused.data, xR_data, plan.block_mul_descs)
        finally
            TensorOperations.tensorfree!(xR_data, allocator)
            allocator_reset!(allocator, cp)
        end
        return TensorMap{T, S, N₁, N₄, typeof(y_data)}(y_data, plan.V_y)
    end

    TC = TensorOperations.promote_contract(Tx, T)
    M_out = same_eltype ? M : TensorKit.similarstoragetype(L_fused, TC)
    LxR_fused = if isnothing(out)
        nothing
    else
        y_data = TensorOperations.tensoralloc(M_out, plan.dim_LxR, Val(true), out)
        TensorMap{TC, S, 1, 1, typeof(y_data)}(y_data, plan.V_LxR_fused)
    end

    cp = allocator_checkpoint!(allocator)
    xR_data = TensorOperations.tensoralloc(M_out, plan.dim_xR, Val(true), allocator)
    xR = TensorMap{TC, S, 2, 1, typeof(xR_data)}(xR_data, plan.V_xR)
    try
        mul_front!(xR, x_fused, R_fused, One(), Zero(), backend, allocator)
        LxR_fused = if isnothing(LxR_fused)
            if same_eltype
                y_data = TensorOperations.tensoralloc(M, plan.dim_LxR, Val(false), DefaultAllocator())
                y_tmp = TensorMap{T, S, 1, 1, typeof(y_data)}(y_data, plan.V_LxR_fused)
                _block_mul!(y_tmp, L_fused, xR, backend)
            else
                _block_mul(L_fused, xR, backend)
            end
        else
            _block_mul!(LxR_fused, L_fused, xR, backend)
        end
    finally
        TensorOperations.tensorfree!(xR, allocator)
        allocator_reset!(allocator, cp)
    end

    return TensorMap{TC, S, N₁, N₄, typeof(LxR_fused.data)}(LxR_fused.data, plan.V_y)
end

_precomputed_apply(H::PrecomputedCDerivative, x::MPSBondTensor, out) =
    _precomputed_apply_with_plan(H, x, out)
_precomputed_apply(H::PrecomputedACDerivative, x::MPSTensor, out) =
    _precomputed_apply_with_plan(H, _fused_x(H, x), out)
_precomputed_apply(H::PrecomputedAC2Derivative, x::MPOTensor, out) =
    _precomputed_apply_with_plan(H, _fused_x(H, x), out)

# TODO: these contractions are annoying and could be better if the input structure was different
# TODO: allocator things
function (H::PrecomputedACDerivative)(x::AbstractTensorMap{<:Any, <:Any, 3, 1})
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv
    # braid handedness dependent on MPO-to-MPS conversion
    @plansor backend = backend allocator = allocator begin
        xR[-1 -2; -4 -5 -3] := x[-1 -2 3; 1] * R[1 2; -4] * τ[2 3; -5 -3]
    end
    xR_fused = fuse_legs(xR, 2, 1)
    @plansor backend = backend allocator = allocator begin
        y[-1 -2 -3; -4] := L[-1 -2; 1 2] * xR_fused[1; -4 -3 2]
    end
    return y
end

# braid levels dependent on MPO-to-MPS conversion, see mpo.jl
function (H::PrecomputedAC2Derivative)(x::AbstractTensorMap{<:Any, <:Any, 3, 3})
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv

    x_braided = fuse_legs(braid(x, ((1, 2, 3, 5), (4, 6)), (1, 2, 3, 4, 5, 6)), 1, 2)

    @plansor backend = backend allocator = allocator begin
        xR[-1 -2; -4 -6 -7 -5 -3] := x_braided[-1 -2 -3 -5; 1] * R[1 -7; -4 -6]
    end
    @notensor xR_braided = braid(fuse_legs(xR, 2, 1), ((1, 4), (2, 3, 5, 6)), (1, 4, 6, 7, 5, 3))
    @plansor backend = backend allocator = allocator begin
        y_braided[-1 -2; -4 -6 -5 -3] := L[-1 -2; 1 2] * xR_braided[1 2; -4 -6 -5 -3]
    end
    return braid(y_braided, ((1, 2, 6), (3, 5, 4)), (1, 2, 4, 6, 5, 3))
end

const _ToPrepare = Union{
    MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor},
    MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor},
    MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor},
}

function prepare_operator!!(H::Multiline{<:_ToPrepare})
    return Multiline(map(prepare_operator!!, parent(H)))
end

# Prepared halves for `FiniteEnvironments`
# -----------------------------------------
halfstorage(envs::FiniteEnvironments, ::Val{1}) = envs.halves.AC
halfstorage(envs::FiniteEnvironments, ::Val{2}) = envs.halves.AC2

# The types of the halves are those of the environments of the prepared operator.
function halftypes(::Val{1}, ::Type{G}, ::Type{W}) where {G, W}
    P = prepared_operator_type(MPO_AC_Hamiltonian{G, W, G, DefaultBackend, DefaultAllocator})
    return fieldtype(P, :leftenv), fieldtype(P, :rightenv)
end
function halftypes(::Val{2}, ::Type{G}, ::Type{W}) where {G, W}
    P = prepared_operator_type(MPO_AC2_Hamiltonian{G, W, W, G, DefaultBackend, DefaultAllocator})
    return fieldtype(P, :leftenv), fieldtype(P, :rightenv)
end

function environment_halves(O::Union{FiniteMPO, InfiniteMPO}, ::Type{G}, N) where {G}
    W = eltype(O)
    (G <: MPSTensor && W <: MPOTensor && isconcretetype(W)) || return nothing
    AC = PreparedHalves{halftypes(Val(1), G, W)..., G}(N)
    AC2 = PreparedHalves{halftypes(Val(2), G, W)..., G}(N)
    return (; AC, AC2)
end

prepare_operator_left(n::Val, O::Union{FiniteMPO, InfiniteMPO}, envs, GL, site, backend, allocator) =
    prepare_operator_left(n, GL, O[site], backend, allocator)
prepare_operator_right(n::Val, O::Union{FiniteMPO, InfiniteMPO}, envs, GR, site, backend, allocator) =
    prepare_operator_right(n, GR, O[site], backend, allocator)

assemble_operator_halves(L::AbstractTensorMap, R::AbstractTensorMap, backend, allocator) =
    PrecomputedDerivative(L, R, backend, allocator)

function hamiltonian_from_halves(n::Val{N}, site, below, envs, backend, allocator) where {N}
    L = lefthalf(n, envs, site, below; backend, allocator)
    R = righthalf(n, envs, site + N - 1, below; backend, allocator)
    return assemble_operator_halves(L, R, backend, allocator)
end
