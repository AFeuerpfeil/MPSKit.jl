include("precomputed_plan.jl")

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

# Resolve the `prepare` argument accepted by `C_hamiltonian`/`AC_hamiltonian`/`AC2_hamiltonian`.
# Accepts `Bool` (legacy API: `true` → `:auto`, `false` → `:never`) or `Symbol` (`:auto`, `:never`, `:always`).
# Returns `(do_prepare::Bool, force_prepare::Bool)` where `force_prepare` bypasses VRAM/RAM budgets.
@inline function _resolve_prepare_flag(prepare::Bool)::Tuple{Bool, Bool}
    return (prepare, false)
end
@inline function _resolve_prepare_flag(prepare::Symbol)::Tuple{Bool, Bool}
    prepare === :auto && return (true, false)
    prepare === :never && return (false, false)
    prepare === :always && return (true, true)
    throw(ArgumentError("invalid prepare=$(repr(prepare)), expected Bool or one of :auto, :never, :always"))
end

# Constructors
# ------------
function C_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    do_prepare, force_prepare = _resolve_prepare_flag(prepare)
    GL = leftenv(envs, site + 1, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    H_C = MPO_C_Hamiltonian(GL, GR, backend, allocator)
    do_prepare || return H_C
    M = TensorKit.storagetype(H_C.leftenv)
    is_dev = _is_device_storage(M)
    if !force_prepare && !_should_prepare_with_fast_upper(_fast_c_prepare_upper_bytes(GL, GR), H_C, M, is_dev)
        return H_C
    end
    return _try_prepare_op(:mpo_c, H_C, is_dev)
end
function AC_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    do_prepare, force_prepare = _resolve_prepare_flag(prepare)
    O = isnothing(operator) ? nothing : operator[site]
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    M = TensorKit.storagetype(GL)
    is_dev = _is_device_storage(M)
    use_halves = do_prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs)
    if use_halves && !_tier_log_enabled()
        allow = if force_prepare
            true
        else
            frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
            if frac == 0.0
                false
            elseif isinf(frac) || _halves_cached(Val(1), site, envs, GL, GR)
                true
            else
                fast_u = _fast_ac_prepare_upper_bytes(GL, O, GR)
                ok, free_f = _should_prepare_fast_with_budget(fast_u, frac, M, is_dev)
                if ok
                    true
                else
                    est = _estimated_prepared_env_bytes(MPO_AC_Hamiltonian(GL, O, GR, backend, allocator))
                    ok2 = _should_prepare_with_free(est, frac, free_f)
                    ok2 && _note_host_prepare_bytes!(est, is_dev)
                    ok2
                end
            end
        end
        if allow
            H_h = _try_hamiltonian_from_halves(:mpo_ac, Val(1), site, below, envs, backend, allocator, is_dev)
            isnothing(H_h) || return H_h
        end
        return MPO_AC_Hamiltonian(GL, O, GR, backend, allocator)
    end
    H_AC = MPO_AC_Hamiltonian(GL, O, GR, backend, allocator)
    if _tier_log_enabled()
        est = _estimated_prepared_env_bytes(H_AC)
        prepared = do_prepare && (force_prepare || _should_prepare_bytes(est, M))
        reason = !do_prepare ? :disabled : (force_prepare ? :forced : (prepared ? :within_budget : :budget))
        _log_tier_decision(
            :prepare_decision, (:mpo_ac, prepared, reason, is_dev),
            "Operator prepare decision";
            op = :mpo_ac, prepared, reason,
            est_bytes = est,
            fraction = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction(),
            is_device = is_dev,
        )
    else
        prepared = if !do_prepare
            false
        elseif force_prepare
            true
        else
            _should_prepare_with_fast_upper(_fast_ac_prepare_upper_bytes(GL, O, GR), H_AC, M, is_dev)
        end
    end
    prepared || return H_AC
    if use_halves
        H_h = _try_hamiltonian_from_halves(:mpo_ac, Val(1), site, below, envs, backend, allocator, is_dev)
        return isnothing(H_h) ? H_AC : H_h
    end
    return _try_prepare_op(:mpo_ac, H_AC, is_dev)
end
function AC2_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    do_prepare, force_prepare = _resolve_prepare_flag(prepare)
    O1, O2 = isnothing(operator) ? (nothing, nothing) : (operator[site], operator[site + 1])
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site + 1, below; backend, allocator)
    M = TensorKit.storagetype(GL)
    is_dev = _is_device_storage(M)
    use_halves = do_prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs)
    if use_halves && !_tier_log_enabled()
        allow = if force_prepare
            true
        else
            frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
            if frac == 0.0
                false
            elseif isinf(frac) || _halves_cached(Val(2), site, envs, GL, GR)
                true
            else
                fast_u = _fast_ac2_prepare_upper_bytes(GL, O1, O2, GR)
                ok, free_f = _should_prepare_fast_with_budget(fast_u, frac, M, is_dev)
                if ok
                    true
                else
                    est = _estimated_prepared_env_bytes(MPO_AC2_Hamiltonian(GL, O1, O2, GR, backend, allocator))
                    ok2 = _should_prepare_with_free(est, frac, free_f)
                    ok2 && _note_host_prepare_bytes!(est, is_dev)
                    ok2
                end
            end
        end
        if allow
            H_h = _try_hamiltonian_from_halves(:mpo_ac2, Val(2), site, below, envs, backend, allocator, is_dev)
            isnothing(H_h) || return H_h
        end
        return MPO_AC2_Hamiltonian(GL, O1, O2, GR, backend, allocator)
    end
    H_AC2 = MPO_AC2_Hamiltonian(GL, O1, O2, GR, backend, allocator)
    if _tier_log_enabled()
        est = _estimated_prepared_env_bytes(H_AC2)
        prepared = do_prepare && (force_prepare || _should_prepare_bytes(est, M))
        reason = !do_prepare ? :disabled : (force_prepare ? :forced : (prepared ? :within_budget : :budget))
        _log_tier_decision(
            :prepare_decision, (:mpo_ac2, prepared, reason, is_dev),
            "Operator prepare decision";
            op = :mpo_ac2, prepared, reason,
            est_bytes = est,
            fraction = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction(),
            is_device = is_dev,
        )
    else
        prepared = if !do_prepare
            false
        elseif force_prepare
            true
        else
            _should_prepare_with_fast_upper(_fast_ac2_prepare_upper_bytes(GL, O1, O2, GR), H_AC2, M, is_dev)
        end
    end
    prepared || return H_AC2
    if use_halves
        H_h = _try_hamiltonian_from_halves(:mpo_ac2, Val(2), site, below, envs, backend, allocator, is_dev)
        return isnothing(H_h) ? H_AC2 : H_h
    end
    return _try_prepare_op(:mpo_ac2, H_AC2, is_dev)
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
    y_bw = _maybe_blockwise_c(h, x, nothing)
    isnothing(y_bw) || return y_bw
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1; -2] ≔ h.leftenv[-1 3; 1] * x[1; 2] * h.rightenv[2 3; -2]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})(x::MPSTensor)
    y_bw = _maybe_blockwise_ac(h, x, nothing)
    isnothing(y_bw) || return y_bw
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
    y_bw = _maybe_blockwise_ac2(h, x, nothing)
    isnothing(y_bw) || return y_bw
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

# Weak registry of host-backed `PrecomputedDerivative` instances for E2 MEMLOG `host_breakdown`
# (only populated when `Defaults.memlog_enabled()` is true -> zero overhead when MEMLOG is off).
const _TRACKED_PREPARED_HOST_LOCK = ReentrantLock()
const _TRACKED_PREPARED_HOST_OPS = WeakKeyDict{Any, Int64}()

function _track_prepared_host_op!(op, nbytes::Int64)
    nbytes > 0 || return op
    @lock _TRACKED_PREPARED_HOST_LOCK begin
        _TRACKED_PREPARED_HOST_OPS[op] = nbytes
    end
    return op
end

function _tracked_prepared_host_op_bytes()::Int64
    total = Int64(0)
    @lock _TRACKED_PREPARED_HOST_LOCK begin
        for nb in values(_TRACKED_PREPARED_HOST_OPS)
            total += nb
        end
    end
    return total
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
        op = new{T, S, M, N₁, N₂, N₃, N₄, B, A, LF, RF}(
            leftenv, rightenv, leftenv_fused, rightenv_fused, plan, backend, allocator
        )
        if M <: HostStorage && Defaults.memlog_enabled()
            nb = Int64(sizeof(leftenv.data)) + Int64(sizeof(rightenv.data))
            leftenv_fused.data !== leftenv.data && (nb += Int64(sizeof(leftenv_fused.data)))
            rightenv_fused.data !== rightenv.data && (nb += Int64(sizeof(rightenv_fused.data)))
            _track_prepared_host_op!(op, nb)
        end
        return op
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

function _free_prepared!(op::PrecomputedDerivative, free_lr::Bool, keep...)
    return _free_prepared_precomputed!(op, free_lr, keep...)
end
_free_prepared!(op::PrecomputedDerivative, keep...) = _free_prepared!(op, false, keep...)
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

@inline _mpo_op_scalartype(::Type{Nothing}) = Bool
@inline _mpo_op_scalartype(::Type{T}) where {T <: Number} = T
@inline _mpo_op_scalartype(::Type{T}) where {T} = scalartype(T)
@inline function VectorInterface.scalartype(
        ::Type{<:MPODerivativeOperator{L, O, R}}
    ) where {L, O <: Tuple, R}
    T = promote_type(scalartype(L), scalartype(R))
    for Ot in fieldtypes(O)
        T = promote_type(T, _mpo_op_scalartype(Ot))
    end
    return T
end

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
    leftenv_src, left_copied = _unwrap_or_densify_env(H.leftenv)
    leftenv = nothing
    rightenv = nothing
    right_copied = false
    try
        leftenv = _transpose_tail(leftenv_src)
        if left_copied
            left_copied = false
            _is_device_tensor(leftenv_src) && !_may_alias_conservative(leftenv, leftenv_src) &&
                _free_temp_gpu_tensor!(leftenv_src)
        end
        rightenv, right_copied = _unwrap_or_densify_env(H.rightenv)
        return prepared_operator_type(typeof(H))(leftenv, rightenv, H.backend, H.allocator)
    catch
        if left_copied && _is_device_tensor(leftenv_src)
            _free_gpu_if_unaliased!(leftenv_src, H.leftenv)
        end
        if !isnothing(leftenv) && _is_device_tensor(leftenv)
            _free_gpu_if_unaliased!(leftenv, H.leftenv)
        end
        if right_copied && !isnothing(rightenv) && _is_device_tensor(rightenv)
            _free_gpu_if_unaliased!(rightenv, H.rightenv)
        end
        rethrow()
    end
end

# Device-aware / RAM-aware policy for skipping `prepare_operator!!` when the transient peak of
# the prepared environment would exceed a fraction of free device VRAM
# (`ENV["MPSKIT_PREPARE_VRAM_FRACTION"]`, default `0.25`) or free CPU RAM
# (`ENV["MPSKIT_PREPARE_RAM_FRACTION"]`, default `0.25`).
# Set the fraction to `0` to always skip preparing, or `>= 1` / `Inf` to always prepare.
const _DEFAULT_PREPARE_VRAM_FRACTION = 0.25
const _DEFAULT_PREPARE_RAM_FRACTION = 0.25
# When the free-memory query fails (`nothing`), fail closed above this estimate so small unit
# tests or restricted containers still prepare tiny operators while large operators do not OOM.
const _UNKNOWN_MEM_PREPARE_LIMIT_BYTES = 64 * 1024 * 1024

# Optional test hook invoked right before `prepare_operator!!` / `hamiltonian_from_halves`
# inside `_try_prepare_operator(op_tag, ...)`. Set to a callable `tag -> nothing` (which may
# throw `OutOfMemoryError()` or `CUDA.OutOfGPUMemoryError(...)`) in tests only; honored only
# inside `Defaults._with_test_hooks(...)`.
const _PREPARE_OOM_HOOK = Ref{Any}(nothing)
@inline _prepare_oom_hook() = Defaults._test_hooks_enabled() ? _PREPARE_OOM_HOOK[] : nothing

@inline _device_free_vram_bytes(::Type{M}) where {M} = device_free_bytes(M)
@inline _is_prepare_oom_error(err)::Bool = err isa OutOfMemoryError || _is_oom_error(err)

@noinline function _log_prepare_oom_once(op_tag::Symbol, is_dev::Bool, err)::Nothing
    if _should_log_decision(:prepare_oom, (op_tag, is_dev))
        @warn "Operator preparation hit OOM; falling back to unprepared path" op = op_tag is_device = is_dev exception = err _group = :mpskit_warning
    end
    if _tier_log_enabled()
        _log_tier_decision(
            :prepare_decision, (op_tag, false, :oom_fallback, is_dev),
            "Operator prepare OOM fallback";
            op = op_tag, prepared = false, reason = :oom_fallback,
            is_device = is_dev,
        )
    end
    return nothing
end

@noinline function _prepare_oom_reclaim!(pins::Tuple = ())::Bool
    is_capturing(active_device_backend()) && return false
    if isempty(pins)
        reclaim_device_memory!(; gc = true)
    else
        _reclaim_device_memory_with_pins!(pins; gc = true)
    end
    return true
end

function _try_prepare_operator(op_tag::Symbol, f_prepare::F1, f_fallback::F2, is_dev::Bool, pins::Tuple = ()) where {F1, F2}
    is_dev || return _try_prepare_operator_impl(op_tag, f_prepare, f_fallback, false, pins)
    return _with_reclaim_pins(pins) do
        _try_prepare_operator_impl(op_tag, f_prepare, f_fallback, true, pins)
    end
end

function _try_prepare_operator_impl(op_tag::Symbol, f_prepare::F1, f_fallback::F2, is_dev::Bool, pins::Tuple) where {F1, F2}
    hook = _prepare_oom_hook()
    try
        isnothing(hook) || hook(op_tag)
        return f_prepare()
    catch err
        if _is_prepare_oom_error(err) && _prepare_oom_reclaim!(pins)
            _log_prepare_oom_once(op_tag, is_dev, err)
            return f_fallback()
        end
        rethrow()
    end
end

function _try_prepare_op(op_tag::Symbol, H, is_dev::Bool)
    is_dev || return _try_prepare_op_impl(op_tag, H, false)
    return _with_reclaim_pins(H) do
        _try_prepare_op_impl(op_tag, H, true)
    end
end

function _try_prepare_op_impl(op_tag::Symbol, H, is_dev::Bool)
    hook = _prepare_oom_hook()
    try
        isnothing(hook) || hook(op_tag)
        return prepare_operator!!(H)
    catch err
        if _is_prepare_oom_error(err) && _prepare_oom_reclaim!((H,))
            _log_prepare_oom_once(op_tag, is_dev, err)
            return H
        end
        rethrow()
    end
end

function _try_hamiltonian_from_halves(
        op_tag::Symbol, n::Val{N}, site::Int, below, envs, backend, allocator, is_dev::Bool
    ) where {N}
    is_dev || return _try_hamiltonian_from_halves_impl(op_tag, n, site, below, envs, backend, allocator, false)
    return _with_reclaim_pins(envs) do
        _try_hamiltonian_from_halves_impl(op_tag, n, site, below, envs, backend, allocator, true)
    end
end

function _try_hamiltonian_from_halves_impl(
        op_tag::Symbol, n::Val{N}, site::Int, below, envs, backend, allocator, is_dev::Bool
    ) where {N}
    hook = _prepare_oom_hook()
    try
        isnothing(hook) || hook(op_tag)
        return hamiltonian_from_halves(n, site, below, envs, backend, allocator)
    catch err
        if _is_prepare_oom_error(err) && _prepare_oom_reclaim!((envs,))
            _log_prepare_oom_once(op_tag, is_dev, err)
            return nothing
        end
        rethrow()
    end
end

function _prepare_fraction(envkey::String, default::Float64)::Float64
    raw = get(ENV, envkey, "")
    isempty(raw) && return default
    val = tryparse(Float64, strip(raw))
    if val === nothing || isnan(val) || val < 0.0
        throw(ArgumentError("invalid $envkey=$(repr(raw)), expected a non-negative Float64"))
    end
    return val
end
const _CACHE_PREPARE_VRAM_FRAC = Defaults._CachedConfig{Float64}(_DEFAULT_PREPARE_VRAM_FRACTION)
const _CACHE_PREPARE_RAM_FRAC = Defaults._CachedConfig{Float64}(_DEFAULT_PREPARE_RAM_FRACTION)

@inline function _prepare_vram_fraction()::Float64
    ov = Defaults._current_config_override(:prepare_vram_fraction)
    ov !== nothing && return Defaults._parse_host_fraction_setting(ov, "with_config(prepare_vram_fraction)")
    return Defaults._get_cached_config(_CACHE_PREPARE_VRAM_FRAC) do
        _prepare_fraction("MPSKIT_PREPARE_VRAM_FRACTION", _DEFAULT_PREPARE_VRAM_FRACTION)
    end
end
@inline function _prepare_ram_fraction()::Float64
    ov = Defaults._current_config_override(:prepare_ram_fraction)
    ov !== nothing && return Defaults._parse_host_fraction_setting(ov, "with_config(prepare_ram_fraction)")
    return Defaults._get_cached_config(_CACHE_PREPARE_RAM_FRAC) do
        _prepare_fraction("MPSKIT_PREPARE_RAM_FRACTION", _DEFAULT_PREPARE_RAM_FRACTION)
    end
end

@inline _collapse_sumspace(s) = s isa SumSpace ? BlockTensorKit.oplus(s) : s

@inline function _tensor_storage_bytes(t::TensorMap)::Int
    return length(t.data) * sizeof(eltype(t.data))
end
@inline function _tensor_storage_bytes(t::AbstractBlockTensorMap)::Int
    total = 0
    for b in BlockTensorKit.nonzero_values(t)
        total += _tensor_storage_bytes(b)
    end
    return total
end
@inline _tensor_storage_bytes(::Any) = 0

# CUDA.jl passes `bytesize` unrounded to `cuMemAllocFromPoolAsync`
# (`CUDACore/lib/cudadrv/memory.jl`), and on NVIDIA A100-SXM4-40GB (driver 12.4.0,
# `stream_ordered = true`) `MEMPOOL_ATTR_USED_MEM_CURRENT`/`_HIGH` report 1 B deltas
# (measured for 1, 100, 256, 257, 512, 513, 1000, 1024, 1025 B allocations). Keep a
# conservative 512 B per-block alignment margin on device to absorb driver suballocation /
# pointer alignment (256-512 B) without inflating host estimates (`align = 1` on CPU).
const _GPU_ALLOC_ALIGN_BYTES = 512
@inline _align_up_bytes(n::Int, align::Int)::Int = n <= 0 ? 0 : ((n + align - 1) & ~(align - 1))

@inline function _tensor_aligned_bytes(t::TensorMap, align::Int)::Int
    return _align_up_bytes(_tensor_storage_bytes(t), align)
end
@inline function _tensor_aligned_bytes(t::AbstractBlockTensorMap, align::Int)::Int
    align <= 1 && return _tensor_storage_bytes(t)
    total = 0
    for b in BlockTensorKit.nonzero_values(t)
        total += _tensor_aligned_bytes(b, align)
    end
    return total
end
@inline _tensor_aligned_bytes(::Any, ::Int)::Int = 0

@inline function _prepared_alloc_align(t)::Int
    return _is_device_storage(TensorKit.storagetype(t)) ? _GPU_ALLOC_ALIGN_BYTES : 1
end

@inline function _prepared_input_scratch_bytes(t, align::Int)::Int
    return align <= 1 ? _tensor_storage_bytes(t) : _tensor_aligned_bytes(t, align)
end

@inline _sumspace_size(s)::Int = s isa SumSpace ? length(s) : 1
@inline _input_block_count(t::AbstractBlockTensorMap)::Int = BlockTensorKit.nonzero_length(t)
@inline _input_block_count(::TensorMap)::Int = 1
@inline _input_block_count(::Any)::Int = 0

@inline function _output_block_count(::Val{:left}, GL, O)::Int128
    return Int128(_sumspace_size(codomain(GL)[1])) * Int128(_sumspace_size(domain(GL)[1])) *
        Int128(_sumspace_size(codomain(O)[2])) * Int128(_sumspace_size(domain(O)[1])) *
        Int128(_sumspace_size(domain(O)[2]))
end
@inline function _output_block_count(::Val{:right}, GR, O)::Int128
    return Int128(_sumspace_size(codomain(GR)[1])) * Int128(_sumspace_size(domain(GR)[1])) *
        Int128(_sumspace_size(codomain(O)[1])) * Int128(_sumspace_size(codomain(O)[2])) *
        Int128(_sumspace_size(domain(O)[1]))
end

@inline function _output_align_pad(side::Val, G, O, align::Int)::Float64
    align <= 1 && return 0.0
    return 2.0 * Float64(_output_block_count(side, G, O)) * Float64(align - 1)
end

# Shared alignment-padding helper used by both detailed (`_estimated_prepared_env_bytes`)
# and fast (`_fast_ac*_prepare_upper_bytes`) estimators. Input padding uses actual nonzero
# block counts (`nonzero_length`); output padding uses the product of `SumSpace` sizes over
# the output legs of `GL_O` (left) or `O_GR` (right), accounting for `2×` concurrent output
# temporaries (`GL_O`/`O_GR` and `Cnew`/`tdense`). Returns `(input_pad, output_pad)` as `Float64`.
@inline function _prepare_align_pad_components(side::Val, G, O, align::Int)::Tuple{Float64, Float64}
    align <= 1 && return (0.0, 0.0)
    n_in = Float64(_input_block_count(G)) + Float64(_input_block_count(O))
    return (n_in * Float64(align - 1), _output_align_pad(side, G, O, align))
end

@inline function _prepared_output_align_pad(side::Val, G, O, align::Int)::Int
    return ceil(Int, min(_output_align_pad(side, G, O, align), Float64(typemax(Int) ÷ 4)))
end

@inline function _dense_tensor_bytes(t::TensorMap)::Int
    return _tensor_storage_bytes(t)
end
@inline function _space_dim_bytes(V, ::Type{T})::Int where {T}
    # Use `ceil(Int, ...)` in `Float64` so non-integer quantum dimensions (e.g. `FibonacciAnyon`,
    # where `dim(V)` is a `Float64`) never throw `InexactError`, and saturate safely to avoid
    # signed `Int` overflow when summing multiple terms.
    bytes = Float64(dim(V)) * Float64(sizeof(T))
    return ceil(Int, min(bytes, Float64(typemax(Int) ÷ 8)))
end

@inline function _dense_tensor_bytes(t::AbstractBlockTensorMap)::Int
    S = spacetype(t)
    V = ProductSpace{S, numout(t)}(_collapse_sumspace.(codomain(t).spaces)) ←
        ProductSpace{S, numin(t)}(_collapse_sumspace.(domain(t).spaces))
    return _space_dim_bytes(V, scalartype(t))
end
@inline _dense_tensor_bytes(::Any)::Int = 0

@inline function _try_single_nonempty_block(t::AbstractBlockTensorMap)
    if length(t) == 1
        return (!BlockTensorKit.issparse(t) || BlockTensorKit.nonzero_length(t) == 1) ? only(t) : nothing
    end
    found = nothing
    for I in eachindex(t)
        BlockTensorKit.issparse(t) && !haskey(t, I) && continue
        b = t[I]
        if dim(space(b)) > 0
            isnothing(found) || return nothing
            found = b
        end
    end
    isnothing(found) && return nothing
    S = spacetype(t)
    V = ProductSpace{S, numout(t)}(_collapse_sumspace.(codomain(t).spaces)) ←
        ProductSpace{S, numin(t)}(_collapse_sumspace.(domain(t).spaces))
    return space(found) == V ? found : nothing
end

@inline function _needs_dense_copy(t::AbstractBlockTensorMap)::Bool
    return isnothing(_try_single_nonempty_block(t))
end
@inline _needs_dense_copy(::TensorMap)::Bool = false
@inline _needs_dense_copy(::Any)::Bool = false

@inline function _unwrap_or_densify_env(t::TensorMap)
    return (t, false)
end
@inline function _unwrap_or_densify_env(t::AbstractBlockTensorMap)
    blk = _try_single_nonempty_block(t)
    isnothing(blk) || return (blk, false)
    return (TensorMap(t), true)
end
@inline function _unwrap_or_densify_env(t)
    return (t, false)
end

@inline function _estimated_prepared_left_bytes(GL, O)::Int
    (GL isa AbstractTensorMap && O isa AbstractTensorMap) || return 0
    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(O))
    S = TensorKit.check_spacetype(GL, O)
    V = (_collapse_sumspace(codomain(GL)[1]) ⊗ _collapse_sumspace(codomain(O)[2]) ⊗ _collapse_sumspace(domain(O)[2])') ←
        (_collapse_sumspace(domain(GL)[1]) ⊗ _collapse_sumspace(domain(O)[1]))
    return _space_dim_bytes(V, TC)
end

@inline function _estimated_prepared_right_bytes(GR, O)::Int
    (GR isa AbstractTensorMap && O isa AbstractTensorMap) || return 0
    TC = TensorOperations.promote_contract(scalartype(O), scalartype(GR))
    S = TensorKit.check_spacetype(O, GR)
    # O_GR[-1 -2; -4 -5 -3] = O[-3 -5; -2 1] * GR[-1 1; -4]
    V = (_collapse_sumspace(codomain(GR)[1]) ⊗ _collapse_sumspace(domain(O)[1])') ←
        (_collapse_sumspace(domain(GR)[1]) ⊗ _collapse_sumspace(codomain(O)[2])' ⊗ _collapse_sumspace(codomain(O)[1])')
    return _space_dim_bytes(V, TC)
end

@inline function _is_trivial_braiding_sector(::Type{I})::Bool where {I <: Sector}
    return BraidingStyle(I) isa Bosonic && FusionStyle(I) isa UniqueFusion
end

@inline function _is_trivial_braiding_id(Oij::BraidingTensor)::Bool
    I = sectortype(Oij)
    BraidingStyle(I) isa Bosonic || return false
    FusionStyle(I) isa UniqueFusion && return true
    return all(isunit, sectors(codomain(Oij)[1]))
end

@inline _may_contain_braiding(::TensorMap)::Bool = false
@inline _may_contain_braiding(::JordanMPOTensor)::Bool = true
@inline _may_contain_braiding(t::AbstractBlockTensorMap)::Bool = !(eltype(t) <: TensorMap)
@inline _may_contain_braiding(::Any)::Bool = false

@inline function _prepared_braiding_cache_bytes(O, ::Type{TC}, align::Int)::Int where {TC}
    _may_contain_braiding(O) || return 0
    if O isa JordanMPOTensor
        isempty(O.scalars) && return 0
        if _is_trivial_braiding_sector(sectortype(O))
            V_phys = _collapse_sumspace(codomain(O)[2]) ← _collapse_sumspace(domain(O)[1])
            return _align_up_bytes(_space_dim_bytes(V_phys, TC), align)
        end
        max_b = 0
        for K in keys(O.scalars)
            V_k = eachspace(O)[K]
            b = (BraidingStyle(sectortype(O)) isa Bosonic && all(isunit, sectors(codomain(V_k)[1]))) ?
                _space_dim_bytes(codomain(V_k)[2] ← domain(V_k)[1], TC) :
                _space_dim_bytes(V_k, TC)
            max_b = max(max_b, b)
        end
        return _align_up_bytes(max_b, align)
    end
    max_b = 0
    for v in BlockTensorKit.nonzero_values(O)
        v isa BraidingTensor || continue
        b = _is_trivial_braiding_id(v) ?
            _space_dim_bytes(codomain(v)[2] ← domain(v)[1], TC) :
            _space_dim_bytes(space(v), TC)
        max_b = max(max_b, b)
    end
    return max_b == 0 ? 0 : _align_up_bytes(max_b, align)
end

@inline function _fast_braiding_cache_upper_bytes(
        O, d_p::Float64, D_in::Float64, D_out::Float64, sz::Float64, align::Int
    )::Float64
    _may_contain_braiding(O) || return 0.0
    raw = _is_trivial_braiding_sector(sectortype(O)) ? (d_p * sz) : (D_in * D_out * d_p * sz)
    return raw + (align > 1 ? Float64(align - 1) : 0.0)
end

@inline function _estimated_prepared_env_bytes(H::MPO_AC_Hamiltonian)::Int
    # Transient peak during `prepare_operator_left` is `2 * L_bytes` (GL_O and Cnew during
    # `_block_blas_contract!`, or GL_O + tdense during `_fuse_env`), plus the permuted contraction
    # input temporaries (`|GL| + |O|`, plus any bounded 1-entry braiding/idP cache, aligned per
    # block on device to account for pool rounding), and `L_bytes + R_copy` if
    # `prepare_operator_right(Val(1))` densifies GR.
    O = only(H.operators)
    O isa AbstractTensorMap || return 0
    align = _prepared_alloc_align(H.leftenv)
    L_bytes = _estimated_prepared_left_bytes(H.leftenv, O)
    L_copy = _align_up_bytes(L_bytes, align)
    R_copy = _needs_dense_copy(H.rightenv) ? _align_up_bytes(_dense_tensor_bytes(H.rightenv), align) : 0
    gl_bytes = _prepared_input_scratch_bytes(H.leftenv, align)
    o_bytes = _prepared_input_scratch_bytes(O, align)
    TC_l = TensorOperations.promote_contract(scalartype(H.leftenv), scalartype(O))
    id_bytes = _prepared_braiding_cache_bytes(O, TC_l, align)
    out_pad = _prepared_output_align_pad(Val(:left), H.leftenv, O, align)
    return max(2 * L_bytes + gl_bytes + o_bytes + id_bytes + out_pad, L_copy + R_copy)
end
@inline function _estimated_prepared_env_bytes(H::MPO_AC2_Hamiltonian)::Int
    # Step 1 (`prepare_operator_left`): peaks at `2 * L_bytes + |GL| + |O1| + |id1|`, leaves `L_bytes` live.
    # Step 2 (`prepare_operator_right`): peaks at `2 * R_bytes + |GR| + |O2| + |id2|` while `L_bytes` is live.
    # Include input env, operator, and bounded 1-entry braiding/idP cache scratch (aligned per block on device).
    O1, O2 = H.operators
    (O1 isa AbstractTensorMap && O2 isa AbstractTensorMap) || return 0
    align = _prepared_alloc_align(H.leftenv)
    L_bytes = _estimated_prepared_left_bytes(H.leftenv, O1)
    L_live = _align_up_bytes(L_bytes, align)
    R_bytes = _estimated_prepared_right_bytes(H.rightenv, O2)
    gl_bytes = _prepared_input_scratch_bytes(H.leftenv, align)
    gr_bytes = _prepared_input_scratch_bytes(H.rightenv, align)
    o1_bytes = _prepared_input_scratch_bytes(O1, align)
    o2_bytes = _prepared_input_scratch_bytes(O2, align)
    TC_l = TensorOperations.promote_contract(scalartype(H.leftenv), scalartype(O1))
    TC_r = TensorOperations.promote_contract(scalartype(O2), scalartype(H.rightenv))
    id1_bytes = _prepared_braiding_cache_bytes(O1, TC_l, align)
    id2_bytes = _prepared_braiding_cache_bytes(O2, TC_r, align)
    pad_l = _prepared_output_align_pad(Val(:left), H.leftenv, O1, align)
    pad_r = _prepared_output_align_pad(Val(:right), H.rightenv, O2, align)
    return max(
        2 * L_bytes + gl_bytes + o1_bytes + id1_bytes + pad_l,
        L_live + 2 * R_bytes + gr_bytes + o2_bytes + id2_bytes + pad_r,
    )
end
@inline function _estimated_prepared_env_bytes(H::MPO_C_Hamiltonian)::Int
    H.leftenv isa MPSTensor || return 0
    align = _prepared_alloc_align(H.leftenv)
    L_dense = _align_up_bytes(_dense_tensor_bytes(H.leftenv), align)
    L_copy = _needs_dense_copy(H.leftenv) ? L_dense : 0
    R_copy = _needs_dense_copy(H.rightenv) ? _align_up_bytes(_dense_tensor_bytes(H.rightenv), align) : 0
    return max(L_copy + L_dense, L_dense + R_copy)
end
@inline _estimated_prepared_env_bytes(::PrecomputedDerivative)::Int = 0
@inline _estimated_prepared_env_bytes(::Missing)::Int = 0

# Zero-allocation, overflow-free `Float64` upper bounds on transient prepare bytes (ignoring
# symmetry block-sparsity and internal Jordan sparsity). Because `dim(Hom(V, W)) <= dim(V)*dim(W)`
# for all fusion categories, `exact <= upper` always holds; if `upper` fits in the budget we skip
# constructing `ProductSpace`s or slicing `JordanMPOTensor` blocks.
@inline function _fast_c_prepare_upper_bytes(GL, GR)::Float64
    (GL isa MPSTensor && GR isa MPSTensor) || return 0.0
    sz_l = Float64(sizeof(scalartype(GL)))
    sz_r = Float64(sizeof(scalartype(GR)))
    L_max = Float64(dim(codomain(GL)[1])) * Float64(dim(codomain(GL)[2])) * Float64(dim(domain(GL)[1])) * sz_l
    R_max = Float64(dim(codomain(GR)[1])) * Float64(dim(codomain(GR)[2])) * Float64(dim(domain(GR)[1])) * sz_r
    align = _prepared_alloc_align(GL)
    pad = align > 1 ? 2.0 * Float64(align - 1) : 0.0
    return max(2.0 * L_max, L_max + R_max) + pad
end
@inline function _fast_ac_prepare_upper_bytes(GL, O, GR)::Float64
    (GL isa AbstractTensorMap && O isa AbstractTensorMap && GR isa AbstractTensorMap) || return 0.0
    sz = Float64(sizeof(promote_type(scalartype(GL), scalartype(O), scalartype(GR))))
    d_l = Float64(dim(codomain(GL)[1])) * Float64(dim(domain(GL)[1]))
    d_r = Float64(dim(codomain(GR)[1])) * Float64(dim(domain(GR)[1]))
    d_p = Float64(dim(codomain(O)[2])) * Float64(dim(domain(O)[1]))
    D_in = Float64(dim(codomain(O)[1]))
    D_out = Float64(dim(domain(O)[2]))
    L_max = d_l * d_p * D_out * sz
    GL_max = d_l * D_in * sz
    GR_max = d_r * D_out * sz
    O_max = D_in * D_out * d_p * sz
    align = _prepared_alloc_align(GL)
    id_max = _fast_braiding_cache_upper_bytes(O, d_p, D_in, D_out, sz, align)
    in_pad, out_pad = _prepare_align_pad_components(Val(:left), GL, O, align)
    pad_r_copy = align > 1 ? 2.0 * Float64(align - 1) : 0.0
    perm_max = d_r * d_p * sz
    return max(2.0 * L_max + GL_max + O_max + id_max + in_pad + out_pad, L_max + GR_max + pad_r_copy) + perm_max
end
@inline function _fast_ac2_prepare_upper_bytes(GL, O1, O2, GR)::Float64
    (
        GL isa AbstractTensorMap && O1 isa AbstractTensorMap &&
        O2 isa AbstractTensorMap && GR isa AbstractTensorMap
    ) || return 0.0
    sz = Float64(sizeof(promote_type(scalartype(GL), scalartype(O1), scalartype(O2), scalartype(GR))))
    d_l = Float64(dim(codomain(GL)[1])) * Float64(dim(domain(GL)[1]))
    d_r = Float64(dim(codomain(GR)[1])) * Float64(dim(domain(GR)[1]))
    d_p1 = Float64(dim(codomain(O1)[2])) * Float64(dim(domain(O1)[1]))
    d_p2 = Float64(dim(codomain(O2)[2])) * Float64(dim(domain(O2)[1]))
    D1_in = Float64(dim(codomain(O1)[1]))
    D_mid = Float64(dim(domain(O1)[2]))
    D2_out = Float64(dim(domain(O2)[2]))
    L_max = d_l * d_p1 * D_mid * sz
    R_max = d_r * d_p2 * D_mid * sz
    GL_max = d_l * D1_in * sz
    GR_max = d_r * D2_out * sz
    O1_max = D1_in * D_mid * d_p1 * sz
    O2_max = D_mid * D2_out * d_p2 * sz
    align = _prepared_alloc_align(GL)
    id1_max = _fast_braiding_cache_upper_bytes(O1, d_p1, D1_in, D_mid, sz, align)
    id2_max = _fast_braiding_cache_upper_bytes(O2, d_p2, D_mid, D2_out, sz, align)
    in_pad_l, out_pad_l = _prepare_align_pad_components(Val(:left), GL, O1, align)
    in_pad_r, out_pad_r = _prepare_align_pad_components(Val(:right), GR, O2, align)
    pad_l_live = align > 1 ? Float64(align - 1) : 0.0
    perm_max = (d_r + d_l) * d_p1 * d_p2 * sz
    return max(
        2.0 * L_max + GL_max + O1_max + id1_max + in_pad_l + out_pad_l,
        L_max + pad_l_live + 2.0 * R_max + GR_max + O2_max + id2_max + in_pad_r + out_pad_r,
    ) + perm_max
end

@inline function _halves_cached(n::Val{N}, site::Int, envs::FiniteEnvironments, GL, GR)::Bool where {N}
    has_halves(envs) || return false
    halves = halfstorage(envs, n)
    return halves.lsources[site] === GL && halves.rsources[site + N - 1] === GR
end
@inline _halves_cached(::Val, ::Int, envs, GL, GR)::Bool = false

# Cache the host memory limit (cgroup/SLURM/total) using `Defaults._CachedConfig` so host-side
# budget checks on finite CPU sweeps do not re-open `/sys/fs/cgroup` on every site and remain
# invalidated by `reload_config!()`.
const _CACHE_PREPARE_HOST_LIMIT = Defaults._CachedConfig{Int64}(Int64(0))
@inline _prepare_host_limit_bytes()::Int64 = Defaults._get_cached_config(_CACHE_PREPARE_HOST_LIMIT) do
    Defaults._host_memory_limit_bytes()
end

# Static physical total memory cached once via `Defaults._CachedConfig` so hot paths never call
# `Sys.total_memory()` (~96 µs / `/proc/meminfo` open) on every site update.
const _CACHE_PREPARE_HOST_TOTAL = Defaults._CachedConfig{Int64}(Int64(0))
@inline _prepare_host_total_bytes()::Int64 = Defaults._get_cached_config(_CACHE_PREPARE_HOST_TOTAL) do
    Int64(Sys.total_memory())
end

# TTL-cached host-available-bytes probe (reusing the allocator's 250 ms cadence and
# zero-alloc `/proc/self/status` RSS fallback via `_read_self_rss_bytes_fast()` /
# `_cached_self_rss_bytes()`). Avoids per-site `/proc/meminfo` + `/proc/self/cgroup` I/O
# (~350 µs/site in DMRG2) while refreshing immediately when TTL expires or when the request
# is close to the cached headroom. All snapshot metadata is published atomically via a single
# immutable `_HostAvailSnap` reference (same pattern as `Defaults._CachedConfig`), and
# refreshes are single-flighted under `_PREPARE_HOST_AVAIL_LOCK`.
#
# Note on concurrency: `reserved` is tracked in a separate `Threads.Atomic{Int64}` rather
# than embedded in `_HostAvailSnap` so per-site `_note_host_prepare_bytes!` stays strictly
# 0 B allocated (no heap-allocated snapshot box per site update). To prevent torn
# `(old_snap.bytes, reserved = 0)` reads during refresh, `_refresh_prepare_host_available_bytes!`
# publishes an invalidated snapshot BEFORE zeroing `reserved` and `_host_avail_snap_effective`
# verifies snapshot identity after reading `reserved`. Concurrent check-then-reserve across
# threads remains best-effort (non-atomic between budget check and reservation), matching the
# pre-existing non-reserving OS probe behavior.
mutable struct _HostAvailSnap
    const bytes::Int64
    const ns::UInt64
    const gen::UInt64
    const epoch::UInt64
end

mutable struct _HostAvailCache
    @atomic snap::_HostAvailSnap
end

const _PREPARE_HOST_AVAIL_TTL_NS = _HOST_TRIM_RSS_PROBE_INTERVAL_NS # 250 ms
const _PREPARE_HOST_AVAIL_CACHE = _HostAvailCache(_HostAvailSnap(Int64(-1), UInt64(0), UInt64(0), UInt64(0)))
const _PREPARE_HOST_AVAIL_LOCK = ReentrantLock()
const _PREPARE_HOST_AVAIL_RESERVED_BYTES = Threads.Atomic{Int64}(Int64(0))
const _MAX_EXACT_INT64_FLOAT = prevfloat(Float64(typemax(Int64)))
# Optional test hook invoked only when the live OS host-memory probe runs (not on cache hits).
const _PREPARE_HOST_PROBE_HOOK = Ref{Any}(nothing)
# Fraction of cached available memory below which a fast-path check skips refreshing the probe.
const _PREPARE_FAST_SKIP_AVAIL_FRACTION = 0.25

function _reset_prepare_host_avail_cache!()::Nothing
    @lock _PREPARE_HOST_AVAIL_LOCK begin
        old = @atomic :acquire _PREPARE_HOST_AVAIL_CACHE.snap
        next = _HostAvailSnap(Int64(-1), UInt64(0), UInt64(0), old.epoch + UInt64(1))
        @atomic :sequentially_consistent _PREPARE_HOST_AVAIL_CACHE.snap = next
    end
    return nothing
end
Defaults._register_reload_hook!(_reset_prepare_host_avail_cache!)

@inline function _host_avail_snap_effective(snap::_HostAvailSnap, now::UInt64, gen::UInt64)::Int64
    snap.ns == UInt64(0) && return Int64(-1)
    snap.gen == gen || return Int64(-1)
    snap.bytes < Int64(0) && return Int64(-1)
    now >= snap.ns || return Int64(-1)
    (now - snap.ns) < _PREPARE_HOST_AVAIL_TTL_NS || return Int64(-1)
    reserved = _PREPARE_HOST_AVAIL_RESERVED_BYTES[]
    reserved < Int64(0) && return Int64(-1)
    # Re-check snap identity after reading `reserved` so a concurrent invalidation +
    # `atomic_xchg!(reserved, 0)` can never pair an old `snap.bytes` with `reserved == 0`.
    # Memory-ordering invariant: this re-load, the `in_flight_invalid` / reset stores to
    # `_PREPARE_HOST_AVAIL_CACHE.snap`, and `_PREPARE_HOST_AVAIL_RESERVED_BYTES` (`Threads.Atomic`
    # seq_cst load / `atomic_xchg!`) MUST all remain `:sequentially_consistent`.
    snap2 = @atomic :sequentially_consistent _PREPARE_HOST_AVAIL_CACHE.snap
    snap2 === snap || return Int64(-1)
    return max(Int64(0), snap.bytes - reserved)
end

@noinline function _probe_host_available_bytes_raw()::Union{Nothing, Int64}
    try
        hook = _PREPARE_HOST_PROBE_HOOK[]
        isnothing(hook) || hook()
        free = Int64(Sys.free_memory())
        lim = _prepare_host_limit_bytes()
        lim >= _prepare_host_total_bytes() && return free
        used = Defaults._cgroup_memory_usage_bytes()
        if isnothing(used)
            rss = _read_self_rss_bytes_fast()
            used = rss > 0 ? rss : Defaults._self_rss_bytes()
        end
        return max(Int64(0), min(free, lim - used))
    catch
        return nothing
    end
end

@noinline function _refresh_prepare_host_available_bytes!(
        seen_epoch::UInt64;
        force::Bool = false,
        min_needed::Float64 = 0.0,
        budget_est::Float64 = -1.0,
        budget_frac::Float64 = 0.0,
    )::Union{Nothing, Float64}
    @lock _PREPARE_HOST_AVAIL_LOCK begin
        cur_gen = Defaults._CONFIG_GENERATION[]
        cur_now = time_ns()
        cur_snap = @atomic :acquire _PREPARE_HOST_AVAIL_CACHE.snap
        if !force
            eff = _host_avail_snap_effective(cur_snap, cur_now, cur_gen)
            if eff >= Int64(0)
                eff_f = Float64(eff)
                if cur_snap.epoch != seen_epoch
                    return eff_f
                elseif budget_est >= 0.0
                    if budget_est <= _PREPARE_FAST_SKIP_AVAIL_FRACTION * eff_f &&
                            budget_est <= budget_frac * eff_f
                        return eff_f
                    end
                elseif min_needed <= 0.0 || min_needed <= eff_f
                    return eff_f
                end
            end
        end

        # Retry at most once if `reload_config!()` bumps `_CONFIG_GENERATION` while the OS
        # probe is in flight, so a caller never receives a budget computed against a stale
        # pre-reload memory limit. If it races a second time, fall back conservatively to `nothing`.
        for _ in 1:2
            cur_snap = @atomic :acquire _PREPARE_HOST_AVAIL_CACHE.snap
            gen_before = Defaults._CONFIG_GENERATION[]
            # Publish an invalidated snapshot (preserving `epoch` for single-flight waiters)
            # BEFORE zeroing `reserved` so lock-free readers can never pair the old `snap.bytes`
            # with `reserved == 0` while the OS probe is in flight.
            in_flight_invalid = _HostAvailSnap(Int64(-1), UInt64(0), cur_snap.gen, cur_snap.epoch)
            @atomic :sequentially_consistent _PREPARE_HOST_AVAIL_CACHE.snap = in_flight_invalid
            # Zero reserved BEFORE probing so concurrent reservations added while the OS probe
            # is in flight remain in the counter and are not wiped on publish.
            Threads.atomic_xchg!(_PREPARE_HOST_AVAIL_RESERVED_BYTES, Int64(0))
            avail = _probe_host_available_bytes_raw()
            if Defaults._CONFIG_GENERATION[] != gen_before
                continue
            end
            pub_ns = time_ns()
            pub_ns = pub_ns == UInt64(0) ? UInt64(1) : pub_ns
            next_epoch = cur_snap.epoch + UInt64(1)

            if isnothing(avail)
                invalid = _HostAvailSnap(Int64(-1), UInt64(0), gen_before, next_epoch)
                @atomic :release _PREPARE_HOST_AVAIL_CACHE.snap = invalid
                return nothing
            end

            fresh = _HostAvailSnap(avail, pub_ns, gen_before, next_epoch)
            @atomic :release _PREPARE_HOST_AVAIL_CACHE.snap = fresh
            in_flight_res = _PREPARE_HOST_AVAIL_RESERVED_BYTES[]
            eff_now = in_flight_res > Int64(0) ? max(Int64(0), avail - in_flight_res) : avail
            return Float64(eff_now)
        end
        return nothing
    end
end

@inline function _prepare_host_available_bytes(; force::Bool = false, min_needed::Float64 = 0.0)::Union{Nothing, Float64}
    now = time_ns()
    gen = Defaults._CONFIG_GENERATION[]
    snap = @atomic :acquire _PREPARE_HOST_AVAIL_CACHE.snap
    if !force
        eff = _host_avail_snap_effective(snap, now, gen)
        if eff >= Int64(0)
            eff_f = Float64(eff)
            if min_needed <= 0.0 || min_needed <= eff_f
                return eff_f
            end
        end
    end
    return _refresh_prepare_host_available_bytes!(snap.epoch; force, min_needed)
end

@inline function _prepare_host_available_for_budget(est::Real, frac::Float64)::Union{Nothing, Float64}
    now = time_ns()
    gen = Defaults._CONFIG_GENERATION[]
    snap = @atomic :acquire _PREPARE_HOST_AVAIL_CACHE.snap
    eff = _host_avail_snap_effective(snap, now, gen)
    est_f = Float64(est)
    if eff >= Int64(0)
        eff_f = Float64(eff)
        # Fast path: request is comfortably below cached available memory (and within budget).
        if est_f <= _PREPARE_FAST_SKIP_AVAIL_FRACTION * eff_f && est_f <= frac * eff_f
            return eff_f
        end
    end
    # Tight/borderline headroom, expired TTL, or uninitialized cache: single-flight OS probe.
    return _refresh_prepare_host_available_bytes!(snap.epoch; budget_est = est_f, budget_frac = frac)
end

@inline function _note_host_prepare_bytes!(est::Real, is_dev::Bool)::Nothing
    is_dev && return nothing
    if isfinite(est) && est > 0
        est_f = Float64(est)
        n = est_f >= _MAX_EXACT_INT64_FLOAT ? typemax(Int64) : ceil(Int64, est_f)
        old = _PREPARE_HOST_AVAIL_RESERVED_BYTES[]
        while true
            old == typemax(Int64) && break
            next = if old < Int64(0)
                n
            elseif old >= typemax(Int64) - n
                typemax(Int64)
            else
                old + n
            end
            prev = Threads.atomic_cas!(_PREPARE_HOST_AVAIL_RESERVED_BYTES, old, next)
            prev === old && break
            old = prev
        end
    end
    return nothing
end

@inline function _prepare_free_bytes(::Type{M}, is_dev::Bool; min_needed::Float64 = 0.0)::Union{Nothing, Float64} where {M}
    if is_dev
        fb = _device_free_vram_bytes(M)
        return isnothing(fb) ? nothing : Float64(fb)
    end
    return _prepare_host_available_bytes(; min_needed)
end

@inline function _should_prepare_with_free(est::Real, frac::Float64, free_bytes::Union{Nothing, Float64})::Bool
    frac == 0.0 && return false
    isinf(frac) && return true
    isnothing(free_bytes) && return Float64(est) <= Float64(_UNKNOWN_MEM_PREPARE_LIMIT_BYTES)
    return Float64(est) <= frac * free_bytes
end

@inline function _should_prepare_fast_with_budget(
        fast_upper::Float64, frac::Float64, ::Type{M}, is_dev::Bool
    )::Tuple{Bool, Union{Nothing, Float64}} where {M}
    if is_dev
        fb = _device_free_vram_bytes(M)
        free_f = isnothing(fb) ? nothing : Float64(fb)
        return _should_prepare_with_free(fast_upper, frac, free_f), free_f
    end
    free_f = _prepare_host_available_for_budget(fast_upper, frac)
    ok = _should_prepare_with_free(fast_upper, frac, free_f)
    ok && _note_host_prepare_bytes!(fast_upper, false)
    return ok, free_f
end

# Fast upper-bound budget check with exact-estimate fallback reusing `free_f` (avoiding a
# second OS probe when the upper bound misses the budget).
@inline function _should_prepare_with_fast_upper(
        fast_upper::Float64, H, ::Type{M}, is_dev::Bool
    )::Bool where {M}
    frac = is_dev ? _prepare_vram_fraction() : _prepare_ram_fraction()
    frac == 0.0 && return false
    isinf(frac) && return true
    ok, free_f = _should_prepare_fast_with_budget(fast_upper, frac, M, is_dev)
    ok && return true
    est = _estimated_prepared_env_bytes(H)
    ok2 = _should_prepare_with_free(est, frac, free_f)
    ok2 && _note_host_prepare_bytes!(est, is_dev)
    return ok2
end

@inline function _should_prepare_device_bytes(est::Int, ::Type{M})::Bool where {M}
    _is_device_storage(M) || return true
    frac = _prepare_vram_fraction()
    free_bytes = _device_free_vram_bytes(M)
    free_f = isnothing(free_bytes) ? nothing : Float64(free_bytes)
    return _should_prepare_with_free(est, frac, free_f)
end

@inline function _should_prepare_host_bytes(est::Int)::Bool
    frac = _prepare_ram_fraction()
    frac == 0.0 && return false
    isinf(frac) && return true
    free_f = _prepare_host_available_for_budget(est, frac)
    ok = _should_prepare_with_free(est, frac, free_f)
    ok && _note_host_prepare_bytes!(est, false)
    return ok
end

@inline function _should_prepare_bytes(est::Int, ::Type{M})::Bool where {M}
    return _is_device_storage(M) ? _should_prepare_device_bytes(est, M) : _should_prepare_host_bytes(est)
end

@inline function _should_prepare_device(H::MPODerivativeOperator)::Bool
    return _should_prepare_device_bytes(_estimated_prepared_env_bytes(H), TensorKit.storagetype(H.leftenv))
end

@inline function _should_prepare_host(H::MPODerivativeOperator)::Bool
    return _should_prepare_host_bytes(_estimated_prepared_env_bytes(H))
end

@inline function _should_prepare(H::MPODerivativeOperator)::Bool
    return _should_prepare_bytes(_estimated_prepared_env_bytes(H), TensorKit.storagetype(H.leftenv))
end

# Only the repartitioned result of `prepare_operator!!`'s environment-operator contraction is
# kept, so the contraction itself and any intermediate dense copy are taken from the allocator
# and freed eagerly inside `try/finally` as soon as the successor tensor exists.
# When `free_src` is true, `t` itself is freed immediately as soon as it is no longer needed
# (avoiding holding `t`, `tdense`, and `env` concurrently). Uses `_free_prepare_tmp!` so
# GPU tensors (including multi-block `AbstractBlockTensorMap`s) are freed even when `allocator`
# is `DefaultAllocator()` (where `TensorOperations.tensorfree!` is a no-op).
@inline function _free_prepare_tmp!(t, allocator)
    if allocator isa DefaultAllocator
        _is_device_storage(storagetype(t)) && _free_temp_gpu_tensor!(t)
    else
        TensorOperations.tensorfree!(t, allocator)
    end
    return nothing
end

@inline function _repartition_fused_env(
        t::TensorMap, N₁::Int, N₂::Int, backend, allocator; free_src::Bool = false
    )
    fused = fuse_legs(t, N₁, N₂)
    # If `repartition` can share storage without copying (e.g. Trivial sector contiguous layout),
    # we can only share if `t` is NOT being freed; when `t` comes from a scratch allocator we must
    # own a fresh heap-backed TensorMap, so allocate destination and free `t` immediately after.
    if !free_src
        return repartition(fused, 2, 2; copy = true, backend, allocator)
    end
    try
        return repartition(fused, 2, 2; copy = true, backend, allocator)
    finally
        _free_prepare_tmp!(t, allocator)
    end
end

@inline function _fuse_env(
        t::TensorMap, N₁::Int, N₂::Int, backend, allocator; free_src::Bool = false
    )
    return _repartition_fused_env(t, N₁, N₂, backend, allocator; free_src)
end

@inline function _fuse_env(
        t::AbstractBlockTensorMap, N₁::Int, N₂::Int, backend, allocator; free_src::Bool = false
    )
    # Single-block fast path: when `t` has exactly 1 block (e.g. SumSpace [1, D, 1] after
    # slicing GL[2:(end-1)] and W.A), avoid allocating a redundant `tdense` copy (~4v) by
    # repartitioning that block directly!
    if length(t) == 1
        if BlockTensorKit.issparse(t) && BlockTensorKit.nonzero_length(t) == 0
            try
                TT = TensorKit.tensormaptype(spacetype(t), numout(t), numin(t), storagetype(t))
                S = spacetype(t)
                Nout, Nin = numout(t), numin(t)
                V = ProductSpace{S, Nout}(BlockTensorKit.oplus.(codomain(t).spaces)) ←
                    ProductSpace{S, Nin}(BlockTensorKit.oplus.(domain(t).spaces))
                t_dummy = TensorOperations.tensoralloc(TT, V, Val(true), allocator)
                try
                    zerovector!(t_dummy)
                    return repartition(fuse_legs(t_dummy, N₁, N₂), 2, 2; copy = true, backend, allocator)
                finally
                    _free_prepare_tmp!(t_dummy, allocator)
                end
            finally
                free_src && _free_prepare_tmp!(t, allocator)
            end
        end
        blk = only(t)
        try
            return repartition(fuse_legs(blk, N₁, N₂), 2, 2; copy = true, backend, allocator)
        finally
            free_src && _free_prepare_tmp!(t, allocator)
        end
    end

    TT = TensorKit.tensormaptype(spacetype(t), numout(t), numin(t), storagetype(t))
    S = spacetype(t)
    Nout, Nin = numout(t), numin(t)
    V = ProductSpace{S, Nout}(BlockTensorKit.oplus.(codomain(t).spaces)) ←
        ProductSpace{S, Nin}(BlockTensorKit.oplus.(domain(t).spaces))

    tdense = nothing
    try
        tdense = TensorOperations.tensoralloc(TT, V, Val(true), allocator)
        BlockTensorKit.issparse(t) && zerovector!(tdense)
        BlockTensorKit._copy_subblocks!(tdense, t)
    catch
        isnothing(tdense) || _free_prepare_tmp!(tdense, allocator)
        free_src && _free_prepare_tmp!(t, allocator)
        rethrow()
    end
    # Free `t` BEFORE allocating the repartitioned `env` so `t`, `tdense`, and `env`
    # are NEVER live concurrently (reduces 12v peak to 8v for multi-block tensors).
    free_src && _free_prepare_tmp!(t, allocator)

    try
        return repartition(fuse_legs(tdense, N₁, N₂), 2, 2; copy = true, backend, allocator)
    finally
        _free_prepare_tmp!(tdense, allocator)
    end
end

# Chunked (blockwise) prepare build (E18). For multi-block Jordan/`SumSpace` operators with
# `UniqueFusion` sectors, the prepared environment is built one free-virtual-MPO block at a time:
# each chunk `GL ⋅ O[:, :, :, j]` (left) or `O[i, :, :, :] ⋅ GR` (right) is contracted, fused and
# repartitioned on its own, and copied straight into its sector-offset slice of the preallocated
# result. The free MPO leg is never fused, so every fusion-tree pair of a chunk is a fusion-tree
# pair of the result with identical repartition coefficients; the chunk only occupies the
# `BlockTensorKit` `SumSpace` offset range of block `j` along that leg. The build peak is then
# `≈ 1× result + one chunk` instead of `≈ 2–3× result` (block-sparse `GL_O`, dense copy and the
# repartitioned result live together on the unchunked path). Below `_PREPARE_CHUNK_MIN_BYTES`
# the unchunked path is kept (tests set the threshold to `0` to force the chunked build).
const _PREPARE_CHUNK_MIN_BYTES = Ref{Int}(64 * 1024 * 1024)

"""
    with_prepare_chunk_min_bytes(f, n::Integer)

Test helper: temporarily set `_PREPARE_CHUNK_MIN_BYTES[] = Int(n)` while executing `f()`,
restoring the previous threshold in a `finally` block.
"""
function with_prepare_chunk_min_bytes(f::F, n::Integer) where {F}
    old = _PREPARE_CHUNK_MIN_BYTES[]
    _PREPARE_CHUNK_MIN_BYTES[] = Int(n)
    try
        return f()
    finally
        _PREPARE_CHUNK_MIN_BYTES[] = old
    end
end

@inline function _prepare_chunk_eligible(G, O, free_leg::Int, est_bytes::Int)::Bool
    (G isa AbstractBlockTensorMap && O isa AbstractBlockTensorMap) || return false
    I = sectortype(G)
    (I !== Trivial && FusionStyle(I) isa UniqueFusion && BraidingStyle(I) isa Bosonic) || return false
    (size(G, 1) == 1 && size(G, 3) == 1 && size(O, 2) == 1 && size(O, 3) == 1) || return false
    size(O, free_leg) > 1 || return false
    return est_bytes >= _PREPARE_CHUNK_MIN_BYTES[]
end

@inline function _env_block_or_nothing(G::AbstractBlockTensorMap, I::CartesianIndex{3})
    BlockTensorKit.issparse(G) && !haskey(G, I) && return nothing
    return G[I]
end

@inline function _free_prepare_chunk!(t)
    _has_device_storage(t) && _free_temp_gpu_tensor!(t)
    return nothing
end

# Merge dims `d` and `d + 1` (`d ∈ (1, 3)`) of a 4-D `StridedView` into a 3-D view (zero-copy),
# or return `nothing` when the strides are not mergeable. Keeps chunk scatters on the 3-D
# `_strided_subblock_copy!` path (direct CUDA kernel for `CuVector`-backed views).
@inline function _merge_strided_dims(v::TensorKit.StridedView{T, 4}, ::Val{d}) where {T, d}
    sz, st = size(v), strides(v)
    (sz[d] == 1 || sz[d + 1] == 1 || st[d + 1] == st[d] * sz[d]) || return nothing
    s = sz[d] == 1 ? st[d + 1] : st[d]
    nsz = d == 1 ? (sz[1] * sz[2], sz[3], sz[4]) : (sz[1], sz[2], sz[3] * sz[4])
    nst = d == 1 ? (s, st[3], st[4]) : (st[1], st[2], s)
    return TensorKit.StridedView(v.parent, nsz, nst, v.offset, v.op)
end

# Copy chunk `env_k` (block `k` along leg `ax` of the 4-leg result) into `dst` at its
# `SumSpace` offsets `offs` (`BlockTensorKit._sumspace_offsets` convention).
function _scatter_prepare_chunk!(dst::TensorMap, env_k::TensorMap, offs, k::Int, ::Val{ax}) where {ax}
    is_dev = _is_device_storage(storagetype(dst)) || _is_device_storage(storagetype(env_k))
    for (f1, f2) in fusiontrees(space(env_k))
        s = ax <= 2 ? f1.uncoupled[ax] : f2.uncoupled[ax - 2]
        r = (offs[s][k] + 1):offs[s][k + 1]
        dview = TensorKit.subblock(dst, (f1, f2))
        dsub = ax == 2 ? view(dview, :, r, :, :) : view(dview, :, :, :, r)
        sview = TensorKit.subblock(env_k, (f1, f2))
        md = ax == 2 ? Val(3) : Val(1)
        d3 = _merge_strided_dims(dsub, md)
        s3 = _merge_strided_dims(sview, md)
        if isnothing(d3) || isnothing(s3)
            if is_dev
                if !(dsub isa TensorKit.StridedView && sview isa TensorKit.StridedView) ||
                        dsub.op !== identity || sview.op !== identity ||
                        scalartype(dst) !== scalartype(env_k)
                    throw(ErrorException(
                        "_scatter_prepare_chunk!: non-mergeable 4-D device subblock cannot fall back to scalar-indexing copyto! " *
                        "(dst=$(typeof(dsub)), src=$(typeof(sview)), T=$(scalartype(dst))/$(scalartype(env_k)))"
                    ))
                end
                if ax == 2
                    for i4 in axes(dsub, 4)
                        _subblock_copy!(view(dsub, :, :, :, i4), view(sview, :, :, :, i4))
                    end
                else
                    for i1 in axes(dsub, 1)
                        _subblock_copy!(view(dsub, i1, :, :, :), view(sview, i1, :, :, :))
                    end
                end
            else
                _subblock_copy!(dsub, sview)
            end
        else
            _subblock_copy!(d3, s3)
        end
    end
    return dst
end

function _fill_braiding_tensor!(O_id::TensorMap{TC}, Oij::BraidingTensor) where {TC}
    fill!(O_id, zero(TC))
    for (f₁, f₂) in fusiontrees(space(O_id))
        r = TensorKit._braiding_factor(f₁, f₂, Oij.adjoint)
        isnothing(r) && continue
        TensorKit.fill_braidingsubblock!(TensorKit.subblock(O_id, (f₁, f₂)), convert(TC, r))
    end
    return O_id
end

mutable struct _SingleTensorCache{K, T}
    has::Bool
    key::K
    val::T
end
_SingleTensorCache(key::K, val::T) where {K, T} = _SingleTensorCache{K, T}(true, key, val)

@inline function _alloc_idP(V_id, ::Type{TT_id}, allocator) where {TT_id}
    idP = TensorOperations.tensoralloc(TT_id, V_id, Val(true), allocator)
    try
        return TensorKit.id!(idP)
    catch
        _free_prepare_tmp!(idP, allocator)
        rethrow()
    end
end

@inline function _alloc_braiding_mat(Oij::BraidingTensor, ::Type{TT_id}, allocator) where {TT_id}
    O_mat = TensorOperations.tensoralloc(TT_id, space(Oij), Val(true), allocator)
    try
        return _fill_braiding_tensor!(O_mat, Oij)
    catch
        _free_prepare_tmp!(O_mat, allocator)
        rethrow()
    end
end

@inline function _free_single_cache!(cache::_SingleTensorCache, allocator)::Nothing
    if cache.has
        old = cache.val
        cache.has = false
        _free_prepare_tmp!(old, allocator)
    end
    return nothing
end

@inline function _update_idP_cache!(
        cache::_SingleTensorCache{K, T}, key::K, ::Type{TT_id}, allocator
    )::T where {K, T, TT_id}
    cache.has && cache.key == key && return cache.val
    _free_single_cache!(cache, allocator)
    new_val = _alloc_idP(key, TT_id, allocator)
    cache.key = key
    cache.val = new_val
    cache.has = true
    return new_val
end

@inline function _update_braiding_mat_cache!(
        cache::_SingleTensorCache{K, T}, Oij::BraidingTensor, ::Type{TT_id}, allocator
    )::T where {K, T, TT_id}
    ckey = (space(Oij), Oij.adjoint)
    cache.has && cache.key == ckey && return cache.val
    _free_single_cache!(cache, allocator)
    new_val = _alloc_braiding_mat(Oij, TT_id, allocator)
    cache.key = ckey
    cache.val = new_val
    cache.has = true
    return new_val
end

@inline function _alloc_contract_left(GLi, O_mat, c, ::Type{TC}, backend, allocator) where {TC}
    GL_O = TensorOperations.tensoralloc_contract(
        TC,
        GLi, ((1, 3), (2,)), false,
        O_mat, ((1,), (2, 3, 4)), false,
        ((1, 3, 5), (2, 4)), Val(true), allocator
    )
    try
        if c isa One
            @plansor backend = backend allocator = allocator begin
                GL_O[-1 -2 -3; -4 -5] = GLi[-1 1; -4] * O_mat[1 -2; -5 -3]
            end
        else
            @plansor backend = backend allocator = allocator begin
                GL_O[-1 -2 -3; -4 -5] = (GLi[-1 1; -4] * O_mat[1 -2; -5 -3]) * c
            end
        end
    catch
        _free_prepare_tmp!(GL_O, allocator)
        rethrow()
    end
    return GL_O
end

@inline function _accum_contract_left!(GL_O, GLi, O_mat, c, backend, allocator)
    if c isa One
        @plansor backend = backend allocator = allocator begin
            GL_O[-1 -2 -3; -4 -5] += GLi[-1 1; -4] * O_mat[1 -2; -5 -3]
        end
    else
        @plansor backend = backend allocator = allocator begin
            GL_O[-1 -2 -3; -4 -5] += (GLi[-1 1; -4] * O_mat[1 -2; -5 -3]) * c
        end
    end
    return GL_O
end

@inline function _alloc_contract_left_id(GLi, idP, c, ::Type{TC}, backend, allocator) where {TC}
    GL_O = TensorOperations.tensoralloc_contract(
        TC,
        GLi, ((1, 2, 3), ()), false,
        idP, ((), (1, 2)), false,
        ((1, 4, 2), (3, 5)), Val(true), allocator
    )
    try
        TensorOperations.tensorcontract!(
            GL_O,
            GLi, ((1, 2, 3), ()), false,
            idP, ((), (1, 2)), false,
            ((1, 4, 2), (3, 5)), c, Zero(), backend, allocator
        )
    catch
        _free_prepare_tmp!(GL_O, allocator)
        rethrow()
    end
    return GL_O
end

@inline function _accum_contract_left_id!(GL_O, GLi, idP, c, backend, allocator)
    TensorOperations.tensorcontract!(
        GL_O,
        GLi, ((1, 2, 3), ()), false,
        idP, ((), (1, 2)), false,
        ((1, 4, 2), (3, 5)), c, One(), backend, allocator
    )
    return GL_O
end

@inline function _alloc_contract_right(O_mat, GRj, c, ::Type{TC}, backend, allocator) where {TC}
    O_GR = TensorOperations.tensoralloc_contract(
        TC,
        O_mat, ((1, 2, 3), (4,)), false,
        GRj, ((2,), (1, 3)), false,
        ((4, 3), (5, 2, 1)), Val(true), allocator
    )
    try
        if c isa One
            @plansor backend = backend allocator = allocator begin
                O_GR[-1 -2; -4 -5 -3] = O_mat[-3 -5; -2 1] * GRj[-1 1; -4]
            end
        else
            @plansor backend = backend allocator = allocator begin
                O_GR[-1 -2; -4 -5 -3] = (O_mat[-3 -5; -2 1] * GRj[-1 1; -4]) * c
            end
        end
    catch
        _free_prepare_tmp!(O_GR, allocator)
        rethrow()
    end
    return O_GR
end

@inline function _accum_contract_right!(O_GR, O_mat, GRj, c, backend, allocator)
    if c isa One
        @plansor backend = backend allocator = allocator begin
            O_GR[-1 -2; -4 -5 -3] += O_mat[-3 -5; -2 1] * GRj[-1 1; -4]
        end
    else
        @plansor backend = backend allocator = allocator begin
            O_GR[-1 -2; -4 -5 -3] += (O_mat[-3 -5; -2 1] * GRj[-1 1; -4]) * c
        end
    end
    return O_GR
end

@inline function _alloc_contract_right_id(GRj, idP, c, ::Type{TC}, backend, allocator) where {TC}
    O_GR = TensorOperations.tensoralloc_contract(
        TC,
        GRj, ((1, 2, 3), ()), false,
        idP, ((), (1, 2)), false,
        ((1, 4), (3, 5, 2)), Val(true), allocator
    )
    try
        TensorOperations.tensorcontract!(
            O_GR,
            GRj, ((1, 2, 3), ()), false,
            idP, ((), (1, 2)), false,
            ((1, 4), (3, 5, 2)), c, Zero(), backend, allocator
        )
    catch
        _free_prepare_tmp!(O_GR, allocator)
        rethrow()
    end
    return O_GR
end

@inline function _accum_contract_right_id!(O_GR, GRj, idP, c, backend, allocator)
    TensorOperations.tensorcontract!(
        O_GR,
        GRj, ((1, 2, 3), ()), false,
        idP, ((), (1, 2)), false,
        ((1, 4), (3, 5, 2)), c, One(), backend, allocator
    )
    return O_GR
end

function _prepare_left_chunk_braiding_id_loop!(
        GL_O, GL, O, keys_j::Vector{CartesianIndex{4}}, next_idx::Int,
        id_cache::_SingleTensorCache, ::Type{TT_id1}, ::Type{M_id}, backend, allocator
    ) where {TT_id1, M_id}
    for idx in next_idx:lastindex(keys_j)
        I = keys_j[idx]
        GLi = _env_block_or_nothing(GL, CartesianIndex(1, I[1], 1))
        isnothing(GLi) && continue
        Oij, c = _jordan_entry(O, I)
        iszero(c) && continue
        if Oij isa BraidingTensor
            if _is_trivial_braiding_id(Oij)
                V_id = codomain(Oij)[2] ← domain(Oij)[1]
                idP = _update_idP_cache!(id_cache, V_id, TT_id1, allocator)
                _accum_contract_left_id!(GL_O, GLi, idP, c, backend, allocator)
            else
                # Unreachable via `_prepare_env_chunked` (requires UniqueFusion + Bosonic, where
                # every braiding is trivial); free `idP` first to keep the 1-entry cache bound.
                _free_single_cache!(id_cache, allocator)
                TT_id4 = TensorKit.tensormaptype(spacetype(Oij), 2, 2, M_id)
                O_mat = _alloc_braiding_mat(Oij, TT_id4, allocator)
                try
                    _accum_contract_left!(GL_O, GLi, O_mat, c, backend, allocator)
                finally
                    _free_prepare_tmp!(O_mat, allocator)
                end
            end
        else
            _accum_contract_left!(GL_O, GLi, Oij, c, backend, allocator)
        end
    end
    return GL_O
end

function _prepare_left_chunk_braiding_mat_loop!(
        GL_O, GL, O, keys_j::Vector{CartesianIndex{4}}, next_idx::Int,
        omat_cache::_SingleTensorCache, ::Type{TT_id4}, backend, allocator
    ) where {TT_id4}
    for idx in next_idx:lastindex(keys_j)
        I = keys_j[idx]
        GLi = _env_block_or_nothing(GL, CartesianIndex(1, I[1], 1))
        isnothing(GLi) && continue
        Oij, c = _jordan_entry(O, I)
        iszero(c) && continue
        if Oij isa BraidingTensor
            O_mat = _update_braiding_mat_cache!(omat_cache, Oij, TT_id4, allocator)
            _accum_contract_left!(GL_O, GLi, O_mat, c, backend, allocator)
        else
            _accum_contract_left!(GL_O, GLi, Oij, c, backend, allocator)
        end
    end
    return GL_O
end

function _prepare_left_chunk_braiding(
        GL_O_in, GL, O, keys_j::Vector{CartesianIndex{4}}, start_idx::Int,
        ::Type{TC}, backend, allocator
    ) where {TC}
    I0 = keys_j[start_idx]
    GLi0 = _env_block_or_nothing(GL, CartesianIndex(1, I0[1], 1))
    Oij0, c0 = _jordan_entry(O, I0)
    M_id = TensorKit.similarstoragetype(storagetype(GLi0), TC)
    if _is_trivial_braiding_id(Oij0)
        TT_id1 = TensorKit.tensormaptype(spacetype(GLi0), 1, 1, M_id)
        V_id0 = codomain(Oij0)[2] ← domain(Oij0)[1]
        idP0 = try
            _alloc_idP(V_id0, TT_id1, allocator)
        catch
            isnothing(GL_O_in) || _free_prepare_tmp!(GL_O_in, allocator)
            rethrow()
        end
        id_cache = _SingleTensorCache(V_id0, idP0)
        GL_O = if isnothing(GL_O_in)
            try
                _alloc_contract_left_id(GLi0, idP0, c0, TC, backend, allocator)
            catch
                _free_single_cache!(id_cache, allocator)
                rethrow()
            end
        else
            GL_O_in
        end
        next_idx = isnothing(GL_O_in) ? (start_idx + 1) : start_idx
        try
            try
                _prepare_left_chunk_braiding_id_loop!(
                    GL_O, GL, O, keys_j, next_idx, id_cache, TT_id1, M_id, backend, allocator
                )
            finally
                _free_single_cache!(id_cache, allocator)
            end
        catch
            _free_prepare_tmp!(GL_O, allocator)
            rethrow()
        end
        return _fuse_env(GL_O, 1, 2, backend, allocator; free_src = true)
    end
    TT_id4 = TensorKit.tensormaptype(spacetype(Oij0), 2, 2, M_id)
    O_mat0 = try
        _alloc_braiding_mat(Oij0, TT_id4, allocator)
    catch
        isnothing(GL_O_in) || _free_prepare_tmp!(GL_O_in, allocator)
        rethrow()
    end
    omat_cache = _SingleTensorCache((space(Oij0), Oij0.adjoint), O_mat0)
    GL_O = if isnothing(GL_O_in)
        try
            _alloc_contract_left(GLi0, O_mat0, c0, TC, backend, allocator)
        catch
            _free_single_cache!(omat_cache, allocator)
            rethrow()
        end
    else
        GL_O_in
    end
    next_idx = isnothing(GL_O_in) ? (start_idx + 1) : start_idx
    try
        try
            _prepare_left_chunk_braiding_mat_loop!(
                GL_O, GL, O, keys_j, next_idx, omat_cache, TT_id4, backend, allocator
            )
        finally
            _free_single_cache!(omat_cache, allocator)
        end
    catch
        _free_prepare_tmp!(GL_O, allocator)
        rethrow()
    end
    return _fuse_env(GL_O, 1, 2, backend, allocator; free_src = true)
end

# Contract chunk `j` of the left prepare: `Σᵢ GL[1, i, 1] ⋅ O[i, 1, 1, j]`, then fuse and repartition.
function _prepare_left_chunk(
        GL, O, keys_j::Vector{CartesianIndex{4}}, ::Type{TC}, backend, allocator
    ) where {TC}
    isempty(keys_j) && return nothing
    first_idx = 0
    for idx in eachindex(keys_j)
        I = keys_j[idx]
        GLi = _env_block_or_nothing(GL, CartesianIndex(1, I[1], 1))
        isnothing(GLi) && continue
        Oij, c = _jordan_entry(O, I)
        iszero(c) && continue
        if Oij isa BraidingTensor
            return _prepare_left_chunk_braiding(nothing, GL, O, keys_j, idx, TC, backend, allocator)
        end
        first_idx = idx
        break
    end
    first_idx == 0 && return nothing
    I0 = keys_j[first_idx]
    GLi0 = _env_block_or_nothing(GL, CartesianIndex(1, I0[1], 1))
    Oij0, c0 = _jordan_entry(O, I0)
    GL_O = _alloc_contract_left(GLi0, Oij0, c0, TC, backend, allocator)
    braid_idx = 0
    try
        for idx in (first_idx + 1):lastindex(keys_j)
            I = keys_j[idx]
            GLi = _env_block_or_nothing(GL, CartesianIndex(1, I[1], 1))
            isnothing(GLi) && continue
            Oij, c = _jordan_entry(O, I)
            iszero(c) && continue
            if Oij isa BraidingTensor
                braid_idx = idx
                break
            end
            _accum_contract_left!(GL_O, GLi, Oij, c, backend, allocator)
        end
    catch
        _free_prepare_tmp!(GL_O, allocator)
        rethrow()
    end
    braid_idx != 0 && return _prepare_left_chunk_braiding(GL_O, GL, O, keys_j, braid_idx, TC, backend, allocator)
    return _fuse_env(GL_O, 1, 2, backend, allocator; free_src = true)
end

function _prepare_right_chunk_braiding_id_loop!(
        O_GR, GR, O, keys_i::Vector{CartesianIndex{4}}, next_idx::Int,
        id_cache::_SingleTensorCache, ::Type{TT_id1}, ::Type{M_id}, backend, allocator
    ) where {TT_id1, M_id}
    for idx in next_idx:lastindex(keys_i)
        I = keys_i[idx]
        GRj = _env_block_or_nothing(GR, CartesianIndex(1, I[4], 1))
        isnothing(GRj) && continue
        Oij, c = _jordan_entry(O, I)
        iszero(c) && continue
        if Oij isa BraidingTensor
            if _is_trivial_braiding_id(Oij)
                V_id = domain(Oij)[1]' ← codomain(Oij)[2]'
                idP = _update_idP_cache!(id_cache, V_id, TT_id1, allocator)
                _accum_contract_right_id!(O_GR, GRj, idP, c, backend, allocator)
            else
                # Unreachable via `_prepare_env_chunked` (requires UniqueFusion + Bosonic, where
                # every braiding is trivial); free `idP` first to keep the 1-entry cache bound.
                _free_single_cache!(id_cache, allocator)
                TT_id4 = TensorKit.tensormaptype(spacetype(Oij), 2, 2, M_id)
                O_mat = _alloc_braiding_mat(Oij, TT_id4, allocator)
                try
                    _accum_contract_right!(O_GR, O_mat, GRj, c, backend, allocator)
                finally
                    _free_prepare_tmp!(O_mat, allocator)
                end
            end
        else
            _accum_contract_right!(O_GR, Oij, GRj, c, backend, allocator)
        end
    end
    return O_GR
end

function _prepare_right_chunk_braiding_mat_loop!(
        O_GR, GR, O, keys_i::Vector{CartesianIndex{4}}, next_idx::Int,
        omat_cache::_SingleTensorCache, ::Type{TT_id4}, backend, allocator
    ) where {TT_id4}
    for idx in next_idx:lastindex(keys_i)
        I = keys_i[idx]
        GRj = _env_block_or_nothing(GR, CartesianIndex(1, I[4], 1))
        isnothing(GRj) && continue
        Oij, c = _jordan_entry(O, I)
        iszero(c) && continue
        if Oij isa BraidingTensor
            O_mat = _update_braiding_mat_cache!(omat_cache, Oij, TT_id4, allocator)
            _accum_contract_right!(O_GR, O_mat, GRj, c, backend, allocator)
        else
            _accum_contract_right!(O_GR, Oij, GRj, c, backend, allocator)
        end
    end
    return O_GR
end

function _prepare_right_chunk_braiding(
        O_GR_in, GR, O, keys_i::Vector{CartesianIndex{4}}, start_idx::Int,
        ::Type{TC}, backend, allocator
    ) where {TC}
    I0 = keys_i[start_idx]
    GRj0 = _env_block_or_nothing(GR, CartesianIndex(1, I0[4], 1))
    Oij0, c0 = _jordan_entry(O, I0)
    M_id = TensorKit.similarstoragetype(storagetype(GRj0), TC)
    if _is_trivial_braiding_id(Oij0)
        TT_id1 = TensorKit.tensormaptype(spacetype(GRj0), 1, 1, M_id)
        V_id0 = domain(Oij0)[1]' ← codomain(Oij0)[2]'
        idP0 = try
            _alloc_idP(V_id0, TT_id1, allocator)
        catch
            isnothing(O_GR_in) || _free_prepare_tmp!(O_GR_in, allocator)
            rethrow()
        end
        id_cache = _SingleTensorCache(V_id0, idP0)
        O_GR = if isnothing(O_GR_in)
            try
                _alloc_contract_right_id(GRj0, idP0, c0, TC, backend, allocator)
            catch
                _free_single_cache!(id_cache, allocator)
                rethrow()
            end
        else
            O_GR_in
        end
        next_idx = isnothing(O_GR_in) ? (start_idx + 1) : start_idx
        try
            try
                _prepare_right_chunk_braiding_id_loop!(
                    O_GR, GR, O, keys_i, next_idx, id_cache, TT_id1, M_id, backend, allocator
                )
            finally
                _free_single_cache!(id_cache, allocator)
            end
        catch
            _free_prepare_tmp!(O_GR, allocator)
            rethrow()
        end
        return _fuse_env(O_GR, 2, 1, backend, allocator; free_src = true)
    end
    TT_id4 = TensorKit.tensormaptype(spacetype(Oij0), 2, 2, M_id)
    O_mat0 = try
        _alloc_braiding_mat(Oij0, TT_id4, allocator)
    catch
        isnothing(O_GR_in) || _free_prepare_tmp!(O_GR_in, allocator)
        rethrow()
    end
    omat_cache = _SingleTensorCache((space(Oij0), Oij0.adjoint), O_mat0)
    O_GR = if isnothing(O_GR_in)
        try
            _alloc_contract_right(O_mat0, GRj0, c0, TC, backend, allocator)
        catch
            _free_single_cache!(omat_cache, allocator)
            rethrow()
        end
    else
        O_GR_in
    end
    next_idx = isnothing(O_GR_in) ? (start_idx + 1) : start_idx
    try
        try
            _prepare_right_chunk_braiding_mat_loop!(
                O_GR, GR, O, keys_i, next_idx, omat_cache, TT_id4, backend, allocator
            )
        finally
            _free_single_cache!(omat_cache, allocator)
        end
    catch
        _free_prepare_tmp!(O_GR, allocator)
        rethrow()
    end
    return _fuse_env(O_GR, 2, 1, backend, allocator; free_src = true)
end

# Contract chunk `i` of the right prepare: `Σⱼ O[i, 1, 1, j] ⋅ GR[1, j, 1]`, then fuse and repartition.
function _prepare_right_chunk(
        GR, O, keys_i::Vector{CartesianIndex{4}}, ::Type{TC}, backend, allocator
    ) where {TC}
    isempty(keys_i) && return nothing
    first_idx = 0
    for idx in eachindex(keys_i)
        I = keys_i[idx]
        GRj = _env_block_or_nothing(GR, CartesianIndex(1, I[4], 1))
        isnothing(GRj) && continue
        Oij, c = _jordan_entry(O, I)
        iszero(c) && continue
        if Oij isa BraidingTensor
            return _prepare_right_chunk_braiding(nothing, GR, O, keys_i, idx, TC, backend, allocator)
        end
        first_idx = idx
        break
    end
    first_idx == 0 && return nothing
    I0 = keys_i[first_idx]
    GRj0 = _env_block_or_nothing(GR, CartesianIndex(1, I0[4], 1))
    Oij0, c0 = _jordan_entry(O, I0)
    O_GR = _alloc_contract_right(Oij0, GRj0, c0, TC, backend, allocator)
    braid_idx = 0
    try
        for idx in (first_idx + 1):lastindex(keys_i)
            I = keys_i[idx]
            GRj = _env_block_or_nothing(GR, CartesianIndex(1, I[4], 1))
            isnothing(GRj) && continue
            Oij, c = _jordan_entry(O, I)
            iszero(c) && continue
            if Oij isa BraidingTensor
                braid_idx = idx
                break
            end
            _accum_contract_right!(O_GR, Oij, GRj, c, backend, allocator)
        end
    catch
        _free_prepare_tmp!(O_GR, allocator)
        rethrow()
    end
    braid_idx != 0 && return _prepare_right_chunk_braiding(O_GR, GR, O, keys_i, braid_idx, TC, backend, allocator)
    return _fuse_env(O_GR, 2, 1, backend, allocator; free_src = true)
end

# Shared chunk loop. `side = Val(:left)` chunks over `O`'s domain leg 2 (result domain leg 2,
# axis 4); `Val(:right)` over `O`'s codomain leg 1 (result codomain leg 2, axis 2). Returns
# `nothing` when every chunk is structurally zero (caller falls back to the unchunked path).
function _prepare_env_chunked(side::Val{S}, G, O, backend, allocator) where {S}
    TC = S === :left ? TensorOperations.promote_contract(scalartype(G), scalartype(O)) :
        TensorOperations.promote_contract(scalartype(O), scalartype(G))
    Vfree = S === :left ? domain(O)[2] : codomain(O)[1]
    offs = BlockTensorKit._sumspace_offsets(Vfree)
    ax = S === :left ? Val(4) : Val(2)
    nchunks = size(O, S === :left ? 4 : 1)
    buckets = [CartesianIndex{4}[] for _ in 1:nchunks]
    for I in BlockTensorKit.nonzero_keys(O)
        push!(buckets[S === :left ? I[4] : I[1]], I)
    end
    dst = nothing
    try
        # Braiding/idP caches are scoped per chunk (freed before `_fuse_env`, below the
        # `allocator_reset!` checkpoint); re-filling a `d_p^2` idP per chunk is negligible.
        for k in 1:nchunks
            keys_k = buckets[k]
            isempty(keys_k) && continue
            cp = allocator_checkpoint!(allocator)
            env_k = nothing
            try
                env_k = S === :left ? _prepare_left_chunk(G, O, keys_k, TC, backend, allocator) :
                    _prepare_right_chunk(G, O, keys_k, TC, backend, allocator)
                isnothing(env_k) && continue
                if isnothing(dst)
                    Vc = BlockTensorKit.oplus(Vfree)
                    cod, dom = codomain(env_k), domain(env_k)
                    V = S === :left ? (cod ← (dom[1] ⊗ Vc)) : ((cod[1] ⊗ Vc) ← dom)
                    dst = similar(env_k, V)
                    zerovector!(dst)
                end
                _scatter_prepare_chunk!(dst, env_k, offs, k, ax)
            finally
                isnothing(env_k) || _free_prepare_chunk!(env_k)
                allocator_reset!(allocator, cp)
            end
        end
    catch
        isnothing(dst) || _free_prepare_chunk!(dst)
        rethrow()
    end
    return dst
end

# The prepared left and right environments of a `PrecomputedDerivative` of an `N`-site window:
# a single-site operator is absorbed into the left one, and each operator of a two-site window
# into its own side.
function prepare_operator_left(::Val, GL, O, backend, allocator)
    cp = allocator_checkpoint!(allocator)
    try
        if _prepare_chunk_eligible(GL, O, 4, _estimated_prepared_left_bytes(GL, O))
            L = _prepare_env_chunked(Val(:left), GL, O, backend, allocator)
            isnothing(L) || return L
        end
        # Single-block fast path: when both GL and O are 1-block AbstractBlockTensorMaps
        # (e.g. Jordan middle channel [1, D, 1]), contract their underlying TensorMap blocks
        # directly so GL_O is already a TensorMap and `_fuse_env` skips `tdense` entirely.
        if GL isa AbstractBlockTensorMap && O isa AbstractBlockTensorMap &&
                length(GL) == 1 && length(O) == 1 &&
                (!BlockTensorKit.issparse(GL) || BlockTensorKit.nonzero_length(GL) == 1) &&
                (!BlockTensorKit.issparse(O) || BlockTensorKit.nonzero_length(O) == 1)
            GL_blk = only(GL)
            O_blk = only(O)
            TC = TensorOperations.promote_contract(scalartype(GL_blk), scalartype(O_blk))
            GL_O = TensorOperations.tensoralloc_contract(
                TC,
                GL_blk, ((1, 3), (2,)), false,
                O_blk, ((1,), (2, 3, 4)), false,
                ((1, 3, 5), (2, 4)), Val(true), allocator
            )
            freed = false
            try
                @plansor backend = backend allocator = allocator begin
                    GL_O[-1 -2 -3; -4 -5] = GL_blk[-1 1; -4] * O_blk[1 -2; -5 -3]
                end
                freed = true
                return _fuse_env(GL_O, 1, 2, backend, allocator; free_src = true)
            catch
                freed || _free_prepare_tmp!(GL_O, allocator)
                rethrow()
            end
        end

        TC = TensorOperations.promote_contract(scalartype(GL), scalartype(O))
        GL_O = TensorOperations.tensoralloc_contract(
            TC,
            GL, ((1, 3), (2,)), false,
            O, ((1,), (2, 3, 4)), false,
            ((1, 3, 5), (2, 4)), Val(true), allocator
        )
        freed = false
        try
            @plansor backend = backend allocator = allocator begin
                GL_O[-1 -2 -3; -4 -5] = GL[-1 1; -4] * O[1 -2; -5 -3]
            end
            freed = true
            return _fuse_env(GL_O, 1, 2, backend, allocator; free_src = true)
        catch
            freed || _free_prepare_tmp!(GL_O, allocator)
            rethrow()
        end
    finally
        allocator_reset!(allocator, cp)
    end
end

function prepare_operator_right(::Val{1}, GR, O, backend, allocator)
    GR isa TensorMap && return GR
    # Single-block / single-nonempty-block fast path (Rank-6): avoid densifying `GR` via
    # `TensorMap(GR)` (which allocates a fresh v-sized copy) whenever a single block spans
    # the entire collapsed space.
    if GR isa AbstractBlockTensorMap
        blk = _try_single_nonempty_block(GR)
        isnothing(blk) || return blk
    end
    return TensorMap(GR)
end
function prepare_operator_right(::Val{2}, GR, O, backend, allocator)
    cp = allocator_checkpoint!(allocator)
    try
        if _prepare_chunk_eligible(GR, O, 1, _estimated_prepared_right_bytes(GR, O))
            R = _prepare_env_chunked(Val(:right), GR, O, backend, allocator)
            isnothing(R) || return R
        end
        if GR isa AbstractBlockTensorMap && O isa AbstractBlockTensorMap &&
                length(GR) == 1 && length(O) == 1 &&
                (!BlockTensorKit.issparse(GR) || BlockTensorKit.nonzero_length(GR) == 1) &&
                (!BlockTensorKit.issparse(O) || BlockTensorKit.nonzero_length(O) == 1)
            GR_blk = only(GR)
            O_blk = only(O)
            TC = TensorOperations.promote_contract(scalartype(O_blk), scalartype(GR_blk))
            O_GR = TensorOperations.tensoralloc_contract(
                TC,
                O_blk, ((1, 2, 3), (4,)), false,
                GR_blk, ((2,), (1, 3)), false,
                ((4, 3), (5, 2, 1)), Val(true), allocator
            )
            freed = false
            try
                @plansor backend = backend allocator = allocator begin
                    O_GR[-1 -2; -4 -5 -3] = O_blk[-3 -5; -2 1] * GR_blk[-1 1; -4]
                end
                freed = true
                return _fuse_env(O_GR, 2, 1, backend, allocator; free_src = true)
            catch
                freed || _free_prepare_tmp!(O_GR, allocator)
                rethrow()
            end
        end

        TC = TensorOperations.promote_contract(scalartype(O), scalartype(GR))
        O_GR = TensorOperations.tensoralloc_contract(
            TC,
            O, ((1, 2, 3), (4,)), false,
            GR, ((2,), (1, 3)), false,
            ((4, 3), (5, 2, 1)), Val(true), allocator
        )
        freed = false
        try
            @plansor backend = backend allocator = allocator begin
                O_GR[-1 -2; -4 -5 -3] = O[-3 -5; -2 1] * GR[-1 1; -4]
            end
            freed = true
            return _fuse_env(O_GR, 2, 1, backend, allocator; free_src = true)
        catch
            freed || _free_prepare_tmp!(O_GR, allocator)
            rethrow()
        end
    finally
        allocator_reset!(allocator, cp)
    end
end

function prepare_operator!!(H::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})
    backend, allocator = H.backend, H.allocator
    O = only(H.operators)
    L = prepare_operator_left(Val(1), H.leftenv, O, backend, allocator)
    R = nothing
    try
        R = prepare_operator_right(Val(1), H.rightenv, O, backend, allocator)
        return prepared_operator_type(typeof(H))(L, R, backend, allocator)
    catch
        _is_device_tensor(L) && _free_gpu_if_unaliased!(L, H.leftenv)
        !isnothing(R) && _is_device_tensor(R) && _free_gpu_if_unaliased!(R, H.rightenv)
        rethrow()
    end
end

function prepare_operator!!(
        H::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor}
    )
    backend, allocator = H.backend, H.allocator
    L = prepare_operator_left(Val(2), H.leftenv, H.operators[1], backend, allocator)
    R = nothing
    try
        R = prepare_operator_right(Val(2), H.rightenv, H.operators[2], backend, allocator)
        return prepared_operator_type(typeof(H))(L, R, backend, allocator)
    catch
        _is_device_tensor(L) && _free_gpu_if_unaliased!(L, H.leftenv)
        !isnothing(R) && _is_device_tensor(R) && _free_gpu_if_unaliased!(R, H.rightenv)
        rethrow()
    end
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
@inline _block_mul!(C, A, B, α, β, backend) = mul!(C, A, B, _blasscalar(α), _blasscalar(β))
@inline _block_mul!(C, A, B, α, β, backend, allocator) = _block_mul!(C, A, B, α, β, backend)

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
            _run_gemm_descs_cpu!(xR_data, x_fused.data, R_fused.data, plan.mul_front_descs)
            _run_gemm_descs_cpu!(y_data, L_fused.data, xR_data, plan.block_mul_descs)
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
        if plan.block_mul_ready && backend isa DefaultBackend && same_eltype && space_ok &&
                x_fused.data isa HostStorage
            y_data = isnothing(out) ?
                TensorOperations.tensoralloc(M, plan.dim_LxR, Val(false), DefaultAllocator()) :
                LxR_fused.data
            _run_gemm_descs_cpu!(y_data, L_fused.data, xR_data, plan.block_mul_descs)
            isnothing(LxR_fused) && (LxR_fused = TensorMap{T, S, 1, 1, typeof(y_data)}(y_data, plan.V_LxR_fused))
        elseif isnothing(LxR_fused)
            if same_eltype
                y_data = TensorOperations.tensoralloc(M, plan.dim_LxR, Val(false), DefaultAllocator())
                y_tmp = TensorMap{T, S, 1, 1, typeof(y_data)}(y_data, plan.V_LxR_fused)
                LxR_fused = _block_mul!(y_tmp, L_fused, xR, backend)
            else
                LxR_fused = _block_mul(L_fused, xR, backend)
            end
        else
            LxR_fused = _block_mul!(LxR_fused, L_fused, xR, backend)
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

function _precomputed_apply_into_with_plan!(
        y::TensorMap,
        H::PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄},
        x_fused::TensorMap,
    ) where {T, S, M, N₁, N₂, N₃, N₄}
    plan = H.plan
    backend, allocator = H.backend, H.allocator
    L_fused, R_fused = H.leftenv_fused, H.rightenv_fused
    Tx = scalartype(x_fused)
    (Tx === T && scalartype(y) === T) || return nothing
    (space(x_fused) == plan.V_x_fused && space(y) == plan.V_y) || return nothing
    y_data = y.data
    if plan.cpu_gemm_ready && backend isa DefaultBackend && x_fused.data isa HostStorage &&
            y_data isa HostStorage
        cp = allocator_checkpoint!(allocator)
        xR_data = TensorOperations.tensoralloc(M, plan.dim_xR, Val(true), allocator)
        try
            _run_gemm_descs_cpu!(xR_data, x_fused.data, R_fused.data, plan.mul_front_descs)
            _run_gemm_descs_cpu!(y_data, L_fused.data, xR_data, plan.block_mul_descs)
        finally
            TensorOperations.tensorfree!(xR_data, allocator)
            allocator_reset!(allocator, cp)
        end
        return y
    end
    cp = allocator_checkpoint!(allocator)
    xR_data = TensorOperations.tensoralloc(M, plan.dim_xR, Val(true), allocator)
    xR = TensorMap{T, S, 2, 1, typeof(xR_data)}(xR_data, plan.V_xR)
    try
        mul_front!(xR, x_fused, R_fused, One(), Zero(), backend, allocator)
        if plan.block_mul_ready && backend isa DefaultBackend &&
                x_fused.data isa HostStorage && y_data isa HostStorage
            _run_gemm_descs_cpu!(y_data, L_fused.data, xR_data, plan.block_mul_descs)
        else
            y_fused = TensorMap{T, S, 1, 1, typeof(y_data)}(y_data, plan.V_LxR_fused)
            _block_mul!(y_fused, L_fused, xR, backend)
        end
    finally
        TensorOperations.tensorfree!(xR, allocator)
        allocator_reset!(allocator, cp)
    end
    return y
end

@inline function KrylovKit._supports_inplace_apply(
        H::PrecomputedDerivative{T, S, M, N₁, N₂, N₃, N₄}, x::TensorMap
    ) where {T, S, M, N₁, N₂, N₃, N₄}
    return scalartype(x) === T &&
        (H isa PrecomputedCDerivative || H isa PrecomputedACDerivative || H isa PrecomputedAC2Derivative)
end
function KrylovKit._apply_inplace!(
        y::TensorMap, H::PrecomputedCDerivative, x::MPSBondTensor
    )
    return _precomputed_apply_into_with_plan!(y, H, x)
end
function KrylovKit._apply_inplace!(
        y::TensorMap, H::PrecomputedACDerivative, x::MPSTensor
    )
    return _precomputed_apply_into_with_plan!(y, H, _fused_x(H, x))
end
function KrylovKit._apply_inplace!(
        y::TensorMap, H::PrecomputedAC2Derivative, x::MPOTensor
    )
    return _precomputed_apply_into_with_plan!(y, H, _fused_x(H, x))
end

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
Base.@assume_effects :foldable function halftypes(::Val{1}, ::Type{G}, ::Type{W}) where {G, W}
    P = prepared_operator_type(MPO_AC_Hamiltonian{G, W, G, DefaultBackend, DefaultAllocator})
    return fieldtype(P, :leftenv), fieldtype(P, :rightenv)
end
Base.@assume_effects :foldable function halftypes(::Val{2}, ::Type{G}, ::Type{W}) where {G, W}
    P = prepared_operator_type(MPO_AC2_Hamiltonian{G, W, W, G, DefaultBackend, DefaultAllocator})
    return fieldtype(P, :leftenv), fieldtype(P, :rightenv)
end

function environment_halves(O::Union{FiniteMPO, InfiniteMPO}, ::Type{G}, N) where {G}
    W = eltype(O)
    (G <: MPSTensor && W <: MPOTensor && isconcretetype(W)) || return nothing
    L1, R1 = halftypes(Val(1), G, W)
    L2, R2 = halftypes(Val(2), G, W)
    AC = PreparedHalves{L1, R1, G}(N)
    AC2 = PreparedHalves{L2, R2, G}(N)
    return (; AC, AC2)
end

prepare_operator_left(n::Val, O::Union{FiniteMPO, InfiniteMPO}, envs, GL, site, backend, allocator) =
    prepare_operator_left(n, GL, O[site], backend, allocator)
prepare_operator_right(n::Val, O::Union{FiniteMPO, InfiniteMPO}, envs, GR, site, backend, allocator) =
    prepare_operator_right(n, GR, O[site], backend, allocator)

assemble_operator_halves(L::AbstractTensorMap, R::AbstractTensorMap, backend, allocator) =
    PrecomputedDerivative(L, R, backend, allocator)

function hamiltonian_from_halves(n::Val{N}, site, below, envs, backend, allocator) where {N}
    halves = envs isa FiniteEnvironments && has_halves(envs) ? halfstorage(envs, n) : nothing
    prev_lsrc = isnothing(halves) ? nothing : halves.lsources[site]
    prev_rsrc = isnothing(halves) ? nothing : halves.rsources[site + N - 1]
    try
        L = lefthalf(n, envs, site, below; backend, allocator)
        R = righthalf(n, envs, site + N - 1, below; backend, allocator)
        return assemble_operator_halves(L, R, backend, allocator)
    catch
        if !isnothing(halves)
            halves.lsources[site] !== prev_lsrc && drop_lefthalf!(halves, site)
            halves.rsources[site + N - 1] !== prev_rsrc && drop_righthalf!(halves, site + N - 1)
        end
        rethrow()
    end
end

include("blockwise_derivative.jl")
