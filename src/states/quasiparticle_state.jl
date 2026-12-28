#=
Should not be constructed by the user - acts like a vector (used in eigsolve)
I think it makes sense to see these things as an actual state instead of return an array of B tensors (what we used to do)
This will allow us to plot energy density (finite qp) and measure observables.
=#

"""
$(TYPEDEF)

Left-gauged quasiparticle excitation ansatz on top of a matrix product state ground state.
The excitation is parametrized through the left-gauge nullspace of the ground-state tensors,
and the object behaves as a vector so it can be handed directly to the iterative eigensolvers
used by [`excitations`](@ref).

For a `FiniteMPS` ground state this represents a finite (localized) quasiparticle; for an
`InfiniteMPS` ground state it represents a momentum eigenstate with the given `momentum`.
When `left_gs !== right_gs` the ansatz describes a domain wall between the two ground states.

# Constructors

    LeftGaugedQP(datfun, left_gs, right_gs = left_gs; sector, momentum = 0.0)

These states are normally produced by [`excitations`](@ref) with a
[`QuasiparticleAnsatz`](@ref) rather than constructed directly. When constructing manually,
`datfun` initializes the variational tensors (e.g. `rand`/`randn`), `sector` selects the
charge sector of the excitation, and `momentum` sets the momentum for infinite ground states.

# Fields

- `left_gs`, `right_gs`: the ground state(s) the excitation lives on; distinct values yield a domain wall.
- `VLs`: left-nullspace tensors of the ground-state `AL` (satisfying `AL' * VL == 0`).
- `Xs`: the variational parameters of the ansatz.
- `momentum`: the excitation momentum (used for infinite ground states).

# See also

[`RightGaugedQP`](@ref), [`QP`](@ref)
"""
struct LeftGaugedQP{S, T1, T2, E <: Number}
    # !(left_gs === right_gs) => domain wall excitation
    left_gs::S
    right_gs::S

    VLs::Vector{T1} # AL' VL = 0 (and VL*X = B)
    Xs::Vector{T2} # contains variational parameters

    momentum::E
end

"""
$(TYPEDEF)

Right-gauged counterpart of [`LeftGaugedQP`](@ref): the same quasiparticle excitation ansatz,
but parametrized through the right-gauge nullspace of the ground-state tensors. It is most
often obtained via `convert(RightGaugedQP, ϕ)` from a `LeftGaugedQP` rather than constructed
directly.

# Constructors

    RightGaugedQP(datfun, left_gs, right_gs = left_gs; sector, momentum = 0.0)

# Fields

- `left_gs`, `right_gs`: the ground state(s) the excitation lives on; distinct values yield a domain wall.
- `Xs`: the variational parameters of the ansatz.
- `VRs`: right-nullspace tensors of the ground-state `AR`.
- `momentum`: the excitation momentum (used for infinite ground states).

# See also

[`LeftGaugedQP`](@ref), [`QP`](@ref)
"""
struct RightGaugedQP{S, T1, T2, E <: Number}
    # !(left_gs === right_gs) => domain wall excitation
    left_gs::S
    right_gs::S

    Xs::Vector{T2}
    VRs::Vector{T1}

    momentum::E
end

function leftgaugedqptype(::Type{S}, ::Type{E}) where {S, E <: Number}
    T1 = eltype(S)
    T2 = tensormaptype(spacetype(T1), 1, 2, similarstoragetype(T1, complex(scalartype(T1))))
    return LeftGaugedQP{S, T1, T2, E}
end

# The quasiparticle environments pick up phases `cis(±momentum)`, so infinite quasiparticles are
# complex for any momentum but zero; they are always complex to keep their type independent of it.
_quasiparticle_scalartype(gs::InfiniteMPS) = complex(scalartype(gs))
_quasiparticle_scalartype(gs) = scalartype(gs)

# Refcounted root table for fixed-backing `Memory{T}` owners (Julia >= 1.11) backing zero-offset
# carved `Vector{T}` slices (`TensorKit.StridedSubblocks` requires `memoryrefoffset == 1`).
#
# Why a root table is required on Julia 1.11–1.13:
#   A finalizer closure attached to `carved` does not prevent `owner` from being finalized
#   earlier than `carved` (or collected/marked dead in `WeakRef` probes) when `owner` is only
#   reachable through the finalizer closure; physical reclamation is distinct from early
#   finalization, and we need `owner` strongly rooted until every carved `Memory` is gone.
#   Pinning the fixed-backing `owner` (`Memory{T}` or a snapshot `Vector{Memory{T}}` —
#   NEVER a mutable `Xs` container or resizable `Vector{T}` header, whose backing can move on
#   `sizehint!`/`resize!`) in `_PINNED_QP_MEMS` keeps `owner` strongly rooted for the exact
#   lifetime of every carved `Memory`.
#
# Why the finalizer is non-blocking (`base/gcutils.jl` finalizer safety):
#   Finalizers must NEVER call blocking `lock(...)`. `_ReleaseFlatMem` uses `trylock` and
#   defers cleanup to `Threads.@spawn` only if the lock is contended.
mutable struct _FlatMemHandle
    const id::UInt
    @atomic refs::Int
end

const _PINNED_QP_MEMS_LOCK = ReentrantLock()
const _PINNED_QP_MEMS = Dict{UInt, Any}()
const _PINNED_QP_NEXT_ID = Threads.Atomic{UInt}(UInt(0))

struct _ReleaseFlatMem
    handle::_FlatMemHandle
end
function (r::_ReleaseFlatMem)(_)
    h = r.handle
    if (@atomic h.refs -= 1) == 0
        if trylock(_PINNED_QP_MEMS_LOCK)
            try
                delete!(_PINNED_QP_MEMS, h.id)
            finally
                unlock(_PINNED_QP_MEMS_LOCK)
            end
        else
            id = h.id
            Threads.@spawn @lock _PINNED_QP_MEMS_LOCK delete!(_PINNED_QP_MEMS, id)
        end
    end
    return nothing
end

function _pin_flat_mem(owner)::_FlatMemHandle
    id = Threads.atomic_add!(_PINNED_QP_NEXT_ID, UInt(1)) + UInt(1)
    h = _FlatMemHandle(id, 0)
    @lock _PINNED_QP_MEMS_LOCK _PINNED_QP_MEMS[id] = owner
    return h
end

function _wrap_pinned_mem_slice(h::_FlatMemHandle, ptr::Ptr{T}, n::Int) where {T}
    @static if VERSION >= v"1.11"
        mem = unsafe_wrap(Memory{T}, ptr, n)
        @atomic h.refs += 1
        finalizer(_ReleaseFlatMem(h), mem)
        return Base.wrap(Array, mem, (n,))
    else
        throw(ArgumentError("_wrap_pinned_mem_slice requires Julia >= 1.11"))
    end
end

function _qp_slice_buf_owned(buf::Vector{T}, h::_FlatMemHandle, off::Int, n::Int) where {T}
    n == 0 && return Vector{T}(undef, 0)
    @static if VERSION >= v"1.11"
        owner = buf.ref.mem
        # Always carve a fresh zero-offset `Memory` pinned to `owner` (even when `off == 1 &&
        # n == length(buf)`) so we never expose the resizable `buf::Vector{T}` header.
        return GC.@preserve owner _wrap_pinned_mem_slice(h, pointer(buf, off), n)
    else
        return Vector{T}(undef, n)
    end
end

function _qp_slice_buf_owned(buf::DenseVector{T}, ::Nothing, off::Int, n::Int) where {T}
    n == 0 && return similar(buf, T, 0)
    return view(buf, off:(off + n - 1))
end

# Whether `QP` contiguous packing is safe and supported for `(V, T)` on this Julia version.
# Opt-in only: defaults to `false` so unknown custom `DenseVector` types (which may not have a
# zero-copy same-type slicing path) fall back cleanly to canonical per-site `similar`.
# Enabled for CPU `Vector` on Julia >= 1.11 (immutable `Memory` rooting) and for `CuVector`
# in `MPSKitCUDAExt`, restricted to `isbitstype(T)` so non-bits types (e.g. `BigFloat`) use
# TensorKit's canonical `similar` initialization rather than uninitialized raw buffers.
@inline _qp_can_pack_storage(::Type, ::Type{<:Number})::Bool = false
@inline function _qp_can_pack_storage(::Type{<:Vector}, ::Type{T})::Bool where {T <: Number}
    @static if VERSION >= v"1.11"
        return isbitstype(T)
    else
        return false
    end
end

# Determine exact `TensorMap` data buffer length for a `HomSpace` (matching `TensorKit.blockstructure`).
@inline function _qp_homspace_datalen(sp::HomSpace)::Int
    n = 0
    for (_, r) in values(TensorKit.blockstructure(sp))
        n = max(n, last(r))
    end
    return n
end

function _qp_pack_contiguous_xs(
        spaces::Vector{H}, proto_vec::V, ::Type{T}
    ) where {H <: HomSpace, V <: DenseVector, T <: Number}
    lens = Int[_qp_homspace_datalen(sp) for sp in spaces]
    total = sum(lens; init = 0)
    buf = similar(proto_vec, T, total)
    @static if VERSION >= v"1.11"
        # Pin the immutable `Memory{T}` (`buf.ref.mem`), NOT the resizable `buf::Vector{T}`.
        h = (buf isa Vector{T} && total > 0) ? _pin_flat_mem(buf.ref.mem) : nothing
    else
        h = nothing
    end
    # Compute concrete element type `T2` so `Xs` is strictly inferred (`Vector{TensorMap{...}}`).
    S = spacetype(H)
    N₁ = numout(H)
    N₂ = numin(H)
    T2 = TensorMap{T, S, N₁, N₂, typeof(buf)}
    Xs = Vector{T2}(undef, length(spaces))
    off = 1
    @inbounds for i in eachindex(spaces)
        ni = lens[i]
        sp = spaces[i]
        xi_data = _qp_slice_buf_owned(buf, h, off, ni)
        off += ni
        Xs[i] = T2(xi_data, sp)
    end
    if h !== nothing && (@atomic h.refs) == 0
        @lock _PINNED_QP_MEMS_LOCK delete!(_PINNED_QP_MEMS, h.id)
    end
    _qp_register_owned_pack!(buf)
    _qp_release_pack_buf!(buf)
    return Xs, buf
end

# Register an owned contiguous pack buffer for deterministic release by `_free_temp_qp_xs!`
# (no-op on CPU). `MPSKitCUDAExt` overrides this for `CuVector` to record `buf.data.rc` in a
# lock-guarded weak table so `_free_temp_qp_xs!` never infers ownership from geometry alone.
@inline _qp_register_owned_pack!(buf) = nothing

# Release the packing buffer's own handle after slicing into per-site views (no-op on CPU).
# `MPSKitCUDAExt` overrides this for `CuVector` so the discarded `buf` does not retain an
# extra refcounted `CUDA.DataRef` beyond the per-site views. Note that on GPU the second
# return value `buf` of `_qp_pack_contiguous_xs` has already had its own `DataRef` released
# (`buf.data.freed == true` when non-empty); callers must not read/write `buf` on GPU.
@inline _qp_release_pack_buf!(buf) = nothing

#constructors
function LeftGaugedQP(
        datfun, left_gs, right_gs = left_gs;
        sector = leftunit(left_gs), momentum = 0.0
    )
    # find the left null spaces for the TNS
    excitation_space = Vect[typeof(sector)](sector => 1)
    VLs = convert(Vector, map(left_null, left_gs.AL))
    T = _quasiparticle_scalartype(left_gs)
    T1 = eltype(VLs)
    if T1 <: TensorMap && _qp_can_pack_storage(storagetype(T1), T) &&
            TensorKit.InnerProductStyle(spacetype(T1)) === TensorKit.EuclideanInnerProduct() &&
            !isempty(VLs)
        spaces = [
            right_virtualspace(vl) ← excitation_space ⊗ right_virtualspace(right_gs, loc)
            for (loc, vl) in enumerate(VLs)
        ]
        Xs, _ = _qp_pack_contiguous_xs(spaces, VLs[1].data, T)
        for x in Xs
            fill_data!(x, datfun)
        end
    else
        Xs = map(enumerate(VLs)) do (loc, vl)
            x = similar(
                vl, _quasiparticle_scalartype(left_gs),
                right_virtualspace(vl) ← excitation_space ⊗ right_virtualspace(right_gs, loc)
            )
            fill_data!(x, datfun)
            return x
        end
    end
    sum(dim, Xs) == 0 && @warn "LeftGaugedQP: No possible fusion channels"
    left_gs isa InfiniteMPS ||
        momentum == zero(momentum) ||
        @warn "momentum is ignored for finite quasiparticles"
    return LeftGaugedQP(left_gs, right_gs, VLs, Xs, momentum)
end
function LeftGaugedQP(
        datfun, left_gs::MultilineMPS, right_gs::MultilineMPS = left_gs;
        sector = leftunit(left_gs), momentum = 0.0
    )
    # not sure why this is needed for type stability
    Tresult = leftgaugedqptype(eltype(parent(left_gs)), typeof(momentum))
    qp_rows = Vector{Tresult}(undef, size(left_gs, 1))
    for row in eachindex(qp_rows)
        qp_rows[row] = LeftGaugedQP(datfun, left_gs[row], right_gs[row]; sector, momentum)
    end
    return Multiline(qp_rows)
end

function RightGaugedQP(
        datfun, left_gs, right_gs = left_gs;
        sector = leftunit(left_gs), momentum = 0.0
    )
    # find the left null spaces for the TNS
    excitation_space = Vect[typeof(sector)](sector => 1)
    VRs = convert(Vector, map(x -> right_null!(_transpose_tail(x; copy = true)), right_gs.AR))
    T = _quasiparticle_scalartype(left_gs)
    T1 = eltype(VRs)
    if T1 <: TensorMap && _qp_can_pack_storage(storagetype(T1), T) &&
            TensorKit.InnerProductStyle(spacetype(T1)) === TensorKit.EuclideanInnerProduct() &&
            !isempty(VRs)
        spaces = [
            left_virtualspace(left_gs, i) ← excitation_space ⊗ _firstspace(vr)
            for (i, vr) in enumerate(VRs)
        ]
        Xs, _ = _qp_pack_contiguous_xs(spaces, VRs[1].data, T)
        for x in Xs
            fill_data!(x, datfun)
        end
    else
        Xs = map(enumerate(VRs)) do (i, vr)
            x = similar(
                vr, _quasiparticle_scalartype(left_gs),
                left_virtualspace(left_gs, i) ← excitation_space ⊗ _firstspace(vr)
            )
            return fill_data!(x, datfun)
        end
    end
    left_gs isa InfiniteMPS ||
        momentum == zero(momentum) ||
        @warn "momentum is ignored for finite quasiparticles"
    return RightGaugedQP(left_gs, right_gs, Xs, VRs, momentum)
end

# the same quasiparticle at a different momentum
function with_momentum(ϕ::LeftGaugedQP, momentum)
    ϕ′ = copy(ϕ)
    return LeftGaugedQP(
        ϕ′.left_gs, ϕ′.right_gs, ϕ′.VLs, ϕ′.Xs, convert(typeof(ϕ.momentum), momentum)
    )
end
with_momentum(ϕ::Multiline, momentum) = Multiline(map(x -> with_momentum(x, momentum), parent(ϕ)))

#gauge dependent code
function _qp_similar_xs(Xs::Vector{TM}, ::Type{T}) where {TM <: TensorMap, T <: Number}
    if _qp_can_pack_storage(storagetype(TM), T) &&
            TensorKit.InnerProductStyle(spacetype(TM)) === TensorKit.EuclideanInnerProduct() &&
            !isempty(Xs)
        spaces = [space(x) for x in Xs]
        new_Xs, _ = _qp_pack_contiguous_xs(spaces, Xs[1].data, T)
        return new_Xs
    end
    return similar.(Xs, T)
end
_qp_similar_xs(Xs, ::Type{T}) where {T <: Number} = similar.(Xs, T)

function Base.similar(v::LeftGaugedQP, ::Type{T} = scalartype(v)) where {T <: Number}
    return LeftGaugedQP(v.left_gs, v.right_gs, v.VLs, _qp_similar_xs(v.Xs, T), v.momentum)
end
function Base.similar(v::RightGaugedQP, ::Type{T} = scalartype(v)) where {T <: Number}
    return RightGaugedQP(v.left_gs, v.right_gs, _qp_similar_xs(v.Xs, T), v.VRs, v.momentum)
end

function _qp_getindex(
        v::LeftGaugedQP, i::Int,
        backend::AbstractBackend = DefaultBackend(),
        allocator = DefaultAllocator(),
    )
    idx = mod1(i, length(v.Xs))
    VL = v.VLs[idx]
    X = v.Xs[idx]
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, X) : backend
    if backend_eff isa DefaultBackend && !(allocator isa BufferAllocator)
        return VL * X
    end
    V = TensorKit.compose(space(VL), space(X))
    T = TensorOperations.promote_contract(scalartype(VL), scalartype(X))
    M = TensorKit.promote_storagetype(T, VL, X)
    TT = tensormaptype(spacetype(V), numout(V), numin(V), M)
    B = allocator isa BufferAllocator ?
        TensorOperations.tensoralloc(TT, V, Val(true), allocator) :
        TT(undef, V)
    return _block_mul!(B, VL, X, true, false, backend_eff, allocator)
end
function _qp_getindex(
        v::RightGaugedQP, i::Int,
        backend::AbstractBackend = DefaultBackend(),
        allocator = DefaultAllocator(),
    )
    idx = mod1(i, length(v.Xs))
    X = v.Xs[idx]
    VR = v.VRs[idx]
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, X) : backend
    if BraidingStyle(sectortype(X)) isa Bosonic
        return @tensor backend = backend_eff allocator = allocator t[-1 -2; -3 -4] := X[-1; -3 1] * VR[1; -4 -2]
    end
    return @plansor backend = backend_eff allocator = allocator t[-1 -2; -3 -4] := X[-1; -3 1] * VR[1; -4 -2]
end

function _qp_setindex!(
        v::LeftGaugedQP, B, i::Int,
        backend::AbstractBackend = DefaultBackend(),
        allocator = DefaultAllocator(),
    )
    idx = mod1(i, length(v.Xs))
    VL = v.VLs[idx]
    X = v.Xs[idx]
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, X) : backend
    if space(X) == TensorKit.compose(space(VL'), space(B)) &&
            promote_type(scalartype(VL), scalartype(B)) <: scalartype(X)
        _block_mul!(X, VL', B, true, false, backend_eff, allocator)
        return v
    end
    if backend_eff isa DefaultBackend
        v.Xs[idx] = VL' * B
        return v
    end
    V = TensorKit.compose(space(VL'), space(B))
    T = TensorOperations.promote_contract(scalartype(VL), scalartype(B))
    M = TensorKit.promote_storagetype(T, VL, B)
    Xnew = tensormaptype(spacetype(V), numout(V), numin(V), M)(undef, V)
    v.Xs[idx] = _block_mul!(Xnew, VL', B, true, false, backend_eff, allocator)
    return v
end
function _qp_setindex!(
        v::RightGaugedQP, B, i::Int,
        backend::AbstractBackend = DefaultBackend(),
        allocator = DefaultAllocator(),
    )
    idx = mod1(i, length(v.Xs))
    VR = v.VRs[idx]
    X = v.Xs[idx]
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, X) : backend
    expected_V = space(B, 1) ← (space(B, 3)' ⊗ space(VR, 1))
    space(X) == expected_V || throw(SpaceMismatch("RightGaugedQP[$idx] space $(space(X)) does not match expected $expected_V"))
    if promote_type(scalartype(VR), scalartype(B)) <: scalartype(X)
        if BraidingStyle(sectortype(B)) isa Bosonic
            @tensor backend = backend_eff allocator = allocator X[-1; -2 -3] = B[-1 1; -2 2] * conj(VR[-3; 2 1])
        else
            @plansor backend = backend_eff allocator = allocator X[-1; -2 -3] = B[-1 1; -2 2] * conj(VR[-3; 2 1])
        end
    else
        if BraidingStyle(sectortype(B)) isa Bosonic
            @tensor backend = backend_eff allocator = allocator Xnew[-1; -2 -3] := B[-1 1; -2 2] * conj(VR[-3; 2 1])
        else
            @plansor backend = backend_eff allocator = allocator Xnew[-1; -2 -3] := B[-1 1; -2 2] * conj(VR[-3; 2 1])
        end
        v.Xs[idx] = Xnew
    end
    return v
end

Base.getindex(v::LeftGaugedQP, i::Int) = _qp_getindex(v, i)
Base.getindex(v::RightGaugedQP, i::Int) = _qp_getindex(v, i)

Base.setindex!(v::LeftGaugedQP, B, i::Int) = _qp_setindex!(v, B, i)
Base.setindex!(v::RightGaugedQP, B, i::Int) = _qp_setindex!(v, B, i)

#conversion between gauges (partially implemented)
function Base.convert(
        ::Type{RightGaugedQP}, input::LeftGaugedQP{S}
    ) where {S <: InfiniteMPS}
    rg = RightGaugedQP(
        zero, input.left_gs, input.right_gs;
        sector = first(sectors(auxiliaryspace(input))), momentum = input.momentum
    )
    len = length(input)

    #construct environments
    rBs = [
        @plansor t[-1; -2 -3] := input[len][-1 2; -2 3] *
            conj(input.right_gs.AR[len][-3 2; 3]) * exp(1im * input.momentum)
    ]
    for i in (len - 1):-1:1
        t = TransferMatrix(input.left_gs.AL[i], input.right_gs.AR[i]) * rBs[end]
        @plansor t[-1; -2 -3] += input[i][-1 2; -2 3] * conj(input.right_gs.AR[i][-3 2; 3])
        push!(rBs, exp(1im * input.momentum) * t)
    end
    rBs = reverse(rBs)

    tm = TransferMatrix(input.left_gs.AL, input.right_gs.AR)

    if istrivial(input)
        tm = regularize(tm, l_LR(input.right_gs), r_LR(input.right_gs))
    end

    rBE, convhist = linsolve(
        tm, rBs[1], rBs[1], GMRES(), 1, -exp(1im * input.momentum * len)
    )
    convhist.converged == 0 && @warn "failed to converge: normres = $(convhist.normres)"

    rBs[1] = rBE
    for i in len:-1:2
        rBE = TransferMatrix(input.left_gs.AL[i], input.right_gs.AR[i]) * rBE *
            exp(1im * input.momentum)
        rBs[i] += rBE
    end

    #final contraction is now easy
    for i in 1:len
        @plansor T[-1 -2; -3 -4] := input.left_gs.AL[i][-1 -2; 1] *
            rBs[mod1(i + 1, end)][1; -3 -4]
        @plansor T[-1 -2; -3 -4] += input[i][-1 -2; -3 -4]
        rg[i] = T
    end

    return rg
end
function Base.convert(
        ::Type{LeftGaugedQP}, input::RightGaugedQP{S}
    ) where {S <: InfiniteMPS}
    lg = LeftGaugedQP(
        zero, input.left_gs, input.right_gs;
        sector = first(sectors(auxiliaryspace(input))), momentum = input.momentum
    )
    len = length(input)

    lBs = [
        @plansor t[-1; -2 -3] := input[1][1 2; -2 -3] *
            conj(input.left_gs.AL[1][1 2; -1])
    ] ./
        exp(1im * input.momentum)
    for i in 2:len
        t = lBs[end] * TransferMatrix(input.right_gs.AR[i], input.left_gs.AL[i])
        @plansor t[-1; -2 -3] += input[i][1 2; -2 -3] * conj(input.left_gs.AL[i][1 2; -1])
        push!(lBs, t / exp(1im * input.momentum))
    end

    tm = TransferMatrix(input.right_gs.AR, input.left_gs.AL)
    if istrivial(input)
        tm = regularize(tm, l_RL(input.right_gs), r_RL(input.right_gs))
    end

    lBE, convhist = linsolve(
        flip(tm), lBs[end], lBs[end], GMRES(), 1, -1 / exp(1im * input.momentum * len)
    )
    convhist.converged == 0 && @warn "failed to converge: normres = $(convhist.normres)"

    lBs[end] = lBE
    for i in 1:(len - 1)
        lBE = lBE * TransferMatrix(input.right_gs.AR[i], input.left_gs.AL[i]) /
            exp(1im * input.momentum)
        lBs[i] += lBE
    end

    for i in 1:len
        @plansor T[-1 -2; -3 -4] := lBs[mod1(i - 1, len)][-1; -3 1] *
            input.right_gs.AR[i][1 -2; -4]
        @plansor T[-1 -2; -3 -4] += input[i][-1 -2; -3 -4]
        lg[i] = T
    end

    return lg
end

# gauge independent code
"""
    QP{S, T1, T2}

Union of the quasiparticle excitation ansätze [`LeftGaugedQP`](@ref) and
[`RightGaugedQP`](@ref). It is used for dispatch and to share their gauge-independent
interface; it is not a concrete type and cannot be constructed on its own. The internal
aliases `FiniteQP` and `InfiniteQP` further restrict the ground-state type to `FiniteMPS`
or `InfiniteMPS` respectively.
"""
const QP{S, T1, T2} = Union{LeftGaugedQP{S, T1, T2}, RightGaugedQP{S, T1, T2}}
const FiniteQP{S <: FiniteMPS, T1, T2} = QP{S, T1, T2}
const InfiniteQP{S <: InfiniteMPS, T1, T2} = QP{S, T1, T2}
const MultilineQP{Q <: QP} = Multiline{Q}

GeometryStyle(::Type{<:QP{S, T1, T2}}) where {S, T1, T2} = GeometryStyle(S)

TensorKit.spacetype(::Union{QP{S}, Type{<:QP{S}}}) where {S} = spacetype(S)
TensorKit.sectortype(::Union{QP{S}, Type{<:QP{S}}}) where {S} = sectortype(S)
TensorKit.storagetype(::Type{<:QP{S, T1, T2}}) where {S, T1, T2} = storagetype(T2)

physicalspace(state::QP, i::Int) = physicalspace(state.left_gs, i)
physicalspace(state::QP) = physicalspace(state.left_gs)
left_virtualspace(state::QP, i::Int) = left_virtualspace(state.left_gs, i)
left_virtualspace(state::QP) = map(Base.Fix1(left_virtualspace, state), eachsite(state))
right_virtualspace(state::QP, i::Int) = right_virtualspace(state.right_gs, i)
right_virtualspace(state::QP) = map(Base.Fix1(right_virtualspace, state), eachsite(state))
auxiliaryspace(state::QP) = space(state.Xs[1], 2)
auxiliarysector(state::QP) = only(sectors(auxiliaryspace(state)))
eachsite(state::QP) = eachsite(state.left_gs)

istopological(qp::QP) = qp.left_gs !== qp.right_gs
istrivial(qp::QP) = !istopological(qp) && isunit(auxiliarysector(qp))

Base.copy(a::QP) = copy!(similar(a), a)
Base.copyto!(a::QP, b::QP) = copy!(a, b)
function Base.copy!(a::T, b::T) where {T <: QP}
    for (i, j) in zip(a.Xs, b.Xs)
        copy!(i, j)
    end
    return a
end
Base.@constprop :aggressive function Base.getproperty(qp::QP, s::Symbol)
    if s == :trivial
        Base.depwarn("`qp.trivial` is deprecated in favor of `istrivial` and `istopological`", :trivial)
        return !istopological(qp)
    else
        return getfield(qp, s)
    end
end

function _check_qp_compat(v::T, w::T) where {T <: QP}
    length(v.Xs) == length(w.Xs) ||
        throw(DimensionMismatch("QP length mismatch: $(length(v.Xs)) != $(length(w.Xs))"))
    @inbounds for (xv, xw) in zip(v.Xs, w.Xs)
        space(xv) == space(xw) || throw(SpaceMismatch("$(space(xv)) != $(space(xw))"))
    end
    return nothing
end

function Base.:-(v::T, w::T) where {T <: QP}
    _check_qp_compat(v, w)
    t = copy(v)
    return axpy!(-1, w, t)
end
function Base.:+(v::T, w::T) where {T <: QP}
    _check_qp_compat(v, w)
    t = copy(v)
    return axpy!(1, w, t)
end

LinearAlgebra.dot(v::T, w::T) where {T <: QP} = sum(dot.(v.Xs, w.Xs))
LinearAlgebra.norm(v::QP) = norm(norm.(v.Xs))
LinearAlgebra.normalize!(w::QP) = rmul!(w, 1 / norm(w))
Base.length(v::QP) = length(v.Xs)
Base.eltype(::Type{<:QP{<:Any, <:Any, T}}) where {T} = T

function LinearAlgebra.mul!(w::T, a::Number, v::T) where {T <: QP}
    @inbounds for (i, j) in zip(w.Xs, v.Xs)
        LinearAlgebra.mul!(i, a, j)
    end
    return w
end

function LinearAlgebra.mul!(w::T, v::T, a::Number) where {T <: QP}
    @inbounds for (i, j) in zip(w.Xs, v.Xs)
        LinearAlgebra.mul!(i, j, a)
    end
    return w
end
function LinearAlgebra.rmul!(v::QP, a::Number)
    for x in v.Xs
        LinearAlgebra.rmul!(x, a)
    end
    return v
end

function LinearAlgebra.axpy!(a::Number, v::T, w::T) where {T <: QP}
    @inbounds for (i, j) in zip(w.Xs, v.Xs)
        LinearAlgebra.axpy!(a, j, i)
    end
    return w
end
function LinearAlgebra.axpby!(a::Number, v::T, b::Number, w::T) where {T <: QP}
    @inbounds for (i, j) in zip(w.Xs, v.Xs)
        LinearAlgebra.axpby!(a, j, b, i)
    end
    return w
end

Base.:*(v::QP, a::Number) = mul!(similar(v), a, v)
Base.:*(a::Number, v::QP) = mul!(similar(v), a, v)

Base.zero(v::QP) = v * 0;

function Base.convert(::Type{<:FiniteMPS}, v::QP{S}) where {S <: FiniteMPS}
    #very slow and clunky, but shouldn't be performance critical anyway

    elt = scalartype(v)

    utl = auxiliaryspace(v)
    ou = leftunitspace(utl)
    utsp = ou ⊕ ou
    upper = isometry(storagetype(site_type(v.left_gs)), utsp, ou)
    lower = left_null(upper)
    upper_I = upper * upper'
    lower_I = lower * lower'
    uplow_I = upper * lower'

    Ls = v.left_gs.AL[1:end]
    Rs = v.right_gs.AR[1:end]

    #step 0 : fuse the utility leg of B with the first leg of B
    orig_Bs = map(i -> v[i], 1:length(v))
    Bs = map(orig_Bs) do t
        frontmap = isomorphism(
            storagetype(t), fuse(utl * _firstspace(t)), utl * _firstspace(t)
        )
        @plansor tt[-1 -2; -3] := t[1 -2; 2 -3] * frontmap[-1; 2 1]
    end

    function simplefuse(temp)
        frontmap = isomorphism(
            storagetype(temp), fuse(space(temp, 1) * space(temp, 2)),
            space(temp, 1) * space(temp, 2)
        )
        backmap = isomorphism(
            storagetype(temp), space(temp, 5)' * space(temp, 4)',
            fuse(space(temp, 5)' * space(temp, 4)')
        )

        return @plansor tempp[-1 -2; -3] := frontmap[-1; 1 2] * temp[1 2 -2 3; 4] *
            backmap[4 3; -3]
    end

    #step 1 : pass utl through Ls
    passer = isomorphism(storagetype(eltype(Ls)), utl, utl)
    for (i, L) in enumerate(Ls)
        @plansor temp[-1 -2 -3 -4; -5] := L[-2 -3; -4] * passer[-1; -5]
        Ls[i] = simplefuse(temp)
    end

    #step 2 : embed all Ls/Bs/Rs in the same space
    superspaces = map(zip(Ls, Rs)) do (L, R)
        return supremum(space(L, 1), space(R, 1))
    end
    push!(superspaces, supremum(_lastspace(Ls[end])', _lastspace(Rs[end])'))

    for i in 1:(length(v) + 1)
        Lf = isometry(
            storagetype(Ls[i <= length(v) ? i : i - 1]), superspaces[i],
            i <= length(v) ? _firstspace(Ls[i]) : _lastspace(Ls[i - 1])'
        )
        Rf = isometry(
            storagetype(Rs[i <= length(v) ? i : i - 1]), superspaces[i],
            i <= length(v) ? _firstspace(Rs[i]) : _lastspace(Rs[i - 1])'
        )

        if i <= length(v)
            @plansor Ls[i][-1 -2; -3] := Lf[-1; 1] * Ls[i][1 -2; -3]
            @plansor Rs[i][-1 -2; -3] := Rf[-1; 1] * Rs[i][1 -2; -3]
            @plansor Bs[i][-1 -2; -3] := Lf[-1; 1] * Bs[i][1 -2; -3]
        end

        if i > 1
            @plansor Ls[i - 1][-1 -2; -3] := Ls[i - 1][-1 -2; 1] * conj(Lf[-3; 1])
            @plansor Rs[i - 1][-1 -2; -3] := Rs[i - 1][-1 -2; 1] * conj(Rf[-3; 1])
            @plansor Bs[i - 1][-1 -2; -3] := Bs[i - 1][-1 -2; 1] * conj(Rf[-3; 1])
        end
    end

    #step 3 : fuse the correct *_I with the correct tensor (and enforce boundary conditions)
    function doboundary(temp1, pos)
        if pos == 1
            @plansor temp2[-1 -2 -3 -4; -5] := temp1[1 -2 -3 -4; -5] * conj(upper[1; -1])
        elseif pos == length(v)
            @plansor temp2[-1 -2 -3 -4; -5] := temp1[-1 -2 -3 -4; 1] * lower[1; -5]
        else
            temp2 = temp1
        end

        return temp2
    end

    for i in 1:length(v)
        @plansor temp[-1 -2 -3 -4; -5] := Ls[i][-2 -3; -4] * upper_I[-1; -5]
        temp = doboundary(temp, i)
        Ls[i] = simplefuse(temp) * (i < length(v))

        @plansor temp[-1 -2 -3 -4; -5] := Rs[i][-2 -3; -4] * lower_I[-1; -5]
        temp = doboundary(temp, i)
        Rs[i] = simplefuse(temp) * (i > 1)

        @plansor temp[-1 -2 -3 -4; -5] := Bs[i][-2 -3; -4] * uplow_I[-1; -5]
        temp = doboundary(temp, i)
        Bs[i] = simplefuse(temp)
    end

    return FiniteMPS(Ls + Rs + Bs; normalize = false)
end

Base.@constprop :aggressive function Base.getproperty(exci::MultilineQP, s::Symbol)
    if s == :momentum
        return first(exci.data).momentum
    elseif s == :left_gs
        Multiline(map(x -> x.left_gs, exci.data))
    elseif s == :right_gs
        Multiline(map(x -> x.right_gs, exci.data))
    elseif s == :trivial
        return reduce(&, map(x -> x.trivial, exci.data); init = true)
    else
        return getfield(exci, s)
    end
end

# These should really all be the same, so it might make sense to take the first instead
istrivial(exci::MultilineQP) = all(istrivial, exci.data)
istopological(exci::MultilineQP) = all(istopological, exci.data)

# VectorInterface
# ---------------

VectorInterface.scalartype(T::Type{<:QP}) = scalartype(eltype(T))

function VectorInterface.zerovector(ϕ::QP, ::Type{S}) where {S <: Number}
    ϕ = similar(ϕ, S)
    return zerovector!(ϕ)
end

function VectorInterface.zerovector!(ϕ::QP)
    for x in ϕ.Xs
        zerovector!(x)
    end
    return ϕ
end

# TODO: zerovector!!?

function VectorInterface.scale(ϕ::QP, α::Number)
    return scale!(zerovector(ϕ, VectorInterface.promote_scale(ϕ, α)), ϕ, α)
end

function VectorInterface.scale!(ϕ::QP, α::Number)
    for x in ϕ.Xs
        scale!(x, α)
    end
    return ϕ
end

VectorInterface.scale!!(ϕ::QP, α::Number) = scale!(ϕ, α)

function VectorInterface.scale!(ϕ₁::QP, ϕ₂::QP, α::Number)
    for (x, y) in zip(ϕ₁.Xs, ϕ₂.Xs)
        scale!(x, y, α)
    end
    return ϕ₁
end

VectorInterface.scale!!(ϕ₁::QP, ϕ₂::QP, α::Number) = scale!(ϕ₁, ϕ₂, α)

# add

function VectorInterface.add(ϕ₁::QP, ϕ₂::QP, α::Number, β::Number)
    # TODO: this might be more efficient by calling `add` on Xs directly
    ϕ = zerovector(ϕ₁, VectorInterface.promote_add(ϕ₁, ϕ₂, α, β))
    return add!(scale!(ϕ, ϕ₁, β), ϕ₂, α)
end

function VectorInterface.add!(ϕ₁::QP, ϕ₂::QP, α::Number, β::Number)
    for (x, y) in zip(ϕ₁.Xs, ϕ₂.Xs)
        add!(x, y, α, β)
    end
    return ϕ₁
end

VectorInterface.add!!(ϕ₁::QP, ϕ₂::QP, α::Number, β::Number) = add!(ϕ₁, ϕ₂, α, β)

# inner

function VectorInterface.inner(ϕ₁::QP, ϕ₂::QP)
    return inner(ϕ₁.Xs, ϕ₂.Xs)
end
