# -----------------------------------------------------------------------------
# Float64-accumulated host inner product helper (for Float32/ComplexF32 accuracy)
# -----------------------------------------------------------------------------

@fastmath function _hs_dot_f64(
        q::AbstractVector{S}, x::AbstractVector{S}, w::Nothing
    ) where {S <: Real}
    acc = 0.0
    @inbounds @simd for i in eachindex(q, x)
        acc += Float64(q[i]) * Float64(x[i])
    end
    return acc
end

@fastmath function _hs_dot_f64(
        q::AbstractVector{S}, x::AbstractVector{S}, w::Vector{Float64}
    ) where {S <: Real}
    acc = 0.0
    @inbounds @simd for i in eachindex(q, x, w)
        acc += w[i] * (Float64(q[i]) * Float64(x[i]))
    end
    return acc
end

@fastmath function _hs_dot_f64(
        q::AbstractVector{Complex{R}}, x::AbstractVector{Complex{R}}, w::Nothing
    ) where {R <: Real}
    acc_re = 0.0
    acc_im = 0.0
    @inbounds @simd for i in eachindex(q, x)
        qr = Float64(real(q[i]))
        qi = Float64(imag(q[i]))
        xr = Float64(real(x[i]))
        xi = Float64(imag(x[i]))
        acc_re += qr * xr + qi * xi
        acc_im += qr * xi - qi * xr
    end
    return ComplexF64(acc_re, acc_im)
end

@fastmath function _hs_dot_f64(
        q::AbstractVector{Complex{R}}, x::AbstractVector{Complex{R}}, w::Vector{Float64}
    ) where {R <: Real}
    acc_re = 0.0
    acc_im = 0.0
    @inbounds @simd for i in eachindex(q, x, w)
        wi = w[i]
        qr = Float64(real(q[i]))
        qi = Float64(imag(q[i]))
        xr = Float64(real(x[i]))
        xi = Float64(imag(x[i]))
        acc_re += wi * (qr * xr + qi * xi)
        acc_im += wi * (qr * xi - qi * xr)
    end
    return ComplexF64(acc_re, acc_im)
end

# -----------------------------------------------------------------------------
# E19: multi-threaded row-split host kernels for large (multi-GB) basis sweeps
# -----------------------------------------------------------------------------

# Minimum rows per task; below this, threading overhead dominates.
const _HS_THREAD_MIN_ROWS = 1 << 16
# Row-block size for the fused Givens sweep: keeps the touched rows of every column in L2.
const _HS_GIVENS_BLOCK_BYTES = 1 << 18
# Queue cap before an eager flush (bounds latency; GMRES chains are `krylovdim` long).
const _HS_MAX_PENDING_ROT = 64

# Task-local guard set while executing inside `_hs_foreach_rows` so nested host-basis calls
# never spawn a second layer of row tasks.
const _HS_IN_ROW_TASKS_KEY = :mpskit_hs_in_row_tasks

# Number of concurrently active host-basis kernel calls (both outer callers and serial
# fallbacks). Used to budget row tasks at `max(1, max_t ÷ max(1, active_outer))` so concurrent
# bases (e.g. parallel VUMPS workers inside `tforeach`) never cause ~nthreads² task blowup
# without requiring a nesting flag in `src/MPSKit.jl`.
const _HS_ACTIVE_ROW_SWEEPS = Threads.Atomic{Int}(0)

# Budgeted task count for a call given `active_outer` concurrent host-basis calls.
@inline function _hs_budget_tasks(max_t::Int, active_outer::Int)::Int
    return max(1, div(max_t, max(1, active_outer)))
end

@inline function _hs_in_row_tasks()::Bool
    tls = current_task().storage
    tls === nothing && return false
    return get(tls, _HS_IN_ROW_TASKS_KEY, false) === true
end

# Extract the task cap configured on an `OhMyThreads` scheduler, or `1` for `SerialScheduler`.
@inline function _hs_scheduler_max_tasks()::Int
    isassigned(MPSKit.Defaults.scheduler) || return Threads.nthreads()
    sched = MPSKit.Defaults.scheduler[]
    sched isa MPSKit.SerialScheduler && return 1
    nt = Threads.nthreads()
    if hasfield(typeof(sched), :ntasks)
        raw = getfield(sched, :ntasks)
        if raw isa Integer && raw > 0
            return min(nt, Int(raw))
        end
    end
    if hasfield(typeof(sched), :chunking_args)
        ca = getfield(sched, :chunking_args)
        raw = hasfield(typeof(ca), :n) ? getfield(ca, :n) : nothing
        if raw isa Integer && raw > 0
            return min(nt, Int(raw))
        end
    end
    return nt
end

# Number of row tasks for an `n`-row sweep (1 = run inline).
# Respects `Defaults.scheduler[]` (`SerialScheduler` -> 1; honors `ntasks` / `chunking_args.n`),
# prevents self-nesting via the task-local `_HS_IN_ROW_TASKS_KEY` marker, budgets tasks across
# concurrently active host-basis kernel calls as `max(1, max_t ÷ max(1, active_outer))` to avoid
# ~nthreads² oversubscription inside `tforeach` / parallel VUMPS (no flag needed in `src/`),
# and caps by data size (`_HS_THREAD_MIN_ROWS`) so tiny bases stay serial.
@inline function _hs_row_tasks(n::Int; active_outer::Int = _HS_ACTIVE_ROW_SWEEPS[])::Int
    n < 2 * _HS_THREAD_MIN_ROWS && return 1
    _hs_in_row_tasks() && return 1
    max_t = _hs_scheduler_max_tasks()
    max_t <= 1 && return 1
    budget = _hs_budget_tasks(max_t, active_outer)
    budget <= 1 && return 1
    return min(budget, max(1, div(n, _HS_THREAD_MIN_ROWS)))
end

# Threaded level-2 BLAS only when BLAS itself is single-threaded (e.g. `pin_blas_threads!`),
# matching `mpskit_gpu_qr.jl`; otherwise let multi-threaded BLAS handle it (no oversubscription).
@inline _hs_split_blas(n::Int)::Bool = _hs_row_tasks(n) > 1 && LinearAlgebra.BLAS.get_num_threads() == 1

# Run `f(t, lo, hi)` over `nt` contiguous row ranges of `1:n` (task `t`) on the Julia thread pool.
# Tracks `_HS_ACTIVE_ROW_SWEEPS` so concurrent bases share the thread budget as
# `max(1, max_t ÷ active_outer)`. Waits for ALL spawned tasks to finish before rethrowing the
# first failure, so no sibling task continues mutating `host_mat` or `transform_buf` after an
# exception unwinds the caller. Returns the actual number of tasks executed (`eff_nt`, which may
# be smaller than `nt` if another host-basis sweep started concurrently).
function _hs_foreach_rows(f::F, n::Int, nt::Int)::Int where {F}
    if nt <= 1 || _hs_in_row_tasks()
        f(1, 1, n)
        return 1
    end
    active = Threads.atomic_add!(_HS_ACTIVE_ROW_SWEEPS, 1) + 1
    try
        eff_nt = min(nt, _hs_budget_tasks(_hs_scheduler_max_tasks(), active))
        if eff_nt <= 1
            f(1, 1, n)
            return 1
        end
        tasks = Vector{Task}(undef, eff_nt)
        first_err = nothing
        spawned = 0
        try
            for t in 1:eff_nt
                lo = div((t - 1) * n, eff_nt) + 1
                hi = div(t * n, eff_nt)
                # Config-inheriting spawn so `with_config` overrides propagate into worker tasks,
                # and set `_HS_IN_ROW_TASKS_KEY` inside each worker to prevent self-nesting.
                tasks[t] = MPSKit.Defaults._spawn_with_config() do
                    task_local_storage(_HS_IN_ROW_TASKS_KEY, true) do
                        f(t, lo, hi)
                    end
                end
                spawned = t
            end
        catch err
            first_err = err
        end
        if first_err === nothing && spawned == eff_nt
            MPSKit._wait_all_rethrow_first(tasks)
        else
            MPSKit._wait_all_rethrow_first(view(tasks, 1:spawned); first_err)
        end
        return eff_nt
    finally
        Threads.atomic_sub!(_HS_ACTIVE_ROW_SWEEPS, 1)
    end
end

# Apply all queued rotations to rows `lo:hi`, one cache-sized row block at a time, so each
# block is read and written once per flush instead of once per rotation. Per element this
# performs exactly the `BLAS.rot!` update (`q1' = c q1 - conj(s) q2`, `q2' = s q1 + c q2`).
function _hs_apply_givens_rows!(
        hmat::Matrix{S}, rots::Vector{Tuple{Int, Int, S, S}}, lo::Int, hi::Int, blk::Int
    ) where {S}
    r0 = lo
    @inbounds while r0 <= hi
        r1 = min(r0 + blk - 1, hi)
        for (i1, i2, cS, s) in rots
            c = real(cS)
            cs = conj(s)
            @simd for r in r0:r1
                a = hmat[r, i1]
                bv = hmat[r, i2]
                hmat[r, i1] = c * a - cs * bv
                hmat[r, i2] = s * a + c * bv
            end
        end
        r0 = r1 + 1
    end
    return nothing
end

function _flush_hs_givens!(b::HostStagedBasis{T, S}) where {T, S}
    rots = b.pending_rot
    isempty(rots) && return nothing
    if b.released
        empty!(rots)
        return nothing
    end
    t0 = time_ns()
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    for (i1, i2, _, _) in rots
        _invalidate_hs_col_cache!(b, i1)
        _invalidate_hs_col_cache!(b, i2)
    end
    n = b.n
    if n > 0
        hmat = b.host_mat
        ncols = 0
        for (i1, i2, _, _) in rots
            ncols = max(ncols, i1, i2)
        end
        blk = max(256, div(_HS_GIVENS_BLOCK_BYTES, max(ncols, 1) * sizeof(S)))
        GC.@preserve b _hs_foreach_rows(
            (_, lo, hi) -> _hs_apply_givens_rows!(hmat, rots, lo, hi, blk), n, _hs_row_tasks(n)
        )
    end
    Threads.atomic_add!(_HS_GIVENS_ROTS, length(rots))
    Threads.atomic_add!(_HS_GIVENS_FLUSHES, 1)
    empty!(rots)
    Threads.atomic_add!(_HS_GIVENS_NS, time_ns() - t0)
    return nothing
end

# `y = α V' x + β y` (`V` is `n × k`, `k` small): row-split partial products reduced in a fixed
# task order when `_hs_split_blas(n)`, plain BLAS gemv otherwise. Note: the reduction order
# depends on the task count `nt` (so changing thread/scheduler count can shift results by
# ~eps); for a fixed task count `nt` and row split, results are bitwise reproducible.
function _hs_gemv_c!(
        y::AbstractVector{S}, V::AbstractMatrix{S}, x::AbstractVector{S}, α::S, β::S
    ) where {S}
    n, k = size(V)
    if !_hs_split_blas(n) || !(y isa StridedVector)
        mul!(y, V', x, α, β)
        return y
    end
    nt = _hs_row_tasks(n)
    P = Matrix{S}(undef, k, nt)
    actual_nt = _hs_foreach_rows(n, nt) do t, lo, hi
        mul!(view(P, :, t), view(V, lo:hi, :)', view(x, lo:hi))
    end
    @inbounds for j in 1:k
        acc = P[j, 1]
        for t in 2:actual_nt
            acc += P[j, t]
        end
        y[j] = iszero(β) ? α * acc : α * acc + β * y[j]
    end
    return y
end

# `y = α V x + β y` row-split across threads (rows are independent; bitwise identical per row
# to the serial gemv up to BLAS kernel blocking).
function _hs_gemv_n!(
        y::AbstractVector{S}, V::AbstractMatrix{S}, x::AbstractVector{S}, α::S, β::S
    ) where {S}
    n = size(V, 1)
    if !_hs_split_blas(n)
        mul!(y, V, x, α, β)
        return y
    end
    _hs_foreach_rows(n, _hs_row_tasks(n)) do _, lo, hi
        mul!(view(y, lo:hi), view(V, lo:hi, :), x, α, β)
    end
    return y
end

# -----------------------------------------------------------------------------
# Overridable KrylovKit bulk kernels on HostStagedBasis
# -----------------------------------------------------------------------------

function KrylovKit.project!!(
        y::AbstractVector, b::HostStagedBasis{T, S}, x,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    ) where {T, S}
    _check_hs_ctx!(b)
    nr = length(r)
    length(y) == nr || throw(DimensionMismatch("length(y) = $(length(y)) != length(r) = $nr"))
    nr == 0 && return y
    if x isa T && _hs_compatible(b.proto, x)
        _sync_hs_d2h!(b)
        _invalidate_hs_scratch!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(x), b.n, b.scratch_event)
        xh = view(b.scratch_vec.data, 1:b.n)
        w = b.weights
        GC.@preserve b begin
            if (S === Float64 || S === ComplexF64) && w === nothing &&
                    eltype(y) === S && !(S <: Real && (α isa Complex || β isa Complex))
                Vr = view(b.host_mat, :, r)
                t0 = time_ns()
                _hs_gemv_c!(y, Vr, xh, convert(S, α), iszero(β) ? zero(S) : convert(S, β))
                Threads.atomic_add!(_HS_ORTH_NS, time_ns() - t0)
            else
                # Float64 accumulation for Float32/ComplexF32 (and weighted SU(2) metrics).
                @inbounds for j in 1:nr
                    qj = view(b.host_mat, :, r[j])
                    s = _hs_dot_f64(qj, xh, w)
                    val = α * s
                    y[j] = iszero(β) ? convert(eltype(y), val) : convert(eltype(y), β * y[j] + val)
                end
            end
        end
        return y
    end
    @inbounds for j in 1:nr
        s = VectorInterface.inner(b[r[j]], x)
        y[j] = iszero(β) ? α * s : β * y[j] + α * s
    end
    return y
end

function KrylovKit.unproject!!(
        y, b::HostStagedBasis{T, S}, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    ) where {T, S}
    _check_hs_ctx!(b)
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    if nr == 0
        return iszero(β) ? VectorInterface.scale!!(y, false) :
            (β == 1 ? y : VectorInterface.scale!!(y, β))
    end
    if y isa T && _hs_compatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex))
        _sync_hs_d2h!(b)
        _invalidate_hs_scratch!(b)
        yh = view(b.scratch_vec.data, 1:b.n)
        if !iszero(β)
            _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.scratch_event)
        else
            _sync_hs_scratch!(b)
        end
        GC.@preserve b begin
            Vr = view(b.host_mat, :, r)
            t0 = time_ns()
            _hs_gemv_n!(yh, Vr, x, convert(S, α), iszero(β) ? zero(S) : convert(S, β))
            Threads.atomic_add!(_HS_ORTH_NS, time_ns() - t0)
        end
        _hs_h2d_async!(_hs_data(y), b.scratch_vec, 1, b.n, b.scratch_event)
        return y
    end
    if iszero(β)
        y = VectorInterface.scale!!(y, false)
    elseif β != 1
        y = VectorInterface.scale!!(y, β)
    end
    @inbounds for (i, ri) in enumerate(r)
        y = VectorInterface.add!!(y, b[ri], α * x[i])
    end
    return y
end

function KrylovKit.rank1update!(
        b::HostStagedBasis{T, S}, y, x::AbstractVector,
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    ) where {T, S}
    _check_hs_ctx!(b)
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    nr == 0 && return b
    if y isa T && _hs_compatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex))
        _sync_hs_d2h!(b)
        _sync_hs_reads!(b)
        _invalidate_hs_col_cache!(b)
        _invalidate_hs_scratch!(b)
        _hs_d2h_sync!(b.scratch_vec, 1, _hs_data(y), b.n, b.scratch_event)
        yh = view(b.scratch_vec.data, 1:b.n)
        GC.@preserve b begin
            Vr = view(b.host_mat, :, r)
            αS = convert(S, α)
            βS = iszero(β) ? zero(S) : convert(S, β)
            xa = Matrix{S}(undef, 1, nr)
            @inbounds for j in 1:nr
                xa[1, j] = conj(x[j])
            end
            nrow = b.n
            _hs_foreach_rows(nrow, _hs_split_blas(nrow) ? _hs_row_tasks(nrow) : 1) do _, lo, hi
                mul!(view(Vr, lo:hi, :), reshape(view(yh, lo:hi), :, 1), xa, αS, βS)
            end
        end
        return b
    end
    @inbounds for (i, ri) in enumerate(r)
        qi = b[ri]
        if β == 1
            b[ri] = VectorInterface.add!!(qi, y, α * conj(x[i]))
        elseif iszero(β)
            b[ri] = VectorInterface.scale!!(qi, y, α * conj(x[i]))
        else
            b[ri] = VectorInterface.add!!(qi, y, α * conj(x[i]), β)
        end
    end
    return b
end

# Row-blocked in-place basis transform: computes `V[:, 1:n] = V[:, 1:m] * U` using a bounded
# pageable scratch buffer (`<= _HS_TRANSFORM_SCRATCH_BYTES`), eliminating the second full
# pinned `(n, maxdim)` allocation.
function KrylovKit.basistransform!(b::HostStagedBasis{T, S}, U::AbstractMatrix) where {T, S}
    _check_hs_ctx!(b)
    m, n = size(U)
    m == b.k || throw(DimensionMismatch("size(U, 1) = $m != length(b) = $(b.k)"))
    n <= m || throw(DimensionMismatch("size(U, 2) = $n > size(U, 1) = $m"))
    (n == 0 || b.n == 0) && return b
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    _invalidate_hs_col_cache!(b)
    tb = _ensure_hs_transform_buf!(b)
    U_S = (U isa Matrix{S} || (eltype(U) === S && U isa StridedMatrix)) ? U : Matrix{S}(U)
    nrows = b.n
    hmat = b.host_mat
    t0 = time_ns()
    # E19: split rows across threads (each task owns a disjoint slice of `tb`) when BLAS is
    # single-threaded; each task needs room for at least one `1 × n` row block.
    nt = _hs_split_blas(nrows) ? min(_hs_row_tasks(nrows), max(1, div(length(tb), n))) : 1
    seg = div(length(tb), nt)
    GC.@preserve b tb begin
        tptr0 = pointer(tb)
        _hs_foreach_rows(nrows, nt) do t, lo, hi
            _hs_basistransform_rows!(hmat, nrows, m, n, U_S, tptr0 + (t - 1) * seg * sizeof(S), seg, lo, hi)
        end
    end
    Threads.atomic_add!(_HS_ORTH_NS, time_ns() - t0)
    # Leave b.k == m unchanged (KrylovKit B-2 contract).
    return b
end

# Rows `lo:hi` of the in-place transform `V[:, 1:n] = V[:, 1:m] * U` through the scratch slice
# `tptr[1:tlen]` (row-blocked; tasks own disjoint rows, so writes never overlap).
function _hs_basistransform_rows!(
        hmat::Matrix{S}, nrows::Int, m::Int, n::Int, U_S::AbstractMatrix{S},
        tptr::Ptr{S}, tlen::Int, lo::Int, hi::Int
    ) where {S}
    chunk_rows = clamp(div(tlen, n), 1, hi - lo + 1)
    r0 = lo
    while r0 <= hi
        r1 = min(r0 + chunk_rows - 1, hi)
        nr = r1 - r0 + 1
        Vblk = view(hmat, r0:r1, 1:m)
        Wblk = unsafe_wrap(Array, tptr, (nr, n); own = false)
        mul!(Wblk, Vblk, U_S)
        @inbounds for j in 1:n
            copyto!(hmat, (j - 1) * nrows + r0, Wblk, (j - 1) * nr + 1, nr)
        end
        r0 = r1 + 1
    end
    return nothing
end

# E19: Givens rotations are queued and applied lazily in one fused, cache-blocked,
# multi-threaded sweep (`_flush_hs_givens!`) on the next access to the basis. GMRES applies
# `krylovdim` rotations back to back on restart; fusing reads/writes each column once instead of
# twice per rotation, and threading lifts the single-threaded `BLAS.rot!` bandwidth ceiling.
function LinearAlgebra.rmul!(b::HostStagedBasis{T, S}, G::KrylovKit.Givens) where {T, S}
    _check_hs_ctx_noflush!(b)
    @boundscheck (1 <= G.i1 <= b.k && 1 <= G.i2 <= b.k) || throw(BoundsError(b, (G.i1, G.i2)))
    c = G.c
    s = G.s
    if S <: LinearAlgebra.BLAS.BlasFloat && G.i1 != G.i2 &&
            (c isa Real || iszero(imag(c))) &&
            (S <: Complex || (s isa Real || iszero(imag(s))))
        # KrylovKit's Givens convention: q1' = c * q1 - conj(s) * q2,  q2' = s * q1 + c * q2.
        _invalidate_hs_col_cache!(b, G.i1)
        _invalidate_hs_col_cache!(b, G.i2)
        push!(b.pending_rot, (G.i1, G.i2, convert(S, real(c)), convert(S, s)))
        length(b.pending_rot) >= _HS_MAX_PENDING_ROT && _flush_hs_givens!(b)
        return b
    end
    isempty(b.pending_rot) || _flush_hs_givens!(b)
    _sync_hs_d2h!(b)
    _sync_hs_reads!(b)
    _invalidate_hs_col_cache!(b, G.i1)
    _invalidate_hs_col_cache!(b, G.i2)
    GC.@preserve b begin
        q1 = view(b.host_mat, :, G.i1)
        q2 = view(b.host_mat, :, G.i2)
        begin
            cs = conj(s)
            @inbounds @simd for i in 1:b.n
                a = q1[i]
                bv = q2[i]
                q1[i] = c * a - cs * bv
                q2[i] = s * a + c * bv
            end
        end
    end
    return b
end

@inline function _hs_norm_f64(vh::AbstractVector{S}, w::Union{Nothing, Vector{Float64}})::Float64 where {S}
    return sqrt(max(0.0, real(_hs_dot_f64(vh, vh, w))))
end

# Queue async H2D of orthogonalized `scratch_vec` -> `src_dev` on `CUDA.stream()` WITHOUT
# stalling the host immediately; records `scratch_event` (waited on lazily before any
# subsequent write to `scratch_vec` or release) and records `(src_dev, ptr)` so a following
# `pushscaled!!(b, v, 1/β)` commits directly on host + scales on device (2v total PCIe/step).
@inline function _finish_hs_orth!(b::HostStagedBasis, src_dev::CuVector)
    _hs_h2d_async!(src_dev, b.scratch_vec, 1, b.n, b.scratch_event)
    b.scratch_valid_src = src_dev
    b.scratch_valid_ptr = UInt(pointer(src_dev))
    return nothing
end

# Accumulate host pass-1 + pass-2 coefficients into a possibly-GPU / non-Strided `x` without
# scalar indexing or GPU/CPU mixed broadcast errors.
function _hs_write_cgs2_coeffs!(x::AbstractVector, s1::AbstractVector{S}, s2::AbstractVector{S}) where {S}
    k = length(s1)
    if x isa CuArray
        acc = Vector{S}(undef, k)
        @inbounds for j in 1:k
            acc[j] = s1[j] + s2[j]
        end
        copyto!(x, acc)
    else
        @inbounds for j in 1:k
            x[j] = convert(eltype(x), s1[j] + s2[j])
        end
    end
    return x
end

function _hs_accum_coeffs!(x::AbstractVector, s::AbstractVector)
    if x isa CuArray
        acc = Vector{eltype(x)}(undef, length(s))
        copyto!(acc, x)
        @inbounds for j in eachindex(acc, s)
            acc[j] += convert(eltype(x), s[j])
        end
        copyto!(x, acc)
    else
        @inbounds for j in eachindex(x, s)
            x[j] += s[j]
        end
    end
    return x
end

# Host-side MGS orthogonalization: BLAS `dotc`/`axpy!` for Float64/ComplexF64 Euclidean metrics,
# Float64-accumulated loop for Float32/ComplexF32 and weighted SU(2) metrics.
function _hs_mgs_pass!(
        vh::AbstractVector{S}, b::HostStagedBasis{T, S}, x::AbstractVector, accumulate::Bool
    ) where {T, S}
    k = b.k
    k == 0 && return x
    w = b.weights
    GC.@preserve b begin
        if (S === Float64 || S === ComplexF64) && w === nothing
            @inbounds for j in 1:k
                qj = view(b.host_mat, :, j)
                s = dot(qj, vh) # dispatches to BLAS.dotc / BLAS.dot
                LinearAlgebra.BLAS.axpy!(-s, qj, vh)
                x[j] = accumulate ? convert(eltype(x), x[j] + s) : convert(eltype(x), s)
            end
        else
            @inbounds for j in 1:k
                qj = view(b.host_mat, :, j)
                s_f64 = _hs_dot_f64(qj, vh, w)
                s = convert(S, s_f64)
                neg_s = -s
                @simd for i in 1:b.n
                    vh[i] += neg_s * qj[i]
                end
                x[j] = accumulate ? convert(eltype(x), x[j] + s_f64) : convert(eltype(x), s_f64)
            end
        end
    end
    return x
end

# Ensure reusable device chunk buffer exists for `orth = :device` (default size: `2v`).
function _ensure_hs_dev_chunk!(b::HostStagedBasis{T, S}) where {T, S}
    if b.dev_chunk_buf === nothing
        vbytes = max(b.n * sizeof(S), 1)
        cbytes = b.chunk_bytes > 0 ? b.chunk_bytes : 2 * vbytes
        cols = max(1, div(cbytes, vbytes))
        cols = min(cols, max(b.maxdim, 1))
        b.dev_chunk_buf = CUDA.CuVector{S}(undef, max(b.n * cols, 1))
        b.dev_chunk_cols = cols
    end
    return b.dev_chunk_buf::CuVector{S}, b.dev_chunk_cols
end

# Device-chunked CGS pass (`orth = :device`): streams `V[:, c0:c1]` H2D into the reusable GPU
# chunk buffer (`chunk_bytes`, default `2v`) and runs cuBLAS gemv on device. Rarely faster than
# `orth = :host` unless PCIe >= host DRAM-mmap bandwidth.
function _hs_cgs_pass_device!(
        src_dev::CuVector{S}, b::HostStagedBasis{T, S}, s::AbstractVector{S}
    ) where {T, S}
    k = b.k
    k == 0 && return s
    cbuf, ccols = _ensure_hs_dev_chunk!(b)
    n = b.n
    s_dev = CUDA.CuVector{S}(undef, ccols)
    try
        c0 = 1
        while c0 <= k
            c1 = min(c0 + ccols - 1, k)
            nc = c1 - c0 + 1
            GC.@preserve b begin
                copyto!(cbuf, 1, b.host_mat, (c0 - 1) * n + 1, n * nc)
            end
            _HS_TRACE_BYTES[] && Threads.atomic_add!(_HS_H2D_BYTES, n * nc * sizeof(S))
            Vc = unsafe_wrap(CuArray, pointer(cbuf), (n, nc))
            sc = view(s_dev, 1:nc)
            mul!(sc, Vc', src_dev)
            mul!(src_dev, Vc, sc, -one(S), one(S))
            if s isa Array{S}
                copyto!(s, c0, s_dev, 1, nc)
            elseif s isa SubArray{S, 1, Vector{S}, Tuple{UnitRange{Int}}, true}
                copyto!(parent(s), first(parentindices(s)[1]) + c0 - 1, s_dev, 1, nc)
            else
                copyto!(s, c0, Array(sc), 1, nc)
            end
            c0 = c1 + 1
        end
    finally
        CUDA.unsafe_free!(s_dev)
    end
    return s
end

# Host-side CGS orthogonalization: multi-threaded BLAS-2 `gemv` for Float64/ComplexF64 Euclidean
# metrics; Float64-accumulated projections + BLAS-2 `gemv` update (or scalar fallback) otherwise.
function _hs_cgs_pass!(
        vh::AbstractVector{S}, b::HostStagedBasis{T, S}, s::AbstractVector
    ) where {T, S}
    k = b.k
    k == 0 && return s
    w = b.weights
    t0 = time_ns()
    GC.@preserve b begin
        Vr = view(b.host_mat, :, 1:k)
        if (S === Float64 || S === ComplexF64) && w === nothing &&
                eltype(s) === S && s isa StridedVector{S}
            _hs_gemv_c!(s, Vr, vh, one(S), zero(S))
            _hs_gemv_n!(vh, Vr, s, -one(S), one(S))
        else
            @inbounds for j in 1:k
                qj = view(b.host_mat, :, j)
                s[j] = convert(eltype(s), _hs_dot_f64(qj, vh, w))
            end
            if eltype(s) === S && s isa StridedVector{S} && S <: LinearAlgebra.BLAS.BlasFloat
                _hs_gemv_n!(vh, Vr, s, -one(S), one(S))
            else
                @inbounds for j in 1:k
                    qj = view(b.host_mat, :, j)
                    neg_s = -convert(S, s[j])
                    @simd for i in 1:b.n
                        vh[i] += neg_s * qj[i]
                    end
                end
            end
        end
    end
    Threads.atomic_add!(_HS_ORTH_NS, time_ns() - t0)
    return s
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ClassicalGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
        else
            s = view(b.hbuf, 1:k)
            _hs_cgs_pass!(vh, b, s)
            copyto!(x, s)
        end
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    s = similar(x)
    s = KrylovKit.project!!(s, b, v)
    v = KrylovKit.unproject!!(v, b, s, -one(S), one(S))
    copyto!(x, s)
    return (v, x)
end

function KrylovKit.reorthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ClassicalGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        s = view(b.hbuf, 1:k)
        _hs_cgs_pass!(vh, b, s)
        _hs_accum_coeffs!(x, s)
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    s = similar(x)
    s = KrylovKit.project!!(s, b, v)
    v = KrylovKit.unproject!!(v, b, s, -one(S), one(S))
    x .+= s
    return (v, x)
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ClassicalGramSchmidt2
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        if b.disk && b.orth === :device && b.weights === nothing && (S === Float64 || S === ComplexF64)
            s = view(b.hbuf, 1:k)
            s1 = Vector{S}(undef, k)
            _hs_cgs_pass_device!(src_dev, b, s)
            copyto!(s1, s)
            _hs_cgs_pass_device!(src_dev, b, s)
            _hs_write_cgs2_coeffs!(x, s1, s)
            # Populate `scratch_vec` so `pushscaled!` commits directly on host without an extra D2H.
            _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
            b.scratch_valid_src = src_dev
            b.scratch_valid_ptr = UInt(pointer(src_dev))
            return (v, x)
        end
        # Fuse both BLAS-2 CGS passes into a single D2H + H2D round-trip.
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        s = view(b.hbuf, 1:k)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
            _hs_cgs_pass!(vh, b, s)
            @inbounds for j in 1:k
                x[j] += s[j]
            end
        else
            _hs_cgs_pass!(vh, b, s)
            s1 = Vector{S}(s)
            _hs_cgs_pass!(vh, b, s)
            _hs_write_cgs2_coeffs!(x, s1, s)
        end
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
    return KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, alg::KrylovKit.ClassicalGramSchmidtIR
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        # Fuse iterative reorthogonalization into a single D2H + H2D round-trip.
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        w = b.weights
        s = view(b.hbuf, 1:k)
        nold = _hs_norm_f64(vh, w)
        if x isa StridedVector{S} && !(x isa CuArray)
            _hs_cgs_pass!(vh, b, x)
        else
            _hs_cgs_pass!(vh, b, s)
            copyto!(x, s)
        end
        nnew = _hs_norm_f64(vh, w)
        tol = eps(one(real(S)))
        while tol < nnew < alg.η * nold
            nold = nnew
            _hs_cgs_pass!(vh, b, s)
            _hs_accum_coeffs!(x, s)
            nnew = _hs_norm_f64(vh, w)
        end
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    nold = norm(v)
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ClassicalGramSchmidt())
        nnew = norm(v)
    end
    return (v, x)
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, false)
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    for (i, q) in enumerate(b)
        s = VectorInterface.inner(q, v)
        v = VectorInterface.add!!(v, q, -s)
        x[i] = s
    end
    return (v, x)
end

function KrylovKit.reorthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        _hs_mgs_pass!(vh, b, x, true)
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    for (i, q) in enumerate(b)
        s = VectorInterface.inner(q, v)
        v = VectorInterface.add!!(v, q, -s)
        x[i] += s
    end
    return (v, x)
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, ::KrylovKit.ModifiedGramSchmidt2
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        if b.disk && b.orth === :device && b.weights === nothing && (S === Float64 || S === ComplexF64)
            s = view(b.hbuf, 1:k)
            s1 = Vector{S}(undef, k)
            _hs_cgs_pass_device!(src_dev, b, s)
            copyto!(s1, s)
            _hs_cgs_pass_device!(src_dev, b, s)
            _hs_write_cgs2_coeffs!(x, s1, s)
            _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
            b.scratch_valid_src = src_dev
            b.scratch_valid_ptr = UInt(pointer(src_dev))
            return (v, x)
        end
        # Fuse both passes into a single D2H + H2D round-trip.
        # For unweighted Float64/ComplexF64 BLAS types, always use multi-threaded BLAS-2 gemv CGS2
        # (including when `x isa CuArray` or non-StridedVector, mirroring the CGS2 path) — 2.5x
        # less host memory traffic than two sequential MGS passes; orthogonality-equivalent at
        # O(eps), not bit-identical to KrylovKit MGS2. HostStagedBasis is opt-in so CPU default
        # paths are unaffected. Otherwise retain Float64-accumulated MGS2.
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        if (S === Float64 || S === ComplexF64) && b.weights === nothing
            s = view(b.hbuf, 1:k)
            if x isa StridedVector{S} && !(x isa CuArray)
                _hs_cgs_pass!(vh, b, x)
                _hs_cgs_pass!(vh, b, s)
                @inbounds for j in 1:k
                    x[j] += s[j]
                end
            else
                _hs_cgs_pass!(vh, b, s)
                s1 = Vector{S}(s)
                _hs_cgs_pass!(vh, b, s)
                _hs_write_cgs2_coeffs!(x, s1, s)
            end
        else
            Threads.atomic_add!(_HS_MGS2_FALLBACK_COUNT, 1)
            _hs_mgs_pass!(vh, b, x, false)
            _hs_mgs_pass!(vh, b, x, true)
        end
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
    return KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
end

function KrylovKit.orthogonalize!!(
        v::T, b::HostStagedBasis{T, S}, x::AbstractVector, alg::KrylovKit.ModifiedGramSchmidtIR
    ) where {T, S}
    _check_hs_ctx!(b)
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    if _hs_compatible(b.proto, v)
        # Fuse iterative reorthogonalization into a single D2H + H2D round-trip.
        _sync_hs_d2h!(b)
        src_dev = _hs_data(v)
        _hs_d2h_sync!(b.scratch_vec, 1, src_dev, b.n, b.scratch_event)
        vh = view(b.scratch_vec.data, 1:b.n)
        w = b.weights
        nold = _hs_norm_f64(vh, w)
        _hs_mgs_pass!(vh, b, x, false)
        nnew = _hs_norm_f64(vh, w)
        tol = eps(one(real(S)))
        while tol < nnew < alg.η * nold
            nold = nnew
            _hs_mgs_pass!(vh, b, x, true)
            nnew = _hs_norm_f64(vh, w)
        end
        _finish_hs_orth!(b, src_dev)
        return (v, x)
    end
    nold = norm(v)
    (v, x) = KrylovKit.orthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = KrylovKit.reorthogonalize!!(v, b, x, KrylovKit.ModifiedGramSchmidt())
        nnew = norm(v)
    end
    return (v, x)
end
