# Two-pass bond expansion of an `InfiniteMPS`
# -------------------------------------------
# Shared by the expansion algorithms that propose new directions site by site while sweeping
# over the unit cell: a left-to-right pass enlarges the `AL` tensors, the state is regauged, and
# a right-to-left pass enlarges the `AR` tensors. The algorithms only differ in
#   * how new directions are proposed (`propose_left(i, envs, work)`, `propose_right(i, envs,
#     work)`, which return an isometry to append to `AL[i]` (`catdomain`) or `AR[i]`
#     (`catcodomain`), or `nothing`), and
#   * which tensors besides the neighbouring `AL`/`AR` have to follow the enlarged bond, kept in
#     `work` (`nothing`, or a vector of tensors of the same spaces as the `AL`/`AR`).

function _init_sketched_C0(C_old::MPSBondTensor, V::ElementarySpace)
    C₀ = similar(C_old, V ← V)
    id!(C₀)
    scale!(C₀, eps(real(scalartype(C_old)))^(3 / 4))
    rel_new = TensorKit._blockview_releasable(C₀)
    rel_old = TensorKit._blockview_releasable(C_old)
    for c in intersect(blocksectors(C₀), blocksectors(C_old))
        b_new = TensorKit._blockview(C₀, c)
        try
            b_old = TensorKit._blockview(C_old, c)
            try
                m = min(size(b_new, 1), size(b_old, 1))
                n = min(size(b_new, 2), size(b_old, 2))
                b_new[1:m, 1:n] .= @view b_old[1:m, 1:n]
            finally
                rel_old && TensorKit._release_blockview!(b_old)
            end
        finally
            rel_new && TensorKit._release_blockview!(b_new)
        end
    end
    return normalize!(C₀)
end

function _regauge_from_sweep!(
        ψ::InfiniteMPS, A_src::PeriodicVector, order::Symbol, alg_gauge;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    makefullrank!(A_src)
    A = copy.(A_src)
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    old_AL = is_dev ? copy(parent(ψ.AL)) : nothing
    old_AR = is_dev ? copy(parent(ψ.AR)) : nothing
    old_AC = is_dev ? copy(parent(ψ.AC)) : nothing
    C₀ = nothing
    try
        ψ.AL .= similar.(A)
        ψ.AR .= similar.(A)
        ψ.AC .= similar.(A)
        C₀ = _init_sketched_C0(ψ.C[0], right_virtualspace(A[end]))
        gaugefix!(ψ, A, C₀; order = order, alg_gauge.tol, alg_gauge.maxiter, backend, allocator)
        mul!.(ψ.AC, ψ.AL, ψ.C)
        return ψ
    finally
        if is_dev
            protected = _collect_assigned_mps_tensors!(Any[], ψ)
            seen = IdDict{Any, Nothing}()
            _free_assigned_tensor_array!(parent(A), (protected,), seen)
            _free_assigned_tensor_array!(old_AL, (protected,), seen)
            _free_assigned_tensor_array!(old_AR, (protected,), seen)
            _free_assigned_tensor_array!(old_AC, (protected,), seen)
            isnothing(C₀) || _free_non_aliasing_gpu_tensor_dedup!(C₀, (protected,), seen)
        end
    end
end

# embed `src` in a tensor of space `V`, filling the new entries with noise of size `noisefactor`
function _pad_with_noise(src, V, noisefactor::Real)
    dst = similar(src, V)
    scale!(randn!(dst), noisefactor)
    return TensorKit.absorb!(dst, src)
end

# after `AL[i]` was enlarged: `AL[i + 1]` (and the work tensors) have to follow its new right bond
function _pad_left!(ψ::InfiniteMPS, work, i::Int, noisefactor::Real)
    AL_next = ψ.AL[i + 1]
    V = right_virtualspace(ψ.AL[i]) ⊗ physicalspace(AL_next) ← right_virtualspace(AL_next)
    ψ.AL[i + 1] = _pad_with_noise(AL_next, V, noisefactor)
    _is_device_tensor(AL_next) && _free_gpu_if_unaliased!(AL_next, ψ.AL, ψ.AR, ψ.AC, ψ.C, work)
    if !isnothing(work)
        old_wi = work[i]
        work[i] = _pad_with_noise(old_wi, space(ψ.AL[i]), noisefactor)
        old_wip1 = work[i + 1]
        work[i + 1] = _pad_with_noise(old_wip1, V, noisefactor)
        _free_temps_gpu!((old_wip1, old_wi), (work[i], work[i + 1]))
    end
    return ψ
end

# after `AR[i]` was enlarged: `AR[i - 1]` (and the work tensors) have to follow its new left bond
function _pad_right!(ψ::InfiniteMPS, work, i::Int, noisefactor::Real)
    AR_prev = ψ.AR[i - 1]
    V = left_virtualspace(AR_prev) ⊗ physicalspace(AR_prev) ← left_virtualspace(ψ.AR[i])
    ψ.AR[i - 1] = _pad_with_noise(AR_prev, V, noisefactor)
    _is_device_tensor(AR_prev) && _free_gpu_if_unaliased!(AR_prev, ψ.AL, ψ.AR, ψ.AC, ψ.C, work)
    if !isnothing(work)
        old_wi = work[i]
        work[i] = _pad_with_noise(old_wi, space(ψ.AR[i]), noisefactor)
        old_wim1 = work[i - 1]
        work[i - 1] = _pad_with_noise(old_wim1, V, noisefactor)
        _free_temps_gpu!((old_wim1, old_wi), (work[i], work[i - 1]))
    end
    return ψ
end

function _expand_left!(ψ, i, Q, work, noisefactor)
    (isnothing(Q) || dim(domain(Q)) == 0) && return ψ
    old_AL = ψ.AL[i]
    ψ.AL[i] = catdomain(old_AL, Q)
    _is_device_tensor(old_AL) && _free_gpu_if_unaliased!(old_AL, ψ.AL, ψ.AR, ψ.AC, ψ.C, work)
    return _pad_left!(ψ, work, i, noisefactor)
end
function _expand_right!(ψ, i, Q, work, noisefactor)
    (isnothing(Q) || dim(codomain(Q)) == 0) && return ψ
    old_AR = ψ.AR[i]
    ar_tail = _transpose_tail(old_AR)
    ar_cat = catcodomain(ar_tail, Q)
    new_AR = _transpose_front(ar_cat)
    ψ.AR[i] = new_AR
    if _is_device_tensor(old_AR)
        _free_temps_gpu!((ar_cat, ar_tail), (new_AR, old_AR))
        _free_gpu_if_unaliased!(old_AR, ψ.AL, ψ.AR, ψ.AC, ψ.C, work)
    end
    return _pad_right!(ψ, work, i, noisefactor)
end

"""
    _two_pass_expand!(ψ, H, envs, propose_left, propose_right; make_work, kwargs...) -> ψ, envs

Expand the bonds of `ψ` in place with a left-to-right and a right-to-left pass. The environments
`envs` are updated along the sweeps, so they should be a copy of those of the caller; the
returned environments are rebuilt after the last regauging, in the storage of `envs`.

`propose_left(i, envs, work)` and `propose_right(i, envs, work)` return the directions to add at
site `i`; `make_work(ψ)` is called at the start of each pass (on the state of that moment) and
returns the `work` tensors that have to be enlarged along with the state (or `nothing`).

With `wrap`, the environment at the unit cell boundary is updated as well (if the unit cell has
more than one site: for a single site that environment is the one just expanded from), and with
`wrap_sweeps` the sweep continues around the unit cell until all tensors have full rank.
"""
function _free_work_buffers!(work, ψ)
    (isnothing(work) || !_is_device_storage(TensorKit.storagetype(ψ))) && return nothing
    protected = _collect_assigned_mps_tensors!(Any[], ψ)
    seen = IdDict{Any, Nothing}()
    arr = work isa PeriodicArray ? parent(work) : work
    _free_assigned_tensor_array!(arr, (protected,), seen)
    return nothing
end

function _two_pass_expand!(
        ψ::InfiniteMPS, H, envs, propose_left, propose_right;
        make_work = Returns(nothing), noisefactor::Real, alg_gauge, wrap::Bool,
        wrap_sweeps::Bool = wrap, backend, allocator,
        envs_policy::Symbol = :reuse_inplace, invalidate_on_none::Bool = true
    )
    _validate_envs_policy(envs_policy)
    L = length(ψ)
    envs_mutated = false
    try
        # left-to-right pass
        work = make_work(ψ)
        try
            for i in 1:L
                Q = propose_left(i, envs, work)
                with_temp_tensors(Q) do
                    _expand_left!(ψ, i, Q, work, noisefactor)
                end
                if i < L || (wrap && L > 1)
                    envs_mutated = true
                    transfer_leftenv!(envs, ψ, H, ψ, i + 1; backend, allocator)
                end
            end
            if wrap_sweeps
                for i in 1:(L - 1)
                    if !isfullrank(ψ.AL[i]; side = :left)
                        Q = propose_left(i, envs, work)
                        with_temp_tensors(Q) do
                            _expand_left!(ψ, i, Q, work, noisefactor)
                        end
                    end
                    envs_mutated = true
                    transfer_leftenv!(envs, ψ, H, ψ, i + 1; backend, allocator)
                end
            end
        finally
            _free_work_buffers!(work, ψ)
        end
        _regauge_from_sweep!(ψ, ψ.AL, :LR, alg_gauge; backend, allocator)
        envs_mutated = true
        _release_changebonds_envs!(envs)
        envs = recalculate!(envs, ψ, H, ψ, DefaultAlgorithm(); backend)

        # right-to-left pass
        work = make_work(ψ)
        try
            for i in reverse(1:L)
                Q = propose_right(i, envs, work)
                with_temp_tensors(Q) do
                    _expand_right!(ψ, i, Q, work, noisefactor)
                end
                if i > 1 || (wrap && L > 1)
                    envs_mutated = true
                    transfer_rightenv!(envs, ψ, H, ψ, i - 1; backend, allocator)
                end
            end
            if wrap_sweeps
                for i in reverse(2:L)
                    if !isfullrank(ψ.AR[i]; side = :right)
                        Q = propose_right(i, envs, work)
                        with_temp_tensors(Q) do
                            _expand_right!(ψ, i, Q, work, noisefactor)
                        end
                    end
                    envs_mutated = true
                    transfer_rightenv!(envs, ψ, H, ψ, i - 1; backend, allocator)
                end
            end
        finally
            _free_work_buffers!(work, ψ)
        end
        _regauge_from_sweep!(ψ, ψ.AR, :RL, alg_gauge; backend, allocator)
        envs = _finish_changebonds_envs(ψ, H, envs, envs_policy; backend, invalidate_on_none)
        return ψ, envs
    catch
        envs_mutated && _release_changebonds_envs!(envs)
        rethrow()
    end
end
