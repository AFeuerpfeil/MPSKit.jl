"""
    fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T,
        Vs::AbstractVector{T}, [henvs = environments(state, H₀, state)];
        maxiter = Defaults.maxiter, tol = Defaults.tol
    ) where {T <: MPOHamiltonian}
    fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T, Vs::AbstractVector{T},
        alg::KrylovKit.LinearSolver, [henvs = environments(state, H₀, state)]
    ) where {T <: MPOHamiltonian}

Computes the fidelity susceptibility of a the ground state `state` of a base Hamiltonian
`H₀` with respect to a set of perturbing Hamiltonians `Vs`. Each of the perturbing
Hamiltonians can be interpreted as corresponding to a tuning parameter ``aᵢ`` in a 'total'
Hamiltonian ``H = H₀ + ∑ᵢ aᵢ Vᵢ``.

Returns a matrix containing the overlaps of the elementary excitations on top of `state`
corresponding to each of the perturbing Hamiltonians. The linear problems for these
excitations are solved with `alg`, by default `GMRES(; maxiter, tol)`.
"""
function fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T,
        Vs::AbstractVector{T}, henvs = environments(state, H₀, state; storage = MemoryStorage());
        maxiter = Defaults.maxiter, tol = Defaults.tol, backend = Defaults.backend()
    ) where {T <: MPOHamiltonian}
    return fidelity_susceptibility(state, H₀, Vs, GMRES(; maxiter, tol), henvs; backend)
end

@inline function _qp_may_alias(p, qp)::Bool
    isnothing(p) && return false
    p_u = _unwrap_krylov_leaf(p)
    p_u === qp && return true
    p_u isa QP && return _may_alias_conservative(p_u.Xs, qp.Xs)
    p_u isa Multiline && return _qp_may_alias(parent(p_u), qp)
    if p_u isa Tuple
        for x in p_u
            _qp_may_alias(x, qp) && return true
        end
        return false
    elseif p_u isa AbstractArray && !(eltype(p_u) <: Number)
        for i in eachindex(p_u)
            isassigned(p_u, i) && _qp_may_alias(@inbounds(p_u[i]), qp) && return true
        end
        return false
    end
    return _may_alias_conservative(p_u, qp.Xs)
end

@inline function _free_qp_if_unaliased!(qp, protected...)
    isnothing(qp) && return nothing
    for p in protected
        _qp_may_alias(p, qp) && return nothing
    end
    _free_temp_qp_xs!(qp)
    return nothing
end

@noinline function _fidelity_susceptibility_term(state, H₀, V, alg, henvs, venvs, x₀, backend)
    is_dev = _is_device_storage(storagetype(state))
    backend_eff = backend isa DefaultBackend ? _with_cached_cutensor(backend, state.AL[1]) : backend
    allocator = default_allocator(state, SerialScheduler())
    # project `V` onto the excitation ansatz
    b = similar(x₀)
    x = nothing
    try
        try
            for i in 1:length(state)
                cp = allocator_checkpoint!(allocator)
                try
                    proj = AC_projection(i, state, V, state, venvs; backend = backend_eff, allocator)
                    ins = nothing
                    try
                        ins = insertleftunit(proj, 3)
                        _qp_setindex!(b, ins, i, backend_eff, allocator)
                    finally
                        if is_dev
                            _free_gpu_if_unaliased!(ins, b.Xs, proj)
                            _free_gpu_if_unaliased!(proj, b.Xs)
                        end
                    end
                finally
                    allocator_reset!(allocator, cp)
                end
            end
        finally
            _release_allocator!(allocator)
            release_environments!(venvs)
        end

        E₀ = effective_excitation_renormalization_energy(H₀, b, henvs, henvs)
        H_eff = EffectiveExcitationHamiltonian(H₀, henvs, henvs, E₀)
        op_k, b_k = _wrap_krylov_problem(ϕ -> H_eff(ϕ; backend = backend_eff), b)
        x_k, convhist = try
            linsolve(op_k, b_k, b_k, alg)
        finally
            release!(H_eff)
        end
        x = _unwrap_krylov_vec(x_k)
        try
            convhist.converged == 0 && @warn "failed to converge: normres = $(convhist.normres)"
        finally
            if is_dev && !isnothing(convhist) && hasproperty(convhist, :residual)
                r = _unwrap_krylov_leaf(getproperty(convhist, :residual))
                r isa QP ? _free_qp_if_unaliased!(r, x, b) : _free_convhist_residual!(convhist, x, b)
            end
        end
        return x
    finally
        is_dev && _free_qp_if_unaliased!(b, x)
    end
end

@noinline function _fidelity_susceptibility_impl(state, H₀, Vs, alg, henvs, backend)
    # pre-allocate to improve inference timings
    E = TensorOperations.promote_contract(scalartype(state), scalartype(H₀))
    x₀_tmp = LeftGaugedQP(rand, state)
    x₀ = if scalartype(x₀_tmp) === E
        x₀_tmp
    else
        try
            similar(x₀_tmp, E)
        finally
            _free_temp_qp_xs!(x₀_tmp)
        end
    end
    tangent_vecs = similar(Vs, typeof(x₀))

    try
        for (k, V) in pairs(Vs)
            venvs = environments(state, V, state; storage = MemoryStorage())
            # `environments` may return a `Union` (e.g. `FiniteEnvironments{Nothing,...}`);
            # break inference in the current world age so `linsolve` only compiles on concrete
            # `venvs`.
            tangent_vecs[k] = try
                Base.inferencebarrier(_fidelity_susceptibility_term)(
                    state, H₀, V, alg, henvs, venvs, x₀, backend
                )
            finally
                release_environments!(venvs)
            end
        end

        isempty(tangent_vecs) && return Matrix{E}(undef, 0, 0)
        return [dot(a, b) for a in tangent_vecs, b in tangent_vecs]
    finally
        _free_temp_qp_xs!(x₀)
        for i in eachindex(tangent_vecs)
            isassigned(tangent_vecs, i) && _free_temp_qp_xs!(tangent_vecs[i])
        end
    end
end

function fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T, Vs::AbstractVector{T},
        alg::KrylovKit.LinearSolver,
        henvs = environments(state, H₀, state; storage = MemoryStorage());
        backend = Defaults.backend()
    ) where {T <: MPOHamiltonian}
    E = TensorOperations.promote_contract(scalartype(state), scalartype(H₀))
    # Isolate from callers that pass abstract/Union `henvs` (e.g. `find_groundstate` /
    # `environments` returning `FiniteEnvironments{A,...} where A`) or boxed `Core.Box`
    # captures inside `map` closures, avoiding Julia 1.13 `Compiler.append_edges!` O(N^2)
    # stalls when inferring `EffectiveExcitationHamiltonian` + `GMRES`. Uses
    # `Base.inferencebarrier` (matching `mpohamiltonian.jl`) to preserve world-age semantics.
    return Base.inferencebarrier(_fidelity_susceptibility_impl)(
        state, H₀, Vs, alg, henvs, backend
    )::Matrix{E}
end
