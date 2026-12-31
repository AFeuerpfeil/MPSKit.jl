function leading_boundary(
        ψ₀::InfiniteMultilineMPS, operator, alg::Union{IDMRG, IDMRG2},
        envs = environments(ψ₀, operator, ψ₀)
    )
    allocator = default_allocator(ψ₀, SerialScheduler())
    alg isa IDMRG2 && width(ψ₀) < 2 && throw(ArgumentError("unit cell should be >= 2"))
    ψ = copy(ψ₀)
    log = IterLog(alg)
    ϵ_truncs = alg isa IDMRG2 ?
        PeriodicMatrix(zeros(real(scalartype(ψ)), length(ψ), width(ψ))) : nothing
    state = IDMRGState(ψ, operator, envs, 0, 2 * alg.tol, ϵ_truncs, nothing, NoTimerOutput(), allocator)
    it = IterativeSolver(alg, state)

    try
        with_verbosity(; alg.verbosity) do
            @log_initialization loginit!(log, it.ϵ, _boundary_objective(alg, ψ, operator, envs))
            for (ψ, envs, ϵ) in Iterators.take(it, alg.maxiter)
                if ϵ <= alg.tol && it.iter >= alg.miniter
                    @log_convergence logfinish!(log, it.iter, ϵ, _boundary_objective(alg, ψ, operator, envs))
                    break
                elseif it.iter == alg.maxiter
                    @log_nonconvergence logcancel!(log, it.iter, ϵ, _boundary_objective(alg, ψ, operator, envs))
                else
                    @log_iteration logiter!(log, it.iter, ϵ, _boundary_objective(alg, ψ, operator, envs))
                end
            end
        end
    finally
        _release_allocator!(allocator)
    end

    (; iter, ϵ) = it.state
    alg_gauge = adapt_solver(alg.alg_gauge; iter, g_global = ϵ)
    ψ′ = MultilineMPS(map(identity, ψ.AR); alg_gauge.tol, alg_gauge.maxiter)

    recalculate!(envs, ψ′, operator, ψ′)
    info = AlgorithmInfo(;
        converged = ϵ <= alg.tol, bondresidual = ϵ,
        truncation_errors = isnothing(ϵ_truncs) ? nothing : parent(ϵ_truncs), numiter = iter,
    )
    return ψ′, envs, info
end

# only single-site IDMRG reports the leading eigenvalue in its log
# this bypasses issues with intermediate IDMRG2 states not being correct InfiniteMPS
_boundary_objective(::IDMRG, ψ, operator, envs) = leading_eigenvalue(ψ, operator, envs)
_boundary_objective(::IDMRG2, ψ, operator, envs) = nothing

function Base.iterate(it::IterativeSolver{<:Union{IDMRG, IDMRG2}}, state::IDMRGState{<:MultilineMPS})
    iter = state.iter + 1
    C_current = state.mps.C[:, 0]
    state = sweep!(it, state, Val(:right), iter)
    state = sweep!(it, state, Val(:left), iter)
    ϵ = bond_change(C_current, state.mps.C[:, 0])
    iter > 1 && _free_non_aliasing_gpu_tensor!(C_current, state.mps.C[:, 0])
    it.state = setproperties(state; iter, ϵ)
    return (it.state.mps, it.state.envs, it.state.ϵ), it.state
end

function sweep!(it::IterativeSolver{<:IDMRG}, state::IDMRGState{<:MultilineMPS}, ::Val{:right}, iter)
    alg, ψ, operator, envs, allocator = it.alg, state.mps, state.operator, state.envs, state.allocator
    alg_eigsolve = adapt_solver(alg.alg_eigsolve; iter, g_global = state.ϵ)
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    for col in 1:width(ψ)
        ac_in = ψ.AC[:, col]
        Hac = AC_hamiltonian(col, ψ, operator, ψ, envs; alg.prepare, alg.backend, allocator)
        ψ.AC[:, col] = with_prepared(Hac, envs, ac_in, is_dev) do h_eff
            _, ac_res, info = fixedpoint(h_eff, ac_in, :LM, alg_eigsolve, allocator)
            _free_convhist_residual!(info, ac_res, ac_in)
            ac_res
        end
        iter > 1 && _free_non_aliasing_gpu_tensor!(ac_in, ψ.AC[:, col], ψ.AL[:, col], ψ.AR[:, col])

        for row in 1:size(ψ, 1)
            ac = ψ.AC[row, col]
            copied = (col == width(ψ))
            copied && (ac = copy(ac)) # needed in next sweep
            ψ.AL[row, col], ψ.C[row, col] = left_orth!(ac)
            copied && _free_non_aliasing_gpu_tensor!(ac, ψ.AL[row, col], ψ.C[row, col], ψ.AC[row, col])
        end

        transfer_leftenv!(envs, ψ, operator, ψ, col + 1)
    end
    return state
end

function sweep!(it::IterativeSolver{<:IDMRG}, state::IDMRGState{<:MultilineMPS}, ::Val{:left}, iter)
    alg, ψ, operator, envs, allocator = it.alg, state.mps, state.operator, state.envs, state.allocator
    alg_eigsolve = adapt_solver(alg.alg_eigsolve; iter, g_global = state.ϵ)
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    for col in width(ψ):-1:1
        ac_in = ψ.AC[:, col]
        Hac = AC_hamiltonian(col, ψ, operator, ψ, envs; alg.prepare, alg.backend, allocator)
        ψ.AC[:, col] = with_prepared(Hac, envs, ac_in, is_dev) do h_eff
            _, ac_res, info = fixedpoint(h_eff, ac_in, :LM, alg_eigsolve, allocator)
            _free_convhist_residual!(info, ac_res, ac_in)
            ac_res
        end
        _free_non_aliasing_gpu_tensor!(ac_in, ψ.AC[:, col], ψ.AL[:, col], ψ.AR[:, col])

        for row in 1:size(ψ, 1)
            AC_tail = _transpose_tail(ψ.AC[row, col]; copy = true)
            ψ.C[row, col - 1], temp = right_orth!(AC_tail)
            ψ.AR[row, col] = _transpose_front(temp)
            _free_temps_gpu!((AC_tail, temp), (ψ.AR[row, col], ψ.C[row, col - 1], ψ.AC[row, col]))
        end

        transfer_rightenv!(envs, ψ, operator, ψ, col - 1)
    end
    normalize!(envs, ψ, operator, ψ)
    return state
end

function sweep!(it::IterativeSolver{<:IDMRG2}, state::IDMRGState{<:MultilineMPS}, ::Val{:right}, iter)
    alg, ψ, operator, envs, allocator = it.alg, state.mps, state.operator, state.envs, state.allocator
    alg_eigsolve = adapt_solver(alg.alg_eigsolve; iter, g_global = state.ϵ)
    ϵ_truncs = state.truncation_errors
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    for site in 1:(width(ψ) - 1)
        ac2 = AC2(ψ, site; kind = :ACAR)
        h = AC2_hamiltonian(site, ψ, operator, ψ, envs; alg.prepare, alg.backend, allocator)
        ac2′ = with_prepared(h, envs, ac2, is_dev) do h_eff
            _, res, info = fixedpoint(h_eff, ac2, :LM, alg_eigsolve, allocator)
            _free_convhist_residual!(info, res, ac2)
            res
        end
        _free_non_aliasing_gpu_tensor!(ac2, ac2′)

        for row in 1:size(ψ, 1)
            al, c, ar, ϵ_truncs[row + 1, site] = svd_trunc!(ac2′[row]; trunc = alg.trunc, alg = alg.alg_svd)
            _free_non_aliasing_gpu_tensor!(ac2′[row], al, c, ar)
            normalize!(c)

            ψ.AL[row + 1, site] = al
            ψ.C[row + 1, site] = complex(c)
            ψ.AR[row + 1, site + 1] = _transpose_front(ar)
            car = c * ar
            ψ.AC[row + 1, site + 1] = _transpose_front(car)
            _free_temps_gpu!((ar, car, c), (ψ.AR[row + 1, site + 1], ψ.AC[row + 1, site + 1], ψ.C[row + 1, site]))
        end

        transfer_leftenv!(envs, ψ, operator, ψ, site + 1)
        transfer_rightenv!(envs, ψ, operator, ψ, site)
    end

    normalize!(envs, ψ, operator, ψ)

    # update the edge
    site = width(ψ)
    ψ.AL[:, end] .= ψ.AC[:, end] ./ ψ.C[:, end]
    ψ.AC[:, 1] .= _mul_tail.(ψ.AL[:, 1], ψ.C[:, 1])
    ac2 = AC2(ψ, site; kind = :ALAC)
    h = AC2_hamiltonian(site, ψ, operator, ψ, envs; alg.prepare, alg.backend, allocator)
    ac2′ = with_prepared(h, envs, ac2, is_dev) do h_eff
        _, res, info = fixedpoint(h_eff, ac2, :LM, alg_eigsolve, allocator)
        _free_convhist_residual!(info, res, ac2)
        res
    end
    _free_non_aliasing_gpu_tensor!(ac2, ac2′)

    for row in 1:size(ψ, 1)
        al, c, ar, ϵ_truncs[row + 1, site] = svd_trunc!(ac2′[row]; trunc = alg.trunc, alg = alg.alg_svd)
        _free_non_aliasing_gpu_tensor!(ac2′[row], al, c, ar)
        normalize!(c)

        ψ.AL[row + 1, site] = al
        ψ.C[row + 1, site] = complex(c)
        ψ.AR[row + 1, site + 1] = _transpose_front(ar)

        ψ.AC[row + 1, site] = _mul_tail(al, c)
        car = c * ar
        ψ.AC[row + 1, 1] = _transpose_front(car)
        ψ.AL[row + 1, 1] = ψ.AC[row + 1, 1] / ψ.C[row + 1, 1]
        _free_temps_gpu!((ar, car, c), (ψ.AR[row + 1, site + 1], ψ.AC[row + 1, 1], ψ.C[row + 1, site]))
    end

    transfer_leftenv!(envs, ψ, operator, ψ, 1)
    transfer_rightenv!(envs, ψ, operator, ψ, 0)
    return state
end

function sweep!(it::IterativeSolver{<:IDMRG2}, state::IDMRGState{<:MultilineMPS}, ::Val{:left}, iter)
    alg, ψ, operator, envs, allocator = it.alg, state.mps, state.operator, state.envs, state.allocator
    alg_eigsolve = adapt_solver(alg.alg_eigsolve; iter, g_global = state.ϵ)
    ϵ_truncs = state.truncation_errors
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    for site in reverse(1:(width(ψ) - 1))
        ac2 = AC2(ψ, site; kind = :ALAC)
        h = AC2_hamiltonian(site, ψ, operator, ψ, envs; alg.prepare, alg.backend, allocator)
        ac2′ = with_prepared(h, envs, ac2, is_dev) do h_eff
            _, res, info = fixedpoint(h_eff, ac2, :LM, alg_eigsolve, allocator)
            _free_convhist_residual!(info, res, ac2)
            res
        end
        _free_non_aliasing_gpu_tensor!(ac2, ac2′)

        for row in 1:size(ψ, 1)
            al, c, ar, ϵ_truncs[row + 1, site] = svd_trunc!(ac2′[row]; trunc = alg.trunc, alg = alg.alg_svd)
            _free_non_aliasing_gpu_tensor!(ac2′[row], al, c, ar)
            normalize!(c)

            ψ.AL[row + 1, site] = al
            ψ.C[row + 1, site] = complex(c)
            ψ.AR[row + 1, site + 1] = _transpose_front(ar)
            _free_temps_gpu!((ar, c), (ψ.AR[row + 1, site + 1], ψ.C[row + 1, site]))
        end

        transfer_leftenv!(envs, ψ, operator, ψ, site + 1)
        transfer_rightenv!(envs, ψ, operator, ψ, site)
    end

    normalize!(envs, ψ, operator, ψ)

    # update the edge
    ψ.AC[:, end] .= _mul_front.(ψ.C[:, end - 1], ψ.AR[:, end])
    ψ.AC[:, 1] .= _mul_tail.(ψ.AL[:, 1], ψ.C[:, 1])
    ψ.AR[:, 1] .= _transpose_front.(ψ.C[:, end] .\ _transpose_tail.(ψ.AC[:, 1]))
    ac2 = AC2(ψ, 0; kind = :ACAR)
    h = AC2_hamiltonian(0, ψ, operator, ψ, envs; alg.prepare, alg.backend, allocator)
    ac2′ = with_prepared(h, envs, ac2, is_dev) do h_eff
        _, res, info = fixedpoint(h_eff, ac2, :LM, alg_eigsolve, allocator)
        _free_convhist_residual!(info, res, ac2)
        res
    end
    _free_non_aliasing_gpu_tensor!(ac2, ac2′)

    for row in 1:size(ψ, 1)
        al, c, ar, ϵ_truncs[row + 1, end] = svd_trunc!(ac2′[row]; trunc = alg.trunc, alg = alg.alg_svd)
        _free_non_aliasing_gpu_tensor!(ac2′[row], al, c, ar)
        normalize!(c)

        ψ.AL[row + 1, end] = al
        ψ.C[row + 1, end] = complex(c)
        ψ.AR[row + 1, 1] = _transpose_front(ar)

        alc = al * c
        alc_tail = _transpose_tail(alc)
        arend_tail = ψ.C[row + 1, end - 1] \ alc_tail
        ψ.AR[row + 1, end] = _transpose_front(arend_tail)
        car = c * ar
        ψ.AC[row + 1, 1] = _transpose_front(car)
        _free_temps_gpu!((alc, alc_tail, arend_tail, ar, car, c), (ψ.AR[row + 1, end], ψ.AR[row + 1, 1], ψ.AC[row + 1, 1], ψ.C[row + 1, end]))
    end

    transfer_leftenv!(envs, ψ, operator, ψ, 1)
    transfer_rightenv!(envs, ψ, operator, ψ, 0)
    return state
end
