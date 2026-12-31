"""
$(TYPEDEF)

Single site infinite DMRG algorithm for finding the dominant eigenvector.

# Fields

$(TYPEDFIELDS)

# Environments

The environments may be stored with [`DiskStorage`](@ref MPSKit.DiskStorage), by passing them as
`envs = environments(mps, operator, mps; storage = DiskStorage())`. A sweep only touches the environments
of one or two sites at a time, so idle environments can be paged out, and they are compacted into the
memory-mapped buffer after every iteration. The results are identical to those with `MemoryStorage`.

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref), [`leading_boundary`](@ref), and [`approximate`](@ref).
"""
@kwdef struct IDMRG{G, A, B} <: Algorithm
    "convergence tolerance on the change of the center bond tensor over a sweep, see [Ground state accuracy](@ref)"
    tol::Float64 = Defaults.tol

    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter

    "minimal amount of iterations"
    miniter::Int = 1

    "setting for how much information is displayed"
    verbosity::Int = Defaults.verbosity

    "algorithm used for gauging the MPS"
    alg_gauge::G = Defaults.alg_gauge()

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::A = Defaults.alg_eigsolve()

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref). Applies when building `AC` derivative operators before `fixedpoint`"
    prepare::Symbol = Defaults.prepare_mode()

    function IDMRG(
            tol, maxiter, miniter, verbosity, alg_gauge::G, alg_eigsolve::A, backend::B,
            prepare::Symbol = Defaults.prepare_mode()
        ) where {G, A, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        Defaults._parse_prepare_mode(prepare, "prepare")
        return new{G, A, B}(tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, backend, prepare)
    end
end

"""
$(TYPEDEF)

Two-site infinite DMRG algorithm for finding the dominant eigenvector.

# Fields

$(TYPEDFIELDS)

# Environments

The environments may be stored with [`DiskStorage`](@ref MPSKit.DiskStorage), by passing them as
`envs = environments(mps, operator, mps; storage = DiskStorage())`. A sweep only touches the environments
of one or two sites at a time, so idle environments can be paged out, and they are compacted into the
memory-mapped buffer after every iteration. The results are identical to those with `MemoryStorage`.

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref), [`leading_boundary`](@ref), and [`approximate`](@ref).
"""
@kwdef struct IDMRG2{G, A, S, Tr <: TruncationStrategy, B} <: Algorithm
    "convergence tolerance on the change of the center bond tensor over a sweep, see [Ground state accuracy](@ref)"
    tol::Float64 = Defaults.tol

    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter

    "minimal amount of iterations"
    miniter::Int = 1

    "setting for how much information is displayed"
    verbosity::Int = Defaults.verbosity

    "algorithm used for gauging the MPS"
    alg_gauge::G = Defaults.alg_gauge()

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::A = Defaults.alg_eigsolve()

    "algorithm used for the singular value decomposition"
    alg_svd::S = Defaults.alg_svd()

    "algorithm used for [truncation](@extref MatrixAlgebraKit.TruncationStrategy) of the two-site update"
    trunc::Tr

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    "operator-preparation policy (`:auto`, `:never`, or `:always`), defaulting to [`Defaults.prepare`](@ref). Applies when building `AC2` derivative operators before `fixedpoint`"
    prepare::Symbol = Defaults.prepare_mode()

    function IDMRG2(
            tol, maxiter, miniter, verbosity, alg_gauge::G, alg_eigsolve::A, alg_svd::S, trunc::Tr,
            backend::B, prepare::Symbol = Defaults.prepare_mode()
        ) where {G, A, S, Tr <: TruncationStrategy, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        Defaults._parse_prepare_mode(prepare, "prepare")
        return new{G, A, S, Tr, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_svd, trunc, backend,
            prepare
        )
    end
end

# Internal state of the IDMRG/IDMRG2 algorithms
struct IDMRGState{S, O, E, V, T, TO, A}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::Float64 # TODO: Could be any <:Real
    truncation_errors::V
    energy::T
    timeroutput::TO
    allocator::A
end
function IDMRGState{T}(
        mps::S, operator::O, envs::E, iter::Int, ϵ::Float64,
        truncation_errors::V, energy,
        timeroutput::TO, allocator::A,
    ) where {S, O, E, V, T, TO, A}
    return IDMRGState{S, O, E, V, T, TO, A}(
        mps, operator, envs, iter, ϵ, truncation_errors, T(energy), timeroutput, allocator
    )
end

function find_groundstate(
        mps, operator, alg::alg_type, envs = nothing
    ) where {alg_type <: Union{<:IDMRG, <:IDMRG2}}
    return _with_decision_log_scope() do
        _with_verbosity_hint(alg.verbosity) do
            envs_eff = isnothing(envs) ? environments(mps, operator, mps) : envs
            return _find_groundstate_idmrg_impl(mps, operator, alg, envs_eff)
        end
    end
end

function _find_groundstate_idmrg(mps, operator, alg::alg_type, envs) where {alg_type <: Union{<:IDMRG, <:IDMRG2}}
    return _with_decision_log_scope() do
        _with_verbosity_hint(alg.verbosity) do
            _find_groundstate_idmrg_impl(mps, operator, alg, envs)
        end
    end
end

function _find_groundstate_idmrg_impl(mps, operator, alg::alg_type, envs) where {alg_type <: Union{<:IDMRG, <:IDMRG2}}
    (length(mps) ≤ 1 && alg isa IDMRG2) && throw(ArgumentError("unit cell should be >= 2"))
    name = alg isa IDMRG ? "IDMRG" : "IDMRG2"
    log = IterLog(alg)
    timeroutput = alg.verbosity > 3 ? TimerOutput(name) : NoTimerOutput()
    mps = copy(mps)
    iter = 0
    # the sweeps are serial, so one allocator serves the whole solve
    allocator = default_allocator(mps, SerialScheduler())
    if !issamespace(envs, mps, operator, mps)
        recalculate!(envs, mps, operator, mps; alg.backend)
    end
    ϵ = calc_galerkin(mps, operator, mps, envs; alg.backend, allocator)
    E = with_verbosity(; alg.verbosity) do
        energy = zero(TensorOperations.promote_contract(scalartype(mps), scalartype(operator)))
        @log_initialization begin
            energy = expectation_value(mps, operator, envs)
            loginit!(log, ϵ, energy)
        end
        return energy
    end

    ϵ_truncs = zeros(real(scalartype(mps)), length(mps))
    state = IDMRGState(mps, operator, envs, iter, ϵ, ϵ_truncs, E, timeroutput, allocator)
    it = IterativeSolver(alg, state)

    return try
        with_verbosity(; alg.verbosity) do
            for (mps, envs, ϵ, ΔE) in it
                if ϵ ≤ alg.tol && it.iter ≥ alg.miniter
                    @info TimerReport(timeroutput) _group = :mpskit_timing
                    @log_convergence logfinish!(log, it.iter, ϵ, ΔE)
                    break
                end
                if it.iter ≥ alg.maxiter
                    @info TimerReport(timeroutput) _group = :mpskit_timing
                    @log_nonconvergence logcancel!(log, it.iter, ϵ, ΔE)
                    break
                end
                @log_iteration logiter!(log, it.iter, ϵ, ΔE)
            end

            alg_gauge = adapt_solver(alg.alg_gauge; iter = it.state.iter, g_global = it.state.ϵ)
            ψ′ = InfiniteMPS(it.state.mps.AR; alg_gauge.tol, alg_gauge.maxiter)
            final_envs = recalculate!(it.state.envs, ψ′, it.state.operator, ψ′; alg.backend)
            info = AlgorithmInfo(;
                converged = it.state.ϵ <= alg.tol, bondresidual = it.state.ϵ,
                truncation_errors = alg isa IDMRG2 ? it.state.truncation_errors : nothing,
                numiter = it.state.iter
            )
            return ψ′, final_envs, info
        end
    finally
        _release_allocator!(allocator)
    end
end

function Base.iterate(
        it::IterativeSolver{alg_type}, state::IDMRGState{<:InfiniteMPS, <:Any, <:Any, <:Any, T}
    ) where {alg_type <: Union{<:IDMRG, <:IDMRG2}, T}
    timeroutput = state.timeroutput
    ϵ_truncs = zero(state.truncation_errors) # fresh each sweep, filled by the sweep itself
    mps, envs, C_old, E_new = @timeit timeroutput "localupdate" localupdate_step!(it, state, ϵ_truncs)

    # a sweep that changes bond spaces leaves replaced environment tensors on the heap; move
    # them back into the buffer of DiskStorage (this is cheap, and a no-op for MemoryStorage)
    @timeit timeroutput "compact_envs" compact_environments!(
        envs;
        release_retired = environment_storage(envs) isa Union{DiskStorage, HostEnvStorage{DiskStorage}},
    )

    # error criterion
    ϵ = bond_change(C_old, mps.C[0])
    (alg_type <: IDMRG2 || state.iter > 0) && _free_non_aliasing_gpu_tensor!(C_old, mps.C[0])

    # New energy
    ΔE = (E_new - state.energy) / 2
    (alg_type <: IDMRG2 && length(mps) == 2) && (ΔE /= 2) # This extra factor gives the correct energy per unit cell. I have no clue why right now.

    # update state
    it.state = IDMRGState{T}(
        mps, state.operator, envs, state.iter + 1, ϵ, ϵ_truncs, E_new, timeroutput, state.allocator,
    )

    return (mps, envs, ϵ, ΔE), it.state
end

function localupdate_step!(
        it::IterativeSolver{<:IDMRG}, state, ϵ_truncs
    )
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ)
    return _localupdate_sweep_idmrg!(
        state.mps, state.operator, state.envs, alg_eigsolve, state.timeroutput;
        it.backend, state.allocator, it.prepare, free_initial_ac = state.iter > 0,
    )
end

function localupdate_step!(
        it::IterativeSolver{<:IDMRG2}, state, ϵ_truncs
    )
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ)
    return _localupdate_sweep_idmrg2!(
        state.mps, state.operator, state.envs, alg_eigsolve,
        it.trunc, it.alg_svd, state.timeroutput, ϵ_truncs;
        it.backend, state.allocator, it.prepare,
    )
end

function _localupdate_sweep_idmrg!(
        ψ, H, envs, alg_eigsolve, timeroutput;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        prepare::Union{Bool, Symbol} = Defaults.prepare_mode(),
        free_initial_ac::Bool = true,
    )
    local E
    C_old = ψ.C[0]
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    # left to right sweep
    for pos in 1:length(ψ)
        @timeit timeroutput "AC_eigsolve" @phase :idmrg_ac site=pos state=ψ envs=envs begin
            ac_in = ψ.AC[pos]
            h = AC_hamiltonian(pos, ψ, H, ψ, envs; prepare, backend, allocator)
            ψ.AC[pos] = with_prepared(h, envs, ac_in, is_dev) do h_eff
                _, ac_res, info = fixedpoint(h_eff, ac_in, :SR, alg_eigsolve, allocator)
                _free_convhist_residual!(info, ac_res, ac_in)
                ac_res
            end
            free_initial_ac && _free_non_aliasing_gpu_tensor!(ac_in, ψ.AC[pos], ψ.AL[pos], ψ.AR[pos])
        end
        @timeit timeroutput "ortho_step" begin
            alg_orth = _resolve_orth_alg(Defaults.alg_orth(), ψ.AC[pos])
            if pos == length(ψ)
                # AC needed in next sweep
                ψ.AL[pos], ψ.C[pos] = left_orth(ψ.AC[pos]; alg = alg_orth)
            else
                ψ.AL[pos], ψ.C[pos] = left_orth!(ψ.AC[pos]; alg = alg_orth)
            end
        end
        @timeit timeroutput "transfer_env" @phase :idmrg_env site=(pos + 1) state=ψ envs=envs begin
            transfer_leftenv!(envs, ψ, H, ψ, pos + 1; backend, allocator)
        end
    end

    # right to left sweep
    for pos in length(ψ):-1:1
        E = @timeit timeroutput "AC_eigsolve" @phase :idmrg_ac site=pos state=ψ envs=envs begin
            ac_in = ψ.AC[pos]
            h = AC_hamiltonian(pos, ψ, H, ψ, envs; prepare, backend, allocator)
            E_res, ac_res = with_prepared(h, envs, ac_in, is_dev) do h_eff
                E_val, ac_val, info = fixedpoint(h_eff, ac_in, :SR, alg_eigsolve, allocator)
                _free_convhist_residual!(info, ac_val, ac_in)
                (E_val, ac_val)
            end
            ψ.AC[pos] = ac_res
            _free_non_aliasing_gpu_tensor!(ac_in, ψ.AC[pos], ψ.AL[pos], ψ.AR[pos])
            E_res
        end
        @timeit timeroutput "ortho_step" begin
            AC_tail = _transpose_tail(ψ.AC[pos]; copy = (pos == 1))
            ψ.C[pos - 1], temp = right_orth!(AC_tail; alg = _resolve_orth_alg(Defaults.alg_orth(), AC_tail))
            ψ.AR[pos] = _transpose_front(temp)
            _free_temps_gpu!((AC_tail, temp), (ψ.AR[pos], ψ.C[pos - 1], ψ.AC[pos]))
        end
        @timeit timeroutput "transfer_env" @phase :idmrg_env site=(pos - 1) state=ψ envs=envs begin
            transfer_rightenv!(envs, ψ, H, ψ, pos - 1; backend, allocator)
        end
    end
    return ψ, envs, C_old, E
end

function _localupdate_sweep_idmrg2!(
        ψ, H, envs, alg_eigsolve, alg_trunc, alg_svd, timeroutput, ϵ_truncs::AbstractVector;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        prepare::Union{Bool, Symbol} = Defaults.prepare_mode()
    )
    # @timeit wraps its body in try-finally, which is a new lexical scope: declare locals
    # at function scope so values can flow between consecutive @timeit blocks.
    local ac2′, c, E
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    # sweep from left to right
    for pos in 1:(length(ψ) - 1)
        ac2′ = @timeit timeroutput "AC2_eigsolve" @phase :idmrg2_ac2 site=pos state=ψ envs=envs begin
            ac2 = AC2(ψ, pos; kind = :ACAR)
            h_ac2 = AC2_hamiltonian(pos, ψ, H, ψ, envs; prepare, backend, allocator)
            res = with_prepared(h_ac2, envs, ac2, is_dev) do h_eff
                _, ac2_sol, info = fixedpoint(h_eff, ac2, :SR, alg_eigsolve, allocator)
                _free_convhist_residual!(info, ac2_sol, ac2)
                ac2_sol
            end
            _free_non_aliasing_gpu_tensor!(ac2, res)
            res
        end
        @timeit timeroutput "svd_trunc" begin
            al, c, ar, ϵ_truncs[pos] = svd_trunc!(ac2′; trunc = alg_trunc, alg = _resolve_svd_alg(alg_svd, ac2′, alg_trunc))
            _free_non_aliasing_gpu_tensor!(ac2′, al, c, ar)
            normalize!(c)

            ψ.AL[pos] = al
            ψ.C[pos] = complex(c)
            ψ.AR[pos + 1] = _transpose_front(ar)
            car = c * ar
            ψ.AC[pos + 1] = _transpose_front(car)
            _free_temps_gpu!((ar, car, c), (ψ.AR[pos + 1], ψ.AC[pos + 1], ψ.C[pos]))
        end
        @timeit timeroutput "transfer_env" begin
            transfer_leftenv!(envs, ψ, H, ψ, pos + 1; backend, allocator)
            transfer_rightenv!(envs, ψ, H, ψ, pos; backend, allocator)
        end
    end

    # update the edge
    ψ.AL[end] = ψ.AC[end] / ψ.C[end]
    ψ.AC[1] = _mul_tail(ψ.AL[1], ψ.C[1])
    ac2′ = @timeit timeroutput "AC2_eigsolve" @phase :idmrg2_ac2 site=0 state=ψ envs=envs begin
        ac2 = AC2(ψ, 0; kind = :ALAC)
        h_ac2 = AC2_hamiltonian(0, ψ, H, ψ, envs; prepare, backend, allocator)
        res = with_prepared(h_ac2, envs, ac2, is_dev) do h_eff
            _, ac2_sol, info = fixedpoint(h_eff, ac2, :SR, alg_eigsolve, allocator)
            _free_convhist_residual!(info, ac2_sol, ac2)
            ac2_sol
        end
        _free_non_aliasing_gpu_tensor!(ac2, res)
        res
    end
    @timeit timeroutput "svd_trunc" begin
        al, c, ar, ϵ_truncs[end] = svd_trunc!(ac2′; trunc = alg_trunc, alg = _resolve_svd_alg(alg_svd, ac2′, alg_trunc))
        _free_non_aliasing_gpu_tensor!(ac2′, al, c, ar)
        normalize!(c)

        ψ.AL[end] = al
        ψ.C[end] = complex(c)
        ψ.AR[1] = _transpose_front(ar)

        ψ.AC[end] = _mul_tail(al, c)
        car = c * ar
        ψ.AC[1] = _transpose_front(car)
        ψ.AL[1] = ψ.AC[1] / ψ.C[1]
        _free_temps_gpu!((ar, car), (ψ.AR[1], ψ.AC[1], ψ.C[end]))
    end

    C_old = complex(c)
    _free_non_aliasing_gpu_tensor!(c, C_old, ψ.C[end])

    # update environments
    @timeit timeroutput "transfer_env" begin
        transfer_leftenv!(envs, ψ, H, ψ, 1; backend, allocator)
        transfer_rightenv!(envs, ψ, H, ψ, 0; backend, allocator)
    end

    # sweep from right to left
    for pos in (length(ψ) - 1):-1:1
        ac2′ = @timeit timeroutput "AC2_eigsolve" @phase :idmrg2_ac2 site=pos state=ψ envs=envs begin
            ac2 = AC2(ψ, pos; kind = :ALAC)
            h_ac2 = AC2_hamiltonian(pos, ψ, H, ψ, envs; prepare, backend, allocator)
            res = with_prepared(h_ac2, envs, ac2, is_dev) do h_eff
                _, ac2_sol, info = fixedpoint(h_eff, ac2, :SR, alg_eigsolve, allocator)
                _free_convhist_residual!(info, ac2_sol, ac2)
                ac2_sol
            end
            _free_non_aliasing_gpu_tensor!(ac2, res)
            res
        end
        @timeit timeroutput "svd_trunc" begin
            al, c, ar, ϵ_truncs[pos] = svd_trunc!(ac2′; trunc = alg_trunc, alg = _resolve_svd_alg(alg_svd, ac2′, alg_trunc))
            _free_non_aliasing_gpu_tensor!(ac2′, al, c, ar)
            normalize!(c)

            ψ.AL[pos] = al
            ψ.AC[pos] = _mul_tail(al, c)
            ψ.C[pos] = complex(c)
            ψ.AR[pos + 1] = _transpose_front(ar)
            car = c * ar
            ψ.AC[pos + 1] = _transpose_front(car)
            _free_temps_gpu!((ar, car, c), (ψ.AR[pos + 1], ψ.AC[pos + 1], ψ.C[pos]))
        end
        @timeit timeroutput "transfer_env" begin
            transfer_leftenv!(envs, ψ, H, ψ, pos + 1; backend, allocator)
            transfer_rightenv!(envs, ψ, H, ψ, pos; backend, allocator)
        end
    end

    # update the edge
    ψ.AC[end] = _mul_front(ψ.C[end - 1], ψ.AR[end])
    ac1_tail = _transpose_tail(ψ.AC[1])
    ar1_tail = ψ.C[end] \ ac1_tail
    ψ.AR[1] = _transpose_front(ar1_tail)
    _free_temps_gpu!((ac1_tail, ar1_tail), (ψ.AC[1], ψ.AR[1]))
    E, ac2′ = @timeit timeroutput "AC2_eigsolve" @phase :idmrg2_ac2 site=0 state=ψ envs=envs begin
        ac2 = AC2(ψ, 0; kind = :ACAR)
        h_ac2 = AC2_hamiltonian(0, ψ, H, ψ, envs; prepare, backend, allocator)
        E_res, res = with_prepared(h_ac2, envs, ac2, is_dev) do h_eff
            E_val, ac2_sol, info = fixedpoint(h_eff, ac2, :SR, alg_eigsolve, allocator)
            _free_convhist_residual!(info, ac2_sol, ac2)
            (E_val, ac2_sol)
        end
        _free_non_aliasing_gpu_tensor!(ac2, res)
        (E_res, res)
    end
    @timeit timeroutput "svd_trunc" begin
        al, c, ar, ϵ_truncs[end] = svd_trunc!(ac2′; trunc = alg_trunc, alg = _resolve_svd_alg(alg_svd, ac2′, alg_trunc))
        _free_non_aliasing_gpu_tensor!(ac2′, al, c, ar)
        normalize!(c)

        ψ.AL[end] = al
        ψ.C[end] = complex(c)
        ψ.AR[1] = _transpose_front(ar)

        alc = al * c
        alc_tail = _transpose_tail(alc)
        arend_tail = ψ.C[end - 1] \ alc_tail
        ψ.AR[end] = _transpose_front(arend_tail)
        car = c * ar
        ψ.AC[1] = _transpose_front(car)
        _free_temps_gpu!((alc, alc_tail, arend_tail, ar, car, c), (ψ.AR[end], ψ.AR[1], ψ.AC[1], ψ.C[end]))
    end

    @timeit timeroutput "transfer_env" begin
        transfer_leftenv!(envs, ψ, H, ψ, 1; backend, allocator)
        transfer_rightenv!(envs, ψ, H, ψ, 0; backend, allocator)
    end
    return ψ, envs, C_old, E
end
