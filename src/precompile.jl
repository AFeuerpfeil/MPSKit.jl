const _PRECOMPILE_WORKLOAD_WARN_LOCK = ReentrantLock()
const _PRECOMPILE_WORKLOAD_WARNED = Ref{Bool}(false)

function _parse_precompile_workload_mode(raw; warn_once::Bool = true)::Symbol
    if raw === true
        return :full
    elseif raw === false
        return :off
    elseif raw isa Symbol || raw isa AbstractString
        s = lowercase(strip(String(raw)))
        if s in ("full", "true", "1")
            return :full
        elseif s in ("full_trivial", "full-trivial")
            return :full_trivial
        elseif s == "lean"
            return :lean
        elseif s in ("off", "false", "0")
            return :off
        end
    end
    should_warn = if warn_once
        @lock _PRECOMPILE_WORKLOAD_WARN_LOCK begin
            already = _PRECOMPILE_WORKLOAD_WARNED[]
            _PRECOMPILE_WORKLOAD_WARNED[] = true
            !already
        end
    else
        true
    end
    if should_warn
        @warn "Invalid `MPSKit.precompile_workload` preference $(repr(raw)); expected \"full\", \"full_trivial\", \"lean\", \"off\", or Bool. Falling back to \"lean\"."
    end
    return :lean
end

function _load_precompile_workload_mode()::Symbol
    raw = Defaults.Preferences.load_preference(@__MODULE__, "precompile_workload", "full")
    return _parse_precompile_workload_mode(raw; warn_once = true)
end

@setup_workload begin
    _pc_mode = _load_precompile_workload_mode()
    if _pc_mode !== :off
        P_u1 = U1Space(0 => 1, 1 => 1)
        D_u1 = U1Space(0 => 1, 1 => 2, 2 => 1)
        R_u1 = U1Space(2 => 1)
        h2_c = randn(ComplexF64, P_u1 ⊗ P_u1 ← P_u1 ⊗ P_u1)
        h2_c = (h2_c + h2_c') / 2
        if _pc_mode === :full || _pc_mode === :full_trivial
            pairs_nnn = ((1, 2), (2, 3), (3, 4), (1, 3), (2, 4), (1, 4))
            H_c = FiniteMPOHamiltonian(fill(P_u1, 4), p => h2_c for p in pairs_nnn)
            ψ_c = FiniteMPS(randn, ComplexF64, 4, P_u1, D_u1; right = R_u1)
            if _pc_mode === :full_trivial
                P_triv = ComplexSpace(2)
                D_triv = ComplexSpace(4)
                h2_triv = randn(ComplexF64, P_triv ⊗ P_triv ← P_triv ⊗ P_triv)
                h2_triv = (h2_triv + h2_triv') / 2
            end
        end
        @compile_workload begin
            if _pc_mode === :lean
                H_lean = FiniteMPOHamiltonian(fill(P_u1, 4), (i, i + 1) => h2_c for i in 1:3)
                ψ_lean = FiniteMPS(randn, ComplexF64, 4, P_u1, D_u1; right = R_u1)
                envs_lean = environments(ψ_lean, H_lean, ψ_lean; storage = MemoryStorage())
                expectation_value(ψ_lean, H_lean, envs_lean)
                MatrixAlgebraKit.svd_trunc(ψ_lean.AC[2]; trunc = truncrank(3))
            elseif _pc_mode === :full || _pc_mode === :full_trivial
                ψ_d2, envs_d2, _ = find_groundstate(
                    ψ_c, H_c, DMRG2(; trunc = truncrank(4), maxiter = 1, verbosity = 0)
                )
                ψ_d1, _, _ = find_groundstate(
                    ψ_d2, H_c, DMRG(; maxiter = 1, verbosity = 0), envs_d2
                )
                envs_mem = environments(ψ_d1, H_c, ψ_d1; storage = MemoryStorage())
                ψ_mem, envs_mem, _ = find_groundstate(
                    ψ_d1, H_c, DMRG2(; trunc = truncrank(4), maxiter = 1, verbosity = 0), envs_mem
                )
                env_u1 = Defaults.alg_environments()
                bk_u1 = Defaults.backend()
                had_sched = isassigned(Defaults.scheduler)
                old_sched = had_sched ? Defaults.scheduler[] : nothing
                try
                    Defaults.set_scheduler!(DynamicScheduler())
                    for sec in (U1Irrep(0), U1Irrep(1))
                        ϕ_u1 = LeftGaugedQP(rand, ψ_mem, ψ_mem; sector = sec)
                        E_u1 = effective_excitation_renormalization_energy(H_c, ϕ_u1, envs_mem, envs_mem)
                        Heff_u1 = EffectiveExcitationHamiltonian(H_c, envs_mem, envs_mem, E_u1; storage = MemoryStorage())
                        Heff_u1(ϕ_u1)
                        Heff_u1(ϕ_u1, env_u1; backend = bk_u1)
                        Heff_u1(ϕ_u1, env_u1; backend = bk_u1, scheduler = SerialScheduler())
                    end
                finally
                    had_sched && Defaults.set_scheduler!(old_sched)
                end

                if _pc_mode === :full_trivial
                    # Opt-in Trivial (ComplexSpace) DMRG2 + DMRG + VUMPS workload
                    H_triv = FiniteMPOHamiltonian(fill(P_triv, 4), (i, i + 1) => h2_triv for i in 1:3)
                    ψ_triv = FiniteMPS(randn, ComplexF64, 4, P_triv, D_triv)
                    ψ_t2, envs_t2, _ = find_groundstate(
                        ψ_triv, H_triv, DMRG2(; trunc = truncrank(4), maxiter = 1, verbosity = 0)
                    )
                    find_groundstate(
                        ψ_t2, H_triv, DMRG(; maxiter = 1, verbosity = 0), envs_t2
                    )
                    H_inf_triv = InfiniteMPOHamiltonian(PeriodicArray([P_triv]), (i, i + 1) => h2_triv for i in 1:1)
                    ψ_inf_triv = InfiniteMPS(randn, ComplexF64, [P_triv], [D_triv])
                    find_groundstate(
                        ψ_inf_triv, H_inf_triv, VUMPS(; maxiter = 1, verbosity = 0)
                    )
                end
            end
        end
    end
end
