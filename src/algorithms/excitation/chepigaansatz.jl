"""
$(TYPEDEF)

Single-site optimization algorithm for excitations on top of MPS groundstates.

# Constructors

    ChepigaAnsatz()
    ChepigaAnsatz(; kwargs...)
    ChepigaAnsatz(alg)

Create a `ChepigaAnsatz` algorithm with the given eigensolver, or by passing the
keyword arguments to [`Arnoldi`](@extref KrylovKit.Arnoldi).

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`excitations`](@ref).

# References

* [Chepiga et al. Phys. Rev. B 96 (2017)](@cite chepiga2017)
"""
struct ChepigaAnsatz{A <: KrylovAlgorithm, B} <: Algorithm
    "algorithm used for the eigenvalue solvers"
    alg::A

    "backend for tensor contractions and index manipulations"
    backend::B
end
ChepigaAnsatz(alg::KrylovAlgorithm) =
    ChepigaAnsatz(alg, Defaults.backend())
function ChepigaAnsatz(;
        backend = Defaults.backend(), kwargs...
    )
    if isempty(kwargs)
        alg = Arnoldi(; krylovdim = 30, tol = 1.0e-10, eager = true)
    else
        alg = Arnoldi(; kwargs...)
    end
    return ChepigaAnsatz(alg, backend)
end

function excitations(
        H, alg::ChepigaAnsatz, ψ::FiniteMPS, envs = environments(ψ, H, ψ; storage = MemoryStorage());
        sector = leftunit(ψ), num::Int = 1, pos::Int = length(ψ) ÷ 2
    )
    Defaults._refresh_config_if_env_changed!()
    1 ≤ pos ≤ length(ψ) || throw(ArgumentError("invalid position $pos"))
    isunit(sector) || error("not yet implemented for charged excitations")
    allocator = default_allocator(ψ, SerialScheduler())
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    return try
        # add random offset to kickstart Krylov process:
        AC = ψ.AC[pos]
        noise = randn!(similar(AC))
        AC₀ = add(AC, noise, eps(real(scalartype(AC)))^(1 / 4))
        _free_non_aliasing_gpu_tensor!(noise, AC₀, AC)

        H_eff = AC_hamiltonian(pos, ψ, H, ψ, envs; alg.backend, allocator)
        Es, ACs, info = with_prepared(H_eff, envs, AC₀, is_dev) do h_eff
            eigsolve(h_eff, AC₀, num + 1, :SR, alg.alg)
        end
        info.converged < num &&
            @warn "excitation failed to converge: normres = $(info.normres)"
        _free_convhist_residual!(info, ACs, AC₀)
        _free_non_aliasing_gpu_tensor!(AC₀, ACs, AC)

        # discard ground state
        popfirst!(Es)
        gs_ac = popfirst!(ACs)
        _free_non_aliasing_gpu_tensor!(gs_ac, ACs, AC)

        # map back to finitemps
        ψs = map(ACs) do ac
            ψ′ = copy(ψ)
            ψ′.AC[pos] = ac
            return ψ′
        end

        Es, ψs
    finally
        _release_allocator!(allocator)
    end
end

"""
$(TYPEDEF)

Two-site optimization algorithm for excitations on top of MPS groundstates.

# Constructors

    ChepigaAnsatz2()
    ChepigaAnsatz2(; kwargs...)
    ChepigaAnsatz2(alg, trunc)

Create a `ChepigaAnsatz2` algorithm with the given eigensolver and truncation, or by passing the
keyword arguments to [`Arnoldi`](@extref KrylovKit.Arnoldi).

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`excitations`](@ref).

# References

* [Chepiga et al. Phys. Rev. B 96 (2017)](@cite chepiga2017)
"""
struct ChepigaAnsatz2{A <: KrylovAlgorithm, B} <: Algorithm
    "algorithm used for the eigenvalue solvers, defaults to `Arnoldi(; krylovdim = 30, tol = 1.0e-10, eager = true)`"
    alg::A

    "[truncation strategy](@extref MatrixAlgebraKit.TruncationStrategy) used when splitting the optimized two-site tensor, defaults to `notrunc()`"
    trunc::Any

    "backend for tensor contractions and index manipulations"
    backend::B
end
ChepigaAnsatz2(alg::KrylovAlgorithm, trunc) =
    ChepigaAnsatz2(alg, trunc, Defaults.backend())
function ChepigaAnsatz2(;
        trunc = notrunc(), backend = Defaults.backend(),
        kwargs...
    )
    if isempty(kwargs)
        alg = Arnoldi(; krylovdim = 30, tol = 1.0e-10, eager = true)
    else
        alg = Arnoldi(; kwargs...)
    end
    return ChepigaAnsatz2(alg, trunc, backend)
end

function excitations(
        H, alg::ChepigaAnsatz2, ψ::FiniteMPS, envs = environments(ψ, H, ψ; storage = MemoryStorage());
        sector = leftunit(ψ), num::Int = 1, pos::Int = length(ψ) ÷ 2
    )
    Defaults._refresh_config_if_env_changed!()
    1 ≤ pos ≤ length(ψ) - 1 || throw(ArgumentError("invalid position $pos"))
    isunit(sector) || error("not yet implemented for charged excitations")
    allocator = default_allocator(ψ, SerialScheduler())
    is_dev = _is_device_storage(TensorKit.storagetype(ψ))
    return try
        # add random offset to kickstart Krylov process:
        cp = allocator_checkpoint!(allocator)
        AC2₀ = try
            ac_pos = ψ.AC[pos]
            backend_eff = alg.backend isa DefaultBackend ? _with_cached_cutensor(alg.backend, ac_pos) : alg.backend
            @plansor backend = backend_eff allocator = allocator AC2[-1 -2; -3 -4] := ac_pos[-1 -2; 1] * ψ.AR[pos + 1][1 -4; -3]
            noise = randn!(similar(AC2))
            out = add(AC2, noise, eps(real(scalartype(AC2)))^(1 / 4))
            _free_temps_gpu!((AC2, noise), (out,))
            out
        finally
            allocator_reset!(allocator, cp)
        end

        H_eff = AC2_hamiltonian(pos, ψ, H, ψ, envs; alg.backend, allocator)
        Es, AC2s, info = with_prepared(H_eff, envs, AC2₀, is_dev) do h_eff
            eigsolve(h_eff, AC2₀, num + 1, :SR, alg.alg)
        end
        info.converged < num &&
            @warn "excitation failed to converge: normres = $(info.normres)"
        _free_convhist_residual!(info, AC2s, AC2₀)
        _free_non_aliasing_gpu_tensor!(AC2₀, AC2s)

        # discard ground state
        popfirst!(Es)
        gs_ac2 = popfirst!(AC2s)
        _free_non_aliasing_gpu_tensor!(gs_ac2, AC2s)

        # map back to finitemps
        ψs = map(AC2s) do ac
            ψ′ = copy(ψ)
            AL, C, AR = svd_trunc!(ac; trunc = alg.trunc, alg = _resolve_svd_alg(Defaults.alg_svd(), ac, alg.trunc))
            normalize!(C)
            Cc = complex(C)
            AR_front = _transpose_front(AR)
            ψ′.AC[pos] = (AL, Cc)
            ψ′.AC[pos + 1] = (Cc, AR_front)
            _free_temps_gpu!((ac, AR, C), (AL, Cc, AR_front))
            return ψ′
        end

        Es, ψs
    finally
        _release_allocator!(allocator)
    end
end
