"""
$(TYPEDEF)

Single-site time-evolution algorithm for **finite** MPS, based on the
Basis-Update & Galerkin (BUG) integrator, an unconventional robust integrator for dynamical low-rank approximation with an observed second-order convergence.

Unlike [`TDVP`](@ref), BUG advances both the basis (K-step) and the core (Galerkin C-step) tensors *forward* in time, with no backward-in-time substep.
This makes it a more natural choice for imaginary-time (dissipative) evolution, where the backward core step of the conventional projector-splitting integrator [`TDVP`](@ref) can become unstable for large timesteps.

## Fields

$(TYPEDFIELDS)

## Algorithm

Each half-sweep visits every site in turn and, at each site,
(i) splits off the bond ahead of it (in the sweep direction) with `alg_gauge`, truncating it back to `trunc`,
(ii) evolves the connecting tensor over `dt/2`, and
(iii) augments the basis with the new directions discovered by the evolved tensor (old basis first, `[U₀ │ K₁]`, orthonormalized with `alg_orth`)

Notably, this last step does not include any truncation, and is meant to truncate the *previous* half-sweep's augmentation.
As a result, a truncation scheme `truncrank(D)` will result in a final MPS of dimension `2D`.
To restore a maximal dimension of `D`, apply [`changebonds`](@ref) with an [`SvdCut`](@ref) algorithm.

!!! note
    By default the state is not renormalized, as the (loss of) norm accumulates useful information.
    In real time the squared norm lost is exactly the weight discarded by all bond cuts of the step,
    whereas in imaginary time the norm also carries the physical decay of the weight.
    Pass `normalize = true` to `timestep`/`time_evolve` to renormalize after every half-sweep instead.

!!! warning
    The `truncation_errors` reported by [`timestep`](@ref) are those of the cuts in step (i). Step (iii)
    augments the basis without truncating, so within a sweep the bond dimension temporarily exceeds `trunc`.

!!! tip
    Pass a `TimerOutputs.TimerOutput` as `timeroutput` to `timestep`/`timestep!` to obtain a
    breakdown of the time spent in the three steps above (`cut_bond`, `AC_integrate`, `augment`)
    over all local updates.

## References

* [Ceruti et al. BIT Numer. Math. 62 (2022)](@cite ceruti2022)
"""
struct BUG{A, O, G, F, B} <: Algorithm
    "algorithm used in the exponential solvers"
    integrator::A

    "algorithm used to orthonormalize the augmented basis `[U₀ │ K₁]` after each local update"
    alg_orth::O

    "factorization used to gauge and truncate the bond ahead of each local update"
    alg_gauge::G

    "callback function applied after each iteration, of signature `finalize(t, ψ, H, envs) -> ψ, envs`"
    finalize::F

    "backend for tensor contractions and index manipulations"
    backend::B
end
function BUG(;
        integrator = Defaults.alg_expsolve(), alg_orth = Defaults.alg_orth(),
        trunc = notrunc(), alg_svd = Defaults.alg_svd(),
        finalize = Defaults._finalize, backend = Defaults.backend()
    )
    alg_gauge = _build_inner_gauge(trunc, alg_svd, alg_orth)
    return BUG(integrator, alg_orth, alg_gauge, finalize, backend)
end

# `ψ.AC[site]` first, the neighbour second: the lazy `CView` walk keys off what is already cached, and
# both reads must precede the installs, which move the gauge center across the bond.
function _cut_bond!(site::Int, ::Val{:right}, ψ, alg)
    AC₀ = ψ.AC[site]
    AR_next = ψ.AR[site + 1]

    # nothing changes without truncation, so `ψ` is left alone — which is also why the non-mutating
    # `left_orth` is required here: `AC₀` is still the center that gets evolved next
    if !_truncates(alg)
        AL_old, C₀ = left_orth(AC₀; alg = _resolve_orth_alg(alg, AC₀))
        return AL_old, C₀, AR_next, zero(real(scalartype(ψ)))
    end

    # `Vᴴ` goes into the neighbour rather than into `C₀`, so the local update happens in the truncated
    # bond space; in-place, as the installs below invalidate the `AC` cache anyway
    AL_old, C₀, Vᴴ, ϵ = svd_trunc!(AC₀, _resolve_svd_alg(alg, AC₀))
    AR_next = _mul_front(Vᴴ, AR_next)                    # old right block, rotated into the cut bond
    _free_non_aliasing_gpu_tensor!(Vᴴ, AL_old, C₀, AR_next)
    ψ.AC[site] = (AL_old, C₀)
    ψ.AC[site + 1] = (C₀, AR_next)
    return AL_old, C₀, AR_next, ϵ
end

# mirror on the `_transpose_tail` form, which the augment step also works in
function _cut_bond!(site::Int, ::Val{:left}, ψ, alg)
    AC₀ = ψ.AC[site]
    AL_prev = ψ.AL[site - 1]

    AC₀_tail = _transpose_tail(AC₀)
    if !_truncates(alg)
        C₀, AR_old_tail = right_orth(AC₀_tail; alg = _resolve_orth_alg(alg, AC₀_tail))
        _free_non_aliasing_gpu_tensor!(AC₀_tail, AC₀, C₀, AR_old_tail)
        return AR_old_tail, C₀, AL_prev, zero(real(scalartype(ψ)))
    end

    U, C₀, AR_old_tail, ϵ = svd_trunc!(AC₀_tail, _resolve_svd_alg(alg, AC₀_tail))
    AL_prev = _mul_tail(AL_prev, U)                      # old left block, rotated into the cut bond
    _free_temps_gpu!((AC₀_tail, U), (AC₀, AR_old_tail, C₀, AL_prev))
    ψ.AC[site] = (C₀, _transpose_front(AR_old_tail))
    ψ.AC[site - 1] = (AL_prev, C₀)
    return AR_old_tail, C₀, AL_prev, ϵ
end

# the site at which a sweep runs out of chain: no bond ahead to cut, so the local update is a plain
# evolve-and-install
_sweep_end(ψ, ::Val{:right}) = length(ψ)
_sweep_end(ψ, ::Val{:left}) = 1

# augment the old canonical basis at `site` with the new directions discovered by the evolved center
# (old first, and without truncation), and install it — together with the old center `C₀` transported
# into that basis and absorbed into the neighbouring site, which becomes the new gauge center
function _augment_basis!(site::Int, dir::Val{:right}, ψ, AL_old, AC, C₀, AR_next, alg_orth)
    cat_l = catdomain(AL_old, AC)
    AL_new, R = left_orth!(cat_l; alg = _resolve_orth_alg(alg_orth, cat_l))
    transport = AL_new' * AL_old                         # old bond, in the augmented basis
    C_new = transport * C₀
    AC_next = _mul_front(C_new, AR_next)
    _free_temps_gpu!((cat_l, R, transport, C_new), (AL_new, AC_next, AL_old, AC, C₀, AR_next))
    return set_canonical!(ψ, site, dir, AL_new, AC_next)
end
function _augment_basis!(site::Int, dir::Val{:left}, ψ, AR_old_tail, AC, C₀, AL_prev, alg_orth)
    AC_tail = _transpose_tail(AC)
    cat_r = catcodomain(AR_old_tail, AC_tail)
    L, AR_new_tail = right_orth!(cat_r; alg = _resolve_orth_alg(alg_orth, cat_r))
    transport = AR_old_tail * AR_new_tail'
    C_new = C₀ * transport
    AR_new = _transpose_front(AR_new_tail)
    AC_prev = _mul_tail(AL_prev, C_new)
    _free_temps_gpu!(
        (AC_tail, cat_r, L, AR_new_tail, transport, C_new),
        (AR_new, AC_prev, AR_old_tail, AC, C₀, AL_prev),
    )
    return set_canonical!(ψ, site, dir, AR_new, AC_prev)
end

function _evolve_center(site, ψ, H, alg::BUG, envs, t, h, allocator; imaginary_evolution)
    ac_in = ψ.AC[site]
    Heff = AC_hamiltonian(site, ψ, H, ψ, envs; alg.backend, allocator)
    return with_prepared(Heff, envs, ac_in, _is_device_tensor(ac_in)) do H_eff
        integrate(H_eff, ac_in, t, h, alg.integrator, allocator; imaginary_evolution)
    end
end

# a half-sweep evolves over `h = dt / 2`
function local_update!(site, direction::Val, ψ, alg::BUG, state::TimeStepState)
    (; operator, envs, t, allocator, timeroutput, imaginary_evolution, normalize) = state
    H = operator
    h = state.dt / 2

    # at the far end of the sweep there is no bond ahead to cut: evolve and finalize
    if site == _sweep_end(ψ, direction)
        AC = @timeit timeroutput "AC_integrate" _evolve_center(
            site, ψ, H, alg, envs, t, h, allocator; imaginary_evolution
        )
        normalize && normalize!(AC)
        ψ.AC[site] = AC
        return ψ, zero(real(scalartype(ψ)))
    end

    # 1. cut (and truncate) the bond ahead, before evolving
    A_old, C₀, neighbour, ϵ = @timeit timeroutput "cut_bond" _cut_bond!(
        site, direction, ψ, alg.alg_gauge
    )

    # 2. evolve the connecting tensor
    AC = @timeit timeroutput "AC_integrate" _evolve_center(
        site, ψ, H, alg, envs, t, h, allocator; imaginary_evolution
    )

    # 3. augment the basis (old first, no truncation here) and install it, together with the
    #    transported old center at the neighbouring site
    ψ = @timeit timeroutput "augment" _augment_basis!(
        site, direction, ψ, A_old, AC, C₀, neighbour, alg.alg_orth
    )
    return ψ, ϵ
end

# like single-site TDVP, BUG visits every site and only evolves the center at the far end
sweep_ranges(::BUG, ψ) = (1:length(ψ), length(ψ):-1:1)

_promotes_to_complex(ψ, H, dt, ::BUG; imaginary_evolution) =
    scalartype(ψ) <: Real && !(imaginary_evolution && isreal(dt) && scalartype(H) <: Real)
