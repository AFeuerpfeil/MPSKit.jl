# Push `cur[src_range]` through one site of `H` in place without materializing identities or slices.
function _exci_transfer_step_left(cur, W::JordanMPOTensor, A, Ab, src_range, dst_range, α, backend, allocator)
    T_out = promote_type(_transfer_scalartype(cur[1], W, A, Ab), typeof(α))
    M = TensorKit.similarstoragetype(storagetype(cur[1]), T_out)
    TT = tensormaptype(spacetype(cur[1]), 2, 2, M)
    out = Vector{TT}(undef, length(dst_range))
    for (idx, k) in enumerate(dst_range)
        V = right_virtualspace(Ab) ⊗ right_virtualspace(W)[k]' ← domain(cur[1])[1] ⊗ right_virtualspace(A)
        dst = TT(undef, V)
        written = false
        for (j_idx, j) in enumerate(src_range)
            K = CartesianIndex(j, 1, 1, k)
            haskey(W, K) || continue
            O, c = _jordan_entry(W, K)
            if written
                transfer_left!(dst, cur[j_idx], O, A, Ab, α * c, One(); backend, allocator)
            else
                transfer_left!(dst, cur[j_idx], O, A, Ab, α * c, Zero(); backend, allocator)
            end
            written = true
        end
        written || zerovector!(dst)
        out[idx] = dst
    end
    return out
end

function _exci_transfer_step_right(cur, W::JordanMPOTensor, A, Ab, src_range, dst_range, α, backend, allocator)
    T_out = promote_type(_transfer_scalartype(cur[1], W, A, Ab), typeof(α))
    M = TensorKit.similarstoragetype(storagetype(cur[1]), T_out)
    TT = tensormaptype(spacetype(cur[1]), 2, 2, M)
    out = Vector{TT}(undef, length(dst_range))
    for (idx, k) in enumerate(dst_range)
        V = left_virtualspace(A) ⊗ left_virtualspace(W)[k] ← domain(cur[1])[1] ⊗ left_virtualspace(Ab)
        dst = TT(undef, V)
        written = false
        for (j_idx, j) in enumerate(src_range)
            K = CartesianIndex(k, 1, 1, j)
            haskey(W, K) || continue
            O, c = _jordan_entry(W, K)
            if written
                transfer_right!(dst, cur[j_idx], O, A, Ab, α * c, One(); backend, allocator)
            else
                transfer_right!(dst, cur[j_idx], O, A, Ab, α * c, Zero(); backend, allocator)
            end
            written = true
        end
        written || zerovector!(dst)
        out[idx] = dst
    end
    return out
end

function left_excitation_transfer_system(
        GBL, H::InfiniteMPOHamiltonian, exci;
        mom = exci.momentum, solver = Defaults.linearsolver,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    len = length(H)
    found = zerovector(GBL)
    odim = length(GBL)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, exci.left_gs.AL[1]) : backend
    AR, AL = exci.right_gs.AR, exci.left_gs.AL

    if istrivial(exci)
        ρ_left = l_RL(exci.right_gs)
        ρ_right = r_RL(exci.right_gs)
    end

    phase = iszero(mom) ? One() : cis(-mom * len)
    for i in 1:odim
        if i == 1
            start = zerovector(found[i])
        else
            # `found[i]` is zero on entry, so site 1 only reads `1:(i - 1)`.
            cur = nothing
            start = try
                if len == 1
                    cur = [found[j] for j in 1:(i - 1)]
                    src_last = 1:(i - 1)
                else
                    cur = _exci_transfer_step_left(
                        [found[j] for j in 1:(i - 1)], H[1], AR[1], AL[1], 1:(i - 1), 1:i, One(), backend, allocator
                    )
                    for site in 2:(len - 1)
                        cur_next = _exci_transfer_step_left(cur, H[site], AR[site], AL[site], 1:i, 1:i, One(), backend, allocator)
                        _free_non_aliasing_gpu_tensor!(cur, cur_next, found)
                        cur = cur_next
                    end
                    src_last = 1:i
                end
                # final site only needs output channel `i`
                dst = similar(found[i])
                written = false
                W = H[len]
                for (j_idx, j) in enumerate(src_last)
                    K = CartesianIndex(j, 1, 1, i)
                    haskey(W, K) || continue
                    O, c = _jordan_entry(W, K)
                    if written
                        transfer_left!(dst, cur[j_idx], O, AR[len], AL[len], phase * c, One(); backend, allocator)
                    else
                        transfer_left!(dst, cur[j_idx], O, AR[len], AL[len], phase * c, Zero(); backend, allocator)
                    end
                    written = true
                end
                written || zerovector!(dst)
                dst
            finally
                if !isnothing(cur) && len > 1
                    _free_non_aliasing_gpu_tensor!(cur, found)
                end
            end
        end

        if istrivial(exci) && isidentitylevel(H, i)
            reg_alloc = _has_device_storage(start) ? allocator : DefaultAllocator()
            regularize!(start, ρ_right, ρ_left; allocator = reg_alloc)
        end

        old_fi = found[i]
        new_fi = _add_tensor!(start, GBL[i], One())
        found[i] = new_fi
        _free_non_aliasing_gpu_tensor!(old_fi, new_fi, GBL[i], found)

        if !isemptylevel(H, i)
            if isidentitylevel(H, i)
                λ = one(scalartype(H))
                T = TransferMatrix(AR, AL; backend, allocator)
                if istrivial(exci)
                    T = regularize(T, ρ_left, ρ_right)
                end
            else
                diag, λ = _diagonal_entries(H, i)
                T = TransferMatrix(AR, diag, AL; backend, allocator)
            end

            rhs_i = found[i]
            sol_i, convhist = linsolve(
                flip(T), rhs_i, rhs_i, solver, 1, -λ * phase
            )
            try
                convhist.converged == 0 &&
                    @warn "GBL$i failed to converge: normres = $(convhist.normres)"
            finally
                _free_convhist_residual!(convhist, sol_i, rhs_i)
            end
            found[i] = sol_i
            _free_non_aliasing_gpu_tensor!(rhs_i, sol_i, found)
        end
    end
    return found
end

function right_excitation_transfer_system(
        GBR, H::InfiniteMPOHamiltonian, exci;
        mom = exci.momentum, solver = Defaults.linearsolver,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    len = length(H)
    found = zerovector(GBR)
    odim = length(GBR)
    backend = backend isa DefaultBackend ? _with_cached_cutensor(backend, exci.left_gs.AL[1]) : backend
    AL, AR = exci.left_gs.AL, exci.right_gs.AR

    if istrivial(exci)
        ρ_left = l_LR(exci.right_gs)
        ρ_right = r_LR(exci.right_gs)
    end

    phase = iszero(mom) ? One() : cis(mom * len)
    for i in odim:-1:1
        if i == odim
            start = zerovector(found[i])
        else
            # `found[i]` is zero on entry, so site `len` only reads `(i + 1):odim`.
            cur = nothing
            start = try
                if len == 1
                    cur = [found[j] for j in (i + 1):odim]
                    src_first = (i + 1):odim
                else
                    cur = _exci_transfer_step_right(
                        [found[j] for j in (i + 1):odim], H[len], AL[len], AR[len], (i + 1):odim, i:odim, One(), backend, allocator
                    )
                    for site in (len - 1):-1:2
                        cur_next = _exci_transfer_step_right(cur, H[site], AL[site], AR[site], i:odim, i:odim, One(), backend, allocator)
                        _free_non_aliasing_gpu_tensor!(cur, cur_next, found)
                        cur = cur_next
                    end
                    src_first = i:odim
                end
                # first site only needs output channel `i`
                dst = similar(found[i])
                written = false
                W = H[1]
                for (j_idx, j) in enumerate(src_first)
                    K = CartesianIndex(i, 1, 1, j)
                    haskey(W, K) || continue
                    O, c = _jordan_entry(W, K)
                    if written
                        transfer_right!(dst, cur[j_idx], O, AL[1], AR[1], phase * c, One(); backend, allocator)
                    else
                        transfer_right!(dst, cur[j_idx], O, AL[1], AR[1], phase * c, Zero(); backend, allocator)
                    end
                    written = true
                end
                written || zerovector!(dst)
                dst
            finally
                if !isnothing(cur) && len > 1
                    _free_non_aliasing_gpu_tensor!(cur, found)
                end
            end
        end

        if istrivial(exci) && isidentitylevel(H, i)
            reg_alloc = _has_device_storage(start) ? allocator : DefaultAllocator()
            regularize!(start, ρ_left, ρ_right; allocator = reg_alloc)
        end

        old_fi = found[i]
        new_fi = _add_tensor!(start, GBR[i], One())
        found[i] = new_fi
        _free_non_aliasing_gpu_tensor!(old_fi, new_fi, GBR[i], found)

        if !isemptylevel(H, i)
            if isidentitylevel(H, i)
                λ = one(scalartype(H))
                tm = TransferMatrix(AL, AR; backend, allocator)
                if istrivial(exci)
                    tm = regularize(tm, ρ_left, ρ_right)
                end
            else
                diag, λ = _diagonal_entries(H, i)
                tm = TransferMatrix(AL, diag, AR; backend, allocator)
            end

            rhs_i = found[i]
            sol_i, convhist = linsolve(
                tm, rhs_i, rhs_i, solver, 1, -λ * phase
            )
            try
                convhist.converged < 1 &&
                    @warn "GBR$i failed to converge: normres = $(convhist.normres)"
            finally
                _free_convhist_residual!(convhist, sol_i, rhs_i)
            end
            found[i] = sol_i
            _free_non_aliasing_gpu_tensor!(rhs_i, sol_i, found)
        end
    end
    return found
end
