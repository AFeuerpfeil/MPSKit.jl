println("
-------------------------------------------------
|  CPU Env Live-Set, E2 Disk Toggle & Parity    |
-------------------------------------------------
")

using Test
using Random
using LinearAlgebra
using TensorKit
using TensorOperations
using BlockTensorKit: SumSpace, nonzero_values
using MPSKit
using MPSKit: MemoryStorage, DiskStorage, HostEnvStorage, JordanMPOTensor,
    TransferMatrix, recalculate!, release_environments!, compact_environments!,
    inbuffer

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

function _withenv_config(f, pairs...)
    try
        return withenv(pairs...) do
            MPSKit.reload_config!()
            return f()
        end
    finally
        MPSKit.reload_config!()
    end
end

function _make_jordan_1D1_ham(::Type{T}, L::Int, D::Int; seed::Int = 2026) where {T}
    rng = MersenneTwister(seed)
    P = ℂ^2
    V_virt = SumSpace(ℂ^1, ℂ^D, ℂ^1)
    V_W = V_virt ⊗ P ← P ⊗ V_virt
    Ws = Vector{MPSKit.jordanmpotensortype(ComplexSpace, T)}(undef, L)
    X = TensorMap(T[0 1; 1 0], P ← P)
    Z = TensorMap(T[1 0; 0 -1], P ← P)
    I2 = TensorMap(T[1 0; 0 1], P ← P)
    for site in 1:L
        W = MPSKit.jordanmpotensortype(ComplexSpace, T)(undef, V_W)
        # On-site D block (1, 1, 1, 3)
        h_loc = T(0.7) * X + T(0.15 * site) * Z
        W[1, 1, 1, 3] = MPSKit.insertrightunit(MPSKit.insertleftunit(h_loc, 1), 3)
        # Row C block (1, 1, 1, 2): 1 ⊗ P ← P ⊗ D
        C_arr = zeros(T, 1, 2, 2, D)
        B_arr = zeros(T, D, 2, 2, 1)
        for a in 1:D
            op = isodd(a) ? Z : X
            w_a = T(0.35 / sqrt(D)) * T(0.9^(a - 1))
            for p1 in 1:2, p2 in 1:2
                C_arr[1, p1, p2, a] = w_a * op[p1, p2]
                B_arr[a, p1, p2, 1] = op[p1, p2]
            end
        end
        W[1, 1, 1, 2] = TensorMap(C_arr, ℂ^1 ⊗ P ← P ⊗ ℂ^D)
        W[2, 1, 1, 3] = TensorMap(B_arr, ℂ^D ⊗ P ← P ⊗ ℂ^1)
        # Bulk A block (2, 1, 1, 2): nonzero decaying diagonal + small off-diagonal coupling
        A_arr = zeros(T, D, 2, 2, D)
        for a in 1:D
            decay = T(0.25 + 0.35 * (a / D))
            for p1 in 1:2, p2 in 1:2
                A_arr[a, p1, p2, a] = decay * I2[p1, p2]
            end
            if a < D
                coup = T(0.03) * (isodd(a + site) ? one(T) : -one(T))
                for p1 in 1:2, p2 in 1:2
                    A_arr[a, p1, p2, a + 1] = coup * Z[p1, p2]
                end
            end
        end
        # Tiny deterministic site-dependent Hermitian-like perturbation to make each site distinct
        noise = randn(rng, T, D, 2, 2, D) * T(0.01 / D)
        A_arr .+= noise
        W[2, 1, 1, 2] = TensorMap(A_arr, ℂ^D ⊗ P ← P ⊗ ℂ^D)
        Ws[site] = W
    end
    return InfiniteMPOHamiltonian(Ws)
end

function _make_u1_jordan_1D1_ham(::Type{T}, L::Int, D_per_charge::Int; seed::Int = 3030) where {T}
    rng = MersenneTwister(seed)
    P = U1Space(0 => 1, 1 => 1)
    V_mid = U1Space(0 => D_per_charge, 1 => max(1, D_per_charge ÷ 2), -1 => max(1, D_per_charge ÷ 2))
    V1 = U1Space(0 => 1)
    V_virt = SumSpace(V1, V_mid, V1)
    V_W = V_virt ⊗ P ← P ⊗ V_virt
    Ws = Vector{MPSKit.jordanmpotensortype(U1Space, T)}(undef, L)
    for site in 1:L
        W = MPSKit.jordanmpotensortype(U1Space, T)(undef, V_W)
        # Diagonal on-site term
        h_loc = randn(rng, T, P ← P)
        h_loc = (h_loc + h_loc') / T(2)
        W[1, 1, 1, 3] = MPSKit.insertrightunit(MPSKit.insertleftunit(h_loc, 1), 3)
        W[1, 1, 1, 2] = randn(rng, T, V1 ⊗ P ← P ⊗ V_mid) * T(0.25)
        W[2, 1, 1, 3] = randn(rng, T, V_mid ⊗ P ← P ⊗ V1) * T(0.25)
        # Strictly contractive nonzero W[2,2]
        A_mid = randn(rng, T, V_mid ⊗ P ← P ⊗ V_mid)
        A_mid = A_mid * T(0.3 / max(one(real(T)), norm(A_mid)))
        W[2, 1, 1, 2] = A_mid
        Ws[site] = W
    end
    return InfiniteMPOHamiltonian(Ws)
end

@testset "MPSKIT_HOST_ENV_DISK parsing (auto default) & HostEnvStorage" begin
    # Default auto: unset MPSKIT_ENV_DIR -> MemoryStorage
    _withenv_config("MPSKIT_HOST_ENV_DISK" => nothing, "MPSKIT_ENV_DIR" => nothing) do
        @test MPSKit._host_env_disk_default() === false
        s = HostEnvStorage()
        @test s isa HostEnvStorage{MemoryStorage}
    end
    for auto_val in ("", "auto", "AUTO", " Auto ")
        _withenv_config("MPSKIT_HOST_ENV_DISK" => auto_val, "MPSKIT_ENV_DIR" => nothing) do
            @test MPSKit._host_env_disk_default() === false
            @test HostEnvStorage() isa HostEnvStorage{MemoryStorage}
        end
    end

    if MPSKit.REFCOUNTED_MMAP
        dir = mktempdir()
        # Default auto: MPSKIT_ENV_DIR explicitly set -> DiskStorage under dir
        for auto_val in (nothing, "", "auto", "AUTO", " Auto ")
            _withenv_config("MPSKIT_HOST_ENV_DISK" => auto_val, "MPSKIT_ENV_DIR" => dir) do
                @test MPSKit._host_env_disk_default() === true
                s = HostEnvStorage()
                @test s isa HostEnvStorage{DiskStorage}
                @test s.backing.dir == dir
                @test s.backing.fallback === true
                # Explicit disk=false overrides auto + MPSKIT_ENV_DIR
                @test HostEnvStorage(; disk = false) isa HostEnvStorage{MemoryStorage}
                # Positional constructor is unaffected
                @test HostEnvStorage(MemoryStorage()) isa HostEnvStorage{MemoryStorage}
            end
        end

        # Explicit falsy MPSKIT_HOST_ENV_DISK overrides MPSKIT_ENV_DIR
        for falsy in ("0", "false", "FALSE", "no", "off", " False ")
            _withenv_config("MPSKIT_HOST_ENV_DISK" => falsy, "MPSKIT_ENV_DIR" => dir) do
                @test MPSKit._host_env_disk_default() === false
                @test HostEnvStorage() isa HostEnvStorage{MemoryStorage}
                @test HostEnvStorage(; disk = true) isa HostEnvStorage{DiskStorage}
            end
        end

        # Explicit truthy MPSKIT_HOST_ENV_DISK forces disk=true even without MPSKIT_ENV_DIR
        for truthy in ("1", "true", "TRUE", "yes", "on", " True ")
            _withenv_config("MPSKIT_HOST_ENV_DISK" => truthy, "MPSKIT_ENV_DIR" => nothing) do
                @test MPSKit._host_env_disk_default() === true
                s = HostEnvStorage()
                @test s isa HostEnvStorage{DiskStorage}
                @test s.backing.dir == MPSKit.Defaults.envdir()
                @test s.backing.fallback === true
                @test HostEnvStorage(; disk = false) isa HostEnvStorage{MemoryStorage}
            end
            _withenv_config("MPSKIT_HOST_ENV_DISK" => truthy, "MPSKIT_ENV_DIR" => dir) do
                s = HostEnvStorage()
                @test s isa HostEnvStorage{DiskStorage}
                @test s.backing.dir == dir
            end
        end
    end

    for bad in ("bogus", "2", "   ", "disk", "maybe")
        _withenv_config("MPSKIT_HOST_ENV_DISK" => bad) do
            @test_throws ArgumentError MPSKit._host_env_disk_default()
            @test_throws ArgumentError HostEnvStorage()
        end
    end
end

@testset "CPU bit-identical _apply_buffered (lazy out + ping-pong) & InfiniteEnvironments" begin
    @testset "Trivial [1, D, 1] with nonzero W[2,2] (L = 4)" begin
        L = 4
        D = 8
        H = _make_jordan_1D1_ham(ComplexF64, L, D; seed = 4101)
        @test !MPSKit.isidentitylevel(H, 2) && !MPSKit.isemptylevel(H, 2)
        Random.seed!(4102)
        ψ = InfiniteMPS(randn, ComplexF64, fill(ℂ^2, L), fill(ℂ^10, L); tol = 1.0e-12)

        old_lazy = MPSKit._E1_LAZY_TRANSFER_OUT[]
        try
            # Reference with E1-fix2 toggled off
            MPSKit._E1_LAZY_TRANSFER_OUT[] = false
            e_ref = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 8, tol = 1.0e-10)
            E_ref = expectation_value(ψ, H, e_ref)

            # With E1-fix2 enabled (default) across MemoryStorage and HostEnvStorage
            MPSKit._E1_LAZY_TRANSFER_OUT[] = true
            storages = MPSKit.REFCOUNTED_MMAP ?
                (MemoryStorage(), HostEnvStorage(; disk = false), HostEnvStorage(; disk = true)) :
                (MemoryStorage(), HostEnvStorage(; disk = false))
            for st in storages
                e_new = environments(ψ, H, ψ; storage = st, krylovdim = 8, tol = 1.0e-10)
                E_new = expectation_value(ψ, H, e_new)
                @test E_new == E_ref
                for s in 1:L
                    for lvl in 1:length(e_ref.GLs[s])
                        @test e_new.GLs[s][lvl].data == e_ref.GLs[s][lvl].data
                        @test e_new.GRs[s][lvl].data == e_ref.GRs[s][lvl].data
                    end
                end
            end
        finally
            MPSKit._E1_LAZY_TRANSFER_OUT[] = old_lazy
        end
    end

    @testset "U1 [1, D, 1] with nonzero W[2,2] (L = 3) & varying bond spaces in _apply_buffered" begin
        L = 3
        H = _make_u1_jordan_1D1_ham(ComplexF64, L, 3; seed = 4201)
        @test !MPSKit.isidentitylevel(H, 2) && !MPSKit.isemptylevel(H, 2)
        P = U1Space(0 => 1, 1 => 1)
        # Distinct virtual spaces across sites exercise non-matching space ping-pong fallback
        Vs = [
            U1Space(0 => 3, 1 => 4, 2 => 2),
            U1Space(0 => 2, 1 => 4, 2 => 3),
            U1Space(0 => 3, 1 => 3, 2 => 3),
        ]
        Random.seed!(4202)
        ψ = InfiniteMPS(randn, ComplexF64, fill(P, L), Vs; tol = 1.0e-12)

        old_lazy = MPSKit._E1_LAZY_TRANSFER_OUT[]
        try
            MPSKit._E1_LAZY_TRANSFER_OUT[] = false
            e_ref = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 8, tol = 1.0e-10)
            E_ref = expectation_value(ψ, H, e_ref)

            MPSKit._E1_LAZY_TRANSFER_OUT[] = true
            e_mem = environments(ψ, H, ψ; storage = MemoryStorage(), krylovdim = 8, tol = 1.0e-10)
            e_host = environments(ψ, H, ψ; storage = HostEnvStorage(), krylovdim = 8, tol = 1.0e-10)
            @test expectation_value(ψ, H, e_mem) == E_ref
            @test expectation_value(ψ, H, e_host) == E_ref
            for s in 1:L
                for lvl in 1:length(e_ref.GLs[s])
                    @test e_mem.GLs[s][lvl].data == e_ref.GLs[s][lvl].data
                    @test e_mem.GRs[s][lvl].data == e_ref.GRs[s][lvl].data
                    @test e_host.GLs[s][lvl].data == e_ref.GLs[s][lvl].data
                    @test e_host.GRs[s][lvl].data == e_ref.GRs[s][lvl].data
                end
            end

            # Direct `_apply_buffered` check with `BufferAllocator` (`outalloc = nothing` and `outalloc = buf`)
            diag, _ = MPSKit._diagonal_entries(H, 2)
            buf = TensorOperations.BufferAllocator()
            T_mat = TransferMatrix(ψ.AL, diag, ψ.AL; allocator = buf)
            v0 = copy(e_ref.GLs[1][2])
            MPSKit._E1_LAZY_TRANSFER_OUT[] = false
            y_ref = flip(T_mat)(v0)
            cp0 = MPSKit.allocator_checkpoint!(buf)
            y_scr_ref = copy(MPSKit.apply_into_scratch(flip(T_mat), v0, buf))
            MPSKit.allocator_reset!(buf, cp0)

            MPSKit._E1_LAZY_TRANSFER_OUT[] = true
            y_new = flip(T_mat)(v0)
            cp1 = MPSKit.allocator_checkpoint!(buf)
            y_scr_new = copy(MPSKit.apply_into_scratch(flip(T_mat), v0, buf))
            MPSKit.allocator_reset!(buf, cp1)
            @test y_new.data == y_ref.data
            @test y_scr_new.data == y_scr_ref.data
        finally
            MPSKit._E1_LAZY_TRANSFER_OUT[] = old_lazy
        end
    end

    _fast_tests || @testset "recalculate! passes release_retired = true for DiskStorage & HostEnvStorage{DiskStorage}" begin
        if MPSKit.REFCOUNTED_MMAP
            L = 3
            H = _make_jordan_1D1_ham(ComplexF64, L, 4; seed = 4301)
            Random.seed!(4302)
            ψ1 = InfiniteMPS(randn, ComplexF64, fill(ℂ^2, L), fill(ℂ^6, L); tol = 1.0e-10)
            ψ2 = InfiniteMPS(randn, ComplexF64, fill(ℂ^2, L), fill(ℂ^8, L); tol = 1.0e-10)
            dir = mktempdir()

            # DiskStorage: force initial buffer, then recalculate! at larger bond triggers compaction
            ed = environments(ψ1, H, ψ1; storage = DiskStorage(; dir, sizehint = 1024))
            @test isnothing(ed.storage.retired)
            recalculate!(ed, ψ2, H, ψ2)
            @test isnothing(ed.storage.retired)
            @test all(
                t -> all(b -> inbuffer(b, ed.storage.buffer), nonzero_values(t)),
                ed.GLs,
            )

            # HostEnvStorage{DiskStorage} via default auto rule when MPSKIT_ENV_DIR is set
            _withenv_config("MPSKIT_HOST_ENV_DISK" => nothing, "MPSKIT_ENV_DIR" => dir) do
                eh = environments(ψ1, H, ψ1; storage = HostEnvStorage())
                @test eh.storage isa HostEnvStorage{DiskStorage}
                @test isnothing(eh.storage.backing.retired)
                recalculate!(eh, ψ2, H, ψ2)
                @test isnothing(eh.storage.backing.retired)
                @test all(
                    t -> all(b -> inbuffer(b, eh.storage.backing.buffer), nonzero_values(t)),
                    eh.GLs,
                )
            end
        end
    end
end
