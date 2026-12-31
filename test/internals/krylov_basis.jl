println("
------------------------------
|   Storage Krylov basis     |
------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: MemoryStorage, DiskStorage, HostEnvStorage, MmapBasisSpec, HostStagedBasisSpec,
    MmapBasis, REFCOUNTED_MMAP, live_mappings, resolve_environment_solver,
    AdaptiveKrylov, _precision_integrator, BufferAllocator, ScratchOutputOperator
using TensorKit
using KrylovKit
using Accessors
using LinearAlgebra
using Random

const _fast_tests = @isdefined(fast_tests) ? fast_tests : false

struct _NoIndexNumVec{T <: Number} <: AbstractVector{T}
    n::Int
end
Base.size(x::_NoIndexNumVec) = (x.n,)
Base.getindex(::_NoIndexNumVec, ::Int) = error("scalar indexing forbidden")

struct _NoIndexDenseVec{T <: Number} <: DenseVector{T}
    n::Int
end
Base.size(x::_NoIndexDenseVec) = (x.n,)
Base.IndexStyle(::Type{<:_NoIndexDenseVec}) = IndexLinear()
Base.getindex(::_NoIndexDenseVec, ::Int) = error("scalar indexing forbidden")

struct _FakeDevBackend <: MPSKit.AbstractDeviceBackend end

struct _FakeDevDenseVec{T <: Number} <: DenseVector{T}
    n::Int
end
Base.size(x::_FakeDevDenseVec) = (x.n,)
Base.IndexStyle(::Type{<:_FakeDevDenseVec}) = IndexLinear()
Base.getindex(::_FakeDevDenseVec, ::Int) = error("scalar indexing forbidden")
MPSKit.device_backend(::Type{<:_FakeDevDenseVec}) = _FakeDevBackend()

@testset "Storage-driven Krylov basis" begin
    @testset "AdaptiveKrylov & _precision_integrator basis handling" begin
        spec = StridedBasisSpec()
        ak_def = AdaptiveKrylov(Float64)
        @test ak_def.basis === KrylovKit.KrylovDefaults.basis
        s_def = MPSKit.DynamicTols.adapt_solver(ak_def; g_global = 1e-4)
        @test s_def.basis === KrylovKit.KrylovDefaults.basis

        ak_custom = AdaptiveKrylov(Float64; basis = spec)
        @test ak_custom.basis === spec
        s_cold = MPSKit.DynamicTols.adapt_solver(ak_custom; g_global = 1e-4, decay_rate = 0.0)
        @test s_cold.basis === spec
        s_warm = MPSKit.DynamicTols.adapt_solver(ak_custom; g_global = 1e-4, g_local = 1e-3, decay_rate = 0.5)
        @test s_warm.basis === spec

        # Defaults.alg_eigsolve forwards `basis` in both adaptive and non-adaptive modes
        alg_nonadap = MPSKit.Defaults.alg_eigsolve(Float64; dynamic_tols = false, basis = spec)
        @test alg_nonadap.basis === spec
        alg_adap = MPSKit.Defaults.alg_eigsolve(Float64; adaptive = true, basis = spec)
        @test alg_adap isa AdaptiveKrylov
        @test alg_adap.basis === spec

        # Defaults.alg_linsolve forwards `basis` to GMRES (and ignores it for short-recurrence CG)
        alg_lin_gmres = MPSKit.Defaults.alg_linsolve(Float64; dynamic_tols = false, basis = spec)
        @test alg_lin_gmres isa GMRES
        @test alg_lin_gmres.basis === spec
        alg_lin_dyn = MPSKit.Defaults.alg_linsolve(Float64; basis = spec)
        @test alg_lin_dyn.alg.basis === spec
        alg_lin_cg = MPSKit.Defaults.alg_linsolve(Float64; isposdef = true, dynamic_tols = false, basis = spec)
        @test alg_lin_cg isa CG

        # Defaults.alg_environments defers krylovdim & basis when omitted, and forwards when set (M10, M6)
        alg_env_def = MPSKit.Defaults.alg_environments(Float64; dynamic_tols = false)
        @test !haskey(alg_env_def.kwargs, :basis)
        @test !haskey(alg_env_def.kwargs, :krylovdim)
        alg_env_explicit = MPSKit.Defaults.alg_environments(
            Float64; dynamic_tols = false, krylovdim = 12, basis = spec
        )
        @test alg_env_explicit.kwargs[:krylovdim] == 12
        @test alg_env_explicit.kwargs[:basis] === spec
        alg_env_dyn = MPSKit.Defaults.alg_environments(Float64; krylovdim = 12, basis = spec)
        @test alg_env_dyn.alg.kwargs[:krylovdim] == 12
        @test alg_env_dyn.alg.kwargs[:basis] === spec

        # HostStagedBasisSpec default pool_slots is 2 (single-vector live getindex bound)
        @test HostStagedBasisSpec().pool_slots == 2

        # M10: `basis` and `krylovdim` forward through `environment_alg` for all 3 methods
        H_ham = transverse_field_ising(; g = 1.5)
        ψ_inf = InfiniteMPS(ℂ^2, ℂ^4)
        alg_ham = MPSKit.environment_alg(ψ_inf, H_ham, ψ_inf; tol = 1e-10, krylovdim = 7, basis = spec)
        @test alg_ham isa GMRES
        @test alg_ham.krylovdim == 7
        @test alg_ham.basis === spec

        O_mpo = convert(InfiniteMPO, classical_ising())
        ψ_mpo = InfiniteMPS([ℂ^2], [ℂ^4])
        alg_mpo = MPSKit.environment_alg(ψ_mpo, O_mpo, ψ_mpo; tol = 1e-10, krylovdim = 9, basis = spec)
        @test alg_mpo isa Arnoldi
        @test alg_mpo.krylovdim == 9
        @test alg_mpo.basis === spec

        qp_inf = LeftGaugedQP(rand, ψ_mpo, ψ_mpo)
        alg_qp = MPSKit.environment_alg(qp_inf, O_mpo, qp_inf; tol = 1e-10, krylovdim = 11, basis = spec)
        @test alg_qp isa GMRES
        @test alg_qp.krylovdim == 11
        @test alg_qp.basis === spec

        # Precision-aware default `tol` in `environment_alg`: Float64/ComplexF64 stay bit-identical
        # (`Defaults.tol === 1e-10`), while Float32/ComplexF32 use `Defaults.default_tol(T)`.
        @test MPSKit.environment_alg(ψ_inf, H_ham, ψ_inf).tol === MPSKit.Defaults.tol
        @test MPSKit.environment_alg(ψ_mpo, O_mpo, ψ_mpo).tol === MPSKit.Defaults.tol
        @test MPSKit.environment_alg(qp_inf, O_mpo, qp_inf).tol === MPSKit.Defaults.tol
        H_ham32 = transverse_field_ising(ComplexF32; g = 1.5f0)
        ψ_inf32 = InfiniteMPS(rand, ComplexF32, [ℂ^2], [ℂ^4])
        @test MPSKit.environment_alg(ψ_inf32, H_ham32, ψ_inf32).tol == MPSKit.Defaults.default_tol(ComplexF32)
        @test MPSKit.environment_alg(ψ_inf32, H_ham32, ψ_inf32; tol = 1e-9).tol === 1e-9
        O_mpo32 = InfiniteMPO([TensorMap(ComplexF32.(O_mpo[1].data), space(O_mpo[1]))])
        @test MPSKit.environment_alg(ψ_inf32, O_mpo32, ψ_inf32).tol == MPSKit.Defaults.default_tol(ComplexF32)
        qp_inf32 = LeftGaugedQP(rand, ψ_inf32, ψ_inf32)
        @test MPSKit.environment_alg(qp_inf32, O_mpo32, qp_inf32).tol == MPSKit.Defaults.default_tol(ComplexF32)

        # KrylovKit.release! on CPU TensorMap stays a no-op and preserves data verbatim
        t_cpu_rel = randn(MersenneTwister(99), ComplexF64, ℂ^4 ⊗ ℂ^2 ← ℂ^4)
        t_cpu_copy = copy(t_cpu_rel)
        @test KrylovKit.release!(t_cpu_rel) === nothing
        @test t_cpu_rel == t_cpu_copy

        # Precedence: explicit basis > MPSKIT_KRYLOV_BASIS_STORAGE > default (CPU stays Orthonormal)
        alg_env_def_cpu = resolve_environment_solver(alg_env_def, ψ_inf, H_ham, ψ_inf; storage = MemoryStorage())
        @test alg_env_def_cpu.basis isa KrylovKit.OrthonormalBasisSpec
        @test alg_env_def_cpu.krylovdim <= MPSKit.Defaults.krylovdim

        # Device basis env-var validation & preference parsing (including whitespace-only string)
        for (raw, expected) in (
                ("strided", :strided), (" STRIDED ", :strided),
                ("orthonormal", :orthonormal), (" Orthonormal ", :orthonormal),
                ("   ", :orthonormal),
            )
            withenv_config("MPSKIT_DEVICE_KRYLOV_BASIS" => raw) do
                @test MPSKit.Defaults.device_krylov_basis_kind() === expected
            end
        end

        # Check MPSKIT_KRYLOV_BASIS_STORAGE=auto (new default) & _should_host_stage_basis decision fn
        withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => nothing, "MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => nothing) do
            prev_mode = MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[]
            prev_frac = MPSKit.Defaults.KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[]
            MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = nothing
            MPSKit.Defaults.KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[] = nothing
            try
                @test MPSKit.Defaults.krylov_basis_storage_mode() === :auto
                @test MPSKit.Defaults.krylov_basis_storage() === false
                @test MPSKit.Defaults.krylov_basis_host_fraction() == 0.35
            finally
                MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = prev_mode
                MPSKit.Defaults.KRYLOV_BASIS_HOST_FRACTION_PREFERENCE[] = prev_frac
            end
        end
        for (raw, expected) in (("auto", :auto), (" AUTO ", :auto), ("disk", :disk), (" DISK ", :disk), ("1", :on), ("true", :on), ("0", :off), ("false", :off))
            withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => raw) do
                @test MPSKit.Defaults.krylov_basis_storage_mode() === expected
            end
        end
        for (raw, expected) in (("0", 0.0), ("0.25", 0.25), (" 0.5 ", 0.5), ("Inf", Inf))
            withenv_config("MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => raw) do
                @test MPSKit.Defaults.krylov_basis_host_fraction() == expected
            end
            withenv_config("MPSKIT_KRYLOV_BASIS_RAM_FRACTION" => raw) do
                @test MPSKit.Defaults.krylov_basis_ram_fraction() == expected
            end
        end
        for bad in ("-0.1", "NaN", "abc")
            withenv_config("MPSKIT_KRYLOV_BASIS_HOST_FRACTION" => bad) do
                @test_throws ArgumentError MPSKit.Defaults.krylov_basis_host_fraction()
            end
            withenv_config("MPSKIT_KRYLOV_BASIS_RAM_FRACTION" => bad) do
                @test_throws ArgumentError MPSKit.Defaults.krylov_basis_ram_fraction()
            end
        end
        @test_throws ArgumentError MPSKit.Defaults.set_krylov_basis_host_fraction!(-0.2)
        @test_throws ArgumentError MPSKit.Defaults.set_krylov_basis_host_fraction!(NaN)
        @test_throws ArgumentError MPSKit.Defaults.set_krylov_basis_ram_fraction!(-0.2)
        @test_throws ArgumentError MPSKit.Defaults.set_krylov_basis_ram_fraction!(NaN)

        # HostStagedBasisSpec disk/orth/chunk_bytes validation
        sp_disk = HostStagedBasisSpec(; disk = true, dir = "/tmp/hs_test", orth = :device, chunk_bytes = 1024)
        @test sp_disk.disk === true && sp_disk.dir == "/tmp/hs_test" && sp_disk.orth === :device && sp_disk.chunk_bytes == 1024
        @test_throws ArgumentError HostStagedBasisSpec(; orth = :bogus)
        @test_throws ArgumentError HostStagedBasisSpec(; chunk_bytes = -1)

        # Unit test 3-tier _select_krylov_basis_tier and _should_host_stage_basis with mocked sizes
        @test MPSKit._select_krylov_basis_tier(:off, 10, 10^12, 10^9, 0.0) === :device
        @test MPSKit._select_krylov_basis_tier(:on, 10, 1, 10^12, 0.35) === :host_ram
        @test MPSKit._select_krylov_basis_tier(:disk, 10, 1, 10^12, 0.35) === :host_disk
        # Tier 1: fits VRAM -> :device
        @test MPSKit._select_krylov_basis_tier(:auto, 10, 100_000_000, 10_000_000_000, 0.35; free_ram_bytes = 10^12, ram_fraction = 0.5, env_dir_set = true) === :device
        # Tier 2: overflows VRAM, fits RAM -> :host_ram
        @test MPSKit._select_krylov_basis_tier(:auto, 10, 400_000_000, 10_000_000_000, 0.35; free_ram_bytes = 20_000_000_000, ram_fraction = 0.5, env_dir_set = true) === :host_ram
        # Tier 3: overflows VRAM & RAM, env_dir set -> :host_disk; unset -> :host_ram_warn
        @test MPSKit._select_krylov_basis_tier(:auto, 10, 400_000_000, 10_000_000_000, 0.35; free_ram_bytes = 5_000_000_000, ram_fraction = 0.5, env_dir_set = true) === :host_disk
        @test MPSKit._select_krylov_basis_tier(:auto, 10, 400_000_000, 10_000_000_000, 0.35; free_ram_bytes = 5_000_000_000, ram_fraction = 0.5, env_dir_set = false) === :host_ram_warn
        # Disk-backed envs tighten RAM threshold from 0.5 to 0.35 (12*0.4=4.8 GB > 0.35*12=4.2 GB, <= 0.5*12=6.0 GB)
        @test MPSKit._select_krylov_basis_tier(:auto, 10, 400_000_000, 10_000_000_000, 0.35; free_ram_bytes = 12_000_000_000, ram_fraction = 0.5, env_dir_set = true, env_is_disk = false) === :host_ram
        @test MPSKit._select_krylov_basis_tier(:auto, 10, 400_000_000, 10_000_000_000, 0.35; free_ram_bytes = 12_000_000_000, ram_fraction = 0.5, env_dir_set = true, env_is_disk = true) === :host_disk
        # (krylovdim + 1) * v > frac * free_vram
        @test MPSKit._should_host_stage_basis(:on, 10, 1, 10^12, 0.35) === true
        @test MPSKit._should_host_stage_basis(:off, 10, 10^12, 10^9, 0.0) === false
        @test MPSKit._should_host_stage_basis(:auto, 10, 100_000_000, 10_000_000_000, 0.35) === false # 1.1 GB <= 3.5 GB
        @test MPSKit._should_host_stage_basis(:auto, 10, 400_000_000, 10_000_000_000, 0.35) === true  # 4.4 GB > 3.5 GB
        @test MPSKit._should_host_stage_basis(:auto, 10, 1, 10_000_000_000, 0.0) === true              # frac=0 always host-stage
        @test MPSKit._should_host_stage_basis(:auto, 10, 10^12, 10^9, Inf) === false                   # frac=Inf never host-stage
        @test MPSKit._should_host_stage_basis(:auto, 10, 10^12, nothing, 0.35) === false               # unknown VRAM -> safe false
        @test MPSKit._should_host_stage_basis(:auto, 10, 0, 10^9, 0.35) === false
        @test MPSKit._should_host_stage_basis(:auto, 0, 10^9, 10^9, 0.35) === false
        # E14: (krylovdim + 2) * v plus GL/GR (2v) + transfer temp (4v) headroom
        # K=8, v=2 GB, free=62 GB, frac=0.35:
        #   basis = 10*2 = 20 GB, headroom = 6*2 = 12 GB, eff_free = 50 GB, 0.35*50 = 17.5 GB -> host-staged
        @test MPSKit._select_krylov_basis_tier(:auto, 8, 2_000_000_000, 62_000_000_000, 0.35; free_ram_bytes = 10^12) === :host_ram
        # K=8, v=1.5 GB, free=62 GB, frac=0.35:
        #   basis = 15 GB, headroom = 9 GB, eff_free = 53 GB, 0.35*53 = 18.55 GB -> device
        @test MPSKit._select_krylov_basis_tier(:auto, 8, 1_500_000_000, 62_000_000_000, 0.35; free_ram_bytes = 10^12) === :device
        # Without headroom (env_reserve=0, transfer_temp=0), 20 GB <= 0.35*62 = 21.7 GB -> device
        @test MPSKit._select_krylov_basis_tier(:auto, 8, 2_000_000_000, 62_000_000_000, 0.35; env_reserve_bytes = 0, transfer_temp_bytes = 0) === :device
        # a9-scale: K=8, v=4.74 GB, free=80 GB -> host-staged
        @test MPSKit._select_krylov_basis_tier(:auto, 8, 4_740_000_000, 80_000_000_000, 0.35; free_ram_bytes = 10^12) === :host_ram
        # `_krylov_basis_reserved_bytes` and task-local reservation helper
        @test MPSKit._krylov_basis_reserved_bytes() == 0
        @test MPSKit._krylov_basis_reserved_bytes(8, 1000) == 10_000
        @test MPSKit._krylov_basis_reserved_bytes(8, 1000; tier = :host_ram, pool_slots = 2) == 2_000
        @test MPSKit._krylov_basis_reserved_bytes(0, 1000) == 0
        @test MPSKit._krylov_basis_reserved_bytes(8, 0) == 0
        @test MPSKit._krylov_basis_reserved_bytes(GMRES(; krylovdim = 8), 1000) == 10_000
        @test MPSKit._krylov_basis_reserved_bytes(GMRES(; krylovdim = 8, basis = HostStagedBasisSpec(; pool_slots = 3)), 1000) == 3_000
        @test MPSKit._with_krylov_basis_reservation(12_345) do
            MPSKit._krylov_basis_reserved_bytes()
        end == 12_345
        @test MPSKit._krylov_basis_reserved_bytes() == 0

        # MPSKIT_KRYLOV_BASIS_POOL_SLOTS validation & HostEnvStorage forwarding
        withenv_config("MPSKIT_KRYLOV_BASIS_POOL_SLOTS" => nothing) do
            prev_ps_pref = MPSKit.Defaults.KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[]
            MPSKit.Defaults.KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[] = nothing
            try
                @test MPSKit.Defaults.krylov_basis_pool_slots() == 2
            finally
                MPSKit.Defaults.KRYLOV_BASIS_POOL_SLOTS_PREFERENCE[] = prev_ps_pref
            end
        end
        for (raw, expected) in (("2", 2), (" 4 ", 4), ("8", 8))
            withenv_config("MPSKIT_KRYLOV_BASIS_POOL_SLOTS" => raw) do
                @test MPSKit.Defaults.krylov_basis_pool_slots() == expected
            end
        end
        for bad in ("0", "1", "-2", "abc", "3.5", "true")
            withenv_config("MPSKIT_KRYLOV_BASIS_POOL_SLOTS" => bad) do
                @test_throws ArgumentError MPSKit.Defaults.krylov_basis_pool_slots()
            end
        end
        @test_throws ArgumentError MPSKit.Defaults.set_krylov_basis_pool_slots!(1)
        @test_throws ArgumentError MPSKit.Defaults.set_krylov_basis_pool_slots!(0)
        if REFCOUNTED_MMAP
            withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1", "MPSKIT_KRYLOV_BASIS_POOL_SLOTS" => "4") do
                mktempdir() do ps_dir
                    hs_cpu = HostEnvStorage(; disk = true, dir = ps_dir, threshold = 123, fallback = false)
                    s_hs_cpu = resolve_environment_solver(
                        MPSKit.Defaults.alg_environments(), ψ_inf, H_ham, ψ_inf; storage = hs_cpu
                    )
                    @test s_hs_cpu.basis isa MmapBasisSpec
                    @test s_hs_cpu.basis.threshold == 123
                    @test s_hs_cpu.basis.fallback == false
                end
            end
        end
        withenv_config("MPSKIT_DEVICE_KRYLOV_BASIS" => "invalid") do
            @test_throws ArgumentError MPSKit.Defaults.device_krylov_basis_kind()
        end
        @test_throws ArgumentError MPSKit.Defaults.set_device_krylov_basis!(:bogus)

        withenv_config("MPSKIT_STRIDED_BASIS_CHUNK_COLS" => nothing) do
            prev_cc = MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[]
            MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = nothing
            try
                @test MPSKit.Defaults.strided_basis_chunk_cols() == 1
                withenv_config("MPSKIT_STRIDED_BASIS_CHUNK_COLS" => "0") do
                    @test MPSKit.Defaults.strided_basis_chunk_cols() == 0
                end
                withenv_config("MPSKIT_STRIDED_BASIS_CHUNK_COLS" => "3") do
                    @test MPSKit.Defaults.strided_basis_chunk_cols() == 3
                end
                withenv_config("MPSKIT_STRIDED_BASIS_CHUNK_COLS" => "-1") do
                    @test_throws ArgumentError MPSKit.Defaults.strided_basis_chunk_cols()
                end
                withenv_config("MPSKIT_STRIDED_BASIS_CHUNK_COLS" => "abc") do
                    @test_throws ArgumentError MPSKit.Defaults.strided_basis_chunk_cols()
                end
            finally
                MPSKit.Defaults.STRIDED_BASIS_CHUNK_COLS_PREFERENCE[] = prev_cc
            end
        end
        @test_throws ArgumentError MPSKit.Defaults.set_strided_basis_chunk_cols!(-1)

        # #4 regression: environments(...; basis = OrthonormalBasisSpec()) and
        # recalculate!(...; basis = OrthonormalBasisSpec()) must NOT be clobbered by
        # MPSKIT_KRYLOV_BASIS_STORAGE=1 (double resolve_environment_solver bug).
        if REFCOUNTED_MMAP
            withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
                tmp_dir = mktempdir()
                try
                    ds = DiskStorage(; dir = tmp_dir, threshold = 0)
                    s_disk_exp = resolve_environment_solver(
                        MPSKit.Defaults.alg_environments(; basis = KrylovKit.OrthonormalBasisSpec()),
                        ψ_inf, H_ham, ψ_inf; storage = ds,
                    )
                    @test s_disk_exp.basis isa KrylovKit.OrthonormalBasisSpec
                    s_disk_def = resolve_environment_solver(
                        MPSKit.Defaults.alg_environments(),
                        ψ_inf, H_ham, ψ_inf; storage = ds,
                    )
                    @test s_disk_def.basis isa MmapBasisSpec
                    # Also exercise environments(...) and recalculate!(...) end-to-end with explicit basis
                    envs_d = environments(
                        ψ_inf, H_ham, ψ_inf; storage = ds, basis = KrylovKit.OrthonormalBasisSpec()
                    )
                    @test MPSKit.issamespace(envs_d, ψ_inf, H_ham, ψ_inf)
                    MPSKit.recalculate!(
                        envs_d, ψ_inf, H_ham, ψ_inf; basis = KrylovKit.OrthonormalBasisSpec()
                    )
                    @test MPSKit.issamespace(envs_d, ψ_inf, H_ham, ψ_inf)
                    # Direct single-resolve check using the exact DefaultAlgorithm path used by
                    # environments(...) / recalculate!(...) kwargs overloads
                    da_exp = MPSKit.DefaultAlgorithm(; basis = KrylovKit.OrthonormalBasisSpec())
                    r_exp = resolve_environment_solver(da_exp, ψ_inf, H_ham, ψ_inf; storage = ds)
                    @test r_exp.basis isa KrylovKit.OrthonormalBasisSpec
                    # Contrast: feeding an already-resolved OrthonormalBasis GMRES into a second resolve clobbers it
                    r_double = resolve_environment_solver(r_exp, ψ_inf, H_ham, ψ_inf; storage = ds)
                    @test r_double.basis isa MmapBasisSpec
                finally
                    rm(tmp_dir; recursive = true, force = true)
                end
            end
        end

        # #2 canonical _tensor_aliases_data & _free_non_aliasing_gpu_tensor! (CPU checks)
        v_a = ones(ComplexF64, 8)
        v_b = ones(ComplexF64, 8)
        v_a_view = view(v_a, 1:8)
        t_a = TensorMap(v_a, ℂ^2 ⊗ ℂ^2 ← ℂ^2)
        t_a_alias = TensorMap(v_a, ℂ^2 ⊗ ℂ^2 ← ℂ^2)
        t_b = TensorMap(v_b, ℂ^2 ⊗ ℂ^2 ← ℂ^2)
        @test MPSKit._tensor_aliases_data(t_a, t_a)
        @test MPSKit._tensor_aliases_data(t_a, t_a_alias)
        @test MPSKit._tensor_aliases_data(v_a, v_a_view)
        @test MPSKit._tensor_aliases_data(t_a', t_a)
        @test MPSKit._tensor_aliases_data([t_b, t_a], t_a_alias)
        @test MPSKit._tensor_aliases_data((t_b, t_a), t_a_alias)
        @test MPSKit._tensor_aliases_data(t_a, (t_b, t_a_alias))
        @test !MPSKit._tensor_aliases_data((t_b,), t_a)
        @test !MPSKit._tensor_aliases_data([t_b], t_a)
        @test !MPSKit._tensor_aliases_data(t_a, t_b)
        @test !MPSKit._tensor_aliases_data(nothing, t_a)
        @test MPSKit._is_freed(view(v_a, 1:4)) == false
        @test MPSKit._has_device_storage(view(v_a, 1:4)) == false
        @test MPSKit._has_device_storage(reshape(v_a, 2, 4)) == false
        @test MPSKit._has_device_storage(v_a') == false
        @test MPSKit._has_device_storage(transpose(v_a)) == false
        m_a = reshape(v_a, 2, 4)
        @test MPSKit._has_device_storage(view(m_a, 1:2, 1:2)) == false
        @test MPSKit._has_device_storage(m_a') == false
        @test MPSKit._has_device_storage(transpose(m_a)) == false
        @test MPSKit._has_device_storage(reshape(m_a, 8)) == false
        @test MPSKit._has_device_storage(view([t_a, t_b], 1:1)) == false
        # Non-Array numeric AbstractVector must dispatch to AbstractVector{<:Number} without indexing
        no_idx = _NoIndexNumVec{ComplexF64}(4)
        no_idx_dense = _NoIndexDenseVec{ComplexF64}(4)
        @test MPSKit._has_device_storage(no_idx) == false
        @test MPSKit._has_device_storage(view(no_idx, 1:2)) == false
        @test MPSKit._has_device_storage(reshape(no_idx, 2, 2)) == false
        @test MPSKit._has_device_storage(no_idx') == false
        @test MPSKit._has_device_storage((no_idx,)) == false
        @test MPSKit._has_device_storage([no_idx]) == false
        @test MPSKit._has_device_storage(TensorKit.DiagonalTensorMap(no_idx_dense, ℂ^4)) == false
        # Regression test: DiagonalTensorMap forwards device_backend & _is_device_tensor to .data
        d_cpu_arr = TensorKit.DiagonalTensorMap(ones(Float64, 4), ℂ^4)
        @test MPSKit.device_backend(d_cpu_arr) === MPSKit.HostBackend()
        @test MPSKit._is_device_tensor(d_cpu_arr) === false
        @test MPSKit._is_device_tensor(d_cpu_arr) == MPSKit._has_device_storage(d_cpu_arr.data)
        d_fake_dev = TensorKit.DiagonalTensorMap(_FakeDevDenseVec{Float64}(4), ℂ^4)
        @test MPSKit.device_backend(d_fake_dev) === _FakeDevBackend()
        @test MPSKit.device_backend(d_fake_dev) !== MPSKit.HostBackend()
        @test MPSKit._is_device_tensor(d_fake_dev) === true
        @test MPSKit._is_device_tensor(d_fake_dev) == MPSKit._has_device_storage(d_fake_dev.data)
        @test MPSKit._collect_unprotected_tensors!(Any[], [[t_a, nothing], t_b], (t_a,)) == Any[t_b]
        MPSKit._free_non_aliasing_gpu_tensor!([t_a, t_b], t_a) # no-op on CPU, must not throw
        alloc_free_cpu(t, p) = @allocated MPSKit._free_non_aliasing_gpu_tensor!(t, p)
        alloc_free_cpu(t_a, t_b) # warmup
        @test alloc_free_cpu(t_a, t_b) == 0
        alloc_free_cpu(t_a', t_b) # warmup
        @test alloc_free_cpu(t_a', t_b) == 0
        ts_cpu = [t_a, t_b]
        alloc_free_cpu(ts_cpu, t_a) # warmup
        @test alloc_free_cpu(ts_cpu, t_a) == 0
        alloc_free_cpu(nothing, t_a) # warmup
        @test alloc_free_cpu(nothing, t_a) == 0

        # M12: `release_environments!` empties slots, makes `issamespace` false, is idempotent,
        # and `recalculate!` cleanly repopulates the released environments.
        envs_rel = environments(ψ_inf, H_ham, ψ_inf; storage = MemoryStorage())
        @test MPSKit.issamespace(envs_rel, ψ_inf, H_ham, ψ_inf)
        MPSKit.release_environments!(envs_rel)
        @test isempty(parent(envs_rel.GLs)) && isempty(parent(envs_rel.GRs))
        @test !MPSKit.issamespace(envs_rel, ψ_inf, H_ham, ψ_inf)
        @test_throws ArgumentError("environments have been released (e.g. by release_environments! or changebonds envs_policy=:none); call recalculate!(envs, ψ, H, ψ) first") leftenv(envs_rel, 1, ψ_inf)
        @test_throws ArgumentError("environments have been released (e.g. by release_environments! or changebonds envs_policy=:none); call recalculate!(envs, ψ, H, ψ) first") rightenv(envs_rel, 1, ψ_inf)
        @test_throws ArgumentError("environments have been released (e.g. by release_environments! or changebonds envs_policy=:none); call recalculate!(envs, ψ, H, ψ) first") MPSKit.transfer_leftenv!(envs_rel, ψ_inf, H_ham, ψ_inf, 1)
        @test_throws ArgumentError("environments have been released (e.g. by release_environments! or changebonds envs_policy=:none); call recalculate!(envs, ψ, H, ψ) first") MPSKit.transfer_rightenv!(envs_rel, ψ_inf, H_ham, ψ_inf, 1)
        MPSKit.release_environments!(envs_rel) # idempotent
        MPSKit.recalculate!(envs_rel, ψ_inf, H_ham, ψ_inf)
        @test MPSKit.issamespace(envs_rel, ψ_inf, H_ham, ψ_inf)
        @test leftenv(envs_rel, 1, ψ_inf) isa MPSKit.GenericMPSTensor
        @test MPSKit.issamespace(nothing, ψ_inf, H_ham, ψ_inf) === true
        if REFCOUNTED_MMAP
            empty_mpo_envs = MPSKit.InfiniteEnvironments(
                PeriodicVector(eltype(envs_rel.GLs)[]),
                PeriodicVector(eltype(envs_rel.GRs)[]),
                DiskStorage(),
                MPSKit.EnvironmentScratch(),
            )
            mem_empty = MPSKit.memory_environments(empty_mpo_envs)
            @test eltype(mem_empty.GLs) === eltype(envs_rel.GLs)
            @test eltype(mem_empty.GRs) === eltype(envs_rel.GRs)
            @test isempty(parent(mem_empty.GLs)) && isempty(parent(mem_empty.GRs))
        end

        # `_precision_integrator` clamps default tol even when a custom basis spec is attached
        t32 = randn(ComplexF32, ℂ^2 ← ℂ^2)
        base_int = MPSKit.Defaults.alg_expsolve(; ishermitian = true)
        custom_int = Accessors.@set base_int.basis = spec
        clamped = _precision_integrator(custom_int, t32)
        @test clamped.basis === spec
        @test clamped.tol >= MPSKit.Defaults.default_tol(Float32)

        # Explicit non-default tol is preserved untouched
        user_int = Lanczos(; tol = 1e-9, basis = spec)
        @test _precision_integrator(user_int, t32) === user_int
    end

    @testset "resolve_environment_solver storage selection & user-basis preservation" begin
        H = transverse_field_ising(; g = 1.5)
        ψ = InfiniteMPS(ℂ^2, ℂ^4)

        alg_def = MPSKit.Defaults.alg_environments()
        s_mem = resolve_environment_solver(alg_def, ψ, H, ψ; storage = MemoryStorage())
        @test s_mem.basis isa KrylovKit.OrthonormalBasisSpec

        if REFCOUNTED_MMAP
            mktempdir() do dir
                ds = DiskStorage(; dir, threshold = 0, fallback = true)

                # Default (:auto): CPU DiskStorage stays on OrthonormalBasisSpec
                withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => nothing) do
                    prev_pref = MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[]
                    MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = nothing
                    try
                        @test MPSKit.Defaults.krylov_basis_storage_mode() === :auto
                        @test !MPSKit.Defaults.krylov_basis_storage()
                        s_default = resolve_environment_solver(alg_def, ψ, H, ψ; storage = ds)
                        @test s_default.basis isa KrylovKit.OrthonormalBasisSpec
                    finally
                        MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = prev_pref
                    end
                end

                # Toggle on via env var: DiskStorage -> MmapBasisSpec, failed DiskStorage -> default
                withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
                    @test MPSKit.Defaults.krylov_basis_storage()
                    s_disk = resolve_environment_solver(alg_def, ψ, H, ψ; storage = ds)
                    @test s_disk.basis isa MmapBasisSpec
                    @test s_disk.basis.dir == dir
                    @test s_disk.basis.threshold == 0
                    @test s_disk.basis.fallback == true

                    # Failed DiskStorage stays on OrthonormalBasisSpec
                    ds_failed = DiskStorage(; dir, threshold = 0, fallback = true)
                    ds_failed.failed = true
                    s_failed = resolve_environment_solver(alg_def, ψ, H, ψ; storage = ds_failed)
                    @test s_failed.basis isa KrylovKit.OrthonormalBasisSpec

                    # HostEnvStorage on CPU delegates to backing storage
                    hs_disk = HostEnvStorage(ds)
                    s_hs_disk = resolve_environment_solver(alg_def, ψ, H, ψ; storage = hs_disk)
                    @test s_hs_disk.basis isa MmapBasisSpec

                    hs_mem = HostEnvStorage(MemoryStorage())
                    s_hs_mem = resolve_environment_solver(alg_def, ψ, H, ψ; storage = hs_mem)
                    @test s_hs_mem.basis isa KrylovKit.OrthonormalBasisSpec

                    # Explicit user basis MUST be preserved even with DiskStorage + toggle on
                    user_alg = GMRES(; tol = 1e-10, krylovdim = 12, basis = StridedBasisSpec())
                    s_user = resolve_environment_solver(user_alg, ψ, H, ψ; storage = ds)
                    @test s_user.basis === StridedBasisSpec()
                end

                # Env var and preference value parsing (:auto / Bool / String forms)
                for (raw, expected) in (
                        ("true", true), (" TRUE ", true), ("1", true), (" 1 ", true),
                        ("yes", true), ("On", true),
                        ("false", false), (" FaLsE ", false), ("0", false), (" 0 ", false),
                        ("no", false), ("OFF", false),
                        ("auto", false),
                    )
                    withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => raw) do
                        @test MPSKit.Defaults.krylov_basis_storage() === expected
                    end
                end
                for (raw, expected) in (
                        ("true", true), (" TRUE ", true), ("1", true), (" 1 ", true),
                        ("yes", true), ("On", true),
                        ("false", false), (" FaLsE ", false), ("0", false), (" 0 ", false),
                        ("no", false), ("OFF", false),
                    )
                    @test MPSKit.Defaults._parse_bool_setting(raw, "test") === expected
                end
                @test MPSKit.Defaults._parse_bool_setting(true, "test") === true
                @test MPSKit.Defaults._parse_bool_setting(false, "test") === false
                for bad in ("maybe", "2", "invalid")
                    withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => bad) do
                        @test_throws ArgumentError MPSKit.Defaults.krylov_basis_storage()
                    end
                    @test_throws ArgumentError MPSKit.Defaults._parse_bool_setting(bad, "test")
                end
                @test_throws ArgumentError MPSKit.Defaults._parse_bool_setting("", "test")
                @test_throws ArgumentError MPSKit.Defaults._parse_bool_setting(1, "test")

                # End-to-end preference loading via LocalPreferences.toml (String & invalid values)
                mktempdir() do prefdir
                    prev_proj = Base.ACTIVE_PROJECT[]
                    prev_pref = MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[]
                    try
                        write(
                            joinpath(prefdir, "Project.toml"),
                            "name = \"MPSKitPrefTest\"\n[deps]\nMPSKit = \"bb1c41ca-d63c-52ed-829e-0820dda26502\"\n",
                        )
                        Base.ACTIVE_PROJECT[] = joinpath(prefdir, "Project.toml")
                        withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => nothing) do
                            for (toml_val, expected) in (
                                    ("true", true), ("\" TRUE \"", true), ("\"1\"", true),
                                    ("false", false), ("\" False \"", false), ("\"0\"", false),
                                    ("\"auto\"", false),
                                )
                                write(
                                    joinpath(prefdir, "LocalPreferences.toml"),
                                    "[MPSKit]\nkrylov_basis_storage = $toml_val\n",
                                )
                                MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = nothing
                                @test MPSKit.Defaults.krylov_basis_storage() === expected
                            end
                            write(
                                joinpath(prefdir, "LocalPreferences.toml"),
                                "[MPSKit]\nkrylov_basis_storage = \"maybe\"\n",
                            )
                            MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = nothing
                            @test_throws ArgumentError MPSKit.Defaults.krylov_basis_storage()
                        end
                    finally
                        Base.ACTIVE_PROJECT[] = prev_proj
                        MPSKit.Defaults.KRYLOV_BASIS_STORAGE_PREFERENCE[] = prev_pref
                    end
                end
            end
        end
    end

    @testset "ScratchOutputOperator + StridedBasisSpec" begin
        rng = MersenneTwister(4242)
        L = 4
        H = heisenberg_XXX(ComplexF64, Trivial; spin = 1 // 2, L)
        H_mpo = FiniteMPO(H)
        ψ = FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^6)
        envs = environments(ψ, H_mpo, ψ; storage = MemoryStorage())
        buf = BufferAllocator()
        Hc = MPSKit.C_hamiltonian(2, ψ, H_mpo, ψ, envs; allocator = buf)
        c0 = copy(ψ.C[2])

        alg_ref = Lanczos(; tol = 1e-10, krylovdim = 10, maxiter = 5)
        alg_strided = Lanczos(; tol = 1e-10, krylovdim = 10, maxiter = 5, basis = StridedBasisSpec())

        vals_ref, vecs_ref, info_ref = eigsolve(Hc, c0, 1, :SR, alg_ref)
        vals_str, vecs_str, info_str = eigsolve(Hc, c0, 1, :SR, alg_strided)
        @test info_ref.converged >= 1 && info_str.converged >= 1
        @test vals_str[1] ≈ vals_ref[1] rtol = 1e-9
        @test !MPSKit.in_scratch(vecs_str[1], buf)

        # Also test direct ScratchOutputOperator invocation with StridedBasisSpec
        S_op = ScratchOutputOperator(Hc, buf, 12)
        vals_s, vecs_s, info_s = eigsolve(S_op, c0, 1, :SR, alg_strided)
        @test info_s.converged >= 1
        @test vals_s[1] ≈ vals_ref[1] rtol = 1e-9
    end

    if REFCOUNTED_MMAP
        @testset "MmapBasis primitives (plain Vector), ENOSPC/fallback & live_mappings GC" begin
            GC.gc(true)
            base_mappings = live_mappings()

            mktempdir() do dir
                spec = MmapBasisSpec(; dir, threshold = 0, fallback = false)
                v = randn(ComplexF64, 32)
                let
                    b = KrylovKit.allocate_basis(spec, v, 8)
                    @test b isa MmapBasis
                    @test length(b) == 0
                    @test live_mappings() > base_mappings

                    push!(b, v)
                    @test length(b) == 1
                    @test b[1] ≈ v

                    @static if VERSION >= v"1.11"
                        @test Base.memoryrefoffset(b[1].ref) == 1
                    end

                    v2 = randn(ComplexF64, 32)
                    push!(b, v2)
                    @test length(b) == 2
                    @test b[2] ≈ v2

                    # basistransform! allocates preallocated mmap buf and preserves length(b)
                    U = ComplexF64[1.0 0.0; 0.0 1.0]
                    KrylovKit.basistransform!(b, U)
                    @test length(b) == 2
                    @test b.buf_storage !== nothing
                    @test b[1] ≈ v
                    @test b[2] ≈ v2

                    # pop! copies out an owned vector (not aliasing mmap)
                    popped = pop!(b)
                    @test popped ≈ v2
                    @test length(b) == 1
                    b[1] = zerovector(v)
                    @test popped ≈ v2

                    # copy_basis produces independent mmap backing
                    bcopy = KrylovKit.copy_basis(b)
                    @test bcopy isa MmapBasis
                    @test bcopy.storage !== b.storage
                    @test length(bcopy) == 1

                    # eigsolve & linsolve with MmapBasisSpec on plain Vector
                    rng_m = MersenneTwister(1234)
                    A = randn(rng_m, ComplexF64, 32, 32)
                    A = (A + A') / 2
                    x0 = randn(rng_m, ComplexF64, 32)
                    alg_ref = Lanczos(; tol = 1e-10, krylovdim = 12, maxiter = 50)
                    alg_mm = Lanczos(; tol = 1e-10, krylovdim = 12, maxiter = 50, basis = spec)
                    vals_r, _, info_r = eigsolve(A, x0, 2, :SR, alg_ref)
                    vals_m, _, info_m = eigsolve(A, x0, 2, :SR, alg_mm)
                    @test info_r.converged >= 2 && info_m.converged >= 2
                    @test vals_m[1] ≈ vals_r[1] rtol = 1e-9
                    @test vals_m[2] ≈ vals_r[2] rtol = 1e-9
                end
            end

            GC.gc(true)
            GC.gc(true)
            @test live_mappings() == base_mappings

            # Threshold fallback: huge threshold returns OrthonormalBasis
            mktempdir() do dir
                spec_big = MmapBasisSpec(; dir, threshold = 10^12, fallback = false)
                v = randn(ComplexF64, 16)
                b = KrylovKit.allocate_basis(spec_big, v, 4)
                @test b isa KrylovKit.OrthonormalBasis
            end

            # ENOSPC / unwritable dir fallback: simulate with a read-only directory
            mktempdir() do parent_dir
                ro_dir = joinpath(parent_dir, "readonly_dir")
                mkdir(ro_dir)
                chmod(ro_dir, 0o555)
                try
                    spec_fb = MmapBasisSpec(; dir = ro_dir, threshold = 0, fallback = true)
                    v = randn(ComplexF64, 16)
                    # Only test if current user is not root (root ignores 0o555)
                    if ccall(:geteuid, UInt32, ()) != 0
                        b = @test_logs (:warn, r"could not allocate preallocated mmap Krylov basis") KrylovKit.allocate_basis(spec_fb, v, 4)
                        @test b isa KrylovKit.OrthonormalBasis
                    end
                finally
                    chmod(ro_dir, 0o755)
                end
            end

            # `_copy_mmap_basis` / `deepcopy` ENOSPC/SystemError fallback must preserve typeof(b)
            mktempdir() do parent_dir
                copy_dir = joinpath(parent_dir, "copy_dir")
                mkdir(copy_dir)
                let
                    spec_fb = MmapBasisSpec(; dir = copy_dir, threshold = 0, fallback = true)
                    v1 = randn(ComplexF64, 16)
                    v2 = randn(ComplexF64, 16)
                    b = KrylovKit.allocate_basis(spec_fb, v1, 6)
                    @test b isa MmapBasis
                    push!(b, v1)
                    push!(b, v2)
                    after_b_mappings = live_mappings()

                    # Replace directory with a regular file so subsequent mmap allocations fail (even as root)
                    rm(copy_dir; recursive = true)
                    write(copy_dir, "")

                    bcopy = @test_logs (:warn, r"falling back to heap-backed MmapBasis") KrylovKit.copy_basis(b)
                    @test typeof(bcopy) == typeof(b)
                    @test bcopy.storage === nothing
                    @test length(bcopy) == 2
                    @test bcopy[1] ≈ v1
                    @test bcopy[2] ≈ v2

                    bdcopy = deepcopy(b)
                    @test typeof(bdcopy) == typeof(b)
                    @test bdcopy.storage === nothing
                    @test length(bdcopy) == 2
                    @test bdcopy[1] ≈ v1
                    @test bdcopy[2] ≈ v2

                    # Heap-backed fallback works with basistransform! and repeated copy_basis
                    U = ComplexF64[1.0 0.0; 0.0 1.0]
                    KrylovKit.basistransform!(bcopy, U)
                    @test bcopy.buf_storage === nothing
                    @test bcopy[1] ≈ v1
                    @test bcopy[2] ≈ v2

                    bcopy2 = KrylovKit.copy_basis(bcopy)
                    @test typeof(bcopy2) == typeof(b)
                    @test bcopy2.storage === nothing
                    @test length(bcopy2) == 2
                    @test bcopy2[1] ≈ v1
                    @test bcopy2[2] ≈ v2
                    @test live_mappings() == after_b_mappings
                end
            end
            GC.gc(true)
            GC.gc(true)
            @test live_mappings() == base_mappings
        end

        @testset "MmapBasis on TensorMap (when TensorKitKrylovKitExt is loaded)" begin
            v_tm = randn(ComplexF64, ℂ^4 ← ℂ^4)
            if KrylovKit.flatstorage(v_tm) !== nothing
                GC.gc(true)
                base_mappings = live_mappings()
                mktempdir() do dir
                    spec = MmapBasisSpec(; dir, threshold = 0, fallback = false)
                    let
                        b = KrylovKit.allocate_basis(spec, v_tm, 8)
                        @test b isa MmapBasis
                        push!(b, v_tm)
                        @test b[1] ≈ v_tm
                        @static if VERSION >= v"1.11"
                            @test Base.memoryrefoffset(b[1].data.ref) == 1
                        end
                    end
                end
                GC.gc(true)
                GC.gc(true)
                @test live_mappings() == base_mappings
            end
        end

        _fast_tests || @testset "InfiniteMPS & QP environment solves: DiskStorage (MmapBasis) vs MemoryStorage" begin
            GC.gc(true)
            base_mappings = live_mappings()

            mktempdir() do dir
                H = transverse_field_ising(; g = 1.5)
                ψ = InfiniteMPS(ℂ^2, ℂ^6)
                ψ, envs_mem, _ = find_groundstate(
                    ψ, H, VUMPS(; tol = 1e-8, maxiter = 10, verbosity = 0),
                    environments(ψ, H, ψ; storage = MemoryStorage()),
                )

                let
                    withenv_config("MPSKIT_KRYLOV_BASIS_STORAGE" => "1") do
                        ds = DiskStorage(; dir, threshold = 0, fallback = false)
                        envs_disk = environments(ψ, H, ψ; storage = ds)
                        @test envs_disk.storage isa DiskStorage
                        E_mem = expectation_value(ψ, H, envs_mem)
                        E_disk = expectation_value(ψ, H, envs_disk)
                        @test E_disk ≈ E_mem rtol = 1e-8

                        # Quasiparticle environments with DiskStorage vs MemoryStorage
                        qp = LeftGaugedQP(rand, ψ, ψ)
                        qpenvs_mem = environments(
                            qp, H, qp; lenvs = envs_mem, renvs = envs_mem, storage = MemoryStorage()
                        )
                        qpenvs_disk = environments(
                            qp, H, qp; lenvs = envs_disk, renvs = envs_disk,
                            storage = DiskStorage(; dir, threshold = 0, fallback = false),
                        )
                        @test qpenvs_disk.storage isa DiskStorage
                        for i in 1:length(qp)
                            @test qpenvs_disk.leftBenvs[i] ≈ qpenvs_mem.leftBenvs[i] rtol = 1e-7
                            @test qpenvs_disk.rightBenvs[i] ≈ qpenvs_mem.rightBenvs[i] rtol = 1e-7
                        end
                    end
                end
            end

            GC.gc(true)
            GC.gc(true)
            @test live_mappings() == base_mappings
        end
    end

    @testset "Host-basis threading policy, atomic counters & safe task waiting (E19)" begin
        # Include the pure-Julia scheduler/budgeting/task-wait block from
        # `ext/host_basis/kernels.jl` in an isolated module so CPU CI verifies it under -t 1
        # and -t 4 without requiring CUDA.
        m_hs = Module(:_HostBasisThreadTest)
        Core.eval(m_hs, :(using LinearAlgebra))
        Core.eval(m_hs, :(const MPSKit = $(MPSKit)))
        ksrc = read(joinpath(something(pkgdir(MPSKit), normpath(joinpath(@__DIR__, "..", ".."))), "ext", "host_basis", "kernels.jl"), String)
        i0 = findfirst("const _HS_THREAD_MIN_ROWS", ksrc)
        i1 = findfirst("function _flush_hs_givens!", ksrc)
        @test i0 !== nothing && i1 !== nothing
        Base.include_string(m_hs, ksrc[first(i0):(first(i1) - 1)], "ext/host_basis/kernels.jl")

        # 1. Data-size cap: tiny bases stay serial regardless of thread count / scheduler.
        @test m_hs._hs_row_tasks(0) == 1
        @test m_hs._hs_row_tasks(m_hs._HS_THREAD_MIN_ROWS) == 1
        @test m_hs._hs_row_tasks(2 * m_hs._HS_THREAD_MIN_ROWS - 1) == 1

        # 2. Scheduler compliance: SerialScheduler forces 1 task; ntasks caps parallelism.
        had_sched = isassigned(MPSKit.Defaults.scheduler)
        old_sched = had_sched ? MPSKit.Defaults.scheduler[] : nothing
        big_n = 16 * m_hs._HS_THREAD_MIN_ROWS
        try
            MPSKit.Defaults.set_scheduler!(MPSKit.SerialScheduler())
            @test m_hs._hs_scheduler_max_tasks() == 1
            @test m_hs._hs_row_tasks(big_n) == 1

            MPSKit.Defaults.set_scheduler!(MPSKit.DynamicScheduler(; ntasks = 2))
            @test m_hs._hs_scheduler_max_tasks() == min(Threads.nthreads(), 2)
            @test m_hs._hs_row_tasks(big_n) == min(Threads.nthreads(), 2)

            MPSKit.Defaults.set_scheduler!(MPSKit.DynamicScheduler())
            @test m_hs._hs_row_tasks(big_n) == Threads.nthreads()

            # 3. Task budget under concurrent outer callers: max(1, max_t ÷ active_outer).
            @test m_hs._hs_budget_tasks(8, 1) == 8
            @test m_hs._hs_budget_tasks(8, 2) == 4
            @test m_hs._hs_budget_tasks(8, 4) == 2
            @test m_hs._hs_budget_tasks(8, 8) == 1
            @test m_hs._hs_budget_tasks(8, 16) == 1
            @test m_hs._hs_row_tasks(big_n; active_outer = Threads.nthreads()) == 1

            # 4. Self-nesting guard inside _hs_foreach_rows workers.
            nested_nt = Threads.Atomic{Int}(0)
            ran = m_hs._hs_foreach_rows(big_n, min(Threads.nthreads(), 4)) do _, _, _
                Threads.atomic_max!(nested_nt, m_hs._hs_row_tasks(big_n))
            end
            @test ran == min(Threads.nthreads(), 4)
            @test nested_nt[] == 1
            @test m_hs._HS_ACTIVE_ROW_SWEEPS[] == 0

            # 4b. StaticScheduler / GreedyScheduler respect ntasks cap.
            MPSKit.Defaults.set_scheduler!(MPSKit.StaticScheduler(; ntasks = 2))
            @test m_hs._hs_row_tasks(big_n) == min(Threads.nthreads(), 2)
            MPSKit.Defaults.set_scheduler!(MPSKit.GreedyScheduler(; ntasks = 2))
            @test m_hs._hs_row_tasks(big_n) == min(Threads.nthreads(), 2)
            MPSKit.Defaults.set_scheduler!(MPSKit.DynamicScheduler())

            # 5. Concurrent outer sweeps share the thread budget (no nthreads^2 blowup).
            if Threads.nthreads() >= 4
                active_total = Threads.Atomic{Int}(0)
                peak_total = Threads.Atomic{Int}(0)
                ran_counts = Vector{Int}(undef, 2)
                outer = Vector{Task}(undef, 2)
                for j in 1:2
                    outer[j] = Threads.@spawn begin
                        ran_counts[j] = m_hs._hs_foreach_rows(big_n, Threads.nthreads()) do _, _, _
                            cur = Threads.atomic_add!(active_total, 1) + 1
                            Threads.atomic_max!(peak_total, cur)
                            sleep(0.05)
                            Threads.atomic_sub!(active_total, 1)
                        end
                    end
                end
                foreach(wait, outer)
                # Note: peak across 2 staggered outer calls is bounded by `nthreads()` + `nthreads()/2`,
                # strictly less than `2 * nthreads()` (and 1-caller budget drops as `active_outer` rises).
                @test all(r -> 1 <= r <= Threads.nthreads(), ran_counts)
                @test minimum(ran_counts) < Threads.nthreads() || peak_total[] <= Threads.nthreads()
                @test m_hs._HS_ACTIVE_ROW_SWEEPS[] == 0
            end

            # 6. Wait-all-before-rethrow: sibling tasks complete before exception surfaces.
            if Threads.nthreads() >= 2
                sib_done = Threads.Atomic{Bool}(false)
                caught = nothing
                try
                    m_hs._hs_foreach_rows(big_n, 2) do t, _, _
                        if t == 1
                            error("boom-task-1")
                        else
                            sleep(0.05)
                            sib_done[] = true
                        end
                    end
                catch err
                    caught = err
                end
                @test caught isa TaskFailedException
                @test caught.task.exception isa ErrorException
                @test occursin("boom-task-1", caught.task.exception.msg)
                @test sib_done[] === true
                @test m_hs._HS_ACTIVE_ROW_SWEEPS[] == 0
            end

            # 7. Global E19 perf counters are atomic in `ext/host_basis/basis.jl`.
            bsrc = read(joinpath(something(pkgdir(MPSKit), normpath(joinpath(@__DIR__, "..", ".."))), "ext", "host_basis", "basis.jl"), String)
            for cname in (
                    "_HS_GIVENS_NS", "_HS_GIVENS_ROTS", "_HS_GIVENS_FLUSHES", "_HS_ORTH_NS",
                    "_HS_H2D_BYTES", "_HS_D2H_BYTES", "_HS_MGS2_FALLBACK_COUNT",
                )
                @test occursin("const $cname = Threads.Atomic{", bsrc)
            end
        finally
            if had_sched
                MPSKit.Defaults.set_scheduler!(old_sched)
            end
        end
    end
end
