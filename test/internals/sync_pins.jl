println("
----------------------------
|     Pin sync tests       |
----------------------------
")

using Test
using TOML
using MPSKit

const _REPO_ROOT = something(pkgdir(MPSKit), normpath(joinpath(@__DIR__, "..", "..")))
const _SYNC_PINS_MOD = Module(:SyncPinsTestMod)
Base.include(_SYNC_PINS_MOD, joinpath(_REPO_ROOT, "scripts", "sync_pins.jl"))

@testset "pins.toml & scripts/sync_pins.jl" begin
    repo_root = _REPO_ROOT
    pins_path = joinpath(repo_root, "pins.toml")
    @test isfile(pins_path)

    # 1. --check passes on repo Project.toml and test/Project.toml
    rc = _SYNC_PINS_MOD.main(["--check", "--pins=$pins_path", joinpath(repo_root, "Project.toml"), joinpath(repo_root, "test", "Project.toml")])
    @test rc == 0

    # 2. --strip produces valid upstream-clean Project.toml without [sources]
    #    and relaxes fork-only [compat] bounds to General-registry-available versions
    mktempdir() do tmp
        out_path = joinpath(tmp, "Project.clean.toml")
        rc_strip = _SYNC_PINS_MOD.main(["--strip", "--out=$out_path", joinpath(repo_root, "Project.toml")])
        @test rc_strip == 0
        @test isfile(out_path)
        parsed = TOML.parsefile(out_path)
        @test !haskey(parsed, "sources")
        @test parsed["name"] == "MPSKit"
        @test haskey(parsed, "deps")
        @test haskey(parsed, "compat")
        @test parsed["compat"]["KrylovKit"] == "0.10"
        @test parsed["compat"]["BlockTensorKit"] == "0.3.19"
        @test parsed["compat"]["TensorKit"] == "0.17.1"

        # --no-relax-compat preserves the original [compat] bounds
        raw_out = joinpath(tmp, "Project.norelax.toml")
        rc_norelax = _SYNC_PINS_MOD.main(["--strip", "--no-relax-compat", "--out=$raw_out", joinpath(repo_root, "Project.toml")])
        @test rc_norelax == 0
        parsed_raw = TOML.parsefile(raw_out)
        orig = TOML.parsefile(joinpath(repo_root, "Project.toml"))
        @test !haskey(parsed_raw, "sources")
        @test parsed_raw["compat"]["KrylovKit"] == orig["compat"]["KrylovKit"]
    end

    # 3. --check detects drift and --apply repairs it while preserving local path entries
    mktempdir() do tmp
        fake_proj = joinpath(tmp, "Project.toml")
        write(
            fake_proj,
            """
            name = "FakePkg"

            [deps]
            TensorKit = "07d1fe3e-3e46-537d-9eac-e9e13d0d4cec"
            KrylovKit = "0b1a1467-8014-51b9-945f-bf0ae24f4b77"

            [sources]
            KrylovKit = {url = "https://github.com/AFeuerpfeil/KrylovKit.jl", rev = "0000000"}
            FakePkg = {path = ".."}

            [compat]
            julia = "1.10"
            """,
        )
        @test _SYNC_PINS_MOD.main(["--check", "--pins=$pins_path", fake_proj]) == 1
        @test _SYNC_PINS_MOD.main(["--apply", "--pins=$pins_path", fake_proj]) == 0
        @test _SYNC_PINS_MOD.main(["--check", "--pins=$pins_path", fake_proj]) == 0
        parsed = TOML.parsefile(fake_proj)
        pins = _SYNC_PINS_MOD.load_pins(pins_path)
        @test parsed["sources"]["TensorKit"]["rev"] == pins["TensorKit"].rev
        @test parsed["sources"]["KrylovKit"]["rev"] == pins["KrylovKit"].rev
        @test parsed["sources"]["FakePkg"]["path"] == ".."
    end
end
