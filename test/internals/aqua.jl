println("
---------------------
|   Aqua tests       |
---------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using KrylovKit
using Aqua

@testset "Aqua" begin
    Aqua.test_all(MPSKit; ambiguities = false)
    ambs = filter(
        a -> any(m -> m.module === MPSKit, a) && any(m -> m.module === KrylovKit, a),
        Test.detect_ambiguities(MPSKit, KrylovKit),
    )
    @test isempty(ambs)
end
