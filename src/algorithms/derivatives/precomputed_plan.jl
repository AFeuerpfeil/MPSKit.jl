# Precomputed CPU GEMM plans for `PrecomputedDerivative`
# ------------------------------------------------------

struct _CpuGemmDesc
    m::Int
    n::Int
    k::Int
    offA::Int
    offB::Int
    offC::Int
end

struct _PrecomputedDerivativePlan{S <: ElementarySpace, N₁, N₄}
    V_x_fused::TensorKit.TensorMapSpace{S, 1, 1}
    V_xR::TensorKit.TensorMapSpace{S, 2, 1}
    V_LxR_fused::TensorKit.TensorMapSpace{S, 1, 1}
    V_y::TensorKit.TensorMapSpace{S, N₁, N₄}
    dim_xR::Int
    dim_LxR::Int
    mul_front_descs::Vector{_CpuGemmDesc}
    block_mul_descs::Vector{_CpuGemmDesc}
    cpu_gemm_ready::Bool
    block_mul_ready::Bool
    cached_x_space::Base.RefValue{Union{Nothing, TensorKit.TensorMapSpace{S, N₁, N₄}}}
end

function _build_precomputed_plan(
        L::TensorMap{T, S, N₁, N₂, M},
        R::TensorMap{T, S, N₃, N₄, M},
        L_fused::TensorMap{T, S, <:Any, <:Any, M},
        R_fused::TensorMap{T, S, <:Any, <:Any, M},
    ) where {T, S <: ElementarySpace, M, N₁, N₂, N₃, N₄}
    V_x_fused = ProductSpace(first(domain(L_fused))) ← ProductSpace(first(codomain(R_fused)))
    V_xR = (ProductSpace(first(domain(L_fused))) ⊗ ProductSpace(codomain(R_fused).spaces[end])) ← domain(R_fused)
    V_LxR_fused = codomain(L_fused) ← domain(R_fused)
    V_y = codomain(L) ← domain(R)
    dim_xR = dim(V_xR)
    dim_LxR = dim(V_LxR_fused)

    mul_front_descs = _CpuGemmDesc[]
    block_mul_descs = _CpuGemmDesc[]
    cpu_gemm_ready = false
    block_mul_ready = false

    if M <: HostStorage && numout(R_fused) == 2 && numin(R_fused) == 1 &&
            numout(L_fused) == 1 && numin(L_fused) == 2 &&
            domain(L_fused)[2] == codomain(R_fused)[2]
        cpu_gemm_ready = true
        x_blocks = TensorKit.blockstructure(V_x_fused)
        R_subblocks = TensorKit.subblockstructure(space(R_fused))
        ds_xR = TensorKit.degeneracystructure(V_xR)
        fts_xR = TensorKit.fusiontrees(V_xR)
        sizehint!(mul_front_descs, length(ds_xR.subblockstructure))

        for i in eachindex(ds_xR.subblockstructure)
            f₁, f₂ = TensorKit.gettokenvalue(fts_xR, i)
            szC, strC, offC = ds_xR.subblockstructure[i]
            if !_is_contiguous_2to1(szC, strC)
                cpu_gemm_ready = false
                break
            end
            u = first(f₁.uncoupled)
            foundA, tokA = TensorKit.gettoken(x_blocks, u)
            foundB, tokB = TensorKit.gettoken(R_subblocks, (f₁, f₂))
            if !foundA || !foundB
                push!(mul_front_descs, _CpuGemmDesc(szC[1], szC[2] * szC[3], 0, 0, 0, offC))
                continue
            end
            (m, k), rA = TensorKit.gettokenvalue(x_blocks, tokA)
            szB, strB, offB = TensorKit.gettokenvalue(R_subblocks, tokB)
            if !(szB[1] == k && szC == (m, szB[2], szB[3]) && _is_contiguous_2to1(szB, strB))
                cpu_gemm_ready = false
                break
            end
            if m == 0 || k == 0
                push!(mul_front_descs, _CpuGemmDesc(szC[1], szC[2] * szC[3], 0, 0, 0, offC))
                continue
            end
            push!(mul_front_descs, _CpuGemmDesc(m, szB[2] * szB[3], k, first(rA) - 1, offB, offC))
        end

        cpu_gemm_ready || empty!(mul_front_descs)

        block_mul_ready = true
        L_blocks = TensorKit.blockstructure(space(L_fused))
        xR_blocks = TensorKit.blockstructure(V_xR)
        ds_LxR = TensorKit.degeneracystructure(V_LxR_fused)
        bs_LxR = TensorKit.blocksectors(V_LxR_fused)
        sizehint!(block_mul_descs, length(ds_LxR.blockstructure))
        for (cC, ((mC, nC), rC)) in zip(bs_LxR, ds_LxR.blockstructure)
            offC = first(rC) - 1
            foundL, tokL = TensorKit.gettoken(L_blocks, cC)
            foundR, tokR = TensorKit.gettoken(xR_blocks, cC)
            if !foundL || !foundR
                push!(block_mul_descs, _CpuGemmDesc(mC, nC, 0, 0, 0, offC))
                continue
            end
            (mA, kA), rA = TensorKit.gettokenvalue(L_blocks, tokL)
            (kB, nB), rB = TensorKit.gettokenvalue(xR_blocks, tokR)
            if !(mA == mC && kA == kB && nB == nC)
                block_mul_ready = false
                break
            end
            if kA == 0
                push!(block_mul_descs, _CpuGemmDesc(mC, nC, 0, 0, 0, offC))
            else
                push!(block_mul_descs, _CpuGemmDesc(mC, nC, kA, first(rA) - 1, first(rB) - 1, offC))
            end
        end

        if !block_mul_ready
            cpu_gemm_ready = false
            empty!(mul_front_descs)
            empty!(block_mul_descs)
        end
    end

    return _PrecomputedDerivativePlan{S, N₁, N₄}(
        V_x_fused, V_xR, V_LxR_fused, V_y, dim_xR, dim_LxR,
        mul_front_descs, block_mul_descs, cpu_gemm_ready, block_mul_ready,
        Ref{Union{Nothing, TensorKit.TensorMapSpace{S, N₁, N₄}}}(nothing),
    )
end

function _run_gemm_descs_cpu!(
        C::DenseVector{T}, A::DenseVector{T}, B::DenseVector{T},
        descs::Vector{_CpuGemmDesc},
    ) where {T}
    @inbounds for d in descs
        if d.k == 0
            fill!(view(C, (d.offC + 1):(d.offC + d.m * d.n)), zero(T))
        else
            a = reshape(view(A, (d.offA + 1):(d.offA + d.m * d.k)), d.m, d.k)
            b = reshape(view(B, (d.offB + 1):(d.offB + d.k * d.n)), d.k, d.n)
            c = reshape(view(C, (d.offC + 1):(d.offC + d.m * d.n)), d.m, d.n)
            LinearAlgebra.mul!(c, a, b, true, false)
        end
    end
    return C
end
