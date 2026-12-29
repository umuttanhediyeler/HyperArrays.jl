function _fmt_bytes(b::Real)
    bf = Float64(b)
    if bf >= 1024.0^6
        return @sprintf("%.2f EiB", bf / 1024.0^6)
    elseif bf >= 1024.0^5
        return @sprintf("%.2f PiB", bf / 1024.0^5)
    elseif bf >= 1024.0^4
        return @sprintf("%.2f TiB", bf / 1024.0^4)
    elseif bf >= 1024.0^3
        return @sprintf("%.2f GiB", bf / 1024.0^3)
    elseif bf >= 1024.0^2
        return @sprintf("%.2f MiB", bf / 1024.0^2)
    elseif bf >= 1024.0
        return @sprintf("%.2f KiB", bf / 1024.0)
    else
        return @sprintf("%d B", round(Int, bf))
    end
end

function explain(io::IO, A::HyperArray{T, N}) where {T, N}
    dense_bytes = prod(Float64.(A.dims)) * sizeof(T)
    meta_bytes = length(A.blocks) * sizeof(BlockDesc) +
                 (A.tt === nothing ? 0 : length(A.tt.cores) * sizeof(TTCoreDesc)) +
                 (A.bf === nothing ? 0 : A.bf.n_factors * sizeof(BFMatDesc))
    actual_bytes = Float64(length(A.arena)) * sizeof(T) + meta_bytes
    ratio = dense_bytes / max(actual_bytes, 1.0)
    dims_str = join(A.dims, " × ")

    layout_name = if A.layout_tag == LAYOUT_DENSE
        "Dense (Contiguous BLAS)"
    elseif A.layout_tag == LAYOUT_BUTTERFLY
        "Butterfly (IDBF, Flat Arena)"
    elseif A.layout_tag == LAYOUT_QTT
        "Quantized TensorTrain (QTT, Flat Arena)"
    elseif A.layout_tag == LAYOUT_TT
        "TensorTrain (TT, Flat Arena)"
    elseif A.layout_tag == LAYOUT_H2
        "Nested H2-Matrix (Shared Bases, Flat Arena)"
    elseif A.layout_tag == LAYOUT_HMATRIX
        "H-Matrix (Flat Arena, Pointer-Free)"
    else
        "BLR2 (Flat Arena, Pointer-Free)"
    end

    println(io, "HyperArray{$(T), $(N)} Diagnostic")
    println(io, "  Layout               : ", layout_name)
    println(io, "  Logical size         : $(dims_str) ($(_fmt_bytes(dense_bytes)) dense equivalent)")
    ratio_str = ratio >= 1e5 ? @sprintf("%.2e×", ratio) : @sprintf("%.2f×", ratio)
    println(io, "  Actual arena memory  : $(_fmt_bytes(actual_bytes)) ($(ratio_str) compression)")

    if A.bf !== nothing
        bf = A.bf
        println(io, "  Butterfly hierarchy  : L=$(bf.L) (mid=$(bf.l_mid)), factors=$(bf.n_factors), max_rank=$(bf.max_rank)")
    elseif A.tt !== nothing
        ranks = tt_ranks(A)
        r_str = length(ranks) <= 14 ? string(ranks) :
                "[$(join(ranks[1:5], ", ")), ..., $(join(ranks[end-3:end], ", "))]"
        println(io, "  TT Cores / Max rank  : $(length(A.tt.cores)) cores (max_rank=$(A.max_rank_stored), sweeps=$(A.tt.sweeps))")
        println(io, "  TT Rank profile      : ", r_str)
    elseif N == 2
        n_dense = count(b -> b.kind == KIND_DENSE, A.blocks)
        n_lr = count(b -> b.kind == KIND_LOWRANK, A.blocks)
        n_coup = count(b -> b.kind == KIND_COUPLING, A.blocks)
        geom_info = if A.row_tree === nothing
            "None"
        elseif isempty(A.row_tree.perm)
            "Implicit 1D (depth=$(A.row_tree.depth))"
        else
            "KD-Tree $(A.row_tree.dim)D (depth=$(A.row_tree.depth), permuted)"
        end
        println(io, "  Geometry             : ", geom_info)
        if A.layout_tag == LAYOUT_H2
            rb = A.row_basis::ClusterBasis
            cb = A.col_basis::ClusterBasis
            basis_b = (rb.arena_len + cb.arena_len) * sizeof(T)
            dense_b = sum(b -> b.kind == KIND_DENSE ? b.data_len : 0, A.blocks) * sizeof(T)
            coup_b = sum(b -> b.kind == KIND_COUPLING ? b.data_len : 0, A.blocks) * sizeof(T)
            println(io, "  Arena breakdown      : Bases=$(_fmt_bytes(basis_b)) | Coupling=$(_fmt_bytes(coup_b)) | DenseNear=$(_fmt_bytes(dense_b))")
            println(io, "  Blocks (D / C / LR)  : $(n_dense) / $(n_coup) / $(n_lr) (leaf=$(A.block_size), max_basis_rank=$(A.max_rank_stored))")
        else
            println(io, "  Blocks (Dense / LR)  : $(n_dense) / $(n_lr) (leaf=$(A.block_size), max_rank=$(A.max_rank_stored))")
        end
        println(io, "  Parallel schedule    : $(length(A.task_blocks)) LPT buckets ($(Threads.nthreads()) threads)")
    end

    sem = error_semantics(A)
sem_desc = sem === :exact ? "exact (uncompressed)" :
           sem === :svd_upper_bound ? "deterministic SVD Frobenius upper bound" :
           sem === :statistical_mc_estimate ? "statistical Monte Carlo estimate (not a formal bound)" :
           "heuristic matrix-free estimate (not a formal bound)"
println(io, "  Target tol / Rel est : $(@sprintf("%.2e", A.tol)) / $(@sprintf("%.2e", rel_err_estimate(A))) (abs=$(@sprintf("%.2e", err_estimate(A))))")
println(io, "  Error semantics      : ", sem_desc)
    println(io, "  DeltaOverlay         : pending=$(length(A.delta.diffs)), sparse=$(length(A.delta.compacted_sparse)), compactions=$(A.delta.compactions)")
    w = ACTIVE_WISDOM[]
    println(io, "  Wisdom profile       : ", w.calibrated ? "calibrated ($(w.cpu_arch), $(@sprintf("%.1f", w.blas_gflops)) GFLOP/s)" : "default ($(w.cpu_arch))")
end

explain(A::HyperArray) = explain(stdout, A)

function Base.summary(io::IO, cert::ComputeCertificate)
    status = cert.passed ? "PASS" : "WARN"
    c_str = isnan(cert.cond_estimate) ? "n/a" : @sprintf("%.2e", cert.cond_estimate)
print(io, "ComputeCertificate($(status) | back_res=$(@sprintf("%.2e", cert.achieved_residual)), err_est=$(@sprintf("%.2e", cert.rel_err_bound)), cond_est=$(c_str), iters=$(cert.iterations), refines=$(cert.refines_triggered), layout=$(cert.layout_used))")
end

Base.show(io::IO, cert::ComputeCertificate) = summary(io, cert)
