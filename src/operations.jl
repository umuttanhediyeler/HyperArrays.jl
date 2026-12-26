Base.size(A::HyperArray) = A.dims
Base.IndexStyle(::Type{<:HyperArray}) = IndexCartesian()

Base.size(E::LazyHyperExpr) = E.dims
Base.size(E::LazyHyperExpr, d::Int) = E.dims[d]
Base.axes(E::LazyHyperExpr) = Base.OneTo.(E.dims)
Base.ndims(::Type{<:LazyHyperExpr}) = 2
Base.ndims(::LazyHyperExpr) = 2
Base.eltype(::Type{LazyHyperExpr{T}}) where {T} = T
Base.eltype(::LazyHyperExpr{T}) where {T} = T
Broadcast.broadcastable(E::LazyHyperExpr) = E

@inline function _map_row(A::HyperArray, i::Int)
    rt = A.row_tree
    return (rt === nothing || isempty(rt.invperm)) ? i : @inbounds rt.invperm[i]
end

@inline function _map_col(A::HyperArray, j::Int)
    ct = A.col_tree
    return (ct === nothing || isempty(ct.invperm)) ? j : @inbounds ct.invperm[j]
end

@inline function _find_block_perm(A::HyperArray, pi::Int, pj::Int)::Int
    if A.layout_tag == LAYOUT_BLR2
        bi = cld(pi, A.block_size)
        bj = cld(pj, A.block_size)
        return (bi - 1) * A.n_col_blocks + bj
    end
    rt = A.row_tree::ClusterTree
    li = searchsortedfirst(rt.leaf_ends, pi)
    candidates = @inbounds A.row_leaf_blocks[li]
    lo = 1
    hi = length(candidates)
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        idx = candidates[mid]
        cr = A.blocks[idx].col_range
        if pj < first(cr)
            hi = mid - 1
        elseif pj > last(cr)
            lo = mid + 1
        else
            return idx
        end
    end
    error("Ic indeks hatasi: ($pi, $pj) icin blok bulunamadi")
end

function _eval_basis_row(arena::Vector{T}, tree::ClusterTree, basis::ClusterBasis,
                         idx_perm::Int, target_node::Int32) where {T}
    li = searchsortedfirst(tree.leaf_ends, idx_perm)
    u = tree.leaf_nodes[li]
    node = tree.nodes[u]
    k = Int(basis.ranks[u])
    k == 0 && return zeros(T, Int(basis.ranks[target_node]))

    m_u = length(node.range)
    local_i = idx_perm - first(node.range) + 1
    off = basis.leaf_offset[u]
    vec_cur = Vector{T}(undef, k)
    @inbounds for a in 1:k
        vec_cur[a] = arena[off + (a - 1) * m_u + local_i - 1]
    end

    while u != target_node
        p = node.parent
        p == 0 && break
        pnode = tree.nodes[p]
        kp = Int(basis.ranks[p])
        kp == 0 && return zeros(T, Int(basis.ranks[target_node]))
        is_left = (pnode.left == u)
        e_off = is_left ? basis.el_offset[p] : basis.er_offset[p]
        E = reshape(@view(arena[e_off:(e_off + k * kp - 1)]), k, kp)
        vec_next = transpose(E) * vec_cur
        vec_cur = vec_next
        u = p
        node = pnode
        k = kp
    end
    return vec_cur
end

@inline function core_getindex_perm(A::HyperArray{T, 2}, pi::Int, pj::Int) where {T}
    if A.layout_tag == LAYOUT_DENSE
        return @inbounds A.arena[(pj - 1) * A.dims[1] + pi]
    elseif A.layout_tag == LAYOUT_TT || A.layout_tag == LAYOUT_QTT
        return _tt_core_eval(A, (pi, pj))
    elseif A.layout_tag == LAYOUT_BUTTERFLY
        return _bf_getindex(A, pi, pj)
    end
    idx = _find_block_perm(A, pi, pj)
    blk = @inbounds A.blocks[idx]

    if blk.kind == KIND_DENSE
        li = pi - first(blk.row_range) + 1
        lj = pj - first(blk.col_range) + 1
        bm = length(blk.row_range)
        return @inbounds A.arena[blk.data_offset + (lj - 1) * bm + li - 1]
    elseif blk.kind == KIND_COUPLING
        blk.data_len == 0 && return zero(T)
        rb = A.row_basis::ClusterBasis
        cb = A.col_basis::ClusterBasis
        kr = Int(rb.ranks[blk.row_node])
        kc = Int(cb.ranks[blk.col_node])
        (kr == 0 || kc == 0) && return zero(T)
        u_vec = _eval_basis_row(A.arena, A.row_tree::ClusterTree, rb, pi, blk.row_node)
        v_vec = _eval_basis_row(A.arena, A.col_tree::ClusterTree, cb, pj, blk.col_node)
        S = reshape(@view(A.arena[blk.data_offset:(blk.data_offset + kr * kc - 1)]), kr, kc)
        tmp = S * conj(v_vec)
        acc = zero(T)
        @inbounds for a in 1:kr
            acc += u_vec[a] * tmp[a]
        end
        return acc
    else
        r = blk.rank
        r == 0 && return zero(T)
        li = pi - first(blk.row_range) + 1
        lj = pj - first(blk.col_range) + 1
        bm = length(blk.row_range)
        u_off = blk.data_offset
        vt_off = blk.data_offset + bm * r
        acc = zero(T)
        @inbounds for k in 1:r
            acc += A.arena[u_off + (k - 1) * bm + li - 1] * A.arena[vt_off + (lj - 1) * r + k - 1]
        end
        return acc
    end
end

function Base.getindex(A::HyperArray{T, 2}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(A, i, j)
    if A.layout_tag == LAYOUT_TT || A.layout_tag == LAYOUT_QTT || A.layout_tag == LAYOUT_BUTTERFLY
        val = core_getindex_perm(A, i, j)
        !isempty(A.delta.compacted_sparse) && (val += get(A.delta.compacted_sparse, (i, j), zero(T)))
        !isempty(A.delta.diffs) && (val += get(A.delta.diffs, (i, j), zero(T)))
        return val
    end
    pi = _map_row(A, i)
    pj = _map_col(A, j)
    val = core_getindex_perm(A, pi, pj)
    if !isempty(A.delta.compacted_sparse)
        val += get(A.delta.compacted_sparse, (pi, pj), zero(T))
    end
    if !isempty(A.delta.diffs)
        val += get(A.delta.diffs, (pi, pj), zero(T))
    end
    return val
end

function Base.getindex(A::HyperArray{T, N}, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(A, I...)
    if A.layout_tag == LAYOUT_DENSE
        lin = LinearIndices(A.dims)[I...]
        return @inbounds A.arena[lin]
    end
    val = _tt_core_eval(A, I)
    !isempty(A.delta.compacted_sparse) && (val += get(A.delta.compacted_sparse, I, zero(T)))
    !isempty(A.delta.diffs) && (val += get(A.delta.diffs, I, zero(T)))
    return val
end

function Base.setindex!(A::HyperArray{T, 2}, v, i::Int, j::Int) where {T}
    @boundscheck checkbounds(A, i, j)
    vt = convert(T, v)
    if A.layout_tag == LAYOUT_DENSE
        @inbounds A.arena[(j - 1) * A.dims[1] + i] = vt
        return A
    elseif A.layout_tag == LAYOUT_TT || A.layout_tag == LAYOUT_QTT || A.layout_tag == LAYOUT_BUTTERFLY
        base_val = core_getindex_perm(A, i, j) + get(A.delta.compacted_sparse, (i, j), zero(T))
        A.delta.diffs[(i, j)] = vt - base_val
        length(A.delta.diffs) >= A.delta.dirty_limit && compact!(A)
        return A
    end
    pi = _map_row(A, i)
    pj = _map_col(A, j)
    base_val = core_getindex_perm(A, pi, pj) + get(A.delta.compacted_sparse, (pi, pj), zero(T))
    A.delta.diffs[(pi, pj)] = vt - base_val
    if length(A.delta.diffs) >= A.delta.dirty_limit
        compact!(A)
    end
    return A
end

function Base.setindex!(A::HyperArray{T, N}, v, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(A, I...)
    vt = convert(T, v)
    if A.layout_tag == LAYOUT_DENSE
        lin = LinearIndices(A.dims)[I...]
        @inbounds A.arena[lin] = vt
        return A
    end
    base_val = _tt_core_eval(A, I) + get(A.delta.compacted_sparse, I, zero(T))
    A.delta.diffs[I] = vt - base_val
    if length(A.delta.diffs) >= A.delta.dirty_limit
        compact!(A)
    end
    return A
end

function compact!(A::HyperArray{T, N}) where {T, N}
    (A.layout_tag == LAYOUT_DENSE || isempty(A.delta.diffs)) && return A
    if A.layout_tag == LAYOUT_TT || A.layout_tag == LAYOUT_QTT || A.layout_tag == LAYOUT_BUTTERFLY
        for (key, d) in A.delta.diffs
            A.delta.compacted_sparse[key] = get(A.delta.compacted_sparse, key, zero(T)) + d
        end
        empty!(A.delta.diffs)
        A.delta.compactions += 1
        return A
    end
    error("compact! yalnizca 2D veya TT/QTT/Butterfly HyperArray icin desteklenir")
end

function compact!(A::HyperArray{T, 2}) where {T}
    (A.layout_tag == LAYOUT_DENSE || isempty(A.delta.diffs)) && return A

    if A.layout_tag == LAYOUT_TT || A.layout_tag == LAYOUT_QTT || A.layout_tag == LAYOUT_BUTTERFLY
        for (key, d) in A.delta.diffs
            A.delta.compacted_sparse[key] = get(A.delta.compacted_sparse, key, zero(T)) + d
        end
        empty!(A.delta.diffs)
        A.delta.compactions += 1
        return A
    end

    if A.layout_tag == LAYOUT_H2
        for ((pi, pj), d) in A.delta.diffs
            idx = _find_block_perm(A, pi, pj)
            blk = A.blocks[idx]
            if blk.kind == KIND_DENSE
                li = pi - first(blk.row_range) + 1
                lj = pj - first(blk.col_range) + 1
                bm = length(blk.row_range)
                A.arena[blk.data_offset + (lj - 1) * bm + li - 1] += d
            else
                A.delta.compacted_sparse[(pi, pj)] = get(A.delta.compacted_sparse, (pi, pj), zero(T)) + d
            end
        end
        empty!(A.delta.diffs)
        A.delta.compactions += 1
        return A
    end

    touched = Dict{Int, Vector{Tuple{Int, Int, T}}}()
    for ((pi, pj), d) in A.delta.diffs
        idx = _find_block_perm(A, pi, pj)
        push!(get!(touched, idx, Tuple{Int, Int, T}[]), (pi, pj, d))
    end

    new_arena = T[]
    sizehint!(new_arena, length(A.arena))
    new_blocks = Vector{BlockDesc}(undef, length(A.blocks))
    max_r = 1
    err_sq = 0.0
    norm_sq = 0.0

    for idx in eachindex(A.blocks)
        blk = A.blocks[idx]
        if !haskey(touched, idx)
            off = length(new_arena) + 1
            if blk.data_len > 0
                append!(new_arena, @view(A.arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]))
            end
            new_blocks[idx] = BlockDesc(blk.row_range, blk.col_range, blk.row_node, blk.col_node,
                                        off, blk.data_len, blk.rank, blk.kind, blk.local_err, blk.block_norm)
            blk.kind == KIND_LOWRANK && (max_r = max(max_r, blk.rank))
            err_sq += blk.local_err^2
            norm_sq += blk.block_norm^2
        else
            bm = length(blk.row_range)
            bn = length(blk.col_range)
            r0 = first(blk.row_range)
            c0 = first(blk.col_range)
            updates = touched[idx]
            off = length(new_arena) + 1

            if blk.kind == KIND_DENSE
                M = Matrix{T}(reshape(@view(A.arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]), bm, bn))
                for (pi, pj, d) in updates
                    M[pi - r0 + 1, pj - c0 + 1] += d
                end
                bnorm = Float64(norm(M))
                append!(new_arena, vec(M))
                new_blocks[idx] = BlockDesc(blk.row_range, blk.col_range, blk.row_node, blk.col_node,
                                            off, length(M), min(bm, bn), KIND_DENSE, 0.0, bnorm)
                norm_sq += bnorm^2
            else
                r = blk.rank
                k = length(updates)
                U_aug = zeros(T, bm, r + k)
                Vt_aug = zeros(T, r + k, bn)
                if r > 0
                    u_end = blk.data_offset + bm * r - 1
                    U_aug[:, 1:r] .= reshape(@view(A.arena[blk.data_offset:u_end]), bm, r)
                    Vt_aug[1:r, :] .= reshape(@view(A.arena[(u_end + 1):(blk.data_offset + blk.data_len - 1)]), r, bn)
                end
                for (t, (pi, pj, d)) in enumerate(updates)
                    U_aug[pi - r0 + 1, r + t] = d
                    Vt_aug[r + t, pj - c0 + 1] = one(T)
                end
                U_new, Vt_new, r_new, trunc_err, bnorm = _recompress_lowrank(U_aug, Vt_aug, A.tol)
                lerr = hypot(blk.local_err, trunc_err)
                append!(new_arena, vec(U_new))
                append!(new_arena, vec(Vt_new))
                new_blocks[idx] = BlockDesc(blk.row_range, blk.col_range, blk.row_node, blk.col_node,
                                            off, length(U_new) + length(Vt_new), r_new, KIND_LOWRANK, lerr, bnorm)
                max_r = max(max_r, r_new)
                err_sq += lerr^2
                norm_sq += bnorm^2
            end
        end
    end

    A.arena = new_arena
    A.blocks = new_blocks
    empty!(A.delta.diffs)
    A.delta.compactions += 1
    A.err_bound = sqrt(err_sq)
    A.frob_norm = sqrt(norm_sq)
    A.max_rank_stored = max_r
    A.task_blocks = _build_task_schedule(A.blocks, length(A.task_blocks))
    for tb in A.workspace.tmp_bufs
        length(tb) < max_r && resize!(tb, max_r)
    end
    return A
end

function frob_upper_bound(A::HyperArray)
    dnorm = isempty(A.delta.diffs) ? 0.0 : sqrt(Float64(sum(abs2, values(A.delta.diffs))))
    snorm = isempty(A.delta.compacted_sparse) ? 0.0 : sqrt(Float64(sum(abs2, values(A.delta.compacted_sparse))))
    return A.frob_norm + dnorm + snorm
end

frob_upper_bound(E::LazyHyperExpr) = E.norm_upper

function LinearAlgebra.dot(A::HyperArray{T1, N}, B::HyperArray{T2, N}) where {T1, T2, N}
    if A.tt !== nothing && B.tt !== nothing
        return _tt_dot(A, B)
    elseif A.layout_tag == LAYOUT_DENSE && B.layout_tag == LAYOUT_DENSE
        size(A) == size(B) || throw(DimensionMismatch("dot boyut uyumsuzlugu"))
        return dot(A.arena, B.arena)
    end
    return invoke(dot, Tuple{AbstractArray, AbstractArray}, A, B)
end

function LinearAlgebra.norm(A::HyperArray{T, N}, p::Real=2) where {T, N}
    if p == 2
        if A.tt !== nothing
            return sqrt(max(0.0, Float64(real(_tt_dot(A, A)))))
        elseif A.layout_tag == LAYOUT_DENSE
            return Float64(norm(A.arena))
        end
    end
    return invoke(norm, Tuple{AbstractArray, Real}, A, p)
end

function Base.:+(A::HyperArray{T1, N}, B::HyperArray{T2, N}) where {T1, T2, N}
    if A.tt !== nothing && B.tt !== nothing
        return _tt_add(A, B, 1)
    end
    if N == 2
        size(A) == size(B) || throw(DimensionMismatch("Cannot add $(size(A)) and $(size(B))"))
        PT = promote_type(T1, T2)
        return LazyHyperExpr{PT}(:add, (A, B), size(A), err_upper_bound(A) + err_upper_bound(B), frob_upper_bound(A) + frob_upper_bound(B))
    end
    return invoke(+, Tuple{AbstractArray, AbstractArray}, A, B)
end

function Base.:-(A::HyperArray{T1, N}, B::HyperArray{T2, N}) where {T1, T2, N}
    if A.tt !== nothing && B.tt !== nothing
        return _tt_add(A, B, -1)
    end
    if N == 2
        size(A) == size(B) || throw(DimensionMismatch("Cannot subtract $(size(A)) and $(size(B))"))
        PT = promote_type(T1, T2)
        return LazyHyperExpr{PT}(:sub, (A, B), size(A), err_upper_bound(A) + err_upper_bound(B), frob_upper_bound(A) + frob_upper_bound(B))
    end
    return invoke(-, Tuple{AbstractArray, AbstractArray}, A, B)
end

function Base.:*(α::Number, A::HyperArray{T, N}) where {T, N}
    if A.tt !== nothing
        return _tt_scale(α, A)
    end
    if N == 2
        PT = promote_type(typeof(α), T)
        return LazyHyperExpr{PT}(:scale, (α, A), size(A), abs(α) * err_upper_bound(A), abs(α) * frob_upper_bound(A))
    end
    return invoke(*, Tuple{Number, AbstractArray}, α, A)
end

Base.:*(A::HyperArray, α::Number) = α * A
Base.:/(A::HyperArray, α::Number) = inv(α) * A
Base.:-(A::HyperArray) = (-1) * A

function _run_task_blocks!(y_loc::Vector{YT}, tmp::Vector{YT}, arena::Vector{T},
                           blocks::Vector{BlockDesc}, block_ids::Vector{Int},
                           x_in::AbstractVector) where {T, YT}
    fill!(y_loc, zero(YT))
    oneT = one(YT)
    @inbounds for idx in block_ids
        blk = blocks[idx]
        y_sub = @view y_loc[blk.row_range]
        x_sub = @view x_in[blk.col_range]
        bm = length(blk.row_range)
        bn = length(blk.col_range)
        if blk.kind == KIND_DENSE
            B = reshape(@view(arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]), bm, bn)
            mul!(y_sub, B, x_sub, oneT, oneT)
        elseif blk.rank > 0
            r = blk.rank
            u_end = blk.data_offset + bm * r - 1
            U = reshape(@view(arena[blk.data_offset:u_end]), bm, r)
            Vt = reshape(@view(arena[(u_end + 1):(blk.data_offset + blk.data_len - 1)]), r, bn)
            t_view = @view tmp[1:r]
            mul!(t_view, Vt, x_sub)
            mul!(y_sub, U, t_view, oneT, oneT)
        end
    end
end

function _run_task_blocks_adj!(y_loc::Vector{YT}, tmp::Vector{YT}, arena::Vector{T},
                               blocks::Vector{BlockDesc}, block_ids::Vector{Int},
                               x_in::AbstractVector) where {T, YT}
    fill!(y_loc, zero(YT))
    oneT = one(YT)
    @inbounds for idx in block_ids
        blk = blocks[idx]
        y_sub = @view y_loc[blk.col_range]
        x_sub = @view x_in[blk.row_range]
        bm = length(blk.row_range)
        bn = length(blk.col_range)
        if blk.kind == KIND_DENSE
            B = reshape(@view(arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]), bm, bn)
            mul!(y_sub, adjoint(B), x_sub, oneT, oneT)
        elseif blk.rank > 0
            r = blk.rank
            u_end = blk.data_offset + bm * r - 1
            U = reshape(@view(arena[blk.data_offset:u_end]), bm, r)
            Vt = reshape(@view(arena[(u_end + 1):(blk.data_offset + blk.data_len - 1)]), r, bn)
            t_view = @view tmp[1:r]
            mul!(t_view, adjoint(U), x_sub)
            mul!(y_sub, adjoint(Vt), t_view, oneT, oneT)
        end
    end
end

function _run_task_blocks_h2!(y_loc::Vector{YT}, yh_loc::Vector{YT}, tmp::Vector{YT},
                              arena::Vector{T}, blocks::Vector{BlockDesc}, block_ids::Vector{Int},
                              x_in::AbstractVector, x_hat::Vector{YT},
                              rb::ClusterBasis, cb::ClusterBasis) where {T, YT}
    fill!(y_loc, zero(YT))
    fill!(yh_loc, zero(YT))
    oneT = one(YT)
    @inbounds for idx in block_ids
        blk = blocks[idx]
        if blk.kind == KIND_COUPLING
            blk.data_len == 0 && continue
            kr = Int(rb.ranks[blk.row_node])
            kc = Int(cb.ranks[blk.col_node])
            (kr == 0 || kc == 0) && continue
            rc = rb.coeff_offset[blk.row_node]
            cc = cb.coeff_offset[blk.col_node]
            S = reshape(@view(arena[blk.data_offset:(blk.data_offset + kr * kc - 1)]), kr, kc)
            mul!(@view(yh_loc[rc:(rc + kr - 1)]), S, @view(x_hat[cc:(cc + kc - 1)]), oneT, oneT)
        elseif blk.kind == KIND_DENSE
            bm = length(blk.row_range)
            bn = length(blk.col_range)
            B = reshape(@view(arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]), bm, bn)
            mul!(@view(y_loc[blk.row_range]), B, @view(x_in[blk.col_range]), oneT, oneT)
        elseif blk.rank > 0
            bm = length(blk.row_range)
            bn = length(blk.col_range)
            r = blk.rank
            u_end = blk.data_offset + bm * r - 1
            U = reshape(@view(arena[blk.data_offset:u_end]), bm, r)
            Vt = reshape(@view(arena[(u_end + 1):(blk.data_offset + blk.data_len - 1)]), r, bn)
            t_view = @view tmp[1:r]
            mul!(t_view, Vt, @view(x_in[blk.col_range]))
            mul!(@view(y_loc[blk.row_range]), U, t_view, oneT, oneT)
        end
    end
end

function _run_task_blocks_h2_adj!(y_loc::Vector{YT}, yh_loc::Vector{YT}, tmp::Vector{YT},
                                  arena::Vector{T}, blocks::Vector{BlockDesc}, block_ids::Vector{Int},
                                  x_in::AbstractVector, x_hat_row::Vector{YT},
                                  rb::ClusterBasis, cb::ClusterBasis) where {T, YT}
    fill!(y_loc, zero(YT))
    fill!(yh_loc, zero(YT))
    oneT = one(YT)
    @inbounds for idx in block_ids
        blk = blocks[idx]
        if blk.kind == KIND_COUPLING
            blk.data_len == 0 && continue
            kr = Int(rb.ranks[blk.row_node])
            kc = Int(cb.ranks[blk.col_node])
            (kr == 0 || kc == 0) && continue
            rc = rb.coeff_offset[blk.row_node]
            cc = cb.coeff_offset[blk.col_node]
            S = reshape(@view(arena[blk.data_offset:(blk.data_offset + kr * kc - 1)]), kr, kc)
            mul!(@view(yh_loc[cc:(cc + kc - 1)]), adjoint(S), @view(x_hat_row[rc:(rc + kr - 1)]), oneT, oneT)
        elseif blk.kind == KIND_DENSE
            bm = length(blk.row_range)
            bn = length(blk.col_range)
            B = reshape(@view(arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]), bm, bn)
            mul!(@view(y_loc[blk.col_range]), adjoint(B), @view(x_in[blk.row_range]), oneT, oneT)
        elseif blk.rank > 0
            bm = length(blk.row_range)
            bn = length(blk.col_range)
            r = blk.rank
            u_end = blk.data_offset + bm * r - 1
            U = reshape(@view(arena[blk.data_offset:u_end]), bm, r)
            Vt = reshape(@view(arena[(u_end + 1):(blk.data_offset + blk.data_len - 1)]), r, bn)
            t_view = @view tmp[1:r]
            mul!(t_view, adjoint(U), @view(x_in[blk.row_range]))
            mul!(@view(y_loc[blk.col_range]), adjoint(Vt), t_view, oneT, oneT)
        end
    end
end

function _h2_upward!(x_hat::Vector{YT}, arena::Vector{T}, ct::ClusterTree,
                     cb::ClusterBasis, x_in::AbstractVector) where {T, YT}
    fill!(x_hat, zero(YT))
    oneT = one(YT)
    zeroT = zero(YT)
    n_leaves = length(ct.leaf_nodes)

    if n_leaves <= 16
        @inbounds for li in 1:n_leaves
            u = ct.leaf_nodes[li]
            k = Int(cb.ranks[u])
            k == 0 && continue
            node = ct.nodes[u]
            m_u = length(node.range)
            off = cb.leaf_offset[u]
            V = reshape(@view(arena[off:(off + m_u * k - 1)]), m_u, k)
            co = cb.coeff_offset[u]
            mul!(@view(x_hat[co:(co + k - 1)]), V', @view(x_in[node.range]))
        end
    else
        Threads.@threads for li in 1:n_leaves
            u = ct.leaf_nodes[li]
            k = Int(cb.ranks[u])
            k == 0 && continue
            node = ct.nodes[u]
            m_u = length(node.range)
            off = cb.leaf_offset[u]
            V = reshape(@view(arena[off:(off + m_u * k - 1)]), m_u, k)
            co = cb.coeff_offset[u]
            mul!(@view(x_hat[co:(co + k - 1)]), V', @view(x_in[node.range]))
        end
    end

    @inbounds for u in length(ct.nodes):-1:1
        node = ct.nodes[u]
        node.left == 0 && continue
        k = Int(cb.ranks[u])
        k == 0 && continue
        co = cb.coeff_offset[u]
        xh_u = @view x_hat[co:(co + k - 1)]
        c1 = node.left
        c2 = node.right
        k1 = Int(cb.ranks[c1])
        k2 = Int(cb.ranks[c2])
        has_c1 = k1 > 0
        if has_c1
            off1 = cb.el_offset[u]
            E1 = reshape(@view(arena[off1:(off1 + k1 * k - 1)]), k1, k)
            co1 = cb.coeff_offset[c1]
            mul!(xh_u, E1', @view(x_hat[co1:(co1 + k1 - 1)]), oneT, zeroT)
        end
        if k2 > 0
            off2 = cb.er_offset[u]
            E2 = reshape(@view(arena[off2:(off2 + k2 * k - 1)]), k2, k)
            co2 = cb.coeff_offset[c2]
            mul!(xh_u, E2', @view(x_hat[co2:(co2 + k2 - 1)]), oneT, has_c1 ? oneT : zeroT)
        end
    end
end

function _h2_downward!(y_acc::Vector{YT}, yh::Vector{YT}, arena::Vector{T},
                       rt::ClusterTree, rb::ClusterBasis) where {T, YT}
    oneT = one(YT)
    @inbounds for u in 1:length(rt.nodes)
        node = rt.nodes[u]
        node.left == 0 && continue
        k = Int(rb.ranks[u])
        k == 0 && continue
        co = rb.coeff_offset[u]
        yh_u = @view yh[co:(co + k - 1)]
        c1 = node.left
        c2 = node.right
        k1 = Int(rb.ranks[c1])
        k2 = Int(rb.ranks[c2])
        if k1 > 0
            off1 = rb.el_offset[u]
            E1 = reshape(@view(arena[off1:(off1 + k1 * k - 1)]), k1, k)
            co1 = rb.coeff_offset[c1]
            mul!(@view(yh[co1:(co1 + k1 - 1)]), E1, yh_u, oneT, oneT)
        end
        if k2 > 0
            off2 = rb.er_offset[u]
            E2 = reshape(@view(arena[off2:(off2 + k2 * k - 1)]), k2, k)
            co2 = rb.coeff_offset[c2]
            mul!(@view(yh[co2:(co2 + k2 - 1)]), E2, yh_u, oneT, oneT)
        end
    end

    n_leaves = length(rt.leaf_nodes)
    if n_leaves <= 16
        @inbounds for li in 1:n_leaves
            u = rt.leaf_nodes[li]
            k = Int(rb.ranks[u])
            k == 0 && continue
            node = rt.nodes[u]
            m_u = length(node.range)
            off = rb.leaf_offset[u]
            U = reshape(@view(arena[off:(off + m_u * k - 1)]), m_u, k)
            co = rb.coeff_offset[u]
            mul!(@view(y_acc[node.range]), U, @view(yh[co:(co + k - 1)]), oneT, oneT)
        end
    else
        Threads.@threads for li in 1:n_leaves
            u = rt.leaf_nodes[li]
            k = Int(rb.ranks[u])
            k == 0 && continue
            node = rt.nodes[u]
            m_u = length(node.range)
            off = rb.leaf_offset[u]
            U = reshape(@view(arena[off:(off + m_u * k - 1)]), m_u, k)
            co = rb.coeff_offset[u]
            mul!(@view(y_acc[node.range]), U, @view(yh[co:(co + k - 1)]), oneT, oneT)
        end
    end
end

function mul!(y::AbstractVector, A::HyperArray{T, 2}, x::AbstractVector, α::Number, β::Number) where {T}
    m, n = A.dims
    length(x) == n || throw(DimensionMismatch("x length $(length(x)) != $n"))
    length(y) == m || throw(DimensionMismatch("y length $(length(y)) != $m"))

    YT = eltype(y)
    αT = convert(YT, α)
    βT = convert(YT, β)
    oneT = one(YT)

    if iszero(βT)
        fill!(y, zero(YT))
    elseif !isone(βT)
        y .*= βT
    end

    if A.layout_tag == LAYOUT_DENSE
        x_vec = x isa AbstractVector{T} ? x : collect(T, x)
        M = reshape(A.arena, m, n)
        mul!(y, M, x_vec, αT, oneT)
        return y
    elseif A.layout_tag == LAYOUT_BUTTERFLY
        x_vec = x isa AbstractVector{YT} ? x : collect(YT, x)
        return _bf_mul!(y, A, x_vec, αT, oneT)
    elseif A.layout_tag == LAYOUT_TT
        c1, c2 = A.tt.cores[1], A.tt.cores[2]
        r = c1.r_right
        U = reshape(@view(A.arena[c1.data_offset:(c1.data_offset + c1.data_len - 1)]), m, r)
        Vt = reshape(@view(A.arena[c2.data_offset:(c2.data_offset + c2.data_len - 1)]), r, n)
        x_vec = x isa AbstractVector{YT} ? x : collect(YT, x)
        tmp = Vt * x_vec
        mul!(y, U, tmp, αT, oneT)
        return y
    end

    ntasks = length(A.task_blocks)
    col_c = A.col_basis === nothing ? 0 : A.col_basis.total_coeff
    row_c = A.row_basis === nothing ? 0 : A.row_basis.total_coeff
    use_ws = (YT === T) && trylock(A.ws_lock)
    ws = use_ws ? A.workspace : _make_workspace(YT, m, n, ntasks, A.max_rank_stored, col_c, row_c)

    try
        ct = A.col_tree
        has_col_perm = (ct !== nothing && !isempty(ct.perm))
        x_in = if has_col_perm
            xp = ws.x_perm
            cperm = ct.perm
            @inbounds for pj in 1:n
                xp[pj] = convert(YT, x[cperm[pj]])
            end
            xp
        else
            x isa AbstractVector{YT} ? x : collect(YT, x)
        end

        _with_single_blas_thread() do
            if A.layout_tag == LAYOUT_H2
                rb = A.row_basis::ClusterBasis
                cb = A.col_basis::ClusterBasis
                rt = A.row_tree::ClusterTree
                ct_tree = A.col_tree::ClusterTree

                _h2_upward!(ws.x_hat, A.arena, ct_tree, cb, x_in)

                if ntasks == 1
                    _run_task_blocks_h2!(ws.y_bufs[1], ws.yh_bufs[1], ws.tmp_bufs[1],
                                         A.arena, A.blocks, A.task_blocks[1], x_in, ws.x_hat, rb, cb)
                else
                    @sync for t in 1:ntasks
                        Threads.@spawn _run_task_blocks_h2!(ws.y_bufs[t], ws.yh_bufs[t], ws.tmp_bufs[t],
                                                            A.arena, A.blocks, A.task_blocks[t], x_in, ws.x_hat, rb, cb)
                    end
                    yh1 = ws.yh_bufs[1]
                    for t in 2:ntasks
                        yht = ws.yh_bufs[t]
                        @inbounds for i in 1:row_c
                            yh1[i] += yht[i]
                        end
                    end
                end

                _h2_downward!(ws.y_bufs[1], ws.yh_bufs[1], A.arena, rt, rb)
            else
                if ntasks == 1
                    _run_task_blocks!(ws.y_bufs[1], ws.tmp_bufs[1], A.arena, A.blocks, A.task_blocks[1], x_in)
                else
                    @sync for t in 1:ntasks
                        Threads.@spawn _run_task_blocks!(ws.y_bufs[t], ws.tmp_bufs[t], A.arena, A.blocks, A.task_blocks[t], x_in)
                    end
                end
            end
        end

        if !isempty(A.delta.compacted_sparse)
            yb1 = ws.y_bufs[1]
            @inbounds for ((pi, pj), d) in A.delta.compacted_sparse
                yb1[pi] += convert(YT, d) * x_in[pj]
            end
        end
        if !isempty(A.delta.diffs)
            yb1 = ws.y_bufs[1]
            @inbounds for ((pi, pj), d) in A.delta.diffs
                yb1[pi] += convert(YT, d) * x_in[pj]
            end
        end

        rt = A.row_tree
        has_row_perm = (rt !== nothing && !isempty(rt.perm))
        ybufs = ws.y_bufs
        if has_row_perm
            rperm = rt.perm
            @inbounds for pi in 1:m
                s = ybufs[1][pi]
                for t in 2:ntasks
                    s += ybufs[t][pi]
                end
                y[rperm[pi]] += αT * s
            end
        else
            @inbounds for pi in 1:m
                s = ybufs[1][pi]
                for t in 2:ntasks
                    s += ybufs[t][pi]
                end
                y[pi] += αT * s
            end
        end
    finally
        use_ws && unlock(A.ws_lock)
    end
    return y
end

mul!(y::AbstractVector, A::HyperArray{T, 2}, x::AbstractVector) where {T} = mul!(y, A, x, true, false)

function mul!(y::AbstractVector, adjA::Adjoint{T, HyperArray{T, 2}}, x::AbstractVector, α::Number, β::Number) where {T}
    A = parent(adjA)
    m, n = A.dims
    length(x) == m || throw(DimensionMismatch("x length $(length(x)) != $m"))
    length(y) == n || throw(DimensionMismatch("y length $(length(y)) != $n"))

    YT = eltype(y)
    αT = convert(YT, α)
    βT = convert(YT, β)
    oneT = one(YT)

    if iszero(βT)
        fill!(y, zero(YT))
    elseif !isone(βT)
        y .*= βT
    end

    if A.layout_tag == LAYOUT_DENSE
        x_vec = x isa AbstractVector{T} ? x : collect(T, x)
        M = reshape(A.arena, m, n)
        mul!(y, adjoint(M), x_vec, αT, oneT)
        return y
    elseif A.layout_tag == LAYOUT_BUTTERFLY
        x_vec = x isa AbstractVector{YT} ? x : collect(YT, x)
        return _bf_adjoint_mul!(y, A, x_vec, αT, oneT)
    elseif A.layout_tag == LAYOUT_TT
        c1, c2 = A.tt.cores[1], A.tt.cores[2]
        r = c1.r_right
        U = reshape(@view(A.arena[c1.data_offset:(c1.data_offset + c1.data_len - 1)]), m, r)
        Vt = reshape(@view(A.arena[c2.data_offset:(c2.data_offset + c2.data_len - 1)]), r, n)
        x_vec = x isa AbstractVector{YT} ? x : collect(YT, x)
        tmp = adjoint(U) * x_vec
        mul!(y, adjoint(Vt), tmp, αT, oneT)
        return y
    end

    ntasks = length(A.task_blocks)
    col_c = A.col_basis === nothing ? 0 : A.col_basis.total_coeff
    row_c = A.row_basis === nothing ? 0 : A.row_basis.total_coeff
    ws = _make_workspace(YT, n, m, ntasks, A.max_rank_stored, row_c, col_c)

    rt = A.row_tree
    has_row_perm = (rt !== nothing && !isempty(rt.perm))
    x_in = if has_row_perm
        xp = ws.x_perm
        rperm = rt.perm
        @inbounds for pi in 1:m
            xp[pi] = convert(YT, x[rperm[pi]])
        end
        xp
    else
        x isa AbstractVector{YT} ? x : collect(YT, x)
    end

    _with_single_blas_thread() do
        if A.layout_tag == LAYOUT_H2
            rb = A.row_basis::ClusterBasis
            cb = A.col_basis::ClusterBasis
            rt_tree = A.row_tree::ClusterTree
            ct_tree = A.col_tree::ClusterTree

            _h2_upward!(ws.x_hat, A.arena, rt_tree, rb, x_in)

            if ntasks == 1
                _run_task_blocks_h2_adj!(ws.y_bufs[1], ws.yh_bufs[1], ws.tmp_bufs[1],
                                         A.arena, A.blocks, A.task_blocks[1], x_in, ws.x_hat, rb, cb)
            else
                @sync for t in 1:ntasks
                    Threads.@spawn _run_task_blocks_h2_adj!(ws.y_bufs[t], ws.yh_bufs[t], ws.tmp_bufs[t],
                                                            A.arena, A.blocks, A.task_blocks[t], x_in, ws.x_hat, rb, cb)
                end
                yh1 = ws.yh_bufs[1]
                for t in 2:ntasks
                    yht = ws.yh_bufs[t]
                    @inbounds for i in 1:col_c
                        yh1[i] += yht[i]
                    end
                end
            end

            _h2_downward!(ws.y_bufs[1], ws.yh_bufs[1], A.arena, ct_tree, cb)
        else
            if ntasks == 1
                _run_task_blocks_adj!(ws.y_bufs[1], ws.tmp_bufs[1], A.arena, A.blocks, A.task_blocks[1], x_in)
            else
                @sync for t in 1:ntasks
                    Threads.@spawn _run_task_blocks_adj!(ws.y_bufs[t], ws.tmp_bufs[t], A.arena, A.blocks, A.task_blocks[t], x_in)
                end
            end
        end
    end

    for src in (A.delta.compacted_sparse, A.delta.diffs)
        isempty(src) && continue
        yb1 = ws.y_bufs[1]
        @inbounds for ((pi, pj), d) in src
            yb1[pj] += conj(convert(YT, d)) * x_in[pi]
        end
    end

    ct = A.col_tree
    has_col_perm = (ct !== nothing && !isempty(ct.perm))
    ybufs = ws.y_bufs
    if has_col_perm
        cperm = ct.perm
        @inbounds for pj in 1:n
            s = ybufs[1][pj]
            for t in 2:ntasks
                s += ybufs[t][pj]
            end
            y[cperm[pj]] += αT * s
        end
    else
        @inbounds for pj in 1:n
            s = ybufs[1][pj]
            for t in 2:ntasks
                s += ybufs[t][pj]
            end
            y[pj] += αT * s
        end
    end
    return y
end

mul!(y::AbstractVector, adjA::Adjoint{T, HyperArray{T, 2}}, x::AbstractVector) where {T} = mul!(y, adjA, x, true, false)

const HyperOperand{T} = Union{HyperArray{T, 2}, LazyHyperExpr{T}}

Base.adjoint(E::LazyHyperExpr{T}) where {T} = LazyHyperExpr{T}(:adjoint, (E,), (E.dims[2], E.dims[1]), E.err_bound, E.norm_upper)

function Base.:*(α::Number, E::LazyHyperExpr{T}) where {T}
    PT = promote_type(typeof(α), T)
    return LazyHyperExpr{PT}(:scale, (α, E), size(E), abs(α) * err_upper_bound(E), abs(α) * frob_upper_bound(E))
end

Base.:*(E::LazyHyperExpr, α::Number) = α * E
Base.:/(E::LazyHyperExpr, α::Number) = inv(α) * E
Base.:-(E::LazyHyperExpr) = (-1) * E

function Base.:+(A::LazyHyperExpr{T1}, B::HyperOperand{T2}) where {T1, T2}
    size(A) == size(B) || throw(DimensionMismatch("Cannot add $(size(A)) and $(size(B))"))
    PT = promote_type(T1, T2)
    return LazyHyperExpr{PT}(:add, (A, B), size(A), err_upper_bound(A) + err_upper_bound(B), frob_upper_bound(A) + frob_upper_bound(B))
end

function Base.:+(A::HyperArray{T1, 2}, B::LazyHyperExpr{T2}) where {T1, T2}
    size(A) == size(B) || throw(DimensionMismatch("Cannot add $(size(A)) and $(size(B))"))
    PT = promote_type(T1, T2)
    return LazyHyperExpr{PT}(:add, (A, B), size(A), err_upper_bound(A) + err_upper_bound(B), frob_upper_bound(A) + frob_upper_bound(B))
end

function Base.:-(A::LazyHyperExpr{T1}, B::HyperOperand{T2}) where {T1, T2}
    size(A) == size(B) || throw(DimensionMismatch("Cannot subtract $(size(A)) and $(size(B))"))
    PT = promote_type(T1, T2)
    return LazyHyperExpr{PT}(:sub, (A, B), size(A), err_upper_bound(A) + err_upper_bound(B), frob_upper_bound(A) + frob_upper_bound(B))
end

function Base.:-(A::HyperArray{T1, 2}, B::LazyHyperExpr{T2}) where {T1, T2}
    size(A) == size(B) || throw(DimensionMismatch("Cannot subtract $(size(A)) and $(size(B))"))
    PT = promote_type(T1, T2)
    return LazyHyperExpr{PT}(:sub, (A, B), size(A), err_upper_bound(A) + err_upper_bound(B), frob_upper_bound(A) + frob_upper_bound(B))
end

function Base.:*(A::HyperOperand{T1}, B::HyperOperand{T2}) where {T1, T2}
    size(A, 2) == size(B, 1) || throw(DimensionMismatch("Cannot multiply $(size(A)) and $(size(B))"))
    PT = promote_type(T1, T2)
    nA, nB = frob_upper_bound(A), frob_upper_bound(B)
    eA, eB = err_upper_bound(A), err_upper_bound(B)
    eb = nA * eB + nB * eA + eA * eB
    return LazyHyperExpr{PT}(:mul, (A, B), (size(A, 1), size(B, 2)), eb, nA * nB)
end

Base.BroadcastStyle(::Type{<:HyperArray{T, 2}}) where {T} = HyperBroadcastStyle()
Base.BroadcastStyle(::Type{<:LazyHyperExpr}) = HyperBroadcastStyle()
Base.BroadcastStyle(::HyperBroadcastStyle, ::Broadcast.DefaultArrayStyle{0}) = HyperBroadcastStyle()
Base.BroadcastStyle(::HyperBroadcastStyle, ::Broadcast.DefaultArrayStyle{N}) where {N} = Broadcast.DefaultArrayStyle{N}()

_try_fuse_arg(x::HyperOperand) = x
_try_fuse_arg(x::Number) = x
_try_fuse_arg(bc::Broadcast.Broadcasted) = _try_fuse_lazy(bc)
_try_fuse_arg(_) = nothing

function _try_fuse_lazy(bc::Broadcast.Broadcasted)
    f = bc.f
    nargs = length(bc.args)
    if nargs == 1
        a1 = _try_fuse_arg(bc.args[1])
        a1 === nothing && return nothing
        if f === (-) && a1 isa HyperOperand
            return -a1
        elseif f === (+) && a1 isa HyperOperand
            return a1
        end
        return nothing
    elseif nargs == 2
        a1 = _try_fuse_arg(bc.args[1])
        a2 = _try_fuse_arg(bc.args[2])
        (a1 === nothing || a2 === nothing) && return nothing
        if f === (*)
            if a1 isa Number && a2 isa HyperOperand
                return a1 * a2
            elseif a1 isa HyperOperand && a2 isa Number
                return a1 * a2
            end
        elseif f === (/)
            if a1 isa HyperOperand && a2 isa Number
                return a1 / a2
            end
        elseif f === (+) && a1 isa HyperOperand && a2 isa HyperOperand
            return a1 + a2
        elseif f === (-) && a1 isa HyperOperand && a2 isa HyperOperand
            return a1 - a2
        end
    end
    return nothing
end

function Base.copy(bc::Broadcast.Broadcasted{HyperBroadcastStyle})
    fused = _try_fuse_lazy(bc)
    fused !== nothing && return fused
    bc_dense = Broadcast.Broadcasted{Broadcast.DefaultArrayStyle{2}}(bc.f, bc.args, axes(bc))
    return copy(bc_dense)
end

function _mul_lazy_adj!(y::AbstractVector, X, x::AbstractVector, α::Number)
    if X isa HyperArray{<:Any, 2}
        mul!(y, adjoint(X), x, α, true)
    elseif X isa LazyHyperExpr
        if X.op === :adjoint
            mul!(y, X.args[1], x, α, true)
        elseif X.op === :scale
            s, A = X.args
            _mul_lazy_adj!(y, A, x, α * conj(s))
        elseif X.op === :add
            A, B = X.args
            _mul_lazy_adj!(y, A, x, α)
            _mul_lazy_adj!(y, B, x, α)
        elseif X.op === :sub
            A, B = X.args
            _mul_lazy_adj!(y, A, x, α)
            _mul_lazy_adj!(y, B, x, -α)
        elseif X.op === :mul
            A, B = X.args
            tmp = zeros(promote_type(eltype(y), eltype(x)), size(A, 2))
            _mul_lazy_adj!(tmp, A, x, true)
            _mul_lazy_adj!(y, B, tmp, α)
        else
            error("Bilinmeyen LazyHyperExpr operatörü: $(X.op)")
        end
    end
    return y
end

function mul!(y::AbstractVector, E::LazyHyperExpr, x::AbstractVector, α::Number, β::Number)
    YT = eltype(y)
    if iszero(β)
        fill!(y, zero(YT))
    elseif !isone(β)
        y .*= convert(YT, β)
    end

    if E.op === :adjoint
        _mul_lazy_adj!(y, E.args[1], x, α)
    elseif E.op === :scale
        s, A = E.args
        mul!(y, A, x, α * s, true)
    elseif E.op === :add
        A, B = E.args
        mul!(y, A, x, α, true)
        mul!(y, B, x, α, true)
    elseif E.op === :sub
        A, B = E.args
        mul!(y, A, x, α, true)
        mul!(y, B, x, -α, true)
    elseif E.op === :mul
        A, B = E.args
        tmp = Vector{promote_type(YT, eltype(x))}(undef, size(B, 1))
        mul!(tmp, B, x, true, false)
        mul!(y, A, tmp, α, true)
    else
        error("Bilinmeyen LazyHyperExpr operatörü: $(E.op)")
    end
    return y
end

mul!(y::AbstractVector, E::LazyHyperExpr, x::AbstractVector) = mul!(y, E, x, true, false)

function Base.:*(E::LazyHyperExpr{T}, x::AbstractVector{S}) where {T, S}
    size(E, 2) == length(x) || throw(DimensionMismatch("LazyHyperExpr $(size(E)) * vector $(length(x))"))
    y = Vector{promote_type(T, S)}(undef, size(E, 1))
    mul!(y, E, x, true, false)
    return y
end
