function _build_nested_basis(tree::ClusterTree, lr_blocks::Vector{RawBlock{T}},
                             side::Symbol, h2_tol::Float64) where {T}
    M = length(tree.nodes)
    B = length(lr_blocks)

    depths = ones(Int, M)
    for u in 2:M
        p = tree.nodes[u].parent
        depths[u] = p > 0 ? (depths[p] + 1) : 1
    end
    max_d = maximum(depths)

    direct_blocks = [Int[] for _ in 1:M]
    node_of_block = Vector{Int32}(undef, B)
    weighted_mats = Vector{Matrix{T}}(undef, B)
    col_scales = Vector{Vector{Float64}}(undef, B)

    for (b, rb) in enumerate(lr_blocks)
        if rb.rank == 0
            node_of_block[b] = Int32(0)
            weighted_mats[b] = zeros(T, 0, 0)
            col_scales[b] = Float64[]
            continue
        end
        if side === :row
            u = rb.row_node
            node_of_block[b] = u
            weighted_mats[b] = rb.A1
            col_scales[b] = Float64[]
            push!(direct_blocks[u], b)
        else
            u = rb.col_node
            node_of_block[b] = u
            U = rb.A1
            Vt = rb.A2::Matrix{T}
            r = rb.rank
            scales = Vector{Float64}(undef, r)
            V_w = Matrix{T}(undef, size(Vt, 2), r)
            @inbounds for k in 1:r
                sc = Float64(norm(@view(U[:, k])))
                scales[k] = sc
                for j in 1:size(Vt, 2)
                    V_w[j, k] = conj(Vt[k, j]) * sc
                end
            end
            weighted_mats[b] = V_w
            col_scales[b] = scales
            push!(direct_blocks[u], b)
        end
    end

    active = [Int[] for _ in 1:M]
    active[1] = copy(direct_blocks[1])
    for u in 2:M
        p = tree.nodes[u].parent
        if p > 0 && !isempty(active[p])
            active[u] = isempty(direct_blocks[u]) ? copy(active[p]) : vcat(active[p], direct_blocks[u])
        else
            active[u] = copy(direct_blocks[u])
        end
    end

    ranks = zeros(Int32, M)
    leaf_mats = Vector{Union{Nothing, Matrix{T}}}(nothing, M)
    el_mats = Vector{Union{Nothing, Matrix{T}}}(nothing, M)
    er_mats = Vector{Union{Nothing, Matrix{T}}}(nothing, M)
    node_coeffs = [Dict{Int, Matrix{T}}() for _ in 1:M]
    final_proj = Vector{Matrix{T}}(undef, B)
    for b in 1:B
        final_proj[b] = zeros(T, 0, lr_blocks[b].rank)
    end
    err_sq_by_depth = zeros(Float64, max_d)

    for u in M:-1:1
        blks = active[u]
        isempty(blks) && continue
        node = tree.nodes[u]
        total_cols = 0
        for b in blks
            total_cols += lr_blocks[b].rank
        end
        total_cols == 0 && continue

        if node.left == 0
            m_u = length(node.range)
            W = Matrix{T}(undef, m_u, total_cols)
            col_pos = 1
            for b in blks
                r_b = lr_blocks[b].rank
                b_rng = tree.nodes[node_of_block[b]].range
                l_start = first(node.range) - first(b_rng) + 1
                l_end = last(node.range) - first(b_rng) + 1
                @views copyto!(W[:, col_pos:(col_pos + r_b - 1)], weighted_mats[b][l_start:l_end, :])
                col_pos += r_b
            end

            F = svd!(W)
            S = F.S
            total_norm = Float64(norm(S))
            k_u = 0
            tail_sq = 0.0
            if total_norm > 0.0
                target_sq = (h2_tol * total_norm)^2
                k_u = length(S)
                @inbounds for j in length(S):-1:1
                    s2 = Float64(S[j])^2
                    if tail_sq + s2 <= target_sq
                        tail_sq += s2
                        k_u = j - 1
                    else
                        break
                    end
                end
            end
            err_sq_by_depth[depths[u]] += tail_sq
            ranks[u] = Int32(k_u)
            if k_u > 0
                leaf_mats[u] = Matrix{T}(F.U[:, 1:k_u])
                proj_all = Diagonal(S[1:k_u]) * F.Vt[1:k_u, :]
            else
                leaf_mats[u] = zeros(T, m_u, 0)
                proj_all = zeros(T, 0, total_cols)
            end

            col_pos = 1
            for b in blks
                r_b = lr_blocks[b].rank
                sub = Matrix{T}(@view(proj_all[:, col_pos:(col_pos + r_b - 1)]))
                if node_of_block[b] == u
                    final_proj[b] = sub
                else
                    node_coeffs[u][b] = sub
                end
                col_pos += r_b
            end
        else
            c1 = node.left
            c2 = node.right
            k1 = Int(ranks[c1])
            k2 = Int(ranks[c2])
            rows_W = k1 + k2

            if rows_W == 0
                ranks[u] = Int32(0)
                for b in blks
                    r_b = lr_blocks[b].rank
                    if node_of_block[b] == u
                        final_proj[b] = zeros(T, 0, r_b)
                    else
                        node_coeffs[u][b] = zeros(T, 0, r_b)
                    end
                end
                empty!(node_coeffs[c1])
                empty!(node_coeffs[c2])
                continue
            end

            W = Matrix{T}(undef, rows_W, total_cols)
            col_pos = 1
            for b in blks
                r_b = lr_blocks[b].rank
                if k1 > 0
                    @views copyto!(W[1:k1, col_pos:(col_pos + r_b - 1)], node_coeffs[c1][b])
                end
                if k2 > 0
                    @views copyto!(W[(k1 + 1):rows_W, col_pos:(col_pos + r_b - 1)], node_coeffs[c2][b])
                end
                col_pos += r_b
            end
            empty!(node_coeffs[c1])
            empty!(node_coeffs[c2])

            F = svd!(W)
            S = F.S
            total_norm = Float64(norm(S))
            k_u = 0
            tail_sq = 0.0
            if total_norm > 0.0
                target_sq = (h2_tol * total_norm)^2
                k_u = length(S)
                @inbounds for j in length(S):-1:1
                    s2 = Float64(S[j])^2
                    if tail_sq + s2 <= target_sq
                        tail_sq += s2
                        k_u = j - 1
                    else
                        break
                    end
                end
            end
            err_sq_by_depth[depths[u]] += tail_sq
            ranks[u] = Int32(k_u)

            if k_u > 0
                el_mats[u] = k1 > 0 ? Matrix{T}(F.U[1:k1, 1:k_u]) : zeros(T, 0, k_u)
                er_mats[u] = k2 > 0 ? Matrix{T}(F.U[(k1 + 1):rows_W, 1:k_u]) : zeros(T, 0, k_u)
                proj_all = Diagonal(S[1:k_u]) * F.Vt[1:k_u, :]
            else
                el_mats[u] = zeros(T, k1, 0)
                er_mats[u] = zeros(T, k2, 0)
                proj_all = zeros(T, 0, total_cols)
            end

            col_pos = 1
            for b in blks
                r_b = lr_blocks[b].rank
                sub = Matrix{T}(@view(proj_all[:, col_pos:(col_pos + r_b - 1)]))
                if node_of_block[b] == u
                    final_proj[b] = sub
                else
                    node_coeffs[u][b] = sub
                end
                col_pos += r_b
            end
        end
    end

    if side === :col
        for b in 1:B
            scales = col_scales[b]
            isempty(scales) && continue
            P = final_proj[b]
            @inbounds for k in eachindex(scales)
                sc = scales[k]
                if sc > 0.0
                    inv_sc = inv(sc)
                    for i in 1:size(P, 1)
                        P[i, k] *= inv_sc
                    end
                else
                    for i in 1:size(P, 1)
                        P[i, k] = zero(T)
                    end
                end
            end
        end
    end

    basis_err = sum(sqrt.(err_sq_by_depth))
    return ranks, leaf_mats, el_mats, er_mats, final_proj, basis_err
end

function _pack_basis!(arena::Vector{T}, cursor::Int, tree::ClusterTree,
                      ranks::Vector{Int32}, leaf_mats, el_mats, er_mats,
                      basis_err::Float64) where {T}
    M = length(tree.nodes)
    leaf_offset = zeros(Int, M)
    el_offset = zeros(Int, M)
    er_offset = zeros(Int, M)
    coeff_offset = zeros(Int, M)

    c_cursor = 1
    start_cursor = cursor
    max_r = 0

    for u in 1:M
        k = Int(ranks[u])
        if k > 0
            coeff_offset[u] = c_cursor
            c_cursor += k
            k > max_r && (max_r = k)
        end
        node = tree.nodes[u]
        if node.left == 0
            lm = leaf_mats[u]
            if lm !== nothing && !isempty(lm)
                len = length(lm)
                leaf_offset[u] = cursor
                copyto!(arena, cursor, vec(lm), 1, len)
                cursor += len
            end
        else
            elm = el_mats[u]
            if elm !== nothing && !isempty(elm)
                len = length(elm)
                el_offset[u] = cursor
                copyto!(arena, cursor, vec(elm), 1, len)
                cursor += len
            end
            erm = er_mats[u]
            if erm !== nothing && !isempty(erm)
                len = length(erm)
                er_offset[u] = cursor
                copyto!(arena, cursor, vec(erm), 1, len)
                cursor += len
            end
        end
    end

    basis = ClusterBasis(ranks, leaf_offset, el_offset, er_offset, coeff_offset,
                         c_cursor - 1, cursor - start_cursor, max_r, basis_err)
    return basis, cursor
end

function _try_pack_h2(m::Int, n::Int, leaf_size::Int, rt::ClusterTree, ct::ClusterTree,
                      raw_blocks::Vector{RawBlock{T}}, tol::Float64, dirty_limit::Int,
                      rebuild_fn, force_h2::Bool) where {T}
    lr_indices = Int[]
    for (idx, rb) in enumerate(raw_blocks)
        rb.kind == KIND_LOWRANK && push!(lr_indices, idx)
    end
    if !force_h2 && length(lr_indices) < 16
        return nothing
    end

    lr_blocks = RawBlock{T}[raw_blocks[i] for i in lr_indices]
    h2_tol = 0.3 * tol / sqrt(max(rt.depth, ct.depth, 1))

    r_ranks, r_leaves, r_el, r_er, P_proj, r_err = _build_nested_basis(rt, lr_blocks, :row, h2_tol)
    c_ranks, c_leaves, c_el, c_er, Q_proj, c_err = _build_nested_basis(ct, lr_blocks, :col, h2_tol)

    r_basis_len = 0
    for u in eachindex(rt.nodes)
        r_leaves[u] !== nothing && (r_basis_len += length(r_leaves[u]))
        r_el[u] !== nothing && (r_basis_len += length(r_el[u]))
        r_er[u] !== nothing && (r_basis_len += length(r_er[u]))
    end
    c_basis_len = 0
    for u in eachindex(ct.nodes)
        c_leaves[u] !== nothing && (c_basis_len += length(c_leaves[u]))
        c_el[u] !== nothing && (c_basis_len += length(c_el[u]))
        c_er[u] !== nothing && (c_basis_len += length(c_er[u]))
    end

    dense_len = 0
    hmat_lr_len = 0
    coupling_len = 0
    lr_map = Dict{Int, Int}()
    for (k, orig_idx) in enumerate(lr_indices)
        lr_map[orig_idx] = k
    end

    for (idx, rb) in enumerate(raw_blocks)
        if rb.kind == KIND_DENSE
            dense_len += length(rb.A1)
        else
            hmat_lr_len += length(rb.A1) + (rb.A2 === nothing ? 0 : length(rb.A2))
            if rb.rank > 0
                kr = Int(r_ranks[rb.row_node])
                kc = Int(c_ranks[rb.col_node])
                coupling_len += kr * kc
            end
        end
    end

    h2_total_len = r_basis_len + c_basis_len + dense_len + coupling_len
    hmat_total_len = dense_len + hmat_lr_len

    if !force_h2 && h2_total_len >= hmat_total_len
        return nothing
    end

    arena = Vector{T}(undef, h2_total_len)
    cursor = 1
    row_basis, cursor = _pack_basis!(arena, cursor, rt, r_ranks, r_leaves, r_el, r_er, r_err)
    col_basis, cursor = _pack_basis!(arena, cursor, ct, c_ranks, c_leaves, c_el, c_er, c_err)

    blocks = Vector{BlockDesc}(undef, length(raw_blocks))
    parents = zeros(Int32, length(raw_blocks))
    err_sq = 0.0
    norm_sq = 0.0

    for (idx, rb) in enumerate(raw_blocks)
        if rb.kind == KIND_DENSE
            len = length(rb.A1)
            copyto!(arena, cursor, vec(rb.A1), 1, len)
            blocks[idx] = BlockDesc(rb.row_range, rb.col_range, rb.row_node, rb.col_node,
                                    cursor, len, rb.rank, KIND_DENSE, rb.local_err, rb.block_norm)
            cursor += len
            err_sq += rb.local_err^2
            norm_sq += rb.block_norm^2
        elseif rb.rank == 0
            blocks[idx] = BlockDesc(rb.row_range, rb.col_range, rb.row_node, rb.col_node,
                                    cursor, 0, 0, KIND_LOWRANK, rb.local_err, 0.0)
            err_sq += rb.local_err^2
        else
            k_lr = lr_map[idx]
            kr = Int(r_ranks[rb.row_node])
            kc = Int(c_ranks[rb.col_node])
            if kr == 0 || kc == 0
                blocks[idx] = BlockDesc(rb.row_range, rb.col_range, rb.row_node, rb.col_node,
                                        cursor, 0, 0, KIND_COUPLING, rb.local_err, 0.0)
            else
                S = P_proj[k_lr] * Q_proj[k_lr]'
                len = length(S)
                copyto!(arena, cursor, vec(S), 1, len)
                snorm = Float64(norm(S))
                blocks[idx] = BlockDesc(rb.row_range, rb.col_range, rb.row_node, rb.col_node,
                                        cursor, len, max(kr, kc), KIND_COUPLING, rb.local_err, snorm)
                cursor += len
                norm_sq += snorm^2
            end
            err_sq += rb.local_err^2
        end
    end

    total_err = sqrt(err_sq) + row_basis.basis_err + col_basis.basis_err
    total_norm = sqrt(norm_sq)
    max_r = max(row_basis.max_rank, col_basis.max_rank, 1)

    ntasks = length(blocks) <= 8 ? 1 : Threads.nthreads()
    task_blocks = _build_task_schedule(blocks, ntasks, row_basis, col_basis)
    rlb = _build_row_leaf_index(blocks, rt)
    ws = _make_workspace(T, m, n, length(task_blocks), max_r, col_basis.total_coeff, row_basis.total_coeff)

    return HyperArray{T, 2}(
        (m, n), arena, blocks, parents,
        rt, ct, row_basis, col_basis, nothing, nothing, rlb, task_blocks,
        DeltaOverlay{T, 2}(dirty_limit), tol, total_err, total_norm,
        LAYOUT_H2, leaf_size, length(rt.leaf_nodes), length(ct.leaf_nodes),
        max_r, rebuild_fn, ws, ReentrantLock()
    )
end
