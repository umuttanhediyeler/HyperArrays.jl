function _with_single_blas_thread(f)
    Threads.nthreads() <= 1 && return f()
    orig = BLAS.get_num_threads()
    orig <= 1 && return f()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(orig)
    end
end

function _block_cost(b::BlockDesc, rb::Union{Nothing, ClusterBasis}, cb::Union{Nothing, ClusterBasis})
    if b.kind == KIND_DENSE
        return length(b.row_range) * length(b.col_range)
    elseif b.kind == KIND_COUPLING && rb !== nothing && cb !== nothing
        return Int(rb.ranks[b.row_node]) * Int(cb.ranks[b.col_node]) + 16
    else
        return (length(b.row_range) + length(b.col_range)) * max(b.rank, 1)
    end
end

function _build_task_schedule(blocks::Vector{BlockDesc}, ntasks::Int,
                              rb::Union{Nothing, ClusterBasis}=nothing,
                              cb::Union{Nothing, ClusterBasis}=nothing)
    nt = min(max(ntasks, 1), max(length(blocks), 1))
    order = sortperm(blocks; by = b -> _block_cost(b, rb, cb), rev=true)

    buckets = [Int[] for _ in 1:nt]
    loads = zeros(Int, nt)
    for idx in order
        cost = _block_cost(blocks[idx], rb, cb)
        best_t = argmin(loads)
        push!(buckets[best_t], idx)
        loads[best_t] += cost
    end
    return buckets
end

function _build_row_leaf_index(blocks::Vector{BlockDesc}, rt::ClusterTree)
    n_leaves = length(rt.leaf_nodes)
    rlb = [Int[] for _ in 1:n_leaves]
    for (idx, blk) in enumerate(blocks)
        li_start = searchsortedfirst(rt.leaf_ends, first(blk.row_range))
        li_end = searchsortedfirst(rt.leaf_ends, last(blk.row_range))
        for li in li_start:li_end
            push!(rlb[li], idx)
        end
    end
    for li in 1:n_leaves
        sort!(rlb[li]; by = idx -> first(blocks[idx].col_range))
    end
    return rlb
end

function _make_dense(M::Matrix{T}, tol::Float64, dirty_limit::Int, rebuild_fn) where {T}
    m, n = size(M)
    arena = vec(copy(M))
    fnorm = Float64(norm(arena))
    blk = BlockDesc(1:m, 1:n, Int32(0), Int32(0), 1, length(arena), min(m, n), KIND_DENSE, 0.0, fnorm)
    ws = _make_workspace(T, m, n, 1, 1)
    return HyperArray{T, 2}(
        (m, n), arena, [blk], Int32[0],
        nothing, nothing, nothing, nothing, nothing, nothing,
        Vector{Vector{Int}}(), [[1]],
        DeltaOverlay{T, 2}(dirty_limit), tol, 0.0, fnorm,
        LAYOUT_DENSE, max(m, n), 1, 1, min(m, n), rebuild_fn, ws, ReentrantLock()
    )
end

function _recompress_lowrank(U::Matrix{T}, Vt::Matrix{T}, tol::Float64) where {T}
    bm, r_in = size(U)
    bn = size(Vt, 2)
    if r_in == 0
        return (zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)
    end
    if r_in == 1
        un = Float64(norm(U))
        vn = Float64(norm(Vt))
        if un == 0.0 || vn == 0.0
            return (zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)
        end
        return (U .* vn, Vt ./ vn, 1, 0.0, un * vn)
    end

    FU = qr(U)
    Q_u = Matrix(FU.Q)
    R_u = Matrix(FU.R)

    FV = qr(Matrix(Vt'))
    Q_v = Matrix(FV.Q)
    R_v = Matrix(FV.R)

    C = R_u * R_v'
    F = svd!(C)
    S = F.S
    total_norm = Float64(norm(S))
    if total_norm == 0.0
        return (zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)
    end

    target_sq = (tol * total_norm)^2
    tail_sq = 0.0
    r_new = length(S)
    @inbounds for k in length(S):-1:1
        s2 = Float64(S[k])^2
        if tail_sq + s2 <= target_sq
            tail_sq += s2
            r_new = k - 1
        else
            break
        end
    end

    if r_new == 0
        return (zeros(T, bm, 0), zeros(T, 0, bn), 0, sqrt(tail_sq), 0.0)
    end

    U_new = Q_u * (F.U[:, 1:r_new] * Diagonal(S[1:r_new]))
    Vt_new = Matrix{T}(F.Vt[1:r_new, :] * Q_v')
    kept_norm = Float64(norm(@view(S[1:r_new])))
    return (U_new, Vt_new, r_new, sqrt(tail_sq), kept_norm)
end

function _svd_block(M::AbstractMatrix{T}, tol::Float64; allow_lowrank::Bool=true) where {T}
    bm, bn = size(M)
    M_mat = Matrix{T}(M)
    if !allow_lowrank
        return (KIND_DENSE, M_mat, nothing, min(bm, bn), 0.0, Float64(norm(M_mat)))
    end
    F = svd(M_mat)
    S = F.S
    total_norm = Float64(norm(S))
    if total_norm == 0.0
        return (KIND_LOWRANK, zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)
    end

    target_sq = (tol * total_norm)^2
    tail_sq = 0.0
    r = length(S)
    @inbounds for k in length(S):-1:1
        s2 = Float64(S[k])^2
        if tail_sq + s2 <= target_sq
            tail_sq += s2
            r = k - 1
        else
            break
        end
    end

    if r * (bm + bn) < (bm * bn * 3) ÷ 4
        U = F.U[:, 1:r] * Diagonal(S[1:r])
        Vt = Matrix{T}(F.Vt[1:r, :])
        kept_norm = r == 0 ? 0.0 : Float64(norm(@view(S[1:r])))
        return (KIND_LOWRANK, U, Vt, r, sqrt(tail_sq), kept_norm)
    else
        return (KIND_DENSE, M_mat, nothing, min(bm, bn), 0.0, total_norm)
    end
end

function _aca_try_lowrank(f, rows::UnitRange{Int}, cols::UnitRange{Int}, ::Type{T}, tol::Float64, max_r::Int) where {T}
    bm = length(rows)
    bn = length(cols)
    lim = min(max_r, min(bm, bn) ÷ 2)
    lim < 2 && return (false, zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)

    aca_tol = 0.5 * tol
    used_rows = falses(bm)
    U_cols = Vector{Vector{T}}()
    Vt_rows = Vector{Vector{T}}()
    norm_sq = 0.0
    i_local = 1
    converged = false
    est_err = 0.0
    zero_strikes = 0

    for k in 1:lim
        if used_rows[i_local]
            nxt = findfirst(!, used_rows)
            nxt === nothing && break
            i_local = nxt
        end
        used_rows[i_local] = true

        r_vec = Vector{T}(undef, bn)
        gi = rows[i_local]
        @inbounds for q in 1:bn
            val = convert(T, f(gi, cols[q]))
            for l in eachindex(U_cols)
                val -= U_cols[l][i_local] * Vt_rows[l][q]
            end
            r_vec[q] = val
        end

        j_local = 1
        max_val = Float64(abs(r_vec[1]))
        @inbounds for q in 2:bn
            av = Float64(abs(r_vec[q]))
            if av > max_val
                max_val = av
                j_local = q
            end
        end

        ref_scale = max(sqrt(norm_sq), 1.0)
        if max_val <= eps(real(T)) * 100 * ref_scale
            zero_strikes += 1
            if zero_strikes <= 4 && k < lim
                probe = mod1(i_local + max(1, bm ÷ 5), bm)
                if used_rows[probe]
                    nxt = findfirst(!, used_rows)
                    nxt === nothing && (converged = true; est_err = 0.0; break)
                    i_local = nxt
                else
                    i_local = probe
                end
                continue
            else
                converged = true
                est_err = max_val
                break
            end
        end
        zero_strikes = 0

        pivot = r_vec[j_local]
        v_row = r_vec ./ pivot

        u_col = Vector{T}(undef, bm)
        gj = cols[j_local]
        @inbounds for p in 1:bm
            val = convert(T, f(rows[p], gj))
            for l in eachindex(U_cols)
                val -= U_cols[l][p] * Vt_rows[l][j_local]
            end
            u_col[p] = val
        end

        u_norm2 = Float64(real(dot(u_col, u_col)))
        v_norm2 = Float64(real(dot(v_row, v_row)))
        cross = 0.0
        for l in eachindex(U_cols)
            cross += 2.0 * Float64(real(dot(U_cols[l], u_col) * dot(Vt_rows[l], v_row)))
        end
        norm_sq = max(0.0, norm_sq + cross + u_norm2 * v_norm2)
        step_norm = sqrt(u_norm2 * v_norm2)

        push!(U_cols, u_col)
        push!(Vt_rows, v_row)

        if step_norm <= aca_tol * sqrt(norm_sq) || step_norm <= tol * 1e-12
            converged = true
            est_err = step_norm
            break
        end

        best_i = 0
        best_u = -1.0
        @inbounds for p in 1:bm
            if !used_rows[p]
                au = Float64(abs(u_col[p]))
                if au > best_u
                    best_u = au
                    best_i = p
                end
            end
        end
        if best_i == 0
            converged = true
            est_err = step_norm
            break
        end
        i_local = best_i
    end

    !converged && return (false, zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)

    r = length(U_cols)
    if r == 0
        return (true, zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)
    end

    U = Matrix{T}(undef, bm, r)
    Vt = Matrix{T}(undef, r, bn)
    @inbounds for k in 1:r
        U[:, k] .= U_cols[k]
        Vt[k, :] .= Vt_rows[k]
    end

    U_c, Vt_c, r_c, trunc_err, bnorm = _recompress_lowrank(U, Vt, 0.5 * tol)
    if r_c * (bm + bn) < (bm * bn * 3) ÷ 4
        return (true, U_c, Vt_c, r_c, hypot(est_err, trunc_err), bnorm)
    else
        return (false, zeros(T, bm, 0), zeros(T, 0, bn), 0, 0.0, 0.0)
    end
end

function _eval_dense_tile(f, rows::UnitRange{Int}, cols::UnitRange{Int}, ::Type{T}) where {T}
    bm = length(rows)
    bn = length(cols)
    M = Matrix{T}(undef, bm, bn)
    @inbounds for q in 1:bn, p in 1:bm
        M[p, q] = convert(T, f(rows[p], cols[q]))
    end
    return M
end

function _compress_h_pair!(out::Vector{RawBlock{T}}, f, t_idx::Int32, s_idx::Int32, admissible::Bool,
                           rt::ClusterTree, ct::ClusterTree, ::Type{T}, tol::Float64, max_rank::Int) where {T}
    nt = rt.nodes[t_idx]
    ns = ct.nodes[s_idx]

    if admissible
        ok, U, Vt, r, lerr, bnorm = _aca_try_lowrank(f, nt.range, ns.range, T, tol, max_rank)
        if ok
            push!(out, RawBlock{T}(nt.range, ns.range, t_idx, s_idx, KIND_LOWRANK, U, Vt, r, lerr, bnorm))
            return
        end
        t_leaf = (nt.left == 0)
        s_leaf = (ns.left == 0)
        if !(t_leaf && s_leaf)
            if t_leaf
                _compress_h_pair!(out, f, t_idx, ns.left, true, rt, ct, T, tol, max_rank)
                _compress_h_pair!(out, f, t_idx, ns.right, true, rt, ct, T, tol, max_rank)
            elseif s_leaf
                _compress_h_pair!(out, f, nt.left, s_idx, true, rt, ct, T, tol, max_rank)
                _compress_h_pair!(out, f, nt.right, s_idx, true, rt, ct, T, tol, max_rank)
            else
                _compress_h_pair!(out, f, nt.left, ns.left, true, rt, ct, T, tol, max_rank)
                _compress_h_pair!(out, f, nt.left, ns.right, true, rt, ct, T, tol, max_rank)
                _compress_h_pair!(out, f, nt.right, ns.left, true, rt, ct, T, tol, max_rank)
                _compress_h_pair!(out, f, nt.right, ns.right, true, rt, ct, T, tol, max_rank)
            end
            return
        end
    end

    is_diag_leaf = (rt === ct && t_idx == s_idx)
    M = _eval_dense_tile(f, nt.range, ns.range, T)
    kind, A1, A2, r, lerr, bnorm = _svd_block(M, tol; allow_lowrank = !is_diag_leaf)
    push!(out, RawBlock{T}(nt.range, ns.range, t_idx, s_idx, kind, A1, A2, r, lerr, bnorm))
end

function _pack_blocks(m::Int, n::Int, layout_tag::UInt8, bs::Int, nrb::Int, ncb::Int,
                      rt::Union{Nothing, ClusterTree}, ct::Union{Nothing, ClusterTree},
                      raw_blocks::Vector{RawBlock{T}}, tol::Float64, dirty_limit::Int, rebuild_fn) where {T}
    total_len = 0
    max_r = 1
    err_sq = 0.0
    norm_sq = 0.0

    for b in raw_blocks
        total_len += (b.kind == KIND_DENSE) ? length(b.A1) : (length(b.A1) + (b.A2 === nothing ? 0 : length(b.A2)))
        if b.kind == KIND_LOWRANK && b.rank > max_r
            max_r = b.rank
        end
        err_sq += b.local_err^2
        norm_sq += b.block_norm^2
    end

    arena = Vector{T}(undef, total_len)
    blocks = Vector{BlockDesc}(undef, length(raw_blocks))
    parents = zeros(Int32, length(raw_blocks))

    cursor = 1
    for (idx, b) in enumerate(raw_blocks)
        if b.kind == KIND_DENSE
            len = length(b.A1)
            copyto!(arena, cursor, vec(b.A1), 1, len)
            blocks[idx] = BlockDesc(b.row_range, b.col_range, b.row_node, b.col_node,
                                    cursor, len, b.rank, KIND_DENSE, b.local_err, b.block_norm)
            cursor += len
        else
            l1 = length(b.A1)
            l2 = b.A2 === nothing ? 0 : length(b.A2)
            l1 > 0 && copyto!(arena, cursor, vec(b.A1), 1, l1)
            l2 > 0 && copyto!(arena, cursor + l1, vec(b.A2), 1, l2)
            blocks[idx] = BlockDesc(b.row_range, b.col_range, b.row_node, b.col_node,
                                    cursor, l1 + l2, b.rank, KIND_LOWRANK, b.local_err, b.block_norm)
            cursor += l1 + l2
        end
    end

    ntasks = length(blocks) <= 8 ? 1 : Threads.nthreads()
    task_blocks = _build_task_schedule(blocks, ntasks)
    rlb = rt === nothing ? Vector{Vector{Int}}() : _build_row_leaf_index(blocks, rt)
    ws = _make_workspace(T, m, n, length(task_blocks), max_r)

    return HyperArray{T, 2}(
        (m, n), arena, blocks, parents,
        rt, ct, nothing, nothing, nothing, nothing, rlb, task_blocks,
        DeltaOverlay{T, 2}(dirty_limit), tol, sqrt(err_sq), sqrt(norm_sq),
        layout_tag, bs, nrb, ncb, max_r, rebuild_fn, ws, ReentrantLock()
    )
end

function _build_hierarchical(f_perm, rt::ClusterTree, ct::ClusterTree, m::Int, n::Int, ::Type{T},
                             tol::Float64, leaf_size::Int, eta::Float64, max_rank::Int,
                             dirty_limit::Int, layout::Symbol, rebuild_fn) where {T}
    pairs = Tuple{Int32, Int32, Bool}[]
    _collect_h_pairs!(pairs, Int32(1), Int32(1), rt, ct, eta)

    want_h2 = (layout === :h2 || layout === :auto)
    block_tol = want_h2 ? (0.5 * tol) : tol

    per_pair = [RawBlock{T}[] for _ in eachindex(pairs)]
    _with_single_blas_thread() do
        Threads.@threads :dynamic for idx in eachindex(pairs)
            t_idx, s_idx, adm = pairs[idx]
            _compress_h_pair!(per_pair[idx], f_perm, t_idx, s_idx, adm, rt, ct, T, block_tol, max_rank)
        end
    end

    raw_blocks = RawBlock{T}[]
    for chunk in per_pair
        append!(raw_blocks, chunk)
    end

    if want_h2
        h2 = _with_single_blas_thread() do
            _try_pack_h2(m, n, leaf_size, rt, ct, raw_blocks, tol, dirty_limit, rebuild_fn, layout === :h2)
        end
        h2 !== nothing && return h2
    end

    return _pack_blocks(m, n, LAYOUT_HMATRIX, leaf_size, length(rt.leaf_nodes), length(ct.leaf_nodes),
                        rt, ct, raw_blocks, tol, dirty_limit, rebuild_fn)
end

function _build_blr2(f, m::Int, n::Int, ::Type{T}, tol::Float64, bs::Int, max_rank::Int, dirty_limit::Int, rebuild_fn) where {T}
    bs = min(bs, m, n)
    nrb = cld(m, bs)
    ncb = cld(n, bs)
    raw_blocks = Vector{RawBlock{T}}(undef, nrb * ncb)

    _with_single_blas_thread() do
        Threads.@threads for idx in 1:(nrb * ncb)
            bi = div(idx - 1, ncb) + 1
            bj = mod(idx - 1, ncb) + 1
            rows = ((bi - 1) * bs + 1):min(bi * bs, m)
            cols = ((bj - 1) * bs + 1):min(bj * bs, n)
            if bi == bj
                M = _eval_dense_tile(f, rows, cols, T)
                raw_blocks[idx] = RawBlock{T}(rows, cols, Int32(0), Int32(0), KIND_DENSE, M, nothing, min(length(rows), length(cols)), 0.0, Float64(norm(M)))
            else
                ok, U, Vt, r, lerr, bnorm = _aca_try_lowrank(f, rows, cols, T, tol, max_rank)
                if ok
                    raw_blocks[idx] = RawBlock{T}(rows, cols, Int32(0), Int32(0), KIND_LOWRANK, U, Vt, r, lerr, bnorm)
                else
                    M = _eval_dense_tile(f, rows, cols, T)
                    raw_blocks[idx] = RawBlock{T}(rows, cols, Int32(0), Int32(0), KIND_DENSE, M, nothing, min(length(rows), length(cols)), 0.0, Float64(norm(M)))
                end
            end
        end
    end

    if all(b -> b.kind == KIND_DENSE, raw_blocks)
        M_full = Matrix{T}(undef, m, n)
        for b in raw_blocks
            M_full[b.row_range, b.col_range] .= b.A1
        end
        return _make_dense(M_full, tol, dirty_limit, rebuild_fn)
    end

    return _pack_blocks(m, n, LAYOUT_BLR2, bs, nrb, ncb, nothing, nothing, raw_blocks, tol, dirty_limit, rebuild_fn)
end

function HyperArray(A::AbstractMatrix{T}; tol::Float64=1e-7, block_size::Int=0, leaf_size::Int=block_size,
                    eta::Float64=1.0, max_rank::Int=64, dirty_limit::Int=64,
                    layout::Symbol=:auto, force_compress::Bool=false) where {T}
    m, n = size(A)
    bypass = ACTIVE_WISDOM[].dense_bypass
    if (!force_compress && min(m, n) <= bypass) || layout === :dense
        return _make_dense(Matrix{T}(A), tol, dirty_limit, nothing)
    end

    ls = leaf_size > 0 ? leaf_size : _default_leaf_size(1)
    bs = min(ls, m, n)
    nrb = cld(m, bs)
    ncb = cld(n, bs)

    if !force_compress && nrb >= 2 && ncb >= 2
        p1 = _svd_block(@view(A[1:bs, (bs + 1):min(2 * bs, n)]), tol)
        p2 = _svd_block(@view(A[(bs + 1):min(2 * bs, m), 1:bs]), tol)
        if p1[1] == KIND_DENSE && p2[1] == KIND_DENSE
            return _make_dense(Matrix{T}(A), tol, dirty_limit, nothing)
        end
    end

    f_idx(i, j) = @inbounds A[i, j]
    if layout === :blr2
        return _build_blr2(f_idx, m, n, T, tol, bs, max_rank, dirty_limit, nothing)
    else
        rt = _build_implicit_1d_tree(m, bs)
        ct = (m == n) ? rt : _build_implicit_1d_tree(n, bs)
        return _build_hierarchical(f_idx, rt, ct, m, n, T, tol, bs, eta, max_rank, dirty_limit, layout, nothing)
    end
end

function HyperOperator(f, dims::Tuple{Int, Int}; T::Type=Float64, tol::Float64=1e-7,
                       block_size::Int=0, leaf_size::Int=block_size, eta::Float64=1.0,
                       max_rank::Int=64, dirty_limit::Int=64, layout::Symbol=:auto,
                       force_compress::Bool=false)
    m, n = dims
    ls = leaf_size > 0 ? leaf_size : _default_leaf_size(1)
    bypass = ACTIVE_WISDOM[].dense_bypass
    rebuild_fn = new_tol -> HyperOperator(f, dims; T=T, tol=new_tol, leaf_size=ls,
                                          eta=eta, max_rank=max_rank, dirty_limit=dirty_limit,
                                          layout=layout, force_compress=true)

    if (!force_compress && min(m, n) <= bypass) || layout === :dense
        M = _eval_dense_tile(f, 1:m, 1:n, T)
        return _make_dense(M, tol, dirty_limit, rebuild_fn)
    end

    if layout === :blr2
        return _build_blr2(f, m, n, T, tol, ls, max_rank, dirty_limit, rebuild_fn)
    else
        rt = _build_implicit_1d_tree(m, ls)
        ct = (m == n) ? rt : _build_implicit_1d_tree(n, ls)
        return _build_hierarchical(f, rt, ct, m, n, T, tol, ls, eta, max_rank, dirty_limit, layout, rebuild_fn)
    end
end

_to_coord_matrix(c::AbstractMatrix) = Matrix{Float64}(c)
_to_coord_matrix(c::AbstractVector{<:Real}) = reshape(Float64.(c), 1, length(c))

function HyperOperator(kernel, coords::Union{AbstractMatrix, AbstractVector{<:Real}};
                       T::Type=Float64, nugget::Real=0.0, tol::Float64=1e-7,
                       leaf_size::Int=0, eta::Float64=0.0, max_rank::Int=64,
                       dirty_limit::Int=64, layout::Symbol=:auto, force_compress::Bool=false)
    C = _to_coord_matrix(coords)
    d, n = size(C)
    ls = leaf_size > 0 ? leaf_size : _default_leaf_size(d)
    et = eta > 0.0 ? eta : _default_eta(d)
    nug = convert(T, nugget)
    bypass = ACTIVE_WISDOM[].dense_bypass
    rebuild_fn = new_tol -> HyperOperator(kernel, C; T=T, nugget=nugget, tol=new_tol,
                                          leaf_size=ls, eta=et, max_rank=max_rank,
                                          dirty_limit=dirty_limit, layout=layout, force_compress=true)

    if (!force_compress && n <= bypass) || layout === :dense
        M = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            val = convert(T, kernel(@view(C[:, i]), @view(C[:, j])))
            M[i, j] = (i == j) ? (val + nug) : val
        end
        return _make_dense(M, tol, dirty_limit, rebuild_fn)
    end

    tree = _build_cluster_tree(C, ls)
    C_perm = C[:, tree.perm]
    f_perm = let Cp = C_perm, kfn = kernel, ng = nug
        (pi, pj) -> begin
            v = convert(T, kfn(@view(Cp[:, pi]), @view(Cp[:, pj])))
            pi == pj ? (v + ng) : v
        end
    end

    return _build_hierarchical(f_perm, tree, tree, n, n, T, tol, ls, et, max_rank, dirty_limit, layout, rebuild_fn)
end

function HyperOperator(kernel, row_coords::Union{AbstractMatrix, AbstractVector{<:Real}},
                       col_coords::Union{AbstractMatrix, AbstractVector{<:Real}};
                       T::Type=Float64, tol::Float64=1e-7, leaf_size::Int=0,
                       eta::Float64=0.0, max_rank::Int=64, dirty_limit::Int=64,
                       layout::Symbol=:auto, force_compress::Bool=false)
    Cr = _to_coord_matrix(row_coords)
    Cc = _to_coord_matrix(col_coords)
    size(Cr, 1) == size(Cc, 1) || throw(DimensionMismatch("Satir ve sutun koordinat boyutlari eslesmiyor"))
    d = size(Cr, 1)
    m, n = size(Cr, 2), size(Cc, 2)
    ls = leaf_size > 0 ? leaf_size : _default_leaf_size(d)
    et = eta > 0.0 ? eta : _default_eta(d)
    bypass = ACTIVE_WISDOM[].dense_bypass
    rebuild_fn = new_tol -> HyperOperator(kernel, Cr, Cc; T=T, tol=new_tol, leaf_size=ls,
                                          eta=et, max_rank=max_rank, dirty_limit=dirty_limit,
                                          layout=layout, force_compress=true)

    if (!force_compress && min(m, n) <= bypass) || layout === :dense
        M = Matrix{T}(undef, m, n)
        @inbounds for j in 1:n, i in 1:m
            M[i, j] = convert(T, kernel(@view(Cr[:, i]), @view(Cc[:, j])))
        end
        return _make_dense(M, tol, dirty_limit, rebuild_fn)
    end

    rt = _build_cluster_tree(Cr, ls)
    ct = _build_cluster_tree(Cc, ls)
    Cr_p = Cr[:, rt.perm]
    Cc_p = Cc[:, ct.perm]
    f_perm = let Crp = Cr_p, Ccp = Cc_p, kfn = kernel
        (pi, pj) -> convert(T, kfn(@view(Crp[:, pi]), @view(Ccp[:, pj])))
    end

    return _build_hierarchical(f_perm, rt, ct, m, n, T, tol, ls, et, max_rank, dirty_limit, layout, rebuild_fn)
end
