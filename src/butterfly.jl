function _build_binary_levels(n::Int, L::Int)
    levels = Vector{Vector{UnitRange{Int}}}(undef, L + 1)
    levels[1] = [1:n]
    for l in 1:L
        prev = levels[l]
        cur = Vector{UnitRange{Int}}(undef, 2 * length(prev))
        for (i, rng) in enumerate(prev)
            mid = first(rng) + (length(rng) ÷ 2) - 1
            cur[2 * i - 1] = first(rng):mid
            cur[2 * i] = (mid + 1):last(rng)
        end
        levels[l + 1] = cur
    end
    return levels
end

function _proxy_indices(rng::UnitRange{Int}, n_proxy::Int)
    len = length(rng)
    len <= n_proxy && return collect(rng)
    a = first(rng)
    b = last(rng)
    pts = Int[]
    sizehint!(pts, n_proxy)
    last_p = a - 1
    for j in 0:(n_proxy - 1)
        p = clamp(round(Int, a + (b - a) * (j / (n_proxy - 1))), a, b)
        if p > last_p
            push!(pts, p)
            last_p = p
        end
    end
    return pts
end

function _col_id(A::Matrix{T}, tol::Float64, max_rank::Int) where {T}
    m, n = size(A)
    (m == 0 || n == 0) && return Int[], zeros(T, 0, n)
    F = qr(copy(A), ColumnNorm())
    R = F.R
    dmin = min(m, n)
    r0 = Float64(abs(R[1, 1]))
    if r0 <= eps(real(T)) * 10
        return Int[], zeros(T, 0, n)
    end

    thresh = max(tol * r0, eps(real(T)) * 100 * r0)
    r = 1
    limit = min(dmin, max_rank)
    @inbounds for k in 2:limit
        if Float64(abs(R[k, k])) > thresh
            r = k
        else
            break
        end
    end

    p = F.p
    skel = collect(p[1:r])
    T_mat = zeros(T, r, n)
    if r < n
        R11 = UpperTriangular(@view(R[1:r, 1:r]))
        R12 = @view(R[1:r, (r + 1):n])
        Z = R11 \ R12
        @inbounds for j in 1:r
            T_mat[j, p[j]] = one(T)
        end
        @inbounds for j in 1:(n - r)
            col_dst = p[r + j]
            for i in 1:r
                T_mat[i, col_dst] = Z[i, j]
            end
        end
    else
        @inbounds for j in 1:r
            T_mat[j, p[j]] = one(T)
        end
    end
    return skel, T_mat
end

function _row_id(A::Matrix{T}, tol::Float64, max_rank::Int) where {T}
    skel, T_mat = _col_id(Matrix{T}(transpose(A)), tol, max_rank)
    return skel, Matrix{T}(transpose(T_mat))
end

@inline function _eval_submatrix(f, rows::AbstractVector{Int}, cols::AbstractVector{Int}, ::Type{T}) where {T}
    M = Matrix{T}(undef, length(rows), length(cols))
    @inbounds for j in eachindex(cols)
        cj = cols[j]
        for i in eachindex(rows)
            M[i, j] = convert(T, f(rows[i], cj))
        end
    end
    return M
end

function HyperButterfly(f, dims::Tuple{Int, Int}; T::Type=ComplexF64, tol::Float64=1e-6,
                        leaf_size::Int=8, max_rank::Int=32, n_proxy::Int=0,
                        dirty_limit::Int=64, layout::Symbol=:butterfly,
                        force_compress::Bool=false, n_err_samples::Int=128)
    return _build_butterfly(f, dims, T, tol, leaf_size, max_rank, n_proxy, dirty_limit, force_compress, n_err_samples)
end

function _build_butterfly(f, dims::Tuple{Int, Int}, ::Type{T}, tol::Float64,
                          leaf_size::Int, max_rank::Int, n_proxy::Int,
                          dirty_limit::Int, force_compress::Bool, n_err_samples::Int=128) where {T}
    m, n = dims
    rebuild_fn = new_tol -> HyperButterfly(f, dims; T=T, tol=new_tol, leaf_size=leaf_size,
                                           max_rank=max_rank, n_proxy=n_proxy,
                                           dirty_limit=dirty_limit, force_compress=true, n_err_samples=n_err_samples)

    if !force_compress && min(m, n) <= 2 * leaf_size
        M = _eval_submatrix(f, 1:m, 1:n, T)
        return _make_dense(M, tol, dirty_limit, rebuild_fn)
    end

    L_raw = floor(Int, log2(max(2.0, min(m, n) / max(leaf_size, 4))))
    L = max(2, min(L_raw, floor(Int, log2(min(m, n)))))
    l_mid = L ÷ 2
    np = n_proxy > 0 ? n_proxy : max(3 * max_rank, 64)
    id_tol = 0.25 * tol / max(L, 1)

    row_ranges = _build_binary_levels(m, L)
    col_ranges = _build_binary_levels(n, L)
    row_leaf_ends = [last(r) for r in row_ranges[L + 1]]
    col_leaf_ends = [last(r) for r in col_ranges[L + 1]]

    n_leaves = 1 << L

    skel_col = Vector{Matrix{Vector{Int}}}(undef, l_mid + 1)
    v_leaf_mats = Vector{Matrix{T}}(undef, n_leaves)
    skel_col[1] = Matrix{Vector{Int}}(undef, 1, n_leaves)

    P_root_row = _proxy_indices(row_ranges[1][1], np)
    _with_single_blas_thread() do
        Threads.@threads for s in 1:n_leaves
            cr = col_ranges[L + 1][s]
            Ksub = _eval_submatrix(f, P_root_row, cr, T)
            ls, Vt = _col_id(Ksub, id_tol, max_rank)
            skel_col[1][1, s] = Int[cr[idx] for idx in ls]
            v_leaf_mats[s] = Vt
        end
    end

    w_up_mats = Vector{Matrix{Matrix{T}}}(undef, l_mid)
    for l in 1:l_mid
        k = L - l
        nt = 1 << l
        ns = 1 << k
        skel_col[l + 1] = Matrix{Vector{Int}}(undef, nt, ns)
        W_lvl = Matrix{Matrix{T}}(undef, nt, ns)
        proxies_row = [_proxy_indices(row_ranges[l + 1][t], np) for t in 1:nt]

        _with_single_blas_thread() do
            Threads.@threads for pair_id in 0:(nt * ns - 1)
                t = (pair_id ÷ ns) + 1
                s = (pair_id % ns) + 1
                p = (t + 1) >>> 1
                c1 = skel_col[l][p, 2 * s - 1]
                c2 = skel_col[l][p, 2 * s]
                cand = vcat(c1, c2)
                Ksub = _eval_submatrix(f, proxies_row[t], cand, T)
                ls, Wt = _col_id(Ksub, id_tol, max_rank)
                skel_col[l + 1][t, s] = Int[cand[idx] for idx in ls]
                W_lvl[t, s] = Wt
            end
        end
        w_up_mats[l] = W_lvl
    end

    n_row_lvls = L - l_mid
    skel_row = Vector{Matrix{Vector{Int}}}(undef, n_row_lvls + 1)
    u_leaf_mats = Vector{Matrix{T}}(undef, n_leaves)
    skel_row[n_row_lvls + 1] = Matrix{Vector{Int}}(undef, n_leaves, 1)

    P_root_col = _proxy_indices(col_ranges[1][1], np)
    _with_single_blas_thread() do
        Threads.@threads for t in 1:n_leaves
            rr = row_ranges[L + 1][t]
            Ksub = _eval_submatrix(f, rr, P_root_col, T)
            ls, U = _row_id(Ksub, id_tol, max_rank)
            skel_row[n_row_lvls + 1][t, 1] = Int[rr[idx] for idx in ls]
            u_leaf_mats[t] = U
        end
    end

    r_down_mats = Vector{Matrix{Matrix{T}}}(undef, n_row_lvls)
    for l in (L - 1):-1:l_mid
        k = L - l
        nt = 1 << l
        ns = 1 << k
        slot = l - l_mid + 1
        skel_row[slot] = Matrix{Vector{Int}}(undef, nt, ns)
        R_lvl = Matrix{Matrix{T}}(undef, nt, ns)
        proxies_col = [_proxy_indices(col_ranges[k + 1][s], np) for s in 1:ns]

        _with_single_blas_thread() do
            Threads.@threads for pair_id in 0:(nt * ns - 1)
                t = (pair_id ÷ ns) + 1
                s = (pair_id % ns) + 1
                q = (s + 1) >>> 1
                c1 = skel_row[slot + 1][2 * t - 1, q]
                c2 = skel_row[slot + 1][2 * t, q]
                cand = vcat(c1, c2)
                Ksub = _eval_submatrix(f, cand, proxies_col[s], T)
                ls, R_mat = _row_id(Ksub, id_tol, max_rank)
                skel_row[slot][t, s] = Int[cand[idx] for idx in ls]
                R_lvl[t, s] = R_mat
            end
        end
        r_down_mats[slot] = R_lvl
    end

    nt_m = 1 << l_mid
    ns_m = 1 << (L - l_mid)
    m_mid_mats = Matrix{Matrix{T}}(undef, nt_m, ns_m)
    _with_single_blas_thread() do
        Threads.@threads for pair_id in 0:(nt_m * ns_m - 1)
            t = (pair_id ÷ ns_m) + 1
            s = (pair_id % ns_m) + 1
            m_mid_mats[t, s] = _eval_submatrix(f, skel_row[1][t, s], skel_col[l_mid + 1][t, s], T)
        end
    end

    total_len = 0
    max_r = 1
    n_factors = 0
    for M in v_leaf_mats
        total_len += length(M); max_r = max(max_r, size(M, 1)); n_factors += 1
    end
    for lvl in w_up_mats, M in lvl
        total_len += length(M); max_r = max(max_r, size(M, 1), size(M, 2)); n_factors += 1
    end
    for M in m_mid_mats
        total_len += length(M); max_r = max(max_r, size(M, 1), size(M, 2)); n_factors += 1
    end
    for lvl in r_down_mats, M in lvl
        total_len += length(M); max_r = max(max_r, size(M, 1), size(M, 2)); n_factors += 1
    end
    for M in u_leaf_mats
        total_len += length(M); max_r = max(max_r, size(M, 2)); n_factors += 1
    end

    arena = Vector{T}(undef, total_len)
    cursor_ref = Ref(1)

    function _pack_one!(M)
        len = length(M)
        off = cursor_ref[]
        len > 0 && copyto!(arena, off, vec(M), 1, len)
        cursor_ref[] = off + len
        return BFMatDesc(Int32(size(M, 1)), Int32(size(M, 2)), off)
    end

    v_descs = [_pack_one!(M) for M in v_leaf_mats]
    w_descs = [[_pack_one!(lvl[t, s]) for t in 1:size(lvl, 1), s in 1:size(lvl, 2)] for lvl in w_up_mats]
    m_descs = [_pack_one!(m_mid_mats[t, s]) for t in 1:nt_m, s in 1:ns_m]
    r_descs = [[_pack_one!(lvl[t, s]) for t in 1:size(lvl, 1), s in 1:size(lvl, 2)] for lvl in r_down_mats]
    u_descs = [_pack_one!(M) for M in u_leaf_mats]

    bf_meta = ButterflyMeta(L, l_mid, row_ranges, col_ranges, row_leaf_ends, col_leaf_ends,
                            v_descs, w_descs, m_descs, r_descs, u_descs, max_r, n_factors)
    ws = _make_workspace(T, m, n, 1, max_r)
    H = HyperArray{T, 2}(
        (m, n), arena, BlockDesc[], Int32[],
        nothing, nothing, nothing, nothing, nothing, bf_meta,
        Vector{Vector{Int}}(), Vector{Vector{Int}}(),
        DeltaOverlay{T, 2}(dirty_limit), tol, 0.0, 1.0,
        LAYOUT_BUTTERFLY, leaf_size, n_leaves, n_leaves, max_r, rebuild_fn, ws, ReentrantLock()
    )

    rng = MersenneTwister(UInt64(0x517cc1b7))
    n_chk = max(n_err_samples, 1)
    err2 = 0.0
    val2 = 0.0
    for _ in 1:n_chk
        ri = rand(rng, 1:m)
        cj = rand(rng, 1:n)
        v_ex = convert(T, f(ri, cj))
        v_bf = _bf_getindex(H, ri, cj)
        err2 += Float64(abs2(v_bf - v_ex))
        val2 += Float64(abs2(v_ex))
    end
    scale_mn = sqrt(Float64(m) * Float64(n) / n_chk)
    H.frob_norm = max(sqrt(val2) * scale_mn, eps(Float64))
    H.err_bound = sqrt(err2) * scale_mn
    return H
end

@inline function _bf_view(arena::Vector{T}, d::BFMatDesc) where {T}
    r = Int(d.rows)
    c = Int(d.cols)
    return reshape(@view(arena[d.offset:(d.offset + r * c - 1)]), r, c)
end

function _bf_getindex(A::HyperArray{T, 2}, i::Int, j::Int) where {T}
    bf = A.bf::ButterflyMeta
    L = bf.L
    l_mid = bf.l_mid

    t_path = Vector{Int}(undef, L + 1)
    s_path = Vector{Int}(undef, L + 1)
    t_path[L + 1] = searchsortedfirst(bf.row_leaf_ends, i)
    s_path[L + 1] = searchsortedfirst(bf.col_leaf_ends, j)
    for l in L:-1:1
        t_path[l] = (t_path[l + 1] + 1) >>> 1
        s_path[l] = (s_path[l + 1] + 1) >>> 1
    end

    s_leaf = s_path[L + 1]
    j_loc = j - first(bf.col_ranges[L + 1][s_leaf]) + 1
    dv = bf.v_leaves[s_leaf]
    w = dv.rows == 0 ? zeros(T, 0) : Vector{T}(@view(_bf_view(A.arena, dv)[:, j_loc]))

    for l in 1:l_mid
        t = t_path[l + 1]
        s = s_path[L - l + 1]
        s_child = s_path[L - l + 2]
        p = t_path[l]
        dw = bf.w_up[l][t, s]
        if dw.rows == 0 || isempty(w)
            w = zeros(T, Int(dw.rows))
            continue
        end
        r1 = Int((l == 1 ? bf.v_leaves[2 * s - 1] : bf.w_up[l - 1][p, 2 * s - 1]).rows)
        Wt = _bf_view(A.arena, dw)
        if s_child == 2 * s - 1
            w = @view(Wt[:, 1:r1]) * w
        else
            w = @view(Wt[:, (r1 + 1):Int(dw.cols)]) * w
        end
    end

    t_m = t_path[l_mid + 1]
    s_m = s_path[L - l_mid + 1]
    dm = bf.m_mid[t_m, s_m]
    (dm.rows == 0 || dm.cols == 0 || isempty(w)) && return zero(T)
    v_mid = _bf_view(A.arena, dm) * w

    t_leaf = t_path[L + 1]
    i_loc = i - first(bf.row_ranges[L + 1][t_leaf]) + 1
    du = bf.u_leaves[t_leaf]
    u = du.cols == 0 ? zeros(T, 0) : Vector{T}(@view(_bf_view(A.arena, du)[i_loc, :]))

    for l in (L - 1):-1:l_mid
        t = t_path[l + 1]
        t_child = t_path[l + 2]
        s = s_path[L - l + 1]
        q = s_path[L - l]
        slot = l - l_mid + 1
        dr = bf.r_down[slot][t, s]
        if dr.cols == 0 || isempty(u)
            u = zeros(T, Int(dr.cols))
            continue
        end
        r1 = Int((l == L - 1 ? bf.u_leaves[2 * t - 1] : bf.r_down[slot + 1][2 * t - 1, q]).cols)
        Rmat = _bf_view(A.arena, dr)
        if t_child == 2 * t - 1
            u = transpose(@view(Rmat[1:r1, :])) * u
        else
            u = transpose(@view(Rmat[(r1 + 1):Int(dr.rows), :])) * u
        end
    end

    acc = zero(T)
    @inbounds for a in eachindex(u)
        acc += u[a] * v_mid[a]
    end
    return acc
end

function _bf_mul!(y::AbstractVector, A::HyperArray{T, 2}, x::AbstractVector, αT, oneT) where {T}
    bf = A.bf::ButterflyMeta
    L = bf.L
    l_mid = bf.l_mid
    n_leaves = 1 << L
    YT = eltype(y)

    w_prev = Matrix{Vector{YT}}(undef, 1, n_leaves)
    _with_single_blas_thread() do
        Threads.@threads for s in 1:n_leaves
            d = bf.v_leaves[s]
            if d.rows == 0
                w_prev[1, s] = zeros(YT, 0)
            else
                w_prev[1, s] = _bf_view(A.arena, d) * @view(x[bf.col_ranges[L + 1][s]])
            end
        end

        for l in 1:l_mid
            k = L - l
            nt = 1 << l
            ns = 1 << k
            w_cur = Matrix{Vector{YT}}(undef, nt, ns)
            Threads.@threads for pair_id in 0:(nt * ns - 1)
                t = (pair_id ÷ ns) + 1
                s = (pair_id % ns) + 1
                p = (t + 1) >>> 1
                d = bf.w_up[l][t, s]
                if d.rows == 0
                    w_cur[t, s] = zeros(YT, 0)
                    continue
                end
                w1 = w_prev[p, 2 * s - 1]
                w2 = w_prev[p, 2 * s]
                r1 = length(w1)
                r2 = length(w2)
                Wt = _bf_view(A.arena, d)
                out = zeros(YT, Int(d.rows))
                r1 > 0 && mul!(out, @view(Wt[:, 1:r1]), w1, oneT, oneT)
                r2 > 0 && mul!(out, @view(Wt[:, (r1 + 1):(r1 + r2)]), w2, oneT, oneT)
                w_cur[t, s] = out
            end
            w_prev = w_cur
        end

        nt_m = 1 << l_mid
        ns_m = 1 << (L - l_mid)
        u_cur = Matrix{Vector{YT}}(undef, nt_m, ns_m)
        Threads.@threads for pair_id in 0:(nt_m * ns_m - 1)
            t = (pair_id ÷ ns_m) + 1
            s = (pair_id % ns_m) + 1
            d = bf.m_mid[t, s]
            if d.rows == 0 || d.cols == 0
                u_cur[t, s] = zeros(YT, Int(d.rows))
            else
                u_cur[t, s] = _bf_view(A.arena, d) * w_prev[t, s]
            end
        end

        for l in l_mid:(L - 1)
            k = L - l
            nt_next = 1 << (l + 1)
            ns_next = 1 << (k - 1)
            slot = l - l_mid + 1
            u_next = Matrix{Vector{YT}}(undef, nt_next, ns_next)

            Threads.@threads for pair_id in 0:(nt_next * ns_next - 1)
                tc = (pair_id ÷ ns_next) + 1
                q = (pair_id % ns_next) + 1
                t = (tc + 1) >>> 1
                is_left = (tc == 2 * t - 1)
                r_tc = Int((l == L - 1 ? bf.u_leaves[tc] : bf.r_down[slot + 1][tc, q]).cols)
                r_left = Int((l == L - 1 ? bf.u_leaves[2 * t - 1] : bf.r_down[slot + 1][2 * t - 1, q]).cols)
                acc = zeros(YT, r_tc)
                if r_tc > 0
                    for s in (2 * q - 1):(2 * q)
                        d = bf.r_down[slot][t, s]
                        (d.cols == 0 || isempty(u_cur[t, s])) && continue
                        Rmat = _bf_view(A.arena, d)
                        R_sub = is_left ? @view(Rmat[1:r_left, :]) : @view(Rmat[(r_left + 1):Int(d.rows), :])
                        mul!(acc, R_sub, u_cur[t, s], oneT, oneT)
                    end
                end
                u_next[tc, q] = acc
            end
            u_cur = u_next
        end

        Threads.@threads for t in 1:n_leaves
            d = bf.u_leaves[t]
            (d.cols == 0 || isempty(u_cur[t, 1])) && continue
            mul!(@view(y[bf.row_ranges[L + 1][t]]), _bf_view(A.arena, d), u_cur[t, 1], αT, oneT)
        end
    end

    for src in (A.delta.compacted_sparse, A.delta.diffs)
        isempty(src) && continue
        @inbounds for ((i, j), d) in src
            y[i] += αT * convert(YT, d) * x[j]
        end
    end
    return y
end

function _bf_adjoint_mul!(y::AbstractVector, A::HyperArray{T, 2}, x::AbstractVector, αT, oneT) where {T}
    bf = A.bf::ButterflyMeta
    L = bf.L
    l_mid = bf.l_mid
    n_leaves = 1 << L
    YT = eltype(y)

    _with_single_blas_thread() do
        u_cur = Matrix{Vector{YT}}(undef, n_leaves, 1)
        Threads.@threads for t in 1:n_leaves
            d = bf.u_leaves[t]
            if d.cols == 0
                u_cur[t, 1] = zeros(YT, 0)
            else
                u_cur[t, 1] = adjoint(_bf_view(A.arena, d)) * @view(x[bf.row_ranges[L + 1][t]])
            end
        end

        for l in (L - 1):-1:l_mid
            k = L - l
            nt = 1 << l
            ns = 1 << k
            slot = l - l_mid + 1
            u_prev = Matrix{Vector{YT}}(undef, nt, ns)
            Threads.@threads for pair_id in 0:(nt * ns - 1)
                t = (pair_id ÷ ns) + 1
                s = (pair_id % ns) + 1
                q = (s + 1) >>> 1
                d = bf.r_down[slot][t, s]
                if d.cols == 0
                    u_prev[t, s] = zeros(YT, 0)
                    continue
                end
                u1 = u_cur[2 * t - 1, q]
                u2 = u_cur[2 * t, q]
                r1 = length(u1)
                r2 = length(u2)
                Rmat = _bf_view(A.arena, d)
                acc = zeros(YT, Int(d.cols))
                r1 > 0 && mul!(acc, adjoint(@view(Rmat[1:r1, :])), u1, oneT, oneT)
                r2 > 0 && mul!(acc, adjoint(@view(Rmat[(r1 + 1):(r1 + r2), :])), u2, oneT, oneT)
                u_prev[t, s] = acc
            end
            u_cur = u_prev
        end

        nt_m = 1 << l_mid
        ns_m = 1 << (L - l_mid)
        w_cur = Matrix{Vector{YT}}(undef, nt_m, ns_m)
        Threads.@threads for pair_id in 0:(nt_m * ns_m - 1)
            t = (pair_id ÷ ns_m) + 1
            s = (pair_id % ns_m) + 1
            d = bf.m_mid[t, s]
            if d.rows == 0 || d.cols == 0
                w_cur[t, s] = zeros(YT, Int(d.cols))
            else
                w_cur[t, s] = adjoint(_bf_view(A.arena, d)) * u_cur[t, s]
            end
        end

        for l in l_mid:-1:1
            k = L - l
            nt_prev = 1 << (l - 1)
            ns_prev = 1 << (k + 1)
            w_prev = Matrix{Vector{YT}}(undef, nt_prev, ns_prev)
            Threads.@threads for pair_id in 0:(nt_prev * ns_prev - 1)
                p = (pair_id ÷ ns_prev) + 1
                sc = (pair_id % ns_prev) + 1
                s = (sc + 1) >>> 1
                is_left = (sc == 2 * s - 1)
                r_sc = Int((l == 1 ? bf.v_leaves[sc] : bf.w_up[l - 1][p, sc]).rows)
                r_left = Int((l == 1 ? bf.v_leaves[2 * s - 1] : bf.w_up[l - 1][p, 2 * s - 1]).rows)
                acc = zeros(YT, r_sc)
                if r_sc > 0
                    for t in (2 * p - 1):(2 * p)
                        d = bf.w_up[l][t, s]
                        (d.rows == 0 || isempty(w_cur[t, s])) && continue
                        Wt = _bf_view(A.arena, d)
                        W_sub = is_left ? @view(Wt[:, 1:r_left]) : @view(Wt[:, (r_left + 1):Int(d.cols)])
                        mul!(acc, adjoint(W_sub), w_cur[t, s], oneT, oneT)
                    end
                end
                w_prev[p, sc] = acc
            end
            w_cur = w_prev
        end

        Threads.@threads for s in 1:n_leaves
            d = bf.v_leaves[s]
            (d.rows == 0 || isempty(w_cur[1, s])) && continue
            mul!(@view(y[bf.col_ranges[L + 1][s]]), adjoint(_bf_view(A.arena, d)), w_cur[1, s], αT, oneT)
        end
    end

    for src in (A.delta.compacted_sparse, A.delta.diffs)
        isempty(src) && continue
        @inbounds for ((i, j), d) in src
            y[j] += αT * conj(convert(YT, d)) * x[i]
        end
    end
    return y
end
