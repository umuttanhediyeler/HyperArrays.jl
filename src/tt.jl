function _make_dense_nd(A::Array{T, N}, tol::Float64, dirty_limit::Int, rebuild_fn) where {T, N}
    dims = size(A)
    arena = vec(copy(A))
    fnorm = Float64(norm(arena))
    ws = _make_workspace(T, 0, 0, 1, 1)
    return HyperArray{T, N}(
        dims, arena, BlockDesc[], Int32[],
        nothing, nothing, nothing, nothing, nothing, nothing,
        Vector{Vector{Int}}(), Vector{Vector{Int}}(),
        DeltaOverlay{T, N}(dirty_limit), tol, 0.0, fnorm,
        LAYOUT_DENSE, 0, 0, 0, 1, rebuild_fn, ws, ReentrantLock()
    )
end

function _maxvol(A::Matrix{T}; maxiter::Int=25, tol::Float64=1.05) where {T}
    n, r = size(A)
    r >= n && return collect(1:n)
    F = qr(Matrix(A'), ColumnNorm())
    rows = collect(F.p[1:r])
    sub = A[rows, :]
    lu_sub = lu(sub; check=false)
    !issuccess(lu_sub) && return rows

    C = A / lu_sub
    for _ in 1:maxiter
        best_val = 0.0
        best_i = 1
        best_j = 1
        @inbounds for j in 1:r, i in 1:n
            v = Float64(abs(C[i, j]))
            if v > best_val
                best_val = v
                best_i = i
                best_j = j
            end
        end
        best_val <= tol && break
        rows[best_j] = best_i
        piv = C[best_i, best_j]
        col = copy(@view(C[:, best_j]))
        col[best_i] -= one(T)
        row = copy(@view(C[best_i, :]))
        inv_piv = inv(piv)
        @inbounds for j in 1:r
            rj = row[j] * inv_piv
            for i in 1:n
                C[i, j] -= col[i] * rj
            end
        end
    end
    return rows
end

function _truncate_svd(S::Vector{Float64}, tol_abs_sq::Float64, max_rank::Int)
    tail_sq = 0.0
    r = length(S)
    @inbounds for k in length(S):-1:1
        s2 = S[k]^2
        if tail_sq + s2 <= tol_abs_sq
            tail_sq += s2
            r = k - 1
        else
            break
        end
    end
    r = max(1, min(r, max_rank))
    if r < length(S)
        tail_sq = 0.0
        @inbounds for k in (r + 1):length(S)
            tail_sq += S[k]^2
        end
    else
        tail_sq = 0.0
    end
    return r, tail_sq
end

function _tt_round_cores(cores_in::Vector{Array{T, 3}}, tol::Float64, max_rank::Int) where {T}
    d = length(cores_in)
    cores = [copy(G) for G in cores_in]

    # Sagdan sola QR ortogonalizasyon
    for k in d:-1:2
        rl, n, rr = size(cores[k])
        M = reshape(cores[k], rl, n * rr)
        F = qr(Matrix(M'))
        Q = Matrix(F.Q)
        R = Matrix(F.R)
        r_new = size(Q, 2)
        cores[k] = reshape(Matrix(Q'), r_new, n, rr)

        rlp, np, _ = size(cores[k - 1])
        Gp = reshape(cores[k - 1], rlp * np, rl) * Matrix(R')
        cores[k - 1] = reshape(Gp, rlp, np, r_new)
    end

    fnorm = Float64(norm(cores[1]))
    if fnorm == 0.0
        z_cores = [zeros(T, 1, size(G, 2), 1) for G in cores]
        return z_cores, 0.0, 0.0
    end

    delta_sq = (tol * fnorm)^2 / max(d - 1, 1)
    err_sq = 0.0

    # Soldan saga SVD kesme
    for k in 1:(d - 1)
        rl, n, rr = size(cores[k])
        M = reshape(cores[k], rl * n, rr)
        F = svd!(M)
        r_new, tsq = _truncate_svd(Float64.(F.S), delta_sq, max_rank)
        err_sq += tsq

        cores[k] = reshape(Matrix{T}(F.U[:, 1:r_new]), rl, n, r_new)
        S_Vt = Diagonal(F.S[1:r_new]) * F.Vt[1:r_new, :]
        _, nn, rn = size(cores[k + 1])
        Gn = S_Vt * reshape(cores[k + 1], rr, nn * rn)
        cores[k + 1] = reshape(Gn, r_new, nn, rn)
    end

    kept_norm = Float64(norm(cores[d]))
    return cores, sqrt(err_sq), kept_norm
end

function _pack_tt(dims::NTuple{N, Int}, cores::Vector{Array{T, 3}}, is_qtt::Bool,
                  tol::Float64, err_bound::Float64, fnorm::Float64,
                  dirty_limit::Int, sweeps::Int, rebuild_fn) where {T, N}
    d = length(cores)
    total_len = sum(length, cores)
    arena = Vector{T}(undef, total_len)
    descs = Vector{TTCoreDesc}(undef, d)
    mode_dims = Vector{Int}(undef, d)
    cursor = 1
    max_r = 1
    for k in 1:d
        G = cores[k]
        rl, n, rr = size(G)
        len = length(G)
        copyto!(arena, cursor, vec(G), 1, len)
        descs[k] = TTCoreDesc(n, rl, rr, cursor, len)
        mode_dims[k] = n
        max_r = max(max_r, rl, rr)
        cursor += len
    end

    meta = TTMeta(descs, mode_dims, is_qtt, sweeps)
    ws = _make_workspace(T, 0, 0, 1, max_r)
    tag = is_qtt ? LAYOUT_QTT : LAYOUT_TT
    return HyperArray{T, N}(
        dims, arena, BlockDesc[], Int32[],
        nothing, nothing, nothing, nothing, meta, nothing,
        Vector{Vector{Int}}(), Vector{Vector{Int}}(),
        DeltaOverlay{T, N}(dirty_limit), tol, err_bound, fnorm,
        tag, 0, 0, 0, max_r, rebuild_fn, ws, ReentrantLock()
    )
end

function _extract_tt_cores(A::HyperArray{T, N}) where {T, N}
    meta = A.tt::TTMeta
    return [Array{T, 3}(reshape(@view(A.arena[c.data_offset:(c.data_offset + c.data_len - 1)]),
                                c.r_left, c.mode_size, c.r_right)) for c in meta.cores]
end

function _tt_svd_cores(A::AbstractArray{T, N}, tol::Float64, max_rank::Int) where {T, N}
    dims = size(A)
    fnorm = Float64(norm(A))
    if fnorm == 0.0
        return [zeros(T, 1, dims[k], 1) for k in 1:N], 0.0, 0.0
    end

    delta_sq = (tol * fnorm)^2 / max(N - 1, 1)
    cores = Vector{Array{T, 3}}(undef, N)
    err_sq = 0.0

    C = Matrix{T}(reshape(Array{T}(A), dims[1], div(length(A), dims[1])))
    r_prev = 1
    for k in 1:(N - 1)
        nk = dims[k]
        rem = div(length(C), r_prev * nk)
        M = reshape(C, r_prev * nk, rem)
        F = svd!(M)
        r_new, tsq = _truncate_svd(Float64.(F.S), delta_sq, max_rank)
        err_sq += tsq

        cores[k] = reshape(Matrix{T}(F.U[:, 1:r_new]), r_prev, nk, r_new)
        C = Diagonal(F.S[1:r_new]) * F.Vt[1:r_new, :]
        r_prev = r_new
    end
    cores[N] = reshape(C, r_prev, dims[N], 1)
    kept_norm = Float64(norm(cores[N]))
    return cores, sqrt(err_sq), kept_norm
end

function _eval_tt_cores(cores::Vector{Array{T, 3}}, idx::Vector{Int}) where {T}
    G1 = cores[1]
    v = Vector{T}(@view(G1[1, idx[1], :]))
    for k in 2:length(cores)
        Gk = cores[k]
        sl = @view Gk[:, idx[k], :]
        v_next = Vector{T}(undef, size(Gk, 3))
        @inbounds for b in 1:size(Gk, 3)
            s = zero(T)
            for a in 1:size(Gk, 1)
                s += v[a] * sl[a, b]
            end
            v_next[b] = s
        end
        v = v_next
    end
    return v[1]
end

function _tt_cross_cores(f_vec, mode_dims::Vector{Int}, ::Type{T};
                         tol::Float64=1e-7, max_rank::Int=48,
                         max_sweeps::Int=8, init_rank::Int=4,
                         seed::UInt64=UInt64(0x9e3779b9)) where {T}
    d = length(mode_dims)
    rng = MersenneTwister(seed)

    I_left = Vector{Vector{Vector{Int}}}(undef, d)
    J_right = Vector{Vector{Vector{Int}}}(undef, d)
    I_left[1] = [Int[]]
    J_right[d] = [Int[]]

    # Baslangic sag indeksleri (kose noktalari + deterministik rastgele ornekler)
    for k in (d - 1):-1:1
        tail_len = d - k
        max_comb = 1
        for m in (k + 1):d
            max_comb = min(max_comb * mode_dims[m], max_rank)
        end
        r0 = min(init_rank, max_comb)
        chosen = Vector{Vector{Int}}()
        seen = Set{Vector{Int}}()

        c_first = ones(Int, tail_len)
        push!(chosen, c_first); push!(seen, c_first)
        if length(chosen) < r0
            c_last = [mode_dims[k + j] for j in 1:tail_len]
            if !(c_last in seen)
                push!(chosen, c_last); push!(seen, c_last)
            end
        end
        tries = 0
        while length(chosen) < r0 && tries < 200
            tries += 1
            cand = [rand(rng, 1:mode_dims[k + j]) for j in 1:tail_len]
            if !(cand in seen)
                push!(chosen, cand); push!(seen, cand)
            end
        end
        J_right[k] = chosen
    end

    # Bagimsiz dogrulama noktalari (erken durma + hata kestirimi icin)
    n_check = 64
    check_pts = [[rand(rng, 1:mode_dims[k]) for k in 1:d] for _ in 1:n_check]
    check_vals = [convert(T, f_vec(pt)) for pt in check_pts]
    check_norm = max(Float64(norm(check_vals)), eps(Float64))

    cores = [zeros(T, 1, mode_dims[k], 1) for k in 1:d]
    idx_buf = Vector{Int}(undef, d)
    svd_tol = 0.25 * tol / sqrt(max(d - 1, 1))
    est_rel_err = 1.0
    sweeps_done = 0

    for sweep in 1:max_sweeps
        sweeps_done = sweep

        # 1. Soldan saga 2-site DMRG-Cross supurmesi
        for k in 1:(d - 1)
            il = I_left[k]
            jr = J_right[k + 1]
            rl = length(il)
            rr = length(jr)
            nk = mode_dims[k]
            nk1 = mode_dims[k + 1]

            M = Matrix{T}(undef, rl * nk, nk1 * rr)
            @inbounds for b in 1:rr
                rb = jr[b]
                for t in 1:length(rb)
                    idx_buf[k + 1 + t] = rb[t]
                end
                for i2 in 1:nk1
                    idx_buf[k + 1] = i2
                    col = (b - 1) * nk1 + i2
                    for i1 in 1:nk
                        idx_buf[k] = i1
                        for a in 1:rl
                            la = il[a]
                            for t in 1:length(la)
                                idx_buf[t] = la[t]
                            end
                            row = (i1 - 1) * rl + a
                            M[row, col] = convert(T, f_vec(idx_buf))
                        end
                    end
                end
            end

            F = svd!(M)
            snorm = Float64(norm(F.S))
            r_new, _ = _truncate_svd(Float64.(F.S), (svd_tol * snorm)^2, max_rank)
            U = Matrix{T}(F.U[:, 1:r_new])
            SVt = Diagonal(F.S[1:r_new]) * F.Vt[1:r_new, :]

            rows = _maxvol(U)
            U_sub = U[rows, :]
            lu_u = lu(U_sub; check=false)
            G_k_mat = issuccess(lu_u) ? (U / lu_u) : U
            cores[k] = reshape(G_k_mat, rl, nk, r_new)

            next_il = Vector{Vector{Int}}(undef, r_new)
            for idx_r in 1:r_new
                rpos = rows[idx_r]
                a = mod1(rpos, rl)
                i1 = div(rpos - 1, rl) + 1
                v = Vector{Int}(undef, k)
                la = il[a]
                for t in 1:(k - 1)
                    v[t] = la[t]
                end
                v[k] = i1
                next_il[idx_r] = v
            end
            I_left[k + 1] = next_il

            if k == d - 1
                cores[d] = reshape(U_sub * SVt, r_new, nk1, rr)
            end
        end

        # Ara hata kontrolu
        diff_sq = 0.0
        for t in 1:n_check
            diff_sq += Float64(abs2(_eval_tt_cores(cores, check_pts[t]) - check_vals[t]))
        end
        est_rel_err = sqrt(diff_sq) / check_norm
        est_rel_err <= tol && break

        # 2. Sagdan sola 2-site DMRG-Cross supurmesi
        for k in (d - 1):-1:1
            il = I_left[k]
            jr = J_right[k + 1]
            rl = length(il)
            rr = length(jr)
            nk = mode_dims[k]
            nk1 = mode_dims[k + 1]

            M = Matrix{T}(undef, rl * nk, nk1 * rr)
            @inbounds for b in 1:rr
                rb = jr[b]
                for t in 1:length(rb)
                    idx_buf[k + 1 + t] = rb[t]
                end
                for i2 in 1:nk1
                    idx_buf[k + 1] = i2
                    col = (b - 1) * nk1 + i2
                    for i1 in 1:nk
                        idx_buf[k] = i1
                        for a in 1:rl
                            la = il[a]
                            for t in 1:length(la)
                                idx_buf[t] = la[t]
                            end
                            row = (i1 - 1) * rl + a
                            M[row, col] = convert(T, f_vec(idx_buf))
                        end
                    end
                end
            end

            F = svd!(M)
            snorm = Float64(norm(F.S))
            r_new, _ = _truncate_svd(Float64.(F.S), (svd_tol * snorm)^2, max_rank)
            US = F.U[:, 1:r_new] * Diagonal(F.S[1:r_new])
            V = Matrix{T}(F.Vt[1:r_new, :]')

            cols = _maxvol(V)
            V_sub = V[cols, :]
            lu_v = lu(V_sub; check=false)
            G_next_mat = issuccess(lu_v) ? Matrix((V / lu_v)') : Matrix(V')
            cores[k + 1] = reshape(G_next_mat, r_new, nk1, rr)

            next_jr = Vector{Vector{Int}}(undef, r_new)
            for idx_c in 1:r_new
                cpos = cols[idx_c]
                i2 = mod1(cpos, nk1)
                b = div(cpos - 1, nk1) + 1
                rb = jr[b]
                v = Vector{Int}(undef, length(rb) + 1)
                v[1] = i2
                for t in 1:length(rb)
                    v[t + 1] = rb[t]
                end
                next_jr[idx_c] = v
            end
            J_right[k] = next_jr

            if k == 1
                cores[1] = reshape(US * Matrix(V_sub'), rl, nk, r_new)
            end
        end

        diff_sq = 0.0
        for t in 1:n_check
            diff_sq += Float64(abs2(_eval_tt_cores(cores, check_pts[t]) - check_vals[t]))
        end
        est_rel_err = sqrt(diff_sq) / check_norm
        est_rel_err <= tol && break
    end

    # Kanonik ortogonalizasyon + yuvarlama + kesin norm
    cores_r, round_err, kept_norm = _tt_round_cores(cores, 0.5 * tol, max_rank)
    total_err = hypot(round_err, est_rel_err * max(kept_norm, 1.0))
    return cores_r, total_err, kept_norm, sweeps_done
end

# 3D+ yogun Array -> otomatik TT-SVD (sikismiyorsa Dense geri donusu)
function HyperArray(A::AbstractArray{T, N}; tol::Float64=1e-7, max_rank::Int=64,
                    dirty_limit::Int=64, layout::Symbol=:auto,
                    force_compress::Bool=false) where {T, N}
    if N == 2
        return HyperArray(Matrix{T}(A); tol=tol, max_rank=max_rank, dirty_limit=dirty_limit,
                          layout=layout, force_compress=force_compress)
    end
    if N == 1 || (!force_compress && length(A) <= 4096) || layout === :dense
        return _make_dense_nd(Array{T, N}(A), tol, dirty_limit, nothing)
    end

    cores, err_b, kept_norm = _tt_svd_cores(A, tol, max_rank)
    tt_len = sum(length, cores)
    if !force_compress && tt_len * 4 >= length(A) * 3
        return _make_dense_nd(Array{T, N}(A), tol, dirty_limit, nothing)
    end
    return _pack_tt(size(A), cores, false, tol, err_b, kept_norm, dirty_limit, 0, nothing)
end

# N-boyutlu fonksiyon -> RAM acmadan 2-site DMRG-Cross ile HyperTensor
function HyperTensor(f, dims::NTuple{N, Int}; T::Type=Float64, tol::Float64=1e-7,
                     max_rank::Int=48, max_sweeps::Int=8, init_rank::Int=4,
                     dirty_limit::Int=64, layout::Symbol=:tt, force_compress::Bool=false,
                     seed::UInt64=UInt64(0x9e3779b9)) where {N}
    N >= 2 || throw(ArgumentError("HyperTensor en az 2 boyut gerektirir (1B icin HyperQTT kullanin)"))
    mode_dims = collect(dims)
    f_vec = idx -> f(idx...)
    rebuild_fn = new_tol -> HyperTensor(f, dims; T=T, tol=new_tol, max_rank=max_rank,
                                        max_sweeps=max_sweeps, init_rank=init_rank,
                                        dirty_limit=dirty_limit, layout=layout, force_compress=true, seed=seed)
    cores, err_b, kept_norm, sw = _tt_cross_cores(f_vec, mode_dims, T;
                                                  tol=tol, max_rank=max_rank,
                                                  max_sweeps=max_sweeps, init_rank=init_rank, seed=seed)
    return _pack_tt(dims, cores, false, tol, err_b, kept_norm, dirty_limit, sw, rebuild_fn)
end

# QTT: 2^L uzunluklu 1B vektoru RAM acmadan L adet 2-bacakli cekirdege sikistirir
function HyperQTT(f, L::Int; T::Type=Float64, tol::Float64=1e-8,
                  max_rank::Int=48, max_sweeps::Int=8, init_rank::Int=4,
                  dirty_limit::Int=64, layout::Symbol=:qtt, force_compress::Bool=false,
                  seed::UInt64=UInt64(0x9e3779b9))
    L >= 2 || throw(ArgumentError("QTT icin L >= 2 olmalidir"))
    L <= 60 || throw(ArgumentError("Int64 indeksleme icin L <= 60 olmalidir"))
    N_len = 1 << L
    mode_dims = fill(2, L)
    f_bits = bits -> begin
        lin = 0
        @inbounds for k in 1:L
            lin = (lin << 1) | (bits[k] - 1)
        end
        return f(lin + 1)
    end
    rebuild_fn = new_tol -> HyperQTT(f, L; T=T, tol=new_tol, max_rank=max_rank,
                                     max_sweeps=max_sweeps, init_rank=init_rank,
                                     dirty_limit=dirty_limit, layout=layout, force_compress=true, seed=seed)
    cores, err_b, kept_norm, sw = _tt_cross_cores(f_bits, mode_dims, T;
                                                  tol=tol, max_rank=max_rank,
                                                  max_sweeps=max_sweeps, init_rank=init_rank, seed=seed)
    return _pack_tt((N_len,), cores, true, tol, err_b, kept_norm, dirty_limit, sw, rebuild_fn)
end

function HyperQTT(v::AbstractVector{T}; tol::Float64=1e-8, max_rank::Int=48,
                  dirty_limit::Int=64, layout::Symbol=:qtt, force_compress::Bool=false) where {T}
    n = length(v)
    ispow2(n) && n >= 4 || throw(ArgumentError("HyperQTT(v) icin length(v) >= 4 ve 2'nin kuvveti olmalidir"))
    L = trailing_zeros(n)
    # MSB bit siralamasi (idx-1'in en anlamli biti ilk cekirdekte)
    arr = permutedims(reshape(collect(v), ntuple(_ -> 2, L)), reverse(1:L))
    cores, err_b, kept_norm = _tt_svd_cores(arr, tol, max_rank)
    return _pack_tt((n,), cores, true, tol, err_b, kept_norm, dirty_limit, 0, nothing)
end

function _tt_core_eval(A::HyperArray{T, N}, I::NTuple{N, Int}) where {T, N}
    meta = A.tt::TTMeta
    cores = meta.cores
    d = length(cores)

    if meta.is_qtt
        lin = I[1] - 1
        c1 = cores[1]
        b1 = ((lin >> (d - 1)) & 1) + 1
        v = Vector{T}(undef, c1.r_right)
        @inbounds for b in 1:c1.r_right
            v[b] = A.arena[c1.data_offset + (b - 1) * 2 + (b1 - 1)]
        end
        for k in 2:d
            ck = cores[k]
            bk = ((lin >> (d - k)) & 1) + 1
            rl = ck.r_left
            rr = ck.r_right
            v_next = Vector{T}(undef, rr)
            base = ck.data_offset + (bk - 1) * rl
            stride_b = rl * 2
            @inbounds for b in 1:rr
                s = zero(T)
                off = base + (b - 1) * stride_b
                for a in 1:rl
                    s += v[a] * A.arena[off + a - 1]
                end
                v_next[b] = s
            end
            v = v_next
        end
        return v[1]
    else
        c1 = cores[1]
        i1 = I[1]
        n1 = c1.mode_size
        v = Vector{T}(undef, c1.r_right)
        @inbounds for b in 1:c1.r_right
            v[b] = A.arena[c1.data_offset + (b - 1) * n1 + (i1 - 1)]
        end
        for k in 2:d
            ck = cores[k]
            ik = I[k]
            rl = ck.r_left
            nk = ck.mode_size
            rr = ck.r_right
            v_next = Vector{T}(undef, rr)
            base = ck.data_offset + (ik - 1) * rl
            stride_b = rl * nk
            @inbounds for b in 1:rr
                s = zero(T)
                off = base + (b - 1) * stride_b
                for a in 1:rl
                    s += v[a] * A.arena[off + a - 1]
                end
                v_next[b] = s
            end
            v = v_next
        end
        return v[1]
    end
end

function tt_ranks(A::HyperArray)
    A.tt === nothing && return Int[]
    cs = A.tt.cores
    r = Vector{Int}(undef, length(cs) + 1)
    r[1] = cs[1].r_left
    for k in eachindex(cs)
        r[k + 1] = cs[k].r_right
    end
    return r
end

# Sikistirilmis uzayda O(d * n * r^3) kesin ic carpim (RAM acmadan!)
function _tt_dot(A::HyperArray{T1, N}, B::HyperArray{T2, N}) where {T1, T2, N}
    size(A) == size(B) || throw(DimensionMismatch("TT dot boyut uyumsuzlugu: $(size(A)) vs $(size(B))"))
    ma = A.tt::TTMeta
    mb = B.tt::TTMeta
    length(ma.cores) == length(mb.cores) || throw(DimensionMismatch("TT cekirdek sayisi eslesmiyor"))
    PT = promote_type(T1, T2)
    M = ones(PT, 1, 1)

    for k in eachindex(ma.cores)
        ca = ma.cores[k]
        cb = mb.cores[k]
        nk = ca.mode_size
        Ga = reshape(@view(A.arena[ca.data_offset:(ca.data_offset + ca.data_len - 1)]), ca.r_left, nk, ca.r_right)
        Gb = reshape(@view(B.arena[cb.data_offset:(cb.data_offset + cb.data_len - 1)]), cb.r_left, nk, cb.r_right)

        M_next = zeros(PT, ca.r_right, cb.r_right)
        for i in 1:nk
            # M_next += Ga[:, i, :]' * M * Gb[:, i, :]
            tmp = M * @view(Gb[:, i, :])
            mul!(M_next, adjoint(@view(Ga[:, i, :])), tmp, one(PT), one(PT))
        end
        M = M_next
    end
    val = M[1, 1]

    # Bekleyen/seyrek DeltaOverlay duzeltmeleri (varsa)
    if !isempty(A.delta.diffs) || !isempty(A.delta.compacted_sparse) ||
       !isempty(B.delta.diffs) || !isempty(B.delta.compacted_sparse)
        all_keys = Set{NTuple{N, Int}}()
        for d in (A.delta.diffs, A.delta.compacted_sparse, B.delta.diffs, B.delta.compacted_sparse)
            union!(all_keys, keys(d))
        end
        for key in all_keys
            a0 = _tt_core_eval(A, key)
            b0 = _tt_core_eval(B, key)
            da = get(A.delta.diffs, key, zero(T1)) + get(A.delta.compacted_sparse, key, zero(T1))
            db = get(B.delta.diffs, key, zero(T2)) + get(B.delta.compacted_sparse, key, zero(T2))
            val += conj(a0) * db + conj(da) * b0 + conj(da) * db
        end
    end
    return val
end

function round_tt!(A::HyperArray{T, N}; tol::Float64=A.tol, max_rank::Int=64) where {T, N}
    A.tt === nothing && return A
    cores = _extract_tt_cores(A)
    cores_r, r_err, kept_norm = _tt_round_cores(cores, tol, max_rank)
    total_len = sum(length, cores_r)
    arena = Vector{T}(undef, total_len)
    descs = Vector{TTCoreDesc}(undef, length(cores_r))
    cursor = 1
    max_r = 1
    for k in eachindex(cores_r)
        G = cores_r[k]
        rl, n, rr = size(G)
        len = length(G)
        copyto!(arena, cursor, vec(G), 1, len)
        descs[k] = TTCoreDesc(n, rl, rr, cursor, len)
        max_r = max(max_r, rl, rr)
        cursor += len
    end
    A.arena = arena
    A.tt = TTMeta(descs, A.tt.mode_dims, A.tt.is_qtt, A.tt.sweeps)
    A.err_bound = A.err_bound + r_err
    A.frob_norm = kept_norm
    A.max_rank_stored = max_r
    return A
end

function _tt_add(A::HyperArray{T1, N}, B::HyperArray{T2, N}, signB::Number) where {T1, T2, N}
    size(A) == size(B) || throw(DimensionMismatch("TT toplama boyut uyumsuzlugu: $(size(A)) vs $(size(B))"))
    ma = A.tt::TTMeta
    mb = B.tt::TTMeta
    d = length(ma.cores)
    PT = promote_type(T1, T2, typeof(signB))
    sB = convert(PT, signB)

    ca_list = _extract_tt_cores(A)
    cb_list = _extract_tt_cores(B)
    out = Vector{Array{PT, 3}}(undef, d)

    for k in 1:d
        Ga = ca_list[k]
        Gb = cb_list[k]
        rla, nk, rra = size(Ga)
        rlb, _, rrb = size(Gb)
        if k == 1
            G = zeros(PT, 1, nk, rra + rrb)
            G[1, :, 1:rra] .= Ga[1, :, :]
            G[1, :, (rra + 1):(rra + rrb)] .= sB .* Gb[1, :, :]
            out[k] = G
        elseif k == d
            G = zeros(PT, rla + rlb, nk, 1)
            G[1:rla, :, 1] .= Ga[:, :, 1]
            G[(rla + 1):(rla + rlb), :, 1] .= Gb[:, :, 1]
            out[k] = G
        else
            G = zeros(PT, rla + rlb, nk, rra + rrb)
            G[1:rla, :, 1:rra] .= Ga
            G[(rla + 1):(rla + rlb), :, (rra + 1):(rra + rrb)] .= Gb
            out[k] = G
        end
    end

    tol = max(A.tol, B.tol)
    max_r = max(A.max_rank_stored + B.max_rank_stored, 64)
    cores_r, r_err, kept_norm = _tt_round_cores(out, tol, max_r)
    err_b = A.err_bound + abs(signB) * B.err_bound + r_err
    return _pack_tt(size(A), cores_r, ma.is_qtt, tol, err_b, kept_norm, A.delta.dirty_limit, 0, nothing)
end

function _tt_scale(α::Number, A::HyperArray{T, N}) where {T, N}
    PT = promote_type(typeof(α), T)
    cores = [Array{PT, 3}(G) for G in _extract_tt_cores(A)]
    cores[1] .*= convert(PT, α)
    return _pack_tt(size(A), cores, A.tt.is_qtt, A.tol, abs(α) * A.err_bound,
                    abs(α) * A.frob_norm, A.delta.dirty_limit, A.tt.sweeps, nothing)
end
