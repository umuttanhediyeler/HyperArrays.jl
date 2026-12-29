struct BlockJacobiPreconditioner{T, F}
    ranges::Vector{UnitRange{Int}}
    factors::Vector{F}
    perm::Vector{Int}
    v_perm::Vector{T}
    z_perm::Vector{T}
    is_adjoint::Bool
end

function _build_block_jacobi(A::HyperArray{T, 2}; is_adjoint::Bool=false) where {T}
    m, n = size(A)
    m == n || return nothing
    if A.layout_tag == LAYOUT_BUTTERFLY || A.layout_tag == LAYOUT_TT || A.layout_tag == LAYOUT_QTT
        return nothing
    end
    if A.row_tree !== A.col_tree
        return nothing
    end

    diag_ids = Int[]
    covered = 0
    for (idx, blk) in enumerate(A.blocks)
        if blk.row_range == blk.col_range && blk.kind == KIND_DENSE
            push!(diag_ids, idx)
            covered += length(blk.row_range)
        end
    end
    covered == n || return nothing

    diag_deltas = Dict{Int, Vector{Tuple{Int, Int, T}}}()
    for src_dict in (A.delta.compacted_sparse, A.delta.diffs)
        isempty(src_dict) && continue
        for ((pi, pj), d) in src_dict
            idx = _find_block_perm(A, pi, pj)
            blk = A.blocks[idx]
            if blk.row_range == blk.col_range
                push!(get!(diag_deltas, idx, Tuple{Int, Int, T}[]), (pi, pj, d))
            end
        end
    end

    ranges = Vector{UnitRange{Int}}(undef, length(diag_ids))
    F_type = typeof(lu(zeros(T, 1, 1); check=false))
    factors = Vector{F_type}(undef, length(diag_ids))
    ok_flag = Threads.Atomic{Bool}(true)

    _with_single_blas_thread() do
        Threads.@threads for k in eachindex(diag_ids)
            idx = diag_ids[k]
            blk = A.blocks[idx]
            bm = length(blk.row_range)
            ranges[k] = blk.row_range
            D = Matrix{T}(reshape(@view(A.arena[blk.data_offset:(blk.data_offset + blk.data_len - 1)]), bm, bm))
            if haskey(diag_deltas, idx)
                r0 = first(blk.row_range)
                for (pi, pj, d) in diag_deltas[idx]
                    D[pi - r0 + 1, pj - r0 + 1] += d
                end
            end
            F = lu!(D; check=false)
            if !issuccess(F)
                ok_flag[] = false
            end
            factors[k] = F
        end
    end

    ok_flag[] || return nothing
    perm = (A.row_tree === nothing) ? Int[] : A.row_tree.perm
    return BlockJacobiPreconditioner{T, F_type}(ranges, factors, perm, Vector{T}(undef, n), Vector{T}(undef, n), is_adjoint)
end

function _apply_precond!(z::AbstractVector{T}, P::Nothing, v::AbstractVector{T}) where {T}
    copyto!(z, v)
    return z
end

function _apply_precond!(z::AbstractVector{T}, P::BlockJacobiPreconditioner{T}, v::AbstractVector{T}) where {T}
    n = length(v)
    has_perm = !isempty(P.perm)
    vp = has_perm ? P.v_perm : v
    zp = has_perm ? P.z_perm : z

    if has_perm
        @inbounds for pi in 1:n
            vp[pi] = v[P.perm[pi]]
        end
    end

    if length(P.ranges) <= 8
        @inbounds for k in eachindex(P.ranges)
            r = P.ranges[k]
            fac = P.is_adjoint ? adjoint(P.factors[k]) : P.factors[k]
            ldiv!(@view(zp[r]), fac, @view(vp[r]))
        end
    else
        Threads.@threads for k in eachindex(P.ranges)
            r = P.ranges[k]
            fac = P.is_adjoint ? adjoint(P.factors[k]) : P.factors[k]
            ldiv!(@view(zp[r]), fac, @view(vp[r]))
        end
    end

    if has_perm
        @inbounds for pi in 1:n
            z[P.perm[pi]] = zp[pi]
        end
    end
    return z
end

function _gmres(A, b::AbstractVector{T}, P=nothing; tol::Float64=1e-7, maxiter::Int=200, restart::Int=30) where {T}
    n = length(b)
    x = zeros(T, n)
    b_norm = Float64(norm(b))
    b_norm == 0.0 && return x, 0.0, 0, 1.0

    r = Vector{T}(undef, n)
    w = Vector{T}(undef, n)
    z = Vector{T}(undef, n)
    u_step = Vector{T}(undef, n)
    m = min(restart, n)
    V = Matrix{T}(undef, n, m + 1)
    H = zeros(T, m + 1, m)
    cs = zeros(T, m)
    sn = zeros(T, m)
    g = zeros(T, m + 1)

    total_iters = 0
    rel_res = 1.0
    cond_est = 1.0

    while total_iters < maxiter
        mul!(w, A, x)
        @. r = b - w
        beta = Float64(norm(r))
        rel_res = beta / b_norm
        rel_res <= tol && return x, rel_res, total_iters, cond_est

        @. V[:, 1] = r / beta
        fill!(g, zero(T))
        g[1] = convert(T, beta)
        fill!(H, zero(T))

        k_done = 0
        for j in 1:m
            total_iters += 1
            k_done = j
            _apply_precond!(z, P, @view(V[:, j]))
            mul!(w, A, z)

            for i in 1:j
                vi = @view V[:, i]
                hij = dot(vi, w)
                H[i, j] += hij
                @. w -= hij * vi
            end
            H[j + 1, j] = convert(T, norm(w))
            if abs(H[j + 1, j]) > eps(real(T)) * 10
                @. V[:, j + 1] = w / H[j + 1, j]
            end

            for i in 1:(j - 1)
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -conj(sn[i]) * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            end

            a_val = H[j, j]
            b_val = H[j + 1, j]
            denom = hypot(abs(a_val), abs(b_val))
            if denom == 0
                cs[j] = one(T)
                sn[j] = zero(T)
            elseif T <: Real
                cs[j] = a_val / denom
                sn[j] = b_val / denom
                H[j, j] = denom
                H[j + 1, j] = zero(T)
                tmp_g = cs[j] * g[j] + sn[j] * g[j + 1]
                g[j + 1] = -sn[j] * g[j] + cs[j] * g[j + 1]
                g[j] = tmp_g
            else
                sgn = a_val == 0 ? one(T) : a_val / abs(a_val)
                cs[j] = abs(a_val) / denom
                sn[j] = sgn * conj(b_val) / denom
                H[j, j] = sgn * denom
                H[j + 1, j] = zero(T)
                tmp_g = cs[j] * g[j] + sn[j] * g[j + 1]
                g[j + 1] = -conj(sn[j]) * g[j] + cs[j] * g[j + 1]
                g[j] = tmp_g
            end

            if abs(H[j, j]) <= eps(real(T)) * 10
                k_done = j - 1
                break
            end

            rel_res = Float64(abs(g[j + 1])) / b_norm
            if rel_res <= tol || total_iters >= maxiter
                break
            end
        end

        if k_done > 0
            R_sub = UpperTriangular(@view(H[1:k_done, 1:k_done]))
            sv = svdvals(Matrix(R_sub))
            if !isempty(sv)
                c_k = sv[end] > eps(real(T)) * sv[1] ? Float64(sv[1] / sv[end]) : Inf
                cond_est = max(cond_est, c_k)
            end
            y = R_sub \ @view(g[1:k_done])
            mul!(u_step, @view(V[:, 1:k_done]), y)
            _apply_precond!(z, P, u_step)
            @. x += z
        end

        rel_res <= tol && break
    end

    mul!(w, A, x)
    @. r = b - w
    rel_res = Float64(norm(r)) / b_norm
    return x, rel_res, total_iters, cond_est
end

function _layout_label(A::HyperArray)
    if A.layout_tag == LAYOUT_H2
        return "H2"
    elseif A.layout_tag == LAYOUT_HMATRIX
        return "HMatrix"
    elseif A.layout_tag == LAYOUT_BUTTERFLY
        return "Butterfly"
    else
        return "BLR2"
    end
end

function solve_certified(
    A::HyperArray{T, 2},
    b::AbstractVector;
    max_residual::Float64=1e-7,
    maxiter::Int=250,
    restart::Int=30,
    max_refines::Int=2,
    preconditioner::Symbol=:auto,
    seed::UInt64=UInt64(0x2a7f19c4)
) where {T}
    m, n = size(A)
    m == n || throw(DimensionMismatch("Kare matris gerekli, gelen boyut: $(size(A))"))
    b_vec = collect(T, b)

    if A.layout_tag == LAYOUT_DENSE
        M = reshape(A.arena, m, n)
        x = M \ b_vec
        res = Float64(norm(b_vec - M * x)) / max(Float64(norm(b_vec)), eps(Float64))
        cond_est = m <= 512 ? (try Float64(cond(M)) catch; NaN end) : NaN
        cert = ComputeCertificate(res, A.err_bound, rel_err_bound(A), 0, A.delta.compactions, 1, seed, :Dense_LAPACK, res <= max_residual, cond_est, :dense_backward_residual)
        return x, cert
    end

    cur = A
    refines = 0
    use_bj = (preconditioner === :auto || preconditioner === :block_jacobi)
    P = use_bj ? _build_block_jacobi(cur) : nothing
    layout_sym = Symbol(_layout_label(cur), P === nothing ? "_GMRES" : "_BJ_GMRES")

    x, res, iters, cond_est = _with_single_blas_thread() do
        _gmres(cur, b_vec, P; tol=max_residual, maxiter=maxiter, restart=restart)
    end

    while res > max_residual && cur.rebuild_fn !== nothing && refines < max_refines
        refines += 1
        cur = cur.rebuild_fn(cur.tol * 0.1)
        P = use_bj ? _build_block_jacobi(cur) : nothing
        x, res, it2, cond_est = _with_single_blas_thread() do
            _gmres(cur, b_vec, P; tol=max_residual, maxiter=maxiter, restart=restart)
        end
        iters += it2
    end

    cert = ComputeCertificate(res, cur.err_bound, rel_err_bound(cur), refines, A.delta.compactions, iters, seed, layout_sym, res <= max_residual, cond_est, :compressed_backward_residual)
    return x, cert
end

function solve_certified(
    adjA::Adjoint{T, HyperArray{T, 2}},
    b::AbstractVector;
    max_residual::Float64=1e-7,
    maxiter::Int=250,
    restart::Int=30,
    max_refines::Int=2,
    preconditioner::Symbol=:auto,
    seed::UInt64=UInt64(0x2a7f19c4)
) where {T}
    A = parent(adjA)
    m, n = size(A)
    m == n || throw(DimensionMismatch("Kare matris gerekli, gelen boyut: $(size(A))"))
    b_vec = collect(T, b)

    if A.layout_tag == LAYOUT_DENSE
        M = reshape(A.arena, m, n)
        x = adjoint(M) \ b_vec
        res = Float64(norm(b_vec - adjoint(M) * x)) / max(Float64(norm(b_vec)), eps(Float64))
        cond_est = m <= 512 ? (try Float64(cond(M)) catch; NaN end) : NaN
        cert = ComputeCertificate(res, A.err_bound, rel_err_bound(A), 0, A.delta.compactions, 1, seed, :DenseAdj_LAPACK, res <= max_residual, cond_est, :dense_backward_residual)
        return x, cert
    end

    cur = A
    refines = 0
    use_bj = (preconditioner === :auto || preconditioner === :block_jacobi)
    P = use_bj ? _build_block_jacobi(cur; is_adjoint=true) : nothing
    layout_sym = Symbol(_layout_label(cur), P === nothing ? "_Adj_GMRES" : "_Adj_BJ_GMRES")

    x, res, iters, cond_est = _with_single_blas_thread() do
        _gmres(adjoint(cur), b_vec, P; tol=max_residual, maxiter=maxiter, restart=restart)
    end

    while res > max_residual && cur.rebuild_fn !== nothing && refines < max_refines
        refines += 1
        cur = cur.rebuild_fn(cur.tol * 0.1)
        P = use_bj ? _build_block_jacobi(cur; is_adjoint=true) : nothing
        x, res, it2, cond_est = _with_single_blas_thread() do
            _gmres(adjoint(cur), b_vec, P; tol=max_residual, maxiter=maxiter, restart=restart)
        end
        iters += it2
    end

    cert = ComputeCertificate(res, cur.err_bound, rel_err_bound(cur), refines, A.delta.compactions, iters, seed, layout_sym, res <= max_residual, cond_est, :compressed_backward_residual)
    return x, cert
end

Base.:\(A::HyperArray{T, 2}, b::AbstractVector) where {T} = first(solve_certified(A, b; max_residual=max(A.tol, 1e-7)))
Base.:\(adjA::Adjoint{T, HyperArray{T, 2}}, b::AbstractVector) where {T} = first(solve_certified(adjA, b; max_residual=max(parent(adjA).tol, 1e-7)))
