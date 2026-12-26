const _CAPI_LOCK = ReentrantLock()
const _CAPI_HANDLES = Dict{Int64, Any}()
const _CAPI_NEXT_ID = Ref{Int64}(1)

function _capi_store(obj)::Int64
    lock(_CAPI_LOCK) do
        id = _CAPI_NEXT_ID[]
        _CAPI_NEXT_ID[] = id + 1
        _CAPI_HANDLES[id] = obj
        return id
    end
end

function _capi_get(handle::Int64)
    lock(_CAPI_LOCK) do
        return get(_CAPI_HANDLES, handle, nothing)
    end
end

function ha_create_dense(ptr::Ptr{Float64}, m::Int64, n::Int64, tol::Float64)::Int64
    (ptr == C_NULL || m <= 0 || n <= 0) && return Int64(0)
    M = copy(unsafe_wrap(Array, ptr, (Int(m), Int(n)); own=false))
    H = HyperArray(M; tol=tol)
    return _capi_store(H)
end

function ha_create_fredholm_1d(n::Int64, domain_len::Float64, tol::Float64, layout_code::Int32)::Int64
    n <= 0 && return Int64(0)
    N = Int(n)
    coords = collect(range(0.0, domain_len, length=N))
    dx = domain_len / N
    f = (i, j) -> (i == j ? 1.0 : 0.0) + dx / sqrt(1.0 + (coords[i] - coords[j])^2)
    lay = layout_code == 1 ? :blr2 : (layout_code == 2 ? :hmatrix : (layout_code == 3 ? :h2 : :auto))
    H = HyperOperator(f, (N, N); tol=tol, layout=lay)
    return _capi_store(H)
end

function ha_create_rbf_nd(coords_ptr::Ptr{Float64}, d::Int64, n::Int64,
                          sigma::Float64, nugget::Float64, tol::Float64)::Int64
    (coords_ptr == C_NULL || d <= 0 || n <= 0) && return Int64(0)
    C = copy(unsafe_wrap(Array, coords_ptr, (Int(d), Int(n)); own=false))
    inv_s2 = 1.0 / (sigma * sigma)
    kfn = (p, q) -> begin
        s = 0.0
        @inbounds for k in eachindex(p)
            diff = p[k] - q[k]
            s += diff * diff
        end
        return exp(-s * inv_s2)
    end
    H = HyperOperator(kfn, C; nugget=nugget, tol=tol)
    return _capi_store(H)
end

function ha_matvec(handle::Int64, x_ptr::Ptr{Float64}, y_ptr::Ptr{Float64},
                   n_in::Int64, m_out::Int64)::Int32
    H = _capi_get(handle)
    (H === nothing || x_ptr == C_NULL || y_ptr == C_NULL) && return Int32(-1)
    size(H) == (Int(m_out), Int(n_in)) || return Int32(-2)
    x = unsafe_wrap(Array, x_ptr, Int(n_in); own=false)
    y = unsafe_wrap(Array, y_ptr, Int(m_out); own=false)
    mul!(y, H, x)
    return Int32(0)
end

function ha_adjoint_matvec(handle::Int64, x_ptr::Ptr{Float64}, y_ptr::Ptr{Float64},
                           m_in::Int64, n_out::Int64)::Int32
    H = _capi_get(handle)
    (H === nothing || x_ptr == C_NULL || y_ptr == C_NULL) && return Int32(-1)
    size(H) == (Int(m_in), Int(n_out)) || return Int32(-2)
    x = unsafe_wrap(Array, x_ptr, Int(m_in); own=false)
    y = unsafe_wrap(Array, y_ptr, Int(n_out); own=false)
    mul!(y, adjoint(H), x)
    return Int32(0)
end

function ha_solve_certified(handle::Int64, b_ptr::Ptr{Float64}, x_ptr::Ptr{Float64},
                            n::Int64, max_res::Float64, out_res::Ptr{Float64},
                            out_iters::Ptr{Int32})::Int32
    H = _capi_get(handle)
    (H === nothing || b_ptr == C_NULL || x_ptr == C_NULL) && return Int32(-1)
    size(H) == (Int(n), Int(n)) || return Int32(-2)
    b = unsafe_wrap(Array, b_ptr, Int(n); own=false)
    x_out = unsafe_wrap(Array, x_ptr, Int(n); own=false)
    x, cert = solve_certified(H, b; max_residual=max_res)
    copyto!(x_out, x)
    out_res != C_NULL && unsafe_store!(out_res, cert.achieved_residual)
    out_iters != C_NULL && unsafe_store!(out_iters, Int32(cert.iterations))
    return cert.passed ? Int32(0) : Int32(1)
end

function ha_get_stats(handle::Int64, out_arena_bytes::Ptr{Int64},
                      out_rel_err::Ptr{Float64}, out_layout::Ptr{Int32})::Int32
    H = _capi_get(handle)
    H === nothing && return Int32(-1)
    out_arena_bytes != C_NULL && unsafe_store!(out_arena_bytes, Int64(length(H.arena) * sizeof(eltype(H))))
    out_rel_err != C_NULL && unsafe_store!(out_rel_err, rel_err_bound(H))
    out_layout != C_NULL && unsafe_store!(out_layout, Int32(H.layout_tag))
    return Int32(0)
end

function ha_free(handle::Int64)::Int32
    lock(_CAPI_LOCK) do
        haskey(_CAPI_HANDLES, handle) || return Int32(-1)
        delete!(_CAPI_HANDLES, handle)
        return Int32(0)
    end
end
