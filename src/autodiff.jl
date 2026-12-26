function pullback_matvec(A::Union{HyperArray{T, 2}, LazyHyperExpr{T}}, x::AbstractVector, ȳ::AbstractVector) where {T}
    x̄ = A' * ȳ
    dA_pullback = dA -> Float64(real(dot(ȳ, dA * x)))
    return x̄, dA_pullback
end

function grad_matvec_params(A::Union{HyperArray{T, 2}, LazyHyperExpr{T}}, x::AbstractVector,
                            ȳ::AbstractVector, dA_list::AbstractVector) where {T}
    x̄ = A' * ȳ
    grads = [Float64(real(dot(ȳ, dA * x))) for dA in dA_list]
    return x̄, grads
end

function grad_solve(A::HyperArray{T, 2}, b::AbstractVector, dL_dx::AbstractVector,
                    dA_list::AbstractVector; max_residual::Float64=1e-7,
                    preconditioner::Symbol=:auto) where {T}
    x, cert_fwd = solve_certified(A, b; max_residual=max_residual, preconditioner=preconditioner)
    λ, cert_adj = solve_certified(adjoint(A), dL_dx; max_residual=max_residual, preconditioner=preconditioner)
    g_params = [-Float64(real(dot(λ, dA * x))) for dA in dA_list]
    return (x=x, g_b=λ, g_params=g_params, cert_fwd=cert_fwd, cert_adj=cert_adj)
end
