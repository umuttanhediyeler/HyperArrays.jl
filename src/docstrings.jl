@doc """
    HyperArray(A::AbstractArray; tol=1e-6, ...)

Compress a dense array into a flat-arena `HyperArray`. Dense SVD compression
sets `error_semantics(H) == :svd_upper_bound` (or `:exact` if left dense).
""" HyperArray

@doc """
    HyperOperator(f, dims; tol=1e-6, layout=:auto, coords=nothing, ...)

Matrix-free hierarchical operator (`:h2`, `:hmatrix`, `:blr2`) from kernel `f(i, j)`.
Produces a heuristic *a posteriori* estimate (`:heuristic_aca_estimate`), not a formal bound.
""" HyperOperator

@doc """
    HyperTensor(f, dims; tol=1e-6, max_rank=32, ...)

High-dimensional Tensor Train via matrix-free 2-site DMRG-Cross (`:heuristic_cross_estimate`).
""" HyperTensor

@doc """
    HyperQTT(f, L; tol=1e-8, max_rank=32, ...)

Quantized Tensor Train of length `2^L` via 2-site DMRG-Cross (`:heuristic_cross_estimate`).
""" HyperQTT

@doc """
    HyperButterfly(f, dims; T=ComplexF64, tol=1e-6, leaf_size=8, max_rank=32, n_err_samples=128, ...)

Interpolative Decomposition Butterfly (IDBF) for oscillatory kernels (e.g., variable-phase FIOs).
`n_err_samples` sets the Monte Carlo sample size for the statistical error estimate (`:statistical_mc_estimate`).
""" HyperButterfly

@doc """
    solve_certified(A, b; max_residual=1e-7, maxiter=250, restart=30, max_refines=2, preconditioner=:auto)

Solve `A * x = b` via Block-Jacobi GMRES (or LAPACK for dense arrays) and return `(x, cert::ComputeCertificate)`.
`cert.achieved_residual` verifies the compressed **backward residual** `||A_tilde * x - b|| / ||b||`.
`cert.cond_estimate` is a Krylov/Hessenberg lower-bound estimate of the preconditioned condition number.
Forward error still scales with `kappa(A)`.
""" solve_certified

@doc """
    error_semantics(A)

Returns `:exact`, `:svd_upper_bound`, `:heuristic_aca_estimate`, `:heuristic_cross_estimate`,
or `:statistical_mc_estimate` to clarify the mathematical meaning of `err_estimate(A)`.
""" error_semantics

@doc """
    err_estimate(A)
    rel_err_estimate(A)

Tracked absolute or relative Frobenius error estimate of `A`. Inspect `error_semantics(A)`
to see whether it is a deterministic SVD bound or a heuristic/Monte Carlo estimate.
""" err_estimate

@doc """
    err_upper_bound(A)
    rel_err_bound(A)

Backward-compatible aliases for `err_estimate(A)` and `rel_err_estimate(A)`.
""" err_upper_bound

@doc """
    grad_solve(A, b, dL_dx, dA_list; max_residual=1e-7, ...)

Adjoint-state implicit differentiation `dL/dtheta_k = -lambda' * (dA_k * x)` in compressed space.
""" grad_solve

@doc """
    explain([io], A)

Print layout, arena footprint, compression ratio, error estimate, and error semantics.
""" explain

@doc """
    calibrate!(; save=true)

Benchmark local BLAS throughput and save tuned leaf sizes to `~/.hyperarrays_wisdom.toml`.
""" calibrate!
