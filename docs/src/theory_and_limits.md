# Theory, Error Semantics & Scientific Limits

## Algorithmic Foundations
1. **H-Matrix & Nested H2** — Hackbusch (1999), Börm (2010).
2. **BLR2** — Amestoy, Ashcraft, Boiteau, Buttari, Mary et al.
3. **TT / QTT & DMRG-Cross** — Oseledets (2011), Khoromskij, Savostyanov.
4. **Butterfly (IDBF)** — Ying, Yang, Liu.
5. **Adjoint Differentiation (`grad_solve`)** — Adjoint-state method for `A(θ)x = b`.

## Error Semantics (`error_semantics(A)`)
| Value | Source | Status |
| :--- | :--- | :--- |
| `:exact` | `LAYOUT_DENSE` | Zero compression error. |
| `:svd_upper_bound` | Full dense SVD | Deterministic Frobenius bound. |
| `:heuristic_aca_estimate` | Matrix-free `HyperOperator` | Heuristic *a posteriori* estimate (not a formal bound). |
| `:heuristic_cross_estimate` | Matrix-free `HyperTensor` / `HyperQTT` | Heuristic cross-sampling estimate (not a formal bound). |
| `:statistical_mc_estimate` | `HyperButterfly` (`n_err_samples`) | Statistical Monte Carlo estimate (not a formal bound). |

## Solver Certificate & Known Limits
- `solve_certified` verifies the compressed **backward residual** and estimates `cert.cond_estimate` from GMRES Hessenberg singular values; forward error scales with `kappa(A)`.
- Block-Jacobi GMRES targets diagonally dominant 2nd-kind operators; 1st-kind or high-wavenumber Helmholtz systems require H-LU.
- Matrix-free sampling can miss isolated spikes; uniform 1D DFT is a correctness test (use `FFTW.jl` for uniform DFTs).
- Not in `v1.x`: compressed matrix-matrix multiplication (`C = A * B`) with recompression, GPU offloading, MPI.
