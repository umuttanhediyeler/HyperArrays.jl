# HyperArrays.jl

[![CI](https://github.com/umuttanhediyeler/HyperArrays.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/umuttanhediyeler/HyperArrays.jl/actions/workflows/CI.yml)
[![Release](https://img.shields.io/github/v/release/umuttanhediyeler/HyperArrays.jl)](https://github.com/umuttanhediyeler/HyperArrays.jl/releases)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://umuttanhediyeler.github.io/HyperArrays.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-dependency, flat-arena hierarchical matrix and tensor compression engine in pure Julia.**

`HyperArrays.jl` represents massive structured matrices, integral operators, high-frequency oscillatory kernels, and high-dimensional tensors inside a single contiguous, pointer-free `Vector{T}` arena—while exposing standard `AbstractArray` semantics, certified linear solvers, compressed-space automatic differentiation, and a C/Python ABI.

---

## Core Architecture

Every representation shares a flat arena layout, tracked Frobenius error bounds (`err_upper_bound`, `rel_err_bound`), sparse mutable overlays (`DeltaOverlay` + `compact!`), and LPT multi-threaded scheduling:

| Layout | Constructor | Target Regime | Complexity |
| :--- | :--- | :--- | :--- |
| **Dense (BLAS)** | `HyperArray(A)` | Small (`≤ 256`) or high-entropy / noisy arrays (automatic safe fallback) | $O(N^2)$ |
| **BLR²** | `HyperOperator(..., layout=:blr2)` | Flat block low-rank operators | $O(N^{1.5})$ |
| **H-Matrix** | `HyperOperator(..., layout=:hmatrix)` | 1D/2D/3D kernel matrices with KD-Tree geometry | $O(N \log N)$ |
| **Nested H²-Matrix** | `HyperOperator(..., layout=:h2)` | Large-scale elliptic/smooth kernels with shared nested cluster bases | $O(N)$ |
| **Tensor Train / QTT** | `HyperArray(A_nd)`, `HyperTensor`, `HyperQTT` | High-dimensional $N$-D tensors & $2^L$-length vectors via 2-site DMRG-Cross | $O(d n r^2)$ |
| **Butterfly (IDBF)** | `HyperButterfly(f, (m, n))` | High-frequency oscillatory operators (DFT, Fourier integral, wave kernels) | $O(N \log N)$ |

Additional subsystems included with **zero third-party dependencies** (Julia stdlib only: `LinearAlgebra`, `Printf`, `Random`, `TOML`):
- **Certified Solver (`solve_certified` / `\`):** Right-preconditioned Block-Jacobi GMRES with automatic accuracy refinement and `ComputeCertificate` diagnostics for both $Ax = b$ and $A^* \lambda = c$.
- **Compressed Automatic Differentiation (`src/autodiff.jl`):** Matrix-free `Adjoint` matvec across all 2D layouts, `pullback_matvec`, and implicit differentiation (`grad_solve`) without ever materializing dense matrices.
- **Lazy Algebra & Broadcast Fusion:** `2.0 .* K1 .- 0.5 .* K2` fuses into `LazyHyperExpr` with propagated error envelopes; nonlinear elementwise ops cleanly fall back to dense arrays.
- **Hardware Wisdom (`calibrate!`):** FFTW-style runtime BLAS & leaf-size calibration persisted to `~/.hyperarrays_wisdom.toml`.
- **Expert Pinning (`@pin_format`):** Lock layout and leaf/block parameters explicitly in one expression.
- **C ABI & Python Bridge (`capi/hyperarrays.h`, `python/hyperarrays.py`):** Opaque handle table for zero-copy C/C++/NumPy interoperability.

---

## Measured Benchmarks

Measured on Apple Silicon (`aarch64`, 8 threads, Julia 1.13, `Float64` / `ComplexF64`):

| Benchmark | Dense Equivalent | Arena Memory | Compression | Performance | Accuracy |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1D Fredholm (`131,072 × 131,072`, H²)** | `128.00 GiB` | `141.72 MiB` | **924.85×** | Matvec `4.58 ms` · Solve `0.16 s` | `res = 5.40e-07` (`PASS`) |
| **3D Point Cloud (`16,384 × 16,384`, H²)** | `2.00 GiB` | `551.34 MiB` | **3.71×** | Matvec `16.93 ms` · Solve `0.39 s` | `res = 6.16e-06` (`PASS`) |
| **3D Point Cloud (`32,768 × 32,768`, H-Mat)** | `8.00 GiB` | `1.45 GiB` | **5.53×** | Solve `1.68 s` | `res = 7.79e-06` (`PASS`) |
| **High-Freq DFT (`8,192 × 8,192`, Butterfly)** | `1.00 GiB` | `117.96 MiB` | **8.68×** | Build `0.80 s` · Matvec `6.19 ms` · Adj `6.42 ms` | Unitary err `1.16e-08` |
| **Inverse Design Adjoint (`32,768²`, `grad_solve`)** | `8.00 GiB` | `~72 MiB` | **>110×** | Fwd + Adj + Param Grad **`0.12 s`** | `res = 3.94e-07` (`PASS`) |
| **1D QTT (`2^30 = 1.07B` elements)** | `8.00 GiB` | `5.64 KiB` | **1.49 × 10⁶×** | `dot()` **`5.7 µs`** · `norm()` **`5.7 µs`** | Point err `2.64e-11` |
| **8D Tensor (`16^8 = 4.29B` elements, TT-Cross)** | `32.00 GiB` | `28.44 KiB` | **1.18 × 10⁶×** | Build `0.42 s` | Point err `8.23e-08` |

---

## Installation

```julia
using Pkg
Pkg.add("HyperArrays")
```

Or directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/umuttanhediyeler/HyperArrays.jl")
```

---

## Quick Start

```julia
using LinearAlgebra, HyperArrays

# 1. 128 GiB Fredholm operator compressed to ~142 MiB via Nested H2
N = 131_072
coords = collect(range(0.0, 200.0, length=N))
dx = 200.0 / N
fred(i, j) = (i == j ? 1.0 : 0.0) + dx / sqrt(1.0 + (coords[i] - coords[j])^2)

K = HyperOperator(fred, (N, N); tol=1e-6, layout=:h2)
explain(K)

b = randn(N)
x, cert = solve_certified(K, b; max_residual=1e-6)

# 2. Billion-scale QTT vector (2^30 elements in ~5.6 KiB)
L = 30
q = HyperQTT(idx -> sin(10.0 * pi * (idx - 1) / (1 << L)), L; tol=1e-10)
nrm = norm(q)

# 3. High-frequency oscillatory operator via Butterfly (IDBF)
M = 4096
dft(i, j) = exp(-2pi * im * (i - 1) * (j - 1) / M) / sqrt(Float64(M))
B = HyperButterfly(dft, (M, M); T=ComplexF64, tol=1e-6)
y = B * randn(ComplexF64, M)

# 4. Implicit differentiation in compressed space: dL/dtheta where A(theta)*x = b
res = grad_solve(K, b, randn(N), [K]; max_residual=1e-6)

# 5. Expert override & hardware calibration
calibrate!()
K_pinned = @pin_format HyperOperator(fred, (2048, 2048); tol=1e-6) H2(leaf_size=64)
```

---

## Testing & Benchmarks

```bash
julia -t auto --project=. -e 'using Pkg; Pkg.test()'
julia -t auto --project=. benchmarks/bench_v050.jl
```

## License

MIT License — see [LICENSE](LICENSE).

---

## Scientific Scope & Limitations

- **Error semantics (`error_semantics(A)`):** Full dense SVD yields `:svd_upper_bound`; matrix-free ACA, DMRG-Cross, and Butterfly (`n_err_samples`) produce *a posteriori* heuristic or Monte Carlo estimates, not formal worst-case bounds.
- **Solver certificate (`solve_certified`):** Verifies the compressed **backward residual** and reports a GMRES/Hessenberg condition estimate (`cert.cond_estimate`); forward error still scales with `kappa(A)`.
- **Scope:** Block-Jacobi GMRES targets diagonally dominant 2nd-kind operators (1st-kind/Helmholtz need H-LU). Use `FFTW.jl` for uniform 1D DFT; `HyperButterfly` targets variable-phase FIOs.
