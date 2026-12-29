# HyperArrays.jl

Zero-dependency, pure-Julia hierarchical matrix and tensor compression engine backed by a contiguous flat-arena `Vector{T}` layout: **Dense BLAS**, **BLR2**, **H-Matrix**, **Nested H2**, **TT / QTT**, and **Butterfly (IDBF)**.

## Installation

```julia
using Pkg
Pkg.add("HyperArrays")
```

## Quick Start

```julia
using LinearAlgebra, HyperArrays
N = 2048; coords = collect(range(0.0, 20.0, length=N))
fred(i, j) = (i == j ? 1.0 : 0.0) + (20.0 / N) / sqrt(1.0 + (coords[i] - coords[j])^2)
K = HyperOperator(fred, (N, N); tol=1e-6, layout=:h2)
x, cert = solve_certified(K, randn(N); max_residual=1e-6)
explain(K); println(cert)
```
