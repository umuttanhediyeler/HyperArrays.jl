if ccall(:jl_generating_output, Cint, ()) == 1
    let
        rng = MersenneTwister(0x1001)
        M = randn(rng, 16, 16)
        H = HyperArray(M; tol=1e-6)
        x16 = randn(rng, 16)
        H * x16
        H' * x16
        solve_certified(H, x16; max_residual=1e-6)

        coords = collect(range(0.0, 10.0, length=512))
        f1d(i, j) = (i == j ? 1.0 : 0.0) + (10.0 / 512) / sqrt(1.0 + (coords[i] - coords[j])^2)
        K = HyperOperator(f1d, (512, 512); tol=1e-5, leaf_size=64, layout=:h2)
        b = randn(rng, 512)
        K * b
        K' * b
        solve_certified(K, b; max_residual=1e-5)
        solve_certified(K', b; max_residual=1e-5)

        f_qtt(idx) = sin(2.0 * pi * (idx - 1) / 256)
        q = HyperQTT(f_qtt, 8; tol=1e-6, max_rank=8)
        dot(q, q)
        norm(q)

        dft(i, j) = exp(-2.0 * pi * im * (i - 1) * (j - 1) / 64) / 8.0
        B = HyperButterfly(dft, (64, 64); T=ComplexF64, tol=1e-5, leaf_size=8, max_rank=16, force_compress=true)
        z = randn(rng, ComplexF64, 64)
        B * z
        B' * z
    end
end
