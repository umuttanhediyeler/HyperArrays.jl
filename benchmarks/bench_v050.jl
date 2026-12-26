using LinearAlgebra, Printf, Random, HyperArrays

Random.seed!(7)

println("\n=== 1. BUTTERFLY STRES TESTI: 8192 x 8192 Yuksek Frekansli DFT (ComplexF64, 1.00 GiB Dense) ===")
let N = 8192
    dft(i, j) = exp(-2.0 * pi * im * (i - 1) * (j - 1) / N) / sqrt(Float64(N))
    B0 = HyperButterfly((i, j) -> exp(-2pi * im * (i - 1) * (j - 1) / 512) / sqrt(512.0), (512, 512); tol=1e-6, leaf_size=8, max_rank=32)
    B0 * randn(ComplexF64, 512)
    B0' * randn(ComplexF64, 512)

    tb = @elapsed B = HyperButterfly(dft, (N, N); T=ComplexF64, tol=1e-6, leaf_size=8, max_rank=32)
    explain(B)
    x = randn(ComplexF64, N)
    y = B * x
    tmv = @elapsed (y = B * x)
    tadj = @elapsed (x_rec = B' * y)
    unitary_err = norm(x_rec - x) / norm(x)
    @printf("Kurulum: %.2fs | Matvec: %.2fms | Adjoint: %.2fms | Uniter (B'Bx - x) hata: %.2e\n",
            tb, tmv * 1e3, tadj * 1e3, unitary_err)
end

println("\n=== 2. SIKISTIRILMIS OTOMATIK TUREV: N = 32768 (8.00 GiB Dense) Ters Tasarim Gradyani ===")
let N = 32_768
    coords = collect(range(0.0, 200.0, length=N))
    dx = 200.0 / N
    k_base(i, j) = dx / sqrt(1.0 + (coords[i] - coords[j])^2)
    A = HyperOperator((i, j) -> (i == j ? 1.5 : 0.0) + 0.8 * k_base(i, j), (N, N); tol=1e-6, leaf_size=128, layout=:h2)
    dA = HyperOperator(k_base, (N, N); tol=1e-6, leaf_size=128, layout=:h2)
    b = randn(N)
    c = randn(N)
    grad_solve(A, b, c, [dA]; max_residual=1e-6)
    tg = @elapsed res = grad_solve(A, b, c, [dA]; max_residual=1e-6)
    @printf("8 GiB Sistemde Ileri + Eslenik Cozum + Parametre Gradyani: %.2fs | g_param=%.6f\n", tg, res.g_params[1])
    println("  Fwd: ", res.cert_fwd)
    println("  Adj: ", res.cert_adj)
end

println("\n=== 3. ISINMIS QTT (2^30 = 1.07 Milyar Eleman) GERCEK HIZ OLCUMU ===")
let L = 30, N = 1 << L
    f1(idx) = exp(-2.0 * (idx - 1) / N) * sin(10.0 * pi * (idx - 1) / N)
    f2(idx) = exp(-1.5 * (idx - 1) / N) * cos(10.0 * pi * (idx - 1) / N)
    q1 = HyperQTT(f1, L; tol=1e-10, max_rank=24)
    q2 = HyperQTT(f2, L; tol=1e-10, max_rank=24)
    dot(q1, q2); norm(q1)
    tdot = (@elapsed for _ in 1:100; dot(q1, q2); end) / 100
    tnrm = (@elapsed for _ in 1:100; norm(q1); end) / 100
    @printf("1.07 Milyar Elemanli QTT -> dot(): %.3f ms (%.1f us) | norm(): %.3f ms (%.1f us)\n",
            tdot * 1e3, tdot * 1e6, tnrm * 1e3, tnrm * 1e6)
end
