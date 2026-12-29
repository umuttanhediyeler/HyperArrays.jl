using Test
using LinearAlgebra
using Random
using HyperArrays

@testset "HyperArrays.jl v1.0.0" begin
    @testset "1. Kucuk matris otomatik Dense bypass" begin
        M = randn(64, 64)
        H = HyperArray(M; tol=1e-6)
        @test H.layout_tag == HyperArrays.LAYOUT_DENSE
        @test H[10, 20] == M[10, 20]
        x = randn(64)
        @test norm(H * x - M * x) <= 1e-12
        @test norm(H' * x - M' * x) <= 1e-12
        H[3, 4] = 99.5
        @test H[3, 4] == 99.5
    end

    @testset "2. Yuksek entropili gurultude guvenli Dense geri donusu" begin
        Random.seed!(42)
        noise = randn(512, 512)
        H_noise = HyperArray(noise; tol=1e-6, block_size=128)
        @test H_noise.layout_tag == HyperArrays.LAYOUT_DENSE
        x = randn(512)
        @test norm(H_noise * x - noise * x) <= 1e-10
    end

    @testset "3. Nested H2-Matrix (1D Fredholm, getindex, mul!, adjoint)" begin
        N = 2048
        coords = collect(range(0.0, 40.0, length=N))
        dx = 40.0 / N
        fred(i, j) = (i == j ? 1.0 : 0.0) + (1.0 + 0.0002 * i) * dx / sqrt(1.0 + (coords[i] - coords[j])^2)

        K_hmat = HyperOperator(fred, (N, N); tol=1e-6, leaf_size=128, layout=:hmatrix)
        K_h2   = HyperOperator(fred, (N, N); tol=1e-6, leaf_size=128, layout=:h2)
        @test K_hmat.layout_tag == HyperArrays.LAYOUT_HMATRIX
        @test K_h2.layout_tag == HyperArrays.LAYOUT_H2
        @test length(K_h2.arena) < length(K_hmat.arena)
        @test rel_err_bound(K_h2) <= 5e-6

        @test abs(K_h2[1, 1] - fred(1, 1)) < 1e-12
        @test abs(K_h2[15, 1900] - fred(15, 1900)) < 1e-5

        x = randn(N)
        y = randn(N)
        @test norm(K_h2 * x - K_hmat * x) / norm(K_hmat * x) < 2e-6
        @test isapprox(dot(y, K_h2 * x), dot(K_h2' * y, x); rtol=1e-11)
        @test isapprox(dot(y, K_hmat * x), dot(K_hmat' * y, x); rtol=1e-11)

        buf = IOBuffer()
        explain(buf, K_h2)
        @test occursin("Nested H2-Matrix", String(take!(buf)))
    end

    @testset "4. DeltaOverlay setindex! ve H2 kompakt compaction" begin
        N = 1024
        coords = collect(range(0.0, 20.0, length=N))
        fred(i, j) = (i == j ? 1.0 : 0.0) + 0.02 / sqrt(1.0 + (coords[i] - coords[j])^2)
        K = HyperOperator(fred, (N, N); tol=1e-6, leaf_size=128, dirty_limit=4, layout=:h2)

        orig = K[10, 900]
        K[10, 900] = orig + 2.5
        @test isapprox(K[10, 900], orig + 2.5; atol=1e-12)
        @test length(K.delta.diffs) == 1

        K[11, 901] = 1.25
        K[12, 902] = 2.25
        K[1, 1] = 7.75
        @test K.delta.compactions >= 1
        @test isempty(K.delta.diffs)
        @test isapprox(K[10, 900], orig + 2.5; atol=1e-12)
        @test isapprox(K[1, 1], 7.75; atol=1e-12)

        x = randn(N); y = randn(N)
        @test isapprox(dot(y, K * x), dot(K' * y, x); rtol=1e-11)
    end

    @testset "5. Tembel DAG, Lazy Adjoint ve HyperBroadcastStyle fuzyonu" begin
        N = 1024
        coords = collect(range(0.0, 20.0, length=N))
        rbf(i, j) = exp(-((coords[i] - coords[j])^2) / 2.0) + (i == j ? 0.5 : 0.0)
        K = HyperOperator(rbf, (N, N); tol=1e-6, leaf_size=128)

        fused = 2.0 .* K .- 0.5 .* K
        @test fused isa LazyHyperExpr
        x = randn(N); y = randn(N)
        @test norm(fused * x - 1.5 * (K * x)) / norm(K * x) < 1e-12
        @test isapprox(dot(y, fused * x), dot(fused' * y, x); rtol=1e-11)

        K_small = HyperArray(randn(32, 32))
        S_nl = sin.(K_small)
        @test S_nl isa Matrix{Float64}
        @test norm(S_nl - sin.(Matrix(K_small))) < 1e-12
    end

    @testset "6. Sertifikali cozucu (H2_BJ_GMRES, Adjoint ve backslash)" begin
        N = 1024
        coords = collect(range(0.0, 20.0, length=N))
        dx = 20.0 / N
        fred(i, j) = (i == j ? 1.0 : 0.0) + (1.0 + 0.0005 * i) * dx / sqrt(1.0 + (coords[i] - coords[j])^2)
        K = HyperOperator(fred, (N, N); tol=1e-7, leaf_size=128, layout=:h2)

        b = randn(N)
        x, cert = solve_certified(K, b; max_residual=1e-6)
        @test cert.passed
        @test cert.achieved_residual <= 1e-6
        @test cert.layout_used == :H2_BJ_GMRES

        xa, certa = solve_certified(K', b; max_residual=1e-6)
        @test certa.passed
        @test certa.layout_used == :H2_Adj_BJ_GMRES
        @test norm(K' * xa - b) / norm(b) <= 1e-6
    end

    @testset "7. 3B nokta bulutu (Nested H2 + KD-Tree regresyon)" begin
        Random.seed!(123)
        N = 1024
        coords_3d = rand(3, N) .* 15.0
        kernel3d(p, q) = 1.0 / sqrt(1.0 + (p[1]-q[1])^2 + (p[2]-q[2])^2 + (p[3]-q[3])^2)

        K = HyperOperator(kernel3d, coords_3d; nugget=2.0, tol=1e-5, layout=:h2)
        @test K.layout_tag == HyperArrays.LAYOUT_H2
        K_exact = [kernel3d(@view(coords_3d[:, i]), @view(coords_3d[:, j])) + (i == j ? 2.0 : 0.0)
                   for i in 1:N, j in 1:N]

        x = randn(N); y = randn(N)
        @test norm(K * x - K_exact * x) / norm(K_exact * x) < 5e-5
        @test norm(K' * y - K_exact' * y) / norm(K_exact' * y) < 5e-5

        Random.seed!(7)
        C = rand(3, 4096) .* 25.0
        tree = HyperArrays._build_cluster_tree(C, 64)
        @test tree.nodes[tree.nodes[1].left].diam < tree.nodes[1].diam * 0.92
    end

    @testset "8. ComplexF64 Helmholtz dalga operatoru (Nested H2 + Adjoint)" begin
        Random.seed!(31)
        N = 1024
        coords = collect(range(0.0, 12.0, length=N))
        k_wave = 1.5
        helm(i, j) = begin
            r = abs(coords[i] - coords[j]) + 0.25
            (i == j ? 2.0 + 0.0im : 0.0 + 0.0im) + 0.02 * exp(im * k_wave * r) / r
        end

        Z = HyperOperator(helm, (N, N); T=ComplexF64, tol=1e-6, leaf_size=64, layout=:h2)
        Z_exact = [helm(i, j) for i in 1:N, j in 1:N]
        v = randn(ComplexF64, N)
        @test norm(Z * v - Z_exact * v) / norm(Z_exact * v) < 1e-5
        @test norm(Z' * v - Z_exact' * v) / norm(Z_exact' * v) < 1e-5
    end

    @testset "9. N-Boyutlu TT-SVD, HyperTensor (8B) ve HyperQTT (2^30)" begin
        A4 = [sin(0.2 * i + 0.15 * j) + exp(-0.1 * (k + l)) for i in 1:16, j in 1:16, k in 1:16, l in 1:16]
        H4 = HyperArray(A4; tol=1e-8)
        @test H4.layout_tag == HyperArrays.LAYOUT_TT
        @test isapprox(norm(H4), norm(A4); rtol=1e-7)

        dims = ntuple(_ -> 16, 8)
        f8(i1, i2, i3, i4, i5, i6, i7, i8) = sin(0.05 * (i1 + i2 + i3 + i4 + i5 + i6 + i7 + i8))
        T8 = HyperTensor(f8, dims; tol=1e-7, max_rank=16)
        @test abs(T8[2, 4, 6, 8, 10, 12, 14, 16] - f8(2, 4, 6, 8, 10, 12, 14, 16)) < 1e-6

        L = 30; N = 1 << L
        f_sin(idx) = sin(2.0 * pi * (idx - 1) / N)
        q1 = HyperQTT(f_sin, L; tol=1e-10, max_rank=16)
        @test q1.layout_tag == HyperArrays.LAYOUT_QTT
        @test abs(q1[123_456_789] - f_sin(123_456_789)) < 1e-9
    end

    @testset "10. HyperButterfly (Yuksek Frekansli Fourier / Salinimli Operator)" begin
        Random.seed!(77)
        N = 512
        dft(i, j) = exp(-2.0 * pi * im * (i - 1) * (j - 1) / N) / sqrt(Float64(N))
        B = HyperButterfly(dft, (N, N); T=ComplexF64, tol=1e-6, leaf_size=8, max_rank=32)
        @test B.layout_tag == HyperArrays.LAYOUT_BUTTERFLY
        @test length(B.arena) < N * N

        B_exact = [dft(i, j) for i in 1:N, j in 1:N]
        @test abs(B[17, 403] - B_exact[17, 403]) < 1e-5
        @test abs(B[512, 1] - B_exact[512, 1]) < 1e-5

        x = randn(ComplexF64, N)
        y = randn(ComplexF64, N)
        @test norm(B * x - B_exact * x) / norm(B_exact * x) < 5e-6
        @test norm(B' * y - B_exact' * y) / norm(B_exact' * y) < 5e-6
        @test norm(B' * (B * x) - x) / norm(x) < 1e-5

        B[5, 5] = 3.0 + 4.0im
        @test isapprox(B[5, 5], 3.0 + 4.0im; atol=1e-12)
        compact!(B)
        @test isapprox(B[5, 5], 3.0 + 4.0im; atol=1e-12)

        buf = IOBuffer()
        explain(buf, B)
        @test occursin("Butterfly", String(take!(buf)))
    end

    @testset "11. Sikistirilmis Otomatik Turev (grad_solve vs Sonlu Fark)" begin
        Random.seed!(101)
        N = 512
        coords = collect(range(0.0, 15.0, length=N))
        dx = 15.0 / N
        k_base(i, j) = dx / sqrt(1.0 + (coords[i] - coords[j])^2)

        theta1, theta2 = 1.8, 0.7
        build_A(t1, t2) = HyperOperator((i, j) -> (i == j ? t1 : 0.0) + t2 * k_base(i, j),
                                        (N, N); tol=1e-9, leaf_size=64, layout=:h2)
        dA1 = HyperOperator((i, j) -> (i == j ? 1.0 : 0.0), (N, N); tol=1e-9, leaf_size=64, layout=:h2)
        dA2 = HyperOperator(k_base, (N, N); tol=1e-9, leaf_size=64, layout=:h2)

        A = build_A(theta1, theta2)
        b = randn(N)
        c = randn(N)

        res = grad_solve(A, b, c, [dA1, dA2]; max_residual=1e-9)
        @test res.cert_fwd.passed
        @test res.cert_adj.passed

        eps_fd = 1e-5
        xp1, _ = solve_certified(build_A(theta1 + eps_fd, theta2), b; max_residual=1e-9)
        xm1, _ = solve_certified(build_A(theta1 - eps_fd, theta2), b; max_residual=1e-9)
        fd1 = (dot(c, xp1) - dot(c, xm1)) / (2 * eps_fd)

        xp2, _ = solve_certified(build_A(theta1, theta2 + eps_fd), b; max_residual=1e-9)
        xm2, _ = solve_certified(build_A(theta1, theta2 - eps_fd), b; max_residual=1e-9)
        fd2 = (dot(c, xp2) - dot(c, xm2)) / (2 * eps_fd)

        @test isapprox(res.g_params[1], fd1; rtol=1e-5)
        @test isapprox(res.g_params[2], fd2; rtol=1e-5)
    end

    @testset "12. C ABI (Opak Handle + Ham Isaretci ccall Dogrulamasi)" begin
        f_create = @cfunction(ha_create_fredholm_1d, Int64, (Int64, Float64, Float64, Int32))
        f_mv     = @cfunction(ha_matvec, Int32, (Int64, Ptr{Float64}, Ptr{Float64}, Int64, Int64))
        f_solve  = @cfunction(ha_solve_certified, Int32, (Int64, Ptr{Float64}, Ptr{Float64}, Int64, Float64, Ptr{Float64}, Ptr{Int32}))
        f_stats  = @cfunction(ha_get_stats, Int32, (Int64, Ptr{Int64}, Ptr{Float64}, Ptr{Int32}))
        f_free   = @cfunction(ha_free, Int32, (Int64,))

        N = Int64(512)
        h = ccall(f_create, Int64, (Int64, Float64, Float64, Int32), N, 20.0, 1e-7, Int32(3))
        @test h > 0

        b = randn(N)
        y = zeros(Float64, N)
        x = zeros(Float64, N)
        res_ref = Ref{Float64}(0.0)
        it_ref = Ref{Int32}(0)
        bytes_ref = Ref{Int64}(0)
        rel_ref = Ref{Float64}(0.0)
        lay_ref = Ref{Int32}(0)

        @test ccall(f_mv, Int32, (Int64, Ptr{Float64}, Ptr{Float64}, Int64, Int64), h, b, y, N, N) == 0
        @test norm(y) > 0.0

        rc = ccall(f_solve, Int32, (Int64, Ptr{Float64}, Ptr{Float64}, Int64, Float64, Ptr{Float64}, Ptr{Int32}),
                   h, b, x, N, 1e-7, res_ref, it_ref)
        @test rc == 0
        @test res_ref[] <= 1e-7
        @test it_ref[] > 0

        @test ccall(f_stats, Int32, (Int64, Ptr{Int64}, Ptr{Float64}, Ptr{Int32}), h, bytes_ref, rel_ref, lay_ref) == 0
        @test bytes_ref[] > 0
        @test lay_ref[] == Int32(HyperArrays.LAYOUT_H2)

        @test ccall(f_free, Int32, (Int64,), h) == 0
        @test ccall(f_free, Int32, (Int64,), h) == -1
    end
end

@testset "Scientific Diagnostics & Honesty" begin
    H_dense = HyperArray(randn(16, 16); tol=1e-6)
    @test error_semantics(H_dense) === :exact
    @test err_estimate(H_dense) == err_upper_bound(H_dense)
    @test rel_err_estimate(H_dense) == rel_err_bound(H_dense)

    N = 1024
    coords = collect(range(0.0, 10.0, length=N))
    f_well(i, j) = (i == j ? 1.0 : 0.0) + (10.0 / N) / sqrt(1.0 + (coords[i] - coords[j])^2)
    f_ill(i, j)  = (i == j ? 1e-2 : 0.0) + (10.0 / N) / sqrt(1.0 + (coords[i] - coords[j])^2)
    K_well = HyperOperator(f_well, (N, N); tol=1e-6, leaf_size=64, layout=:h2)
    K_ill  = HyperOperator(f_ill,  (N, N); tol=1e-6, leaf_size=64, layout=:h2)
    @test error_semantics(K_well) === :heuristic_aca_estimate
    @test error_semantics(2.0 * K_well) === :heuristic_aca_estimate

    b = randn(N)
    _, cert_well = solve_certified(K_well, b; max_residual=1e-6)
    _, cert_ill  = solve_certified(K_ill,  b; max_residual=1e-6)
    @test cert_well.passed
    @test cert_well.residual_kind === :compressed_backward_residual
    @test cert_well.cond_estimate >= 1.0
    @test cert_ill.cond_estimate > cert_well.cond_estimate

    _, cert_d = solve_certified(H_dense, randn(16); max_residual=1e-10)
    @test cert_d.residual_kind === :dense_backward_residual
    @test cert_d.cond_estimate >= 1.0

    q = HyperQTT(idx -> sin(2pi * (idx - 1) / 256), 8; tol=1e-7)
    @test error_semantics(q) === :heuristic_cross_estimate

    M = 256
    xs = [(i - 1) / M for i in 1:M]
    ys = [(j - 1) / M for j in 1:M]
    fio(i, j) = exp(-2pi * im * M * (xs[i] * ys[j] + 0.05 * xs[i]^2 * ys[j] + 0.02 * sin(pi * xs[i]) * sin(pi * ys[j]))) / sqrt(Float64(M))
    B_fio = HyperButterfly(fio, (M, M); T=ComplexF64, tol=1e-5, leaf_size=16, max_rank=32, n_err_samples=192)
    @test error_semantics(B_fio) === :statistical_mc_estimate
    vf = randn(ComplexF64, M)
    A_fio = [fio(i, j) for i in 1:M, j in 1:M]
    @test norm(B_fio * vf - A_fio * vf) / norm(A_fio * vf) < 5e-4
end
