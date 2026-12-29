using LinearAlgebra, Printf, Random, HyperArrays

function build_3d(coul, pts, N3)
    for (kw, arg) in ((:coords, pts), (:coords, Matrix(pts')), (:row_coords, pts))
        try
            return kw === :row_coords ?
                HyperOperator(coul, (N3, N3); row_coords=arg, col_coords=arg, tol=1e-5, leaf_size=64, layout=:hmatrix) :
                HyperOperator(coul, (N3, N3); coords=arg, tol=1e-5, leaf_size=64, layout=:hmatrix)
        catch
        end
    end
    return HyperOperator(coul, (N3, N3); tol=1e-5, leaf_size=64, layout=:hmatrix)
end

function run_benchmarks()
    rng = MersenneTwister(42)
    println("=== HyperArrays.jl Scientific Benchmarks (Threads=$(Threads.nthreads()), Julia=$(VERSION)) ===\n")

    N = 1024; coords = collect(range(0.0, 10.0, length=N)); b = randn(rng, N)
    println("[1] Conditioning Stress Test: (I + K) vs (1e-2*I + K), N=$N")
    for (label, shift) in [("Well-conditioned (shift=1.0)", 1.0), ("Near-1st-kind    (shift=1e-2)", 1e-2)]
        kern(i, j) = (i == j ? shift : 0.0) + (10.0 / N) / sqrt(1.0 + (coords[i] - coords[j])^2)
        A = [kern(i, j) for i in 1:N, j in 1:N]
        r_ds = @timed (A \ b); x_ref = r_ds.value; t_ds = r_ds.time; tk = cond(A)
        r_b = @timed HyperOperator(kern, (N, N); tol=1e-6, leaf_size=64, layout=:h2); K = r_b.value; t_b = r_b.time
        r_s = @timed solve_certified(K, b; max_residual=1e-6, maxiter=250); x_h2, cert = r_s.value; t_s = r_s.time
        @printf("  %-30s | true_kappa=%.2e | krylov_cond_est=%.2e\n", label, tk, cert.cond_estimate)
        @printf("    Dense: %5.2f ms | Build: %5.2f ms | Solve: %5.2f ms (%d it) | Comp: %.1fx\n",
                t_ds*1e3, t_b*1e3, t_s*1e3, cert.iterations, (N*N*8.0)/(length(K.arena)*8.0))
        @printf("    Cert res=%.2e | True res=%.2e | Fwd err=%.2e | sem=%s\n\n",
                cert.achieved_residual, norm(A*x_h2-b)/norm(b), norm(x_h2-x_ref)/norm(x_ref), string(error_semantics(K)))
    end

    N3 = 1024; pts = rand(rng, 3, N3); v3 = randn(rng, N3)
    coul(i, j) = 1.0 / sqrt((pts[1,i]-pts[1,j])^2 + (pts[2,i]-pts[2,j])^2 + (pts[3,i]-pts[3,j])^2 + 0.05^2)
    A3 = [coul(i, j) for i in 1:N3, j in 1:N3]
    r_d3 = @timed (A3 * v3); y3_ref = r_d3.value; t_d3 = r_d3.time
    r_b3 = @timed build_3d(coul, pts, N3); K3 = r_b3.value; t_b3 = r_b3.time
    r_m3 = @timed (K3 * v3); y3 = r_m3.value; t_m3 = r_m3.time
    println("[2] 3D Regularized Coulomb Kernel (N=$N3, KD-Tree H-Matrix)")
    @printf("  Dense mv: %.2f ms | Build: %.2f ms | H mv: %.2f ms | Err=%.2e (est=%.2e) | Comp=%.2fx | sem=%s\n\n",
            t_d3*1e3, t_b3*1e3, t_m3*1e3, norm(y3-y3_ref)/norm(y3_ref), rel_err_estimate(K3), (N3*N3*8.0)/(length(K3.arena)*8.0), string(error_semantics(K3)))

    M = 1024; xs = [(i-1)/M for i in 1:M]; ys = [(j-1)/M for j in 1:M]; vf = randn(rng, ComplexF64, M)
    fio(i, j) = exp(-2pi * im * M * (xs[i]*ys[j] + 0.05*xs[i]^2*ys[j] + 0.02*sin(pi*xs[i])*sin(pi*ys[j]))) / sqrt(Float64(M))
    Af = [fio(i, j) for i in 1:M, j in 1:M]
    r_df = @timed (Af * vf); yf_ref = r_df.value; t_df = r_df.time
    r_bf = @timed HyperButterfly(fio, (M, M); T=ComplexF64, tol=1e-5, leaf_size=16, max_rank=32, n_err_samples=256); B = r_bf.value; t_bf = r_bf.time
    r_mf = @timed (B * vf); yf = r_mf.value; t_mf = r_mf.time
    println("[3] Non-Uniform Variable-Phase FIO (M=$M, FFT Not Applicable)")
    @printf("  Dense mv: %.2f ms | Build: %.2f ms | BF mv: %.2f ms | Err=%.2e (MC est=%.2e) | Comp=%.2fx | sem=%s\n\n",
            t_df*1e3, t_bf*1e3, t_mf*1e3, norm(yf-yf_ref)/norm(yf_ref), rel_err_estimate(B), (M*M*16.0)/(length(B.arena)*16.0), string(error_semantics(B)))

    println("[4] Optional Ecosystem Check")
    for pkg in ("HMatrices", "ITensors")
        @printf("  %-12s : %s\n", pkg, Base.find_package(pkg) !== nothing ? "detected" : "not installed in benchmarks/ env")
    end
end
run_benchmarks()
