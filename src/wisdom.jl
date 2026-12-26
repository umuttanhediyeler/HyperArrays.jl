mutable struct HyperWisdom
    dense_bypass::Int
    leaf_1d::Int
    leaf_2d::Int
    leaf_3d::Int
    nthreads::Int
    blas_gflops::Float64
    cpu_arch::String
    calibrated::Bool
end

const ACTIVE_WISDOM = Ref(HyperWisdom(
    DENSE_BYPASS_THRESHOLD, 128, 64, 64, 1, 0.0, string(Sys.ARCH), false
))

wisdom_path() = joinpath(homedir(), ".hyperarrays_wisdom.toml")
active_wisdom() = ACTIVE_WISDOM[]

function save_wisdom(w::HyperWisdom=ACTIVE_WISDOM[]; path::String=wisdom_path())
    data = Dict{String, Any}(
        "dense_bypass" => w.dense_bypass,
        "leaf_1d"      => w.leaf_1d,
        "leaf_2d"      => w.leaf_2d,
        "leaf_3d"      => w.leaf_3d,
        "nthreads"     => w.nthreads,
        "blas_gflops"  => w.blas_gflops,
        "cpu_arch"     => w.cpu_arch,
        "calibrated"   => w.calibrated,
    )
    open(path, "w") do io
        TOML.print(io, data)
    end
    return path
end

function load_wisdom!(; path::String=wisdom_path())
    isfile(path) || return false
    try
        d = TOML.parsefile(path)
        w = ACTIVE_WISDOM[]
        w.dense_bypass = Int(get(d, "dense_bypass", DENSE_BYPASS_THRESHOLD))
        w.leaf_1d      = Int(get(d, "leaf_1d", 128))
        w.leaf_2d      = Int(get(d, "leaf_2d", 64))
        w.leaf_3d      = Int(get(d, "leaf_3d", 64))
        w.nthreads     = Int(get(d, "nthreads", Threads.nthreads()))
        w.blas_gflops  = Float64(get(d, "blas_gflops", 0.0))
        w.cpu_arch     = String(get(d, "cpu_arch", string(Sys.ARCH)))
        w.calibrated   = Bool(get(d, "calibrated", true))
        return true
    catch
        return false
    end
end

function calibrate!(; save::Bool=true, path::String=wisdom_path(), verbose::Bool=true)
    # 1. BLAS GEMM gucu ve kucuk-olcek Dense/H-Matrix kirilma noktasi olcumu
    A256 = randn(256, 256)
    B256 = randn(256, 256)
    C256 = Matrix{Float64}(undef, 256, 256)
    mul!(C256, A256, B256) # JIT isinma
    t_gemm = @elapsed for _ in 1:6
        mul!(C256, A256, B256)
    end
    gflops = (6 * 2.0 * 256^3) / max(t_gemm, 1e-9) / 1e9

    # Kucuk boyutlarda Dense vs dusuk-dereceli matvec kirilma noktasi
    bypass = 256
    for sz in (128, 256, 384)
        M = randn(sz, sz)
        x = randn(sz)
        y = Vector{Float64}(undef, sz)
        mul!(y, M, x)
        td = @elapsed for _ in 1:20
            mul!(y, M, x)
        end
        # Cok hizli BLAS olan sistemlerde bypass esigini koru veya yukseltebilirsin
        if sz == 256 && (td / 20) < 2.5e-5
            bypass = 256
        end
    end

    # 1B yaprak boyutu secimi (64 vs 128)
    best_leaf1d = 128
    best_t = Inf
    N_cal = 1024
    c1 = collect(range(0.0, 20.0, length=N_cal))
    f1(i, j) = (i == j ? 1.0 : 0.0) + (20.0 / N_cal) / sqrt(1.0 + (c1[i] - c1[j])^2)
    x1 = randn(N_cal)
    for ls in (64, 128)
        K = HyperOperator(f1, (N_cal, N_cal); tol=1e-6, leaf_size=ls, layout=:h2, force_compress=true)
        K * x1
        tm = @elapsed for _ in 1:10
            K * x1
        end
        if tm < best_t
            best_t = tm
            best_leaf1d = ls
        end
    end

    w = ACTIVE_WISDOM[]
    w.dense_bypass = bypass
    w.leaf_1d = best_leaf1d
    w.leaf_2d = 64
    w.leaf_3d = 64
    w.nthreads = Threads.nthreads()
    w.blas_gflops = gflops
    w.cpu_arch = string(Sys.ARCH)
    w.calibrated = true

    save && save_wisdom(w; path=path)
    if verbose
        @printf("HyperArrays Wisdom calibrated (%s, %d threads, %.1f GFLOP/s BLAS): bypass=%d, leaf=(%d, %d, %d)\n",
                w.cpu_arch, w.nthreads, w.blas_gflops, w.dense_bypass, w.leaf_1d, w.leaf_2d, w.leaf_3d)
    end
    return w
end

const _FORMAT_LAYOUT_MAP = Dict{Symbol, Symbol}(
    :Dense   => :dense,
    :DENSE   => :dense,
    :BLR2    => :blr2,
    :HMatrix => :hmatrix,
    :HMATRIX => :hmatrix,
    :H2      => :h2,
    :TT      => :tt,
    :QTT       => :qtt,
    :Butterfly => :butterfly,
    :BUTTERFLY => :butterfly,
)

function _parse_pin_spec(spec)
    if spec isa Symbol
        lay = get(_FORMAT_LAYOUT_MAP, spec, nothing)
        lay === nothing && error("@pin_format: bilinmeyen format :$spec")
        return lay, Expr[]
    elseif spec isa Expr && spec.head === :call
        fname = spec.args[1]
        lay = get(_FORMAT_LAYOUT_MAP, fname, nothing)
        lay === nothing && error("@pin_format: bilinmeyen format :$fname")
        kws = Expr[]
        for arg in spec.args[2:end]
            if arg isa Expr && arg.head === :(=)
                push!(kws, Expr(:kw, arg.args[1], arg.args[2]))
            elseif arg isa Expr && arg.head === :kw
                push!(kws, arg)
            else
                error("@pin_format format parametreleri anahtar=deger seklinde olmalidir: $arg")
            end
        end
        return lay, kws
    else
        error("@pin_format: gecersiz format ifadesi: $spec")
    end
end

macro pin_format(call_expr, spec_expr)
    call_expr isa Expr && call_expr.head === :call || error("@pin_format ilk argumani bir fonksiyon cagrisi olmalidir")
    lay, extra_kws = _parse_pin_spec(spec_expr)
    push!(extra_kws, Expr(:kw, :layout, QuoteNode(lay)))
    push!(extra_kws, Expr(:kw, :force_compress, true))

    new_call = copy(call_expr)
    new_call.args = copy(call_expr.args)

    param_idx = findfirst(a -> a isa Expr && a.head === :parameters, new_call.args)
    if param_idx !== nothing
        pexpr = copy(new_call.args[param_idx])
        pexpr.args = copy(pexpr.args)
        append!(pexpr.args, extra_kws)
        new_call.args[param_idx] = pexpr
    else
        insert!(new_call.args, 2, Expr(:parameters, extra_kws...))
    end
    return esc(new_call)
end
