module HyperArrays

using LinearAlgebra
using Printf
using Random
using TOML

import LinearAlgebra: mul!

export HyperArray, HyperMatrix, HyperOperator, HyperTensor, HyperQTT, HyperButterfly,
       LazyHyperExpr, BlockDesc, ClusterNode, ClusterTree, ClusterBasis,
       TTCoreDesc, TTMeta, BFMatDesc, ButterflyMeta,
       DeltaOverlay, ComputeCertificate, HyperBroadcastStyle, HyperWisdom,
       explain, compact!, solve_certified, err_upper_bound, rel_err_bound,
       err_estimate, rel_err_estimate, error_semantics,
       tt_ranks, round_tt!, calibrate!, load_wisdom!, save_wisdom, active_wisdom,
       @pin_format, pullback_matvec, grad_matvec_params, grad_solve,
       ha_create_dense, ha_create_fredholm_1d, ha_create_rbf_nd,
       ha_matvec, ha_adjoint_matvec, ha_solve_certified, ha_get_stats, ha_free

include("types.jl")
include("wisdom.jl")
include("cluster.jl")
include("tt.jl")
include("butterfly.jl")
include("h2.jl")
include("compression.jl")
include("operations.jl")
include("solver.jl")
include("autodiff.jl")
include("capi.jl")
include("diagnostics.jl")
include("docstrings.jl")
include("precompile.jl")

function __init__()
    load_wisdom!()
end

end
