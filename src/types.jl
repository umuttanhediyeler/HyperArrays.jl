const KIND_DENSE    = 0x00
const KIND_LOWRANK  = 0x01
const KIND_COUPLING = 0x02

const LAYOUT_DENSE     = 0x00
const LAYOUT_BLR2      = 0x01
const LAYOUT_HMATRIX   = 0x02
const LAYOUT_H2        = 0x03
const LAYOUT_TT        = 0x04
const LAYOUT_QTT       = 0x05
const LAYOUT_BUTTERFLY = 0x06

const DENSE_BYPASS_THRESHOLD = 256

struct BlockDesc
    row_range::UnitRange{Int}
    col_range::UnitRange{Int}
    row_node::Int32
    col_node::Int32
    data_offset::Int
    data_len::Int
    rank::Int
    kind::UInt8
    local_err::Float64
    block_norm::Float64
end

struct RawBlock{T}
    row_range::UnitRange{Int}
    col_range::UnitRange{Int}
    row_node::Int32
    col_node::Int32
    kind::UInt8
    A1::Matrix{T}
    A2::Union{Nothing, Matrix{T}}
    rank::Int
    local_err::Float64
    block_norm::Float64
end

struct ClusterNode
    range::UnitRange{Int}
    left::Int32
    right::Int32
    parent::Int32
    diam::Float64
    bbox_offset::Int
end

struct ClusterTree
    dim::Int
    nodes::Vector{ClusterNode}
    bbox_min::Vector{Float64}
    bbox_max::Vector{Float64}
    perm::Vector{Int}
    invperm::Vector{Int}
    leaf_nodes::Vector{Int32}
    leaf_ends::Vector{Int}
    depth::Int
end

struct ClusterBasis
    ranks::Vector{Int32}
    leaf_offset::Vector{Int}
    el_offset::Vector{Int}
    er_offset::Vector{Int}
    coeff_offset::Vector{Int}
    total_coeff::Int
    arena_len::Int
    max_rank::Int
    basis_err::Float64
end

struct TTCoreDesc
    mode_size::Int
    r_left::Int
    r_right::Int
    data_offset::Int
    data_len::Int
end

struct TTMeta
    cores::Vector{TTCoreDesc}
    mode_dims::Vector{Int}
    is_qtt::Bool
    sweeps::Int
end

struct BFMatDesc
    rows::Int32
    cols::Int32
    offset::Int
end

struct ButterflyMeta
    L::Int
    l_mid::Int
    row_ranges::Vector{Vector{UnitRange{Int}}}
    col_ranges::Vector{Vector{UnitRange{Int}}}
    row_leaf_ends::Vector{Int}
    col_leaf_ends::Vector{Int}
    v_leaves::Vector{BFMatDesc}
    w_up::Vector{Matrix{BFMatDesc}}
    m_mid::Matrix{BFMatDesc}
    r_down::Vector{Matrix{BFMatDesc}}
    u_leaves::Vector{BFMatDesc}
    max_rank::Int
    n_factors::Int
end

mutable struct DeltaOverlay{T, N}
    diffs::Dict{NTuple{N, Int}, T}
    compacted_sparse::Dict{NTuple{N, Int}, T}
    dirty_limit::Int
    compactions::Int
end

function DeltaOverlay{T, N}(dirty_limit::Int=64) where {T, N}
    return DeltaOverlay{T, N}(Dict{NTuple{N, Int}, T}(), Dict{NTuple{N, Int}, T}(), dirty_limit, 0)
end

DeltaOverlay{T}(dirty_limit::Int=64) where {T} = DeltaOverlay{T, 2}(dirty_limit)

mutable struct HyperWorkspace{T}
    x_perm::Vector{T}
    y_bufs::Vector{Vector{T}}
    tmp_bufs::Vector{Vector{T}}
    x_hat::Vector{T}
    yh_bufs::Vector{Vector{T}}
end

struct ComputeCertificate
    achieved_residual::Float64
    propagated_err_bound::Float64
    rel_err_bound::Float64
    refines_triggered::Int
    delta_compactions::Int
    iterations::Int
    seed::UInt64
    layout_used::Symbol
    passed::Bool
end

mutable struct HyperArray{T, N} <: AbstractArray{T, N}
    dims::NTuple{N, Int}
    arena::Vector{T}
    blocks::Vector{BlockDesc}
    parents::Vector{Int32}
    row_tree::Union{Nothing, ClusterTree}
    col_tree::Union{Nothing, ClusterTree}
    row_basis::Union{Nothing, ClusterBasis}
    col_basis::Union{Nothing, ClusterBasis}
    tt::Union{Nothing, TTMeta}
    bf::Union{Nothing, ButterflyMeta}
    row_leaf_blocks::Vector{Vector{Int}}
    task_blocks::Vector{Vector{Int}}
    delta::DeltaOverlay{T, N}
    tol::Float64
    err_bound::Float64
    frob_norm::Float64
    layout_tag::UInt8
    block_size::Int
    n_row_blocks::Int
    n_col_blocks::Int
    max_rank_stored::Int
    rebuild_fn::Any
    workspace::HyperWorkspace{T}
    ws_lock::ReentrantLock
end

const HyperMatrix{T} = HyperArray{T, 2}

struct LazyHyperExpr{T}
    op::Symbol
    args::Tuple
    dims::Tuple{Int, Int}
    err_bound::Float64
    norm_upper::Float64
end

struct HyperBroadcastStyle <: Broadcast.AbstractArrayStyle{2} end
HyperBroadcastStyle(::Val{2}) = HyperBroadcastStyle()
HyperBroadcastStyle(::Val{N}) where {N} = Broadcast.DefaultArrayStyle{N}()

err_upper_bound(A::HyperArray) = A.err_bound
err_upper_bound(E::LazyHyperExpr) = E.err_bound

rel_err_bound(A::HyperArray) = A.err_bound / max(A.frob_norm, eps(Float64))
rel_err_bound(E::LazyHyperExpr) = E.err_bound / max(E.norm_upper, eps(Float64))

function _make_workspace(::Type{T}, m::Int, n::Int, ntasks::Int, max_r::Int,
                         col_coeff::Int=0, row_coeff::Int=0) where {T}
    nt = max(ntasks, 1)
    mr = max(max_r, 1)
    return HyperWorkspace{T}(
        Vector{T}(undef, n),
        [Vector{T}(undef, m) for _ in 1:nt],
        [Vector{T}(undef, mr) for _ in 1:nt],
        Vector{T}(undef, col_coeff),
        [Vector{T}(undef, row_coeff) for _ in 1:nt]
    )
end
