@inline function _default_leaf_size(dim::Int)
    w = ACTIVE_WISDOM[]
    return dim <= 1 ? w.leaf_1d : (dim == 2 ? w.leaf_2d : w.leaf_3d)
end
@inline _default_eta(dim::Int) = dim <= 1 ? 1.0 : (dim == 2 ? 1.4 : 1.6)

function _partition_median!(perm::Vector{Int}, coords::Matrix{Float64}, dim::Int,
                            lo::Int, hi::Int, target::Int)
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        va = coords[dim, perm[lo]]
        vb = coords[dim, perm[mid]]
        vc = coords[dim, perm[hi]]
        pivot = (va <= vb) ? ((vb <= vc) ? vb : (va <= vc ? vc : va)) :
                             ((va <= vc) ? va : (vb <= vc ? vc : vb))
        lt = lo
        gt = hi
        i = lo
        while i <= gt
            v = coords[dim, perm[i]]
            if v < pivot
                perm[lt], perm[i] = perm[i], perm[lt]
                lt += 1
                i += 1
            elseif v > pivot
                perm[i], perm[gt] = perm[gt], perm[i]
                gt -= 1
            else
                i += 1
            end
        end
        if target < lt
            hi = lt - 1
        elseif target > gt
            lo = gt + 1
        else
            return
        end
    end
end

function _build_implicit_1d_tree(n::Int, leaf_size::Int)
    nodes = ClusterNode[]
    bbox_min = Float64[]
    bbox_max = Float64[]
    leaf_nodes = Int32[]
    leaf_ends = Int[]
    max_depth = Ref(0)

    function rec(rng::UnitRange{Int}, parent::Int32, depth::Int)::Int32
        depth > max_depth[] && (max_depth[] = depth)
        my_idx = Int32(length(nodes) + 1)
        b_off = length(bbox_min) + 1
        push!(bbox_min, Float64(first(rng)))
        push!(bbox_max, Float64(last(rng)))
        diam = Float64(length(rng) - 1)
        push!(nodes, ClusterNode(rng, Int32(0), Int32(0), parent, diam, b_off))

        if length(rng) <= leaf_size
            push!(leaf_nodes, my_idx)
            push!(leaf_ends, last(rng))
            return my_idx
        end

        mid = first(rng) + (length(rng) ÷ 2) - 1
        l_idx = rec(first(rng):mid, my_idx, depth + 1)
        r_idx = rec((mid + 1):last(rng), my_idx, depth + 1)
        nodes[my_idx] = ClusterNode(rng, l_idx, r_idx, parent, diam, b_off)
        return my_idx
    end

    rec(1:n, Int32(0), 0)
    return ClusterTree(1, nodes, bbox_min, bbox_max, Int[], Int[], leaf_nodes, leaf_ends, max_depth[])
end

function _build_cluster_tree(coords::Matrix{Float64}, leaf_size::Int)
    d, n = size(coords)
    perm = collect(1:n)
    nodes = ClusterNode[]
    bbox_min = Float64[]
    bbox_max = Float64[]
    leaf_nodes = Int32[]
    leaf_ends = Int[]
    max_depth = Ref(0)

    function rec(rng::UnitRange{Int}, parent::Int32, depth::Int)::Int32
        depth > max_depth[] && (max_depth[] = depth)
        my_idx = Int32(length(nodes) + 1)
        b_off = length(bbox_min) + 1
        resize!(bbox_min, b_off + d - 1)
        resize!(bbox_max, b_off + d - 1)

        p0 = perm[first(rng)]
        @inbounds for k in 1:d
            v = coords[k, p0]
            bbox_min[b_off + k - 1] = v
            bbox_max[b_off + k - 1] = v
        end
        @inbounds for idx in (first(rng) + 1):last(rng)
            p = perm[idx]
            for k in 1:d
                v = coords[k, p]
                v < bbox_min[b_off + k - 1] && (bbox_min[b_off + k - 1] = v)
                v > bbox_max[b_off + k - 1] && (bbox_max[b_off + k - 1] = v)
            end
        end

        diam_sq = 0.0
        split_dim = 1
        best_span = -1.0
        @inbounds for k in 1:d
            span = bbox_max[b_off + k - 1] - bbox_min[b_off + k - 1]
            diam_sq += span * span
            if span > best_span
                best_span = span
                split_dim = k
            end
        end
        diam = sqrt(diam_sq)

        push!(nodes, ClusterNode(rng, Int32(0), Int32(0), parent, diam, b_off))

        if length(rng) <= leaf_size || best_span == 0.0
            push!(leaf_nodes, my_idx)
            push!(leaf_ends, last(rng))
            return my_idx
        end

        mid_local = length(rng) ÷ 2
        mid = first(rng) + mid_local - 1
        _partition_median!(perm, coords, split_dim, first(rng), last(rng), mid)

        l_idx = rec(first(rng):mid, my_idx, depth + 1)
        r_idx = rec((mid + 1):last(rng), my_idx, depth + 1)
        nodes[my_idx] = ClusterNode(rng, l_idx, r_idx, parent, diam, b_off)
        return my_idx
    end

    rec(1:n, Int32(0), 0)
    invp = Vector{Int}(undef, n)
    @inbounds for (pi, orig) in enumerate(perm)
        invp[orig] = pi
    end
    return ClusterTree(d, nodes, bbox_min, bbox_max, perm, invp, leaf_nodes, leaf_ends, max_depth[])
end

@inline function _cluster_dist(rt::ClusterTree, nt::ClusterNode, ct::ClusterTree, ns::ClusterNode)
    d = rt.dim
    ot = nt.bbox_offset
    os = ns.bbox_offset
    dist_sq = 0.0
    @inbounds for k in 0:(d - 1)
        gap = max(0.0, rt.bbox_min[ot + k] - ct.bbox_max[os + k], ct.bbox_min[os + k] - rt.bbox_max[ot + k])
        dist_sq += gap * gap
    end
    return sqrt(dist_sq)
end

function _collect_h_pairs!(pairs::Vector{Tuple{Int32, Int32, Bool}}, t_idx::Int32, s_idx::Int32,
                           rt::ClusterTree, ct::ClusterTree, eta::Float64)
    nt = rt.nodes[t_idx]
    ns = ct.nodes[s_idx]

    if !(rt === ct && t_idx == s_idx)
        dist = _cluster_dist(rt, nt, ct, ns)
        if dist > 0.0 && max(nt.diam, ns.diam) <= eta * dist
            push!(pairs, (t_idx, s_idx, true))
            return
        end
    end

    t_leaf = (nt.left == 0)
    s_leaf = (ns.left == 0)
    if t_leaf && s_leaf
        push!(pairs, (t_idx, s_idx, false))
    elseif t_leaf
        _collect_h_pairs!(pairs, t_idx, ns.left, rt, ct, eta)
        _collect_h_pairs!(pairs, t_idx, ns.right, rt, ct, eta)
    elseif s_leaf
        _collect_h_pairs!(pairs, nt.left, s_idx, rt, ct, eta)
        _collect_h_pairs!(pairs, nt.right, s_idx, rt, ct, eta)
    else
        _collect_h_pairs!(pairs, nt.left, ns.left, rt, ct, eta)
        _collect_h_pairs!(pairs, nt.left, ns.right, rt, ct, eta)
        _collect_h_pairs!(pairs, nt.right, ns.left, rt, ct, eta)
        _collect_h_pairs!(pairs, nt.right, ns.right, rt, ct, eta)
    end
end
