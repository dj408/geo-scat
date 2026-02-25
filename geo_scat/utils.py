"""
Utilities for geometric scattering using pytorch and 
pytorch-geometric (and torch_sparse) as a base.
"""
import warnings
from typing import (
    Any, Dict, Literal, Optional, Tuple, List
)
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (
    global_add_pool,
    global_max_pool,
)
from torch_geometric.utils import to_torch_coo_tensor
from torch_sparse import SparseTensor, matmul


def raise_if_nonfinite_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
) -> None:
    """
    Raise an exception if a tensor contains NaN or Inf.
    """
    if not torch.isfinite(tensor).all():
        raise Exception(f"Non-finite value detected in {name}.")
        

def ensure_sparse_tensor(
    matrix: torch.Tensor | SparseTensor,
) -> SparseTensor:
    """
    Convert tensors storing sparse matrices into torch_sparse SparseTensor form.
    """
    if isinstance(matrix, SparseTensor):
        return matrix
    if not isinstance(matrix, torch.Tensor):
        raise TypeError(
            f"Expected torch.Tensor or SparseTensor, got type {type(matrix)}."
        )
    if matrix.layout != torch.sparse_coo:
        matrix = matrix.to_sparse()
    matrix = matrix.coalesce()
    row, col = matrix.indices()
    sparse = SparseTensor(
        row=row,
        col=col,
        value=matrix.values(),
        sparse_sizes=matrix.size(),
    )
    return sparse.coalesce()


def subset_second_order_wavelets(
    W2raw: torch.Tensor,
    *,
    feature_type: Literal['scalar', 'vector'],
) -> torch.Tensor:
    """
    Select strictly upper-triangular wavelet pairs for 2nd-order coefficients
    (j' > j). Returns masked coefficients for scalar or vector layouts.
    """
    if feature_type not in ('scalar', 'vector'):
        raise ValueError(f"feature_type must be 'scalar' or 'vector', got {feature_type}.")

    n_prev = int(W2raw.shape[-2])
    n_next = int(W2raw.shape[-1])
    if n_prev < 2:
        raise ValueError(
            "subset_second_order_wavelets requires at least two first-order wavelet channels."
        )

    mask = torch.triu(
        torch.ones(
            n_prev,
            n_next,
            dtype=torch.bool,
            device=W2raw.device,
        ),
        diagonal=1,
    )

    if feature_type == 'scalar':
        if W2raw.ndim != 4:
            raise ValueError(
                "Scalar 2nd-order tensors must have shape (N, C, W_prev, W_next)."
            )
        return W2raw[:, :, mask]

    if W2raw.ndim != 3:
        raise ValueError(
            "Vector 2nd-order tensors must have shape (N*d, W_prev, W_next)."
        )
    return W2raw[:, mask].unsqueeze(1)


def torch_sparse_identity(
    size: int
) -> torch.Tensor:
    """
    Returns a sparse identity matrix of shape (size, size).
    """
    indices = torch.arange(size).unsqueeze(0).repeat(2, 1)
    values = torch.ones(size)
    return torch.sparse_coo_tensor(indices, values, (size, size))


def get_sparse_Dinv_A(
    data: Data,
    device: str = 'cpu',
    filter_warnings: bool = True,
) -> torch.Tensor:
    """
    Computes $D^{-1}A$, where $A$ is the adjacency matrix 
    and $D$ is the degree matrix of a graph.
    """
    if filter_warnings:
        warnings.filterwarnings(
            "ignore",
            message="Sparse CSR tensor support is in beta state.*",
            category=UserWarning,
        )
        
    # Get number of nodes, with fallback options
    if hasattr(data, 'num_nodes') and data.num_nodes is not None:
        num_nodes = data.num_nodes
    elif hasattr(data, 'x') and data.x is not None:
        num_nodes = data.x.shape[0]
    else:
        # Fallback: infer from edge_index
        num_nodes = int(data.edge_index.max()) + 1
    
    # Handle edge weights - ensure same device as edge_index for coalesce
    edge_index_device = data.edge_index.device
    if hasattr(data, 'edge_weight') and data.edge_weight is not None:
        edge_weight = data.edge_weight.to(edge_index_device)
    else:
        edge_weight = torch.ones(data.edge_index.shape[1], device=edge_index_device)
    
    A_sparse = to_torch_coo_tensor(
        data.edge_index, 
        edge_weight,
        (num_nodes, num_nodes)
    ).to(device)
    D = A_sparse.sum(dim=1).to_dense()
    # last I checked, 'torch.sparse.spdiags' doesn't work on cuda 12.4,
    # -> make sure to use function with cpu tensors, then move resulting 
    # sparse tensor to cuda if available
    D = D.squeeze().to('cpu')
    # for nodes with degree 0, prevent division by 0 error
    D_inv = torch.where(D > 0, (1. / D), 0.)
    D_inv = torch.sparse.spdiags(
        diagonals=D_inv, 
        offsets=torch.zeros(1).long().to('cpu'),
        shape=(len(D), len(D))
    ).to(device)

    D_inv_A_sparse = torch.sparse.mm(D_inv, A_sparse)  
    return D_inv_A_sparse


def get_sparse_lrw_diffusion_operator(
    data: Data,
    row_normalize: bool = True,
    device: str = 'cpu',
    filter_warnings: bool = True,
) -> torch.Tensor:
    r"""
    Computes $P$, a lazy random walk diffusion operator 
    on a graph's scalar node features, defined as 
    $P = 0.5 (I - D^{-1}A)$ [row-normalized, for Px 
    operations], where the graph is a Data object or
    the disconnected batch graph of a torch_geometric 
    Batch object.

    Args:
        data: a pytorch-geometric Data container object.
        row_normalize: whether to row-normalize the 
            operator matrix. For message passing using Px 
            (left multiplication by P), row-normalization is 
            needed to average messages from neighbors, into
            node i, in the intuitive message-passing sense.
            NOTE: If P is column-normalized, then in Px, each 
            node i still aggregates from neighbors j, but weights 
            the message from node j based on how connected j is. 
            As a result, the higher the degree of node j, the less 
            weight node j's message carries. This is a weird 
            'reverse-weighted' mix of node values:
                $(Px)_i = \sum_j (A_{ij}/d_j) x_j$.
        device: string device key (e.g., 'cpu', 'cuda', 
            'mps') for placing the output tensor; if
            None, will check for cuda, else assign to cpu.
        filter_warnings: whether to filter warnings from the 
            torch.sparse library.
    Returns:
        Sparse P matrix tensor, of shape 
        (N, N), where N is the number of nodes
        (determined from data.num_nodes, data.x.shape[0], 
        or inferred from edge_index), the total number 
        of nodes across all batched graphs. Note Pparse is 'doubly
        sparse': sparse off of block diagonals,
        and each block is itself a sparse operator
        P_i for each graph x_i.
    """
    sparse_Dinv_A = get_sparse_Dinv_A(
        data=data,
        device=device,
        filter_warnings=filter_warnings
    )
    n = data.num_nodes
    I = torch_sparse_identity(n).to(device)
    
    if not row_normalize:
        P_sparse = 0.5 * (I + sparse_Dinv_A.T)
    else:
        P_sparse = 0.5 * (I + sparse_Dinv_A)
    
    return P_sparse.coalesce()


def materialize_learned_diffusion_ops(
    *,
    data: Data,
    normalized_weights: torch.Tensor,
    alpha: torch.Tensor,
    vector_dim: int,
    device: torch.device,
) -> List[SparseTensor]:
    """
    Convert learned transition probabilities into realized diffusion operators.
    """
    Q_unwt = getattr(data, "Q_unwt", None)
    block_pairs = getattr(data, "Q_block_pairs", None)
    block_edge_ids = getattr(data, "Q_block_edge_ids", None)
    if Q_unwt is None or block_pairs is None or block_edge_ids is None:
        raise ValueError(
            "Data object is missing required attributes ('Q_unwt', 'Q_block_pairs', "
            "'Q_block_edge_ids') for learnable diffusion materialization."
        )
    if isinstance(Q_unwt, SparseTensor):
        Q_unwt = Q_unwt.to_torch_sparse_coo_tensor()
    Q_unwt = Q_unwt.coalesce().to(device)
    block_pairs = block_pairs.to(device)
    block_edge_ids = block_edge_ids.to(device)

    values = Q_unwt.values()
    indices = Q_unwt.indices()
    block_size = int(vector_dim) * int(vector_dim)
    num_blocks = values.numel() // block_size
    reshaped_vals = values.view(num_blocks, block_size)
    diag_mask = block_pairs[0] == block_pairs[1]
    off_diag_mask = ~diag_mask

    weights = normalized_weights.to(device)
    if weights.dim() == 1:
        weights = weights.unsqueeze(-1)
    elif weights.dim() != 2:
        raise ValueError(
            "normalized_weights must be 1D or 2D tensor; "
            f"received shape {normalized_weights.shape}."
        )
    num_views = weights.shape[-1]

    alpha_tensor = alpha.to(device)
    if alpha_tensor.dim() == 0:
        alpha_tensor = alpha_tensor.repeat(num_views)
    elif alpha_tensor.numel() == 1 and num_views > 1:
        alpha_tensor = alpha_tensor.repeat(num_views)
    elif alpha_tensor.numel() != num_views:
        raise ValueError(
            f"alpha (size={alpha_tensor.numel()}) does not match view count ({num_views})."
        )

    ops: List[SparseTensor] = []
    for view_idx in range(num_views):
        weighted_vals = reshaped_vals.clone()
        alpha_val = alpha_tensor[view_idx]
        weights_view = weights[:, view_idx]

        if diag_mask.any():
            weighted_vals[diag_mask] = weighted_vals[diag_mask] * alpha_val
        if off_diag_mask.any():
            off_idx = torch.nonzero(off_diag_mask, as_tuple=False).view(-1)
            edge_ids = block_edge_ids[off_idx].to(torch.long)
            num_edges = int(weights_view.shape[0])

            valid_mask = (edge_ids >= 0) & (edge_ids < num_edges)
            if valid_mask.any():
                edge_ids_valid = edge_ids[valid_mask]
                gathered = weights_view[edge_ids_valid].unsqueeze(-1)
                weighted_vals[off_idx[valid_mask]] = (
                    weighted_vals[off_idx[valid_mask]] * gathered
                )
            if (~valid_mask).any():
                # Zero out off-diagonal blocks that no longer have a corresponding edge
                weighted_vals[off_idx[~valid_mask]] = 0.0

        view_values = weighted_vals.view(-1)
        sparse = ensure_sparse_tensor(
            torch.sparse_coo_tensor(
                indices,
                view_values,
                size=Q_unwt.size(),
            )
        ).to(device)
        ops.append(sparse)
    return ops


def build_learnable_diffusion_ops(
    *,
    learnable_module: nn.Module,
    data: Data,
    edge_index: torch.Tensor,
    edge_features: torch.Tensor,
    vector_dim: int,
    device: torch.device,
    attention_mode: Optional[bool] = None,
) -> List[SparseTensor]:
    """
    Run a learnable diffusion module (single or multi-view) and return operators.
    """
    weights = learnable_module(
        num_nodes=int(data.num_nodes),
        edge_features=edge_features,
        edge_index=edge_index,
        device=device,
        attention_mode=attention_mode,
    )
    alpha = learnable_module.current_alpha(device=device)
    return materialize_learned_diffusion_ops(
        data=data,
        normalized_weights=weights,
        alpha=alpha,
        vector_dim=vector_dim,
        device=device,
    )


def batch_filter(
    x: Batch,
    P_sparse: torch.Tensor | SparseTensor,
    scales_type: Literal['dyadic', 'custom'] = 'dyadic',
    diffusion_scales: Optional[torch.Tensor] = None,
    J: int = 4,
    include_lowpass: bool = True,
    filter_stack_dim: int = -1,
    rescale_filtrations: bool = False,
    check_nonfinite: bool = False,
    # rescale_method: Literal['standardize', 'minmax'] = 'standardize',
    # vector_dim: Optional[int] = None
) -> torch.Tensor:
    r"""
    Computes diffusion wavelet filtrations on a (disconnected)
    graph, using recursive sparse matrix multiplication of a
    diffusion operator matrix P. This method skips computing
    increasingly dense powers of P, which get denser with as
    the power increases, by these steps:

    1. Compute $y_t = P^t x$ recursively via $y_t = P y_{t-1}$,
       (only using P, and not its powers, which grow denser).
    2. Subtract $y_{2^{j-1}} - y_{2^{j}}$ [dyadic scales].
        The result is $W_j x = (P^{2^{j-1}} - P^{2^j}) x$.
        (Thus, we never form the matrices P^t, t > 1, which get
        denser with as the power increases.)

    Note that if 'diffusion_scales' is not None, using its custom
    scales will override the 'scales_type' parameter.

    Args:
        x: stacked node-by-channel (N, c) data matrix for a
            disconnected  batch graph of a pytorch geometric
            Batch object.
        P_sparse: sparse diffusion operator matrix
            for disconnected batch graph of a pytorch
            geometric Batch object (should be row-normalized
            for multiplication with x on the right).
        scales_type: 'dyadic' or 'custom' or None for fixed P^1.
        diffusion_scales: tensor of shape (n_scale_split_ts)
            or (n_channels, n_scale_split_ts) for calculating custom
            wavelet scales, containing the indices of ts 0...max($t$).
            Scales are constructed uniquely for each channel of x from
            $t$s with adjacent indices in rows of this tensor. If None,
            this function defaults to dyadic scales.
        J: max wavelet filter order, for dyadic scales. For example,
            $J = 4$ will give $T = 2^4 = 16$ max diffusion step.
        include_lowpass: whether to include the
            'lowpass' filtration, $P^{2^J} x$.
        filter_stack_dim: new dimension in which to
           stack Wjx (filtration) tensors.
        rescale_filtrations: whether to rescale the filtrations tensor.
            Note that wavelet versus low-pass filtrations can have
            very different scales, so it can be useful to rescale. Note
            that this uses per-batch statistics, not global statistics,
            or learnable as with nn.BatchNorm[n]d modules.
        check_nonfinite: if True, raise on NaN/Inf in inputs or intermediate steps.
        rescale_method: [DEPRECATED]'standardize' (mean 0 std 1) or 'minmax' (onto
            interval [-1,1]).
        vector_dim: [DEPRECATED] if provided and the input corresponds to flattened
            vector features (shape (N*d, ...)), rescaling is applied
            independently for each coordinate dimension so that each
            component (e.g. x, y, z) keeps its own statistics.
    Returns:
        Dense tensor of shape (batch_total_nodes, n_channels,
        n_filtrations) = 'Ncj'.
    """
    # Ensure x is a 2D tensor and has same dtype as the diffusion operator
    if x.ndim == 1:
        x = x.unsqueeze(1)
    P_sparse = ensure_sparse_tensor(P_sparse)
    P_sparse = P_sparse.to(device=x.device)
    if P_sparse.dtype() != x.dtype:
        P_sparse = P_sparse.to(dtype=x.dtype)
    x = x.to(P_sparse.dtype())
    if check_nonfinite:
        if isinstance(P_sparse, SparseTensor):
            raise_if_nonfinite_tensor(
                P_sparse.storage.value(),
                name="batch_scatter: P_sparse values",
            )
        raise_if_nonfinite_tensor(x, name="batch_scatter: x")

    if (
        diffusion_scales is not None
        and diffusion_scales != "dyadic"
        and not isinstance(diffusion_scales, torch.Tensor)
    ):
        diffusion_scales = torch.as_tensor(
            diffusion_scales,
            dtype=torch.long,
            device=x.device,
        )

    # --- Helper function for shared powers ---
    def _get_Wjxs_from_shared_powers(
        x: torch.Tensor,
        P_sparse: torch.Tensor,
        powers_to_save: torch.Tensor,
        range_upper_lim: int,
        device: str
    ) -> torch.Tensor:
        Ptxs = [x.to(device)]
        Ptx = x.to(device)

        # calc P^t x for t \in 1...T, saving only needed P^txs
        # print('P_sparse.shape', P_sparse.shape)
        # print('Ptx.shape', Ptx.shape)
        for j in range(1, powers_to_save[-1] + 1):
            try:
                Ptx = matmul(P_sparse, Ptx)
                if check_nonfinite:
                    raise_if_nonfinite_tensor(
                        Ptx,
                        name=f"batch_scatter: P^t x (t={j})",
                    )
                if j in powers_to_save:
                    # print(f"j={j}")
                    # it's possible the same power is in a
                    # custom 'diffusion_scales' more than once
                    if diffusion_scales is not None:
                        j_ct = (powers_to_save == j).sum().item()
                        for _ in range(j_ct):
                            Ptxs.append(Ptx.to(device))
                    else:
                        Ptxs.append(Ptx.to(device))
            except Exception as e:
                print(f"Error in _get_Wjxs_from_shared_powers (j={j}): {e}")
                raise e

        # print('len(Ptxs):', len(Ptxs))
        Wjxs = [Ptxs[j - 1] - Ptxs[j] for j in range(1, range_upper_lim)] # J + 2)]
        if include_lowpass:
            Wjxs.append(Ptxs[-1])
        Wjxs = torch.stack(Wjxs, dim=filter_stack_dim).to(device)
        return Wjxs

    # --- Main function body ---
    device = x.device

    # First option: custom unique scales for each channel
    # print('get_Batch_Wjxs: diffusion_scales:', diffusion_scales)
    if (diffusion_scales is not None) \
    and (diffusion_scales != 'dyadic') \
    and (diffusion_scales.dim() == 2):
        Ptxs = [x.to(device)]
        Ptx = x.to(device)

        # calc P^t x for t \in 1...T, saving all powers of t
        custom_scales_max_t = int(2 ** J) # e.g. J = 5 -> 32
        for j in range(1, custom_scales_max_t + 1):
            Ptx = matmul(P_sparse, Ptx)
            Ptxs.append(Ptx.to_dense().to(device))

        # Compute filtrations ('Wjxs')
        # Note that filter (P^u - P^v)x = (P^u x) - (P^v x)
        # here indexes for (P^u x) and (P^v x) within 'Ptxs' for each
        # channel are adjacent entries in each channel's 't_is'
        Wjxs = torch.stack([
            torch.stack([
                # as of Nov 2024, bracket slicing doesn't work with sparse tensors
                # patch: entries of 'Ptxs' made dense above, when added to Ptxs
                Ptxs[t_is[t_i - 1]][:, c_i] - Ptxs[t_is[t_i]][:, c_i] \
                for t_i in range(1, len(t_is))
            ], dim=-1) \
            for c_i, t_is in enumerate(diffusion_scales)
        ], dim=1).to(device)

        # lowpass = P^T x, for all channels
        if include_lowpass:
            # print('Ptxs[-1].shape:', Ptxs[-1].shape)
            Wjxs = torch.concatenate(
                (Wjxs, Ptxs[-1].unsqueeze(dim=-1).to(device)),
                dim=-1
            )
        # Wjxs shape (N, n_channels, n_filters)
        # print('Wjxs.shape:', Wjxs.shape)

    # Second option: one set of custom scales shared by all channels
    # (custom is priority if passed)
    elif (diffusion_scales is not None) \
    and (diffusion_scales != 'dyadic') \
    and (diffusion_scales.dim() == 1):
        powers_to_save = diffusion_scales
        range_upper_lim = diffusion_scales.shape[0]
        # print('shared_powers_to_save:', shared_powers_to_save)
        # print('range_upper_lim:', range_upper_lim)
        Wjxs = _get_Wjxs_from_shared_powers(
            x=x,
            P_sparse=P_sparse,
            powers_to_save=powers_to_save,
            range_upper_lim=range_upper_lim,
            device=device
        )

    # Third option: dyadic scales shared by all channels
    elif (scales_type == 'dyadic'):
        powers_to_save = 2 ** torch.arange(J + 1)
        range_upper_lim = J + 2
        Wjxs = _get_Wjxs_from_shared_powers(
            x=x,
            P_sparse=P_sparse,
            powers_to_save=powers_to_save,
            range_upper_lim=range_upper_lim,
            device=device
        )

    # Fourth option: fixed P^1
    elif (diffusion_scales is None) and (scales_type is None):
        Ptx = x.to(device)
        Ptx = matmul(P_sparse, Ptx)
        Wjxs = Ptx.unsqueeze(dim=-1).to(device)
    else:
        raise NotImplementedError(
            f"No method implemented for scales_type={scales_type}"
        )

    # -----------------------------------------------------
    # Vector features: rescale per coordinate + filter
    #   Wjxs shape (N*d, C, F) -> (N, d, C, F)
    #   Reduce dims = (0, 2)  (nodes, channels)
    # Scalars (or unknown d): reduce dims = (0, 1)
    # -----------------------------------------------------
    if rescale_filtrations:
        raise NotImplementedError(
            "Rescaling filtrations within 'get_Batch_Wjxs' has been deprecated."
        )

    return Wjxs


def multiorder_scatter(
    x: torch.Tensor,
    diffusion_op: torch.Tensor,
    diffusion_kwargs: Dict[str, Any],
    num_scattering_layers: int = 1,
    is_vector_feature: bool = False,
    include_zero_order: bool = True,
    take_modulus: bool = False,
) -> torch.Tensor:
    """
    Apply 0th-, 1st-, and optional 2nd-order scattering to vector or scalar signals,
    using batch_filter.

    Args:
        x: input features; shape (N, d) for vector features or (N, C) for scalar channels.
        diffusion_op: diffusion operator (Nd, Nd) for vector features or (N, N) for scalar.
        diffusion_kwargs: kwargs forwarded to batch_filter (e.g., scales_type, J).
        num_scattering_layers: number of scattering layers to apply (1 or 2).
        is_vector_feature: True for vector inputs, False for scalar inputs.
        include_zero_order: if True, prepend the raw input as 0th-order coefficients.
        take_modulus: if True, take the modulus of the 1st- and 2nd-order scattering coefficients.
    Returns:
        Tensor of shape (N, d, W_total) for vector inputs or (N, C, W_total) for scalars.
    """
    if x.dim() == 1:
        x = x.unsqueeze(1)
    if is_vector_feature:
        N, d = x.shape
        flat = x.reshape(N * d, 1)
        feature_type = "vector"
    else:
        N = x.shape[0]
        flat = x
        feature_type = "scalar"

    # Allow only batch_scatter kwargs that are supported; drop extras like 'scattering_k'
    _batch_scatter_allowed = {
        "scales_type",
        "diffusion_scales",
        "J",
        "include_lowpass",
        "filter_stack_dim",
        "rescale_filtrations",
        "check_nonfinite",
    }
    scatter_kwargs = {
        key: val for key, val in diffusion_kwargs.items() if key in _batch_scatter_allowed
    }

    # First-order scattering
    diffusion_sparse = ensure_sparse_tensor(diffusion_op).to(device=x.device)
    W1 = batch_filter(
        x=flat,
        P_sparse=diffusion_sparse,
        **scatter_kwargs,
    )
    if take_modulus:
        W1 = torch.abs(W1)

    # Concatenate 0th-order coefficients if requested
    if include_zero_order:
        coeffs = [flat.unsqueeze(-1), W1]
    else:
        coeffs = [W1]

    # Second-order scattering
    if num_scattering_layers > 1:
        nW = int(W1.shape[-1])
        if nW > 1:
            if is_vector_feature:
                x_second = W1.squeeze(1)  # (N*d, W1)
                W2raw = batch_filter(
                    x=x_second,
                    P_sparse=diffusion_sparse,
                    **scatter_kwargs,
                )  # (N*d, W1, W1)
                Nd = x_second.shape[0]
                W2raw = W2raw.view(Nd, nW, -1)  # (N*d, W1, W1)
            else:
                C = int(W1.shape[1])
                x_second = W1.reshape(N, C * nW)  # (N, C*W1)
                W2raw = batch_filter(
                    x=x_second,
                    P_sparse=diffusion_sparse,
                    **scatter_kwargs,
                )  # (N, C*W1, W1)
                W2raw = W2raw.view(N, C, nW, -1)  # (N, C, W1, W1)
            W2 = subset_second_order_wavelets(
                W2raw,
                feature_type=feature_type,
            )
            if take_modulus:
                W2 = torch.abs(W2)
            coeffs.append(W2)

    W_tot = torch.cat(coeffs, dim=-1)
    if is_vector_feature:
        return W_tot.view(N, d, -1)  # (N, d, W_total)
    return W_tot  # (N, C, W_total)


# ------------------------------------------------------------
# Node feature pooling helper
# ------------------------------------------------------------
def node_feature_pool(
    node_feat: torch.Tensor,
    batch: torch.Tensor,
    stats: Tuple[str, ...],
) -> torch.Tensor:
    """
    Efficiently compute and concatenate requested pooling statistics.

    Supported statistics:
        1  'sum'  - per-graph sum
        2  'mean' - per-graph mean (computed via sum / count)
        3  'max'  - per-graph max (falls back to torch_geometric impl.)
        4  'var'  - per-graph *population* variance  E[x^2] - (E[x])^2

    Only the minimum number of scatter passes are performed: one for
    the sum (always needed for mean / var), one for node counts, and
    optionally one for the element-wise sum of squares when variance
    is requested.
    """

    need_sum = any(s in stats for s in ("sum", "mean", "var"))
    need_mean_or_var = any(s in stats for s in ("mean", "var"))

    pieces: List[torch.Tensor] = []

    # Sum pooling ---------------------------------------------------
    if need_sum:
        sum_pool = global_add_pool(node_feat, batch)  # (B,F)
    if "sum" in stats:
        pieces.append(sum_pool)

    # Node counts ----------------------------------------------------
    if need_mean_or_var:
        ones = node_feat.new_ones((node_feat.size(0), 1))
        n_nodes = global_add_pool(ones, batch)  # (B,1)

    # Mean pooling ---------------------------------------------------
    if "mean" in stats:
        mean_pool = sum_pool / n_nodes.clamp_min(1.0)
        pieces.append(mean_pool)

    # Variance pooling ----------------------------------------------
    if "var" in stats:
        sum_sq = global_add_pool(node_feat ** 2, batch)  # (B,F)
        mean_pool = sum_pool / n_nodes.clamp_min(1.0)
        var_pool = sum_sq / n_nodes.clamp_min(1.0) - mean_pool ** 2
        pieces.append(var_pool)

    # Max pooling (no cheap alternative) ----------------------------
    if "max" in stats:
        pieces.append(global_max_pool(node_feat, batch))

    if not pieces:
        raise ValueError(
            "`pool_stats` must contain at least one supported statistic."
        )

    return torch.cat(pieces, dim=-1)


def minmax_scale_tensor(
    v: torch.Tensor,
    min_v: Optional[torch.Tensor | float] = None, 
    max_v: Optional[torch.Tensor | float] = None,
    above_zero_floor: Optional[float] = None, 
    div_0_thresh: float = 1e-10,
    verbosity: int = 0
) -> Optional[torch.Tensor]:
    """
    Min-max scales a tensor onto the interval
    [0, 1] or [above_zero_floor, 1].
    
    Allows min and max values to be passed
    as optional arguments, e.g. in case they
    come from a sorted array (and are simply at
    indices 0 and -1).

    Args:
        v: tensor.
        min_v: optional minimum value in v, if already
            known upstream, to save computation.
        max_v: optional maximum value in v, if already
            known upstream, to save computation.
        above_zero_floor: optional value > 0,
            to map v onto interval [above_zero_floor, 1]
            instead of [0, 1], e.g. if log is going
            to be taken of output.
        div_0_thresh: if the range between max and min
            values is less than this positive threshold,
            we assume they are the same, and v cannot be 
            rescaled (because there's no variance in its
            elements).
        verbosity: integer value controlling the volume
            of print output as this function runs.
    Returns:
        Tensor of rescaled values from v; or None.
    """
    if v is None:
        return None
    else:
        try:
            if min_v is None:
                min_v = torch.min(v)
            if max_v is None:
                max_v = torch.max(v)
                
            if above_zero_floor is not None:
                if isinstance(above_zero_floor, str): 
                    # above_zero_floor is an error string: an algorithm used
                    # to compute a floor likely found an edge case,
                    # such as no variance in v
                    if above_zero_floor == 'error':
                        return None
                    else:
                        raise Exception(
                            f"Unrecognized error key for 'above_zero_floor'."
                        )
                elif above_zero_floor <= 0:
                    raise Exception(f"above_zero_floor = {above_zero_floor:.4f} <= 0")
                
                # adjust min_v such that the new floor will be above zero
                min_v -= above_zero_floor

            # calc the range
            vals_range = (max_v - min_v)

            # make sure the range is > 0
            if torch.abs(vals_range) < div_0_thresh:
                return None
            # if the range is > 0, min-max scale onto [above_zero_floor, 1] interval
            else:
                return (v - min_v) / vals_range
        except Exception as e:
            print(f'Error: {e}')
            print(f"\tv = {v}, min_v = {min_v}, max_v = {max_v}")
            return None


def norm_tensor_to_prob_mass(
    v: Optional[torch.Tensor],
    min_v: Optional[torch.Tensor | float] = None, 
    max_v: Optional[torch.Tensor | float] = None,
    above_zero_floor: Optional[float] = None,
    verbosity: int = 0
) -> Optional[torch.Tensor]:
    r"""
    Uses 'minmax_scale_tensor' to obtain v', then 
    divides v' by the sum of all elements (i.e. 
    $\ell^1$-normalization) to obtain a probability 
    vector (a vector on [0, 1] where the sum of all
    elements is 1.0).
    
    Args:
        v: tensor or None, if there's an error upstream.
        min_v: optional minimum value in v, if already
            known upstream, to save computation.
        max_v: optional maximum value in v, if already
            known upstream, to save computation.
        above_zero_floor: optional value > 0,
            to map v onto interval [above_zero_floor, 1]
            instead of [0, 1], e.g. if log is going
            to be taken of output.
        verbosity: integer value controlling the volume
            of print output as this function runs.
    Returns:
        1-d tensor of v transformed into a probability 
        vector; or None.
    """
    if v is None:
        return None
    else:
        try:
            # first map all values onto [0, 1]
            v = minmax_scale_tensor(v, min_v, max_v, above_zero_floor)
            if v is not None:
                # lastly, rescale all values so their sum = 1
                sum_v = v.sum()
                return v / sum_v
            else:
                if verbosity > 1:
                    print("[norm_tensor_to_prob_mass] Warning: minmax_scale_tensor returned None "
                        f"(likely zero variance). Returning None for this channel."
                    )
                return None
        except:
            print('Error in `norm_tensor_to_prob_mass`.')
            print(f"\tv = {v}")
            return None


def get_mid_btw_min_and_2nd_low_vector_vals(
    v: torch.Tensor,
    no_var_thresh: float = 1e-10,
) -> Optional[float] | str:
    r"""
    Computes the linear midpoint between the 
    minimum and second-lowest values in tensor.

    Args:
        v: tensor.
        no_var_thresh: if the difference between
        the max and min values in v is less than 
        this positive threshold, then all values
        in v appear to be equal, and no 2nd lowest
        value can be found; None will be returned
        instead.
    Returns:
        The float value of $\frac{1}{2}(min(v) +
        \text{2nd-lowest}(v))$, None, or string
        holding error key.
    """
    if v is not None:
        i_2nd_low = None
        try:
            if v.ndim > 1:
                v = v.ravel()
            v = v.sort().values
            min_v = v[0]
            max_v = v[-1]
            # if the min and max values in v are the same, 
            # return None
            if (max_v - min_v) < no_var_thresh:
                return 'error'
            else:
                # there could be ties for lowest value: get
                # first index of second-lowest value in v
                i_2nd_low = torch.argwhere(v > min_v)[0][0]
                return (min_v + v[i_2nd_low]) / 2.
        except Exception as e:
            print(f'Error: {e}')
            # print('Error in `get_mid_btw_min_and_2nd_low_vector_vals`.')
            print(f"\tv = {v}; i_2nd_low = {i_2nd_low}")
            return None
    else:
        return None


def generate_random_integer_tensor(
    n: int,
    min_val: int = 0,
    max_val: int = 100,
    replace: bool = False,
    random_generator: Optional[torch.Generator] = None,
    seed: Optional[int] = None
) -> torch.Tensor:
    """
    Generates a tensor of random integers using torch only.

    Args:
        n: number of integers to generate.
        min_val: minimum integer value (inclusive).
        max_val: maximum integer value (inclusive).
        replace: whether to sample with replacement.
        random_generator: optional torch.Generator to control randomness.
        seed: optional integer seed to initialize an internal generator.
    Returns:
        Tensor of random integers of length n.
    """
    # Validate request against range size (preserve prior behavior)
    if n > (max_val - min_val + 1):
        raise ValueError(
            f"Cannot sample {n} unique integers from the range {min_val} to {max_val}."
        )

    # Prepare a torch.Generator with seeding behavior
    gen: Optional[torch.Generator] = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(int(seed))
    elif isinstance(random_generator, torch.Generator):
        gen = random_generator
    elif random_generator is not None:
        raise TypeError("random_generator must be a torch.Generator or None.")

    candidates = torch.arange(min_val, max_val + 1, dtype=torch.long)
    num_candidates = candidates.numel()

    if replace:
        # Sample indices with replacement, then map to candidate values
        idx = torch.randint(low=0, high=num_candidates, size=(n,), generator=gen)
        return candidates[idx].to(torch.long)
    else:
        # Sample without replacement via permutation
        perm = torch.randperm(num_candidates, generator=gen)
        return candidates[perm[:n]].to(torch.long)