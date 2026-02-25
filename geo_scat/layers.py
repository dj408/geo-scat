"""
Core geometric scattering layer modules.
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_logsumexp, scatter_sum
from torch_sparse import SparseTensor
# from torch.func import functional_call, stack_module_state, vmap

from .utils import (
    multiorder_scatter,
)

__all__ = [
    "MLP",
    "MultiViewScatter",
    "LearnableMahalanobisTopK",
    "ScatterMLP",
    "VectorBatchNorm"
]

_ACTIVATION_LOOKUP: dict[str, type[nn.Module]] = {
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
    "prelu": nn.PReLU,
    "relu": nn.ReLU,
    "relu6": nn.ReLU6,
    "selu": nn.SELU,
    "sigmoid": nn.Sigmoid,
    "silu": nn.SiLU,
    "softplus": nn.Softplus,
    "softsign": nn.Softsign,
    "swish": nn.SiLU,
    "tanh": nn.Tanh,
}


def resolve_activation(
    activation: type[nn.Module] | str,
) -> type[nn.Module]:
    """
    Map a string name to a torch activation module type.
    """
    if isinstance(activation, str):
        key = activation.strip().lower()
        resolved = _ACTIVATION_LOOKUP.get(key)
        if resolved is None:
            supported = ", ".join(sorted(_ACTIVATION_LOOKUP))
            raise ValueError(
                f"Unknown activation '{activation}'. Supported: {supported}."
            )
        return resolved
    return activation


class MLP(nn.Module):
    """
    Configurable MLP. Supports one or more hidden layers with optional BatchNorm,
    customizable activation, and optional residual connections. Auto-initializes
    hidden layers with Kaiming uniform when using ReLU-like activations, and the
    final projection with Xavier uniform.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int | list[int] | tuple[int, ...] = [128, 128],
        embedding_dim: int = 128,
        activation: type[nn.Module] | str = nn.ReLU,
        use_batch_norm: bool = True,
        dropout_p: float | None = None,
        residual_style: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(hidden_dim, (list, tuple)):
            hidden_dims = [int(h) for h in hidden_dim]
        else:
            hidden_dims = [int(hidden_dim)]

        self.residual_style = bool(residual_style)
        self.use_batch_norm = bool(use_batch_norm)
        self.dropout_p = float(dropout_p) if dropout_p is not None else None
        self.activation = resolve_activation(activation)

        if self.residual_style:
            self._validate_residual_dims(hidden_dims)
            first_dim = hidden_dims[0]
            self.input_proj = nn.Linear(in_dim, first_dim)
            self.blocks = nn.ModuleList([self._make_block(first_dim) for _ in hidden_dims])
            self.output_proj = nn.Linear(first_dim, embedding_dim)
            linear_layers = self._gather_residual_linears()
        else:
            self.net, linear_layers = self._build_standard_net(
                in_dim=in_dim,
                hidden_dims=hidden_dims,
                embedding_dim=embedding_dim,
            )

        self._init_linear_layers(linear_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.residual_style:
            return self.net(x)

        x = self.input_proj(x)
        for block in self.blocks:
            x = x + block(x)
        return self.output_proj(x)

    def _make_block(self, dim: int) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Linear(dim, dim),
        ]
        if self.use_batch_norm:
            layers.append(nn.BatchNorm1d(dim))
        layers.append(self.activation())
        if self.dropout_p is not None and self.dropout_p > 0.0:
            layers.append(nn.Dropout(p=self.dropout_p))
        return nn.Sequential(*layers)

    def _build_standard_net(
        self,
        *,
        in_dim: int,
        hidden_dims: list[int],
        embedding_dim: int,
    ) -> tuple[nn.Sequential, list[nn.Linear]]:
        layers: list[nn.Module] = []
        linear_layers: list[nn.Linear] = []
        last_dim = in_dim
        for hid in hidden_dims:
            lin = nn.Linear(last_dim, hid)
            layers.append(lin)
            linear_layers.append(lin)
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(hid))
            layers.append(self.activation())
            if self.dropout_p is not None and self.dropout_p > 0.0:
                layers.append(nn.Dropout(p=self.dropout_p))
            last_dim = hid
        out_lin = nn.Linear(last_dim, embedding_dim)
        layers.append(out_lin)
        linear_layers.append(out_lin)
        return nn.Sequential(*layers), linear_layers

    def _gather_residual_linears(self) -> list[nn.Linear]:
        linear_layers: list[nn.Linear] = [self.input_proj]
        for block in self.blocks:
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    linear_layers.append(module)
        linear_layers.append(self.output_proj)
        return linear_layers

    def _init_linear_layers(self, linear_layers: list[nn.Linear]) -> None:
        """
        Initialize hidden layers with Kaiming uniform when using ReLU-like
        activations, and the final projection with Xavier uniform.
        """
        nonlin = 'relu'
        if self.activation in (nn.LeakyReLU,):
            nonlin = 'leaky_relu'
        elif self.activation not in (nn.ReLU, nn.LeakyReLU, nn.ReLU6):
            nonlin = 'linear'

        total = len(linear_layers)
        for idx, layer in enumerate(linear_layers):
            is_final = idx == total - 1
            if is_final or nonlin == 'linear':
                nn.init.xavier_uniform_(layer.weight)
            else:
                nn.init.kaiming_uniform_(layer.weight, mode='fan_in', nonlinearity=nonlin)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    @staticmethod
    def _validate_residual_dims(hidden_dims: list[int]) -> None:
        if not hidden_dims:
            raise ValueError("Residual projection requires at least one hidden dimension.")
        first_dim = hidden_dims[0]
        if any(h != first_dim for h in hidden_dims):
            raise ValueError("All hidden dimensions must match when residual_style is True.")


class MultiViewScatter(nn.Module):
    """
    Apply scattering per diffusion view and combine outputs.

    combine_mode:
        - 'concat': concatenate along the wavelet dimension (default for multi-view)
        - 'sum': sum across views
        - 'mean': average across views
    """

    def __init__(self, combine_mode: Literal["concat", "sum", "mean"] = "concat") -> None:
        super().__init__()
        self.combine_mode = combine_mode

    def forward(
        self,
        x: torch.Tensor,
        diffusions: SparseTensor | torch.Tensor | Sequence[SparseTensor | torch.Tensor],
        *,
        diffusion_kwargs: Dict[str, Any],
        num_scattering_layers: int,
    ) -> torch.Tensor:
        if isinstance(diffusions, (SparseTensor, torch.Tensor)):
            diffusions = [diffusions]
        if len(diffusions) == 0:
            raise ValueError("MultiViewScatter received an empty diffusion list.")

        # Scatter per view
        coeffs_list = [
            multiorder_scatter(
                x=x,
                diffusion_op=op,
                diffusion_kwargs=diffusion_kwargs,
                num_scattering_layers=num_scattering_layers,
                is_vector_feature=True,
            )
            for op in diffusions
        ]

        if len(coeffs_list) == 1:
            return coeffs_list[0]
        if self.combine_mode == "concat":
            return torch.cat(coeffs_list, dim=-1)
        if self.combine_mode == "sum":
            return torch.stack(coeffs_list, dim=0).sum(dim=0)
        if self.combine_mode == "mean":
            return torch.stack(coeffs_list, dim=0).mean(dim=0)

        raise ValueError(
            f"Unknown combine_mode '{self.combine_mode}'. "
            "Choose from {'concat', 'sum', 'mean', 'first'}."
        )


class LearnableMahalanobisTopK(nn.Module):
    """
    Learn a Mahalanobis-like neighbor scoring and prune to top-k edges.

    Given node features x (N, d) and a candidate edge_index (2, E), this layer:
        1) Projects x with a learned linear map (no bias).
        2) Scores neighbors with a diagonal Mahalanobis metric.
        3) Applies a per-node softmax to get attention weights.
        4) Selects top-k neighbors per source node; forward uses truncated,
           renormalized weights while gradients flow through the dense softmax
           (straight-through style).
    Returns the pruned edge_index and the associated attention weights.
    """
    def __init__(
        self,
        in_dim: int,
        proj_dim: Optional[int] = None,
        temperature: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0 (got {temperature}).")
        self.in_dim = int(in_dim)
        self.proj_dim = int(proj_dim) if proj_dim is not None else int(in_dim)
        self.eps = float(eps)
        self.proj = nn.Linear(self.in_dim, self.proj_dim, bias=False)
        # Positive diagonal metric via softplus
        self.log_diag = nn.Parameter(torch.zeros(self.proj_dim))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(float(temperature))))

    def current_temperature(self, device: Optional[torch.device] = None) -> torch.Tensor:
        temp = torch.exp(self.log_temperature)
        if device is not None and temp.device != device:
            temp = temp.to(device)
        return temp

    def _mah_dist_scores(self, x_proj: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        row, col = edge_index
        diff = x_proj[row] - x_proj[col]  # (E, proj_dim)
        diag = F.softplus(self.log_diag) + self.eps  # ensure positivity
        dist_sq = (diff * diag) * diff
        dist_sq = dist_sq.sum(dim=-1)  # (E,)
        return -dist_sq  # higher is closer

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        topk: int,
        temperature: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 2:
            raise ValueError(f"x must be 2D (N, d); got shape {x.shape}.")
        if edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2, E); got {edge_index.shape}.")
        if topk <= 0:
            raise ValueError(f"topk must be positive; got {topk}.")

        device = x.device
        edge_index = edge_index.to(device)
        x_proj = self.proj(x)
        scores = self._mah_dist_scores(x_proj, edge_index)

        temp = float(temperature) if temperature is not None else float(self.current_temperature(device))
        scaled_scores = scores / temp

        row = edge_index[0].to(torch.long)
        num_nodes = int(x.shape[0])

        # Softmax per source node (log-sum-exp for stability)
        logsumexp = scatter_logsumexp(scaled_scores, row, dim=0, dim_size=num_nodes)
        base_weights = torch.exp(scaled_scores - logsumexp[row])  # (E,), sums to 1 per row

        # Top-k per node (using row-grouped indices)
        counts = torch.bincount(row, minlength=num_nodes)
        order = torch.argsort(row)  # group by source node
        sorted_scores = scaled_scores[order]

        selected_indices: List[torch.Tensor] = []
        offset = 0
        for count in counts.tolist():
            if count == 0:
                continue
            segment_scores = sorted_scores[offset : offset + count]
            k = min(int(topk), int(count))
            local_topk = torch.topk(segment_scores, k=k, largest=True).indices
            selected_indices.append(order[offset + local_topk])
            offset += count
        if selected_indices:
            selected_indices = torch.cat(selected_indices, dim=0)
        else:
            # No edges; return empty tensors
            empty = edge_index.new_zeros((2, 0))
            return empty, empty.new_zeros((0,), dtype=x.dtype)

        topk_mask = torch.zeros_like(base_weights, dtype=torch.bool)
        topk_mask[selected_indices] = True

        selected_weights = base_weights * topk_mask.to(base_weights.dtype)
        row_sums = scatter_sum(selected_weights, row, dim=0, dim_size=num_nodes)
        row_sums = row_sums[row].clamp_min(self.eps)
        renorm = selected_weights / row_sums

        # Straight-through: forward uses renormed top-k; gradients from base softmax
        weights_st = base_weights + (renorm - base_weights).detach()

        pruned_edge_index = edge_index[:, topk_mask]
        pruned_edge_weight = weights_st[topk_mask]
        return pruned_edge_index, pruned_edge_weight


class VectorBatchNorm(nn.Module):
    """
    Batch normalization for vector-valued features that preserves SO(d) equivariance.

    Given inputs of shape (batch, 1, d, W) representing wavelet coefficients per
    vector component and wavelet channel, this layer normalizes each channel's
    vector norm to have mean 1 while leaving directions unchanged.
    """

    def __init__(
        self,
        num_wavelets: int,
        momentum: float = 0.1,
        eps: float = 1e-6,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        self.num_wavelets = int(num_wavelets)
        self.momentum = momentum
        self.eps = eps
        self.track_running_stats = track_running_stats

        if track_running_stats:
            self.register_buffer("running_mean_norm", torch.ones(num_wavelets))
            self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer("running_mean_norm", None)
            self.register_buffer("num_batches_tracked", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"VectorBatchNorm expects 4D input (batch, 1, d, W), got {x.shape}")
        if x.shape[-1] != self.num_wavelets:
            raise ValueError(
                f"Expected {self.num_wavelets} wavelet channels, received {x.shape[-1]}"
            )

        norms = torch.norm(x.squeeze(1), p=2, dim=1)  # (batch, W)
        if self.training and self.track_running_stats:
            batch_mean = norms.mean(dim=0)
            if int(self.num_batches_tracked) == 0:
                self.running_mean_norm = batch_mean.detach()
            else:
                self.running_mean_norm = (
                    (1 - self.momentum) * self.running_mean_norm
                    + self.momentum * batch_mean.detach()
                )
            self.num_batches_tracked += 1
            mean_norm = batch_mean
        else:
            if self.track_running_stats and self.running_mean_norm is not None:
                mean_norm = self.running_mean_norm
            else:
                mean_norm = norms.mean(dim=0)

        scale = mean_norm.to(x.device).view(1, 1, 1, self.num_wavelets) + self.eps
        return x / scale


class ScatterMLP(nn.Module):
    """
    Scattering followed by a vanilla MLP for scalar or vector features.

    - Compute 1st-order diffusion wavelets via batch_scatter (2nd-order not yet supported).
    - Optionally include 0th-order coefficients (original features).
    - Optionally concatenate extra features (e.g., neighbor vectors/weights).
    - Predict a new per-node feature with the same channel dimension as input.
    """

    def __init__(
        self,
        *,
        is_vector_feature: bool = False,
        diffusion_scales: Optional[torch.Tensor] = None,
        scales_type: Literal["dyadic", "custom"] = "custom",
        J: int = 4,
        include_lowpass: bool = True,
        include_zero_order: bool = True,
        take_modulus: bool = False,
        mlp_hidden: Optional[List[int]] = None,
        mlp_dropout: float = 0.0,
        mlp_use_batch_norm: bool = False,
        mlp_activation: type[nn.Module] = nn.SiLU,
    ) -> None:
        super().__init__()
        self.vector_feature = bool(is_vector_feature)
        self.diffusion_scales = diffusion_scales
        self.scales_type = scales_type
        self.J = int(J)
        self.include_lowpass = bool(include_lowpass)
        self.include_zero_order = bool(include_zero_order)
        self.take_modulus = bool(take_modulus)
        self.mlp_hidden = mlp_hidden or [128, 128]
        self.mlp_dropout = float(mlp_dropout)
        self.mlp_use_batch_norm = bool(mlp_use_batch_norm)
        self.mlp_activation = mlp_activation
        self._mlp: Optional[MLP] = None
        self._mlp_in_dim: Optional[int] = None

    def _ensure_mlp(
        self,
        in_dim: int,
        out_dim: int,
        device: torch.device,
    ) -> None:
        if (self._mlp is None) or (self._mlp_in_dim != in_dim):
            self._mlp_in_dim = int(in_dim)
            self._mlp = MLP(
                in_dim=int(in_dim),
                hidden_dim=list(self.mlp_hidden),
                embedding_dim=int(out_dim),
                activation=self.mlp_activation,
                use_batch_norm=self.mlp_use_batch_norm,
                dropout_p=self.mlp_dropout,
            ).to(device)

    def forward(
        self,
        x: torch.Tensor,
        P_sparse: torch.Tensor | SparseTensor,
        *,
        extra_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"ScatterMLP expects x with shape (N, C); got {x.shape}")
        n_nodes, c = x.shape
        W = multiorder_scatter(
            x=x,
            diffusion_op=P_sparse,
            diffusion_kwargs={
                "scales_type": self.scales_type,
                "diffusion_scales": self.diffusion_scales,
                "J": self.J,
                "include_lowpass": self.include_lowpass,
                "filter_stack_dim": -1,
            },
            is_vector_feature=self.vector_feature,
            include_zero_order=self.include_zero_order,
            take_modulus=self.take_modulus,
        )
        if self.vector_feature:
            scat_flat = W.reshape(n_nodes, -1)  # (N, d*W)
        else:
            scat_flat = W.reshape(n_nodes, -1)  # (N, C*W)
        feats = [scat_flat]
        if self.include_zero_order:
            feats.append(x)
        if extra_features is not None:
            feats.append(extra_features)
        mlp_in = torch.cat(feats, dim=1)
        self._ensure_mlp(
            in_dim=int(mlp_in.shape[1]),
            out_dim=int(c),
            device=mlp_in.device,
        )
        if self._mlp is None:
            raise RuntimeError("ScatterMLP MLP was not initialized.")
        return self._mlp(mlp_in)