# This file was written by Max Bullach with assistance from GitHub Copilot.

import torch
import torch.nn.functional as F

try:
    import torch_geometric  # type: ignore[import-not-found]
    import torch_geometric.nn as pyg_nn  # type: ignore[import-not-found]
except ImportError:
    torch_geometric = None
    pyg_nn = None


class PointTransformerEmbedding(torch.nn.Module):
    """
    Point Transformer based embedding model using torch_geometric.

    Input: point clouds (B, N, 3)
    Output: global feature vector (B, embed_dim)
    """

    def __init__(self, input_dim=3, embed_dim=1024, num_layers=4, hidden_dim=64, k=16):
        super().__init__()
        if torch_geometric is None:
            raise ImportError(
                "torch_geometric is not installed, but required for PointTransformerEmbedding"
            )

        self.k = k
        self.hidden_dim = hidden_dim
        self.lin_in = torch.nn.Linear(input_dim, hidden_dim)

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            pos_nn = torch.nn.Sequential(
                torch.nn.Linear(3, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
            )

            attn_nn = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
            )

            self.convs.append(
                pyg_nn.PointTransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    pos_nn=pos_nn,
                    attn_nn=attn_nn,
                    add_self_loops=False,
                )
            )

        self.fc_out = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim * 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim * 2, embed_dim),
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Point clouds with shape (B, N, 3).

        Returns:
            torch.Tensor: Global embeddings with shape (B, embed_dim).
        """
        if x.dim() != 3 or x.shape[-1] != 3:
            raise ValueError(f"Input shape must be (B, N, 3), got {x.shape}")

        bsz, num_points, dim = x.shape
        device = x.device

        pos = x.reshape(-1, dim)
        batch = torch.arange(bsz, device=device).repeat_interleave(num_points)
        edge_index = pyg_nn.knn_graph(pos, k=self.k, batch=batch)

        h = self.lin_in(pos)
        for conv in self.convs:
            h = conv(x=h, pos=pos, edge_index=edge_index)
            h = F.relu(h)

        global_feat = pyg_nn.global_max_pool(h, batch)
        embedding = self.fc_out(global_feat)
        return embedding
