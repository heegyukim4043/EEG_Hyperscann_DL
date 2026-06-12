# dgl_layers_inter.py
"""
Inter-brain only Feature GAT
=============================
기존 DGLFeatureGAT (완전 그래프) 대신
person0 <-> person1 간 엣지만 사용하는 bipartite 구조.

그래프 엣지:
  p0(0~n_ch_per-1) -> p1(n_ch_per~2*n_ch_per-1)
  p1 -> p0
  self-loop (선택)

효과:
  - A_feat 전체가 inter-brain 신호
  - intra-brain attention 이 없어 CoopHead 신호 명확
  - 파라미터 수는 동일 (GAT 가중치는 edge 수와 무관)
"""

import dgl
import torch
import torch.nn as nn

try:
    from dgl.nn.pytorch import GATConv, GATv2Conv
except Exception as e:
    raise ImportError("DGL pytorch backend가 필요합니다. `pip install dgl` 확인") from e


def _inter_graph(n_total: int, n_ch_per: int, self_loop: bool = True, device=None):
    """
    Inter-brain bipartite directed graph.
      p0 nodes : 0 .. n_ch_per-1
      p1 nodes : n_ch_per .. n_total-1
    Edges:
      p0_i -> p1_j  for all i,j
      p1_j -> p0_i  for all i,j
      (optionally) self-loop i -> i
    """
    p0 = torch.arange(n_ch_per, device=device)
    p1 = torch.arange(n_ch_per, n_total, device=device)

    # p0 -> p1
    src_01 = p0.repeat_interleave(n_ch_per)   # [n_ch_per^2]
    dst_01 = p1.repeat(n_ch_per)

    # p1 -> p0
    src_10 = p1.repeat_interleave(n_ch_per)
    dst_10 = p0.repeat(n_ch_per)

    src = torch.cat([src_01, src_10])
    dst = torch.cat([dst_01, dst_10])

    if self_loop:
        all_nodes = torch.arange(n_total, device=device)
        src = torch.cat([src, all_nodes])
        dst = torch.cat([dst, all_nodes])

    g = dgl.graph((src, dst), num_nodes=n_total, device=device)
    return g


def _edge_attn_to_dense_adj(g, attn, num_nodes, batch_size):
    if attn.dim() == 3:
        attn = attn.squeeze(-1)
    attn_mean = attn.mean(dim=1)

    src, dst = g.edges()
    gid       = (src // num_nodes).long()
    src_local = (src %  num_nodes).long()
    dst_local = (dst %  num_nodes).long()

    A = torch.zeros(batch_size, num_nodes, num_nodes,
                    device=attn.device, dtype=attn_mean.dtype)
    A[gid, src_local, dst_local] = attn_mean
    return A


class DGLInterGAT(nn.Module):
    """
    Feature-graph GAT with inter-brain-only edges.

    input : x [B, W, F]   F = 2 * n_ch_per
    output: h  [B, W, F]  (same shape)
            A  [B, F, F]  (non-zero only in inter blocks + diagonal)
    """
    def __init__(
        self,
        n_features: int,        # F = 2 * n_ch_per
        window_size: int,       # W
        n_ch_per: int = 19,     # channels per person
        out_window_size: int = None,
        num_heads: int = 2,
        dropout: float = 0.2,
        alpha: float = 0.2,
        use_gatv2: bool = True,
        self_loop: bool = True,
        edge_weight=None,
    ):
        super().__init__()
        self.F = n_features
        self.W = window_size
        self.outW = out_window_size or window_size
        self.n_ch_per = n_ch_per
        self.num_heads = num_heads
        self.self_loop = self_loop
        self.edge_weight_matrix = edge_weight

        Conv = GATv2Conv if use_gatv2 else GATConv
        self.gat = Conv(
            in_feats=self.W,
            out_feats=self.outW,
            num_heads=self.num_heads,
            feat_drop=dropout,
            attn_drop=dropout,
            negative_slope=alpha,
            allow_zero_in_degree=True,
        )
        self.proj = nn.Identity()   # head mean -> no extra proj needed

        self._base_graph = None
        self._batched_graph_cache = {}
        self._edge_weight_base = {}
        self._edge_weight_cache = {}
        self._supports_edge_weight = None
        self._edge_weight_warned = False

    def _build_edge_weight_vector(self, device: torch.device):
        if self.edge_weight_matrix is None:
            return None

        W = self.edge_weight_matrix
        if not torch.is_tensor(W):
            W = torch.tensor(W, dtype=torch.float32)
        W = W.to(device)

        # Allow [19,19] inter-only matrix and expand to [F,F]
        if W.dim() == 2 and W.shape[0] == self.n_ch_per and W.shape[1] == self.n_ch_per:
            full = torch.zeros(self.F, self.F, device=device, dtype=W.dtype)
            full[:self.n_ch_per, self.n_ch_per:] = W
            full[self.n_ch_per:, :self.n_ch_per] = W.t()
            if self.self_loop:
                full.fill_diagonal_(1.0)
            W = full
        elif W.dim() != 2 or W.shape[0] != self.F or W.shape[1] != self.F:
            raise ValueError(
                f"edge_weight shape must be [{self.n_ch_per},{self.n_ch_per}] "
                f"or [{self.F},{self.F}], got {tuple(W.shape)}"
            )

        if self.self_loop:
            W = W.clone()
            W.fill_diagonal_(1.0)

        if self._base_graph is None:
            self._base_graph = _inter_graph(
                self.F, self.n_ch_per, self.self_loop, device=device
            )

        src, dst = self._base_graph.edges()
        return W[src, dst]

    def _get_batched_graph(self, batch_size, device):
        key = (batch_size, str(device))
        if key in self._batched_graph_cache:
            return self._batched_graph_cache[key]

        if self._base_graph is None:
            self._base_graph = _inter_graph(
                self.F, self.n_ch_per, self.self_loop, device=device
            )

        g = dgl.batch([self._base_graph] * batch_size)
        self._batched_graph_cache[key] = g
        return g

    def _get_edge_weight(self, batch_size, device):
        if self.edge_weight_matrix is None:
            return None
        key = (batch_size, str(device))
        if key in self._edge_weight_cache:
            return self._edge_weight_cache[key]

        base_key = str(device)
        base_w = self._edge_weight_base.get(base_key)
        if base_w is None:
            base_w = self._build_edge_weight_vector(device)
            self._edge_weight_base[base_key] = base_w

        w = base_w.repeat(batch_size)
        self._edge_weight_cache[key] = w
        return w

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, W, F = x.shape
        device = x.device

        g = self._get_batched_graph(B, device)
        edge_weight = self._get_edge_weight(B, device)

        nf = x.transpose(1, 2).contiguous().view(B * F, W)  # [B*F, W]

        if return_attn:
            if edge_weight is None:
                out, attn = self.gat(g, nf, get_attention=True)
            else:
                try:
                    out, attn = self.gat(g, nf, edge_weight=edge_weight, get_attention=True)
                    self._supports_edge_weight = True
                except TypeError as e:
                    if self._supports_edge_weight is False or "edge_weight" in str(e):
                        if not self._edge_weight_warned:
                            print("[WARN] GATConv edge_weight not supported; falling back to unweighted.")
                            self._edge_weight_warned = True
                        self._supports_edge_weight = False
                        out, attn = self.gat(g, nf, get_attention=True)
                    else:
                        raise
        else:
            if edge_weight is None:
                out = self.gat(g, nf)
            else:
                try:
                    out = self.gat(g, nf, edge_weight=edge_weight)
                    self._supports_edge_weight = True
                except TypeError as e:
                    if self._supports_edge_weight is False or "edge_weight" in str(e):
                        if not self._edge_weight_warned:
                            print("[WARN] GATConv edge_weight not supported; falling back to unweighted.")
                            self._edge_weight_warned = True
                        self._supports_edge_weight = False
                        out = self.gat(g, nf)
                    else:
                        raise
            attn = None

        out = out.mean(dim=1)                    # [B*F, outW]
        out = out.view(B, F, self.outW)
        h = out.transpose(1, 2).contiguous()     # [B, W, F]

        if return_attn:
            A = _edge_attn_to_dense_adj(g, attn, num_nodes=F, batch_size=B)
            return h, A

        return h
