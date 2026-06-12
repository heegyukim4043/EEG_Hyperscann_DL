# dgl_layers_inter_edge.py
"""
Edge-aware variant of DGLInterGAT
===================================
Extends the inter-brain-only bipartite GAT with static edge features
(PLV / iCoh / wPLI priors computed on the training split).

Attention formula:
    a_{ij} = softmax(
        LeakyReLU(attn^T * (W * h_i + W * h_j))   <- GATv2 base
        + W_e * e_{ij}                              <- edge feature bias
    )
where e_{ij} is a [edge_dim]-dimensional static prior loaded once.

Supports:
    edge_dim     int    : 1 (icoh_theta only) or N (multi-channel)
    top_k_pct    float  : keep top-k% inter-brain edges by prior magnitude;
                          remaining edges get -inf attention bias (pruned)
    self_loop    bool   : retain diagonal self-loop edges (always kept in TopK)
"""

import dgl
import dgl.function as fn
from dgl.nn.functional import edge_softmax
import numpy as np
import torch
import torch.nn as nn


# ── helpers (duplicated from dgl_layers_inter to keep this file self-contained)

def _inter_graph(n_total: int, n_ch_per: int, self_loop: bool = True, device=None):
    p0 = torch.arange(n_ch_per, device=device)
    p1 = torch.arange(n_ch_per, n_total, device=device)

    src_01 = p0.repeat_interleave(n_ch_per)
    dst_01 = p1.repeat(n_ch_per)
    src_10 = p1.repeat_interleave(n_ch_per)
    dst_10 = p0.repeat(n_ch_per)

    src = torch.cat([src_01, src_10])
    dst = torch.cat([dst_01, dst_10])

    if self_loop:
        all_nodes = torch.arange(n_total, device=device)
        src = torch.cat([src, all_nodes])
        dst = torch.cat([dst, all_nodes])

    return dgl.graph((src, dst), num_nodes=n_total, device=device)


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


def _build_edge_feat(prior: np.ndarray, n_ch_per: int, self_loop: bool) -> torch.Tensor:
    """
    Build per-edge feature tensor from an inter-brain prior matrix.

    Args:
        prior : [n_ch_per, n_ch_per]  or  [n_ch_per, n_ch_per, edge_dim]  numpy array
                prior[i, j] = connectivity value for p0_channel_i <-> p1_channel_j
        n_ch_per : channels per person (e.g. 19)
        self_loop: whether self-loop edges are included in the graph

    Returns:
        edge_feat : [n_edges, edge_dim] float32 tensor
            edge order matches _inter_graph:
              p0->p1 (n_ch_per^2)  |  p1->p0 (n_ch_per^2)  |  self-loop (2*n_ch_per)
    """
    if prior.ndim == 2:
        prior = prior[:, :, np.newaxis]          # [19, 19, 1]
    prior = prior.astype(np.float32)
    edge_dim = prior.shape[2]
    n2 = n_ch_per * n_ch_per

    # p0->p1 edges:  src_01[k] = k // n_ch_per (p0 idx),  dst_01[k] = 19 + k % n_ch_per (p1 idx)
    i_idx = np.arange(n2) // n_ch_per   # p0 row index
    j_idx = np.arange(n2) %  n_ch_per   # p1 col index
    p01_feats = prior[i_idx, j_idx]     # [n2, edge_dim]

    # p1->p0 edges:  src_10[k] = 19 + k // n_ch_per (p1 idx),  dst_10[k] = k % n_ch_per (p0 idx)
    # connectivity is symmetric (PLV / iCoh are undirected), use same prior[i, j]
    j_idx2 = np.arange(n2) // n_ch_per  # p1 source index
    i_idx2 = np.arange(n2) %  n_ch_per  # p0 dest   index
    p10_feats = prior[i_idx2, j_idx2]   # [n2, edge_dim]

    parts = [p01_feats, p10_feats]
    if self_loop:
        parts.append(np.zeros((2 * n_ch_per, edge_dim), dtype=np.float32))

    return torch.from_numpy(np.concatenate(parts, axis=0))  # [n_edges, edge_dim]


# ── Custom EdgeAwareGATv2Conv ──────────────────────────────────────────────────

class EdgeAwareGATv2Conv(nn.Module):
    """
    GATv2 with additive edge-feature bias in the attention logit.

    Attention:
        z_i  = W * h_i                      [N, H, K]
        e_ij = LeakyReLU(z_i + z_j)         [E, H, K]
        a_ij = (e_ij * attn).sum(-1)         [E, H]   <- base GATv2 logit
             + W_e(edge_feat_ij)             [E, H]   <- edge bias
        a_ij = softmax(a_ij)                 [E, H]

    Output:
        h_i' = sum_j  a_ij * z_j             [N, H, K]
    """
    def __init__(
        self,
        in_feats:  int,
        out_feats: int,
        num_heads: int,
        edge_dim:  int,
        feat_drop:  float = 0.0,
        attn_drop:  float = 0.0,
        negative_slope: float = 0.2,
        allow_zero_in_degree: bool = True,
    ):
        super().__init__()
        self.in_feats  = in_feats
        self.out_feats = out_feats
        self.num_heads = num_heads
        self.edge_dim  = edge_dim

        self.fc   = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        # edge feature -> per-head scalar bias
        self.fc_edge = nn.Linear(edge_dim, num_heads, bias=True)

        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky     = nn.LeakyReLU(negative_slope)

        self._allow_zero_in_degree = allow_zero_in_degree
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.fc.weight, gain=1.414)
        nn.init.xavier_uniform_(self.attn.data.view(1, -1), gain=1.414)
        nn.init.zeros_(self.fc_edge.bias)

    def forward(
        self,
        g: dgl.DGLGraph,
        h: torch.Tensor,            # [N, in_feats]
        edge_feat: torch.Tensor,    # [E, edge_dim]
        edge_mask: torch.Tensor = None,  # [E] bool — True = keep
        get_attention: bool = False,
    ):
        with g.local_scope():
            h = self.feat_drop(h)
            z = self.fc(h).view(-1, self.num_heads, self.out_feats)  # [N, H, K]
            g.ndata['z'] = z

            # ── compute attention logits per edge ─────────────────────────
            def edge_attn_udf(edges):
                e = self.leaky(edges.src['z'] + edges.dst['z'])   # [E, H, K]
                a = (e * self.attn).sum(-1, keepdim=True)          # [E, H, 1]
                return {'a': a, 'e_raw': e}

            g.apply_edges(edge_attn_udf)
            a = g.edata['a']                                        # [E, H, 1]

            # ── add edge feature bias ─────────────────────────────────────
            eb = self.fc_edge(edge_feat).unsqueeze(-1)              # [E, H, 1]
            a  = a + eb

            # ── optional TopK mask ────────────────────────────────────────
            if edge_mask is not None:
                neg_inf = torch.full_like(a, float('-inf'))
                a = torch.where(edge_mask.view(-1, 1, 1), a, neg_inf)

            # ── softmax + dropout ─────────────────────────────────────────
            g.edata['a'] = self.attn_drop(edge_softmax(g, a))      # [E, H, 1]

            # ── message passing ───────────────────────────────────────────
            g.update_all(fn.u_mul_e('z', 'a', 'm'), fn.sum('m', 'h_out'))
            out = g.ndata['h_out']                                  # [N, H, K]

            if get_attention:
                return out, g.edata['a']
            return out


# ── DGLInterGAT_Edge ──────────────────────────────────────────────────────────

class DGLInterGAT_Edge(nn.Module):
    """
    Drop-in replacement for DGLInterGAT with static edge-feature attention.

    Constructor args (new vs parent):
        edge_prior  : np.ndarray [n_ch_per, n_ch_per]
                                 or [n_ch_per, n_ch_per, edge_dim]
                      Static inter-brain connectivity prior (e.g. mean iCoh).
                      Set to None to disable edge features (fallback to GATv2).
        top_k_pct   : float in (0,1] — keep only top-k% inter-brain edges
                      by prior magnitude; rest get -inf attention bias.
                      None disables pruning.

    forward() has the same signature as DGLInterGAT:
        x            : [B, W, F]
        return_attn  : bool
        -> h [B, W, F],  (optionally A [B, F, F])
    """
    def __init__(
        self,
        n_features:      int,
        window_size:     int,
        n_ch_per:        int = 19,
        out_window_size: int = None,
        num_heads:       int = 2,
        dropout:         float = 0.2,
        alpha:           float = 0.2,
        self_loop:       bool = True,
        # edge-aware params
        edge_prior:      np.ndarray = None,
        top_k_pct:       float = None,
    ):
        super().__init__()
        self.F        = n_features
        self.W        = window_size
        self.outW     = out_window_size or window_size
        self.n_ch_per = n_ch_per
        self.num_heads = num_heads
        self.self_loop = self_loop

        # ── determine edge_dim ────────────────────────────────────────────
        if edge_prior is not None:
            prior_np = np.asarray(edge_prior, dtype=np.float32)
            if prior_np.ndim == 2:
                prior_np = prior_np[:, :, np.newaxis]
            edge_dim = prior_np.shape[2]
        else:
            prior_np = None
            edge_dim = 1                 # dummy (fc_edge won't be used)

        self.has_edge_feat = (edge_prior is not None)

        # ── GAT layer ────────────────────────────────────────────────────
        self.gat = EdgeAwareGATv2Conv(
            in_feats=self.W,
            out_feats=self.outW,
            num_heads=self.num_heads,
            edge_dim=edge_dim,
            feat_drop=dropout,
            attn_drop=dropout,
            negative_slope=alpha,
        )

        # ── register static edge features as buffer ───────────────────────
        if prior_np is not None:
            ef = _build_edge_feat(prior_np[:, :, :], n_ch_per, self_loop)
            self.register_buffer('_edge_feat_base', ef)    # [n_edges, edge_dim]

            # ── TopK mask ────────────────────────────────────────────────
            if top_k_pct is not None:
                n_inter = 2 * n_ch_per * n_ch_per
                mag = ef[:n_inter, 0].abs()
                thresh = torch.quantile(mag, 1.0 - float(top_k_pct))
                mask = torch.zeros(len(ef), dtype=torch.bool)
                mask[:n_inter] = mag >= thresh
                if self_loop:
                    mask[n_inter:] = True      # always keep self-loops
                self.register_buffer('_edge_mask_base', mask)
            else:
                self.register_buffer('_edge_mask_base', None)
        else:
            self.register_buffer('_edge_feat_base', None)
            self.register_buffer('_edge_mask_base', None)

        self._base_graph = None
        self._batched_graph_cache = {}

    # ── graph construction (same as DGLInterGAT) ─────────────────────────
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

    # ── forward ──────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, W, F = x.shape
        device  = x.device

        g  = self._get_batched_graph(B, device)
        nf = x.transpose(1, 2).contiguous().view(B * F, W)  # [B*F, W]

        # ── expand edge features to batch ─────────────────────────────────
        if self.has_edge_feat and self._edge_feat_base is not None:
            n_edges_per = self._edge_feat_base.shape[0]
            ef   = self._edge_feat_base.to(device).repeat(B, 1)   # [B*n_edges, edge_dim]
            mask = (self._edge_mask_base.to(device).repeat(B)
                    if self._edge_mask_base is not None else None)
        else:
            # fallback: zero edge feature (edge bias = 0, behaves like GATv2)
            n_e  = g.num_edges()
            ef   = torch.zeros(n_e, 1, device=device)
            mask = None

        if return_attn:
            out, attn = self.gat(g, nf, ef, mask, get_attention=True)
        else:
            out = self.gat(g, nf, ef, mask, get_attention=False)
            attn = None

        # ── reshape output ────────────────────────────────────────────────
        out = out.mean(dim=1)                        # mean over heads [B*F, outW]
        out = out.view(B, F, self.outW)
        h   = out.transpose(1, 2).contiguous()       # [B, W, F]

        if return_attn:
            A = _edge_attn_to_dense_adj(g, attn, num_nodes=F, batch_size=B)
            return h, A

        return h
