# mtad_gat_featonly_coop.py
"""
Feature-GAT-only + CoopHead 모델
==================================
Temporal GAT 제거 → O(W^2) 병목 해소

아키텍처:
  x [B,W,F]
  -> DGLFeatureGAT  -> h_feat [B,W,F]  +  A_feat [B,F,F]
  -> cat([x, h_feat])                  -> [B,W,2F]
  -> GRULayer(2F)                      -> memory [B,W,H]
  -> Forecasting_Model(h_last)         -> preds   [B,out_dim]
  -> TransformerReconstruction(memory) -> recons  [B,W,out_dim]
  -> CoopHead(A_feat[0:19, 19:38])     -> coop_logits [B]

Temporal GAT 제거 효과:
  - O(W^2) 노드 그래프 연산 제거
  - GRU 입력 3F -> 2F (경량화)
  - Feature GAT A_feat[inter] 는 그대로 보존 (협력 탐지 핵심)
"""

import torch
import torch.nn as nn

from modules import ConvLayer, GRULayer, Forecasting_Model
from module_transformer import TransformerReconstruction
from dgl_layers_full import DGLFeatureGAT


class CoopHead(nn.Module):
    """
    inter-brain A_feat [B, n_ch_per, n_ch_per] -> 협력 logit [B]
    """
    def __init__(self, n_ch_per: int = 19, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_ch_per * n_ch_per, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, A_inter: torch.Tensor) -> torch.Tensor:
        """A_inter: [B, n_ch_per, n_ch_per] -> [B] raw logits"""
        return self.net(A_inter).squeeze(-1)


class MTAD_GAT_FeatOnly_Coop(nn.Module):
    """
    Feature-GAT only (Temporal GAT 없음) + CoopHead

    forward() returns:
        preds       : [B, out_dim]
        recons      : [B, W, out_dim]
        coop_logits : [B]
        A_feat      : [B, F, F]
    """
    def __init__(
        self,
        n_features: int,
        window_size: int,
        out_dim: int,
        kernel_size: int = 7,
        use_gatv2: bool = True,
        gat_heads_feat: int = 2,
        gru_n_layers: int = 1,
        gru_hid_dim: int = 150,
        fc_n_layers: int = 1,
        fc_hid_dim: int = 150,
        recon_d_model: int = 128,
        recon_nhead: int = 4,
        recon_num_layers: int = 2,
        recon_dim_ff: int = 256,
        dropout: float = 0.25,
        alpha: float = 0.2,
        n_ch_per: int = 19,
        coop_hidden: int = 64,
    ):
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size
        self.out_dim = out_dim
        self.n_ch_per = n_ch_per

        self.conv = ConvLayer(n_features, kernel_size)

        self.feature_gat = DGLFeatureGAT(
            n_features=n_features,
            window_size=window_size,
            out_window_size=window_size,
            num_heads=gat_heads_feat,
            dropout=dropout,
            alpha=alpha,
            use_gatv2=use_gatv2,
            self_loop=True,
        )
        # Temporal GAT 없음 -> GRU 입력 2F (x + h_feat)
        self.gru = GRULayer(2 * n_features, gru_hid_dim, gru_n_layers, dropout)

        self.forecasting_model = Forecasting_Model(
            gru_hid_dim, fc_hid_dim, out_dim, fc_n_layers, dropout
        )
        self.recon_model = TransformerReconstruction(
            window_size=window_size,
            enc_dim=gru_hid_dim,
            d_model=recon_d_model,
            nhead=recon_nhead,
            num_layers=recon_num_layers,
            dim_feedforward=recon_dim_ff,
            out_dim=out_dim,
            dropout=dropout,
        )
        self.coop_head = CoopHead(
            n_ch_per=n_ch_per, hidden=coop_hidden, dropout=dropout
        )

    def forward(self, x: torch.Tensor):
        """x: [B, W, F]"""
        B, W, F = x.shape

        h_feat, A_feat = self.feature_gat(x, return_attn=True)  # [B,W,F], [B,F,F]

        # Temporal GAT 없음: 2F concatenation
        h_cat = torch.cat([x, h_feat], dim=2)                   # [B,W,2F]

        memory, _ = self.gru(h_cat)
        if memory.dim() == 3 and memory.shape[0] == W and memory.shape[1] == B:
            memory = memory.transpose(0, 1).contiguous()

        h_last = memory[:, -1, :]
        preds  = self.forecasting_model(h_last)                  # [B, out_dim]

        x_target = x[:, :, :self.out_dim]
        recons   = self.recon_model(memory, x_target)            # [B, W, out_dim]

        A_inter      = A_feat[:, :self.n_ch_per, self.n_ch_per:] # [B, 19, 19]
        coop_logits  = self.coop_head(A_inter)                   # [B]

        return preds, recons, coop_logits, A_feat
