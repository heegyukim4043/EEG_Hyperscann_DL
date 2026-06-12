# mtad_gat_interonly_coop.py
"""
Inter-brain GAT only + CoopHead
=================================
DGLFeatureGAT(완전 그래프) 대신 DGLInterGAT(inter-only) 사용.

차이점 vs mtad_gat_featonly_coop.py:
  - feature_gat: DGLInterGAT (inter edges only)
  - A_feat 전체가 inter-brain 신호 → intra attention 없음
  - CoopHead 입력 A_feat[:,0:19,19:38] 이 곧 모델의 핵심 학습 대상
  - inter_loss 에서 intra 비교가 의미없으므로 lambda_inter=0 권장

아키텍처:
  x [B,W,F]
  -> DGLInterGAT -> h_feat [B,W,F]  +  A_feat [B,F,F]  (inter edges only)
  -> cat([x, h_feat])               -> [B,W,2F]
  -> GRULayer(2F)                   -> memory [B,W,H]
  -> Forecasting_Model(h_last)      -> preds   [B,out_dim]
  -> TransformerReconstruction      -> recons  [B,W,out_dim]
  -> CoopHead(A_feat[:,0:19,19:38]) -> coop_logits [B]
"""

import torch
import torch.nn as nn

from modules import ConvLayer, GRULayer, Forecasting_Model
from module_transformer import TransformerReconstruction
from dgl_layers_inter import DGLInterGAT


class CoopHead(nn.Module):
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
        return self.net(A_inter).squeeze(-1)


class MTAD_GAT_InterOnly_Coop(nn.Module):
    """
    Inter-brain GAT only + CoopHead

    forward() returns:
        preds       : [B, out_dim]
        recons      : [B, W, out_dim]
        coop_logits : [B]
        A_feat      : [B, F, F]   (non-zero only in inter blocks)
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
        recon_d_model: int = 64,
        recon_nhead: int = 4,
        recon_num_layers: int = 1,
        recon_dim_ff: int = 256,
        dropout: float = 0.25,
        alpha: float = 0.2,
        n_ch_per: int = 19,
        coop_hidden: int = 64,
        spatial_weight=None,
    ):
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size
        self.out_dim = out_dim
        self.n_ch_per = n_ch_per

        self.conv = ConvLayer(n_features, kernel_size)

        self.feature_gat = DGLInterGAT(
            n_features=n_features,
            window_size=window_size,
            n_ch_per=n_ch_per,
            out_window_size=window_size,
            num_heads=gat_heads_feat,
            dropout=dropout,
            alpha=alpha,
            use_gatv2=use_gatv2,
            self_loop=True,
            edge_weight=spatial_weight,
        )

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
        B, W, F = x.shape

        h_feat, A_feat = self.feature_gat(x, return_attn=True)  # [B,W,F], [B,F,F]

        h_cat = torch.cat([x, h_feat], dim=2)                   # [B,W,2F]

        memory, _ = self.gru(h_cat)
        if memory.dim() == 3 and memory.shape[0] == W and memory.shape[1] == B:
            memory = memory.transpose(0, 1).contiguous()

        h_last = memory[:, -1, :]
        preds  = self.forecasting_model(h_last)

        x_target = x[:, :, :self.out_dim]
        recons   = self.recon_model(memory, x_target)

        A_inter     = A_feat[:, :self.n_ch_per, self.n_ch_per:]  # [B,19,19]
        coop_logits = self.coop_head(A_inter)                    # [B]

        return preds, recons, coop_logits, A_feat
