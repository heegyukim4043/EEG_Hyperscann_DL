# mtad_gat_interonly_coop3.py
"""
3-Person Unified Inter-brain GAT + Multi-label CoopHead
=========================================================
3명 피험자 데이터를 통합해 학습. pair를 분리하지 않음.

아키텍처:
  x [B, W, 57]
  -> DGLInter3GAT        -> h_feat [B,W,57]  +  A_feat [B,57,57]
  -> cat([x, h_feat])    -> [B, W, 114]
  -> GRULayer(114)       -> memory [B, W, H]
  -> Forecasting_Model   -> preds   [B, 57]
  -> TransformerRecon    -> recons  [B, W, 57]
  -> CoopHead3(A_feat)   -> coop_logits [B, 3]  (pair12, pair13, pair23)

CoopHead3 입력:
  pair12: A_feat[:, 0:19,  19:38]  [B, 19, 19]
  pair13: A_feat[:, 0:19,  38:57]  [B, 19, 19]
  pair23: A_feat[:, 19:38, 38:57]  [B, 19, 19]
  각 블록을 flatten → 독립적인 linear head → 3개 logit
"""

import torch
import torch.nn as nn

from modules import ConvLayer, GRULayer, Forecasting_Model
from module_transformer import TransformerReconstruction
from dgl_layers_inter3 import DGLInter3GAT

N_CH_PER = 19

# pair 블록 슬라이싱 인덱스
PAIR_BLOCKS = {
    "12": (slice(0,        N_CH_PER),  slice(N_CH_PER,  2 * N_CH_PER)),
    "13": (slice(0,        N_CH_PER),  slice(2 * N_CH_PER, 3 * N_CH_PER)),
    "23": (slice(N_CH_PER, 2*N_CH_PER), slice(2 * N_CH_PER, 3 * N_CH_PER)),
}


class CoopHead3(nn.Module):
    """
    3개 pair에 대한 cooperation 예측 헤드.
    각 pair의 inter-brain attention 블록을 독립적으로 처리.

    output: [B, 3]  (pair12, pair13, pair23 logits)
    """
    def __init__(self, n_ch_per: int = 19, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        in_dim = n_ch_per * n_ch_per

        # 3개 pair 각각 독립 head (공유하지 않음 → pair별 특성 학습)
        self.head12 = nn.Sequential(
            nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.head13 = nn.Sequential(
            nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.head23 = nn.Sequential(
            nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, A_feat: torch.Tensor) -> torch.Tensor:
        """
        A_feat: [B, 57, 57]
        returns: [B, 3]
        """
        C = N_CH_PER
        A12 = A_feat[:, :C,     C:2*C]    # [B, 19, 19]
        A13 = A_feat[:, :C,     2*C:3*C]
        A23 = A_feat[:, C:2*C,  2*C:3*C]

        l12 = self.head12(A12)   # [B, 1]
        l13 = self.head13(A13)
        l23 = self.head23(A23)

        return torch.cat([l12, l13, l23], dim=1)  # [B, 3]


class MTAD_GAT_InterOnly_Coop3(nn.Module):
    """
    3-person unified inter-brain GAT + multi-label CoopHead.

    forward() returns:
        preds       : [B, out_dim]   (57)
        recons      : [B, W, out_dim]
        coop_logits : [B, 3]         (pair12, pair13, pair23)
        A_feat      : [B, 57, 57]
    """
    def __init__(
        self,
        n_features:       int,          # 57
        window_size:      int,
        out_dim:          int,           # 57
        kernel_size:      int   = 7,
        use_gatv2:        bool  = True,
        gat_heads_feat:   int   = 2,
        gru_n_layers:     int   = 1,
        gru_hid_dim:      int   = 150,
        fc_n_layers:      int   = 1,
        fc_hid_dim:       int   = 150,
        recon_d_model:    int   = 64,
        recon_nhead:      int   = 4,
        recon_num_layers: int   = 1,
        recon_dim_ff:     int   = 256,
        dropout:          float = 0.25,
        alpha:            float = 0.2,
        n_ch_per:         int   = 19,
        coop_hidden:      int   = 64,
    ):
        super().__init__()
        self.n_features  = n_features   # 57
        self.window_size = window_size
        self.out_dim     = out_dim
        self.n_ch_per    = n_ch_per

        self.conv = ConvLayer(n_features, kernel_size)

        self.feature_gat = DGLInter3GAT(
            n_features=n_features,
            window_size=window_size,
            n_ch_per=n_ch_per,
            out_window_size=window_size,
            num_heads=gat_heads_feat,
            dropout=dropout,
            alpha=alpha,
            use_gatv2=use_gatv2,
            self_loop=True,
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
        self.coop_head = CoopHead3(
            n_ch_per=n_ch_per, hidden=coop_hidden, dropout=dropout
        )

    def forward(self, x: torch.Tensor):
        B, W, F = x.shape

        h_feat, A_feat = self.feature_gat(x, return_attn=True)   # [B,W,F], [B,F,F]

        h_cat = torch.cat([x, h_feat], dim=2)                     # [B,W,2F]

        memory, _ = self.gru(h_cat)
        if memory.dim() == 3 and memory.shape[0] == W and memory.shape[1] == B:
            memory = memory.transpose(0, 1).contiguous()

        h_last = memory[:, -1, :]
        preds  = self.forecasting_model(h_last)

        x_target = x[:, :, :self.out_dim]
        recons   = self.recon_model(memory, x_target)

        coop_logits = self.coop_head(A_feat)    # [B, 3]

        return preds, recons, coop_logits, A_feat
