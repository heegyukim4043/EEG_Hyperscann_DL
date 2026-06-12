# train_PD3_pairwise_featonly_coop.py
"""
Feature-GAT-only + CoopHead 학습 스크립트
==========================================
Temporal GAT 제거로 O(W^2) 병목 해소 -> lookback 증가 가능

개선사항:
  ① Inter-brain contrast loss  (--lambda_inter, default=0.1)
  ② CoopHead BCE loss          (--lambda_coop,  default=1.0)
  ③ Temporal GAT 제거          -> 속도 개선, lookback 확장 가능

Usage:
    python train_PD3_pairwise_featonly_coop.py \
        --processed_dir datasets/PD3/processed \
        --pairs 12,13,23 \
        --subject_range 2,11 --sub_range 1,4 \
        --use_cuda --downsample 2 \
        --lookback 300 \
        --lambda_inter 0.1 --lambda_coop 1.0 \
        --analyze_attn --attn_csv --attn_csv_threshold 0.1
"""

import argparse
import csv
import json
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from scipy.io import savemat

from utils_PD import normalize_data, plot_losses
from training_coop import TrainerCoop
from prediction import Predictor
from mtad_gat_featonly_coop import MTAD_GAT_FeatOnly_Coop


PAIR_MAP = {
    "12": {"label_index": 0, "persons": (0, 1)},
    "13": {"label_index": 1, "persons": (0, 2)},
    "23": {"label_index": 2, "persons": (1, 2)},
}
N_CH_PER = 19


# ──────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_pkl(path: Path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        for k in ["data", "x", "X", "arr", "array"]:
            if k in obj:
                return obj[k]
    return obj


def ensure_time_first(x: np.ndarray) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D, got {x.shape}")
    if x.shape[0] < x.shape[1] and x.shape[1] > 100:
        return x.T
    return x


def ensure_label_3(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 2:
        raise ValueError(f"Label must be [T,3], got {y.shape}")
    y = ensure_time_first(y)
    if y.shape[1] != 3:
        raise ValueError(f"Label dim must be 3, got {y.shape}")
    return y.astype(np.float32)


def discover_subjects(processed_dir: Path) -> List[str]:
    return sorted({p.name.split("_train.pkl")[0] for p in processed_dir.glob("*_train.pkl")})


def select_pair_features(x: np.ndarray, persons: Tuple[int, int]) -> np.ndarray:
    p0, p1 = persons
    idx = list(range(p0*19, (p0+1)*19)) + list(range(p1*19, (p1+1)*19))
    return x[:, idx]


def downsample_pair(x, y, ds):
    if ds <= 1:
        T = min(len(x), len(y)); return x[:T], y[:T]
    x_d, y_d = x[::ds], y[::ds]
    T = min(len(x_d), len(y_d))
    return x_d[:T], y_d[:T]


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────
class SlidingWindowLabelDataset(Dataset):
    def __init__(self, x: torch.Tensor, y_coop: np.ndarray, window: int):
        self.x = x
        self.y_coop = torch.from_numpy(y_coop.astype(np.float32))
        self.W = window

    def __len__(self):
        return len(self.x) - self.W

    def __getitem__(self, i):
        return self.x[i:i+self.W], self.x[i+self.W], self.y_coop[i+self.W]


def create_loaders(x, y_coop, window, bs, val_split, shuffle, x_test=None, y_test=None):
    ds = SlidingWindowLabelDataset(x, y_coop, window)
    n = len(ds)
    idx = list(range(n))
    split = int(np.floor(val_split * n))
    if shuffle:
        np.random.shuffle(idx)
    tr_idx, va_idx = idx[split:], idx[:split]
    tr_loader = DataLoader(ds, bs, sampler=SubsetRandomSampler(tr_idx), drop_last=True)
    va_loader = DataLoader(ds, bs, sampler=SubsetRandomSampler(va_idx), drop_last=True)
    te_loader = None
    if x_test is not None:
        te_ds = SlidingWindowLabelDataset(x_test, y_test, window)
        te_loader = DataLoader(te_ds, bs, shuffle=False, drop_last=False)
    print(f"  train={len(tr_idx)}  val={len(va_idx)}" +
          (f"  test={len(te_ds)}" if te_loader else ""))
    return tr_loader, va_loader, te_loader


# ──────────────────────────────────────────────────────────────
# Attention analysis
# ──────────────────────────────────────────────────────────────
def _find_feat_gat(model):
    for m in model.modules():
        if m.__class__.__name__ == "DGLFeatureGAT":
            return m
    return None


@torch.no_grad()
def compute_mean_attn_by_label(model, loader, device):
    model.eval()
    feat_gat = _find_feat_gat(model)
    A0_sum = A1_sum = None
    n0 = n1 = 0
    for xw, _, y_coop in loader:
        xw = xw.to(device)
        y_coop = y_coop.long().to(device)
        _, A = feat_gat(xw, return_attn=True)
        for label, (A_sum_ref, n_ref) in [(0, [A0_sum, n0]), (1, [A1_sum, n1])]:
            mask = (y_coop == label)
            if mask.any():
                s = A[mask].sum(0)
                if label == 0:
                    A0_sum = s if A0_sum is None else A0_sum + s
                    n0 += mask.sum().item()
                else:
                    A1_sum = s if A1_sum is None else A1_sum + s
                    n1 += mask.sum().item()
    zeros = torch.zeros_like(A0_sum if A0_sum is not None else A1_sum)
    if A0_sum is None: A0_sum = zeros
    if A1_sum is None: A1_sum = zeros.clone()
    A0 = A0_sum / max(n0, 1)
    A1 = A1_sum / max(n1, 1)
    return A0, A1, A1 - A0, n0, n1


def save_attn_edges_csv(A, out_csv, threshold=0.0, use_abs=False):
    A_np = A.detach().float().cpu().numpy()
    if use_abs:
        A_np = np.abs(A_np)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src", "dst", "weight"])
        for i in range(A_np.shape[0]):
            for j in range(A_np.shape[1]):
                v = float(A_np[i, j])
                if v >= threshold:
                    w.writerow([i, j, v])


# ──────────────────────────────────────────────────────────────
# Predictor adapter
# ──────────────────────────────────────────────────────────────
class FeatOnlyCoopAdapter(nn.Module):
    """Predictor는 (preds, recons) 2-tuple을 기대 -> 래핑"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds, recons, _, _ = self.model(x)
        return preds, recons


# ──────────────────────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_dir",   type=str,   default="datasets/PD3/processed")
    p.add_argument("--subjects",        type=str,   default="")
    p.add_argument("--subject_range",   type=str,   default="")
    p.add_argument("--sub_range",       type=str,   default="")
    p.add_argument("--pair",            type=str,   default="12", choices=["12","13","23"])
    p.add_argument("--pairs",           type=str,   default="")
    p.add_argument("--label_suffix",    type=str,   default="label_vec")
    p.add_argument("--downsample",      type=int,   default=2)
    p.add_argument("--normalize",       action=argparse.BooleanOptionalAction, default=True)

    # model
    p.add_argument("--lookback",        type=int,   default=300)  # 150Hz x 2s
    p.add_argument("--kernel_size",     type=int,   default=7)
    p.add_argument("--use_gatv2",       action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gru_n_layers",    type=int,   default=1)
    p.add_argument("--gru_hid_dim",     type=int,   default=150)
    p.add_argument("--fc_n_layers",     type=int,   default=1)
    p.add_argument("--fc_hid_dim",      type=int,   default=150)
    p.add_argument("--recon_d_model",   type=int,   default=64)
    p.add_argument("--recon_nhead",     type=int,   default=4)
    p.add_argument("--recon_num_layers",type=int,   default=2)
    p.add_argument("--recon_dim_ff",    type=int,   default=256)
    p.add_argument("--dropout",         type=float, default=0.25)
    p.add_argument("--alpha",           type=float, default=0.2)
    p.add_argument("--coop_hidden",     type=int,   default=64)

    # coop losses
    p.add_argument("--lambda_inter",    type=float, default=0.1)
    p.add_argument("--lambda_coop",     type=float, default=1.0)

    # training
    p.add_argument("--epochs",          type=int,   default=150)
    p.add_argument("--val_split",       type=float, default=0.2)
    p.add_argument("--bs",              type=int,   default=64)
    p.add_argument("--init_lr",         type=float, default=1e-4)
    p.add_argument("--shuffle_dataset", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_cuda",        action="store_true")
    p.add_argument("--print_every",     type=int,   default=1)
    p.add_argument("--log_tensorboard", action=argparse.BooleanOptionalAction, default=True)

    # anomaly detection
    p.add_argument("--scale_scores",    action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_mov_av",      action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--gamma",           type=float, default=1.0)
    p.add_argument("--level",           type=float, default=0.90)
    p.add_argument("--q",               type=float, default=0.005)
    p.add_argument("--dynamic_pot",     action=argparse.BooleanOptionalAction, default=False)

    # attn
    p.add_argument("--analyze_attn",        action="store_true")
    p.add_argument("--attn_csv",            action="store_true")
    p.add_argument("--attn_csv_threshold",  type=float, default=0.0)
    p.add_argument("--attn_csv_abs",        action="store_true")

    p.add_argument("--seed",     type=int, default=2026)
    p.add_argument("--run_root", type=str, default="runs_PD3_featonly_coop")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Per-subject training
# ──────────────────────────────────────────────────────────────
def train_one_subject(args, subject, device, run_root, pair):
    processed_dir = Path(args.processed_dir)

    x_tr  = ensure_time_first(np.asarray(load_pkl(processed_dir/f"{subject}_train.pkl"), dtype=np.float32))
    x_te  = ensure_time_first(np.asarray(load_pkl(processed_dir/f"{subject}_test.pkl"),  dtype=np.float32))
    y_tr3 = ensure_label_3(load_pkl(processed_dir/f"{subject}_train_{args.label_suffix}.pkl"))
    y_te3 = ensure_label_3(load_pkl(processed_dir/f"{subject}_test_{args.label_suffix}.pkl"))

    li = PAIR_MAP[pair]["label_index"]
    ps = PAIR_MAP[pair]["persons"]

    x_tr, y_tr = downsample_pair(select_pair_features(x_tr, ps), y_tr3[:, li], args.downsample)
    x_te, y_te = downsample_pair(select_pair_features(x_te, ps), y_te3[:, li], args.downsample)

    if min(len(x_tr), len(x_te)) <= args.lookback:
        raise ValueError(f"[{subject}] too short: train={len(x_tr)} test={len(x_te)} lb={args.lookback}")

    n1 = int(y_tr.sum()); n0 = len(y_tr) - n1
    pos_w = float(n0) / max(n1, 1)
    print(f"  label0={n0}  label1={n1}  pos_weight={pos_w:.2f}")

    if args.normalize:
        x_tr, scaler = normalize_data(x_tr, scaler=None)
        x_te, _      = normalize_data(x_te, scaler=scaler)

    x_tr_t = torch.from_numpy(x_tr).float().to(device)
    x_te_t = torch.from_numpy(x_te).float().to(device)
    n_feat  = x_tr_t.shape[1]

    tr_loader, va_loader, te_loader = create_loaders(
        x_tr_t, y_tr, args.lookback, args.bs, args.val_split, args.shuffle_dataset,
        x_te_t, y_te,
    )

    model = MTAD_GAT_FeatOnly_Coop(
        n_features=n_feat, window_size=args.lookback, out_dim=n_feat,
        kernel_size=args.kernel_size, use_gatv2=args.use_gatv2,
        gat_heads_feat=2,
        gru_n_layers=args.gru_n_layers, gru_hid_dim=args.gru_hid_dim,
        fc_n_layers=args.fc_n_layers,   fc_hid_dim=args.fc_hid_dim,
        recon_d_model=args.recon_d_model, recon_nhead=args.recon_nhead,
        recon_num_layers=args.recon_num_layers, recon_dim_ff=args.recon_dim_ff,
        dropout=args.dropout, alpha=args.alpha,
        n_ch_per=N_CH_PER, coop_hidden=args.coop_hidden,
    ).to(device)

    run_id    = datetime.now().strftime("%y%m%d_%H%M%S")
    save_path = run_root / subject / run_id
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path/"logs").mkdir(parents=True, exist_ok=True)

    args_d = vars(args).copy(); args_d["pair"] = pair
    args_summary = json.dumps(args_d, indent=2)
    (save_path/"config.json").write_text(args_summary, encoding="utf-8")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    trainer = TrainerCoop(
        model=model, optimizer=optimizer,
        window_size=args.lookback, n_features=n_feat, n_ch_per=N_CH_PER,
        n_epochs=args.epochs, batch_size=args.bs, init_lr=args.init_lr,
        lambda_inter=args.lambda_inter, lambda_coop=args.lambda_coop,
        pos_weight=pos_w, use_cuda=args.use_cuda,
        dload=str(save_path), log_dir=str(save_path/"logs"),
        print_every=args.print_every, log_tensorboard=args.log_tensorboard,
        args_summary=args_summary,
    )

    trainer.fit(tr_loader, va_loader)
    plot_losses(trainer.losses, save_path=str(save_path), plot=False)

    mp = save_path / "models.pt"
    if mp.exists():
        model.load_state_dict(torch.load(mp, map_location=device))

    # Anomaly detection evaluation
    adapter = FeatOnlyCoopAdapter(model)
    pred_args = {
        "dataset": "PD3_PAIR", "target_dims": None,
        "scale_scores": args.scale_scores, "level": args.level,
        "q": args.q, "dynamic_pot": args.dynamic_pot,
        "use_mov_av": args.use_mov_av, "gamma": args.gamma,
        "reg_level": 1, "save_path": str(save_path),
    }
    predictor = Predictor(adapter, args.lookback, n_feat, pred_args)
    label_eval = y_te[args.lookback:] if y_te is not None else None
    predictor.predict_anomalies(x_tr_t.cpu(), x_te_t.cpu(), label_eval)

    # Attention analysis
    if (args.analyze_attn or args.attn_csv) and y_te is not None:
        attn_dir = save_path / "attn"
        attn_dir.mkdir(parents=True, exist_ok=True)

        y_te_np     = np.asarray(y_te, dtype=np.int64)
        attn_ds     = SlidingWindowLabelDataset(x_te_t.cpu(), y_te_np, args.lookback)
        attn_loader = DataLoader(attn_ds, args.bs, shuffle=False)

        A0f, A1f, dAf, _, _ = compute_mean_attn_by_label(model, attn_loader, device)

        for name, arr in [("A_feat_label0", A0f), ("A_feat_label1", A1f), ("dA_feat_1minus0", dAf)]:
            np_arr = arr.detach().cpu().numpy()
            np.save(attn_dir/f"{name}.npy", np_arr)
            savemat(str(attn_dir/f"{name}.mat"), {name: np_arr})

        print(f"[ATTN] saved to {attn_dir}")

        if args.attn_csv:
            for name, arr in [("A_feat_label0", A0f), ("A_feat_label1", A1f), ("dA_feat_1minus0", dAf)]:
                save_attn_edges_csv(arr, attn_dir/f"{name}.csv",
                                    threshold=args.attn_csv_threshold,
                                    use_abs=args.attn_csv_abs)

        inter0 = A0f[:N_CH_PER, N_CH_PER:].mean().item()
        inter1 = A1f[:N_CH_PER, N_CH_PER:].mean().item()
        intra0 = (A0f[:N_CH_PER,:N_CH_PER].mean().item() + A0f[N_CH_PER:,N_CH_PER:].mean().item()) / 2
        print(f"  A_feat inter  label0={inter0:.4f}  label1={inter1:.4f}  dA={inter1-inter0:+.5f}")
        print(f"  A_feat intra  label0={intra0:.4f}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda:0" if args.use_cuda and torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Lookback] {args.lookback}  [lambda_inter] {args.lambda_inter}  [lambda_coop] {args.lambda_coop}")
    print(f"[Temporal GAT] DISABLED  (Feature GAT only)")

    processed_dir = Path(args.processed_dir)
    if not processed_dir.exists():
        raise FileNotFoundError(f"Not found: {processed_dir}")

    if args.subject_range.strip():
        parts = [p.strip() for p in args.subject_range.split(",")]
        start, end = int(parts[0]), int(parts[1])
        sp = [p.strip() for p in args.sub_range.split(",")] if args.sub_range.strip() else ["1","1"]
        subjects = [f"machine-{i}-{j}" for i in range(start, end+1) for j in range(int(sp[0]), int(sp[1])+1)]
    elif args.subjects.strip():
        subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    else:
        subjects = discover_subjects(processed_dir)

    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()] if args.pairs.strip() else [args.pair]

    print(f"[Subjects] {subjects}")
    for pair in pairs:
        run_root = Path(args.run_root) / f"pair{pair}_lb{args.lookback}_ds{args.downsample}_seed{args.seed}"
        run_root.mkdir(parents=True, exist_ok=True)
        print(f"\n[RunRoot] {run_root}  pair={pair}")

        for subj in subjects:
            print("\n" + "="*70)
            print(f"[RUN] {subj}  pair={pair}")
            print("="*70)
            try:
                train_one_subject(args, subj, device, run_root, pair)
            except Exception as e:
                print(f"[ERROR] {subj} pair{pair}: {e}")
                import traceback; traceback.print_exc()

    print("\n[DONE]")


if __name__ == "__main__":
    main()
