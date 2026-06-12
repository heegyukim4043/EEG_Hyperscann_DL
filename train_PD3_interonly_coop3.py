# train_PD3_interonly_coop3.py
"""
3-Person Unified Inter-brain GAT 학습 스크립트
===============================================
pair를 분리하지 않고 3명 피험자 57채널을 통합 학습.
CoopHead가 pair12/13/23 3개 레이블을 동시에 예측.

Usage:
    python train_PD3_interonly_coop3.py \
        --processed_dir datasets/PD3/processed \
        --subject_range 4,11 --sub_range 2,4 \
        --use_cuda --downsample 2 --lookback 300 \
        --lambda_coop 1.0 --epochs 200

    # 특정 subject 지정
    python train_PD3_interonly_coop3.py \
        --subjects machine-4-2,machine-4-3 \
        --use_cuda --downsample 2 --lookback 300
"""

import argparse
import json
import pickle
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from scipy.io import savemat
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    matthews_corrcoef, precision_recall_curve, balanced_accuracy_score,
)

from utils_PD import normalize_data
try:
    from utils_PD import plot_losses
except ImportError:
    def plot_losses(losses, save_path=None, plot=False):
        if save_path:
            with open(Path(save_path) / "losses.json", "w") as f:
                json.dump(losses, f)

from training_coop import TrainerCoop
from prediction import Predictor
from mtad_gat_interonly_coop3 import MTAD_GAT_InterOnly_Coop3

N_CH_PER  = 19
N_PERSONS = 3
N_FEAT    = N_CH_PER * N_PERSONS   # 57
PAIR_ORDER = ["12", "13", "23"]    # coop_logits[:, 0/1/2]


# ── helpers ────────────────────────────────────────────────────────────────────

def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_pkl(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        for k in ["data", "x", "X", "arr", "array"]:
            if k in obj:
                return obj[k]
    return obj


def ensure_time_first(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2 and x.shape[0] < x.shape[1] and x.shape[1] > 100:
        return x.T
    return x


def ensure_label_3col(y):
    """Return [T, 3] float32 label array."""
    y = np.asarray(y)
    y = ensure_time_first(y) if y.ndim == 2 else y
    if y.ndim == 1:
        raise ValueError(f"Expected [T,3] labels, got {y.shape}")
    if y.shape[1] != 3:
        raise ValueError(f"Expected 3 label columns (pair12/13/23), got {y.shape}")
    return y.astype(np.float32)


def downsample(x, y, ds):
    if ds <= 1:
        T = min(len(x), len(y)); return x[:T], y[:T]
    x_d, y_d = x[::ds], y[::ds]
    T = min(len(x_d), len(y_d))
    return x_d[:T], y_d[:T]


def discover_subjects(processed_dir):
    return sorted({p.name.split("_train.pkl")[0]
                   for p in processed_dir.glob("*_train.pkl")})


# ── Dataset (sliding window, multi-label) ─────────────────────────────────────

class SlidingWindow3Dataset(Dataset):
    """
    x      : [T, 57]  tensor (on GPU or CPU)
    y_coop : [T, 3]   numpy float32  (pair12, pair13, pair23)
    """
    def __init__(self, x: torch.Tensor, y_coop: np.ndarray, window: int):
        self.x = x
        self.y = torch.from_numpy(y_coop)   # [T, 3]
        self.W = window

    def __len__(self):
        return len(self.x) - self.W

    def __getitem__(self, i):
        return self.x[i:i + self.W], self.x[i + self.W], self.y[i + self.W]


def create_loaders(x, y, window, bs, val_split, shuffle, x_te=None, y_te=None):
    ds = SlidingWindow3Dataset(x, y, window)
    n = len(ds)
    idx = list(range(n))
    split = int(np.floor(val_split * n))
    if shuffle:
        np.random.shuffle(idx)
    tr_idx, va_idx = idx[split:], idx[:split]
    # drop_last=True: keeps batch size constant → DGL graph cache 안정
    tr = DataLoader(ds, bs, sampler=SubsetRandomSampler(tr_idx), drop_last=True)
    va = DataLoader(ds, bs, sampler=SubsetRandomSampler(va_idx), drop_last=True)
    te = None
    if x_te is not None:
        te_ds = SlidingWindow3Dataset(x_te, y_te, window)
        te = DataLoader(te_ds, bs, shuffle=False, drop_last=False)
    print(f"  train={len(tr_idx)}  val={len(va_idx)}"
          + (f"  test={len(te_ds)}" if te else ""))
    return tr, va, te


# ── Predictor adapter ─────────────────────────────────────────────────────────

class Coop3Adapter(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, x):
        preds, recons, _, _ = self.model(x)
        return preds, recons


# ── CoopHead evaluation (per pair + aggregate) ─────────────────────────────────

def _collect_logits_labels(model, loader, device):
    """Run loader through model, return (logits [N,3], labels [N,3]) numpy arrays."""
    logits_list, label_list = [], []
    with torch.no_grad():
        for xw, _, y in loader:
            xw = xw.to(device)
            _, _, logits, _ = model(xw)
            logits_list.append(logits.cpu().float())
            label_list.append(y.float())
    return (torch.cat(logits_list).numpy(),
            torch.cat(label_list).numpy())


@torch.no_grad()
def eval_coop_head3(model, loader, device, val_loader=None) -> dict:
    """
    val_loader가 있으면 validation set에서 pair별 optimal threshold를 구하고
    그 threshold를 test set 평가에 적용 (더 공정한 평가).
    없으면 기존처럼 test set 자체에서 threshold 탐색.
    """
    model.eval()
    logits, labels = _collect_logits_labels(model, loader, device)

    # val-based threshold
    val_thresholds = {}
    if val_loader is not None:
        v_logits, v_labels = _collect_logits_labels(model, val_loader, device)
        for i, pair in enumerate(PAIR_ORDER):
            v_prob = 1.0 / (1.0 + np.exp(-v_logits[:, i]))
            v_y    = v_labels[:, i].astype(int)
            if len(np.unique(v_y)) >= 2:
                prec, rec, threshs = precision_recall_curve(v_y, v_prob)
                f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
                val_thresholds[pair] = float(threshs[int(np.argmax(f1))])
            else:
                val_thresholds[pair] = 0.5

    results = {}
    for i, pair in enumerate(PAIR_ORDER):
        proba = 1.0 / (1.0 + np.exp(-logits[:, i]))
        y_i   = labels[:, i].astype(int)
        if len(np.unique(y_i)) < 2:
            results[f"pair{pair}_auprc"]    = float("nan")
            results[f"pair{pair}_auroc"]    = float("nan")
            results[f"pair{pair}_mcc"]      = float("nan")
            results[f"pair{pair}_f1_opt"]   = float("nan")
            results[f"pair{pair}_pos_rate"] = float(np.mean(y_i))
            results[f"pair{pair}_thresh_src"] = "none"
            continue

        if pair in val_thresholds:
            # val-derived threshold → apply directly to test
            thr      = val_thresholds[pair]
            pred_opt = (proba >= thr).astype(int)
            prec_val = rec_val = np.nan
            f1_val   = np.nan
            thresh_src = "val"
        else:
            # test-internal threshold search (fallback)
            prec_c, rec_c, threshs = precision_recall_curve(y_i, proba)
            f1_c   = 2 * prec_c[:-1] * rec_c[:-1] / np.maximum(prec_c[:-1] + rec_c[:-1], 1e-9)
            best   = int(np.argmax(f1_c))
            thr    = float(threshs[best])
            pred_opt   = (proba >= thr).astype(int)
            f1_val     = float(f1_c[best])
            thresh_src = "test"

        f1_at_thr  = float(2 * precision_recall_curve(y_i, proba)[0][0]  # just use sklearn
                           ) if False else float("nan")  # recompute below
        # recompute f1 at chosen threshold properly
        tp = int(((pred_opt == 1) & (y_i == 1)).sum())
        fp = int(((pred_opt == 1) & (y_i == 0)).sum())
        fn = int(((pred_opt == 0) & (y_i == 1)).sum())
        f1_at_thr = 2 * tp / max(2 * tp + fp + fn, 1)

        results[f"pair{pair}_auprc"]      = float(average_precision_score(y_i, proba))
        results[f"pair{pair}_auroc"]      = float(roc_auc_score(y_i, proba))
        results[f"pair{pair}_mcc"]        = float(matthews_corrcoef(y_i, pred_opt))
        results[f"pair{pair}_bal_acc"]    = float(balanced_accuracy_score(y_i, pred_opt))
        results[f"pair{pair}_f1_opt"]     = f1_at_thr
        results[f"pair{pair}_thresh"]     = thr
        results[f"pair{pair}_thresh_src"] = thresh_src
        results[f"pair{pair}_pos_rate"]   = float(np.mean(y_i))

    # aggregate
    auprc_vals = [results[f"pair{p}_auprc"] for p in PAIR_ORDER
                  if not np.isnan(results.get(f"pair{p}_auprc", float("nan")))]
    results["mean_auprc"] = float(np.mean(auprc_vals)) if auprc_vals else float("nan")
    results["mean_mcc"]   = float(np.nanmean([results.get(f"pair{p}_mcc", float("nan"))
                                               for p in PAIR_ORDER]))
    results["val_thresh_used"] = bool(val_thresholds)
    return results


# ── Attention analysis ─────────────────────────────────────────────────────────

def _find_inter3_gat(model):
    for m in model.modules():
        if m.__class__.__name__ == "DGLInter3GAT":
            return m
    return None


@torch.no_grad()
def compute_attn_by_label(model, loader, device):
    """Returns mean A_feat for label0/label1 per pair."""
    model.eval()
    gat = _find_inter3_gat(model)
    # accumulate per pair
    pair_sums = {p: {0: None, 1: None} for p in PAIR_ORDER}
    pair_ns   = {p: {0: 0,    1: 0}    for p in PAIR_ORDER}

    for xw, _, y in loader:
        xw = xw.to(device)
        y  = y.to(device)   # [B, 3]
        _, A = gat(xw, return_attn=True)   # [B, 57, 57]
        C = N_CH_PER
        blocks = {
            "12": A[:, :C,      C:2*C],
            "13": A[:, :C,      2*C:3*C],
            "23": A[:, C:2*C,   2*C:3*C],
        }
        for pi, pair in enumerate(PAIR_ORDER):
            blk = blocks[pair]   # [B, 19, 19]
            y_p = y[:, pi].long()
            for lbl in (0, 1):
                mask = (y_p == lbl)
                if mask.any():
                    s = blk[mask].sum(0).cpu()
                    pair_sums[pair][lbl] = (s if pair_sums[pair][lbl] is None
                                            else pair_sums[pair][lbl] + s)
                    pair_ns[pair][lbl] += mask.sum().item()

    zeros = torch.zeros(N_CH_PER, N_CH_PER)
    out = {}
    for pair in PAIR_ORDER:
        A0 = (pair_sums[pair][0] / max(pair_ns[pair][0], 1)
              if pair_sums[pair][0] is not None else zeros)
        A1 = (pair_sums[pair][1] / max(pair_ns[pair][1], 1)
              if pair_sums[pair][1] is not None else zeros.clone())
        out[pair] = {"A0": A0, "A1": A1, "dA": A1 - A0}
    return out


# ── Training loss: multi-label BCE with per-pair pos_weight ───────────────────

class MultiLabelCoopLoss(nn.Module):
    """
    BCE (optionally + Focal) loss per pair with individual pos_weights.

    focal_gamma > 0 → Focal loss:  FL = (1 - pt)^gamma * BCE
    focal_gamma = 0 → 표준 BCE (기본)
    """
    def __init__(self, pos_weights: torch.Tensor, focal_gamma: float = 0.0):
        super().__init__()
        self.register_buffer("pos_weights", pos_weights)
        self.focal_gamma = focal_gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for i in range(3):
            bce = nn.functional.binary_cross_entropy_with_logits(
                logits[:, i], targets[:, i],
                pos_weight=self.pos_weights[i:i+1],
                reduction="none",
            )
            if self.focal_gamma > 0:
                prob = torch.sigmoid(logits[:, i])
                pt   = prob * targets[:, i] + (1 - prob) * (1 - targets[:, i])
                bce  = ((1 - pt) ** self.focal_gamma * bce).mean()
            else:
                bce = bce.mean()
            loss = loss + bce
        return loss / 3.0


# ── Per-subject training ───────────────────────────────────────────────────────

def train_one_subject(args, subject, device, run_root):
    proc = Path(args.processed_dir)

    # load full 57-channel data
    x_tr = ensure_time_first(np.asarray(load_pkl(proc / f"{subject}_train.pkl"), dtype=np.float32))
    x_te = ensure_time_first(np.asarray(load_pkl(proc / f"{subject}_test.pkl"),  dtype=np.float32))
    y_tr = ensure_label_3col(load_pkl(proc / f"{subject}_train_{args.label_suffix}.pkl"))
    y_te = ensure_label_3col(load_pkl(proc / f"{subject}_test_{args.label_suffix}.pkl"))

    if x_tr.shape[1] != N_FEAT:
        raise ValueError(f"Expected {N_FEAT} features, got {x_tr.shape[1]}")

    x_tr, y_tr = downsample(x_tr, y_tr, args.downsample)
    x_te, y_te = downsample(x_te, y_te, args.downsample)

    if min(len(x_tr), len(x_te)) <= args.lookback:
        raise ValueError(f"Too short: train={len(x_tr)} test={len(x_te)}")

    # per-pair pos_weight for loss
    pos_weights = []
    for i in range(3):
        n1 = int(y_tr[:, i].sum()); n0 = len(y_tr) - n1
        pw = float(n0) / max(n1, 1)
        pos_weights.append(pw)
        print(f"  pair{PAIR_ORDER[i]}: label0={n0}  label1={n1}  pos_weight={pw:.2f}")
    pos_w_tensor = torch.tensor(pos_weights, dtype=torch.float32)

    if args.normalize:
        x_tr, scaler = normalize_data(x_tr, scaler=None)
        x_te, _      = normalize_data(x_te, scaler=scaler)

    x_tr_t = torch.from_numpy(x_tr).float().to(device)
    x_te_t = torch.from_numpy(x_te).float().to(device)

    tr_loader, va_loader, te_loader = create_loaders(
        x_tr_t, y_tr, args.lookback, args.bs, args.val_split, args.shuffle_dataset,
        x_te_t, y_te,
    )

    # model
    model = MTAD_GAT_InterOnly_Coop3(
        n_features=N_FEAT, window_size=args.lookback, out_dim=N_FEAT,
        kernel_size=args.kernel_size, use_gatv2=args.use_gatv2,
        gat_heads_feat=2,
        gru_n_layers=args.gru_n_layers,   gru_hid_dim=args.gru_hid_dim,
        fc_n_layers=args.fc_n_layers,     fc_hid_dim=args.fc_hid_dim,
        recon_d_model=args.recon_d_model, recon_nhead=args.recon_nhead,
        recon_num_layers=args.recon_num_layers, recon_dim_ff=args.recon_dim_ff,
        dropout=args.dropout, alpha=args.alpha,
        n_ch_per=N_CH_PER, coop_hidden=args.coop_hidden,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params={n_params:,}")

    # run directory
    run_id    = datetime.now().strftime("%y%m%d_%H%M%S")
    save_path = run_root / subject / run_id
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "logs").mkdir(exist_ok=True)

    args_d = vars(args).copy()
    args_summary = json.dumps(args_d, indent=2)
    (save_path / "config.json").write_text(args_summary, encoding="utf-8")

    # trainer — override coop_criterion with multi-label loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    trainer = TrainerCoop(
        model=model, optimizer=optimizer,
        window_size=args.lookback, n_features=N_FEAT, n_ch_per=N_CH_PER,
        n_epochs=args.epochs, batch_size=args.bs, init_lr=args.init_lr,
        lambda_inter=0.0,
        lambda_coop=args.lambda_coop,
        pos_weight=pos_weights[0],
        use_cuda=args.use_cuda,
        dload=str(save_path), log_dir=str(save_path / "logs"),
        print_every=args.print_every, log_tensorboard=args.log_tensorboard,
        args_summary=args_summary,
        patience=args.patience,
        min_delta=args.min_delta,
        use_amp=args.use_amp,
    )
    trainer.coop_criterion = MultiLabelCoopLoss(
        pos_w_tensor.to(device), focal_gamma=args.focal_gamma
    )

    trainer.fit(tr_loader, va_loader)
    try:
        plot_losses(trainer.losses, save_path=str(save_path), plot=False)
    except Exception:
        pass

    mp = save_path / "models.pt"
    if mp.exists():
        model.load_state_dict(torch.load(mp, map_location=device))

    # anomaly detection evaluation (3인 57채널 전체)
    adapter   = Coop3Adapter(model)
    pred_args = {
        "dataset": "PD3_UNIFIED", "target_dims": None,
        "scale_scores": args.scale_scores, "level": args.level,
        "q": args.q, "dynamic_pot": args.dynamic_pot,
        "use_mov_av": args.use_mov_av, "gamma": args.gamma,
        "reg_level": 1, "save_path": str(save_path),
    }
    # anomaly label: any pair cooperating = 1
    y_te_any = (y_te.sum(axis=1) > 0).astype(np.float32)
    label_eval = y_te_any[args.lookback:]
    Predictor(adapter, args.lookback, N_FEAT, pred_args).predict_anomalies(
        x_tr_t.cpu(), x_te_t.cpu(), label_eval
    )

    # CoopHead evaluation (val loader used for threshold tuning)
    if te_loader is not None:
        coop_metrics = eval_coop_head3(model, te_loader, device,
                                       val_loader=va_loader)
        (save_path / "coop_eval.json").write_text(
            json.dumps(coop_metrics, indent=2), encoding="utf-8"
        )
        thr_src = "val" if coop_metrics.get("val_thresh_used") else "test"
        for pair in PAIR_ORDER:
            au  = coop_metrics.get(f"pair{pair}_auprc", float("nan"))
            mc  = coop_metrics.get(f"pair{pair}_mcc",   float("nan"))
            f1  = coop_metrics.get(f"pair{pair}_f1_opt", float("nan"))
            thr = coop_metrics.get(f"pair{pair}_thresh", float("nan"))
            print(f"  [coop] pair{pair}  AUPRC={au:.4f}  MCC={mc:.4f}  "
                  f"F1={f1:.4f}  thr={thr:.3f}({thr_src})")
        print(f"  [coop] mean_AUPRC={coop_metrics.get('mean_auprc', float('nan')):.4f}")

    # Attention analysis
    if args.analyze_attn:
        attn_dir = save_path / "attn"
        attn_dir.mkdir(exist_ok=True)
        y_te_np = y_te.astype(np.int64)   # [T, 3]
        attn_ds = SlidingWindow3Dataset(x_te_t.cpu(), y_te_np.astype(np.float32), args.lookback)
        attn_loader = DataLoader(attn_ds, args.bs, shuffle=False)
        pair_attns = compute_attn_by_label(model, attn_loader, device)
        for pair, d in pair_attns.items():
            for name, arr in [("A0", d["A0"]), ("A1", d["A1"]), ("dA", d["dA"])]:
                np_arr = arr.numpy()
                fname  = f"pair{pair}_{name}"
                np.save(attn_dir / f"{fname}.npy", np_arr)
                savemat(str(attn_dir / f"{fname}.mat"), {fname: np_arr})
            print(f"  [attn] pair{pair}  inter0={d['A0'].mean():.4f}  "
                  f"inter1={d['A1'].mean():.4f}  dA={d['dA'].mean():+.5f}")
        print(f"  [attn] saved → {attn_dir}")


# ── Args ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="3-person unified inter-brain GAT trainer"
    )
    p.add_argument("--processed_dir",    type=str,   default="datasets/PD3/processed")
    p.add_argument("--subjects",         type=str,   default="")
    p.add_argument("--subject_range",    type=str,   default="")
    p.add_argument("--sub_range",        type=str,   default="")
    p.add_argument("--label_suffix",     type=str,   default="label_vec")
    p.add_argument("--downsample",       type=int,   default=2)
    p.add_argument("--normalize",        action=argparse.BooleanOptionalAction, default=True)

    # model  (우선순위2: 기본값 축소 → 학습 속도 개선)
    p.add_argument("--lookback",         type=int,   default=300)
    p.add_argument("--kernel_size",      type=int,   default=7)
    p.add_argument("--use_gatv2",        action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gru_n_layers",     type=int,   default=1)
    p.add_argument("--gru_hid_dim",      type=int,   default=96)   # 150 → 96
    p.add_argument("--fc_n_layers",      type=int,   default=1)
    p.add_argument("--fc_hid_dim",       type=int,   default=96)   # 150 → 96
    p.add_argument("--recon_d_model",    type=int,   default=64)
    p.add_argument("--recon_nhead",      type=int,   default=4)
    p.add_argument("--recon_num_layers", type=int,   default=1)
    p.add_argument("--recon_dim_ff",     type=int,   default=128)  # 256 → 128
    p.add_argument("--dropout",          type=float, default=0.25)
    p.add_argument("--alpha",            type=float, default=0.2)
    p.add_argument("--coop_hidden",      type=int,   default=64)

    p.add_argument("--lambda_coop",      type=float, default=1.0)

    # training
    p.add_argument("--epochs",           type=int,   default=200)
    p.add_argument("--val_split",        type=float, default=0.2)
    p.add_argument("--bs",               type=int,   default=64)
    p.add_argument("--init_lr",          type=float, default=1e-4)
    p.add_argument("--shuffle_dataset",  action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_cuda",         action="store_true")
    p.add_argument("--print_every",      type=int,   default=1)
    p.add_argument("--log_tensorboard",  action=argparse.BooleanOptionalAction, default=False)

    # 우선순위1: early stopping
    p.add_argument("--patience",         type=int,   default=30,
                   help="Early stopping patience (0=disabled)")
    p.add_argument("--min_delta",        type=float, default=1e-3,
                   help="Minimum val improvement to reset patience")

    # 우선순위2: mixed precision
    p.add_argument("--use_amp",          action="store_true",
                   help="Enable automatic mixed precision (FP16)")

    # 우선순위3: focal loss
    p.add_argument("--focal_gamma",      type=float, default=0.0,
                   help="Focal loss gamma (0=standard BCE, 2=typical focal)")

    # anomaly detection
    p.add_argument("--scale_scores",     action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_mov_av",       action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--gamma",            type=float, default=1.0)
    p.add_argument("--level",            type=float, default=0.90)
    p.add_argument("--q",                type=float, default=0.005)
    p.add_argument("--dynamic_pot",      action=argparse.BooleanOptionalAction, default=False)

    p.add_argument("--analyze_attn",     action="store_true")
    p.add_argument("--seed",             type=int,   default=2026)
    p.add_argument("--run_root",         type=str,   default="runs_PD3_interonly_coop3")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda:0" if args.use_cuda and torch.cuda.is_available() else "cpu")
    print(f"[Device]   {device}")
    print(f"[Model]    3-person unified InterOnly Coop (57ch → pair12/13/23)")
    print(f"[Lookback] {args.lookback}  [lambda_coop] {args.lambda_coop}")

    proc = Path(args.processed_dir)
    if not proc.exists():
        raise FileNotFoundError(proc)

    if args.subject_range.strip():
        parts = args.subject_range.split(",")
        s, e  = int(parts[0].strip()), int(parts[1].strip())
        sp    = args.sub_range.split(",") if args.sub_range.strip() else ["1","1"]
        subjects = [f"machine-{i}-{j}"
                    for i in range(s, e+1)
                    for j in range(int(sp[0].strip()), int(sp[1].strip())+1)]
    elif args.subjects.strip():
        subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    else:
        subjects = discover_subjects(proc)

    run_root = Path(args.run_root) / f"unified_lb{args.lookback}_ds{args.downsample}_seed{args.seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    print(f"[RunRoot]  {run_root}")
    print(f"[Subjects] {subjects}\n")

    for subj in subjects:
        print("=" * 68)
        print(f"[RUN] {subj}")
        print("=" * 68)
        try:
            train_one_subject(args, subj, device, run_root)
        except Exception as e:
            print(f"[ERROR] {subj}: {e}")
            import traceback; traceback.print_exc()
            if args.use_cuda:
                torch.cuda.empty_cache()

    print("\n[DONE]")


if __name__ == "__main__":
    main()
