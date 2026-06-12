# run_ablation.py
"""
Top-level Orchestrator (OpenHarness concept)
=============================================
Single entry point for all ablation experiments.

OpenHarness mapping:
  Engine   -> harness/agent.py  (SubjectAgent: full pipeline per subject)
  Memory   -> harness/state.py  (ExperimentState: JSON checkpoint)
  Swarm    -> harness/swarm.py  (Swarm: parallel/sequential coordination)
  Toolkit  -> train, eval, PLV compare (called inside agent.py)
  Govern.  -> --modes whitelist, --dry_run, --reset_errors

Usage examples:
  # Run all 6 ablation modes, subjects machine-2-x, pair 12
  python run_ablation.py \\
      --modes gatv2 edge_icoh edge_multi \\
      --subject_range 2,3 --sub_range 1,4 \\
      --pairs 12 --use_cuda --epochs 200

  # Resume after interruption (skips completed)
  python run_ablation.py --modes edge_icoh --subject_range 2,3 --sub_range 1,4

  # Parallel on 2 GPUs
  python run_ablation.py --modes none gatv2 edge_icoh \\
      --subject_range 2,3 --sub_range 1,4 \\
      --n_workers 2 --gpu_ids 0,1

  # Show current status only
  python run_ablation.py --status

  # Re-queue errored runs and retry
  python run_ablation.py --reset_errors \\
      --modes edge_icoh --subject_range 2,3 --sub_range 1,4

  # Dry run: show what would execute
  python run_ablation.py --dry_run \\
      --modes all --subject_range 2,3 --sub_range 1,4

  # New unified modes
  python run_ablation.py --modes dgcn filterbank dgcn_fb \\
      --subjects machine-10-1 --pairs 12 --use_cuda \\
      --fb_bands theta,alpha --fb_fusion attn

State file: runs_ablation/experiment_state.json
Results CSV: runs_ablation/ablation_results.csv
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from harness.state import ExperimentState
from harness.swarm import Swarm
from harness.reflector import Reflector

ALL_MODES = [
    "none",
    "gatv2",
    "edge_icoh",
    "edge_multi",
    "edge_topk10",
    "edge_topk20",
    "dgcn",
    "filterbank",
    "dgcn_fb",
]


# ── seed ──────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── subject helpers ───────────────────────────────────────────────────────────

def build_subjects(args) -> list:
    if args.subject_range.strip():
        parts = args.subject_range.split(",")
        start, end = int(parts[0].strip()), int(parts[1].strip())
        sp = args.sub_range.split(",") if args.sub_range.strip() else ["1", "1"]
        return [f"machine-{i}-{j}"
                for i in range(start, end + 1)
                for j in range(int(sp[0].strip()), int(sp[1].strip()) + 1)]
    elif args.subjects.strip():
        return [s.strip() for s in args.subjects.split(",") if s.strip()]
    else:
        # auto-discover from processed_dir
        proc = Path(args.processed_dir)
        return sorted({p.name.split("_train.pkl")[0]
                       for p in proc.glob("*_train.pkl")})


# ── args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="OpenHarness-style ablation orchestrator for InterOnly edge-aware GAT"
    )

    # ── what to run ─────────────────────────────────────────────────────────
    p.add_argument("--modes", nargs="+", default=["edge_icoh"],
                   help=f"Ablation modes. 'all' expands to {ALL_MODES}")
    p.add_argument("--pairs",          type=str, default="12",
                   help="Comma-separated pair IDs, e.g. '12' or '12,13'")
    p.add_argument("--subjects",       type=str, default="",
                   help="Explicit comma-separated subject IDs")
    p.add_argument("--subject_range",  type=str, default="",
                   help="e.g. '2,3'  -> machine-2-x .. machine-3-x")
    p.add_argument("--sub_range",      type=str, default="1,4",
                   help="Sub-index range, e.g. '1,4'")

    # ── harness behaviour ────────────────────────────────────────────────────
    p.add_argument("--status",       action="store_true",
                   help="Print experiment status and exit")
    p.add_argument("--dry_run",      action="store_true",
                   help="Show pending runs without executing")
    p.add_argument("--reset_errors", action="store_true",
                   help="Re-queue all errored runs as pending before starting")
    p.add_argument("--reset_running",action="store_true",
                   help="Re-queue stale 'running' entries (crashed processes)")
    p.add_argument("--write_csv",    action="store_true",
                   help="Write results CSV from current state and exit")
    p.add_argument("--n_workers",    type=int, default=1,
                   help="Parallel workers (1=sequential, N=multiprocessing)")
    p.add_argument("--gpu_ids",      type=str, default="0",
                   help="Comma-separated GPU IDs for workers, e.g. '0' or '0,1'")
    p.add_argument("--rounds",       type=int, default=1,
                   help="Number of Reflector feedback rounds (1=single run, N=auto loop)")

    # ── reflector thresholds ────────────────────────────────────────────────
    p.add_argument("--margin_auprc",  type=float, default=0.02,
                   help="Min AUPRC delta to consider a mode 'better' (R3/R4)")
    p.add_argument("--min_auprc",     type=float, default=0.35,
                   help="AUPRC below this triggers R2 (coop not learning)")
    p.add_argument("--min_pos_rate",  type=float, default=0.06,
                   help="pos_rate below this triggers R1 (class imbalance)")
    p.add_argument("--max_auprc_std", type=float, default=0.15,
                   help="AUPRC std above this triggers R6 (high variance)")
    p.add_argument("--min_pot_f1",    type=float, default=0.40,
                   help="POT-F1 below this triggers R7 (poor anomaly detection)")

    # ── paths ────────────────────────────────────────────────────────────────
    p.add_argument("--processed_dir", type=str, default="datasets/PD3/processed")
    p.add_argument("--plv_dir",       type=str, default="plv_analysis_nonoverlap/12")
    p.add_argument("--filterbank_dir", type=str, default="datasets/PD3/processed_fb")
    p.add_argument("--filterbank_suffix", type=str, default="fb")
    p.add_argument("--fb_bands", type=str, default="",
                   help="For filterbank modes: comma-separated band names, e.g. theta,alpha")
    p.add_argument("--fb_fusion", type=str, default="attn", choices=["mean", "attn"])
    p.add_argument("--run_root",      type=str, default="runs_ablation")
    p.add_argument("--state_file",    type=str, default="",
                   help="Custom path for experiment_state.json "
                        "(default: {run_root}/experiment_state.json)")
    p.add_argument("--label_suffix",  type=str, default="label_vec")

    # ── model ────────────────────────────────────────────────────────────────
    p.add_argument("--lookback",          type=int,   default=300)
    p.add_argument("--kernel_size",       type=int,   default=7)
    p.add_argument("--gru_n_layers",      type=int,   default=1)
    p.add_argument("--gru_hid_dim",       type=int,   default=150)
    p.add_argument("--fc_n_layers",       type=int,   default=1)
    p.add_argument("--fc_hid_dim",        type=int,   default=150)
    p.add_argument("--recon_d_model",     type=int,   default=64)
    p.add_argument("--recon_nhead",       type=int,   default=4)
    p.add_argument("--recon_num_layers",  type=int,   default=1)
    p.add_argument("--recon_dim_ff",      type=int,   default=256)
    p.add_argument("--dropout",           type=float, default=0.25)
    p.add_argument("--alpha",             type=float, default=0.2)
    p.add_argument("--coop_hidden",       type=int,   default=64)

    # ── training ─────────────────────────────────────────────────────────────
    p.add_argument("--epochs",            type=int,   default=200)
    p.add_argument("--bs",                type=int,   default=64)
    p.add_argument("--val_split",         type=float, default=0.2)
    p.add_argument("--init_lr",           type=float, default=1e-4)
    p.add_argument("--patience",          type=int,   default=30)
    p.add_argument("--min_delta",         type=float, default=1e-3)
    p.add_argument("--use_amp",           action="store_true")
    p.add_argument("--focal_gamma",       type=float, default=0.0)
    p.add_argument("--downsample",        type=int,   default=2)
    p.add_argument("--lambda_inter",      type=float, default=0.0)
    p.add_argument("--lambda_coop",       type=float, default=1.0)
    p.add_argument("--normalize",         action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shuffle_dataset",   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_cuda",          action="store_true")
    p.add_argument("--print_every",       type=int,   default=1)
    p.add_argument("--log_tensorboard",   action=argparse.BooleanOptionalAction, default=False)

    # ── anomaly detection ─────────────────────────────────────────────────────
    p.add_argument("--scale_scores",      action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_mov_av",        action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--gamma",             type=float, default=1.0)
    p.add_argument("--level",             type=float, default=0.90)
    p.add_argument("--q",                 type=float, default=0.005)
    p.add_argument("--dynamic_pot",       action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--skip_anomaly_eval", action="store_true")

    # DGCN
    p.add_argument("--dgcn_hidden_dim",   type=int,   default=64)
    p.add_argument("--dgcn_dropout",      type=float, default=0.10)
    p.add_argument("--dgcn_temperature",  type=float, default=1.0)
    p.add_argument("--decoder",           type=str,   default="transformer",
                   choices=["transformer", "snn_rnn"])
    p.add_argument("--snn_hidden_dim",    type=int,   default=128)
    p.add_argument("--snn_num_layers",    type=int,   default=1)
    p.add_argument("--snn_dropout",       type=float, default=0.10)
    p.add_argument("--snn_threshold",     type=float, default=1.0)
    p.add_argument("--snn_surrogate_beta", type=float, default=10.0)
    p.add_argument("--snn_learnable_decay",
                   action=argparse.BooleanOptionalAction, default=True)

    # ── analysis ──────────────────────────────────────────────────────────────
    p.add_argument("--analyze_attn",      action="store_true",
                   help="Compute and save mean A_feat by label")

    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)

    # ── expand 'all' shorthand ────────────────────────────────────────────
    modes = []
    for m in args.modes:
        if m == "all":
            modes.extend(ALL_MODES)
        else:
            if m not in ALL_MODES:
                print(f"[ERROR] Unknown mode '{m}'. Choose from {ALL_MODES}")
                sys.exit(1)
            modes.append(m)
    modes = list(dict.fromkeys(modes))   # deduplicate, preserve order

    pairs    = [p.strip() for p in args.pairs.split(",") if p.strip()]
    subjects = build_subjects(args)
    gpu_ids  = [int(g.strip()) for g in args.gpu_ids.split(",") if g.strip()]

    state_path = (args.state_file.strip()
                  or str(Path(args.run_root) / "experiment_state.json"))

    print(f"[Orchestrator] modes={modes}")
    print(f"               pairs={pairs}")
    print(f"               subjects={subjects}")
    print(f"               state={state_path}")

    state = ExperimentState(state_path)

    # ── admin commands (no training) ──────────────────────────────────────
    if args.status:
        state.register(modes, pairs, subjects)
        state.print_summary()
        pending = state.pending_list()
        if pending:
            print(f"\nPending runs ({len(pending)}):")
            for mode, pair, subj in pending[:20]:
                print(f"  {mode:20s}  pair={pair}  {subj}")
            if len(pending) > 20:
                print(f"  ... and {len(pending)-20} more")
        return

    if args.write_csv:
        swarm = Swarm(
            base_cfg={}, modes=modes, pairs=pairs, subjects=subjects,
            state_path=state_path,
        )
        swarm.write_results_csv()
        return

    if args.reset_errors:
        state.reset_errors()
        print("[Orchestrator] Errored runs re-queued as pending.")

    if args.reset_running:
        state.reset_running()
        print("[Orchestrator] Stale 'running' entries re-queued as pending.")

    # ── build base_cfg ────────────────────────────────────────────────────
    base_cfg = {
        # paths
        "processed_dir":  args.processed_dir,
        "plv_dir":        args.plv_dir,
        "filterbank_dir": args.filterbank_dir,
        "filterbank_suffix": args.filterbank_suffix,
        "fb_bands":       args.fb_bands,
        "fb_fusion":      args.fb_fusion,
        "run_root":       args.run_root,
        "label_suffix":   args.label_suffix,
        # model
        "lookback":           args.lookback,
        "kernel_size":        args.kernel_size,
        "gru_n_layers":       args.gru_n_layers,
        "gru_hid_dim":        args.gru_hid_dim,
        "fc_n_layers":        args.fc_n_layers,
        "fc_hid_dim":         args.fc_hid_dim,
        "recon_d_model":      args.recon_d_model,
        "recon_nhead":        args.recon_nhead,
        "recon_num_layers":   args.recon_num_layers,
        "recon_dim_ff":       args.recon_dim_ff,
        "dropout":            args.dropout,
        "alpha":              args.alpha,
        "coop_hidden":        args.coop_hidden,
        # training
        "epochs":             args.epochs,
        "bs":                 args.bs,
        "val_split":          args.val_split,
        "init_lr":            args.init_lr,
        "patience":           args.patience,
        "min_delta":          args.min_delta,
        "use_amp":            args.use_amp,
        "focal_gamma":        args.focal_gamma,
        "downsample":         args.downsample,
        "lambda_inter":       args.lambda_inter,
        "lambda_coop":        args.lambda_coop,
        "normalize":          args.normalize,
        "shuffle_dataset":    args.shuffle_dataset,
        "use_cuda":           args.use_cuda,
        "print_every":        args.print_every,
        "log_tensorboard":    args.log_tensorboard,
        "seed":               args.seed,
        # anomaly detection
        "scale_scores":       args.scale_scores,
        "use_mov_av":         args.use_mov_av,
        "gamma":              args.gamma,
        "level":              args.level,
        "q":                  args.q,
        "dynamic_pot":        args.dynamic_pot,
        "skip_anomaly_eval":  args.skip_anomaly_eval,
        # dgcn/filterbank
        "dgcn_hidden_dim":    args.dgcn_hidden_dim,
        "dgcn_dropout":       args.dgcn_dropout,
        "dgcn_temperature":   args.dgcn_temperature,
        "decoder":            args.decoder,
        "snn_hidden_dim":     args.snn_hidden_dim,
        "snn_num_layers":     args.snn_num_layers,
        "snn_dropout":        args.snn_dropout,
        "snn_threshold":      args.snn_threshold,
        "snn_surrogate_beta": args.snn_surrogate_beta,
        "snn_learnable_decay": args.snn_learnable_decay,
        # analysis
        "analyze_attn":       args.analyze_attn,
    }

    # ── dry run ───────────────────────────────────────────────────────────
    if args.dry_run:
        state.register(modes, pairs, subjects)
        pending = state.pending_list()
        print(f"\n[DryRun] Would execute {len(pending)} runs:")
        for mode, pair, subj in pending:
            print(f"  {mode:20s}  pair={pair}  {subj}")
        return

    # ── build reflector ───────────────────────────────────────────────────
    reflector = Reflector(
        margin_auprc  = args.margin_auprc,
        min_auprc     = args.min_auprc,
        min_pos_rate  = args.min_pos_rate,
        max_auprc_std = args.max_auprc_std,
        min_pot_f1    = args.min_pot_f1,
    )

    # ── launch swarm ──────────────────────────────────────────────────────
    swarm = Swarm(
        base_cfg=base_cfg,
        modes=modes,
        pairs=pairs,
        subjects=subjects,
        state_path=state_path,
        n_workers=args.n_workers,
        gpu_ids=gpu_ids,
        reflector=reflector,
    )

    if args.rounds > 1:
        swarm.run_rounds(max_rounds=args.rounds)
    else:
        swarm.run()


if __name__ == "__main__":
    # required for multiprocessing on Windows
    mp_ctx = __import__("multiprocessing")
    mp_ctx.freeze_support()
    main()
