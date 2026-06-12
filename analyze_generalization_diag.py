import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


PAIR_ORDER = ["12", "13", "23"]


def load_pkl(path: Path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        for k in ["data", "x", "X", "arr", "array"]:
            if k in obj:
                return obj[k]
    return obj


def ensure_label_3col(y):
    y = np.asarray(y)
    if y.ndim == 1:
        raise ValueError(f"Expected [T,3] label array, got {y.shape}")
    if y.shape[0] < y.shape[1] and y.shape[1] == 3:
        y = y.T
    if y.shape[1] != 3:
        raise ValueError(f"Expected 3 label columns, got {y.shape}")
    return y.astype(np.float32)


def select_run_for_subject(subj_dir: Path):
    runs = [d for d in subj_dir.iterdir() if d.is_dir()]
    runs.sort(key=lambda x: x.name, reverse=True)
    for r in runs:
        cfg = r / "config.json"
        if not cfg.exists():
            continue
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
        except Exception:
            continue
        if c.get("decoder") == "transformer" and c.get("sync_prior_enabled", False):
            return r
    return None


def group_from_pos_rate(p):
    if p < 0.05:
        return "Low(<5%)"
    if p <= 0.20:
        return "Mid(5-20%)"
    return "High(>20%)"


def corr_safe(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    x = x[ok]
    y = y[ok]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_root", type=str, default="runs_PD3_interonly_coop3_dgcn_fb/unified_lb300_ds2_seed2026")
    p.add_argument("--processed_dir", type=str, default="datasets/PD3/processed")
    p.add_argument("--label_suffix", type=str, default="label_vec")
    p.add_argument("--out_csv", type=str, default="generalization_diagnostics.csv")
    p.add_argument("--out_md", type=str, default="GENERALIZATION_DIAGNOSTICS.md")
    args = p.parse_args()

    run_root = Path(args.run_root)
    processed = Path(args.processed_dir)
    rows = []

    subjects = sorted([d for d in run_root.glob("machine-*") if d.is_dir()])
    for sdir in subjects:
        subj = sdir.name
        run = select_run_for_subject(sdir)
        if run is None:
            continue
        coop_path = run / "coop_eval.json"
        if not coop_path.exists():
            continue
        try:
            coop = json.loads(coop_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        y = ensure_label_3col(load_pkl(processed / f"{subj}_train_{args.label_suffix}.pkl"))
        pos_rates = y.mean(axis=0)

        row = {
            "subject": subj,
            "run_dir": str(run),
            "mean_auprc": float(coop.get("mean_auprc", np.nan)),
            "mean_mcc": float(coop.get("mean_mcc", np.nan)),
            "pos_rate_mean": float(np.mean(pos_rates)),
            "pos_rate_pair12": float(pos_rates[0]),
            "pos_rate_pair13": float(pos_rates[1]),
            "pos_rate_pair23": float(pos_rates[2]),
            "pair12_auprc": float(coop.get("pair12_auprc", np.nan)),
            "pair13_auprc": float(coop.get("pair13_auprc", np.nan)),
            "pair23_auprc": float(coop.get("pair23_auprc", np.nan)),
        }
        row["group"] = group_from_pos_rate(row["pos_rate_mean"])
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("mean_auprc", ascending=True).reset_index(drop=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    lines = []
    lines.append("# Generalization Diagnostics")
    lines.append("")
    lines.append(f"- Subjects analyzed: {len(df)}")
    lines.append(f"- Run root: `{run_root}`")
    lines.append("")
    if len(df) > 0:
        df_eval = df[np.isfinite(df["mean_auprc"])].copy()
        c_all = corr_safe(df_eval["pos_rate_mean"], df_eval["mean_auprc"])
        c12 = corr_safe(df["pos_rate_pair12"], df["pair12_auprc"])
        c13 = corr_safe(df["pos_rate_pair13"], df["pair13_auprc"])
        c23 = corr_safe(df["pos_rate_pair23"], df["pair23_auprc"])
        lines.append("## Correlation")
        lines.append("")
        lines.append(f"- pos_rate_mean vs mean_AUPRC: **r={c_all:.4f}**")
        lines.append(f"- pair12 pos_rate vs pair12 AUPRC: **r={c12:.4f}**")
        lines.append(f"- pair13 pos_rate vs pair13 AUPRC: **r={c13:.4f}**")
        lines.append(f"- pair23 pos_rate vs pair23 AUPRC: **r={c23:.4f}**")
        lines.append("")

        lines.append("## Group Summary")
        lines.append("")
        gdf = (
            df_eval.groupby("group", dropna=False)
            .agg(
                n=("subject", "count"),
                mean_auprc=("mean_auprc", "mean"),
                std_auprc=("mean_auprc", "std"),
                mean_pos_rate=("pos_rate_mean", "mean"),
            )
            .reset_index()
        )
        lines.append("| group | n | mean_AUPRC | std_AUPRC | mean_pos_rate |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in gdf.iterrows():
            std = 0.0 if (not np.isfinite(r["std_auprc"])) else float(r["std_auprc"])
            lines.append(
                f"| {r['group']} | {int(r['n'])} | {float(r['mean_auprc']):.4f} | {std:.4f} | {float(r['mean_pos_rate']):.4f} |"
            )
        lines.append("")

        best = df_eval.sort_values("mean_auprc").iloc[-1]
        worst = df_eval.sort_values("mean_auprc").iloc[0]
        lines.append("## Extremes")
        lines.append("")
        lines.append(
            f"- Best: `{best['subject']}` mean_AUPRC={best['mean_auprc']:.4f}, pos_rate_mean={best['pos_rate_mean']:.4f}, group={best['group']}"
        )
        lines.append(
            f"- Worst: `{worst['subject']}` mean_AUPRC={worst['mean_auprc']:.4f}, pos_rate_mean={worst['pos_rate_mean']:.4f}, group={worst['group']}"
        )
        lines.append("")
        lines.append("## Bottom 10 Subjects")
        lines.append("")
        lines.append("| subject | mean_AUPRC | pos_rate_mean | group |")
        lines.append("|---|---:|---:|---|")
        for _, r in df_eval.sort_values("mean_auprc").head(10).iterrows():
            lines.append(
                f"| {r['subject']} | {float(r['mean_auprc']):.4f} | {float(r['pos_rate_mean']):.4f} | {r['group']} |"
            )

    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] wrote {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()
