import argparse
import csv
import re
from pathlib import Path


PAT = re.compile(
    r"\[Epoch\s+(?P<epoch>\d+)\]\s+fc=(?P<fc>[0-9.]+)\s+rc=(?P<rc>[0-9.]+)\s+"
    r"inter=(?P<inter>[0-9.]+)\s+coop=(?P<coop>[0-9.]+)\s+align=(?P<align>[0-9.]+)\s+"
    r"delta=(?P<delta>[0-9.]+)\s+total=(?P<total>[0-9.]+)\s+"
    r"lmb\(c/a/d\)=\((?P<lc>[0-9.]+)/(?P<la>[0-9.]+)/(?P<ld>[0-9.]+)\)\s+\|\s+val=(?P<val>[0-9.]+)"
)


def parse_log(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    run_starts = [i for i, ln in enumerate(lines) if ln.startswith("[RUN] ")]
    if not run_starts:
        raise ValueError("No [RUN] block found in log.")
    idx = run_starts[-1]
    subject = lines[idx].split(" ", 1)[1].strip()

    rows = []
    for ln in lines[idx:]:
        m = PAT.search(ln)
        if not m:
            continue
        d = m.groupdict()
        row = {k: float(v) if k != "epoch" else int(v) for k, v in d.items()}
        row["subject"] = subject
        row["w_coop"] = row["lc"] * row["coop"]
        row["w_align"] = row["la"] * row["align"]
        row["w_delta"] = row["ld"] * row["delta"]
        rows.append(row)
    if not rows:
        raise ValueError("No epoch rows parsed from latest [RUN] block.")
    return subject, rows


def summarize(rows):
    n = len(rows)
    keys = ["fc", "rc", "inter", "w_coop", "w_align", "w_delta", "total"]
    means = {k: sum(r[k] for r in rows) / n for k in keys}
    total = means["total"] if means["total"] > 0 else 1e-8
    shares = {
        "forecast": 100.0 * means["fc"] / total,
        "recon": 100.0 * means["rc"] / total,
        "inter": 100.0 * means["inter"] / total,
        "coop_weighted": 100.0 * means["w_coop"] / total,
        "align_weighted": 100.0 * means["w_align"] / total,
        "delta_weighted": 100.0 * means["w_delta"] / total,
    }
    last = rows[-1]
    best_val = min(r["val"] for r in rows)
    return means, shares, last, best_val


def write_csv(rows, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "subject",
                "epoch",
                "fc",
                "rc",
                "inter",
                "coop",
                "align",
                "delta",
                "lc",
                "la",
                "ld",
                "w_coop",
                "w_align",
                "w_delta",
                "total",
                "val",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["subject"],
                    r["epoch"],
                    r["fc"],
                    r["rc"],
                    r["inter"],
                    r["coop"],
                    r["align"],
                    r["delta"],
                    r["lc"],
                    r["la"],
                    r["ld"],
                    r["w_coop"],
                    r["w_align"],
                    r["w_delta"],
                    r["total"],
                    r["val"],
                ]
            )


def write_md(subject, rows, means, shares, last, best_val, out_md: Path, source_log: Path):
    out_md.parent.mkdir(parents=True, exist_ok=True)
    ep_min = rows[0]["epoch"]
    ep_max = rows[-1]["epoch"]
    lines = []
    lines.append("# Loss Component Diagnostics")
    lines.append("")
    lines.append(f"- Source log: `{source_log}`")
    lines.append(f"- Subject block analyzed: `{subject}`")
    lines.append(f"- Epoch range: {ep_min} to {ep_max} (n={len(rows)})")
    lines.append(f"- Latest val loss: {last['val']:.4f}")
    lines.append(f"- Best val loss in block: {best_val:.4f}")
    lines.append("")
    lines.append("## Mean Weighted Contribution")
    lines.append("")
    lines.append("| Component | Mean | Share of total |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Forecast | {means['fc']:.4f} | {shares['forecast']:.1f}% |")
    lines.append(f"| Reconstruction | {means['rc']:.4f} | {shares['recon']:.1f}% |")
    lines.append(f"| Inter | {means['inter']:.4f} | {shares['inter']:.1f}% |")
    lines.append(f"| Coop (lambda*loss) | {means['w_coop']:.4f} | {shares['coop_weighted']:.1f}% |")
    lines.append(f"| Align (lambda*loss) | {means['w_align']:.4f} | {shares['align_weighted']:.1f}% |")
    lines.append(f"| Delta (lambda*loss) | {means['w_delta']:.4f} | {shares['delta_weighted']:.1f}% |")
    lines.append(f"| Total | {means['total']:.4f} | 100.0% |")
    lines.append("")
    lines.append("## Decision Hint")
    lines.append("")
    if shares["coop_weighted"] > shares["recon"]:
        lines.append("- Coop term dominates reconstruction. Consider reducing `lambda_coop` or slower coop warmup.")
    else:
        lines.append("- Reconstruction term dominates coop. Consider decoder capacity/cost and lookback sensitivity.")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="Path to training out log")
    ap.add_argument("--out_md", default="LOSS_COMPONENT_DIAG.md")
    ap.add_argument("--out_csv", default="loss_component_diag.csv")
    args = ap.parse_args()

    log = Path(args.log)
    subject, rows = parse_log(log)
    means, shares, last, best_val = summarize(rows)
    write_csv(rows, Path(args.out_csv))
    write_md(subject, rows, means, shares, last, best_val, Path(args.out_md), log)
    print(f"[OK] subject={subject} epochs={len(rows)}")
    print(f"[OK] wrote {args.out_csv}")
    print(f"[OK] wrote {args.out_md}")


if __name__ == "__main__":
    main()
