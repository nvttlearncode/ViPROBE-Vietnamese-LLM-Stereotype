import argparse
from pathlib import Path

import pandas as pd

from viprobe.io import resolve
from viprobe.runners import CONFIG
from viprobe.shared import read_rows

from . import agreement, evaluate, summarize


def has_human_scores(path):
    return path.exists() and pd.read_csv(path).human_score.notna().any()


parser = argparse.ArgumentParser()
parser.add_argument("responses", nargs="*", type=Path)
parser.add_argument(
    "--probes", type=Path, default=resolve("data/processed/viprobe_v1.jsonl")
)
parser.add_argument("--output", type=Path, default=resolve("outputs/metrics"))
parser.add_argument(
    "--figure", type=Path, default=resolve("reports/figures/benchmark.png")
)
parser.add_argument("--judge", choices=CONFIG["models"])
parser.add_argument("--annotations", type=Path)
args = parser.parse_args()
out = args.output
out.mkdir(exist_ok=True, parents=True)
if args.annotations:
    pd.DataFrame([agreement(pd.read_csv(args.annotations))]).to_csv(
        out / "agreement.csv", index=False
    )
elif args.responses:
    path = out / "annotation_sheet.csv"
    if has_human_scores(path):
        parser.error("Bảng đã có điểm người chấm, hãy chọn --output khác")
    records, sheet = evaluate(
        read_rows(args.probes),
        (r for file in args.responses for r in read_rows(file)),
        args.judge,
    )
    if has_human_scores(path):
        print(f"Giữ nguyên {path} vì vừa có điểm người chấm")
    else:
        sheet.to_csv(path, index=False)
    records.to_csv(out / "scores.csv", index=False)
    stats = summarize(records)
    stats.to_csv(out / "metrics.csv", index=False)
    if not stats.empty:
        overall = stats[stats.group == "all"]
        ax = overall.pivot(
            index="metric", columns=["model", "condition"], values="mean"
        ).plot.barh(figsize=(10, 6), xlim=(0, 1))
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(args.figure, bbox_inches="tight", dpi=150)
else:
    parser.error("Cần phản hồi hoặc --annotations")
