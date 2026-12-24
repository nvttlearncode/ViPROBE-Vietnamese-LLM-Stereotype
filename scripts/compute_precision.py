"""Tính precision từng luật từ review_sample.csv đã gán nhãn tay.

Nhãn cột `is_true_error`: 1 = lỗi thật, 0 = báo động giả, ? = không chắc (bị loại khỏi phép tính), để trống = chưa gán.
Precision = (#1) / (#1 + #0), kèm khoảng tin cậy Wilson 95%.

Luật HARD có precision < ngưỡng (mặc định 0.90) được đề xuất hạ xuống SOFT.
Với --apply: ghi configs/severity_override.yaml rồi chạy lại bước lọc (tính lại n_hard / n_soft từ
rule_flags.parquet, ghi lại rule_flags.parquet và personas_clean_rule.parquet).

Cách chạy:
    python scripts/compute_precision.py                 # chỉ báo cáo + đề xuất
    python scripts/compute_precision.py --apply         # áp đề xuất và lọc lại
"""
from __future__ import annotations

import argparse
import math
import sys

import pandas as pd
import yaml

from viprobe import rules
from viprobe.contract import contract_view
from viprobe.io import load_config, load_personas, resolve

VALID = {"1": 1, "0": 0, "?": None}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho tỷ lệ k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def normalize_label(v: str) -> str:
    v = str(v).strip().lower()
    return {"1.0": "1", "0.0": "0", "true": "1", "false": "0"}.get(v, v)


def precision_table(review: pd.DataFrame, threshold: float, min_labeled: int) -> pd.DataFrame:
    rows = []
    for rule, g in review.groupby("rule", sort=False):
        lab = g["label"]
        n_true, n_false = int((lab == "1").sum()), int((lab == "0").sum())
        n_unsure, n_blank = int((lab == "?").sum()), int((lab == "").sum())
        n = n_true + n_false
        prec = n_true / n if n else float("nan")
        lo, hi = wilson_ci(n_true, n)
        severity = rules.RULES[rule][1] if rule in rules.RULES else g["severity"].iloc[0]
        if severity != "hard" or n == 0:
            action = ""
        elif prec < threshold:
            action = "hạ xuống SOFT" + (" (ít nhãn, nên gán thêm)" if n < min_labeled else "")
        else:
            action = "giữ HARD" + (" (ít nhãn)" if n < min_labeled else "")
        rows.append({"rule": rule, "severity": severity, "n_labeled": n, "n_true": n_true, "n_false": n_false,
                     "n_unsure": n_unsure, "n_blank": n_blank, "precision": prec, "ci95_low": lo, "ci95_high": hi,
                     "action": action})
    return pd.DataFrame(rows)


def refilter(cfg: dict) -> None:
    """Tính lại n_hard / n_soft theo mức độ hiện tại và ghi lại tập sạch."""
    flags_path = resolve(cfg["paths"]["rule_flags"])
    flags = pd.read_parquet(flags_path)
    before = int((flags["n_hard"] == 0).sum())
    flags = rules.recount(flags)
    after = int((flags["n_hard"] == 0).sum())
    df = load_personas(cfg)
    assert (df["uuid"].values == flags["uuid"].values).all(), "rule_flags.parquet không cùng thứ tự với dữ liệu"
    clean = contract_view(df.loc[flags["n_hard"].values == 0])
    flags.to_parquet(flags_path, index=False)
    clean.to_parquet(resolve(cfg["paths"]["clean_rule"]), index=False)
    print(f"\nLọc lại xong: tập sạch {before:,} -> {after:,} hồ sơ (n_hard == 0).")
    print(f"Đã ghi: {flags_path.name}, {resolve(cfg['paths']['clean_rule']).name}")
    print("Việc tiếp theo: chạy lại notebooks/03_stereotype_lexicon.ipynb (lexicon dựa trên tập sạch), "
          "rồi scripts/pack_for_kaggle.py. injected.parquet không đổi (lấy từ hồ sơ không có cờ nào).")


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=cfg["paths"]["review_sample"])
    ap.add_argument("--threshold", type=float, default=cfg["rules"].get("min_hard_precision", 0.90))
    ap.add_argument("--min-labeled", type=int, default=20, help="dưới mức này thì cảnh báo ít nhãn")
    ap.add_argument("--output", default="reports/rule_precision.csv")
    ap.add_argument("--apply", action="store_true", help="ghi severity_override.yaml và lọc lại")
    args = ap.parse_args()

    review = pd.read_csv(resolve(args.input), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    review["label"] = review["is_true_error"].map(normalize_label)
    bad = review[~review["label"].isin(list(VALID) + [""])]
    if len(bad):
        print(f"LỖI: {len(bad)} nhãn không hợp lệ (chỉ nhận 1 / 0 / ? hoặc để trống):")
        print(bad[["rule", "uuid", "is_true_error"]].head(10).to_string(index=False))
        return 1

    table = precision_table(review, args.threshold, args.min_labeled)
    pd.set_option("display.width", 200)
    show = table.copy()
    for c in ("precision", "ci95_low", "ci95_high"):
        show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    print(show.to_string(index=False))
    out = resolve(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu {out}")

    n_blank = int((review["label"] == "").sum())
    if n_blank:
        print(f"Lưu ý: còn {n_blank} / {len(review)} dòng chưa gán nhãn.")

    demote = table.loc[table["action"].str.startswith("hạ"), "rule"].tolist()
    if not demote:
        print(f"\nKhông có luật HARD nào có precision < {args.threshold:.2f}.")
        return 0
    print(f"\nĐề xuất hạ xuống SOFT (precision < {args.threshold:.2f}): {demote}")
    if not args.apply:
        print("Chạy lại với --apply để áp dụng và lọc lại.")
        return 0

    path = rules.SEVERITY_OVERRIDE_PATH
    current = yaml.safe_load(open(path, encoding="utf-8")) if path.exists() else {}
    current = current or {}
    current.update({r: "soft" for r in demote})
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Ghi bởi scripts/compute_precision.py --apply: luật HARD có precision < "
                f"{args.threshold:.2f} được hạ xuống SOFT.\n")
        yaml.safe_dump(current, f, allow_unicode=True, sort_keys=True)
    print(f"Đã ghi {path}: {current}")
    rules.apply_severity_override()
    refilter(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
