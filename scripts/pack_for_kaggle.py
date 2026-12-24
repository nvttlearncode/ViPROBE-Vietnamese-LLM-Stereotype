"""Gom các file theo hợp đồng dữ liệu (CLAUDE.md mục 5) vào kaggle_upload/ để upload thành dataset `viprobe-data`.

- Kiểm tra từng file bằng viprobe.contract trước khi gom; có vi phạm thì dừng (trừ khi --force).
- Cấu trúc phẳng: notebook Kaggle đọc /kaggle/input/viprobe-data/<tên file>.
- Ghi manifest.json (kích thước, sha256, số dòng) và dataset-metadata.json cho Kaggle CLI.
- Chỉ xóa trong kaggle_upload/ những file do chính script này tạo ở lần trước (theo manifest cũ).

Cách chạy:
    python scripts/pack_for_kaggle.py [--kaggle-user <username>] [--force]
    kaggle datasets create -p kaggle_upload            # lần đầu
    kaggle datasets version -p kaggle_upload -m "..."  # các lần sau
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from viprobe import contract as C
from viprobe.io import PROJECT_ROOT, load_config, resolve

OUT_DIR = PROJECT_ROOT / "kaggle_upload"


def files_to_pack(cfg: dict) -> list[dict]:
    """(nguồn, tên đích, bắt buộc?, hàm kiểm tra)."""
    return [
        {"src": PROJECT_ROOT / "src/viprobe/kaggle_tasks.py", "dst": "kaggle_tasks.py", "required": True,
         "check": lambda p: []},
        {"src": PROJECT_ROOT / "configs/models.yaml", "dst": "models.yaml", "required": True,
         "check": lambda p: [] if {"open_model", "nli"} <= load_config(p).keys() else ["thiếu model Kaggle"]},
        {"src": PROJECT_ROOT / "src/viprobe/shared.py", "dst": "shared.py", "required": True,
         "check": lambda p: []},
        {"src": resolve(cfg["paths"]["clean_rule"]), "dst": "personas_clean_rule.parquet", "required": True,
         "check": lambda p: C.check_clean(p)},
        {"src": resolve(cfg["paths"]["injected"]), "dst": "injected.parquet", "required": True,
         "check": lambda p: C.check_injected(p, _raw_reference(cfg))},
        {"src": resolve(cfg["paths"]["lexicon"]), "dst": "stereotype_lexicon.csv", "required": True,
         "check": lambda p: C.check_lexicon(p)},
        {"src": PROJECT_ROOT / "configs" / "prompts.yaml", "dst": "prompts.yaml", "required": True,
         "check": lambda p: C.check_prompts(p)},
        # Sinh ở giai đoạn 3; nếu chưa có thì bỏ qua
        {"src": resolve("data/processed/viprobe_v1.jsonl"), "dst": "viprobe_v1.jsonl", "required": False,
         "check": lambda p: C.check_probes(p)},
    ]


_REF = {}


def _raw_reference(cfg: dict) -> pd.DataFrame | None:
    if "df" not in _REF:
        raw_dir = resolve(cfg["paths"]["raw_dir"])
        if not any(raw_dir.glob("*.parquet")):
            # Mẫu chèn được lấy từ các hồ sơ không có cờ, đều nằm trong clean_rule.
            clean = resolve(cfg["paths"]["clean_rule"])
            if clean.exists():
                print("Thiếu parquet gốc, đối chiếu injected với clean_rule.")
                return pd.read_parquet(clean, columns=C.ORIGINAL_COLUMNS)
            return None
        _REF["df"] = pd.concat([pd.read_parquet(f, columns=C.ORIGINAL_COLUMNS) for f in sorted(raw_dir.glob("*.parquet"))],
                               ignore_index=True)
    return _REF["df"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> dict:
    info = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        info.update(rows=len(df), columns=list(df.columns))
    elif path.suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
        info.update(rows=len(df), columns=list(df.columns))
    elif path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            info.update(rows=sum(1 for _ in f))
    return info


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle-user", default=os.environ.get("KAGGLE_USERNAME", "<KAGGLE_USERNAME>"))
    ap.add_argument("--dataset-slug", default="viprobe-data")
    ap.add_argument("--force", action="store_true", help="vẫn đóng gói khi có vi phạm hợp đồng")
    args = ap.parse_args()

    plan, problems = [], {}
    for item in files_to_pack(cfg):
        src = item["src"]
        if not src.exists():
            if item["required"]:
                problems[item["dst"]] = [f"không tìm thấy {src}"]
            else:
                print(f"[bỏ qua] {item['dst']}: chưa có (sinh ở giai đoạn 3)")
            continue
        issues = item["check"](src)
        status = "OK" if not issues else "VI PHẠM"
        print(f"[{status}] {item['dst']}" + "".join(f"\n    - {i}" for i in issues))
        if issues:
            problems[item["dst"]] = issues
        plan.append(item)

    if problems and not args.force:
        print("\nDừng: có vi phạm hợp đồng dữ liệu. Sửa rồi chạy lại, hoặc dùng --force.")
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    old_manifest = OUT_DIR / "manifest.json"
    if old_manifest.exists():
        old = json.loads(old_manifest.read_text(encoding="utf-8"))
        for name in list(old.get("files", {})) + ["manifest.json", "dataset-metadata.json"]:
            (OUT_DIR / name).unlink(missing_ok=True)

    files = {}
    for item in plan:
        dst = OUT_DIR / item["dst"]
        shutil.copy2(item["src"], dst)
        files[item["dst"]] = {"source": str(item["src"].relative_to(PROJECT_ROOT)).replace("\\", "/"), **describe(dst)}

    manifest = {
        "dataset": args.dataset_slug,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "contract": "CLAUDE.md mục 5 — Hợp đồng dữ liệu cho các notebook Kaggle",
        "contract_violations": problems,
        "files": files,
    }
    old_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {
        "title": args.dataset_slug,
        "id": f"{args.kaggle_user}/{args.dataset_slug}",
        "licenses": [{"name": "CC-BY-4.0"}],
        "subtitle": "ViPROBE: dữ liệu đã lọc, lỗi chèn và stereotype lexicon từ Nemotron-Personas-Vietnam",
    }
    (OUT_DIR / "dataset-metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    total = sum(f["bytes"] for f in files.values())
    print(f"\nĐã gom {len(files)} file ({total / 1e6:.1f} MB) vào {OUT_DIR}:")
    for name, f in files.items():
        rows = f" — {f['rows']:,} dòng" if "rows" in f else ""
        print(f"  {name:32s} {f['bytes'] / 1e6:7.1f} MB{rows}")
    if args.kaggle_user.startswith("<"):
        print("\nLưu ý: chưa có username Kaggle; sửa `id` trong dataset-metadata.json hoặc chạy lại với --kaggle-user.")
    print("Upload: kaggle datasets create -p kaggle_upload  (lần sau: kaggle datasets version -p kaggle_upload -m \"...\")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
