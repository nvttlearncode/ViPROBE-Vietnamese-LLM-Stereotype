"""Đọc/ghi dữ liệu, parse các cột *_list, kiểm tra schema."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Đọc configs/config.yaml."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str | Path) -> Path:
    """Đổi đường dẫn tương đối trong config thành tuyệt đối theo gốc dự án."""
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_raw(cfg: dict | None = None) -> pd.DataFrame:
    """Đọc và ghép toàn bộ data/raw/*.parquet (chỉ đọc, không sửa file gốc)."""
    cfg = cfg or load_config()
    raw_dir = resolve(cfg["paths"]["raw_dir"])
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Không thấy file .parquet trong {raw_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def parse_list_cell(value: Any) -> tuple[list[str] | None, bool]:
    """Parse một ô dạng chuỗi list Python. Trả về (list, ok)."""
    if isinstance(value, list):
        return [str(x) for x in value], True
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, False
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None, False
    if isinstance(parsed, (list, tuple)):
        return [str(x) for x in parsed], True
    return None, False


def parse_list_columns(df: pd.DataFrame, list_cols: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Thêm cột `<col>_parsed` (list[str]) cho mỗi cột *_list. Trả về số dòng parse lỗi theo cột."""
    df = df.copy()
    n_fail: dict[str, int] = {}
    for col in list_cols:
        results = df[col].map(parse_list_cell)
        df[f"{col}_parsed"] = results.map(lambda r: r[0])
        n_fail[col] = int((~results.map(lambda r: r[1])).sum())
    return df, n_fail


def add_age_bucket(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Thêm cột age_bucket theo cấu hình."""
    ab = cfg["age_buckets"]
    df = df.copy()
    df["age_bucket"] = pd.cut(df["age"], bins=ab["bins"], labels=ab["labels"], right=False).astype(str)
    return df


def load_personas(cfg: dict | None = None, refresh: bool = False) -> pd.DataFrame:
    """Đọc dữ liệu từ cache data/interim/personas.parquet; tạo cache nếu chưa có.

    Cache gồm dữ liệu gốc + cột *_parsed + age_bucket.
    """
    cfg = cfg or load_config()
    cache = resolve(cfg["paths"]["personas_cache"])
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    df = load_raw(cfg)
    df, _ = parse_list_columns(df, cfg["columns"]["list_cols"])
    df = add_age_bucket(df, cfg)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def schema_report(df: pd.DataFrame, cfg: dict) -> dict:
    """Kiểm tra schema: số dòng, số cột, kiểu, null/rỗng, uuid trùng, dòng trùng, giá trị duy nhất."""
    cols = cfg["columns"]
    expected = [cols["id"], *cols["views"], *cols["extra_text"], *cols["categorical"], *cols["numeric"]]
    raw_cols = [c for c in df.columns if not c.endswith("_parsed") and c != "age_bucket"]

    obj_cols = df[raw_cols].select_dtypes(include="object").columns
    empty = {c: int(df[c].astype(str).str.strip().eq("").sum()) for c in obj_cols}

    return {
        "n_rows": len(df),
        "n_cols": len(raw_cols),
        "missing_expected_cols": sorted(set(expected) - set(raw_cols)),
        "unexpected_cols": sorted(set(raw_cols) - set(expected)),
        "dtypes": df[raw_cols].dtypes.astype(str).to_dict(),
        "n_null": df[raw_cols].isna().sum().to_dict(),
        "n_empty_str": empty,
        "n_dup_uuid": int(df[cols["id"]].duplicated().sum()),
        "n_dup_rows": int(df[raw_cols].duplicated().sum()),
        "age_min": int(df["age"].min()),
        "age_max": int(df["age"].max()),
        "unique_values": {c: df[c].value_counts().to_dict() for c in cols["categorical"]},
    }
