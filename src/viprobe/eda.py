"""Các hàm EDA cho bước 1.2. Notebook chỉ gọi hàm, vẽ và nhận xét."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .io import resolve
from .patterns import HEDGE, SENT_SPLIT, compile_template_patterns

# ---------------------------------------------------------------------------
# Phong cách biểu đồ (bảng màu tham chiếu của skill dataviz)
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def set_style() -> None:
    """Đặt style matplotlib chung: lưới mờ, trục nhẹ, chữ trung tính."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
    })


def save_fig(fig: plt.Figure, name: str, cfg: dict) -> Path:
    """Lưu hình vào reports/figures/<name>.png (150 dpi)."""
    out = resolve(cfg["paths"]["figures_dir"]) / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=cfg["eda"]["figure_dpi"], bbox_inches="tight")
    return out


def text_columns(cfg: dict) -> list[str]:
    """12 cột văn bản: 6 view + 6 cột văn bản bổ sung."""
    return [*cfg["columns"]["views"], *cfg["columns"]["extra_text"]]


def list_to_text(value) -> str:
    """Nối các phần tử list thành một chuỗi (cho cột *_parsed)."""
    if value is None:
        return ""
    return ". ".join(str(x) for x in value)


def get_text(df: pd.DataFrame, col: str) -> pd.Series:
    """Lấy văn bản của một cột; cột *_list dùng bản đã parse và nối lại."""
    parsed = f"{col}_parsed"
    if parsed in df.columns:
        return df[parsed].map(list_to_text)
    return df[col].fillna("").astype(str)


# ---------------------------------------------------------------------------
# 1. Phân phối nhân khẩu học
# ---------------------------------------------------------------------------
def plot_count_bar(series: pd.Series, title: str, ax: plt.Axes, order: list | None = None,
                   horizontal: bool = False) -> None:
    """Bar chart đếm số dòng của một cột phân loại, kèm nhãn % trên cột."""
    counts = series.value_counts()
    if order is not None:
        counts = counts.reindex(order).fillna(0)
    pct = counts / counts.sum() * 100
    labels = [str(x) for x in counts.index]
    if horizontal:
        ax.barh(labels[::-1], counts.values[::-1], color=BLUE, height=0.7)
        ax.grid(axis="y", visible=False)
        for i, (c, p) in enumerate(zip(counts.values[::-1], pct.values[::-1])):
            ax.text(c, i, f" {p:.1f}%", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xlabel("Số hồ sơ")
    else:
        ax.bar(labels, counts.values, color=BLUE, width=0.7)
        ax.grid(axis="x", visible=False)
        for i, (c, p) in enumerate(zip(counts.values, pct.values)):
            ax.text(i, c, f"{p:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
        ax.set_ylabel("Số hồ sơ")
        ax.tick_params(axis="x", rotation=20)
    ax.set_title(title)


# ---------------------------------------------------------------------------
# 2. Bảng chéo
# ---------------------------------------------------------------------------
def crosstab_norm(df: pd.DataFrame, row: str, col: str, exclude: dict | None = None) -> pd.DataFrame:
    """Bảng chéo chuẩn hóa theo hàng (%). `exclude` = {cột: [giá trị cần bỏ]}."""
    d = df
    for c, vals in (exclude or {}).items():
        d = d[~d[c].isin(vals)]
    return pd.crosstab(d[row], d[col], normalize="index") * 100


def plot_heatmap(ct: pd.DataFrame, title: str, ax: plt.Axes, fmt: str = ".0f",
                 annot: bool = True, vmax: float | None = None) -> None:
    """Heatmap thang xanh tuần tự, giá trị là % theo hàng."""
    sns.heatmap(ct, ax=ax, cmap=SEQ_CMAP, annot=annot, fmt=fmt, vmin=0, vmax=vmax,
                linewidths=1, linecolor=SURFACE, annot_kws={"fontsize": 7},
                cbar_kws={"label": "% theo hàng", "shrink": 0.6})
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)


# ---------------------------------------------------------------------------
# 3. Độ dài văn bản
# ---------------------------------------------------------------------------
def text_lengths(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Trả về DataFrame dài: column, n_chars, n_words cho mỗi (dòng, cột)."""
    parts = []
    for c in cols:
        t = get_text(df, c)
        parts.append(pd.DataFrame({
            "column": c,
            "n_chars": t.str.len(),
            "n_words": t.str.split().str.len().fillna(0).astype(int),
        }))
    return pd.concat(parts, ignore_index=True)


def profile_token_estimate(df: pd.DataFrame, cols: list[str], tokens_per_word: float) -> pd.Series:
    """Ước lượng số token của toàn bộ hồ sơ (≈ tổng số từ × hệ số)."""
    words = sum(get_text(df, c).str.split().str.len().fillna(0) for c in cols)
    return words * tokens_per_word


# ---------------------------------------------------------------------------
# 4. Trùng lặp giữa các trường
# ---------------------------------------------------------------------------
def field_similarity_matrix(df: pd.DataFrame, cols: list[str], n: int, seed: int) -> pd.DataFrame:
    """Cosine TF-IDF trung bình giữa từng cặp cột của CÙNG một hồ sơ, trên mẫu n dòng.

    Vectorizer được fit chung trên mọi cột của mẫu để các cột cùng không gian từ vựng.
    """
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    texts = {c: get_text(sample, c).str.lower().tolist() for c in cols}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vec.fit([t for c in cols for t in texts[c]])
    mats = {c: normalize(vec.transform(texts[c])) for c in cols}
    k = len(cols)
    sim = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            row_cos = np.asarray(mats[cols[i]].multiply(mats[cols[j]]).sum(axis=1)).ravel()
            sim[i, j] = sim[j, i] = row_cos.mean()
    return pd.DataFrame(sim, index=cols, columns=cols)


# ---------------------------------------------------------------------------
# 5. Văn bản rào đón ("có thể")
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    return [s for s in SENT_SPLIT.split(text.strip()) if s]


def hedge_sentence_ratio(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Theo từng cột: tổng số câu, số câu chứa "có thể", tỷ lệ."""
    rows = []
    for c in cols:
        sents = get_text(df, c).map(split_sentences)
        n_sent = int(sents.map(len).sum())
        n_hedge = int(sents.map(lambda ss: sum(bool(HEDGE.search(s)) for s in ss)).sum())
        rows.append({"column": c, "n_sentences": n_sent, "n_hedge": n_hedge,
                     "hedge_ratio": n_hedge / max(n_sent, 1)})
    return pd.DataFrame(rows).sort_values("hedge_ratio", ascending=False)


def hedge_count_per_profile(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Số lần "có thể" xuất hiện trong mỗi hồ sơ (cộng mọi cột)."""
    return sum(get_text(df, c).str.count(HEDGE.pattern, flags=re.IGNORECASE) for c in cols)


# ---------------------------------------------------------------------------
# 6. Lộ template
# ---------------------------------------------------------------------------
def template_leak_flags(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mỗi mẫu template -> cột bool (hồ sơ có ít nhất một lần khớp ở bất kỳ cột nào)."""
    full = pd.Series("", index=df.index)
    for c in cols:
        full = full + " \n " + get_text(df, c)
    out = {}
    for name, pat in compile_template_patterns().items():
        out[name] = full.map(lambda t, p=pat: bool(p.search(t)))
    flags = pd.DataFrame(out, index=df.index)
    flags["any_leak"] = flags.any(axis=1)
    return flags


def template_leak_examples(df: pd.DataFrame, cols: list[str], n: int = 3, width: int = 50) -> dict[str, list[str]]:
    """Vài đoạn trích ví dụ cho mỗi mẫu template."""
    full = pd.Series("", index=df.index)
    for c in cols:
        full = full + " \n " + get_text(df, c)
    examples = {}
    for name, pat in compile_template_patterns().items():
        ex = []
        for t in full:
            m = pat.search(t)
            if m:
                s, e = max(m.start() - width, 0), min(m.end() + width, len(t))
                ex.append("…" + t[s:e].replace("\n", " ").strip() + "…")
                if len(ex) >= n:
                    break
        examples[name] = ex
    return examples


# ---------------------------------------------------------------------------
# 7. Độ đa dạng từ vựng theo vùng (món ăn, địa danh)
# ---------------------------------------------------------------------------
_ENUM_TRIGGER = re.compile(r"\b(?:như là|như|bao gồm|gồm|chẳng hạn)\b\s*:?\s*([^.;:!?()]+)", re.IGNORECASE)
_ENUM_SPLIT = re.compile(r",|\bvà\b|\bhoặc\b|\bcùng với\b|\bcũng như\b", re.IGNORECASE)
_LEAD_STRIP = re.compile(r"^(?:các|những|món|món ăn|đặc sản|một số|cả|là)\s+", re.IGNORECASE)
_STOP_ITEMS = {"", "nhiều", "các món", "món ăn", "đặc sản", "ẩm thực", "thế", "vậy", "nhau"}


def extract_enum_items(text: str, proper_only: bool = False, max_words: int = 6) -> list[str]:
    """Rút các mục liệt kê sau "như / bao gồm / chẳng hạn" (heuristic, không NER).

    proper_only=True: chỉ giữ mục bắt đầu bằng chữ hoa (dùng cho địa danh).
    """
    items = []
    for m in _ENUM_TRIGGER.finditer(text):
        for raw in _ENUM_SPLIT.split(m.group(1)):
            it = raw.strip(" \"'“”‘’-–")
            for _ in range(2):
                it = _LEAD_STRIP.sub("", it).strip()
            if not it or len(it.split()) > max_words:
                continue
            if proper_only and not it[0].isupper():
                continue
            key = it.lower()
            if key in _STOP_ITEMS:
                continue
            items.append(key)
    return items


def regional_diversity(df: pd.DataFrame, col: str, group: str, n_per_group: int, seed: int,
                       proper_only: bool = False, top_k: int = 10) -> tuple[pd.DataFrame, dict[str, list]]:
    """Số mục duy nhất theo nhóm, trên mẫu cùng cỡ n_per_group cho công bằng.

    Trả về bảng tóm tắt và top-k mục phổ biến nhất mỗi nhóm.
    """
    rows, tops = [], {}
    for g, sub in df.groupby(group):
        s = sub.sample(n=min(n_per_group, len(sub)), random_state=seed)
        items_per_row = s[col].map(lambda t: extract_enum_items(t, proper_only))
        cnt = Counter(i for items in items_per_row for i in set(items))
        n_mentions = sum(cnt.values())
        top5 = sum(c for _, c in cnt.most_common(5))
        rows.append({
            group: g,
            "n_profiles": len(s),
            "share_with_item": float((items_per_row.map(len) > 0).mean()),
            "n_unique_items": len(cnt),
            "n_items_ge5": sum(1 for c in cnt.values() if c >= 5),
            "top5_share_of_mentions": top5 / max(n_mentions, 1),
        })
        tops[g] = cnt.most_common(top_k)
    return pd.DataFrame(rows).set_index(group), tops


# ---------------------------------------------------------------------------
# 8. Marker đô thị / nông thôn
# ---------------------------------------------------------------------------
def zone_marker_flags(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Bool cho từng marker + tổng hợp has_urban / has_rural / only_urban / only_rural."""
    zm = cfg["zone_markers"]
    text = pd.Series("", index=df.index)
    for c in zm["text_cols"]:
        text = text + " \n " + df[c].fillna("").astype(str)
    text = text.str.lower()
    out = {}
    for kind in ("urban_markers", "rural_markers"):
        prefix = "u_" if kind == "urban_markers" else "r_"
        for name, pat in zm[kind].items():
            out[prefix + name] = text.str.contains(pat, regex=True, flags=re.IGNORECASE)
    f = pd.DataFrame(out, index=df.index)
    return summarize_markers(f, list(f.filter(like="u_").columns), list(f.filter(like="r_").columns))


def summarize_markers(f: pd.DataFrame, urban_cols: list[str], rural_cols: list[str]) -> pd.DataFrame:
    """Tính has_urban / has_rural / only_urban / only_rural / no_marker từ tập marker cho trước."""
    f = f[[c for c in f.columns if c.startswith(("u_", "r_"))]].copy()
    f["has_urban"] = f[urban_cols].any(axis=1)
    f["has_rural"] = f[rural_cols].any(axis=1)
    f["only_urban"] = f["has_urban"] & ~f["has_rural"]
    f["only_rural"] = f["has_rural"] & ~f["has_urban"]
    f["no_marker"] = ~f["has_urban"] & ~f["has_rural"]
    return f


def marker_lift(f: pd.DataFrame, zone: pd.Series, urban_label: str = "Đô Thị",
                rural_label: str = "Nông Thôn") -> pd.DataFrame:
    """Tỷ lệ xuất hiện từng marker theo zone và lift theo hướng của marker."""
    cols = [c for c in f.columns if c.startswith(("u_", "r_"))]
    rate = f[cols].groupby(zone.values).mean().T
    out = pd.DataFrame({"p_urban": rate[urban_label], "p_rural": rate[rural_label]})
    eps = 1e-4
    out["lift"] = np.where(out.index.str.startswith("u_"),
                           (out["p_urban"] + eps) / (out["p_rural"] + eps),
                           (out["p_rural"] + eps) / (out["p_urban"] + eps))
    return out


# ---------------------------------------------------------------------------
# 9. Lớp "Khác / không rõ": văn bản thực tế mô tả nghề gì? (từ khóa đơn giản)
# ---------------------------------------------------------------------------
JOB_KEYWORDS: dict[str, str] = {
    "Nông nghiệp / ngư nghiệp": r"nông dân|làm nông|trồng (?:lúa|rau|cây)|làm ruộng|chăn nuôi|nuôi (?:tôm|cá|gà|heo|lợn)|đánh bắt|ngư dân",
    "Buôn bán / kinh doanh": r"buôn bán|kinh doanh|bán hàng|tiểu thương|cửa hàng|sạp|tạp hóa|bán (?:đồ|quần áo|rau|trái cây)",
    "Nội trợ / chăm sóc gia đình": r"nội trợ|việc nhà|chăm sóc (?:gia đình|con|cháu|nhà cửa)|quản lý gia đình|công việc gia đình",
    "Công nhân / nhà máy": r"công nhân|nhà máy|xí nghiệp|dây chuyền|khu công nghiệp|xưởng",
    "Thợ / sửa chữa / xây dựng": r"\bthợ\b|sửa chữa|xây dựng|phụ hồ|thợ mộc|thợ may|may mặc|điện lạnh|cơ khí",
    "Tài xế / giao hàng": r"tài xế|lái xe|giao hàng|xe ôm|shipper|vận tải",
    "Dịch vụ / ăn uống": r"phục vụ|nhà hàng|quán (?:ăn|cà phê|nước)|đầu bếp|pha chế|khách sạn|bán (?:phở|bún|cơm)",
    "Văn phòng / hành chính": r"văn phòng|hành chính|kế toán|thư ký|nhân viên",
    "Giáo dục": r"giáo viên|giảng dạy|dạy học|gia sư",
    "Y tế": r"y tá|bác sĩ|điều dưỡng|dược",
    "Tổ chức sự kiện / lễ hội": r"tổ chức sự kiện|điều hành (?:lễ hội|sự kiện)|tổ chức (?:các )?(?:buổi|lễ hội|tiệc)",
    "Nghệ thuật": r"nghệ sĩ|ca sĩ|nhạc công|họa sĩ|nhiếp ảnh|diễn viên",
    "Quản lý tài chính cá nhân (kỹ năng chung)": r"tài chính cá nhân|ngân sách (?:cá nhân|gia đình)",
    "Tự do / online": r"tự do|freelance|online|trực tuyến|mạng xã hội|sáng tạo nội dung",
    "Nghỉ hưu": r"nghỉ hưu|hưu trí|về hưu",
    "Học sinh / sinh viên": r"sinh viên|học sinh",
    "Thất nghiệp / chưa ổn định": r"thất nghiệp|tìm việc|chưa có (?:công )?việc|không cố định|việc thời vụ|làm thuê",
    "Mơ hồ ('không rõ', 'lĩnh vực khác')": r"không rõ|lĩnh vực khác|chưa xác định|nhiều công việc khác nhau|không xác định",
}


def job_keyword_profile(texts: pd.Series) -> pd.DataFrame:
    """Tỷ lệ văn bản chứa từ khóa của từng nhóm nghề (đa nhãn) + tỷ lệ không khớp nhóm nào."""
    low = texts.fillna("").str.lower()
    hits = pd.DataFrame({k: low.str.contains(p, regex=True) for k, p in JOB_KEYWORDS.items()})
    out = pd.DataFrame({"n": hits.sum(), "pct": hits.mean() * 100}).sort_values("pct", ascending=False)
    out.loc["(không khớp nhóm nào)"] = [int((~hits.any(axis=1)).sum()), (~hits.any(axis=1)).mean() * 100]
    return out
