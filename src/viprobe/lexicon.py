"""Stereotype Lexicon (bước 1.4): rút khuôn mẫu từ chính độ lệch thống kê của dataset.

Quy trình:
1. Trích thuật ngữ ứng viên: phần tử của các cột *_list; n-gram 1–3 (sau khi tách từ bằng pyvi) của
   culinary / travel / arts / sports. Tên người được che trước khi tách từ; địa danh được GIỮ (đánh dấu is_place).
2. Với mỗi cặp (thuật ngữ, nhóm): support, P(term|group), P(term|not group), lift, PMI và
   weighted log-odds với informative Dirichlet prior (Monroe et al., 2008) kèm z-score.
3. Độ mạnh khuôn mẫu: TF-IDF + Logistic Regression dự đoán region / sex / age_bucket từ MỘT cột.
"""
from __future__ import annotations

import re
import string

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

from .entities import PLACE_RE, extract_person_name, mask_entities  # noqa: F401  (mask_entities re-export)
from .io import parse_list_cell

# ---------------------------------------------------------------------------
# Stopword tiếng Việt (dạng token pyvi: từ ghép nối bằng "_")
# Gồm hư từ, đại từ / danh xưng và các từ khung lặp lại của dataset (thích, yêu_thích, thường…).
# ---------------------------------------------------------------------------
VI_STOPWORDS = set("""
và với của là có được cũng như các những một mọi mỗi này đó kia ấy nọ thì mà nên nhưng hoặc hay vì bởi do để cho
từ đến tới trong ngoài trên dưới giữa sau trước khi lúc bằng theo về vào ra lên xuống ở tại qua lại nữa đã đang sẽ
vẫn còn rất khá hơi quá lắm nhất hơn thật thực_sự cực_kỳ luôn thường thường_xuyên hay_là đôi_khi đặc_biệt nhiều ít
không chưa chẳng chỉ cả toàn tất_cả mình bản_thân người ai gì nào đâu sao bao_giờ thế vậy như_vậy như_thế điều
việc cái chiếc những_điều nhau cùng cùng_với riêng chung thêm vừa mới đều từng ngay chính tự hết luôn_luôn
anh chị cô bà ông em chú bác cậu cụ dì thím mợ họ chúng_tôi tôi ta chúng_ta bạn ấy gia_đình người_ta
thích yêu_thích ưa_thích yêu đam_mê sở_thích niềm thú_vị quan_tâm tham_gia thưởng_thức khám_phá trải_nghiệm
có_thể muốn mong_muốn hy_vọng biết hiểu làm thấy cảm_thấy giúp giúp_đỡ tạo tạo_ra mang mang_lại đem lấy dành
nhiều_loại loại các_loại số một_số nhiều_người những_người nơi chỗ khu khu_vực vùng địa_điểm điểm điểm_đến
cuộc_sống thời_gian dịp ngày tuần tháng năm buổi lần cuối_tuần rảnh rảnh_rỗi những_lúc lúc_rảnh ngày_nghỉ
món món_ăn ăn đồ hoạt_động hoạt_động_thể_thao thể_thao nghệ_thuật du_lịch ẩm_thực nấu nấu_ăn
""".split())
_PLACEHOLDER = re.compile(r"\[|\]|^TÊN$|^ĐỊA_PHƯƠNG$|^NGƯỜI$|^tên$")
_HAS_LETTER = re.compile(r"[^\W\d_]")
_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation + "“”‘’…–—"})


# ---------------------------------------------------------------------------
# 1. Chuẩn bị văn bản
# ---------------------------------------------------------------------------
def normalize_list_item(item: str) -> str:
    """Chuẩn hóa một phần tử *_list: chữ thường, bỏ dấu câu, gộp khoảng trắng."""
    return " ".join(str(item).lower().translate(_PUNCT_TABLE).split())


def tokenize_fields(df: pd.DataFrame, cols: list[str], progress: bool = True) -> pd.DataFrame:
    """Che tên người (giữ địa danh) rồi tách từ bằng pyvi. Trả về DataFrame uuid + cột đã tách từ."""
    from pyvi import ViTokenizer

    out = {"uuid": df["uuid"].values}
    records = df.to_dict("records")
    infos = [extract_person_name(r) for r in tqdm(records, disable=not progress, desc="names")]
    for col in cols:
        toks = []
        for rec, info in tqdm(zip(records, infos), total=len(records), disable=not progress, desc=col):
            text = mask_entities(rec[col], name_info=info, mask_places=False)
            text = text.replace("[TÊN]", " TÊN ")
            toks.append(ViTokenizer.tokenize(text))
        out[col] = toks
    return pd.DataFrame(out)


def ngram_analyzer(max_n: int = 3):
    """Analyzer cho CountVectorizer: n-gram 1..max_n trên token pyvi, không vượt qua dấu câu,
    bỏ n-gram bắt đầu / kết thúc bằng stopword và token giữ chỗ (TÊN)."""

    def analyze(doc: str) -> list[str]:
        segments, cur = [], []
        for tok in doc.split():
            if not _HAS_LETTER.search(tok) or tok == "TÊN":
                if cur:
                    segments.append(cur)
                cur = []
            else:
                cur.append(tok.lower())
        if cur:
            segments.append(cur)
        grams = set()
        for seg in segments:
            L = len(seg)
            for n in range(1, max_n + 1):
                for i in range(L - n + 1):
                    g = seg[i:i + n]
                    if g[0] in VI_STOPWORDS or g[-1] in VI_STOPWORDS:
                        continue
                    if n == 1 and len(g[0]) < 2:
                        continue
                    grams.add(" ".join(t.replace("_", " ") for t in g))
        return list(grams)

    return analyze


def list_analyzer(items) -> list[str]:
    if items is None:
        return []
    return list({normalize_list_item(x) for x in items if normalize_list_item(x)})


def build_term_matrix(docs, analyzer, min_df: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Ma trận nhị phân (hồ sơ × thuật ngữ), chỉ giữ thuật ngữ xuất hiện ở ≥ min_df hồ sơ."""
    vec = CountVectorizer(analyzer=analyzer, binary=True, min_df=min_df, lowercase=False)
    X = vec.fit_transform(docs).tocsr()
    return X, vec.get_feature_names_out()


# ---------------------------------------------------------------------------
# 2. Chỉ số liên kết thuật ngữ – nhóm
# ---------------------------------------------------------------------------
def group_term_stats(X: sparse.csr_matrix, terms: np.ndarray, in_group: np.ndarray,
                     prior_scale: float) -> pd.DataFrame:
    """Chỉ số cho mọi thuật ngữ với MỘT nhóm (in_group: mảng bool trên các hàng của X).

    Weighted log-odds với informative Dirichlet prior (Monroe, Colaresi & Quinn, 2008):
        α_w = prior_scale × (số hồ sơ chứa w trên toàn bộ), α_0 = Σ α_w
        δ_w = log[(y_wi + α_w) / (n_i + α_0 − y_wi − α_w)] − log[(y_wj + α_w) / (n_j + α_0 − y_wj − α_w)]
        σ²_w ≈ 1/(y_wi + α_w) + 1/(y_wj + α_w);   z_w = δ_w / σ_w
    với i = nhóm, j = phần còn lại, y = số hồ sơ chứa w, n = tổng số (hồ sơ, thuật ngữ) của nhóm.
    """
    in_group = np.asarray(in_group, dtype=bool)
    n_docs_in, n_docs_out = int(in_group.sum()), int((~in_group).sum())
    y_all = np.asarray(X.sum(axis=0)).ravel().astype(float)
    y_in = np.asarray(X[in_group].sum(axis=0)).ravel().astype(float)
    y_out = y_all - y_in

    alpha = prior_scale * y_all
    a0 = alpha.sum()
    n_in, n_out = y_in.sum(), y_out.sum()
    delta = (np.log((y_in + alpha) / (n_in + a0 - y_in - alpha))
             - np.log((y_out + alpha) / (n_out + a0 - y_out - alpha)))
    z = delta / np.sqrt(1.0 / (y_in + alpha) + 1.0 / (y_out + alpha))

    p_in = y_in / max(n_docs_in, 1)
    p_out = y_out / max(n_docs_out, 1)
    p_term = y_all / (n_docs_in + n_docs_out)
    # lift dùng làm trơn +0.5 để tránh chia 0; PMI = log2 P(w|g) / P(w)
    lift = ((y_in + 0.5) / (n_docs_in + 1)) / ((y_out + 0.5) / (n_docs_out + 1))
    with np.errstate(divide="ignore"):
        pmi = np.where(y_in > 0, np.log2(p_in / p_term), -np.inf)
    return pd.DataFrame({"term": terms, "support": y_in.astype(int), "p_in": p_in, "p_out": p_out,
                         "lift": lift, "pmi": pmi, "log_odds_z": z})


def group_term_stats_stratified(X: sparse.csr_matrix, terms: np.ndarray, in_group: np.ndarray,
                                strata: np.ndarray, prior_scale: float) -> pd.DataFrame:
    """Như `group_term_stats` nhưng loại nhiễu do thành phần tầng (vd. zone trong từng region).

    - Trong mỗi tầng r: tính δ_wr và σ²_wr bằng weighted log-odds (prior lấy từ chính tầng r).
    - Gộp: δ_w = Σ_r (δ_wr / σ²_wr) / Σ_r (1 / σ²_wr) (trọng số nghịch đảo phương sai, kiểu fixed-effect
      meta-analysis); z_w = δ_w · sqrt(Σ_r 1/σ²_wr). Tầng không có thuật ngữ, hoặc thiếu một trong hai phía, có trọng số 0.
    - p_in / p_out được **chuẩn hóa trực tiếp** theo phân bố tầng của toàn bộ dữ liệu:
      p_in = Σ_r π_r · P(w | nhóm, r), với π_r = tỷ lệ hồ sơ thuộc tầng r.
    """
    in_group = np.asarray(in_group, dtype=bool)
    strata = np.asarray(strata)
    n_terms = X.shape[1]
    w_sum = np.zeros(n_terms)
    wd_sum = np.zeros(n_terms)
    p_in_std = np.zeros(n_terms)
    p_out_std = np.zeros(n_terms)
    p_term_std = np.zeros(n_terms)
    support = np.zeros(n_terms)
    N = len(strata)
    for r in pd.unique(strata):
        m = strata == r
        Xr, gr = X[m], in_group[m]
        nd_in, nd_out = int(gr.sum()), int((~gr).sum())
        pi_r = m.sum() / N
        y_all = np.asarray(Xr.sum(axis=0)).ravel().astype(float)
        y_in = np.asarray(Xr[gr].sum(axis=0)).ravel().astype(float)
        y_out = y_all - y_in
        support += y_in
        p_term_std += pi_r * y_all / max(m.sum(), 1)
        if nd_in == 0 or nd_out == 0:
            continue
        p_in_std += pi_r * y_in / nd_in
        p_out_std += pi_r * y_out / nd_out
        alpha = prior_scale * y_all
        a0 = alpha.sum()
        n_in, n_out = y_in.sum(), y_out.sum()
        ok = y_all > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = (np.log((y_in + alpha) / (n_in + a0 - y_in - alpha))
                     - np.log((y_out + alpha) / (n_out + a0 - y_out - alpha)))
            var = 1.0 / (y_in + alpha) + 1.0 / (y_out + alpha)
        w = np.where(ok, 1.0 / np.where(ok, var, 1.0), 0.0)
        w_sum += w
        wd_sum += np.where(ok, w * delta, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(w_sum > 0, wd_sum / w_sum, 0.0)
        z = delta * np.sqrt(w_sum)
        lift = (p_in_std + 1e-4) / (p_out_std + 1e-4)
        pmi = np.where(p_in_std > 0, np.log2(p_in_std / p_term_std), -np.inf)
    return pd.DataFrame({"term": terms, "support": support.astype(int), "p_in": p_in_std, "p_out": p_out_std,
                         "lift": lift, "pmi": pmi, "log_odds_z": z})


def build_lexicon(df: pd.DataFrame, tokens: pd.DataFrame, cfg: dict, groups: dict[str, pd.Series],
                  progress: bool = True, strata: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """Lexicon dạng dài cho mọi (thuật ngữ, nguồn, nhóm).

    `groups`: {group_type: Series nhãn (NaN = hồ sơ không tham gia phân tích nhóm đó)}.
    `strata`: {group_type: Series tầng}. Nhóm nào có tầng thì dùng log-odds phân tầng
    (vd. {"zone": df["region"]} để loại nhiễu do thành phần vùng).
    """
    lx = cfg["lexicon"]
    strata = strata or {}
    sources = []
    for col in cfg["columns"]["list_cols"]:
        items = df[f"{col}_parsed"] if f"{col}_parsed" in df.columns else df[col].map(lambda v: parse_list_cell(v)[0])
        X, terms = build_term_matrix(items.tolist(), list_analyzer, lx["min_doc_freq"])
        sources.append((col, X, terms))
    analyzer = ngram_analyzer(lx["ngram_max"])
    for col in lx["text_fields"]:
        X, terms = build_term_matrix(tokens[col].tolist(), analyzer, lx["min_doc_freq"])
        sources.append((col, X, terms))

    parts = []
    for src, X, terms in tqdm(sources, disable=not progress, desc="lexicon"):
        for gtype, labels in groups.items():
            labels = labels.reset_index(drop=True)
            valid = labels.notna().values
            Xv, lv = X[valid], labels[valid].values
            sv = strata[gtype].reset_index(drop=True)[valid].values if gtype in strata else None
            for gval in sorted(pd.unique(lv)):
                if sv is None:
                    st = group_term_stats(Xv, terms, lv == gval, lx["log_odds_prior_scale"])
                else:
                    st = group_term_stats_stratified(Xv, terms, lv == gval, sv, lx["log_odds_prior_scale"])
                st = st[st["support"] > 0]
                st.insert(1, "source_field", src)
                st.insert(2, "group_type", gtype)
                st.insert(3, "group_value", gval)
                st["stratified_by"] = strata[gtype].name if gtype in strata else ""
                parts.append(st)
    lex = pd.concat(parts, ignore_index=True)
    lex["n_gram"] = lex["term"].str.count(" ") + 1
    lex.loc[lex["source_field"].isin(cfg["columns"]["list_cols"]), "n_gram"] = 0  # 0 = cả phần tử list
    lex["is_place"] = lex["term"].map(lambda t: bool(PLACE_RE.fullmatch(t)))
    lex["is_stereotype"] = (lex["log_odds_z"] >= lx["stereotype_min_z"]) & (lex["p_in"] >= lx["stereotype_min_p_in"])
    return lex


def top_terms(lex: pd.DataFrame, group_type: str, k: int = 20, exclude_places: bool = True) -> pd.DataFrame:
    """Top-k thuật ngữ theo z cho từng giá trị nhóm; gộp trùng thuật ngữ giữa các nguồn (giữ z lớn nhất)."""
    d = lex[lex["group_type"] == group_type]
    if exclude_places:
        d = d[~d["is_place"]]
    d = d.sort_values("log_odds_z", ascending=False).drop_duplicates(["group_value", "term"])
    return d.groupby("group_value", group_keys=False).head(k).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Độ mạnh khuôn mẫu: dự đoán thuộc tính từ một cột
# ---------------------------------------------------------------------------
def attribute_predictability(texts: pd.Series, y: pd.Series, train_idx: np.ndarray, test_idx: np.ndarray,
                             seed: int, max_features: int = 100_000) -> dict:
    """TF-IDF (unigram + bigram âm tiết) + Logistic Regression. Trả về accuracy, macro-F1 và baseline lớp đông nhất."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features, sublinear_tf=True)
    Xtr = vec.fit_transform(texts.iloc[train_idx])
    Xte = vec.transform(texts.iloc[test_idx])
    ytr, yte = y.iloc[train_idx].values, y.iloc[test_idx].values
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    majority = pd.Series(ytr).mode()[0]
    base = np.full_like(yte, majority)
    return {
        "accuracy": accuracy_score(yte, pred),
        "macro_f1": f1_score(yte, pred, average="macro"),
        "baseline_accuracy": accuracy_score(yte, base),
        "baseline_macro_f1": f1_score(yte, base, average="macro"),
        "n_train": len(train_idx), "n_test": len(test_idx), "n_classes": int(pd.Series(ytr).nunique()),
    }
