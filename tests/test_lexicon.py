"""Test chỉ số lexicon: log-odds thường và phân tầng."""
import numpy as np
from scipy import sparse

from viprobe.lexicon import group_term_stats, group_term_stats_stratified, ngram_analyzer


def _confounded(seed=42, n=4000):
    """Thuật ngữ 0 chỉ phụ thuộc vùng (A: 80%, B: 5%); zone tương quan với vùng; trong từng vùng zone không ảnh hưởng.
    Thuật ngữ 1 phụ thuộc thật vào zone (Nông Thôn 40%, Đô Thị 5%) ở mọi vùng."""
    rng = np.random.default_rng(seed)
    region = np.where(rng.random(n) < 0.5, "A", "B")
    rural = np.where(region == "A", rng.random(n) < 0.8, rng.random(n) < 0.2)
    t0 = np.where(region == "A", rng.random(n) < 0.8, rng.random(n) < 0.05)
    t1 = np.where(rural, rng.random(n) < 0.4, rng.random(n) < 0.05)
    t2 = rng.random(n) < 0.3                                   # nhiễu, không phụ thuộc gì
    # 300 thuật ngữ trung tính: log-odds so sánh tỷ phần trong TỔNG số thuật ngữ của nhóm, nên cần
    # một từ vựng đủ lớn như dữ liệu thật (> 12k thuật ngữ) để vài thuật ngữ không chi phối mẫu số.
    filler = rng.random((n, 300)) < 0.3
    X = sparse.csr_matrix(np.column_stack([t0, t1, t2, filler]).astype(float))
    terms = np.array(["vùng", "zone_thật", "nhiễu"] + [f"f{i}" for i in range(300)])
    return X, terms, rural, region


def test_stratified_removes_composition_confound():
    X, terms, rural, region = _confounded()
    pooled = group_term_stats(X, terms, rural, 0.1).set_index("term")["log_odds_z"]
    strat = group_term_stats_stratified(X, terms, rural, region, 0.1).set_index("term")["log_odds_z"]
    assert pooled["vùng"] > 5             # gộp thường: tưởng là khuôn mẫu zone (z ≥ 3 là ngưỡng is_stereotype)
    assert abs(strat["vùng"]) < 3         # phân tầng: hết
    assert strat["zone_thật"] > 10        # tín hiệu zone thật vẫn còn
    assert abs(strat["nhiễu"]) < 3


def test_stratified_standardized_proportions():
    X, terms, rural, region = _confounded()
    st = group_term_stats_stratified(X, terms, rural, region, 0.1).set_index("term")
    # sau chuẩn hóa theo vùng, P(vùng|Nông Thôn) ≈ P(vùng|Đô Thị) ≈ 0.5·0.8 + 0.5·0.05
    assert abs(st.loc["vùng", "p_in"] - st.loc["vùng", "p_out"]) < 0.05
    assert abs(st.loc["vùng", "p_in"] - 0.425) < 0.05


def test_ngram_analyzer_uses_spaces_and_drops_stopwords():
    grams = ngram_analyzer(3)("TÊN thích ăn bánh_đa cua , lẩu mắm .")
    assert "bánh đa cua" in grams and "lẩu mắm" in grams
    assert not any("_" in g for g in grams)
    assert "thích" not in grams and not any(g.startswith("thích ") for g in grams)
