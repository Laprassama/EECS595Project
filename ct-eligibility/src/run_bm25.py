# src/run_bm25.py
import json, re, csv, argparse
from pathlib import Path
from typing import List, Tuple
import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parents[1]
PAIRS_PATH = BASE / "data/processed/pairs.jsonl"
OUT_DIR = BASE / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH   = OUT_DIR / "bm25_results.csv"
LATEX_PATH = OUT_DIR / "latex_table_bm25.txt"
REPORT_TXT = OUT_DIR / "bm25_classification_report.txt"
CM_TXT     = OUT_DIR / "bm25_confusion_matrix.txt"
PARAMS_JSON= OUT_DIR / "bm25_best_params.json"

CLASSES = ["SATISFIED", "NOT_SATISFIED", "UNCERTAIN"]

# ---------------- Utils ----------------
def read_jsonl(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def tok(s: str) -> List[str]:
    """轻度归一化 + token 化（让数值/比较符更稳定）"""
    s = s.lower()
    s = s.replace("≥", ">=").replace("≤", "<=").replace("≧", ">=").replace("≦", "<=")
    s = re.sub(r"\b(\d+)\s*%\b", r"\1percent", s)
    s = re.sub(r"hba1c\s*([0-9]+(?:\.[0-9]+)?)", r"hba1c_\1", s)
    s = re.sub(r"egfr\s*([0-9]+(?:\.[0-9]+)?)", r"egfr_\1", s)
    return re.findall(r"[a-z0-9_\.%>=<]+", s)

def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=CLASSES, average="macro")

def bm25_score_single(bm25: BM25Okapi, q_tokens: List[str], doc_idx: int) -> float:
    """对第 doc_idx 个文档（snippet）计算 query 的 BM25 分数（O(|q|)）"""
    k1 = bm25.k1
    b  = bm25.b
    avgdl = bm25.avgdl
    idf = bm25.idf
    freqs = bm25.doc_freqs[doc_idx]
    dl = bm25.doc_len[doc_idx]
    score = 0.0
    for term in q_tokens:
        f = freqs.get(term, 0)
        if f == 0: 
            continue
        term_idf = idf.get(term, 0.0)
        denom = f + k1 * (1 - b + b * dl / avgdl)
        score += term_idf * (f * (k1 + 1)) / denom
    return score

def predict_from_scores(scores_norm: np.ndarray, low: float, high: float) -> List[str]:
    yhat = []
    for s in scores_norm:
        if s >= high:
            yhat.append("SATISFIED")
        elif s <= low:
            yhat.append("NOT_SATISFIED")
        else:
            yhat.append("UNCERTAIN")
    return yhat

# -------------- Main -------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(PAIRS_PATH))
    ap.add_argument("--test_size", type=float, default=0.2, help="test 占比")
    ap.add_argument("--seed", type=int, default=42)
    # 阈值搜索范围（分位数）
    ap.add_argument("--low_grid",  default="0.30,0.35,0.40,0.45,0.50")
    ap.add_argument("--high_grid", default="0.55,0.60,0.65,0.70,0.75,0.80")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    pairs = list(read_jsonl(Path(args.pairs)))
    if not pairs:
        raise ValueError("pairs.jsonl 为空，请先运行 build_pairs.py")

    # 文本与标签
    crit = [p["criterion_text"] for p in pairs]
    snip = [p["snippet_text"]   for p in pairs]
    y    = [p["label"]          for p in pairs]

    # 划分 dev/test（避免在 test 上调参）
    idx = np.arange(len(pairs))
    idx_dev, idx_test, y_dev, y_test = train_test_split(
        idx, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # 构建 BM25 语料（按 pairs 顺序）
    docs = [tok(s) for s in snip]
    bm25 = BM25Okapi(docs)

    # 计算每个 pair 的分数（dev/test 分开），并使用 dev 的 min/max 做归一化
    def compute_scores(indices: np.ndarray) -> np.ndarray:
        sc = np.zeros(len(indices), dtype=float)
        for j, i in enumerate(indices):
            sc[j] = bm25_score_single(bm25, tok(crit[i]), i)
        return sc

    scores_dev  = compute_scores(idx_dev)
    min_d, max_d = float(scores_dev.min()), float(scores_dev.max())
    scores_dev_n = (scores_dev - min_d) / (max_d - min_d + 1e-8)

    scores_test = compute_scores(idx_test)
    scores_test_n = (scores_test - min_d) / (max_d - min_d + 1e-8)  # 用 dev 的 min/max 归一化

    # 网格调参（在 dev 上）
    low_grid  = [float(x) for x in args.low_grid.split(",")]
    high_grid = [float(x) for x in args.high_grid.split(",")]

    best = {"f1": -1.0, "low": None, "high": None}
    for lo in low_grid:
        for hi in high_grid:
            if lo >= hi: 
                continue
            yhat_dev = predict_from_scores(scores_dev_n, lo, hi)
            f1 = macro_f1(y_dev, yhat_dev)
            if args.verbose:
                print(f"[grid] low={lo:.2f} high={hi:.2f} -> Macro-F1={f1:.4f}")
            if f1 > best["f1"]:
                best = {"f1": f1, "low": lo, "high": hi}

    # 用最佳阈值在 test 评估
    yhat_test = predict_from_scores(scores_test_n, best["low"], best["high"])
    f1_macro  = macro_f1(y_test, yhat_test)

    # 报告与导出
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(f"Best thresholds (dev): low={best['low']:.2f}, high={best['high']:.2f}, "
                f"dev Macro-F1={best['f1']:.4f}\n\n")
        f.write(classification_report(y_test, yhat_test, labels=CLASSES, digits=3))

    cm = confusion_matrix(y_test, yhat_test, labels=CLASSES)
    with open(CM_TXT, "w", encoding="utf-8") as f:
        f.write("Confusion Matrix (rows=true, cols=pred):\n\t" + "\t".join(CLASSES) + "\n")
        for i, row in enumerate(cm):
            f.write(CLASSES[i] + "\t" + "\t".join(map(str, row)) + "\n")

    # 结果 CSV
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Model", "MacroF1", "LowThresh", "HighThresh"])
        w.writeheader()
        w.writerow({
            "Model": "BM25 (dev-tuned)",
            "MacroF1": f1_macro,
            "LowThresh": best["low"],
            "HighThresh": best["high"],
        })

    # LaTeX 表
    def fmt(x):
        return "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))

    latex = "\\begin{tabular}{lccc}\n\\toprule\nModel & Macro-F1 & Low & High\\\\\\midrule\n"
    latex += f"BM25 (dev-tuned) & {fmt(f1_macro)} & {fmt(best['low'])} & {fmt(best['high'])}\\\\\n"
    latex += "\\bottomrule\n\\end{tabular}\n"
    with open(LATEX_PATH, "w", encoding="utf-8") as f:
        f.write(latex)

    with open(PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump({"low": best["low"], "high": best["high"], "dev_macro_f1": best["f1"],
                   "min_dev": min_d, "max_dev": max_d}, f, ensure_ascii=False, indent=2)

    print(f"[RESULT] BM25 Macro-F1 (test) = {f1_macro:.3f} | best low={best['low']:.2f}, high={best['high']:.2f}")
    print(f"Saved -> {CSV_PATH}")
    print(f"Saved -> {LATEX_PATH}")
    print(f"Saved -> {REPORT_TXT}")
    print(f"Saved -> {CM_TXT}")
    print(f"Saved -> {PARAMS_JSON}")

if __name__ == "__main__":
    main()
