import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, average_precision_score
)
from sklearn.model_selection import GridSearchCV

BASE = Path(__file__).resolve().parents[1]
PAIRS = BASE / "data/processed/pairs.jsonl"
OUT_DIR = BASE / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT_DIR / "tfidf_lr_results.csv"
LATEX_PATH = OUT_DIR / "latex_table_tfidf_lr.txt"
CLF_REPORT_PATH = OUT_DIR / "tfidf_lr_classification_report.txt"
CM_PATH = OUT_DIR / "tfidf_lr_confusion_matrix.txt"

CLASSES = ["SATISFIED", "NOT_SATISFIED", "UNCERTAIN"]

def read_pairs(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def make_text(row, sep_token="[SEP]"):
    # 把 criterion 和 snippet 拼接；保留提示 token
    return f"CRITERION: {row['criterion_text']} {sep_token} SNIPPET: {row['snippet_text']}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(PAIRS))
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use_cv", action="store_true", help="启用3折小网格搜索 (C in {0.3,1,3})")
    ap.add_argument("--max_features_word", type=int, default=200000)
    ap.add_argument("--max_features_char", type=int, default=200000)
    args = ap.parse_args()

    pairs = read_pairs(Path(args.pairs))
    if len(pairs) < 100:
        print(f"[warn] pairs太少：{len(pairs)}，建议先扩大数据规模再跑。")

    texts = [make_text(r) for r in pairs]
    y = [r["label"] for r in pairs]

    # 三分类拆分
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # TF-IDF (词 + 字符) 特征
    word_vec = TfidfVectorizer(
        ngram_range=(1,2),
        max_features=args.max_features_word,
        min_df=2,
        strip_accents="unicode",
        lowercase=True
    )
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3,5),
        max_features=args.max_features_char,
        min_df=2,
        lowercase=True
    )
    vec = FeatureUnion([("word", word_vec), ("char", char_vec)])

    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    # 逻辑回归（OvR 三分类）
    base_clf = LogisticRegression(
        solver="liblinear",  # 稳定 & 轻量
        max_iter=1000,
        class_weight="balanced"  # 缓解类别不均衡
    )

    if args.use_cv:
        # 小网格 + 3折
        param_grid = {"C": [0.3, 1.0, 3.0]}
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
        clf = GridSearchCV(base_clf, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1, verbose=1)
        clf.fit(Xtr, y_train)
        best_clf = clf.best_estimator_
        print(f"[cv] best C = {clf.best_params_['C']}")
    else:
        best_clf = base_clf.fit(Xtr, y_train)

    y_pred = best_clf.predict(Xte)
    macro_f1 = f1_score(y_test, y_pred, labels=CLASSES, average="macro")

    # 二分类（SATISFIED vs 其他）
    y_test_bin = np.array([1 if v == "SATISFIED" else 0 for v in y_test])
    # 使用 predict_proba 的 SATISFIED 概率（若无则退回 decision_function）
    if hasattr(best_clf, "predict_proba"):
        proba = best_clf.predict_proba(Xte)
        # 找到 SATISFIED 的列索引
        class_to_idx = {c: i for i, c in enumerate(best_clf.classes_)}
        sat_idx = class_to_idx.get("SATISFIED", 0)
        y_score = proba[:, sat_idx]
    else:
        # 退化：用决策分数（OvR）
        dec = best_clf.decision_function(Xte)
        if dec.ndim == 1:
            y_score = dec
        else:
            class_to_idx = {c: i for i, c in enumerate(best_clf.classes_)}
            sat_idx = class_to_idx.get("SATISFIED", 0)
            y_score = dec[:, sat_idx]

    try:
        auroc = roc_auc_score(y_test_bin, y_score)
        auprc = average_precision_score(y_test_bin, y_score)
    except Exception:
        auroc = None
        auprc = None

    # === 输出：分类报告 & 混淆矩阵 ===
    with open(CLF_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, y_pred, labels=CLASSES, digits=3))
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    with open(CM_PATH, "w", encoding="utf-8") as f:
        f.write("Confusion Matrix (rows=true, cols=pred):\n")
        f.write("\t" + "\t".join(CLASSES) + "\n")
        for i, row in enumerate(cm):
            f.write(CLASSES[i] + "\t" + "\t".join(map(str, row)) + "\n")

    # === 输出：CSV & LaTeX 表 ===
    import csv
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Model", "MacroF1", "AUROC", "AUPRC"])
        w.writeheader()
        w.writerow({
            "Model": "TFIDF+LR",
            "MacroF1": macro_f1,
            "AUROC": auroc if auroc is not None else "",
            "AUPRC": auprc if auprc is not None else ""
        })

    def fmt(x):
        if x is None or x == "":
            return "-"
        try:
            return f"{float(x):.2f}"
        except Exception:
            return str(x)

    latex = "\\begin{tabular}{lccc}\n\\toprule\nModel & Macro-F1 & AUROC & AUPRC\\\\\\midrule\n"
    latex += f"TFIDF+LR & {fmt(macro_f1)} & {fmt(auroc)} & {fmt(auprc)}\\\\\n"
    latex += "\\bottomrule\n\\end{tabular}\n"
    with open(LATEX_PATH, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"[RESULT] Macro-F1={macro_f1:.3f}, AUROC={fmt(auroc)}, AUPRC={fmt(auprc)}")
    print(f"Saved CSV -> {CSV_PATH}")
    print(f"Saved LaTeX -> {LATEX_PATH}")
    print(f"Saved report -> {CLF_REPORT_PATH}")
    print(f"Saved CM -> {CM_PATH}")

if __name__ == "__main__":
    main()
