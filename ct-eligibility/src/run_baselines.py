import json
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parents[1]
pairs_path = BASE/"data/processed/pairs.jsonl"
report_csv = BASE/"reports/baseline_results_new.csv"
latex_path = BASE/"reports/latex_table.txt"
report_csv.parent.mkdir(parents=True, exist_ok=True)

def read_jsonl(p):
    with open(p,"r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

pairs = list(read_jsonl(pairs_path))
labels_true = [p["label"] for p in pairs]
classes = ["SATISFIED","NOT_SATISFIED","UNCERTAIN"]

def macro_f1(y_true, y_pred):
    f1s = []
    for c in classes:
        tp = sum((a==c and b==c) for a,b in zip(y_true,y_pred))
        fp = sum((a!=c and b==c) for a,b in zip(y_true,y_pred))
        fn = sum((a==c and b!=c) for a,b in zip(y_true,y_pred))
        prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
        rec  = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1 = (2*prec*rec/(prec+rec)) if (prec+rec)>0 else 0.0
        f1s.append(f1)
    return sum(f1s)/len(f1s)

# Random (uniform)
import random
random.seed(42)
pred_random = [random.choice(classes) for _ in labels_true]

# Majority
major = Counter(labels_true).most_common(1)[0][0]
pred_major = [major for _ in labels_true]

# Keyword/Regex Rules (复用 gold-ish 逻辑作为示例)
import re
def rule_predict(c, s):
    t, x = c.lower(), s.lower()
    is_excl = "exclusion" in t
    if "age" in t and "≥" in t:
        m = re.search(r"(\d+)[- ]?year[- ]?old", x)
        if not m: return "UNCERTAIN"
        return "SATISFIED" if int(m.group(1))>=18 else "NOT_SATISFIED"
    if "seizure" in t:
        if "rule out" in x or "family history" in x: return "UNCERTAIN"
        if "no history of seizure" in x or "no history of seizures" in x:
            return "NOT_SATISFIED" if is_excl else "SATISFIED"
        return "SATISFIED" if "seizure" in x else "NOT_SATISFIED"
    if "hba1c" in t and "≤" in t:
        m = re.search(r"hba1c[^0-9]*([0-9]+(?:\.[0-9]+)?)", x)
        if not m: return "UNCERTAIN"
        return "SATISFIED" if float(m.group(1))<=7.0 else "NOT_SATISFIED"
    if "egfr" in t and "≥" in t:
        m = re.search(r"egfr[^0-9]*([0-9]+(?:\.[0-9]+)?)", x)
        if not m: return "UNCERTAIN"
        return "SATISFIED" if float(m.group(1))>=60 else "NOT_SATISFIED"
    if "insulin" in t:
        if "no insulin" in x: return "NOT_SATISFIED"
        return "SATISFIED" if "insulin" in x else "UNCERTAIN"
    if "pregnancy" in t:
        if "denies pregnancy" in x or "hcg negative" in x: return "NOT_SATISFIED"
        if "pregnan" in x or "hcg positive" in x: return "SATISFIED"
        return "UNCERTAIN"
    return "UNCERTAIN"

pred_rules = [rule_predict(p["criterion_text"], p["snippet_text"]) for p in pairs]

# 简化 BM25-like（占位；可后续替换成 rank_bm25）
def tok(s): 
    import re
    return re.findall(r"[A-Za-z0-9\.%]+", s.lower())

from collections import Counter as C
from math import log
def bm25_score(q, d, k1=1.5, b=0.75):
    q, d = tok(q), tok(d)
    freqs = C(d)
    N = 1; dl=len(d); avgdl=dl if dl>0 else 1
    score=0.0
    for term in q:
        f = freqs.get(term,0)
        if f==0: continue
        idf = log((N-0+0.5)/(0+0.5)+1)
        score += idf * (f*(k1+1))/(f + k1*(1-b + b*dl/avgdl))
    return score

def bm25_predict(c, s, tau=1.2):
    return "SATISFIED" if bm25_score(c,s)>=tau else "NOT_SATISFIED"

pred_bm25 = [bm25_predict(p["criterion_text"], p["snippet_text"]) for p in pairs]

def eval_row(name, ypred):
    return {"Model": name, "MacroF1": macro_f1(labels_true, ypred)}

rows = [
    eval_row("Random", pred_random),
    eval_row("Majority", pred_major),
    eval_row("Keyword/Regex Rules", pred_rules),
    eval_row("BM25-like", pred_bm25),
]

# CSV
import csv
with open(report_csv,"w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["Model","MacroF1"])
    w.writeheader()
    for r in rows: w.writerow(r)

# LaTeX
latex = "\\begin{tabular}{lc}\n\\toprule\nModel & Macro-F1\\\\\\midrule\n"
for r in rows:
    latex += f"{r['Model']} & {r['MacroF1']:.2f}\\\\\n"
latex += "\\bottomrule\n\\end{tabular}\n"
with open(latex_path,"w",encoding="utf-8") as f:
    f.write(latex)

print("Saved:", report_csv)
print("Saved:", latex_path)
