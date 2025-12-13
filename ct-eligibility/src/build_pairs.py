# src/build_pairs.py
import json, re, random, argparse
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parents[1]

def read_jsonl(p: Path, limit: int | None = None):
    n = 0
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)
            n += 1
            if limit is not None and n >= limit:
                break

# ---------- 规则打标签（弱标注） ----------
def label_pair(crit_text: str, snip_text: str) -> str:
    t = crit_text.lower()
    s = snip_text.lower()
    is_excl = ("exclusion" in t) or ("exclude" in t)

    # 年龄阈值：Age ≥ 18
    if "age" in t and ("≥" in t or ">=" in t):
        m = re.search(r"(\d+)[- ]?year[- ]?old", s)
        if m:
            age = int(m.group(1))
            return "SATISFIED" if age >= 18 else "NOT_SATISFIED"
        return "UNCERTAIN"

    # 癫痫史（排除项）
    if "seizure" in t:
        if "rule out" in s or "family history" in s:
            return "UNCERTAIN"
        if "no history of seizure" in s or "no history of seizures" in s:
            return "NOT_SATISFIED" if is_excl else "SATISFIED"
        if "seizure" in s:
            return "SATISFIED"
        return "NOT_SATISFIED"

    # HbA1c ≤ 7%
    if ("hba1c" in t or "glycated hemoglobin" in t) and ("≤" in t or "<=" in t):
        m = re.search(r"hba1c[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*%", s, re.I)
        if m:
            val = float(m.group(1))
            return "SATISFIED" if val <= 7.0 else "NOT_SATISFIED"
        return "UNCERTAIN"

    # eGFR ≥ 60
    if "egfr" in t and ("≥" in t or ">=" in t):
        m = re.search(r"egfr[^0-9]*([0-9]+(?:\.[0-9]+)?)", s, re.I)
        if m:
            val = float(m.group(1))
            return "SATISFIED" if val >= 60 else "NOT_SATISFIED"
        return "UNCERTAIN"

    # 胰岛素用药
    if "insulin" in t:
        if "no insulin" in s:
            return "NOT_SATISFIED"
        if "insulin" in s:
            return "SATISFIED"
        return "UNCERTAIN"

    # 妊娠（排除项）
    if "pregnancy" in t or "pregnan" in t:
        if "denies pregnancy" in s or "hcg negative" in s:
            return "NOT_SATISFIED"
        if "pregnan" in s or "hcg positive" in s:
            return "SATISFIED"
        return "UNCERTAIN"

    # 默认：多数情况下不满足（近似负例）
    return "NOT_SATISFIED"

# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--criteria", default="data/raw/criteria_atomic.jsonl",
                    help="优先使用原子标准；若不存在将自动回退到 ctgov 或 criteria.jsonl")
    ap.add_argument("--snippets", default="data/raw/snippets.jsonl")
    ap.add_argument("--out", default="data/processed/pairs.jsonl")

    ap.add_argument("--max_criteria", type=int, default=5000)
    ap.add_argument("--max_snippets", type=int, default=10000)
    ap.add_argument("--snips_per_crit", type=int, default=10,
                    help="每条 criterion 随机配多少个 snippet")
    ap.add_argument("--max_pairs", type=int, default=200000,
                    help="全局最多写出多少对（避免无限笛卡尔积）")

    ap.add_argument("--noise_rate", type=float, default=0.10,
                    help="标签噪声比例（0~1），模拟弱标注；设为0则不注入噪声")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)

    # 解析输入路径（带回退）
    c_path = BASE / args.criteria
    if not c_path.exists():
        # 回退到 ctgov 原始文件或你旧版的 criteria.jsonl
        if (BASE / "data/raw/criteria_ctgov.jsonl").exists():
            c_path = BASE / "data/raw/criteria_ctgov.jsonl"
        elif (BASE / "data/raw/criteria.jsonl").exists():
            c_path = BASE / "data/raw/criteria.jsonl"
        else:
            raise FileNotFoundError("未找到 criteria 文件，请先运行 ctgov_fetch 或放入 criteria.jsonl")

    s_path = BASE / args.snippets
    if not s_path.exists():
        raise FileNotFoundError("未找到 snippets.jsonl，请先运行 fetch_snippets_pmc 或准备笔记片段")

    outp = BASE / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)

    # 读取并采样
    criteria = list(read_jsonl(c_path, limit=args.max_criteria))
    snippets = list(read_jsonl(s_path, limit=args.max_snippets))
    if len(criteria) == 0 or len(snippets) == 0:
        raise ValueError("criteria 或 snippets 为空，请检查输入文件。")

    random.shuffle(criteria)
    random.shuffle(snippets)

    # 写出（流式）
    n_written = 0
    y_counter = Counter()
    with open(outp, "w", encoding="utf-8") as f:
        for c in criteria:
            # 为每条 criterion 采样若干 snippet（不放回）
            k = min(args.snips_per_crit, len(snippets))
            sampled = random.sample(snippets, k=k)

            for s in sampled:
                y = label_pair(c["text"], s["text"])

                # ---- 噪声注入：模拟弱标注（可关掉或调小） ----
                if args.noise_rate > 0 and random.random() < args.noise_rate:
                    y = random.choice(["SATISFIED", "NOT_SATISFIED", "UNCERTAIN"])
                # ------------------------------------------------

                rec = {
                    "nct_id": c.get("nct_id"),
                    "criterion_id": c.get("criterion_id"),
                    "criterion_text": c["text"],
                    "note_id": s["note_id"],
                    "section": s.get("section", ""),
                    "snippet_text": s["text"],
                    "label": y
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                y_counter[y] += 1
                n_written += 1

                if n_written >= args.max_pairs:
                    break
            if n_written >= args.max_pairs:
                break

    # 打印统计
    total = sum(y_counter.values())
    dist = ", ".join([f"{k}:{v} ({v/total:.2%})" for k, v in y_counter.items()])
    print(f"[build_pairs] wrote {n_written} pairs -> {outp}")
    print(f"[build_pairs] label distribution: {dist}")

if __name__ == "__main__":
    main()
