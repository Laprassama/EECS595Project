# src/segment_criteria.py
import json, re
from pathlib import Path

inp = Path("data/raw/criteria_ctgov.jsonl")
out = Path("data/raw/criteria_atomic.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)

def read_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def segment_text(t):
    # 去掉标题与多余符号
    t = re.sub(r"(?i)(inclusion criteria:|exclusion criteria:)", "", t)
    t = t.replace("\r", "\n")
    parts = re.split(r"[\n•;•\-–••]|(?<=\.)\s+", t)
    segs = []
    for p in parts:
        s = p.strip(" -•;\n\t")
        if len(s.split()) >= 4 and len(s) < 300:
            segs.append(s)
    return segs

total_in, total_out = 0, 0
with open(out, "w", encoding="utf-8") as f:
    for rec in read_jsonl(inp):
        total_in += 1
        for seg in segment_text(rec["text"]):
            total_out += 1
            f.write(json.dumps({
                "nct_id": rec["nct_id"],
                "criterion_id": f"{rec['nct_id']}_{total_out}",
                "text": seg
            }, ensure_ascii=False) + "\n")

print(f"Segmented {total_in} trials → {total_out} atomic criteria")
print(f"Wrote {out}")
