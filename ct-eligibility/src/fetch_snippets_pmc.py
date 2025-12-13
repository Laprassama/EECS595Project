# src/fetch_snippets_pmc.py
import argparse, json, requests, time
from pathlib import Path

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="case report")
    ap.add_argument("--pages", type=int, default=100)
    ap.add_argument("--page_size", type=int, default=100)
    ap.add_argument("--out", default="data/raw/snippets.jsonl")
    args = ap.parse_args()

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(outp, "w", encoding="utf-8") as f:
        for page in range(1, args.pages + 1):
            params = {
                "query": args.query,
                "pageSize": args.page_size,
                "format": "json",
                "resultType": "core",
                "page": page,
            }
            r = requests.get(API, params=params, timeout=30)
            if r.status_code != 200:
                print("[HTTP ERROR]", r.status_code, r.text[:200])
                break
            data = r.json()
            for rec in data.get("resultList", {}).get("result", []):
                if "title" in rec and "abstractText" in rec:
                    n += 1
                    f.write(json.dumps({
                        "note_id": f"pmc_{n}",
                        "section": "abstract",
                        "text": rec["abstractText"].replace("\n", " ")
                    }, ensure_ascii=False) + "\n")
            print(f"[pmc] page {page} done, total {n}", flush=True)
            time.sleep(0.3)
    print(f"[pmc] wrote {n} snippets → {outp}")

if __name__ == "__main__":
    main()
