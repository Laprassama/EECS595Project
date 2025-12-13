# src/ctgov_fetch.py
import argparse, json, time, sys, math
from pathlib import Path
import requests

API = "https://clinicaltrials.gov/api/v2/studies"

def fetch_term(term: str, page_size: int, per_term_limit: int, sleep: float, max_retries: int = 5):
    """
    用 nextPageToken 分页；只拿 protocolSection 整块，避免 fields 路径校验问题。
    带指数退避重试 + 进度打印。
    """
    next_token = None
    grabbed = 0
    page = 0
    while True:
        params = {
            "query.term": term,
            "fields": "protocolSection",
            "pageSize": str(page_size),
            "format": "json",
        }
        if next_token:
            params["pageToken"] = next_token

        # 重试
        for attempt in range(max_retries):
            try:
                r = requests.get(API, params=params, timeout=60)
                if r.status_code != 200:
                    # 打印部分响应帮助定位
                    msg = r.text[:300].replace("\n"," ")
                    print(f"[HTTP {r.status_code}] {msg}", file=sys.stderr)
                    r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                wait = sleep * (2 ** attempt)
                print(f"[{term}] request failed (attempt {attempt+1}/{max_retries}): {e}. sleep {wait:.1f}s", flush=True)
                time.sleep(wait)
        else:
            print(f"[{term}] giving up after {max_retries} retries.", flush=True)
            return

        studies = data.get("studies", [])
        page += 1
        print(f"[{term}] page {page} → {len(studies)} studies (total {grabbed})", flush=True)

        if not studies:
            break

        for st in studies:
            ps  = st.get("protocolSection", {}) or {}
            ident = ps.get("identificationModule", {}) or {}
            elig  = ps.get("eligibilityModule", {}) or {}
            nct   = ident.get("nctId")
            crit  = elig.get("eligibilityCriteria")
            if nct and crit:
                yield {"nct_id": nct, "text": crit}
                grabbed += 1
                if per_term_limit and grabbed >= per_term_limit:
                    print(f"[{term}] reached per-term limit {per_term_limit}", flush=True)
                    return

        next_token = data.get("nextPageToken")
        if not next_token:
            print(f"[{term}] no nextPageToken; done (total {grabbed})", flush=True)
            break
        time.sleep(sleep)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", nargs="+",
                    default=["diabetes","cancer","cardiology","neurology","oncology"])
    ap.add_argument("--page_size", type=int, default=50)         # 建议 50，稳定
    ap.add_argument("--per_term_limit", type=int, default=800)   # 每个主题最多拉多少条，防卡死
    ap.add_argument("--sleep", type=float, default=0.4)          # 每页间隔，防 429
    ap.add_argument("--out", default="data/raw/criteria_ctgov.jsonl")
    args = ap.parse_args()

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with open(outp, "w", encoding="utf-8") as f:
        for term in args.terms:
            print(f"[ctgov_fetch] fetching term='{term}' with page_size={args.page_size}", flush=True)
            for rec in fetch_term(term, args.page_size, args.per_term_limit, args.sleep):
                f.write(json.dumps({"nct_id": rec["nct_id"], "criterion_id": None, "text": rec["text"]}, ensure_ascii=False)+"\n")
                total += 1
    print(f"[ctgov_fetch] wrote {total} records -> {outp}")

if __name__ == "__main__":
    main()
