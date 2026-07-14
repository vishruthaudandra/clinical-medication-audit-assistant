# fetch_cases.py — Pull real clinical case reports from PubMed Central
# Run: python fetch_cases.py

import logging
import requests, os, time, re

OUTPUT_DIR = "data/clinical_notes"
os.makedirs(OUTPUT_DIR, exist_ok=True)
logger = logging.getLogger(__name__)

SEARCH_QUERIES = [
    "adverse drug reaction case report",
    "drug induced liver injury case report",
    "drug hypersensitivity case report",
    "antibiotic adverse effect clinical case",
    "drug toxicity overdose case report",
    "medication error clinical note",
    "drug interaction adverse event case",
]

PMC_SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PMC_FETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

def search_pmc(query, max_results=5):
    try:
        r = requests.get(PMC_SEARCH, params={
            "db": "pmc", "term": query + " AND case report[pt]",
            "retmax": max_results, "retmode": "json", "sort": "relevance"
        }, timeout=10)
        return r.json().get("esearchresult", {}).get("idlist", [])
    except Exception as e:
        logger.warning("PubMed Central search failed for %s: %s", query, e)
        return []

def fetch_article_text(pmc_id):
    try:
        r = requests.get(PMC_FETCH, params={
            "db": "pmc", "id": pmc_id, "retmode": "text", "rettype": "full"
        }, timeout=15)
        return r.text if r.status_code == 200 else ""
    except Exception as exc:
        logger.warning("PubMed Central fetch failed for %s: %s", pmc_id, exc)
        return ""

def extract_case_section(raw):
    for pattern in [
        r'(?i)(case\s+report|case\s+presentation)(.*?)(?=discussion|conclusion|references|$)',
        r'(?i)(patient\s+history|clinical\s+presentation)(.*?)(?=discussion|conclusion|references|$)',
    ]:
        m = re.search(pattern, raw, re.DOTALL)
        if m:
            section = re.sub(r'\n{3,}', '\n\n', m.group(2).strip())
            if len(section) > 200:
                return section[:3000]
    lines = [l.strip() for l in raw.split('\n') if len(l.strip()) > 80]
    return '\n'.join(lines[:20]) if lines else ""

def run_fetcher(max_per_query=5, total_target=30):
    print(f"\n[MedAudit] Fetching clinical notes from PubMed Central... Target: {total_target}\n")
    existing = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".txt")]
    nums = set()
    for f in existing:
        m = re.search(r'(\d+)', f)
        if m: nums.add(int(m.group(1)))
    case_num = max(nums) + 1 if nums else len(existing) + 1
    saved, seen = 0, set()

    for query in SEARCH_QUERIES:
        if saved >= total_target: break
        print(f"Searching: '{query}'")
        for pmc_id in search_pmc(query, max_per_query):
            if saved >= total_target or pmc_id in seen: continue
            seen.add(pmc_id)
            print(f"  Fetching PMC{pmc_id}...")
            raw = fetch_article_text(pmc_id)
            if not raw: continue
            text = extract_case_section(raw)
            if len(text) < 150:
                print("  [skip] Too short"); continue
            fname = f"pmc_case{case_num:02d}.txt"
            with open(os.path.join(OUTPUT_DIR, fname), "w", encoding="utf-8") as f:
                f.write(text)
            print(f"  ✓ Saved: {fname}")
            case_num += 1; saved += 1
            time.sleep(0.4)

    print(f"\n[Done] {saved} new cases saved. Total: {len(os.listdir(OUTPUT_DIR))}")

if __name__ == "__main__":
    run_fetcher()
