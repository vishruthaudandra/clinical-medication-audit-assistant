#!/usr/bin/env python
"""Small offline harness for MedAudit reasoning quality.

Runs the current case set through the lightweight clinical reasoner and reports:
- checklist coverage against heuristically detectable criteria
- differential diagnosis top-1/top-3 accuracy against heuristic labels
- basic entity extraction counts
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics as stats
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from clinical_reasoner import (  # noqa: E402
    DRESS_CRITERIA,
    DIFFERENTIAL_HINTS,
    assess_case,
)
from intake_agent import extract_profile  # noqa: E402


CASE_DIR = ROOT / "data" / "clinical_notes"
logger = logging.getLogger(__name__)


def load_cases(case_dir: Path) -> dict[str, str]:
    cases: dict[str, str] = {}
    if not case_dir.exists():
        return cases
    for path in sorted(case_dir.glob("*.txt")):
        try:
            cases[path.name] = path.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception as exc:
            logger.warning("Could not read case file %s: %s", path, exc)
            continue
    return cases


def expected_checklist(note: str) -> set[str]:
    lower = note.lower()
    expected = set()
    for name, terms in DRESS_CRITERIA:
        if any(term in lower for term in terms):
            expected.add(name)
    return expected


def expected_differential(note: str) -> str:
    lower = note.lower()
    has = lambda *terms: any(term in lower for term in terms)

    if has("blisters", "mucosal", "desquamation", "epidermal"):
        return "SJS/TEN"
    if has("rifampin", "rifampicin") and has("hemolysis", "haptoglobin", "ldh", "pigmented casts", "dialysis", "creatinine"):
        return "drug-induced hemolytic anemia + acute kidney injury"
    if has("rash", "fever", "eosinophilia", "lymphadenopathy", "facial edema"):
        return "DRESS"
    if has("viral", "upper respiratory", "infection") and has("rash", "exanthem"):
        return "viral exanthem"
    if has("infection", "sepsis", "bacterial") and has("rash", "exanthem"):
        return "infection-related rash"
    if has("rash", "pruritus", "itching", "morbilliform"):
        return "simple drug eruption"
    if has("autoimmune", "vasculitis", "lupus", "systemic"):
        return "autoimmune/inflammatory"
    return "insufficient evidence"


def safe_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_case(name: str, note: str) -> dict:
    profile = extract_profile(note)
    reasoning = assess_case(note, profile, [], [], [])

    checklist = reasoning.get("criteria_checklist", [])
    predicted = {item["criterion"] for item in checklist if item.get("status") == "met"}
    expected = expected_checklist(note)
    tp = len(predicted & expected)
    precision = tp / len(predicted) if predicted else (1.0 if not expected else 0.0)
    recall = tp / len(expected) if expected else (1.0 if not predicted else 0.0)

    differential = reasoning.get("differential_diagnosis", [])
    top1 = differential[0]["diagnosis"] if differential else "insufficient evidence"
    top3 = [item["diagnosis"] for item in differential[:3]]
    expected_dx = expected_differential(note)

    return {
        "case": name,
        "checklist_expected": sorted(expected),
        "checklist_predicted": sorted(predicted),
        "checklist_precision": round(precision, 3),
        "checklist_recall": round(recall, 3),
        "checklist_f1": round(safe_f1(precision, recall), 3),
        "differential_expected": expected_dx,
        "differential_top1": top1,
        "differential_top3": top3,
        "differential_top1_hit": top1.lower() == expected_dx.lower(),
        "differential_top3_hit": expected_dx.lower() in {item.lower() for item in top3},
        "entities": reasoning.get("entities", {}),
        "decision": reasoning.get("decision_model", {}),
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}

    precision = stats.mean(row["checklist_precision"] for row in rows)
    recall = stats.mean(row["checklist_recall"] for row in rows)
    f1 = stats.mean(row["checklist_f1"] for row in rows)
    top1 = sum(1 for row in rows if row["differential_top1_hit"]) / len(rows)
    top3 = sum(1 for row in rows if row["differential_top3_hit"]) / len(rows)
    avg_entities = stats.mean(len(row["entities"].get("drugs", [])) for row in rows)
    avg_symptoms = stats.mean(len(row["entities"].get("symptoms", [])) for row in rows)

    return {
        "cases": len(rows),
        "mean_checklist_precision": round(precision, 3),
        "mean_checklist_recall": round(recall, 3),
        "mean_checklist_f1": round(f1, 3),
        "differential_top1_accuracy": round(top1, 3),
        "differential_top3_accuracy": round(top3, 3),
        "avg_drug_entities": round(avg_entities, 2),
        "avg_symptom_entities": round(avg_symptoms, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MedAudit reasoning on the case set.")
    parser.add_argument("--case-dir", default=str(CASE_DIR), help="Folder with clinical note .txt files")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of cases")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    args = parser.parse_args()

    cases = load_cases(Path(args.case_dir))
    rows = []
    for idx, (name, note) in enumerate(cases.items(), start=1):
        if args.limit and idx > args.limit:
            break
        rows.append(score_case(name, note))

    summary = summarize(rows)
    payload = {"summary": summary, "cases": rows}

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print("MedAudit reasoning evaluation")
        print(f"Cases: {summary.get('cases', 0)}")
        print(
            "Checklist: "
            f"precision={summary.get('mean_checklist_precision', 0):.3f} "
            f"recall={summary.get('mean_checklist_recall', 0):.3f} "
            f"f1={summary.get('mean_checklist_f1', 0):.3f}"
        )
        print(
            "Differential: "
            f"top1={summary.get('differential_top1_accuracy', 0):.3f} "
            f"top3={summary.get('differential_top3_accuracy', 0):.3f}"
        )
        print(
            "Entities: "
            f"avg_drugs={summary.get('avg_drug_entities', 0):.2f} "
            f"avg_symptoms={summary.get('avg_symptom_entities', 0):.2f}"
        )
        print()
        for row in rows[:5]:
            print(
                f"{row['case']}: checklist_f1={row['checklist_f1']:.3f}, "
                f"expected_dx={row['differential_expected']}, top1={row['differential_top1']}, "
                f"top3={', '.join(row['differential_top3']) or 'none'}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
