# src/hallucination_detector.py
# Grounded Faithfulness Checking for LLM outputs

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from clinical_reasoner import (
    CONDITION_ALIASES,
    DRUG_CANONICAL_LOOKUP,
    DRUG_ALIASES,
    SYMPTOM_ALIASES,
    canonicalize_text,
    extract_entities,
    split_sentences,
)


GROUNDING_MARKERS = [
    "after",
    "before",
    "within",
    "during",
    "following",
    "on day",
    "day",
    "week",
    "started",
    "stopped",
    "discontinued",
    "resolved",
    "improved",
    "worsened",
    "should",
    "must",
    "avoid",
    "contraindicated",
    "recommended",
    "evidence",
    "risk",
    "severity",
    "interaction",
    "grounded",
    "supported",
]

MIN_GROUNDING_OVERLAP = 0.35

PROTOCOL_MARKERS = [
    "protocol",
    "guideline",
    "recommendation",
    "should",
    "must",
    "required",
    "avoid",
    "contraindicated",
]

SEVERITY_MARKERS = ["critical", "high", "severe", "urgent", "immediately", "emergency"]
INTERACTION_MARKERS = ["interaction", "interacts", "contraindicated", "avoid", "bleeding risk", "serotonin syndrome"]


def extract_claims(text: str) -> List[str]:
    """Extract concise factual claims from LLM output."""
    if not text:
        return []
    chunks = re.split(r"(?:\n+|(?<=[.!?])\s+|;\s+)", text)
    claims = []
    for chunk in chunks:
        claim = chunk.strip(" \t-•")
        if len(claim) >= 12:
            claims.append(claim)
    return claims


def _collect_text(*parts: str) -> str:
    return canonicalize_text(" ".join(part or "" for part in parts), DRUG_CANONICAL_LOOKUP)


def _source_buckets(
    clinical_note: str,
    protocol_rules: List[Dict],
    drug_findings: str,
    patient_profile: Dict,
    drug_labels: List[Dict] | None,
    regulatory_evidence: List[Dict] | None,
    reasoning: Dict | None,
) -> Dict[str, str]:
    profile_text = _collect_text(
        str(patient_profile.get("age", "")),
        str(patient_profile.get("gender", "")),
        " ".join(patient_profile.get("conditions", [])),
        " ".join(patient_profile.get("drugs", [])),
    )
    rules_text = canonicalize_text(" ".join(r.get("text", "") for r in protocol_rules), DRUG_CANONICAL_LOOKUP)
    labels_text = canonicalize_text(" ".join(r.get("text", "") for r in (drug_labels or [])), DRUG_CANONICAL_LOOKUP)
    regulatory_text = canonicalize_text(" ".join(r.get("text", "") for r in (regulatory_evidence or [])), DRUG_CANONICAL_LOOKUP)
    findings_text = canonicalize_text(drug_findings or "", DRUG_CANONICAL_LOOKUP)
    note_text = canonicalize_text(clinical_note or "", DRUG_CANONICAL_LOOKUP)
    reasoning_text = ""
    if reasoning:
        reasoning_text = _collect_text(
            " ".join(reasoning.get("temporal_evidence", [])),
            " ".join(hit.get("reason", "") for hit in reasoning.get("rule_hits", [])),
            " ".join(reasoning.get("evidence", {}).get("for_risk", [])),
            " ".join(reasoning.get("evidence", {}).get("for_safety", [])),
        )
    return {
        "note": note_text,
        "profile": profile_text,
        "rules": rules_text,
        "labels": labels_text,
        "regulatory": regulatory_text,
        "findings": findings_text,
        "reasoning": reasoning_text,
    }


def _claim_profile(claim: str) -> Dict[str, object]:
    claim_text = canonicalize_text(claim, DRUG_CANONICAL_LOOKUP)
    lower = claim_text.lower()
    entities = extract_entities(claim)
    claim_type = "factual"
    if any(marker in lower for marker in PROTOCOL_MARKERS):
        claim_type = "protocol"
    elif any(marker in lower for marker in INTERACTION_MARKERS):
        claim_type = "interaction"
    elif any(marker in lower for marker in SEVERITY_MARKERS):
        claim_type = "severity"
    elif any(marker in lower for marker in GROUNDING_MARKERS):
        claim_type = "temporal"

    return {
        "text": claim_text,
        "lower": lower,
        "entities": entities,
        "type": claim_type,
        "has_drug": bool(entities.get("drugs")),
        "has_condition": bool(entities.get("conditions")),
        "has_symptom": bool(entities.get("symptoms")),
    }


def _present_in_sources(term: str, buckets: Dict[str, str]) -> bool:
    canonical_term = canonicalize_text(term, DRUG_CANONICAL_LOOKUP).lower()
    if not canonical_term:
        return False
    return any(canonical_term in text for text in buckets.values())


def _alias_in_sources(term: str, buckets: Dict[str, str], alias_map: Dict[str, List[str]]) -> bool:
    aliases = alias_map.get(term, [term])
    return any(canonicalize_text(alias, DRUG_CANONICAL_LOOKUP).lower() in buckets["note"] for alias in aliases)


def _token_overlap_ratio(text_a: str, text_b: str) -> float:
    a = set(re.findall(r"[a-z0-9]+", canonicalize_text(text_a, DRUG_CANONICAL_LOOKUP).lower()))
    b = set(re.findall(r"[a-z0-9]+", canonicalize_text(text_b, DRUG_CANONICAL_LOOKUP).lower()))
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a), len(b))


def check_grounding(
    claim: str,
    clinical_note: str,
    protocol_rules: List[Dict],
    drug_findings: str,
    patient_profile: Dict,
    drug_labels: List[Dict] | None = None,
    regulatory_evidence: List[Dict] | None = None,
    reasoning: Dict | None = None,
) -> Tuple[bool, str]:
    """Check if a claim is grounded in actual clinical data."""
    sources = _source_buckets(
        clinical_note,
        protocol_rules,
        drug_findings,
        patient_profile,
        drug_labels,
        regulatory_evidence,
        reasoning,
    )
    claim_info = _claim_profile(claim)
    claim_lower = claim_info["lower"]
    claim_entities = claim_info["entities"]
    claim_overlap = _token_overlap_ratio(claim_info["text"], sources["note"])

    if not claim_info["text"].strip():
        return True, "Empty claim ignored"

    support_hits = []
    contradiction_hits = []

    for drug in claim_entities.get("drugs", []):
        if _present_in_sources(drug, sources):
            support_hits.append(f"drug:{drug}")
        else:
            contradiction_hits.append(f"drug:{drug} not present in clinical sources")

    for condition in claim_entities.get("conditions", []):
        if _present_in_sources(condition, sources) or _alias_in_sources(condition, sources, CONDITION_ALIASES):
            support_hits.append(f"condition:{condition}")
        else:
            contradiction_hits.append(f"condition:{condition} not present in clinical sources")

    for symptom in claim_entities.get("symptoms", []):
        if _present_in_sources(symptom, sources) or _alias_in_sources(symptom, sources, SYMPTOM_ALIASES):
            support_hits.append(f"symptom:{symptom}")

    if claim_info["type"] == "temporal":
        temporal_sources = []
        if reasoning:
            temporal_sources.extend(reasoning.get("temporal_evidence", []))
            for ev in reasoning.get("temporal_reasoning", {}).get("temporal_events", []):
                temporal_sources.extend([ev.get("clause", ""), ev.get("sentence", ""), ev.get("type", "")])
            immediate = reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}) or {}
            if immediate.get("signal"):
                temporal_sources.extend([
                    immediate.get("anchor_sentence", ""),
                    immediate.get("sentence", ""),
                ])
        temporal_blob = _collect_text(*temporal_sources)
        if temporal_blob:
            support_hits.append("temporal:reasoning")
        if reasoning and (reasoning.get("temporal_reasoning", {}).get("latency_bucket") == "immediate" or "immediate" in claim_lower):
            anchor = (reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}) or {}).get("anchor_sentence")
            if anchor:
                support_hits.append(f"temporal:anchor:{anchor[:80]}")
        if any(marker in sources["note"] for marker in ["after", "before", "within", "following", "day", "week"]):
            support_hits.append("temporal:note")
        if not support_hits:
            contradiction_hits.append("temporal relation not extracted")

    if claim_info["type"] == "protocol":
        if sources["rules"] or (reasoning and reasoning.get("protocol_compliance")):
            support_hits.append("protocol:rules")
        if any(term in sources["rules"] for term in ["contraindicated", "avoid", "monitor", "warning"]):
            support_hits.append("protocol:text")
        if not support_hits:
            contradiction_hits.append("protocol claim lacks matching rule text")

    if claim_info["type"] == "interaction":
        if sources["findings"] or sources["labels"] or sources["regulatory"]:
            support_hits.append("interaction:drug-evidence")
        if any(term in sources["findings"] for term in ["boxed warning", "serious", "warning", "adverse"]):
            support_hits.append("interaction:warning")
        if not support_hits:
            contradiction_hits.append("interaction claim lacks drug evidence")

    if claim_info["type"] == "severity":
        if any(term in sources["findings"] for term in ["boxed warning", "serious", "warning", "fatal", "contraindicated"]):
            support_hits.append("severity:drug-data")
        if any(term in sources["regulatory"] for term in ["serious", "warning", "contraindicated", "violation", "boxed warning"]):
            support_hits.append("severity:regulatory")
        if any(term in sources["note"] for term in ["rash", "fever", "eosinophilia", "blisters", "hypotension", "dyspnea"]):
            support_hits.append("severity:note")
        if not support_hits:
            contradiction_hits.append("severity claim lacks supporting signal")

    if claim_info["type"] == "factual":
        if claim_entities.get("drugs") or claim_entities.get("conditions") or claim_entities.get("symptoms"):
            combined = " ".join(sources.values())
            for entity in claim_entities.get("drugs", []) + claim_entities.get("conditions", []) + claim_entities.get("symptoms", []):
                if canonicalize_text(entity, DRUG_CANONICAL_LOOKUP).lower() in combined or entity.lower() in combined:
                    support_hits.append(f"entity:{entity}")
        if reasoning and "pattern" in claim_lower and "immediate" in claim_lower:
            immediate = reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}) or {}
            anchor = immediate.get("anchor_sentence") or immediate.get("sentence")
            if immediate.get("signal") and anchor:
                support_hits.append(f"temporal:anchor:{anchor[:80]}")
        if claim_overlap >= MIN_GROUNDING_OVERLAP:
            support_hits.append(f"lexical-overlap:{claim_overlap:.2f}")
        if any(term in claim_lower for term in ["evidence", "shows", "indicates", "suggests"]) and not sources["reasoning"]:
            contradiction_hits.append("evidentiary language without structured evidence")

    if ("not " in claim_lower or "no " in claim_lower or "without " in claim_lower) and claim_entities:
        if any(term in sources["note"] for term in claim_entities.get("symptoms", []) + claim_entities.get("conditions", []) + claim_entities.get("drugs", [])):
            contradiction_hits.append("negated claim conflicts with note")

    grounded = bool(support_hits) and len(contradiction_hits) == 0
    if not grounded and support_hits and len(support_hits) >= 2 and len(contradiction_hits) <= 1:
        grounded = True
    if not grounded and claim_overlap >= 0.55 and len(contradiction_hits) == 0:
        grounded = True

    if grounded:
        evidence = ", ".join(support_hits[:3])
        return True, f"Grounded via {evidence}"

    if contradiction_hits and not support_hits:
        return False, contradiction_hits[0]

    if support_hits:
        if claim_info["type"] == "temporal" and any("anchor" in hit for hit in support_hits):
            for hit in support_hits:
                if hit.startswith("temporal:anchor:"):
                    return True, f"Grounded via {hit}"
        return False, f"Partially grounded ({', '.join(support_hits[:2])})"

    if claim_info["type"] == "factual" and not claim_info["has_drug"] and not claim_info["has_condition"] and not claim_info["has_symptom"]:
        return False, "Unanchored general statement"

    return False, "No supporting clinical evidence found"


def calculate_hallucination_score(
    audit_result: Dict,
    clinical_note: str,
    protocol_rules: List[Dict],
    drug_findings: str,
    patient_profile: Dict,
    drug_labels: List[Dict] | None = None,
    regulatory_evidence: List[Dict] | None = None,
    reasoning: Dict | None = None,
) -> Dict:
    """Calculate overall grounding quality for an audit response."""
    reasoning = reasoning or audit_result.get("clinical_reasoning", {})
    explanation = audit_result.get("explanation", "")
    recommendation = audit_result.get("recommendation", "")
    protocol_ref = audit_result.get("protocol_referenced", "")
    full_output = "\n".join(part for part in [explanation, recommendation, protocol_ref] if part)

    if not full_output.strip():
        return {
            "grounding_score": 0,
            "grounded_claims": 0,
            "hallucinated_claims": 0,
            "unverifiable_claims": 0,
            "hallucination_risk": "HIGH",
            "flagged_issues": ["No explanation or recommendation provided"],
            "grounding_detail": "Cannot verify empty output",
        }

    claims = extract_claims(full_output)
    grounded_claims = 0
    hallucinated_claims = 0
    unverifiable_claims = 0
    flagged_issues = []

    for claim in claims:
        is_grounded, reason = check_grounding(
            claim,
            clinical_note,
            protocol_rules,
            drug_findings,
            patient_profile,
            drug_labels,
            regulatory_evidence,
            reasoning,
        )

        if is_grounded:
            grounded_claims += 1
        else:
            claim_info = _claim_profile(claim)
            if claim_info["type"] == "factual" and not claim_info["has_drug"] and not claim_info["has_condition"] and not claim_info["has_symptom"]:
                unverifiable_claims += 1
            else:
                hallucinated_claims += 1
            flagged_issues.append(f"! {claim[:96]} - {reason}")

    total_claims = len(claims)
    weighted_total = max(1, total_claims + (unverifiable_claims * 0.5))
    grounding_score = int(
        max(
            0,
            min(
                100,
                round(((grounded_claims + (0.35 * unverifiable_claims)) / weighted_total) * 100)
                - (hallucinated_claims * 8),
            ),
        )
    )

    if grounded_claims == 0 and hallucinated_claims > 0:
        grounding_score = min(grounding_score, 40)
    if grounded_claims >= 2 and hallucinated_claims == 0:
        grounding_score = max(grounding_score, 75)

    if grounding_score >= 80:
        hallucination_risk = "LOW"
    elif grounding_score >= 50:
        hallucination_risk = "MEDIUM"
    else:
        hallucination_risk = "HIGH"

    grounding_detail = (
        f"{grounded_claims} grounded, {hallucinated_claims} unsupported, "
        f"{unverifiable_claims} generic statements across {total_claims} checked. "
        f"Synonyms were normalized before matching, so clinically equivalent terms such as paracetamol and acetaminophen are treated as the same entity."
    )

    return {
        "grounding_score": grounding_score,
        "grounded_claims": grounded_claims,
        "hallucinated_claims": hallucinated_claims,
        "unverifiable_claims": unverifiable_claims,
        "hallucination_risk": hallucination_risk,
        "flagged_issues": flagged_issues[:5],
        "grounding_detail": grounding_detail,
    }
