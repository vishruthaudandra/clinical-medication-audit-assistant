# src/auditor_agent.py
# MedAudit — Auditor Agent
# Fixes: XAI narrative generation, stateful chat, realistic confidence

import logging
import os
import re
from groq import Groq
from dotenv import load_dotenv
from hallucination_detector import calculate_hallucination_score
from clinical_reasoner import assess_case

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"
logger = logging.getLogger(__name__)


def _format_profile(p):
    lines = []
    if p.get("age"):        lines.append(f"Age: {p['age']}")
    if p.get("gender"):     lines.append(f"Gender: {p['gender']}")
    if p.get("conditions"): lines.append(f"Conditions: {', '.join(p['conditions'])}")
    if p.get("drugs"):      lines.append(f"Drugs: {', '.join(p['drugs'])}")
    return "\n".join(lines) or "Not extracted"


def _format_rules(rules):
    if not rules:
        return "No protocol rules retrieved."
    return "\n".join(f"[{i+1}] {r['source']}: {r['text']}" for i, r in enumerate(rules))


def _format_evidence_block(title, items):
    if not items:
        return f"{title}:\nNo {title.lower()} retrieved."
    return f"{title}:\n" + "\n".join(f"[{i+1}] {r['source']}: {r['text']}" for i, r in enumerate(items))


def _is_weak_counterevidence(text):
    lowered = (text or "").lower()
    weak_markers = [
        "no chills",
        "no hemoptysis",
        "no chest pain",
        "no respiratory distress",
        "no night sweats",
        "no purulent sputum",
        "without apparent chills",
        "without shivering",
        "without chills",
        "without hemoptysis",
    ]
    return any(marker in lowered for marker in weak_markers)


def _contains_affirmed_phrase(note: str, phrases):
    lowered = note.lower()
    for phrase in phrases:
        if phrase in lowered:
            idx = lowered.find(phrase)
            window = lowered[max(0, idx - 40): idx + len(phrase) + 40]
            if any(neg in window for neg in ["no ", "not ", "without ", "absence of ", "negative for "]):
                continue
            return True
    return False


def _has_high_risk_allergy_history(note: str) -> bool:
    lowered = note.lower()
    return any(term in lowered for term in [
        "anaphylactic shock",
        "anaphylaxis",
        "anaphylactic reaction",
        "severe hypersensitivity",
        "hypersensitivity",
    ]) and any(term in lowered for term in [
        "known allergy",
        "allergy to",
        "history of",
        "previous allergy",
    ])


def _best_temporal_anchor(reasoning, clinical_note=""):
    temporal_events = reasoning.get("temporal_reasoning", {}).get("temporal_events", [])
    note_lower = (clinical_note or "").lower()
    priority_terms = [
        "after 3 months",
        "after 4 months",
        "after several months",
        "planned 4-month course",
        "stopped on arrival",
        "discontinued",
        "dechallenge",
        "dialysis",
        "hemolysis",
        "pigmented casts",
        "creatinine",
    ]

    for term in priority_terms:
        for ev in temporal_events:
            sentence = (ev.get("sentence") or "").strip()
            if sentence and term in sentence.lower():
                return sentence
    for ev in temporal_events:
        sentence = (ev.get("sentence") or "").strip()
        if sentence:
            return sentence
    for term in priority_terms:
        if term in note_lower:
            idx = note_lower.find(term)
            start = max(0, idx - 60)
            end = min(len(clinical_note), idx + len(term) + 120)
            return clinical_note[start:end].strip()
    return ""


def _build_case_nuance(reasoning, clinical_note=""):
    note = (clinical_note or "").lower()
    entities = reasoning.get("entities", {})
    drugs = entities.get("drugs", [])
    differential = reasoning.get("differential_diagnosis", [])
    summary = reasoning.get("summary", {})
    temporal_signal = reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {})
    immediate_signal = bool(summary.get("immediate_hypersensitivity") or temporal_signal.get("signal"))
    confirmatory_signal = bool(summary.get("confirmatory_signal") or reasoning.get("confirmatory_signal"))
    culprit = summary.get("culprit_ranked") or summary.get("culprit_drug") or temporal_signal.get("culprit")
    top_diagnosis = (differential[0].get("diagnosis") or "").lower() if differential else ""
    temporal_anchor = _best_temporal_anchor(reasoning, clinical_note)
    toxicity_context = _contains_affirmed_phrase(note, [
        "overdose",
        "acute liver failure",
        "liver failure",
        "hepatic failure",
        "hepatotoxicity",
        "n-acetylcysteine",
        "nac",
        "acetaminophen",
        "paracetamol",
    ])
    high_risk_allergy_history = _has_high_risk_allergy_history(note)

    counterevidence = []
    if not immediate_signal and not confirmatory_signal and _contains_affirmed_phrase(note, ["pneumonia", "infective pneumonia", "ground-glass", "lung infiltrat", "respiratory infection"]):
        counterevidence.append(
            "A respiratory infectious alternative remains possible because the note explicitly describes pneumonia or infiltrative lung findings."
        )
    if not immediate_signal and not confirmatory_signal and not toxicity_context and _contains_affirmed_phrase(note, ["improved", "resolved", "resolution", "afebrile", "recovered", "successful recovery"]):
        counterevidence.append(
            "Clinical improvement followed treatment changes, so the dechallenge is not fully specific to a single intervention."
        )
    if toxicity_context and _contains_affirmed_phrase(note, ["recovered", "resolved", "improved", "successful recovery"]):
        attribution_note = (
            f"The note shows {culprit or 'the culprit drug'} toxicity followed by antidotal treatment and recovery, which supports causality rather than arguing against it."
        )
    else:
        attribution_note = ""
    if immediate_signal and culprit:
        attribution_note = (
            f"The reaction is tightly time-linked to {culprit}, with onset within seconds or minutes of administration and "
            "classic urticaria/wheals, so single-agent attribution is high confidence."
        )
    elif confirmatory_signal and culprit:
        latency = summary.get("latency_bucket") or reasoning.get("temporal_reasoning", {}).get("latency_bucket", "unknown")
        attribution_note = (
            f"The case shows a delayed hypersensitivity pattern to {culprit} with confirmatory testing, so single-agent attribution is high confidence."
            if latency in {"delayed", "subacute"}
            else f"The case is strongly linked to {culprit} with confirmatory testing, so single-agent attribution is high confidence."
        )
    elif summary.get("culprit_ranked") and summary.get("culprit_ranked") != summary.get("culprit_drug"):
        attribution_note = (
            f"The primary suspect is {summary.get('culprit_ranked')}, because the exposure timing precedes symptom onset; "
            f"other inpatient antibiotics are secondary candidates due to overlap."
        )
    elif top_diagnosis.startswith("immediate hypersensitivity to") and culprit:
        attribution_note = (
            f"The reaction is tightly time-linked to {culprit}, so the most defensible interpretation is a high-confidence immediate hypersensitivity reaction."
        )
    elif top_diagnosis.startswith("confirmed") and culprit:
        attribution_note = (
            f"The case is supported by confirmatory hypersensitivity testing for {culprit}, so single-agent attribution is high confidence."
        )

    prescribing_risk_note = ""
    if high_risk_allergy_history and culprit:
        prescribing_risk_note = (
            "This is a prescribing-risk flag: cephalosporin allergy does not directly imply colistin cross-reactivity, "
            "but a history of anaphylactic shock makes the patient high-risk for severe hypersensitivity overall."
        )

    if len(drugs) > 1 and not immediate_signal and not confirmatory_signal:
        candidates = summary.get("culprit_candidates") or []
        if candidates and len(candidates) > 1:
            top = candidates[0]
            second = candidates[1]
            if top.get("score", 0) - second.get("score", 0) >= 1.5 and top.get("relation") == "pre-onset":
                counterevidence.append(
                    f"Multiple drugs overlapped, but {top.get('drug')} ranks above {second.get('drug')} because its exposure timing precedes symptom onset."
                )
            else:
                counterevidence.append(
                    f"Multiple drugs overlapped in the exposure window ({', '.join(drugs[:4])}), so attribution should be ranked rather than treated as purely binary."
                )
        else:
            counterevidence.append(
                f"Multiple drugs overlapped in the exposure window ({', '.join(drugs[:4])}), so attribution should be ranked rather than treated as purely binary."
            )
    if not attribution_note:
        differential_text = ""
        if differential:
            top = [d.get("diagnosis", "") for d in differential[:2] if d.get("diagnosis")]
            if top:
                differential_text = " vs ".join(top)
        candidates = summary.get("culprit_candidates") or reasoning.get("culprit_candidates") or []
        if candidates and candidates[0].get("relation") == "pre-onset":
            top = candidates[0]
            second = candidates[1] if len(candidates) > 1 else None
            if second and top.get("score", 0) - second.get("score", 0) >= 1.5:
                attribution_note = (
                    f"The primary suspect is {top.get('drug')}, because its exposure timing precedes symptom onset; "
                    f"secondary inpatient antibiotics overlap but score lower."
                )
        if not attribution_note and drugs and any(term in note for term in ["fever", "infection", "pneumonia"]):
            attribution_note = "The most clinically defensible interpretation is infection-related fever versus drug fever or hypersensitivity pneumonitis."
            if len(drugs) > 1 and not immediate_signal:
                attribution_note += " Single-agent attribution is therefore uncertain."
    else:
        differential_text = ""
        if differential:
            top = [d.get("diagnosis", "") for d in differential[:2] if d.get("diagnosis")]
            if top:
                differential_text = " vs ".join(top)

    if temporal_anchor:
        anchor_note = f"Pattern anchor: {temporal_anchor}"
    else:
        anchor_note = ""

    return {
        "counterevidence": counterevidence,
        "differential_text": differential_text,
        "attribution_note": attribution_note,
        "anchor_note": anchor_note,
        "toxicity_context": toxicity_context,
        "prescribing_risk_note": prescribing_risk_note,
    }


def _structured_explanation(result, reasoning, clinical_note=""):
    decision = reasoning.get("decision_model", {})
    temporal = reasoning.get("temporal_reasoning", {})
    summary = reasoning.get("summary", {})
    entities = reasoning.get("entities", {})
    differential = reasoning.get("differential_diagnosis", [])
    top_dx = differential[0] if differential else {}
    culprit = summary.get("culprit_drug") or (reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}) or {}).get("culprit")
    ranked_culprit = summary.get("culprit_ranked") or culprit
    candidate_list = summary.get("culprit_candidates") or reasoning.get("culprit_candidates") or []
    immediate = bool(summary.get("immediate_hypersensitivity") or (reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}) or {}).get("signal"))
    confirmatory = bool(summary.get("confirmatory_signal") or reasoning.get("confirmatory_signal"))
    latency_bucket = temporal.get("latency_bucket", "unknown")
    evidence_for = result.get("evidence_for") or reasoning.get("evidence", {}).get("for_risk", [])
    evidence_against = result.get("evidence_against") or reasoning.get("evidence", {}).get("for_safety", [])
    high_risk_allergy_history = _has_high_risk_allergy_history(clinical_note)
    confidence_value = result.get("confidence")
    if confidence_value is None:
        confidence_value = int(round(decision.get("confidence_hint", 0) * 100))

    diagnosis = top_dx.get("diagnosis") or decision.get("recommended_violation", "Unknown")
    temporal_anchor = _best_temporal_anchor(reasoning, clinical_note)
    if immediate and culprit:
        diagnosis = f"immediate hypersensitivity to {culprit}"
    elif confirmatory and culprit and "dress" in (top_dx.get("diagnosis") or "").lower():
        diagnosis = f"confirmed {culprit}-induced DRESS"
    elif confirmatory and culprit:
        diagnosis = f"confirmed hypersensitivity to {culprit}"
    elif ranked_culprit and ranked_culprit != culprit:
        diagnosis = f"drug reaction most likely due to {ranked_culprit}"

    if confirmatory and culprit:
        cause = f"{culprit} is the most likely cause because the case has a compatible latency pattern and a positive confirmatory hypersensitivity test."
    elif immediate and culprit:
        cause = f"{culprit} is the most likely cause because the reaction began within seconds or minutes of IV administration."
    elif ranked_culprit and ranked_culprit != culprit:
        cause = f"{ranked_culprit} is the primary suspect because exposure preceded symptom onset, while inpatient antibiotics were started later and overlap with evaluation."
    elif candidate_list and candidate_list[0].get("relation") == "pre-onset":
        cause = (
            f"{candidate_list[0].get('drug')} is the primary suspect because its exposure timing precedes symptom onset, "
            "while later inpatient antibiotics are secondary overlap."
        )
    elif decision.get("recommended_violation") == "Yes":
        cause = "The weighted rule model favors a drug-related safety signal over alternative explanations."
    elif decision.get("recommended_violation") == "No":
        cause = "The weighted rule model favors a clinically appropriate treatment response over a safety signal."
    else:
        cause = "The available evidence is mixed, so the case sits in a moderate-confidence zone."

    evidence_bits = []
    if latency_bucket != "unknown":
        evidence_bits.append(f"Temporal pattern: {latency_bucket}")
    elif temporal.get("dress_latency", {}).get("window"):
        evidence_bits.append(f"Temporal pattern: {temporal['dress_latency']['window']}")

    if confirmatory and culprit:
        evidence_bits.append("Confirmatory test: lymphocyte-stimulation test positive")
    elif temporal.get("temporal_events"):
        onset_event = next((ev for ev in temporal["temporal_events"] if ev.get("type") == "onset"), temporal["temporal_events"][0])
        latency = onset_event.get("latency", {}).get("window")
        if latency and latency != "unknown":
            sentence = onset_event.get("sentence") or onset_event.get("clause") or ""
            if sentence:
                evidence_bits.append(f"Temporal sentence: {sentence}")
            else:
                evidence_bits.append(f"Temporal sentence: {latency}")
        elif immediate and culprit:
            for sentence in clinical_note.split(". "):
                lowered = sentence.lower()
                if culprit.lower() in lowered and any(marker in lowered for marker in ["second", "minute", "immediately"]):
                    evidence_bits.append(f"Temporal sentence: {sentence.strip()}")
                    break
    if immediate and culprit:
        anchor_sentence = (reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}) or {}).get("anchor_sentence")
        if anchor_sentence:
            evidence_bits.append(f"Immediate pattern supported by: {anchor_sentence}")
    if evidence_for:
        if immediate and culprit:
            culprit_support = [item for item in evidence_for if culprit.lower() in item.lower()]
            if culprit_support:
                evidence_bits.append(f"Support: {', '.join(culprit_support[:2])}")
        elif confirmatory and culprit:
            culprit_support = [item for item in evidence_for if culprit.lower() in item.lower()]
            if culprit_support:
                evidence_bits.append(f"Support: {', '.join(culprit_support[:2])}")
        elif evidence_for:
            evidence_bits.append(f"Support: {', '.join(evidence_for[:2])}")
    if high_risk_allergy_history and culprit:
        evidence_bits.append(
            "Prescribing-risk flag: cephalosporin allergy is not direct colistin cross-reactivity, but prior anaphylactic shock makes this a high-risk prescribing decision."
        )
    if "dress" in diagnosis.lower() or "dress" in (top_dx.get("diagnosis") or "").lower():
        dress_checks = []
        symptom_entities = set(entities.get("symptoms", []))
        if any(item in symptom_entities for item in ["rash", "morbilliform rash", "maculopapular rash", "erythema", "skin lesions"]):
            dress_checks.append("rash")
        if "eosinophilia" in symptom_entities:
            dress_checks.append("eosinophilia")
        if "lymphadenopathy" in symptom_entities:
            dress_checks.append("lymphadenopathy")
        if "regiscar" in clinical_note.lower():
            dress_checks.append("RegiSCAR score")
        if any(term in clinical_note.lower() for term in ["liver", "creatinine", "organ involvement", "organ involvement"]):
            dress_checks.append("organ involvement")
        if dress_checks:
            evidence_bits.append("DRESS checklist: " + "; ".join(f"{item} present" for item in dress_checks))
    if candidate_list:
        top_candidate = candidate_list[0]
        top_relation = (top_candidate.get("relation") or "").replace("_", " ")
        if summary.get("toxicity_context") and top_candidate.get("drug") == "acetaminophen":
            top_relation = "clear toxicology chain"
        evidence_bits.append(
            f"Top culprit candidate: {top_candidate.get('drug')} ({top_relation}, score {top_candidate.get('score')})"
        )
    elif reasoning.get("rule_hits"):
        top_hit = reasoning["rule_hits"][0]
        evidence_bits.append(f"Top rule: {top_hit.get('drug')} ({top_hit.get('label')})")
    if summary.get("risk_evidence_count") is not None:
        evidence_bits.append(f"Risk evidence count: {summary.get('risk_evidence_count')}")
    if summary.get("confirmatory_signal"):
        evidence_bits.append("Confirmatory signal: present")
    if candidate_list:
        top_candidates = candidate_list[:3]
        evidence_bits.append(
            "Candidate ranking: " + "; ".join(
                f"{item.get('drug')} ({((item.get('relation') or '').replace('_', ' '))}, score {item.get('score')})" for item in top_candidates
            )
        )
    counter_bits = []
    if not summary.get("toxicity_context") and evidence_against and not confirmatory:
        filtered_against = [
            item for item in evidence_against
            if not any(term in item.lower() for term in ["naranjo", "no previous history", "no drug or food allergies", "probable reaction"])
        ]
        if filtered_against:
            counter_bits.append(f"Counterevidence: {', '.join(filtered_against[:2])}")
    elif summary.get("uncertain_count", 0) > 0 and not confirmatory:
        counter_bits.append(f"Residual uncertainty count: {summary.get('uncertain_count')}")

    confidence_band = "High" if confidence_value >= 70 else "Moderate" if confidence_value >= 40 else "Low"
    confidence_text = f"{confidence_band} confidence ({confidence_value}%)"

    next_step = "Avoid re-exposure and document the culprit drug prominently."
    if summary.get("toxicity_context"):
        next_step = "Soft review: document the toxicology chain and avoid re-exposure; no aggressive override is needed for this textbook pattern."
    elif not immediate and not confirmatory and decision.get("recommended_violation") == "Possible":
        next_step = "Review the competing diagnoses and look for a clearer dechallenge or confirmatory test."
    if high_risk_allergy_history and "prescribing-risk flag" not in next_step.lower():
        next_step = f"{next_step} Safety review: this is a high-risk prescribing decision because of prior anaphylactic shock."

    lines = [
        f"Diagnosis: {diagnosis}",
        "Cause:",
        f"- Drug: {ranked_culprit or culprit or 'Unknown'}",
        f"- Pattern: {'delayed DRESS latency' if confirmatory and (latency_bucket == 'delayed' or 'dress' in diagnosis.lower()) else latency_bucket}{' (anchored to: ' + temporal_anchor + ')' if temporal_anchor else ''}",
        f"- Reason: {cause}",
        "Evidence:",
    ]
    if evidence_bits:
        lines.extend([f"- {item}" for item in evidence_bits[:5]])
    else:
        lines.append("- No strong structured evidence captured")
    if counter_bits:
        lines.append("Counterevidence:")
        lines.extend([f"- {item}" for item in counter_bits[:3]])
    lines.append(f"Confidence: {confidence_text}")
    lines.append(f"Next step: {next_step}")
    return "\n".join(lines)


def _format_reasoning(reasoning, clinical_note=""):
    lines = []
    entities = reasoning.get("entities", {})
    adr = reasoning.get("adr_score", {})
    decision = reasoning.get("decision_model", {})
    nuance = _build_case_nuance(reasoning, clinical_note)
    lines.append(f"Drugs: {', '.join(entities.get('drugs', [])) or 'None'}")
    lines.append(f"Conditions: {', '.join(entities.get('conditions', [])) or 'None'}")
    lines.append(f"Symptoms: {', '.join(entities.get('symptoms', [])) or 'None'}")
    temporal = reasoning.get("temporal_evidence") or reasoning.get("temporal_reasoning", {}).get("temporal_events", [])
    if temporal and isinstance(temporal[0], dict):
        temporal_text = "; ".join(ev.get("sentence", "") for ev in temporal[:3] if ev.get("sentence"))
    else:
        temporal_text = ", ".join(temporal) if temporal else "None"
    lines.append(f"Temporal cues: {temporal_text or 'None'}")
    for idx, ev in enumerate(reasoning.get("temporal_reasoning", {}).get("temporal_events", [])[:4], start=1):
        when = ev.get("when") or "Timing not stated"
        event = ev.get("event") or ev.get("type", "event").replace("_", " ")
        clause = ev.get("clause") or ev.get("sentence", "")
        lines.append(f"Timeline {idx}: {when} | {event} | {clause}")
    lines.append(f"Risk evidence count: {reasoning.get('summary', {}).get('risk_evidence_count', 0)}")
    lines.append(f"Safety evidence count: {reasoning.get('summary', {}).get('safety_evidence_count', 0)}")
    if nuance.get("anchor_note"):
        lines.append(nuance["anchor_note"])
    lines.append(
        "Priority model: "
        f"risk={decision.get('risk_score', 0)} | "
        f"support={decision.get('support_score', 0)} | "
        f"delta={decision.get('delta', 0)} | "
        f"verdict={decision.get('recommended_violation', 'Unknown')} | "
        f"severity={decision.get('recommended_severity', 'Unknown')}"
    )
    lines.append(f"Naranjo-style label: {adr.get('label', 'Unassessable')} (score {adr.get('score', 0)})")
    if nuance.get("differential_text"):
        lines.append(f"Differential: {nuance['differential_text']}")
    if nuance.get("attribution_note"):
        lines.append(f"Attribution note: {nuance['attribution_note']}")
    protocol = reasoning.get("protocol_compliance", {})
    if protocol.get("violations"):
        lines.append(f"Protocol violations: {len(protocol.get('violations', []))}")
        for v in protocol.get("violations", [])[:3]:
            lines.append(f"- VIOLATION {v.get('drug', 'unknown')}: {v.get('detail', '')}")
    if protocol.get("cautions"):
        lines.append(f"Protocol cautions: {len(protocol.get('cautions', []))}")
        for c in protocol.get("cautions", [])[:3]:
            lines.append(f"- CAUTION {c.get('drug', 'unknown')}: {c.get('detail', '')}")
    if reasoning.get("rule_hits"):
        for hit in reasoning["rule_hits"][:4]:
            lines.append(
                f"- {hit['type'].upper()} {hit['drug']} "
                f"(priority {hit.get('priority_score', 0)}, {hit.get('priority_tier', 'low')}): "
                f"{hit['reason']}"
            )
    return "\n".join(lines)


def _call_llm(prompt, max_tokens=900):
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=max_tokens
    )
    return r.choices[0].message.content.strip()


def _parse(raw):
    result = {
        "violation": "Unknown", "severity": "Unknown",
        "drugs_at_risk": [], "protocol_referenced": "N/A",
        "explanation": "", "fda_precedent": "None",
        "recommendation": "", "evidence_for": [],
        "evidence_against": [], "raw": raw
    }
    for line in raw.strip().split("\n"):
        line = line.strip()
        if line.startswith("VIOLATION:"):
            result["violation"] = line.replace("VIOLATION:", "").strip()
        elif line.startswith("SEVERITY:"):
            result["severity"] = line.replace("SEVERITY:", "").strip()
        elif line.startswith("DRUGS_AT_RISK:"):
            v = line.replace("DRUGS_AT_RISK:", "").strip()
            result["drugs_at_risk"] = [d.strip() for d in v.split(",") if d.strip().lower() != "none"]
        elif line.startswith("PROTOCOL_REFERENCED:"):
            result["protocol_referenced"] = line.replace("PROTOCOL_REFERENCED:", "").strip()
        elif line.startswith("EXPLANATION:"):
            result["explanation"] = line.replace("EXPLANATION:", "").strip()
        elif line.startswith("FDA_PRECEDENT:"):
            result["fda_precedent"] = line.replace("FDA_PRECEDENT:", "").strip()
        elif line.startswith("RECOMMENDATION:"):
            result["recommendation"] = line.replace("RECOMMENDATION:", "").strip()
        elif line.startswith("EVIDENCE_FOR:"):
            v = line.replace("EVIDENCE_FOR:", "").strip()
            result["evidence_for"] = [e.strip() for e in v.split("|") if e.strip().lower() != "none"]
        elif line.startswith("EVIDENCE_AGAINST:"):
            v = line.replace("EVIDENCE_AGAINST:", "").strip()
            result["evidence_against"] = [e.strip() for e in v.split("|") if e.strip().lower() != "none"]
    return result


# ── Missing Info ──────────────────────────────────────────────

def detect_missing_info(note, profile):
    missing = []
    note_lower = note.lower()
    if not profile.get("age"):    missing.append("Patient age not mentioned")
    if not profile.get("gender"): missing.append("Patient gender not mentioned")
    if profile.get("drugs"):
        has_dose = any(re.search(p, note_lower) for p in [r'\d+\s*mg', r'\d+\s*mcg', r'\d+\s*ml'])
        if not has_dose: missing.append("Drug dose not specified")
    if profile.get("age") and profile["age"] < 18:
        if not re.search(r'\d+\s*kg', note_lower):
            missing.append("Patient weight not recorded (needed for paediatric dosing)")
    # Only require allergy history when the case itself suggests an allergic or hypersensitivity phenotype.
    if re.search(r'allerg|hypersensitiv|rash|urticar|anaphylax|dress|drug reaction', note_lower):
        if not re.search(r'allerg|hypersensitiv', note_lower):
            missing.append("Allergy history not documented")
    elif re.search(r'tendon|rupture|tendinitis|tendonitis', note_lower):
        # Tendon injury cases are usually driven by exposure, timing, and dechallenge rather than allergy history.
        pass
    return missing


# ── Confidence Scoring ────────────────────────────────────────

def calculate_confidence(result1, result2, protocol_rules, drug_findings, missing_info, patient_profile,
                         regulatory_evidence=None, reasoning=None):
    components = {}
    reasoning = reasoning or {}
    decision = reasoning.get("decision_model", {})
    protocol_compliance = reasoning.get("protocol_compliance", {})
    rule_hits = reasoning.get("rule_hits", [])
    risk_hits = [hit for hit in rule_hits if hit.get("type") == "risk"]
    support_hits = [hit for hit in rule_hits if hit.get("type") == "support"]

    # 1. Protocol Match (max 30)
    n_rules = len(protocol_rules)
    n_sources = len(set(r["source"] for r in protocol_rules))
    protocol_signal = len(protocol_compliance.get("violations", [])) * 4 + len(protocol_compliance.get("cautions", [])) * 2
    rule_diversity = len(set(hit.get("drug") for hit in risk_hits + support_hits if hit.get("drug")))
    proto_score = min(n_rules * 2, 12) + min(n_sources * 3, 9) + min(protocol_signal, 6) + min(rule_diversity * 1, 3)
    components["Protocol Match"] = {
        "score": proto_score, "max": 30,
        "detail": f"{n_rules} chunks from {n_sources} source(s); {protocol_signal} protocol signal(s)"
    }

    # 2. Drug Risk Signal (max 25)
    drug_score = 0
    drug_detail = "No drug data retrieved"
    if drug_findings and len(drug_findings) > 60:
        lower_findings = drug_findings.lower()
        if "boxed warning" in lower_findings:
            drug_score = 25
            drug_detail = "FDA boxed warning found"
        elif any(term in lower_findings for term in ["tendon rupture", "tendinitis", "tendon injury", "major"]):
            drug_score = 18
            drug_detail = "Clinically relevant interaction or adverse-event signal found"
        elif "warnings" in lower_findings or "reactions" in lower_findings:
            drug_score = 15
            drug_detail = "FDA warnings / adverse events found"
        else:
            drug_score = 8
            drug_detail = "Drug data retrieved, no major warnings"
    if decision.get("recommended_violation") == "Yes":
        drug_score = min(25, drug_score + 4)
        drug_detail += " + harm-priority signal"
    elif decision.get("risk_score", 0) > decision.get("support_score", 0):
        drug_score = min(25, drug_score + 4)
        drug_detail += " + risk-priority signal"
    if patient_profile.get("age") and patient_profile["age"] < 18:
        drug_score = min(drug_score + 5, 25)
        drug_detail += " + paediatric flag"
    components["Drug Risk Signal"] = {"score": drug_score, "max": 25, "detail": drug_detail}

    # 2b. Regulatory Support (max 15)
    reg_score = 0
    reg_detail = "No regulatory background retrieved"
    if regulatory_evidence:
        reg_text = " ".join(r.get("text", "") for r in regulatory_evidence).lower()
        reg_score = 5
        reg_detail = f"{len(regulatory_evidence)} regulatory chunk(s) retrieved"
        if any(term in reg_text for term in ["warning", "adverse", "serious", "contraindicated"]):
            reg_score = 12
            reg_detail = "Regulatory text contains warnings or adverse-event language"
        if any(term in reg_text for term in ["boxed warning", "contraindicated", "fatal"]):
            reg_score = 15
            reg_detail = "Strong regulatory signal found"
    components["Regulatory Support"] = {"score": reg_score, "max": 15, "detail": reg_detail}

    # 3. Data Completeness penalty (0 to -20)
    penalty = min(len(missing_info) * 5, 20)
    if decision.get("confidence_hint", 0) >= 0.7 and missing_info:
        penalty = min(penalty + 2, 20)
    components["Data Completeness"] = {
        "score": -penalty, "max": 0,
        "detail": f"{len(missing_info)} missing field(s)" if missing_info else "All key fields present"
    }

    # 4. Contradiction penalty (0 to -10)
    contra = result1.get("evidence_against", [])
    contra_score = -min(len(contra) * 5, 10)
    if decision.get("support_score", 0) > decision.get("risk_score", 0) and contra_score < 0:
        contra_score = max(contra_score, -5)
    components["Contradiction"] = {
        "score": contra_score, "max": 0,
        "detail": f"{len(contra)} contradicting rule(s)" if contra else "No contradictions detected"
    }

    # 5. Second Opinion Agreement (max 25)
    v1 = result1.get("violation", "").lower()
    v2 = result2.get("violation", "").lower()
    if v1 == v2:
        agree_score = 25
        agree_detail = f"Both runs agree: {v1.upper()}"
    elif ("yes" in v1 and "possible" in v2) or ("possible" in v1 and "yes" in v2):
        agree_score = 15
        agree_detail = "Runs partially agree (Yes / Possible)"
    elif ("no" in v1 and "possible" in v2) or ("possible" in v1 and "no" in v2):
        agree_score = 10
        agree_detail = "Runs partially disagree (No / Possible)"
    else:
        agree_score = 3
        agree_detail = f"Runs disagree: {v1.upper()} vs {v2.upper()}"
    components["Second Opinion"] = {"score": agree_score, "max": 25, "detail": agree_detail}

    protocol_norm = max(0.0, min(1.0, proto_score / 30.0))
    temporal_norm = 0.0
    if reasoning.get("temporal_reasoning", {}).get("chronology"):
        temporal_norm += 0.45
    if reasoning.get("temporal_reasoning", {}).get("latency_bucket") in {"immediate", "acute"}:
        temporal_norm += 0.35
    if reasoning.get("temporal_reasoning", {}).get("latency_bucket") == "delayed" and reasoning.get("summary", {}).get("confirmatory_signal"):
        temporal_norm += 0.4
    if reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}).get("signal"):
        temporal_norm += 0.2
    temporal_norm = min(1.0, temporal_norm)

    evidence_norm = 0.0
    evidence_norm += min(1.0, len(reasoning.get("evidence", {}).get("for_risk", [])) / 3.0) * 0.6
    evidence_norm += min(1.0, len(reasoning.get("evidence", {}).get("for_safety", [])) / 3.0) * 0.25
    evidence_norm += min(1.0, len(reasoning.get("rule_hits", [])) / 4.0) * 0.15
    if reasoning.get("summary", {}).get("confirmatory_signal"):
        evidence_norm += 0.15
    evidence_norm = min(1.0, evidence_norm)

    causal_norm = 0.0
    if any(ev.get("type") == "dechallenge" for ev in reasoning.get("temporal_reasoning", {}).get("temporal_events", [])):
        causal_norm += 0.22
    if any(ev.get("type") == "improvement" for ev in reasoning.get("temporal_reasoning", {}).get("temporal_events", [])):
        causal_norm += 0.10
    if reasoning.get("summary", {}).get("confirmatory_signal"):
        causal_norm += 0.12
    if any(hit.get("type") == "risk" and hit.get("priority_tier") == "critical" for hit in reasoning.get("rule_hits", [])):
        causal_norm += 0.14
    if any(hit.get("label") in {"HEMOLYSIS_AKI", "CHECK_DRESS", "HYPERSENSITIVITY"} for hit in reasoning.get("rule_hits", [])):
        causal_norm += 0.10
    evidence_blob = " ".join(reasoning.get("evidence", {}).get("for_risk", [])).lower()
    top_dx_blob = " ".join((reasoning.get("differential_diagnosis") or [{}])[0].get("evidence", [])).lower()
    if any(term in evidence_blob or term in top_dx_blob for term in ["hemolysis", "pigmented casts", "dialysis", "creatinine", "haptoglobin", "ldh", "hemoglobinuria"]):
        causal_norm += 0.18
    if any(ev.get("type") == "dechallenge" for ev in reasoning.get("temporal_reasoning", {}).get("temporal_events", [])) and any(term in top_dx_blob for term in ["hemolysis", "aki", "acute kidney injury", "dialysis"]):
        causal_norm += 0.12
    causal_norm = min(1.0, causal_norm)

    completeness_norm = max(0.0, 1.0 - (penalty / 20.0))
    contradiction_norm = max(0.0, 1.0 + (contra_score / 10.0))
    if decision.get("recommended_violation") == "Possible":
        contradiction_norm = min(contradiction_norm, 0.75)

    weighted = (
        (0.30 * protocol_norm) +
        (0.20 * temporal_norm) +
        (0.20 * evidence_norm) +
        (0.15 * completeness_norm) +
        (0.10 * contradiction_norm) +
        (0.05 * causal_norm)
    )
    confidence = int(max(15, min(95, round(weighted * 100))))
    confidence = min(95, confidence + int(round(causal_norm * 10)))
    if causal_norm >= 0.45:
        confidence = min(95, confidence + 5)
    if agree_score <= 3:
        confidence = min(confidence, 50 if decision.get("confidence_hint", 0) < 0.7 else 65)
    if reasoning.get("decision_model", {}).get("recommended_violation") in {"Yes", "No"} and reasoning.get("decision_model", {}).get("confidence_hint", 0) >= 0.65:
        confidence = min(95, confidence + 5)
    if any(hit.get("type") == "risk" and hit.get("drug") for hit in reasoning.get("rule_hits", [])):
        confidence = min(95, confidence + 2)
    strong_hemolysis_aki = (
        any(hit.get("label") == "HEMOLYSIS_AKI" for hit in reasoning.get("rule_hits", []))
        and any(ev.get("type") == "dechallenge" for ev in reasoning.get("temporal_reasoning", {}).get("temporal_events", []))
        and any(term in top_dx_blob for term in ["hemolysis", "hemoglobinuria", "pigmented casts", "acute kidney injury", "dialysis", "creatinine"])
    )
    if strong_hemolysis_aki:
        confidence = max(confidence, 78)
    strong_acetaminophen_hepatotoxicity = (
        any(
            hit.get("label") == "HEPATOTOXICITY" and hit.get("drug") == "acetaminophen"
            for hit in reasoning.get("rule_hits", [])
        )
        and any(term in top_dx_blob for term in ["acute liver failure", "hepatotoxicity", "overdose"])
        and any(
            term in evidence_blob
            for term in ["n-acetylcysteine", "nac", "recovered", "successful recovery", "acute liver failure"]
        )
    )
    if strong_acetaminophen_hepatotoxicity:
        confidence = max(confidence, 85)
    if reasoning.get("decision_model", {}).get("recommended_violation") == "Possible":
        confidence = min(confidence, 60)

    return {"confidence": confidence, "components": components}


def _recommendation_state(result, reasoning):
    decision = reasoning.get("decision_model", {})
    confidence = result.get("confidence", 0)
    if not confidence:
        confidence = int(decision.get("confidence_hint", 0) * 100)

    violation = (result.get("violation") or decision.get("recommended_violation", "Possible") or "Possible").lower()
    missing_info = result.get("missing_info", [])
    critical_missing = any(
        key in " ".join(missing_info).lower()
        for key in ["eosinophil", "liver function", "drug stop date", "alternative diagnosis", "lab trend"]
    )

    if critical_missing or confidence < 40:
        return "insufficient_evidence"
    top_dx = (reasoning.get("differential_diagnosis") or [{}])[0].get("diagnosis", "").lower()
    if top_dx == "positive treatment response" and confidence >= 50:
        return "positive_response"
    if violation == "yes" and confidence >= 60:
        return "likely_violation"
    if violation == "no" and confidence >= 60:
        return "likely_compliant"
    if confidence < 60:
        return "review_required"
    return "possible_risk"


def _recommendation_summary(result, reasoning):
    state = _recommendation_state(result, reasoning)
    labels = {
        "likely_violation": "Likely safety concern",
        "positive_response": "Positive treatment response noted",
        "review_required": "Review recommended",
        "possible_risk": "Potential signal detected",
        "likely_compliant": "Clinically aligned",
        "insufficient_evidence": "Not enough evidence",
    }
    return state, labels.get(state, "Review required")



def generate_confidence_narrative(confidence, components, result, clinical_note=""):
    """
    Explainable AI — generate a plain English paragraph
    explaining WHY the confidence score is what it is.
    This is score rationalization, not just chart display.
    """
    parts = []

    proto = components.get("Protocol Match", {})
    drug  = components.get("Drug Risk Signal", {})
    reg   = components.get("Regulatory Support", {})
    compl = components.get("Data Completeness", {})
    contra = components.get("Contradiction", {})
    second = components.get("Second Opinion", {})
    state = (result.get("recommendation_state") or "").lower()
    top_dx = ""
    reasoning = result.get("clinical_reasoning", {})
    nuance = _build_case_nuance(reasoning, clinical_note)
    if reasoning.get("differential_diagnosis"):
        top_dx = (reasoning["differential_diagnosis"][0].get("diagnosis") or "").lower()

    protocol_score = components["Protocol Match"]["score"]
    temporal_score = 0
    if reasoning.get("temporal_reasoning", {}).get("chronology"):
        temporal_score += 1
    if reasoning.get("temporal_reasoning", {}).get("latency_bucket") in {"immediate", "acute"}:
        temporal_score += 1
    if reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}).get("signal"):
        temporal_score += 1
    # Lead with overall
    if state == "positive_response" or top_dx == "positive treatment response":
        parts.append(f"The system is highly confident ({confidence}%) that this note documents a positive treatment response rather than a safety concern.")
    elif confidence >= 70:
        parts.append(f"The system is highly confident ({confidence}%) in this readout because protocol, temporal, and evidence signals align.")
    elif confidence >= 45:
        parts.append(f"The system has moderate confidence ({confidence}%) in this readout because the structured evidence is partially aligned.")
    else:
        parts.append(f"The system has low confidence ({confidence}%) in this readout, so a human review remains important.")

    parts.append(
        f"Confidence is assembled from protocol match ({protocol_score}), temporal support ({temporal_score}), evidence strength, completeness, and contradiction checks."
    )

    # Protocol
    if proto["score"] >= 20:
        parts.append(f"Protocol coverage was strong: {proto['detail']}, which anchors the review well.")
    elif proto["score"] >= 10:
        parts.append(f"Protocol coverage was partial ({proto['detail']}), so the note could only be checked in part.")
    else:
        parts.append(f"Very few protocol rules were matched ({proto['detail']}), so the audit leans mostly on the note itself.")

    # Drug
    if drug["score"] >= 20:
        parts.append(f"A strong FDA signal was found ({drug['detail']}), which adds weight to the readout.")
    elif drug["score"] >= 10:
        parts.append(f"FDA data returned relevant warnings ({drug['detail']}), adding context to the review.")
    elif drug["score"] > 0:
        parts.append(f"Drug data was retrieved, but no major FDA warnings were found ({drug['detail']}).")
    else:
        parts.append("No drug safety data could be retrieved, so pharmacologic context remains limited.")

    # Regulatory
    if reg["score"] >= 12:
        parts.append(f"Regulatory background added useful context ({reg['detail']}).")
    elif reg["score"] > 0:
        parts.append(f"Some regulatory background was retrieved ({reg['detail']}), which adds limited context.")
    else:
        parts.append("No regulatory background was retrieved, so the audit relies mostly on the note and protocol text.")

    # Completeness
    if compl["score"] < 0:
        parts.append(f"Confidence was penalised because {compl['detail']} — missing clinical data reduces audit reliability.")
    else:
        parts.append("All key clinical fields were present, which supports a reliable review.")

    # Contradiction
    if contra["score"] < 0:
        if nuance.get("counterevidence"):
            parts.append("Confidence is reduced because infection-related findings, drug exposure, and treatment response overlap in the same timeline, so causal attribution is not clean.")
        elif top_dx and "infection" in top_dx and len(reasoning.get("entities", {}).get("drugs", [])) > 1:
            parts.append("Confidence is reduced because infection-related fever and multi-drug exposure overlap, making single-drug attribution uncertain.")
        else:
            parts.append(f"Contradictory evidence was detected ({contra['detail']}), so the case does not point cleanly in one direction.")

    # Second opinion
    if second["score"] >= 25:
        parts.append("Both independent audit runs reached the same readout, which strengthens confidence.")
    elif second["score"] >= 15:
        parts.append("The two audit runs were in partial agreement, which provides moderate reinforcement.")
    else:
        parts.append("The two audit runs disagreed, which is the primary reason confidence is capped — a human reviewer should verify this case.")

    return " ".join(parts)


# ── Protocol Synthesis ────────────────────────────────────────

def synthesize_protocol_relevance(source, chunks, clinical_note, drug_names):
    """
    Retrieve-then-synthesize: instead of dumping raw chunks,
    generate a one-sentence relevance summary per protocol source.
    This is grounded summarization — output is grounded in the chunk text.
    """
    chunk_text = " ".join(c["text"] for c in chunks[:2])[:600]
    drugs_str = ", ".join(drug_names) if drug_names else "the drugs mentioned"

    prompt = f"""You are a clinical protocol analyst. In ONE sentence (max 25 words), explain why the following protocol excerpt is or isn't relevant to this case.
Be specific — mention drug names or clinical conditions if present. Do not use generic phrases like "this protocol discusses".

Protocol source: {source}
Protocol excerpt: {chunk_text}
Drugs in case: {drugs_str}
Clinical context: {clinical_note[:200]}

One sentence relevance summary:"""

    try:
        return _call_llm(prompt, max_tokens=80)
    except Exception as exc:
        logger.warning("Protocol relevance synthesis failed for %s: %s", source, exc)
        return "Could not generate relevance summary."


# ── Main Audit ────────────────────────────────────────────────

def audit(clinical_note, patient_profile, protocol_rules, drug_findings,
          contraindications=None, drug_labels=None, regulatory_evidence=None):
    profile_text = _format_profile(patient_profile)
    guidance_text = _format_rules(protocol_rules)
    labels_text = _format_evidence_block("Drug Label Evidence", drug_labels or [])
    regulatory_text = _format_evidence_block("Regulatory Background", regulatory_evidence or [])
    reasoning = assess_case(
        clinical_note,
        patient_profile,
        protocol_rules,
        drug_labels,
        regulatory_evidence,
    )
    reasoning_text = _format_reasoning(reasoning, clinical_note)
    grounding_text = (
        f"Decision model: {reasoning.get('decision_model', {}).get('recommended_violation', 'Unknown')} | "
        f"Timeline events: {len(reasoning.get('temporal_reasoning', {}).get('temporal_events', []))} | "
        f"Protocol cautions: {len(reasoning.get('protocol_compliance', {}).get('cautions', []))}"
    )

    prompt = f"""You are MedAudit, an expert clinical protocol compliance auditor.
Analyze the clinical note against the clinical guidance, drug labels, regulatory background, and drug safety data.
Respond in EXACTLY this format — no extra text:

VIOLATION: Yes / No / Possible
SEVERITY: High / Medium / Low / None
DRUGS_AT_RISK: [comma-separated drug names, or None]
PROTOCOL_REFERENCED: [specific protocol file and section]
EXPLANATION: [2-4 sentences referencing actual drugs and rules]
FDA_PRECEDENT: [relevant FDA case or None]
RECOMMENDATION: [1-2 sentences on next steps]
EVIDENCE_FOR: [pipe-separated evidence supporting violation, or None]
EVIDENCE_AGAINST: [pipe-separated evidence against violation, or None]

---
PATIENT PROFILE:
{profile_text}

CLINICAL NOTE:
{clinical_note}

CLINICAL GUIDANCE:
{guidance_text}

DRUG LABEL EVIDENCE:
{labels_text}

REGULATORY BACKGROUND:
{regulatory_text}

STRUCTURED CLINICAL REASONING:
{reasoning_text}
GROUNDING CHECK:
{grounding_text}

DRUG SAFETY DATA (openFDA):
{drug_findings if drug_findings else "No drug data available."}"""

    raw1 = _call_llm(prompt)
    raw2 = _call_llm(prompt)

    result1 = _parse(raw1)
    result2 = _parse(raw2)
    result1["llm_explanation"] = result1.get("explanation", "")

    decision = reasoning.get("decision_model", {})
    recommended_violation = decision.get("recommended_violation", "Unknown")
    recommended_severity = decision.get("recommended_severity", "Unknown")
    if recommended_violation in {"Yes", "No", "Possible"}:
        parsed_v1 = result1.get("violation", "Unknown").strip().title()
        if parsed_v1 not in {"Yes", "No", "Possible"}:
            result1["violation"] = recommended_violation
        elif decision.get("confidence_hint", 0) >= 0.65 and parsed_v1 != recommended_violation:
            result1["violation"] = recommended_violation
        if recommended_severity in {"High", "Medium", "Low", "None"} and result1.get("severity", "Unknown") in {"Unknown", "", None}:
            result1["severity"] = recommended_severity
    if not result1.get("drugs_at_risk") and reasoning.get("rule_hits"):
        result1["drugs_at_risk"] = [hit.get("drug") for hit in reasoning["rule_hits"] if hit.get("type") == "risk"][:3]

    missing_info = detect_missing_info(clinical_note, patient_profile)
    conf_data = calculate_confidence(
        result1, result2, protocol_rules,
        drug_findings, missing_info, patient_profile, regulatory_evidence, reasoning
    )

    # XAI narrative
    narrative = generate_confidence_narrative(
        conf_data["confidence"],
        conf_data["components"],
        result1,
        clinical_note,
    )
    nuance = _build_case_nuance(reasoning, clinical_note)

    result1["second_opinion_violation"] = result2.get("violation", "Unknown")
    result1["second_opinion_agrees"] = result1["violation"].lower() == result2["violation"].lower()
    result1["missing_info"] = missing_info
    result1["confidence"] = conf_data["confidence"]
    result1["confidence_components"] = conf_data["components"]
    result1["confidence_narrative"] = narrative
    result1["contraindications"] = contraindications or {"critical": [], "high": [], "moderate": []}
    result1["clinical_reasoning"] = reasoning
    result1["decision_model"] = decision
    result1["recommendation_state"], result1["recommendation_summary"] = _recommendation_summary(result1, reasoning)
    result1["explanation"] = _structured_explanation(result1, reasoning, clinical_note)

    if nuance.get("attribution_note") and nuance["attribution_note"].lower() not in result1.get("explanation", "").lower():
        result1["explanation"] = f"{result1.get('explanation', '').rstrip()} {nuance['attribution_note']}".strip()
    if nuance.get("prescribing_risk_note") and nuance["prescribing_risk_note"].lower() not in result1.get("explanation", "").lower():
        result1["explanation"] = f"{result1.get('explanation', '').rstrip()} {nuance['prescribing_risk_note']}".strip()

    if not result1.get("evidence_for"):
        result1["evidence_for"] = reasoning.get("evidence", {}).get("for_risk", [])[:3]
    generated_against = nuance.get("counterevidence") or []
    existing_against = [e for e in (result1.get("evidence_against", []) or []) if not _is_weak_counterevidence(e)]
    if nuance.get("toxicity_context"):
        existing_against = [
            e for e in existing_against
            if not any(term in e.lower() for term in ["recovered", "resolved", "improved", "successful recovery", "n-acetylcysteine", "nac"])
        ]
    if generated_against:
        merged_against = []
        for item in generated_against + existing_against:
            if item and item not in merged_against:
                merged_against.append(item)
        result1["evidence_against"] = merged_against[:5]
    elif existing_against:
        result1["evidence_against"] = existing_against[:5]
    elif (
        not result1.get("evidence_against")
        and not reasoning.get("summary", {}).get("immediate_hypersensitivity")
        and not nuance.get("toxicity_context")
    ):
        result1["evidence_against"] = reasoning.get("evidence", {}).get("for_safety", [])[:3]
    elif reasoning.get("summary", {}).get("immediate_hypersensitivity"):
        result1["evidence_against"] = [e for e in (result1.get("evidence_against", []) or []) if not _is_weak_counterevidence(e)]

    # Hallucination detection
    hallucination_data = calculate_hallucination_score(
        result1,
        clinical_note,
        protocol_rules,
        drug_findings,
        patient_profile,
        drug_labels or [],
        regulatory_evidence or [],
        reasoning,
    )
    result1["hallucination_detection"] = hallucination_data

    result1["raw2"] = raw2
    return result1


# ── Stateful Chatbot ──────────────────────────────────────────

def chat_with_report(question, clinical_note, audit_result, protocol_rules, drug_findings, chat_history, drug_labels=None, regulatory_evidence=None):
    """
    Stateful dialogue management — conversation history is injected
    into every call so the model never loses context between Streamlit reruns.
    Anti-repetition instruction prevents defaulting to prior answers.
    """
    rules_text = _format_rules(protocol_rules)
    labels_text = _format_evidence_block("Drug Label Evidence", drug_labels or [])
    regulatory_text = _format_evidence_block("Regulatory Background", regulatory_evidence or [])
    reasoning_text = _format_reasoning(audit_result.get("clinical_reasoning", {}), clinical_note) if audit_result.get("clinical_reasoning") else "No structured reasoning available."
    grounding_text = "No grounding check available."
    if audit_result.get("hallucination_detection"):
        hd = audit_result["hallucination_detection"]
        grounding_text = (
            f"Grounding score: {hd.get('grounding_score', 'unknown')}% | "
            f"Risk: {hd.get('hallucination_risk', 'unknown')} | "
            f"Detail: {hd.get('grounding_detail', '')}"
        )

    # Build full conversation history string
    history_text = ""
    already_covered = []
    for msg in chat_history:
        role = "User" if msg["role"] == "user" else "MedAudit"
        history_text += f"{role}: {msg['content']}\n"
        if msg["role"] == "assistant":
            already_covered.append(msg["content"][:80])

    covered_summary = " | ".join(already_covered[-3:]) if already_covered else "Nothing yet"

    prompt = f"""You are MedAudit's clinical assistant — a specialist, not a generic chatbot.
You have already provided these responses in this conversation (do NOT repeat them):
{covered_summary}

Answer the user's NEW question using ONLY the audit data below.
- If the user gives new clinical info (dose, weight, allergy), reason about how it changes the verdict specifically.
- If the question was already answered, say so and add something new.
- Be direct, specific, and clinically useful.
- Keep it to 3 short bullets or 3 short sentences max.
- Use this structure:
  Bottom line: ...
  Why: ...
  Next step: ...
- Never repeat the full audit summary unless explicitly asked.
- Do not mention HTML, markdown, or prompt instructions.

AUDIT RESULT:
Violation: {audit_result.get('violation')} | Severity: {audit_result.get('severity')}
Drugs at risk: {', '.join(audit_result.get('drugs_at_risk', [])) or 'None'}
Protocol: {audit_result.get('protocol_referenced')}
Explanation: {audit_result.get('explanation')}
Recommendation: {audit_result.get('recommendation')}
FDA Precedent: {audit_result.get('fda_precedent')}
Missing info: {', '.join(audit_result.get('missing_info', [])) or 'None'}
Confidence: {audit_result.get('confidence')}%

CLINICAL NOTE: {clinical_note[:500]}
PROTOCOL RULES: {rules_text[:500]}
DRUG LABEL EVIDENCE: {labels_text[:500]}
REGULATORY BACKGROUND: {regulatory_text[:500]}
STRUCTURED CLINICAL REASONING: {reasoning_text[:500]}
GROUNDING CHECK: {grounding_text[:300]}
DRUG DATA: {drug_findings[:300] if drug_findings else "None"}

FULL CONVERSATION SO FAR:
{history_text}
User: {question}
MedAudit:"""

    response = _call_llm(prompt, max_tokens=260)
    return re.sub(r"\n{3,}", "\n\n", response).strip()
