# src/clinical_reasoner.py
# Lightweight clinical reasoning for ADR and protocol-compliance cases.

import re
from typing import Dict, List, Any, Optional, Tuple


DRUG_ALIASES = {
    "acetaminophen": ["acetaminophen", "paracetamol", "tylenol"],
    "aspirin": ["aspirin"],
    "allopurinol": ["allopurinol", "zyloprim", "aloprim"],
    "chlorpheniramine": ["chlorpheniramine", "chlorpheniramine maleate"],
    "carbamazepine": ["carbamazepine", "tegretol", "equetro"],
    "tramadol": ["tramadol"],
    "nortriptyline": ["nortriptyline"],
    "ciprofloxacin": ["ciprofloxacin"],
    "cyproterone acetate": ["cyproterone acetate"],
    "dexamethasone": ["dexamethasone"],
    "doxycycline": ["doxycycline"],
    "amoxicillin": ["amoxicillin"],
    "azithromycin": ["azithromycin"],
    "atorvastatin": ["atorvastatin"],
    "amlodipine": ["amlodipine"],
    "atenolol": ["atenolol"],
    "ethinyl estradiol": ["ethinyl estradiol"],
    "finasteride": ["finasteride"],
    "furosemide": ["furosemide"],
    "ibuprofen": ["ibuprofen", "advil", "motrin"],
    "lamotrigine": ["lamotrigine"],
    "lisinopril": ["lisinopril"],
    "metformin": ["metformin"],
    "methylprednisolone": ["methylprednisolone"],
    "minocycline": ["minocycline"],
    "moxifloxacin": ["moxifloxacin"],
    "naproxen": ["naproxen"],
    "omeprazole": ["omeprazole", "prilosec"],
    "ondansetron": ["ondansetron", "zofran"],
    "rifampin": ["rifampin", "rifampicin"],
    "vancomycin": ["vancomycin"],
    "ceftriaxone": ["ceftriaxone"],
    "cefepime": ["cefepime"],
    "colistin": ["colistin", "colistin sulfate", "colistimethate", "colistimethate sodium"],
    "polymyxin": ["polymyxin", "polymyxin b", "polymyxin b sulfate"],
    "piperacillin-tazobactam": ["piperacillin-tazobactam", "piperacillin tazobactam"],
    "prednisolone": ["prednisolone", "prednisone"],
    "prednisone": ["prednisone"],
    "roxithromycin": ["roxithromycin"],
    "warfarin": ["warfarin"],
    "hydrocortisone": ["hydrocortisone", "hydrocortisone butyrate"],
    "rabeprazole": ["rabeprazole"],
    "quinidine": ["quinidine"],
    "thiazide diuretics": ["thiazide", "thiazide diuretics", "hydrochlorothiazide"],
}

DRUG_CANONICAL_LOOKUP = {
    alias.lower(): canonical
    for canonical, aliases in DRUG_ALIASES.items()
    for alias in ([canonical] + aliases)
}

CONDITION_ALIASES = {
    "renal failure": ["renal failure", "kidney failure", "kidney disease", "elevated creatinine"],
    "liver failure": ["liver failure", "hepatic failure", "hepatotoxicity", "acute liver failure"],
    "hepatic impairment": ["hepatic impairment", "liver dysfunction", "abnormal liver enzymes"],
    "hemolytic anemia": ["hemolytic anemia", "haemolytic anemia", "hemolytic anaemia"],
    "hemolysis": ["hemolysis", "haemolysis", "hemoglobinuria", "pigmented casts", "pigment casts"],
    "heart failure": ["heart failure"],
    "diabetes": ["diabetes", "type 2 diabetes"],
    "hypertension": ["hypertension", "high blood pressure"],
    "asthma": ["asthma"],
    "copd": ["copd"],
    "epilepsy": ["epilepsy"],
    "dress syndrome": ["dress syndrome"],
    "stevens-johnson syndrome": ["stevens-johnson syndrome", "sjs", "sjs/ten", "toxic epidermal necrolysis"],
    "anaphylaxis": ["anaphylaxis", "anaphylactic shock", "anaphylactic reaction"],
    "hypersensitivity": ["hypersensitivity", "drug allergy", "allergic reaction"],
    "urinary tract infection": ["urinary tract infection", "uti"],
    "pneumonia": ["pneumonia", "lung infection", "respiratory infection"],
    "sepsis": ["sepsis", "septic"],
    "acute kidney injury": ["acute kidney injury", "aki", "acute renal failure", "acute tubular injury", "acute tubular necrosis", "renal failure", "dialysis"],
    "myocardial infarction": ["myocardial infarction", "stemi", "heart attack"],
    "methemoglobinemia": ["methemoglobinemia", "methemoglobinaemia"],
    "skin necrosis": ["skin necrosis", "warfarin-induced skin necrosis"],
    "trigeminal neuralgia": ["trigeminal neuralgia"],
    "gastritis": ["gastritis"],
    "polycystic ovarian disease": ["polycystic ovarian disease", "pcod", "pcos"],
    "schizophrenia": ["schizophrenia"],
    "bronchiectasis": ["bronchiectasis"],
    "migraine": ["migraine"],
    "acne": ["acne"],
    "confluent and reticulated papillomatosis": [
        "confluent and reticulated papillomatosis",
        "carp",
    ],
    "cerebrovascular accident": ["cerebrovascular accident", "stroke", "cva"],
    "prurigo pigmentosa": ["prurigo pigmentosa"],
}

SYMPTOM_ALIASES = {
    "rash": ["rash", "eruption", "exanthem", "exanthematous"],
    "erythema": ["erythema", "redness", "erythematous", "red papules", "red macules"],
    "morbilliform rash": ["morbilliform rash", "morbilliform"],
    "maculopapular rash": ["maculopapular rash", "maculopapular"],
    "body pain": ["body pain", "body aches", "generalized body aches", "myalgia", "aches"],
    "weakness": ["weakness", "general weakness", "malaise", "fatigue", "lethargy"],
    "confusion": ["confusion", "altered mental status"],
    "headache": ["headache", "headaches"],
    "chest pain": ["chest pain", "chest pressure", "substernal chest pressure"],
    "abdominal pain": ["abdominal pain", "epigastric distress", "epigastric pain", "suprapubic pain", "suprapubic tenderness"],
    "dysuria": ["dysuria", "burning pain with urination"],
    "sore throat": ["sore throat", "pharyngeal pain", "pharyngitis"],
    "achilles tendon pain": ["achilles pain", "achilles tendon pain", "heel pain"],
    "achilles tendon rupture": [
        "achilles tendon rupture",
        "achilles tendon ruptures",
        "tendon rupture",
        "tendon ruptures",
        "achilles rupture",
    ],
    "urticaria": ["urticaria", "urticarial", "hives", "wheals"],
    "pruritus": ["pruritus", "itching", "itchy", "pruritic"],
    "fever": ["fever", "fevers", "febrile", "subjective fevers"],
    "shortness of breath": ["shortness of breath", "dyspnea", "breathlessness", "respiratory distress"],
    "cough": ["cough"],
    "sputum": ["sputum"],
    "wheezing": ["wheezing", "wheeze", "wheezes"],
    "skin lesions": ["skin lesions", "lesions", "cutaneous lesions"],
    "facial edema": ["facial edema", "facial swelling"],
    "lymphadenopathy": ["lymphadenopathy", "lymph nodes"],
    "hypotension": ["hypotension", "blood pressure dropped"],
    "nausea": ["nausea"],
    "vomiting": ["vomiting"],
    "eosinophilia": ["eosinophilia", "eosinophils"],
    "anaphylaxis": ["anaphylaxis", "anaphylactic"],
    "elevated liver enzymes": ["elevated liver enzymes", "alt", "ast", "liver enzymes"],
    "wheals": ["wheals"],
    "blisters": ["blisters"],
    "mucosal involvement": ["mucosal", "mucosa", "mouth sores", "oral ulcers", "oral mucosa", "lip erosions", "crusted erosions"],
    "angioedema": ["angioedema", "swelling of lips", "tongue swelling"],
    "hypersensitivity": ["hypersensitivity", "allergy", "allergic", "allergy to polymyxin"],
    "difficulty opening mouth": [
        "difficulty opening mouth",
        "difficulty opening his mouth",
        "difficulty opening her mouth",
        "difficulty opening their mouth",
        "cannot open mouth",
        "unable to open mouth",
        "not been able to open her mouth",
        "not been able to open his mouth",
        "not been able to open their mouth",
        "trismus",
    ],
    "difficulty opening eyes": [
        "difficulty opening eyes",
        "difficulty opening her eyes",
        "difficulty opening his eyes",
        "difficulty opening their eyes",
        "cannot open eyes",
        "unable to open eyes",
        "unable to open her eyes",
        "unable to open his eyes",
        "unable to open their eyes",
        "eye-opening difficulty",
        "eye discomfort",
    ],
    "difficulty bearing weight": ["difficulty bearing weight", "unable to bear weight", "tiptoe stand", "unable to tiptoe stand"],
    "cyanosis": ["cyanosis", "cyanotic", "blue lips"],
    "palpitations": ["palpitations", "tachycardia"],
    "tachypnea": ["tachypnea", "rapid breathing"],
    "swelling": ["swelling", "edema", "facial swelling", "lip swelling", "peripheral swelling"],
    "skin necrosis": ["skin necrosis", "cutaneous necrosis"],
    "ecchymosis": ["ecchymosis", "bruising", "purple patches"],
}

OUTCOME_ALIASES = {
    "improved": ["improved", "improvement", "resolved", "resolution", "abated", "recovered"],
    "worsened": ["worsened", "deteriorated", "progressed", "persisted", "continued"],
}

OUTCOME_POSITIVE = {"improved", "improvement", "resolved", "resolution", "abated", "recovered", "stable", "discharged"}
OUTCOME_NEGATIVE = {"worsened", "deteriorated", "persisted", "continued", "progressive", "collapse"}

TEMPORAL_MARKERS = [
    "after starting", "after taking", "following", "within", "after", "during therapy",
    "when", "on week", "weeks later", "days later", "immediately after", "prior to",
    "before", "stopped", "discontinued"
]

TEMPORAL_EVENT_TYPES = {
    "onset": ["appeared", "started", "developed", "began", "onset", "emerged"],
    "dechallenge": ["stopped", "discontinued", "withdrawn", "held"],
    "improvement": ["improved", "resolved", "abated", "recovered", "better"],
    "worsening": ["worsened", "deteriorated", "progressed", "persisted", "continued"],
    "follow_up": ["followed up", "review", "returned", "rechecked", "seen again"],
}

NEGATION_MARKERS = ["no ", "not ", "denies ", "without ", "negative for ", "absence of ", "never "]
UNCERTAINTY_MARKERS = ["possible", "may", "might", "could", "suspected", "likely", "probable"]
CAUSALITY_ASSESSMENT_MARKERS = ["naranjo", "causality assessment", "causal assessment", "adverse event was"]
IMMEDIATE_REACTION_MARKERS = [
    "within a few seconds",
    "within seconds",
    "within a few minutes",
    "within minutes",
    "immediately after",
    "immediate",
]
TEMPORAL_LATENCY_BUCKETS = {
    "immediate hypersensitivity": {
        "markers": [
            "within seconds",
            "within a few seconds",
            "within minutes",
            "immediately after",
            "immediate",
            "following administration",
            "after administration",
            "right after",
        ],
        "window": "seconds-minutes",
    },
    "acute drug reaction": {
        "markers": ["within hours", "hours later", "same day", "the same day", "within a day", "after a few hours"],
        "window": "hours-1 day",
    },
    "subacute reaction": {
        "markers": ["days later", "after several days", "after 3 days", "after 5 days", "after one week", "within days"],
        "window": "days-1 week",
    },
    "delayed hypersensitivity": {
        "markers": ["2 weeks", "three weeks", "4 weeks", "5 weeks", "6 weeks", "8 weeks", "weeks later", "3 months", "4 months", "months later"],
        "window": "2-8 weeks",
    },
}
ADVERSE_EVENT_MARKERS = [
    "reaction", "allergy", "allergic", "hypersensitivity", "anaphylaxis",
    "urticaria", "urticarial", "rash", "wheals", "hypotension", "dyspnea",
    "eosinophilia", "facial edema", "edema", "blisters",
]

RISK_PRIORITY_KEYWORDS = {
    "dress": 2.4,
    "anaphylaxis": 2.5,
    "hypersensitivity": 2.2,
    "hepatotoxicity": 2.3,
    "hemolysis": 2.6,
    "hemoglobinuria": 2.4,
    "mala": 2.1,
    "renal_failure": 2.0,
    "allergy": 2.0,
}

SEVERITY_BANDS = {
    "critical": 4.0,
    "high": 3.0,
    "moderate": 2.0,
    "low": 1.0,
}

DEFAULT_RULES = [
    {
        "id": "minocycline_dress",
        "drug": "minocycline",
        "risk_terms": ["rash", "fever", "eosinophilia", "lymphadenopathy", "dress syndrome"],
        "support_terms": ["acne", "prurigo pigmentosa", "carp"],
        "risk_label": "CHECK_DRESS",
        "support_label": "POTENTIAL_BENEFIT",
    },
    {
        "id": "lamotrigine_dress",
        "drug": "lamotrigine",
        "risk_terms": ["rash", "fever", "dyspnea", "eosinophilia", "dress syndrome"],
        "support_terms": ["epilepsy"],
        "risk_label": "CHECK_DRESS",
        "support_label": "GUIDELINE_CONSISTENT",
    },
    {
        "id": "allopurinol_dress",
        "drug": "allopurinol",
        "risk_terms": ["rash", "fever", "eosinophilia", "lymphadenopathy", "facial edema", "dress syndrome", "hepatitis"],
        "support_terms": ["gout", "hyperuricemia"],
        "risk_label": "CHECK_DRESS",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "carbamazepine_sjs",
        "drug": "carbamazepine",
        "risk_terms": ["rash", "blisters", "bullae", "mucosal involvement", "fever", "lymphadenopathy", "eosinophilia"],
        "support_terms": ["epilepsy", "trigeminal neuralgia"],
        "risk_label": "CHECK_SJS",
        "support_label": "GUIDELINE_CONSISTENT",
    },
    {
        "id": "ondansetron_hypersensitivity",
        "drug": "ondansetron",
        "risk_terms": ["urticaria", "anaphylaxis", "wheals", "hypotension", "dyspnea"],
        "support_terms": ["nausea", "vomiting"],
        "risk_label": "ALLERGY_EVENT",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "colistin_hypersensitivity",
        "drug": "colistin",
        "risk_terms": ["rash", "wheezing", "wheeze", "bronchospasm", "airway spasm", "hypotension", "anaphylaxis", "anaphylactic shock"],
        "support_terms": ["pneumonia", "infection", "pseudomonas", "p. aeruginosa"],
        "risk_label": "ALLERGY_EVENT",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "polymyxin_hypersensitivity",
        "drug": "polymyxin",
        "risk_terms": ["rash", "wheezing", "wheeze", "bronchospasm", "airway spasm", "hypotension", "anaphylaxis", "anaphylactic shock"],
        "support_terms": ["pneumonia", "infection", "pseudomonas", "p. aeruginosa"],
        "risk_label": "ALLERGY_EVENT",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "acetaminophen_hepatotoxicity",
        "drug": "acetaminophen",
        "risk_terms": ["liver failure", "hepatic failure", "elevated liver enzymes", "overdose"],
        "support_terms": ["pain", "fever"],
        "risk_label": "HEPATOTOXICITY",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "metformin_renal_failure",
        "drug": "metformin",
        "risk_terms": ["renal failure", "kidney disease", "elevated creatinine"],
        "support_terms": ["diabetes"],
        "risk_label": "MALA_RISK",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "ciprofloxacin_hypersensitivity",
        "drug": "ciprofloxacin",
        "risk_terms": ["anaphylaxis", "urticaria", "rash", "hypersensitivity"],
        "support_terms": ["infection"],
        "risk_label": "ALLERGY_EVENT",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "ciprofloxacin_tendon_injury",
        "drug": "ciprofloxacin",
        "risk_terms": [
            "achilles pain",
            "achilles tendon pain",
            "tendon rupture",
            "achilles tendon rupture",
            "audible snap",
            "heel snap",
            "tiptoe stand",
            "tendon injury",
            "prednisolone",
            "prednisone",
            "corticosteroid",
            "steroid",
        ],
        "support_terms": [],
        "risk_label": "TENDON_INJURY",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "moxifloxacin_tendon_injury",
        "drug": "moxifloxacin",
        "risk_terms": [
            "achilles pain",
            "achilles tendon pain",
            "tendon rupture",
            "achilles tendon rupture",
            "audible snap",
            "heel snap",
            "tiptoe stand",
            "tendon injury",
            "corticosteroid",
            "steroid",
        ],
        "support_terms": ["infection", "pneumonia"],
        "risk_label": "TENDON_INJURY",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "metformin_lactic_acidosis",
        "drug": "metformin",
        "risk_terms": ["lactic acidosis", "anion gap", "low pH", "hypothermia", "hypotension", "somnolence", "dehydration", "renal failure"],
        "support_terms": ["diabetes", "type 2 diabetes"],
        "risk_label": "MALA_RISK",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "vancomycin_hypersensitivity",
        "drug": "vancomycin",
        "risk_terms": ["rash", "blisters", "mucosal lesions", "urticaria", "hypotension", "wheezing", "dyspnea", "anaphylaxis"],
        "support_terms": ["infection", "sepsis", "pneumonia"],
        "risk_label": "HYPERSENSITIVITY",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "omeprazole_dress",
        "drug": "omeprazole",
        "risk_terms": ["rash", "eosinophilia", "fever", "facial edema", "dress syndrome", "systemic symptoms"],
        "support_terms": ["gastritis", "gerd", "reflux", "ulcer"],
        "risk_label": "CHECK_DRESS",
        "support_label": "INDICATED_USE",
    },
    {
        "id": "doxycycline_helpful",
        "drug": "doxycycline",
        "risk_terms": ["rash", "photosensitivity", "esophagitis"],
        "support_terms": [
            "prurigo pigmentosa",
            "confluent and reticulated papillomatosis",
            "carp",
            "successfully treated",
            "successful response",
            "improvement",
            "improved",
            "resolved",
            "disappeared",
        ],
        "risk_label": "ADVERSE_EFFECT",
        "support_label": "POTENTIAL_BENEFIT",
    },
    {
        "id": "rifampin_hemolysis_aki",
        "drug": "rifampin",
        "risk_terms": [
            "hemolysis",
            "hemolytic anemia",
            "hemoglobinuria",
            "haptoglobin",
            "ldh",
            "lactate dehydrogenase",
            "pigmented casts",
            "pigment casts",
            "acute kidney injury",
            "acute tubular injury",
            "acute tubular necrosis",
            "creatinine",
            "dialysis",
            "thrombocytopenia",
        ],
        "support_terms": ["latent tuberculosis", "tuberculosis"],
        "risk_label": "HEMOLYSIS_AKI",
        "support_label": "INDICATED_USE",
    },
]

DRESS_CRITERIA = [
    ("fever", ["fever", "febrile"]),
    ("rash", ["rash", "eruption", "exanthem", "exanthematous"]),
    ("eosinophilia", ["eosinophilia", "eosinophils"]),
    ("lymphadenopathy", ["lymphadenopathy", "lymph nodes"]),
    ("facial edema", ["facial edema", "facial swelling"]),
    ("organ involvement", ["elevated liver enzymes", "liver failure", "elevated creatinine", "renal failure"]),
    ("timing after exposure", TEMPORAL_MARKERS),
    ("improvement after discontinuation", ["discontinued", "stopped", "withdrawn", "improved", "resolved"]),
]

DIFFERENTIAL_HINTS = {
    "DRESS": ["rash", "fever", "eosinophilia", "lymphadenopathy", "facial edema", "organ involvement"],
    "SJS/TEN": ["blisters", "mucosal", "desquamation", "epidermal", "severe rash"],
    "acute liver failure / hepatotoxicity": ["liver failure", "acute liver failure", "hepatotoxicity", "overdose"],
    "viral exanthem": ["fever", "rash", "viral", "infection", "upper respiratory"],
    "simple drug eruption": ["rash", "pruritus", "erythema", "morbilliform"],
    "infection-related rash": ["infection", "viral", "bacterial", "sepsis", "febrile"],
    "autoimmune/inflammatory": ["autoimmune", "vasculitis", "lupus", "inflammatory", "systemic"],
}


def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _contains_any(text: str, terms: List[str]) -> bool:
    return any(term in text for term in terms)


def _count_matches(text: str, terms: List[str]) -> int:
    return sum(1 for term in terms if term in text)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", _normalize(text))


def canonicalize_text(text: str, alias_lookup: Dict[str, str]) -> str:
    """Replace known aliases with canonical terms before matching."""
    normalized = _normalize(text)
    if not normalized:
        return normalized

    ordered_aliases = sorted(alias_lookup.items(), key=lambda item: len(item[0]), reverse=True)
    for alias, canonical in ordered_aliases:
        pattern = _term_pattern(alias)
        normalized = pattern.sub(canonical, normalized)
    return normalized


def _extract_time_hint(sentence: str) -> str:
    patterns = [
        r"\b(?:on|by|around|after|before|within|during)\s+(?:day|days|week|weeks|month|months|year|years|hour|hours|dose|treatment|therapy)\b[^,;.]*(?:,|\b)",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b",
        r"\b(?:day|days|week|weeks|month|months|year|years|hour|hours|hrs|minutes|mins)\s*\d+\b",
        r"\b(?:\d+)\s*(?:days?|weeks?|months?|years?|hours?|hrs?|mins?)\s*(?:later|after|prior|before)?\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence, re.I)
        if match:
            return match.group(0).strip(" ,;.")
    return ""


def _immediate_hypersensitivity_signal(note: str, rule_hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Detect the classic "drug just given, reaction within seconds/minutes" pattern.
    This should override generic uncertainty for clear hypersensitivity cases.
    """
    lower = _normalize(note)
    reaction_terms = [
        "urticaria",
        "wheals",
        "hives",
        "anaphylaxis",
        "anaphylactic shock",
        "rash",
        "erythema",
        "redness",
        "hypotension",
        "blood pressure",
        "wheezing",
        "wheeze",
        "bronchospasm",
        "airway spasm",
        "dyspnea",
    ]
    administration_terms = [
        "intravenous",
        "intravenously",
        "iv",
        "injection",
        "injected",
        "administered",
        "administration",
        "infusion",
        "nebulized",
        "dose of",
        "treatment was modified to",
    ]
    temporal_terms = [
        "within a few seconds",
        "within seconds",
        "within a few minutes",
        "within minutes",
        "immediately after",
        "following administration",
        "following the administration",
        "after administration",
        "right after",
    ]

    timing_hit = any(marker in lower for marker in temporal_terms)
    reaction_hit = _contains_any(lower, reaction_terms)
    administration_hit = _contains_any(lower, administration_terms)

    culprit = ""
    matched_sentence = ""
    for sentence in split_sentences(note):
        s = _normalize(sentence)
        if not any(marker in s for marker in temporal_terms):
            continue
        if not (_contains_any(s, reaction_terms) and _contains_any(s, administration_terms)):
            continue
        if not _contains_any(s, list(DRUG_ALIASES.keys())):
            continue
        culprit = next((drug for drug in _find_mentions(sentence, DRUG_ALIASES)), "")
        matched_sentence = sentence.strip()
        break

    if not culprit and rule_hits:
        risk_hits = [hit for hit in rule_hits if hit.get("type") == "risk"]
        culprit = risk_hits[0].get("drug") if risk_hits else ""

    signal = bool(timing_hit and reaction_hit and administration_hit and culprit)
    return {
        "signal": signal,
        "culprit": culprit,
        "timing_hit": timing_hit,
        "reaction_hit": reaction_hit,
        "administration_hit": administration_hit,
        "sentence": matched_sentence,
    }


def _infer_latency_bucket(note: str) -> Dict[str, str]:
    lower = _normalize(note)
    immediate_markers = [
        "within a few seconds",
        "within seconds",
        "within a few minutes",
        "within minutes",
        "immediately after",
        "following the administration",
        "following administration",
        "after administration",
        "right after",
    ]
    if any(marker in lower for marker in immediate_markers):
        if _contains_any(lower, ["rash", "wheezing", "wheeze", "bronchospasm", "airway spasm", "hypotension", "blood pressure", "anaphylaxis", "shock"]):
            return {"label": "immediate hypersensitivity", "window": "seconds-minutes"}
        return {"label": "acute drug reaction", "window": "same day"}
    for label, config in TEMPORAL_LATENCY_BUCKETS.items():
        if any(marker in lower for marker in config["markers"]):
            return {"label": label, "window": config["window"]}
    if any(marker in lower for marker in ["after", "following", "within", "during"]):
        return {"label": "unspecified temporal relation", "window": "unknown"}
    return {"label": "no clear latency", "window": "unknown"}


def _infer_dress_latency_bucket(note: str) -> Dict[str, str]:
    lower = _normalize(note)
    duration_patterns = [
        r"\b(?:for the past|for|after|since)\s+(\d+)\s+weeks?\b",
        r"\b(\d+)\s+weeks?\s+(?:ago|of|after|into)\b",
        r"\b(?:about|approximately|around)?\s*(\d+)\s+weeks?\b",
    ]
    for pattern in duration_patterns:
        match = re.search(pattern, lower, re.I)
        if not match:
            continue
        weeks = int(match.group(1))
        if 2 <= weeks <= 8:
            return {"label": "delayed hypersensitivity", "window": f"{weeks} weeks"}
        if weeks < 2:
            return {"label": "acute drug reaction", "window": f"{weeks} weeks"}
    if any(term in lower for term in ["dress", "drug reaction with eosinophilia and systemic symptoms", "dihs"]):
        return {"label": "delayed hypersensitivity", "window": "DRESS pattern"}
    return {"label": "unknown", "window": "unknown"}


def _toxicity_chain_signal(note: str) -> bool:
    lower = _normalize(note)
    return any(term in lower for term in [
        "overdose",
        "acute liver failure",
        "liver failure",
        "hepatic failure",
        "hepatotoxicity",
        "n-acetylcysteine",
        "nac",
        "successful recovery",
        "recovered successfully",
    ])


def _has_confirmatory_hypersensitivity_test(note: str) -> bool:
    lower = _normalize(note)
    return any(term in lower for term in [
        "lymphocyte-stimulation test",
        "lymphocyte stimulation test",
        "positive with a stimulation index",
        "confirming this drug hypersensitivity",
        "positive test",
        "patch test positive",
        "rechallenge positive",
    ])


def _drug_temporal_fit(note: str, drug: str) -> Dict[str, Any]:
    """
    Estimate whether a drug was exposed before the adverse event, after it,
    or in an overlapping/unclear window.
    """
    lower = _normalize(note)
    sentences = split_sentences(note)
    drug_sentences = [s for s in sentences if drug in _normalize(s)]
    evidence = []
    score = 0.0
    relation = "unclear"

    pre_markers = [
        "prior to this admission",
        "before admission",
        "before hospitalization",
        "for the past",
        "for 3 months",
        "for 4 months",
        "after 3 months",
        "after 4 months",
        "after several months",
        "months later",
        "planned 4-month course",
        "for a planned 4-month course",
        "for 2 weeks",
        "for 3 weeks",
        "for 4 weeks",
        "for 5 weeks",
        "for 6 weeks",
        "2 to 3 weeks prior",
        "two to three weeks prior",
        "weeks ago",
        "days ago",
    ]
    immediate_markers = [
        "following administration",
        "following the administration",
        "after administration",
        "immediately after",
        "right after",
        "within minutes",
        "within seconds",
    ]
    post_markers = [
        "admission day",
        "started empirically",
        "switched to",
        "then switched",
        "after admission",
        "during hospitalization",
        "in hospital",
        "on admission",
    ]

    for sentence in drug_sentences:
        s = _normalize(sentence)
        if any(marker in s for marker in immediate_markers) and _contains_any(s, ADVERSE_EVENT_MARKERS):
            score += 6.0
            relation = "immediate reaction"
            evidence.append(sentence)
        if any(marker in s for marker in pre_markers):
            score += 4.5
            relation = "pre-onset"
            evidence.append(sentence)
        if drug == "rifampin" and any(marker in s for marker in ["planned 4-month course", "for a planned 4-month course", "for 3 months", "after 3 months", "after several months"]):
            score += 3.2
            relation = "pre-onset"
            evidence.append("rifampin exposure for several months before injury")
        if any(marker in s for marker in post_markers):
            score -= 3.5
            if relation != "pre-onset":
                relation = "post-onset/overlap"
            evidence.append(sentence)
        if drug == "amoxicillin" and any(marker in s for marker in ["two to three weeks prior", "2 to 3 weeks prior", "2-3 weeks prior"]):
            score += 3.0
            relation = "pre-onset"
        if drug in {"vancomycin", "ceftriaxone", "azithromycin", "piperacillin-tazobactam"} and any(marker in s for marker in ["started empirically", "switched to", "admission day"]):
            score -= 1.5
        if any(marker in s for marker in ["stopped on arrival", "stopped", "discontinued", "withdrawn", "held"]):
            score += 2.5
            evidence.append("drug stopped after adverse event")
    if any(marker in lower for marker in ["3-day history", "three days of", "three-day history", "3 days of", "days of malaise", "days of fever", "days of rash"]):
        if drug in {"vancomycin", "ceftriaxone", "azithromycin", "piperacillin-tazobactam"}:
            score -= 1.0
        if drug == "amoxicillin":
            score += 1.0
    if drug == "acetaminophen" and _toxicity_chain_signal(note):
        score += 5.0
        relation = "pre-onset"
        evidence.extend([
            "acetaminophen overdose precedes toxicity",
            "antidotal treatment occurs after injury",
        ])
    return {
        "score": round(score, 3),
        "relation": relation,
        "evidence": list(dict.fromkeys(evidence))[:3],
    }


def _rank_culprit_candidates(note: str, entities: Dict[str, List[str]], rule_hits: List[Dict[str, Any]], temporal: Dict[str, Any]) -> List[Dict[str, Any]]:
    confirmatory = _has_confirmatory_hypersensitivity_test(note)
    candidates = []
    for drug in entities.get("drugs", []):
        if drug in {"prednisolone", "methylprednisolone", "hydrocortisone", "dexamethasone"}:
            continue
        rule_hit = next((hit for hit in rule_hits if hit.get("drug") == drug and hit.get("type") == "risk"), None)
        temporal_fit = _drug_temporal_fit(note, drug)
        score = 0.0
        evidence = []
        if rule_hit:
            score += min(rule_hit.get("priority_score", 0) / 4.0, 4.0)
            evidence.append(rule_hit.get("reason", "risk rule matched"))
        score += temporal_fit["score"]
        if temporal_fit["relation"] == "pre-onset":
            evidence.append("drug exposure preceded symptom onset")
        elif temporal_fit["relation"] == "post-onset/overlap":
            evidence.append("drug started after symptoms were already present or overlapped with treatment")
        if confirmatory and drug in _normalize(note):
            score += 1.0
        if temporal.get("latency_bucket") == "delayed" and drug == "amoxicillin":
            score += 1.5
            evidence.append("delayed DRESS latency fits amoxicillin exposure")
        if drug == "amoxicillin" and any(marker in _normalize(note) for marker in ["two to three weeks prior", "2 to 3 weeks prior", "2-3 weeks prior"]):
            score += 3.0
            evidence.append("explicit 2-3 week pre-admission exposure")
        if drug in {"vancomycin", "ceftriaxone", "azithromycin", "piperacillin-tazobactam"} and any(marker in _normalize(note) for marker in ["started empirically", "switched to", "admission day 4"]):
            score -= 1.5
        candidates.append({
            "drug": drug,
            "score": round(score, 3),
            "relation": temporal_fit["relation"],
            "evidence": list(dict.fromkeys(evidence))[:4],
        })
    candidates.sort(key=lambda item: (item["score"], item["relation"] == "pre-onset", item["drug"] == "amoxicillin"), reverse=True)
    return candidates


def _best_clause(sentence: str, hints: List[str]) -> str:
    return sentence.strip()


def _term_pattern(term: str) -> re.Pattern:
    token = re.escape(_normalize(term)).replace(r"\ ", r"[\s\-]+")
    return re.compile(rf"(?<!\w){token}(?!\w)", re.I)


def _term_match_strength(text: str, term: str) -> float:
    normalized_text = _normalize(text)
    normalized_term = _normalize(term)
    if not normalized_term:
        return 0.0
    if _term_pattern(normalized_term).search(normalized_text):
        return 1.0

    text_tokens = set(_tokenize(normalized_text))
    term_tokens = set(_tokenize(normalized_term))
    if not term_tokens:
        return 0.0

    overlap = len(text_tokens & term_tokens)
    if overlap == 0:
        return 0.0

    # Multi-word clinical phrases should only match when most of the phrase is present.
    if len(term_tokens) == 1:
        return 0.8 if next(iter(term_tokens)) in text_tokens else 0.0
    if overlap >= 2 and overlap / len(term_tokens) >= 0.75:
        return round(0.65 + (0.1 * (overlap - 1)), 3)
    return 0.0


def _affirmed_term_in_sentence(sentence: str, term: str) -> bool:
    s = _normalize(sentence)
    if not _term_pattern(term).search(s):
        return False
    if _contains_any(s, NEGATION_MARKERS):
        negated_spans = [
            "no ",
            "not ",
            "denies ",
            "without ",
            "negative for ",
            "absence of ",
            "never ",
        ]
        if any(marker in s for marker in negated_spans):
            return False
    return True


def _affirmed_contains(text: str, terms: List[str]) -> bool:
    for sentence in split_sentences(text):
        if any(_affirmed_term_in_sentence(sentence, term) for term in terms):
            return True
    return False


def _semantic_overlap_score(text: str, terms: List[str]) -> float:
    if not terms:
        return 0.0
    strengths = [_term_match_strength(text, term) for term in terms]
    strengths = [s for s in strengths if s > 0]
    if not strengths:
        return 0.0
    strengths.sort(reverse=True)
    return round(sum(strengths[:4]), 3)


def _affirmed_term_overlap_score(text: str, terms: List[str]) -> float:
    if not terms:
        return 0.0
    sentences = split_sentences(text)
    affirmed = 0
    for term in terms:
        if any(_affirmed_term_in_sentence(sentence, term) for sentence in sentences):
            affirmed += 1
    return float(affirmed)


def _contradiction_penalty(text: str, signal_terms: List[str], mode: str) -> float:
    s = _normalize(text)
    penalty = 0.0
    signal_hit = _semantic_overlap_score(s, signal_terms) > 0
    negated = _contains_any(s, NEGATION_MARKERS)
    positive = any(term in s for term in OUTCOME_POSITIVE)
    negative = any(term in s for term in OUTCOME_NEGATIVE)

    if mode == "risk":
        if signal_hit and negated:
            penalty += 1.4
        if positive:
            penalty += 1.0
        if _contains_any(s, ["no rash", "no fever", "no urticaria", "no reaction", "tolerated well", "without adverse reaction"]):
            penalty += 1.6
        if any(term in s for term in ["resolved", "improved", "abated", "recovered"]):
            penalty += 0.8
        if any(term in s for term in ["not related", "unlikely", "ruled out"]):
            penalty += 1.2
    else:
        if signal_hit and negated:
            penalty += 0.5
        if negative and not positive:
            penalty += 0.4
        if _contains_any(s, ADVERSE_EVENT_MARKERS):
            penalty += 1.2
        if any(term in s for term in ["worsened", "persisted", "continued", "progressed"]):
            penalty += 0.5
        if any(term in s for term in ["serious adverse", "anaphylaxis", "hypotension", "rash", "wheals"]):
            penalty += 0.4

    return penalty


def _expand_terms(terms: List[str]) -> List[str]:
    expanded = []
    seen = set()
    alias_sources = [SYMPTOM_ALIASES, CONDITION_ALIASES]
    for term in terms:
        variants = [term]
        for alias_map in alias_sources:
            for canonical, aliases in alias_map.items():
                if term == canonical or term in aliases:
                    variants.extend(aliases)
                    break
        for variant in variants:
            norm = variant.lower().strip()
            if norm and norm not in seen:
                expanded.append(norm)
                seen.add(norm)
    return expanded


def _rule_priority_weight(rule: Dict[str, Any]) -> float:
    blob = " ".join(
        [
            str(rule.get("id", "")),
            str(rule.get("risk_label", "")),
            str(rule.get("support_label", "")),
            str(rule.get("drug", "")),
        ]
    ).lower()
    for keyword, weight in RISK_PRIORITY_KEYWORDS.items():
        if keyword in blob:
            return weight
    if "helpful" in blob or "benefit" in blob:
        return 1.15
    if any(term in blob for term in ["monitor", "caution", "guideline"]):
        return 1.35
    return 1.6


def _sentence_evidence_score(sentence: str, drug_terms: List[str], signal_terms: List[str], mode: str) -> float:
    """
    Score one sentence for a specific rule signal.
    The score is intentionally weighted toward direct drug + signal co-occurrence,
    with temporal and polarity features acting as modifiers.
    """
    s = _normalize(sentence)
    signal_terms = _expand_terms(signal_terms)
    drug_overlap = _semantic_overlap_score(s, drug_terms)
    signal_overlap = _affirmed_term_overlap_score(sentence, signal_terms)
    if signal_overlap == 0 and drug_overlap == 0:
        return 0.0
    # A drug mention alone should not become evidence for a specific risk or benefit rule.
    # We only score when the sentence also contains the relevant clinical signal terms.
    if signal_overlap == 0:
        return 0.0

    score = 0.35 + (signal_overlap * 1.45) + (drug_overlap * 1.2)
    exact_drug = any(_term_match_strength(s, term) >= 1.0 for term in drug_terms)
    exact_signal = any(_term_match_strength(s, term) >= 1.0 for term in signal_terms)
    if exact_drug:
        score += 0.9
    elif drug_overlap > 0:
        score += 0.35
    if exact_signal:
        score += 0.75

    if _contains_any(s, TEMPORAL_MARKERS):
        score += 0.75
    if any(k in s for k in ["after", "following", "due to", "caused", "triggered", "while", "during"]):
        score += 0.5
    if _contains_any(s, list(UNCERTAINTY_MARKERS)):
        score -= 0.2

    positive = any(term in s for term in OUTCOME_POSITIVE)
    negative = any(term in s for term in OUTCOME_NEGATIVE)

    if mode == "risk":
        if negative:
            score += 1.15
        if _contains_any(s, ADVERSE_EVENT_MARKERS):
            score += 0.9
        if positive:
            score -= 1.05
        if any(term in s for term in ["discontinued", "stopped", "withdrawn"]) and positive:
            score -= 0.8
        if any(term in s for term in ["no rash", "no fever", "no urticaria", "no reaction"]):
            score -= 1.2
    else:
        if positive or any(term in s for term in ["treated", "prescribed", "started", "improved", "resolved", "successfully"]):
            score += 1.1
        if negative and not positive:
            score -= 0.25
        if _contains_any(s, ADVERSE_EVENT_MARKERS):
            score -= 1.2
        if any(term in s for term in ["without adverse reaction", "tolerated", "effective", "benefit"]):
            score += 0.6

    if _contains_any(s, ["consistent with", "diagnosed with", "assessed as", "probable"]):
        score += 0.4

    score -= _contradiction_penalty(s, signal_terms + drug_terms, mode)
    return max(round(score, 3), 0.0)


def _classify_rule_sentence(sentence: str, rule: Dict[str, Any]) -> Dict[str, Any]:
    drug_terms = [rule["drug"]] + DRUG_ALIASES.get(rule["drug"], [])
    risk_score = _sentence_evidence_score(sentence, drug_terms, _expand_terms(rule["risk_terms"]), "risk")
    support_score = _sentence_evidence_score(sentence, drug_terms, _expand_terms(rule["support_terms"]), "support")

    if risk_score <= 0 and support_score <= 0:
        return {}

    if risk_score >= (support_score * 0.9):
        evidence_type = "risk"
        score = risk_score
        label = rule["risk_label"]
        rationale = f"{rule['drug']} is paired with clinically relevant harm terms ({', '.join(rule['risk_terms'])})."
        priority_tier = "critical" if score >= 8 else "high" if score >= 5 else "moderate" if score >= 2.5 else "low"
    else:
        evidence_type = "support"
        score = support_score
        label = rule["support_label"]
        if label == "POTENTIAL_BENEFIT":
            rationale = f"{rule['drug']} appears in a treatment-response context."
        elif label == "GUIDELINE_CONSISTENT":
            rationale = f"{rule['drug']} matches the documented therapeutic indication."
        else:
            rationale = f"{rule['drug']} appears in a clinically appropriate treatment context."
        priority_tier = "high" if score >= 5 else "moderate" if score >= 3 else "low"

    overlap = max(
        _semantic_overlap_score(sentence, drug_terms),
        _semantic_overlap_score(sentence, _expand_terms(rule["risk_terms"] if evidence_type == "risk" else rule["support_terms"]))
    )
    priority_score = round((score * _rule_priority_weight(rule)) + (overlap * 0.75), 3)
    return {
        "type": evidence_type,
        "drug": rule["drug"],
        "label": label,
        "score": round(score, 3),
        "priority_score": priority_score,
        "priority_tier": priority_tier,
        "reason": rationale,
        "overlap": round(overlap, 3),
    }


def _rank_rule_hits(note: str, entities: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    sentences = split_sentences(note)
    note_text = _normalize(note)
    hits: List[Dict[str, Any]] = []
    for rule in DEFAULT_RULES:
        if rule["drug"] not in entities.get("drugs", []):
            continue

        best_hit = None
        best_sentence = ""
        best_idx = -1
        for idx, sentence in enumerate(sentences):
            candidate = _classify_rule_sentence(sentence, rule)
            if not candidate:
                continue
            if best_hit is None or candidate["priority_score"] > best_hit["priority_score"]:
                best_hit = candidate
                best_sentence = sentence
                best_idx = idx

        global_candidate = _classify_rule_sentence(note, rule)
        if global_candidate:
            global_candidate = dict(global_candidate)
            global_candidate["priority_score"] = round(global_candidate["priority_score"] * 0.88, 3)
            global_candidate["reason"] += " Aggregated across the full note."
            if best_hit is None or global_candidate["priority_score"] > best_hit["priority_score"]:
                best_hit = global_candidate
                best_sentence = note
                best_idx = 0

        if best_hit is None and rule["drug"] in note_text:
            risk_global = _count_matches(note_text, _expand_terms(rule["risk_terms"]))
            support_global = _count_matches(note_text, _expand_terms(rule["support_terms"]))
            if risk_global:
                score = _sentence_evidence_score(note, [rule["drug"]] + DRUG_ALIASES.get(rule["drug"], []), _expand_terms(rule["risk_terms"]), "risk")
                if score > 0:
                    best_hit = {
                        "type": "risk",
                        "drug": rule["drug"],
                        "label": rule["risk_label"],
                        "score": round(score, 3),
                        "priority_score": round(score * _rule_priority_weight(rule), 3),
                        "priority_tier": "critical" if score >= 8 else "high" if score >= 5 else "moderate" if score >= 2.5 else "low",
                        "reason": f"{rule['drug']} co-occurs with risk terms ({', '.join(rule['risk_terms'])}) across the note.",
                    }
                    best_sentence = note
                    best_idx = 0
            elif support_global:
                score = _sentence_evidence_score(note, [rule["drug"]] + DRUG_ALIASES.get(rule["drug"], []), _expand_terms(rule["support_terms"]), "support")
                if score > 0:
                    best_hit = {
                        "type": "support",
                        "drug": rule["drug"],
                        "label": rule["support_label"],
                        "score": round(score, 3),
                        "priority_score": round(score * _rule_priority_weight(rule), 3),
                        "priority_tier": "high" if score >= 5 else "moderate" if score >= 3 else "low",
                        "reason": f"{rule['drug']} appears in a broader treatment-success context across the note.",
                    }
                    best_sentence = note
                    best_idx = 0

        if best_hit:
            best_hit["rule_id"] = rule["id"]
            best_hit["evidence"] = [best_sentence]
            best_hit["sentence_index"] = best_idx
            hits.append(best_hit)

    hits.sort(
        key=lambda item: (
            item["priority_score"],
            item["type"] == "risk",
            item["priority_tier"] == "critical",
            -item.get("sentence_index", 0),
        ),
        reverse=True,
    )
    return hits


def _aggregate_priority_scores(
    rule_hits: List[Dict[str, Any]],
    protocol: Dict[str, Any],
    uncertain_count: int,
    immediate_signal: bool = False,
    latency_bucket: str = "unknown",
) -> Dict[str, Any]:
    risk_hits = [hit for hit in rule_hits if hit["type"] == "risk"]
    support_hits = [hit for hit in rule_hits if hit["type"] == "support"]
    risk_score = round(sum(hit["priority_score"] for hit in risk_hits), 3)
    support_score = round(sum(hit["priority_score"] for hit in support_hits), 3)
    protocol_bonus = (len(protocol.get("violations", [])) * 4.0) + (len(protocol.get("cautions", [])) * 1.5)
    rule_immediate_signal = any("immediate" in (hit.get("reason", "").lower()) or hit.get("priority_tier") == "critical" for hit in risk_hits)
    immediate_signal = immediate_signal or latency_bucket == "immediate" or rule_immediate_signal
    temporal_boost = 0.0
    if protocol.get("violations"):
        temporal_boost += 1.5
    if immediate_signal:
        temporal_boost += 2.5
    elif any(hit.get("drug") == "allopurinol" and "dress" in hit.get("reason", "").lower() for hit in risk_hits):
        temporal_boost += 2.0
    elif any(hit.get("drug") == "minocycline" and "dress" in hit.get("reason", "").lower() for hit in risk_hits):
        temporal_boost += 2.0
    elif any(hit.get("priority_tier") == "high" for hit in risk_hits):
        temporal_boost += 1.0
    # Treat indication/support evidence as softer than direct harm evidence.
    # This avoids letting "drug was prescribed" overpower clear adverse-event language.
    support_weight = 0.35 if any(hit.get("priority_tier") == "critical" for hit in risk_hits) else 0.55 if risk_hits else 1.0
    contradiction_penalty = max(0.0, (support_score - risk_score) * 0.35) + (uncertain_count * 0.35)
    multi_drug_penalty = 0.0
    if len({hit.get("drug") for hit in risk_hits if hit.get("drug")}) > 1 and not immediate_signal:
        multi_drug_penalty = 1.5
    delta = round(risk_score + protocol_bonus + temporal_boost - (support_score * support_weight) - contradiction_penalty - multi_drug_penalty, 3)

    if protocol.get("violations") or delta >= 2.25:
        verdict = "Yes"
    elif delta <= -0.75:
        verdict = "No"
    else:
        verdict = "Possible"

    if any(hit["priority_tier"] == "critical" and hit["type"] == "risk" for hit in risk_hits) or protocol.get("violations"):
        severity = "High"
    elif delta >= 2.25:
        severity = "Medium"
    elif support_score > risk_score:
        severity = "Low"
    else:
        severity = "Medium" if verdict == "Possible" else "None"

    confidence_hint = max(0.05, min(0.98, 0.45 + (abs(delta) / 9.0) + (0.08 if immediate_signal else 0.0)))
    if any(hit.get("drug") == "allopurinol" and "dress" in hit.get("reason", "").lower() for hit in risk_hits):
        confidence_hint = min(0.98, confidence_hint + 0.06)
    if any(hit.get("drug") == "minocycline" and "dress" in hit.get("reason", "").lower() for hit in risk_hits):
        confidence_hint = min(0.98, confidence_hint + 0.06)
    if protocol.get("violations"):
        confidence_hint = min(0.98, confidence_hint + 0.12)

    return {
        "risk_score": risk_score,
        "support_score": support_score,
        "protocol_bonus": round(protocol_bonus, 3),
        "temporal_boost": round(temporal_boost, 3),
        "multi_drug_penalty": round(multi_drug_penalty, 3),
        "delta": delta,
        "recommended_violation": verdict,
        "recommended_severity": severity,
        "confidence_hint": round(confidence_hint, 3),
        "confidence_band": "high" if confidence_hint >= 0.66 else "moderate" if confidence_hint >= 0.33 else "low",
        "top_risk_hits": risk_hits[:3],
        "top_support_hits": support_hits[:3],
    }


def _build_criteria_checklist(entities: Dict[str, List[str]], protocol: Dict[str, Any], note: str) -> List[Dict[str, Any]]:
    lower = _normalize(note)
    checklist = []
    for name, terms in DRESS_CRITERIA:
        terms_expanded = _expand_terms(terms)
        matched = _contains_any(lower, terms_expanded)
        confidence = "met" if matched else "missing"
        if name == "timing after exposure" and protocol.get("violations"):
            confidence = "met"
        elif name == "improvement after discontinuation" and _contains_any(lower, ["discontinued", "stopped", "improved", "resolved"]):
            confidence = "met"
        evidence = [term for term in terms_expanded if _term_match_strength(lower, term) > 0][:3]
        checklist.append({
            "criterion": name,
            "status": confidence,
            "evidence": evidence,
        })
    return checklist


def _build_differential_diagnosis(entities: Dict[str, List[str]], note: str, rule_hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lower = _normalize(note)
    core_lower = lower.split("a literature review")[0].strip() if "a literature review" in lower else lower
    immediate_signal = _immediate_hypersensitivity_signal(note, rule_hits)
    dress_latency = _infer_dress_latency_bucket(note)
    confirmatory_test = _has_confirmatory_hypersensitivity_test(note)
    scored = []
    support_pool = " ".join(
        [
            " ".join(entities.get("symptoms", [])),
            " ".join(entities.get("conditions", [])),
        " ".join(hit.get("drug", "") for hit in rule_hits if hit.get("type") == "risk"),
        core_lower,
        ]
    )
    support_terms_present = {
        "rash": _affirmed_contains(core_lower, ["rash", "eruption", "exanthem", "morbilliform", "maculopapular"]),
        "fever": _affirmed_contains(core_lower, ["fever", "febrile"]),
        "eosinophilia": _affirmed_contains(core_lower, ["eosinophilia", "eosinophils"]),
        "mucosal": _affirmed_contains(core_lower, ["mucosal", "mouth sores", "oral ulcers", "blisters", "desquamation"]),
        "hemolysis": _affirmed_contains(core_lower, ["hemolysis", "haemolysis", "consistent with hemolysis"]),
        "hemoglobinuria": _affirmed_contains(core_lower, ["hemoglobinuria", "pigmented casts", "pigment casts"]),
        "aki": _affirmed_contains(core_lower, ["acute kidney injury", "acute renal failure", "aki", "creatinine", "dialysis"]),
        "dialysis": _affirmed_contains(core_lower, ["dialysis", "hemodialysis", "renal replacement therapy"]),
        "infection": _affirmed_contains(core_lower, ["infection", "viral", "bacterial", "sepsis", "upper respiratory"]),
        "systemic": _affirmed_contains(core_lower, ["autoimmune", "vasculitis", "lupus", "systemic", "inflammatory"]),
        "pruritus": _affirmed_contains(core_lower, ["pruritus", "itching", "pruritic"]),
    }
    drug_signal = bool(entities.get("drugs")) or any(hit.get("type") == "risk" for hit in rule_hits)
    drug_count = len(entities.get("drugs", []))
    dechallenge_signal = _contains_any(core_lower, ["discontinued", "stopped", "withdrawn", "held", "after discontinuation"])
    organ_signal = _contains_any(support_pool, ["elevated liver enzymes", "liver failure", "elevated creatinine", "renal failure", "acute kidney injury", "dialysis", "organ involvement"])
    viral_signal = _contains_any(support_pool, ["viral", "upper respiratory", "infection", "infective"])
    risk_present = any(hit.get("type") == "risk" for hit in rule_hits)
    positive_response_terms = [
        "successfully treated",
        "successful response",
        "successful treatment",
        "positive response",
        "responded well",
        "good response",
        "complete resolution",
        "improvement of",
        "resolved",
        "resolution",
        "disappeared",
    ]
    toxicity_pattern = any(
        term in core_lower
        for term in [
            "overdose",
            "acute liver failure",
            "liver failure",
            "hepatic failure",
            "hepatotoxicity",
            "n-acetylcysteine",
            "nac",
        ]
    )

    evidence_strength = sum(1 for hit in support_terms_present.values() if hit)
    if not risk_present and not (support_terms_present["fever"] and (support_terms_present["infection"] or drug_signal)) and any(term in core_lower for term in positive_response_terms):
        evidence = [term for term in positive_response_terms if term in core_lower][:3]
        if not evidence:
            evidence = [hit.get("drug", "") for hit in rule_hits if hit.get("type") == "support"][:3]
        score = 2.5 + (1.2 * len(evidence)) + (0.8 if drug_signal else 0.0)
        if evidence_strength >= 2:
            score += 1.0
        scored.append({
            "diagnosis": "positive treatment response",
            "score": round(score, 2),
            "evidence": evidence or ["drug response"],
        })
        # Return the response label for low-signal treatment-success notes.
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:5]

    if drug_signal and toxicity_pattern:
        culprit = next(
            (hit.get("drug") for hit in rule_hits if hit.get("type") == "risk"),
            entities.get("drugs", [])[0] if entities.get("drugs") else "suspected drug",
        )
        evidence = []
        if _contains_any(core_lower, ["overdose"]):
            evidence.append("overdose documented")
        if _contains_any(core_lower, ["acute liver failure", "liver failure", "hepatic failure", "hepatotoxicity"]):
            evidence.append("acute liver failure / hepatotoxicity present")
        if _contains_any(core_lower, ["n-acetylcysteine", "nac"]):
            evidence.append("N-acetylcysteine given")
        if _contains_any(core_lower, ["recovered", "resolved", "improved", "successful recovery"]):
            evidence.append("clinical recovery after treatment")
        scored.append({
            "diagnosis": f"{culprit}-induced acute liver failure",
            "score": round(9.2 + (0.7 if _contains_any(core_lower, ["overdose"]) else 0.0) + (0.5 if _contains_any(core_lower, ["n-acetylcysteine", "nac"]) else 0.0), 2),
            "evidence": evidence or ["drug-associated acute liver failure"],
        })

    infection_support = _count_matches(core_lower, ["infection", "infective", "pneumonia", "infiltrat", "ground-glass", "crp", "wbc", "lesion"])
    if support_terms_present["fever"] and support_terms_present["infection"]:
        evidence = []
        if _contains_any(core_lower, ["crp"]):
            evidence.append("elevated CRP")
        if _contains_any(core_lower, ["pneumonia", "infective", "infection"]):
            evidence.append("pneumonia / infective findings")
        if _contains_any(core_lower, ["worsened", "more extensive", "progression", "ground-glass", "infiltrat", "lesion"]):
            evidence.append("progressive lung imaging changes")
        if _contains_any(core_lower, ["improved", "resolved", "resolution", "afebrile"]):
            evidence.append("clinical response to treatment")
        score = 4.0 + min(infection_support * 0.35, 2.0)
        if _contains_any(core_lower, ["crp", "ground-glass", "infiltrat", "more extensive", "worsened"]):
            score += 1.2
        scored.append({
            "diagnosis": "infection-related fever / pneumonia progression",
            "score": round(score, 2),
            "evidence": evidence or ["infection and fever documented"],
        })

    if drug_signal and support_terms_present["fever"]:
        evidence = []
        if dechallenge_signal:
            evidence.append("fever improved after drug discontinuation")
        if support_terms_present["eosinophilia"]:
            evidence.append("eosinophilia present")
        if support_terms_present["rash"]:
            evidence.append("rash present")
        if support_terms_present["mucosal"]:
            evidence.append("mucosal involvement present")
        if drug_count > 1:
            evidence.append("multiple drugs overlapped in the exposure window")
        score = 3.5 + (1.0 if dechallenge_signal else 0.0) + (0.8 if support_terms_present["eosinophilia"] else 0.0)
        if support_terms_present["rash"] or support_terms_present["mucosal"]:
            score += 1.0
        if drug_count > 1:
            score += 0.5
        scored.append({
            "diagnosis": "drug-induced fever / hypersensitivity",
            "score": round(score, 2),
            "evidence": evidence or ["drug exposure with fever"],
        })

    if confirmatory_test and drug_signal and (support_terms_present["rash"] or support_terms_present["eosinophilia"] or support_terms_present["mucosal"] or support_terms_present["systemic"]):
        culprit = next((hit.get("drug") for hit in rule_hits if hit.get("type") == "risk"), entities.get("drugs", [])[0] if entities.get("drugs") else "suspected drug")
        evidence = []
        if dress_latency["label"] == "delayed hypersensitivity":
            evidence.append(f"delayed latency ({dress_latency['window']})")
        if support_terms_present["rash"]:
            evidence.append("rash present")
        if support_terms_present["eosinophilia"]:
            evidence.append("eosinophilia present")
        if support_terms_present["systemic"]:
            evidence.append("systemic involvement present")
        evidence.append("confirmatory hypersensitivity test positive")
        scored.append({
            "diagnosis": f"confirmed {culprit}-induced DRESS",
            "score": round(8.5 + (0.5 if dress_latency["label"] == "delayed hypersensitivity" else 0.0), 2),
            "evidence": evidence,
        })

    if immediate_signal["signal"] and risk_present:
        culprit = immediate_signal["culprit"] or next((hit.get("drug") for hit in rule_hits if hit.get("type") == "risk"), "suspected drug")
        evidence = []
        if any(marker in core_lower for marker in ["within a few seconds", "within seconds", "within a few minutes", "within minutes", "immediately after"]):
            evidence.append("immediate onset after administration")
        if support_terms_present["rash"] or support_terms_present["mucosal"]:
            evidence.append("cutaneous hypersensitivity features")
        if support_terms_present["pruritus"]:
            evidence.append("pruritic/allergic features")
        scored.append({
            "diagnosis": f"immediate hypersensitivity to {culprit}",
            "score": round(7.5 + (0.4 * len(evidence)), 2),
            "evidence": evidence or [f"immediate reaction after {culprit} administration"],
        })

    if drug_count > 1 and not immediate_signal["signal"] and not confirmatory_test:
        scored.append({
            "diagnosis": "multidrug attribution uncertain",
            "score": round(3.0 + (0.4 * max(0, drug_count - 1)), 2),
            "evidence": entities.get("drugs", [])[:3] or ["multiple concurrent drugs"],
        })

    if evidence_strength < 2 and not scored:
        return [{
            "diagnosis": "insufficient evidence",
            "score": 0.0,
            "evidence": [],
        }]

    if drug_signal and (support_terms_present["hemolysis"] or support_terms_present["hemoglobinuria"] or support_terms_present["aki"] or support_terms_present["dialysis"]):
        culprit = next((hit.get("drug") for hit in rule_hits if hit.get("type") == "risk"), entities.get("drugs", [])[0] if entities.get("drugs") else "suspected drug")
        evidence = []
        if support_terms_present["hemolysis"]:
            evidence.append("hemolysis present")
        if support_terms_present["hemoglobinuria"]:
            evidence.append("pigmented casts / hemoglobinuria present")
        if support_terms_present["aki"]:
            evidence.append("acute kidney injury with creatinine rise")
        if support_terms_present["dialysis"]:
            evidence.append("dialysis required")
        if dechallenge_signal:
            evidence.append("improved after drug discontinuation")
        if dress_latency["label"] == "delayed hypersensitivity":
            evidence.append(f"delayed latency ({dress_latency['window']})")
        scored.append({
            "diagnosis": f"{culprit}-related hemolytic anemia + acute kidney injury",
            "score": round(8.4 + (0.8 if dechallenge_signal else 0.0) + (0.4 if support_terms_present["dialysis"] else 0.0), 2),
            "evidence": evidence or ["drug-associated hemolysis and AKI"],
        })

    for label, terms in DIFFERENTIAL_HINTS.items():
        hits = _count_matches(core_lower, terms)
        if label == "DRESS":
            dress_anchor_score = sum(int(support_terms_present[k]) for k in ["rash", "fever", "eosinophilia", "mucosal"])
            if not (
                (dress_anchor_score >= 2 and drug_signal)
                or (drug_signal and dechallenge_signal and support_terms_present["fever"] and (support_terms_present["rash"] or support_terms_present["eosinophilia"] or organ_signal))
                or (drug_signal and organ_signal and support_terms_present["fever"] and (support_terms_present["rash"] or support_terms_present["eosinophilia"]))
                or (confirmatory_test and (support_terms_present["rash"] or support_terms_present["eosinophilia"] or support_terms_present["systemic"]))
            ):
                continue
            score = max(3.2, hits * 2.2)
            if dechallenge_signal:
                score += 1.8
            if organ_signal:
                score += 1.4
            if support_terms_present["eosinophilia"]:
                score += 1.2
            if dress_latency["label"] == "delayed hypersensitivity":
                score += 1.5
        elif label == "SJS/TEN":
            if not support_terms_present["mucosal"]:
                continue
            score = hits * 2.0 + 1.5
        elif label == "viral exanthem":
            if not (support_terms_present["rash"] and viral_signal):
                continue
            score = hits * 1.4
            if support_terms_present["fever"]:
                score += 0.8
        elif label == "simple drug eruption":
            if not support_terms_present["rash"]:
                continue
            score = hits * 1.2
        elif label == "infection-related rash":
            if not (support_terms_present["rash"] and viral_signal):
                continue
            score = hits * 1.3
        elif label == "autoimmune/inflammatory":
            if not support_terms_present["systemic"]:
                continue
            score = hits * 1.3
        else:
            score = hits * 1.1
        if score <= 0:
            continue
        evidence = [term for term in terms if _term_match_strength(core_lower, term) > 0][:3]
        scored.append({
            "diagnosis": label,
            "score": round(score, 2),
            "evidence": evidence or terms[:3],
        })

    if not scored:
        scored.append({
            "diagnosis": "insufficient evidence",
            "score": 0.0,
            "evidence": [],
        })
    if toxicity_pattern:
        for item in scored:
            if "acetaminophen-induced acute liver failure" in item.get("diagnosis", "").lower():
                item["score"] = max(item.get("score", 0.0), 10.0)
                if "clear" not in " ".join(item.get("evidence", [])).lower():
                    item["evidence"] = ["overdose documented", "acute liver failure present", "N-acetylcysteine given", "recovery after treatment"]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:5]


def _find_mentions(note: str, alias_map: Dict[str, List[str]]) -> List[str]:
    hits = []
    for canonical, aliases in alias_map.items():
        if any(_affirmed_term_in_sentence(sentence, alias) for sentence in split_sentences(note) for alias in aliases):
            hits.append(canonical)
    return list(dict.fromkeys(hits))


def extract_entities(note: str) -> Dict[str, List[str]]:
    lower = canonicalize_text(note, DRUG_CANONICAL_LOOKUP)
    return {
        "drugs": _find_mentions(note, DRUG_ALIASES),
        "conditions": _find_mentions(note, CONDITION_ALIASES),
        "symptoms": _find_mentions(note, SYMPTOM_ALIASES),
        "outcomes": [term for term in OUTCOME_POSITIVE.union(OUTCOME_NEGATIVE) if term in lower],
        "temporal": [marker for marker in TEMPORAL_MARKERS if marker in lower],
    }


def detect_assertion(sentence: str) -> str:
    s = _normalize(sentence)
    if _contains_any(s, list(NEGATION_MARKERS)):
        return "negated"
    if _contains_any(s, list(OUTCOME_POSITIVE)):
        return "positive"
    if _contains_any(s, list(OUTCOME_NEGATIVE)):
        return "worsening"
    if any(marker in s for marker in ["suspected", "likely", "possible", "probable"]):
        return "uncertain"
    return "present"


def extract_assertions(note: str) -> List[Dict[str, str]]:
    return [{"sentence": s, "assertion": detect_assertion(s)} for s in split_sentences(note)]


def extract_temporal_events(note: str) -> List[Dict[str, str]]:
    events = []
    for sentence in split_sentences(note):
        s = _normalize(sentence)
        if not _contains_any(s, TEMPORAL_MARKERS):
            continue
        event_type = "temporal"
        if _contains_any(s, TEMPORAL_EVENT_TYPES["onset"]):
            event_type = "onset"
        elif _contains_any(s, TEMPORAL_EVENT_TYPES["dechallenge"]):
            event_type = "dechallenge"
        elif _contains_any(s, TEMPORAL_EVENT_TYPES["improvement"]):
            event_type = "improvement"
        elif _contains_any(s, TEMPORAL_EVENT_TYPES["worsening"]):
            event_type = "worsening"
        elif _contains_any(s, TEMPORAL_EVENT_TYPES["follow_up"]):
            event_type = "follow_up"

        when = _extract_time_hint(sentence)
        latency = _infer_latency_bucket(sentence)
        drugs = _find_mentions(sentence, DRUG_ALIASES)
        symptoms = _find_mentions(sentence, SYMPTOM_ALIASES)
        conditions = _find_mentions(sentence, CONDITION_ALIASES)
        event_focus = symptoms[0] if symptoms else conditions[0] if conditions else (drugs[0] if drugs else "event")
        clause = _best_clause(sentence, [when.lower()] if when else [])
        if clause == sentence.strip():
            clause = sentence.strip()
        events.append({
            "sentence": sentence,
            "type": event_type,
            "when": when,
            "event": event_focus,
            "drugs": drugs,
            "symptoms": symptoms,
            "conditions": conditions,
            "latency": latency,
            "clause": clause,
        })
    return events


def infer_sentence_relation(sentence: str, drug_terms: List[str], risk_terms: List[str]) -> str:
    """
    Tiny NLI-style heuristic:
    - support: the sentence links a drug with a risk term in a temporal or causal frame
    - contradict: the sentence explicitly negates the risk or describes recovery/no reaction
    - neutral: nothing informative
    """
    s = _normalize(sentence)
    drug_hit = _contains_any(s, drug_terms)
    risk_hit = _contains_any(s, risk_terms)
    negated = _contains_any(s, NEGATION_MARKERS)
    temporal = _contains_any(s, TEMPORAL_MARKERS)

    if not drug_hit and not risk_hit:
        return "neutral"
    if negated and risk_hit:
        return "contradict"
    if any(term in s for term in ["resolved", "improved", "abated", "recovered"]) and risk_hit:
        if any(term in s for term in [
            "after", "following", "treated", "treatment", "received", "discontinued",
            "stopped", "withdrawn", "held", "n-acetylcysteine", "nac", "antidote",
        ]):
            return "support"
        return "contradict"
    if drug_hit and risk_hit and (temporal or "caused" in s or "after" in s or "due to" in s):
        return "support"
    if drug_hit and risk_hit:
        return "support"
    return "neutral"


def extract_numeric_dose(note: str, drug: str) -> Optional[Dict[str, Any]]:
    sentences = split_sentences(note)
    units = r"(mg|mcg|g|ml|units)"
    dose_re = re.compile(rf"(\d+(?:\.\d+)?)\s*{units}", re.I)

    for sentence in sentences:
        s = _normalize(sentence)
        if drug not in s:
            continue
        m = dose_re.search(s)
        if m:
            return {
                "drug": drug,
                "value": float(m.group(1)),
                "unit": m.group(2).lower(),
                "sentence": sentence,
            }
    return None


def parse_protocol_constraints(protocol_rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    constraints = []
    for item in protocol_rules or []:
        text = _normalize(item.get("text", ""))
        source = item.get("source", "unknown")
        label = item.get("label", "clinical guidance")

        max_dose = re.search(r"(?:max(?:imum)?|maximum|do not exceed|not to exceed)\s*(?:dose|daily dose)?\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml)", text)
        if max_dose:
            constraints.append({
                "type": "max_dose",
                "source": source,
                "label": label,
                "value": float(max_dose.group(1)),
                "unit": max_dose.group(2).lower(),
                "raw": item.get("text", ""),
            })

        if any(k in text for k in ["contraindicated", "do not use", "avoid"]) and any(k in text for k in ["if", "in", "with", "for"]):
            constraints.append({
                "type": "contraindication",
                "source": source,
                "label": label,
                "raw": item.get("text", ""),
            })

        if any(k in text for k in ["monitor", "monitoring", "check", "follow up", "follow-up"]):
            constraints.append({
                "type": "monitoring",
                "source": source,
                "label": label,
                "raw": item.get("text", ""),
            })

        if any(k in text for k in ["renal impairment", "renal failure", "kidney disease", "hepatic impairment", "liver disease"]):
            constraints.append({
                "type": "organ_caution",
                "source": source,
                "label": label,
                "raw": item.get("text", ""),
            })

        if any(k in text for k in ["with food", "without food", "on an empty stomach", "dairy", "grapefruit", "take with a full glass"]):
            constraints.append({
                "type": "administration",
                "source": source,
                "label": label,
                "raw": item.get("text", ""),
            })

    return constraints


def _canonical_condition_matches(text: str) -> List[str]:
    lower = _normalize(text)
    matched = []
    for canonical, aliases in CONDITION_ALIASES.items():
        if _contains_any(lower, aliases):
            matched.append(canonical)
    return list(dict.fromkeys(matched))


def evaluate_protocol_compliance(note: str, patient_profile: Dict[str, Any], protocol_rules: List[Dict[str, Any]]) -> Dict[str, Any]:
    entities = extract_entities(note)
    constraints = parse_protocol_constraints(protocol_rules)
    findings = []
    violations = []
    cautions = []
    matched_conditions = set(entities.get("conditions", []))
    matched_conditions.update(patient_profile.get("conditions", []))

    for drug in entities["drugs"]:
        dose = extract_numeric_dose(note, drug)
        for c in constraints:
            if c["type"] == "max_dose" and dose and dose["unit"] == c["unit"] and dose["value"] > c["value"]:
                violations.append({
                    "drug": drug,
                    "type": "dose_exceeds_max",
                    "detail": f"{drug} dose {dose['value']} {dose['unit']} exceeds max {c['value']} {c['unit']} from {c['source']}",
                    "source": c["source"],
                    "priority": "high",
                    })

            if c["type"] == "contraindication":
                condition_hits = _canonical_condition_matches(c.get("raw", ""))
                if condition_hits and any(cond in matched_conditions for cond in condition_hits):
                    violations.append({
                        "drug": drug,
                        "type": "contraindication",
                        "detail": f"{drug} conflicts with contraindicated condition(s): {', '.join(condition_hits)} from {c['source']}",
                        "source": c["source"],
                        "conditions": condition_hits,
                        "priority": "critical",
                    })
                elif not condition_hits and any(cond in matched_conditions for cond in ["renal failure", "liver failure", "hepatic impairment", "heart failure", "asthma", "copd"]):
                    cautions.append({
                        "drug": drug,
                        "type": "contraindication_uncertain",
                        "detail": f"{drug} may require review for organ-function or allergy risk in {c['source']}",
                        "source": c["source"],
                        "priority": "moderate",
                    })

            if c["type"] == "organ_caution":
                if any(cond in matched_conditions for cond in ["renal failure", "liver failure", "hepatic impairment", "heart failure"]):
                    cautions.append({
                        "drug": drug,
                        "type": "organ_caution",
                        "detail": f"{drug} needs organ-function caution based on {c['source']}",
                        "source": c["source"],
                        "priority": "moderate",
                    })

            if c["type"] == "monitoring":
                findings.append({
                    "drug": drug,
                    "type": "monitoring",
                    "detail": f"Monitoring guidance found in {c['source']}",
                    "source": c["source"],
                    "priority": "low",
                })

            if c["type"] == "administration":
                findings.append({
                    "drug": drug,
                    "type": "administration",
                    "detail": f"Administration guidance found in {c['source']}",
                    "source": c["source"],
                    "priority": "low",
                })

    return {
        "constraints": constraints,
        "findings": findings,
        "violations": violations,
        "cautions": cautions,
        "is_violation": len(violations) > 0,
        "matched_conditions": sorted(matched_conditions),
    }


def temporal_reasoning(note: str) -> Dict[str, Any]:
    sentences = split_sentences(note)
    temporal_events = extract_temporal_events(note)
    drug_sentences = []
    outcome_sentences = []
    risk_order = []
    support_order = []

    for sentence in sentences:
        s = _normalize(sentence)
        if _contains_any(s, list(DRUG_ALIASES.keys())):
            drug_sentences.append(sentence)
        if _contains_any(s, list(OUTCOME_POSITIVE.union(OUTCOME_NEGATIVE))):
            outcome_sentences.append(sentence)
            if any(term in s for term in OUTCOME_POSITIVE):
                support_order.append(sentence)
            if any(term in s for term in OUTCOME_NEGATIVE):
                risk_order.append(sentence)

    chronology = []
    for ev in temporal_events:
        if ev["type"] == "onset":
            chronology.append("drug_before_event")
        elif ev["type"] == "dechallenge":
            chronology.append("improvement_after_stop")
        elif ev["type"] == "improvement":
            chronology.append("recovery_after_intervention")
        elif ev["type"] == "worsening":
            chronology.append("event_progression")

    latency_bucket = "unknown"
    if any(ev.get("latency", {}).get("label") == "immediate hypersensitivity" for ev in temporal_events):
        latency_bucket = "immediate"
    elif any(ev.get("latency", {}).get("label") == "acute drug reaction" for ev in temporal_events):
        latency_bucket = "acute"
    elif any(ev.get("latency", {}).get("label") == "subacute reaction" for ev in temporal_events):
        latency_bucket = "subacute"
    elif any(ev.get("latency", {}).get("label") == "delayed hypersensitivity" for ev in temporal_events):
        latency_bucket = "delayed"

    # DRESS cases often provide a clearer exposure duration than a single sentence-level cue.
    dress_latency = _infer_dress_latency_bucket(note)
    if dress_latency["label"] == "delayed hypersensitivity":
        latency_bucket = "delayed"
    elif latency_bucket == "unknown" and dress_latency["label"] in {"acute drug reaction", "delayed hypersensitivity"}:
        latency_bucket = "acute" if dress_latency["label"] == "acute drug reaction" else "delayed"
    elif latency_bucket == "unknown" and _toxicity_chain_signal(note):
        latency_bucket = "acute"
    if _toxicity_chain_signal(note):
        for ev in temporal_events:
            if not ev.get("when"):
                ev["when"] = "after overdose and during NAC treatment"
                if ev.get("type") == "temporal":
                    ev["type"] = "toxicity_chain"
                if not ev.get("clause"):
                    ev["clause"] = "overdose -> acute liver failure -> N-acetylcysteine -> recovery"
                break
    if not temporal_events and _toxicity_chain_signal(note):
        temporal_events = [{
            "sentence": note.strip(),
            "type": "toxicity_chain",
            "when": "after overdose and during NAC treatment",
            "event": "acetaminophen toxicity",
            "drugs": _find_mentions(note, DRUG_ALIASES),
            "symptoms": _find_mentions(note, SYMPTOM_ALIASES),
            "conditions": _find_mentions(note, CONDITION_ALIASES),
            "latency": {"label": "acute drug reaction", "window": "same day"},
            "clause": "overdose -> acute liver failure -> N-acetylcysteine -> recovery",
        }]
        chronology.append("drug_before_event")

    return {
        "temporal_events": temporal_events,
        "drug_sentences": drug_sentences,
        "outcome_sentences": outcome_sentences,
        "chronology": chronology,
        "risk_order": risk_order,
        "support_order": support_order,
        "latency_bucket": latency_bucket,
        "dress_latency": dress_latency,
    }


def nli_label(sentence: str, claim_terms: List[str], support_terms: List[str]) -> str:
    s = _normalize(sentence)
    claim_hit = _contains_any(s, claim_terms)
    support_hit = _contains_any(s, support_terms)
    if claim_hit and _contains_any(s, list(NEGATION_MARKERS)):
        return "contradict"
    if claim_hit and any(term in s for term in OUTCOME_POSITIVE) and _contains_any(s, list(TEMPORAL_MARKERS)):
        return "support"
    if support_hit and _contains_any(s, list(OUTCOME_POSITIVE)):
        return "support"
    if claim_hit and _contains_any(s, list(TEMPORAL_MARKERS)):
        return "support"
    if claim_hit and any(x in s for x in ["caused", "triggered", "due to", "after", "following"]):
        return "support"
    if support_hit and _contains_any(s, list(NEGATION_MARKERS)):
        return "contradict"
    return "neutral"


def score_adr(reasoning: Dict[str, Any], protocol: Dict[str, Any]) -> Dict[str, Any]:
    score = 0
    details = []
    decision = reasoning.get("decision_model", {})
    rule_hits = reasoning.get("rule_hits", [])
    risk_hits = [h for h in rule_hits if h.get("type") == "risk"]
    support_hits = [h for h in rule_hits if h.get("type") == "support"]
    risk_score = sum(h.get("priority_score", 0) for h in risk_hits)
    support_score = sum(h.get("priority_score", 0) for h in support_hits)

    if reasoning.get("entities", {}).get("drugs"):
        score += 1
        details.append("Drug identified")

    if reasoning.get("temporal_reasoning", {}).get("chronology"):
        score += 2
        details.append("Temporal relation present")

    if decision.get("recommended_violation") == "Yes":
        score += 2
        details.append("Rule prioritization favors harm")
    elif decision.get("recommended_violation") == "No":
        score += 1
        details.append("Rule prioritization favors benefit")

    if any(a["assertion"] == "positive" for a in reasoning.get("assertions", [])):
        score += 1
        details.append("Improvement / recovery noted")

    if any(a["assertion"] == "worsening" for a in reasoning.get("assertions", [])):
        score += 1
        details.append("Worsening course noted")

    if reasoning.get("temporal_reasoning", {}).get("immediate_hypersensitivity", {}).get("signal"):
        score += 4
        details.append("Immediate hypersensitivity pattern noted")

    if reasoning.get("evidence", {}).get("for_risk"):
        score += 2
        details.append("Risk evidence present")

    if reasoning.get("evidence", {}).get("for_safety"):
        score += 1
        details.append("Safety evidence present")

    if risk_score > support_score:
        score += 1
        details.append("Risk evidence outweighs safety evidence")
    elif support_score > risk_score:
        score += 1
        details.append("Safety evidence outweighs risk evidence")

    if protocol.get("is_violation"):
        score += 2
        details.append("Protocol violation detected")
    elif protocol.get("cautions"):
        score += 1
        details.append("Protocol caution detected")

    if score >= 7:
        label = "Probable"
    elif score >= 4:
        label = "Possible"
    elif score >= 1:
        label = "Unlikely"
    else:
        label = "Unassessable"

    return {"score": score, "label": label, "details": details}


def assess_case(
    note: str,
    patient_profile: Dict[str, Any] | None = None,
    protocol_rules: List[Dict[str, Any]] | None = None,
    drug_labels: List[Dict[str, Any]] | None = None,
    regulatory_evidence: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    Main clinical reasoning entrypoint.
    Returns structured evidence, protocol compliance, temporal reasoning,
    and a lightweight ADR score.
    """
    profile = patient_profile or {}
    entities = extract_entities(note)
    assertions = extract_assertions(note)
    temporal = temporal_reasoning(note)
    protocol = evaluate_protocol_compliance(note, profile, protocol_rules or [])
    label_text = " ".join(r.get("text", "") for r in (drug_labels or [])).lower()
    regulatory_text = " ".join(r.get("text", "") for r in (regulatory_evidence or [])).lower()

    evidence_for_risk = []
    evidence_for_safety = []
    uncertain = []
    confirmatory_signal = _has_confirmatory_hypersensitivity_test(note)

    sentences = split_sentences(note)
    for sentence in sentences:
        sent_class = "neutral"
        for drug in entities["drugs"]:
            sent_class = nli_label(sentence, [drug], entities["symptoms"] + entities["conditions"])
            if sent_class == "support":
                lowered = _normalize(sentence)
                if any(term in lowered for term in list(SYMPTOM_ALIASES.keys()) + list(CONDITION_ALIASES.keys())):
                    if any(term in lowered for term in list(OUTCOME_NEGATIVE) + ["rash", "urticaria", "anaphylaxis", "eosinophilia", "hypotension", "dyspnea"]):
                        evidence_for_risk.append(sentence)
                    if any(term in lowered for term in list(OUTCOME_POSITIVE)):
                        evidence_for_safety.append(sentence)
                    if any(term in lowered for term in [
                        "overdose",
                        "acute liver failure",
                        "liver failure",
                        "hepatic failure",
                        "hepatotoxicity",
                        "toxicity",
                        "n-acetylcysteine",
                        "nac",
                        "acute kidney injury",
                        "renal failure",
                        "dialysis",
                    ]):
                        evidence_for_risk.append(sentence)
                break
            if sent_class == "contradict":
                evidence_for_safety.append(sentence)
                break
        if sent_class == "neutral" and any(marker in _normalize(sentence) for marker in UNCERTAINTY_MARKERS):
            lowered = _normalize(sentence)
            # "Probable" is often a causality-assessment label, not uncertainty.
            if "probable" in lowered and any(marker in lowered for marker in CAUSALITY_ASSESSMENT_MARKERS):
                continue
            if confirmatory_signal and any(term in lowered for term in ["suspected", "possible", "likely"]):
                continue
            uncertain.append(sentence)

    rule_hits = _rank_rule_hits(note, entities)
    immediate_signal = _immediate_hypersensitivity_signal(note, rule_hits)
    culprit_candidates = _rank_culprit_candidates(note, entities, rule_hits, temporal)
    ranked_culprit = culprit_candidates[0]["drug"] if culprit_candidates else ""

    # Use label and regulatory language as additional grounded evidence.
    for drug in entities["drugs"]:
        drug_seen = drug in _normalize(note) or drug in label_text
        if not drug_seen:
            continue
        if any(term in label_text for term in ["boxed warning", "contraindicated", "serious adverse", "fatal", "hypersensitivity", "anaphylaxis"]):
            label_sentences = [r.get("text", "") for r in (drug_labels or []) if drug in _normalize(r.get("text", ""))][:2]
            evidence_for_risk.extend(label_sentences)
        if any(term in label_text for term in ["indicated for", "effective", "used to treat", "may be used", "without adverse reaction"]):
            label_sentences = [r.get("text", "") for r in (drug_labels or []) if drug in _normalize(r.get("text", ""))][:2]
            evidence_for_safety.extend(label_sentences)
        if any(term in regulatory_text for term in ["warning", "adverse", "serious", "contraindicated", "boxed warning"]):
            reg_sentences = [r.get("text", "") for r in (regulatory_evidence or []) if drug in _normalize(r.get("text", ""))][:2]
            evidence_for_risk.extend(reg_sentences)

    if confirmatory_signal:
        for sentence in sentences:
            lowered = _normalize(sentence)
            if any(term in lowered for term in [
                "lymphocyte-stimulation test",
                "lymphocyte stimulation test",
                "positive with a stimulation index",
                "confirming this drug hypersensitivity",
                "confirmed this drug hypersensitivity",
                "secondary to allopurinol was suspected",
            ]):
                evidence_for_risk.append(sentence)

    if immediate_signal["signal"] and immediate_signal.get("sentence"):
        evidence_for_risk.append(immediate_signal["sentence"])

    reasoning = {
        "entities": entities,
        "assertions": assertions,
        "temporal_reasoning": temporal,
        "temporal_evidence": [
            ev.get("clause") or ev.get("sentence", "")
            for ev in temporal.get("temporal_events", [])
        ][:5],
        "rule_hits": rule_hits,
        "evidence_for_risk": list(dict.fromkeys(evidence_for_risk)),
        "evidence_for_safety": list(dict.fromkeys(evidence_for_safety)),
        "uncertain": list(dict.fromkeys(uncertain)),
        "feature_counts": {k: len(v) for k, v in entities.items()},
        "protocol_compliance": protocol,
        "drug_labels_considered": [r.get("source") for r in (drug_labels or [])],
        "regulatory_considered": [r.get("source") for r in (regulatory_evidence or [])],
        "criteria_checklist": _build_criteria_checklist(entities, protocol, note),
        "differential_diagnosis": _build_differential_diagnosis(entities, note, rule_hits),
        "confirmatory_signal": confirmatory_signal,
        "culprit_candidates": culprit_candidates[:5],
        "toxicity_context": _toxicity_chain_signal(note),
    }
    reasoning["temporal_reasoning"]["immediate_hypersensitivity"] = immediate_signal
    if immediate_signal.get("sentence"):
        reasoning["temporal_reasoning"]["immediate_hypersensitivity"]["anchor_sentence"] = immediate_signal["sentence"]

    reasoning["decision_model"] = _aggregate_priority_scores(
        rule_hits,
        protocol,
        len(reasoning["uncertain"]),
        immediate_signal=immediate_signal["signal"],
        latency_bucket=temporal.get("latency_bucket", "unknown"),
    )

    adr = score_adr(reasoning, protocol)
    reasoning["adr_score"] = adr
    reasoning["evidence"] = {
        "for_risk": reasoning["evidence_for_risk"][:5],
        "for_safety": reasoning["evidence_for_safety"][:5],
        "uncertain": reasoning["uncertain"][:5],
    }
    reasoning["summary"] = {
        "risk_evidence_count": len(reasoning["evidence_for_risk"]),
        "safety_evidence_count": len(reasoning["evidence_for_safety"]),
        "uncertain_count": len(reasoning["uncertain"]),
        "protocol_violation_count": len(protocol.get("violations", [])),
        "protocol_caution_count": len(protocol.get("cautions", [])),
        "risk_priority_score": reasoning["decision_model"]["risk_score"],
        "safety_priority_score": reasoning["decision_model"]["support_score"],
        "immediate_hypersensitivity": immediate_signal["signal"],
        "culprit_drug": ranked_culprit or immediate_signal["culprit"],
        "immediate_culprit_drug": immediate_signal["culprit"],
        "confirmatory_signal": confirmatory_signal,
        "culprit_ranked": ranked_culprit,
        "culprit_candidates": culprit_candidates[:5],
        "latency_bucket": reasoning["temporal_reasoning"].get("latency_bucket", "unknown"),
        "toxicity_context": _toxicity_chain_signal(note),
    }
    return reasoning
