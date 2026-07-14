# src/verification_agent.py
# openFDA + RxNorm drug-drug interaction API

import logging

import requests

logger = logging.getLogger(__name__)

# Known drug-drug interactions (fallback database when API fails)
KNOWN_INTERACTIONS = {
    frozenset(["warfarin", "aspirin"]): {
        "drugs": "Warfarin + Aspirin",
        "description": "Increased risk of bleeding. Both drugs inhibit platelet function and anticoagulation. Concurrent use significantly increases bleeding risk.",
        "severity": "MAJOR"
    },
    frozenset(["metformin", "contrast media"]): {
        "drugs": "Metformin + Iodinated Contrast Media",
        "description": "Risk of lactic acidosis in patients with renal impairment. Metformin should be held before contrast procedures.",
        "severity": "MAJOR"
    },
    frozenset(["warfarin", "nsaid"]): {
        "drugs": "Warfarin + NSAIDs",
        "description": "Increased bleeding risk. NSAIDs inhibit platelet aggregation and may displace warfarin from protein binding.",
        "severity": "MAJOR"
    },
    frozenset(["warfarin", "ibuprofen"]): {
        "drugs": "Warfarin + Ibuprofen",
        "description": "Significant increase in anticoagulant effect. Risk of serious bleeding complications.",
        "severity": "MAJOR"
    },
    frozenset(["warfarin", "aspirin", "ibuprofen"]): {
        "drugs": "Triple therapy: Warfarin + Aspirin + Ibuprofen",
        "description": "Extremely high bleeding risk. Triple antithrombotic therapy substantially increases hemorrhage risk.",
        "severity": "MAJOR"
    },
    frozenset(["citalopram", "tramadol"]): {
        "drugs": "Citalopram + Tramadol",
        "description": "Risk of serotonin syndrome. Both increase serotonergic activity.",
        "severity": "MAJOR"
    },
    frozenset(["fluoxetine", "tramadol"]): {
        "drugs": "Fluoxetine + Tramadol",
        "description": "Risk of serotonin syndrome and seizures. SSRIs combined with tramadol increase CNS effects.",
        "severity": "MAJOR"
    },
    frozenset(["metformin", "alcohol"]): {
        "drugs": "Metformin + Alcohol",
        "description": "Increased risk of lactic acidosis. Alcohol may impair metformin clearance.",
        "severity": "MODERATE"
    },
    frozenset(["lisinopril", "potassium"]): {
        "drugs": "ACE Inhibitor (Lisinopril) + Potassium supplementation",
        "description": "Risk of hyperkalemia. ACE inhibitors reduce potassium excretion.",
        "severity": "MODERATE"
    },
    frozenset(["azithromycin", "warfarin"]): {
        "drugs": "Azithromycin + Warfarin",
        "description": "Increased anticoagulant effect and bleeding risk. Azithromycin may inhibit warfarin metabolism.",
        "severity": "MODERATE"
    },
    frozenset(["digoxin", "verapamil"]): {
        "drugs": "Digoxin + Verapamil",
        "description": "Risk of digoxin toxicity. Verapamil reduces digoxin clearance.",
        "severity": "MAJOR"
    },
    frozenset(["metoprolol", "verapamil"]): {
        "drugs": "Beta-blocker (Metoprolol) + Verapamil",
        "description": "Risk of bradycardia, heart block, and HF exacerbation. Both reduce AV conduction.",
        "severity": "MAJOR"
    },
    # Added 10+ more interactions
    frozenset(["lisinopril", "spironolactone"]): {
        "drugs": "ACE Inhibitor (Lisinopril) + Spironolactone",
        "description": "Increased risk of hyperkalemia. Both agents retain potassium.",
        "severity": "MAJOR"
    },
    frozenset(["atorvastatin", "clarithromycin"]): {
        "drugs": "Atorvastatin + Clarithromycin (macrolide antibiotic)",
        "description": "Risk of statin toxicity and myopathy. Macrolide inhibits statin metabolism.",
        "severity": "MAJOR"
    },
    frozenset(["simvastatin", "erythromycin"]): {
        "drugs": "Simvastatin + Erythromycin",
        "description": "Risk of severe myopathy and rhabdomyolysis. Erythromycin inhibits CYP3A4.",
        "severity": "MAJOR"
    },
    frozenset(["metformin", "RadiologicContrast"]): {
        "drugs": "Metformin + Radiologic Iodinated Contrast",
        "description": "Lactic acidosis risk. Metformin should be held before contrast procedures.",
        "severity": "MAJOR"
    },
    frozenset(["sertraline", "tramadol"]): {
        "drugs": "Sertraline (SSRI) + Tramadol",
        "description": "Serotonin syndrome and seizure risk. Both increase serotonergic activity.",
        "severity": "MAJOR"
    },
    frozenset(["warfarin", "ketoconazole"]): {
        "drugs": "Warfarin + Ketoconazole",
        "description": "Increased anticoagulant effect and bleeding risk. Ketoconazole inhibits warfarin metabolism.",
        "severity": "MAJOR"
    },
    frozenset(["phenytoin", "tolbutamide"]): {
        "drugs": "Phenytoin + Tolbutamide (sulfonylurea)",
        "description": "Unpredictable glucose control. Phenytoin competes for protein binding.",
        "severity": "MODERATE"
    },
    frozenset(["amitriptyline", "fluoxetine"]): {
        "drugs": "Amitriptyline + Fluoxetine (SSRI)",
        "description": "Increased TCA levels and toxicity risk (dry mouth, arrhythmias, confusion).",
        "severity": "MODERATE"
    },
    frozenset(["furosemide", "gentamicin"]): {
        "drugs": "Furosemide + Gentamicin (aminoglycoside)",
        "description": "Ototoxicity and nephrotoxicity risk. Loop diuretics potentiate aminoglycoside toxicity.",
        "severity": "MAJOR"
    },
    frozenset(["diltiazem", "digoxin"]): {
        "drugs": "Diltiazem + Digoxin",
        "description": "Risk of digoxin toxicity and arrhythmias. Diltiazem reduces digoxin clearance.",
        "severity": "MAJOR"
    },
    frozenset(["lisinopril", "nsaid"]): {
        "drugs": "ACE Inhibitor (Lisinopril) + NSAIDs",
        "description": "Renal function deterioration and hyperkalemia. NSAIDs reduce ACEI efficacy.",
        "severity": "MODERATE"
    },
    frozenset(["methotrexate", "nsaid"]): {
        "drugs": "Methotrexate + NSAIDs",
        "description": "Severe methotrexate toxicity and renal damage. NSAIDs reduce clearance.",
        "severity": "MAJOR"
    },
    frozenset(["quinolone", "ciclosporin"]): {
        "drugs": "Quinolone Antibiotic + Ciclosporin",
        "description": "Increased nephrotoxicity. Both drugs damage renal tubules.",
        "severity": "MODERATE"
    },
    frozenset(["phenytoin", "methotrexate"]): {
        "drugs": "Phenytoin + Methotrexate",
        "description": "Increased toxicity of both drugs. Mutually increase free fractions.",
        "severity": "MODERATE"
    },
    frozenset(["warfarin", "fluconazole"]): {
        "drugs": "Warfarin + Fluconazole",
        "description": "Significantly increased anticoagulant effect. Fluconazole inhibits warfarin metabolism.",
        "severity": "MAJOR"
    },
    frozenset(["omeprazole", "clopidogrel"]): {
        "drugs": "Omeprazole + Clopidogrel",
        "description": "Reduced antiplatelet effect of clopidogrel. Omeprazole inhibits conversion to active form.",
        "severity": "MODERATE"
    },
    frozenset(["theophylline", "ciprofloxacin"]): {
        "drugs": "Theophylline + Ciprofloxacin",
        "description": "Theophylline toxicity. Ciprofloxacin inhibits theophylline metabolism.",
        "severity": "MODERATE"
    },
    frozenset(["vancomycin", "piperacillin-tazobactam"]): {
        "drugs": "Vancomycin + Piperacillin/Tazobactam",
        "description": "Increased incidence of acute kidney injury compared with vancomycin alone.",
        "severity": "MAJOR"
    },
    frozenset(["ciprofloxacin", "prednisolone"]): {
        "drugs": "Ciprofloxacin + Prednisolone",
        "description": "Increased risk of tendinitis and tendon rupture, including Achilles tendon injury. Use caution in older adults and stop promptly if tendon pain develops.",
        "severity": "MAJOR"
    },
    frozenset(["ciprofloxacin", "prednisone"]): {
        "drugs": "Ciprofloxacin + Prednisone",
        "description": "Increased risk of tendinitis and tendon rupture, including Achilles tendon injury. Use caution in older adults and stop promptly if tendon pain develops.",
        "severity": "MAJOR"
    },
}

# Contraindications by condition (drugs to avoid)
CONTRAINDICATIONS = {
    "dress syndrome": {
        "minocycline": "Known trigger of DRESS syndrome. Discontinuation is essential.",
        "other tetracyclines": "Cross-reactivity risk with tetracycline class.",
        "carbamazepine": "Strong DRESS syndrome inducer. Must avoid.",
        "allopurinol": "Common DRESS trigger. Discontinue and avoid re-challenge.",
        "lamotrigine": "Known serious skin reaction trigger including DRESS and SJS/TEN.",
        "omeprazole": "Reported DRESS trigger. Review risk-benefit carefully.",
        "phenytoin": "Known DRESS trigger. Contraindicated.",
        "nsaid": "Can worsen systemic inflammation in DRESS.",
    },
    "heart failure": {
        "nsaid": "NSAIDs reduce cardiac output and can precipitate acute HF exacerbation.",
        "negative inotropes": "Beta-blockers and calcium channel blockers must be carefully dosed.",
        "excess sodium": "Salt restriction and loop diuretics are standard care.",
    },
    "renal failure": {
        "ace inhibitor": "Risk of hyperkalemia and renal decline. Requires monitoring.",
        "nsaid": "NSAIDs worsen renal function and reduce GFR.",
        "aminoglycosides": "Nephrotoxic. Avoid or use with extreme caution.",
        "metformin": "Contraindicated if eGFR <30. Lactic acidosis risk.",
    },
    "hypertension": {
        "nsaid": "NSAIDs raise blood pressure and reduce antihypertensive efficacy.",
        "decongestants": "Sympathomimetics increase BP. Avoid.",
    },
    "asthma": {
        "beta blocker": "Non-selective beta-blockers can trigger asthma exacerbation.",
        "aspirin": "Aspirin-exacerbated respiratory disease (AERD) risk.",
        "ace inhibitor": "ACE inhibitors can cause persistent cough worsening asthma.",
    },
}

# Food-drug interactions
FOOD_DRUG_INTERACTIONS = {
    "warfarin": {
        "foods": ["kale", "spinach", "broccoli", "vitamin K", "leafy greens"],
        "description": "High vitamin K content reduces warfarin efficacy. Maintain consistent intake.",
        "severity": "MAJOR",
        "reasoning": "Vitamin K is a cofactor for warfarin antagonism. Inconsistent dietary K leads to INR fluctuations and bleeding risk."
    },
    "grapefruit": {
        "drugs": ["atorvastatin", "simvastatin", "amlodipine", "verapamil", "diltiazem"],
        "description": "Grapefruit inhibits CYP3A4, increasing drug levels and toxicity risk.",
        "severity": "MAJOR",
        "reasoning": "Grapefruit and grapefruit juice block hepatic metabolism, causing drug accumulation."
    },
    "alcohol": {
        "drugs": ["metformin", "opioids", "sedatives", "antidepressants", "tramadol"],
        "description": "Alcohol potentiates CNS depression and increases overdose risk.",
        "severity": "MAJOR",
        "reasoning": "Alcohol synergizes with CNS depressants. Combined with opioids, overdose risk is critical."
    },
    "dairy": {
        "drugs": ["tetracycline", "doxycycline", "minocycline", "ciprofloxacin"],
        "description": "Calcium in dairy chelates antibiotics, reducing absorption.",
        "severity": "MODERATE",
        "reasoning": "Chelation reduces serum levels below therapeutic concentrations."
    },
    "iron": {
        "drugs": ["ciprofloxacin", "tetracyclines", "bisphosphonates"],
        "description": "Iron supplements chelate these drugs, reducing bioavailability.",
        "severity": "MODERATE",
        "reasoning": "Iron binds to these drugs in GI tract, preventing absorption."
    },
}

OPENFDA_BASE = "https://api.fda.gov"
RXNORM_BASE  = "https://rxnav.nlm.nih.gov/REST"

def query_adverse_events(drug_name: str, limit: int = 3) -> list:
    try:
        r = requests.get(f"{OPENFDA_BASE}/drug/event.json",
            params={"search": f'patient.drug.medicinalproduct:"{drug_name}"', "limit": limit},
            timeout=8)
        if r.status_code == 200:
            events = []
            for res in r.json().get("results", []):
                events += [rx.get("reactionmeddrapt","") for rx in res.get("patient",{}).get("reaction",[])[:2]]
            return [e for e in events if e][:5]
    except Exception as exc:
        logger.warning("openFDA adverse event lookup failed for %s: %s", drug_name, exc)
    return []

def query_drug_label(drug_name: str) -> str:
    try:
        r = requests.get(f"{OPENFDA_BASE}/drug/label.json",
            params={"search": f'openfda.brand_name:"{drug_name}"+OR+openfda.generic_name:"{drug_name}"', "limit": 1},
            timeout=8)
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                label  = results[0]
                boxed  = label.get("boxed_warning", [""])[0][:200] if label.get("boxed_warning") else ""
                warns  = label.get("warnings", [""])[0][:300] if label.get("warnings") else ""
                return f"BOXED WARNING: {boxed}\n{warns}" if boxed else warns
    except Exception as exc:
        logger.warning("openFDA label lookup failed for %s: %s", drug_name, exc)
    return ""

def get_rxcui(drug_name: str):
    try:
        r = requests.get(f"{RXNORM_BASE}/rxcui.json",
            params={"name": drug_name, "search": 1}, timeout=6)
        if r.status_code == 200:
            ids = r.json().get("idGroup", {}).get("rxnormId", [])
            return ids[0] if ids else None
    except Exception as exc:
        logger.warning("RxNorm lookup failed for %s: %s", drug_name, exc)
    return None

def check_drug_interactions(drug_names: list) -> list:
    """Check pairwise drug interactions via known database + RxNorm API fallback."""
    if len(drug_names) < 2:
        return []

    # Normalize drug names to lowercase
    drugs_lower = [d.lower().strip() for d in drug_names]
    interactions = []
    seen = set()

    # Check against known interactions database
    for known_pair, interaction_data in KNOWN_INTERACTIONS.items():
        # Convert known_pair frozenset to list for easier checking
        pair_list = list(known_pair)

        # Check if any combination of our drugs matches this known pair
        for i, drug1 in enumerate(drugs_lower):
            for drug2 in drugs_lower[i+1:]:
                # Direct match: both drugs exactly in the known pair
                if {drug1, drug2} == set(pair_list):
                    interaction_key = tuple(sorted([drug1, drug2]))
                    if interaction_key not in seen:
                        interactions.append(interaction_data)
                        seen.add(interaction_key)
                # Substring match for common drug categories
                elif any(drug1 in pair or pair in drug1 for pair in pair_list) and \
                     any(drug2 in pair or pair in drug2 for pair in pair_list):
                    if drug1 != drug2:  # Don't match same drug
                        interaction_key = tuple(sorted([drug1, drug2]))
                        if interaction_key not in seen:
                            interactions.append(interaction_data)
                            seen.add(interaction_key)

    # If we found interactions via known database, return them
    if interactions:
        return interactions[:5]

    # Fallback: Try RxNorm API (will likely fail but worth attempting)
    try:
        cuis = {}
        for name in drugs_lower:
            cui = get_rxcui(name)
            if cui:
                cuis[name] = cui

        if len(cuis) >= 2:
            r = requests.get(f"{RXNORM_BASE}/interaction/list.json",
                params={"rxcuis": "+".join(cuis.values())}, timeout=6)
            if r.status_code == 200:
                data = r.json()
                for group in data.get("fullInteractionTypeGroup", []):
                    for itype in group.get("fullInteractionType", []):
                        names = [p.get("name","") for p in itype.get("minConcept", [])]
                        for pair in itype.get("interactionPair", []):
                            desc = pair.get("description", "")
                            sev  = pair.get("severity", "unknown")
                            if desc:
                                interactions.append({
                                    "drugs":       " + ".join(names),
                                    "description": desc[:250],
                                    "severity":    sev
                                })
    except Exception as exc:
        logger.warning("RxNorm interaction lookup failed: %s", exc)

    return interactions[:5]

def verify_drugs(drug_names: list) -> dict:
    """Returns per-drug findings plus interactions as a separate key."""
    findings = {}
    for drug in drug_names:
        findings[drug] = {
            "adverse_events": query_adverse_events(drug),
            "label_warnings": query_drug_label(drug)
        }
    # Store interactions separately — never mixed into drug entries
    findings["_interactions"] = check_drug_interactions(drug_names)
    return findings

def get_interactions(findings: dict) -> list:
    """Safe getter — always returns list."""
    return findings.get("_interactions", [])

def check_contraindications(conditions: list, drug_names: list) -> dict:
    """
    Check if any detected drugs are contraindicated for the patient's conditions.
    Returns dict with priority levels (CRITICAL, HIGH, MODERATE).
    """
    contraindications = {
        "critical": [],
        "high": [],
        "moderate": []
    }

    drugs_lower = [d.lower() for d in drug_names]
    conditions_lower = [c.lower() for c in conditions]

    for condition in conditions_lower:
        if condition in CONTRAINDICATIONS:
            for contra_drug, reason in CONTRAINDICATIONS[condition].items():
                contra_drug_lower = contra_drug.lower()
                for current_drug in drugs_lower:
                    # Check substring match (e.g., "nsaid" matches "ibuprofen")
                    if contra_drug_lower in current_drug or current_drug in contra_drug_lower:
                        entry = {
                            "condition": condition,
                            "drug": current_drug,
                            "reason": reason
                        }
                        # Prioritize based on severity keywords
                        if "contraindicated" in reason.lower() or "essential" in reason.lower():
                            contraindications["critical"].append(entry)
                        elif "must avoid" in reason.lower() or "trigger" in reason.lower():
                            contraindications["high"].append(entry)
                        else:
                            contraindications["moderate"].append(entry)

    return contraindications

def check_food_interactions(drug_names: list) -> list:
    """
    Check detected drugs against known food-drug interactions.
    Returns list of relevant food interactions with reasoning.
    """
    interactions = []
    drugs_lower = [d.lower() for d in drug_names]
    seen = set()

    for food, data in FOOD_DRUG_INTERACTIONS.items():
        if food == "grapefruit":
            # Special handling for grapefruit/drug combinations
            for drug in data.get("drugs", []):
                if any(drug.lower() in d or d in drug.lower() for d in drugs_lower):
                    key = tuple(sorted([food, drug]))
                    if key not in seen:
                        interactions.append({
                            "food_or_substance": food,
                            "drugs": drug,
                            "description": data["description"],
                            "severity": data["severity"],
                            "reasoning": data["reasoning"]
                        })
                        seen.add(key)
        elif food == "alcohol":
            # Check alcohol interactions
            for drug in data.get("drugs", []):
                if any(drug.lower() in d or d in drug.lower() for d in drugs_lower):
                    key = tuple(sorted([food, drug]))
                    if key not in seen:
                        interactions.append({
                            "food_or_substance": food,
                            "drugs": drug,
                            "description": data["description"],
                            "severity": data["severity"],
                            "reasoning": data["reasoning"]
                        })
                        seen.add(key)
        elif food == "dairy":
            for drug in data.get("drugs", []):
                if any(drug.lower() in d or d in drug.lower() for d in drugs_lower):
                    key = tuple(sorted([food, drug]))
                    if key not in seen:
                        interactions.append({
                            "food_or_substance": food,
                            "drugs": drug,
                            "description": data["description"],
                            "severity": data["severity"],
                            "reasoning": data["reasoning"]
                        })
                        seen.add(key)
        elif food == "iron":
            for drug in data.get("drugs", []):
                if any(drug.lower() in d or d in drug.lower() for d in drugs_lower):
                    key = tuple(sorted([food, drug]))
                    if key not in seen:
                        interactions.append({
                            "food_or_substance": food,
                            "drugs": drug,
                            "description": data["description"],
                            "severity": data["severity"],
                            "reasoning": data["reasoning"]
                        })
                        seen.add(key)
        elif food == "warfarin":
            if any("warfarin" in d.lower() for d in drugs_lower):
                key = (food, "warfarin")
                if key not in seen:
                    interactions.append({
                        "food_or_substance": ", ".join(data.get("foods", [])),
                        "drugs": "warfarin",
                        "description": data["description"],
                        "severity": data["severity"],
                        "reasoning": data["reasoning"]
                    })
                    seen.add(key)

    return interactions

def format_verification_summary(findings: dict) -> str:
    if not findings:
        return "No drug data retrieved."
    lines = []
    for drug, data in findings.items():
        if drug.startswith("_"):
            continue  # skip internal keys
        lines.append(f"=== {drug.upper()} ===")
        if data.get("label_warnings"):
            lines.append(f"Label warnings: {data['label_warnings'][:200]}")
        if data.get("adverse_events"):
            lines.append(f"Reported adverse events: {', '.join(data['adverse_events'])}")
        if not data.get("label_warnings") and not data.get("adverse_events"):
            lines.append("No significant FDA data found.")
    interactions = findings.get("_interactions", [])
    if interactions:
        lines.append("\n=== DRUG-DRUG INTERACTIONS (RxNorm) ===")
        for ix in interactions:
            lines.append(f"[{ix['severity'].upper()}] {ix['drugs']}: {ix['description']}")
    return "\n".join(lines)
