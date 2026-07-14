# src/intake_agent.py
import re

def extract_profile(note: str) -> dict:
    note_lower = note.lower()
    profile = {"age": None, "gender": None, "conditions": [], "drugs": []}

    age_match = re.search(r'(\d{1,3})[- ]?year[s]?[- ]?old', note_lower)
    if age_match:
        profile["age"] = int(age_match.group(1))

    if re.search(r'\b(female|woman|girl|she|her)\b', note_lower):
        profile["gender"] = "female"
    elif re.search(r'\b(male|man|boy|he|his)\b', note_lower):
        profile["gender"] = "male"

    conditions = [
        "diabetes", "hypertension", "asthma", "copd", "renal failure",
        "acute renal failure", "acute kidney injury", "liver disease", "liver failure",
        "heart failure", "sepsis", "pneumonia", "urinary tract infection", "uti",
        "epilepsy", "atrial fibrillation", "thyroid", "cancer", "anemia", "depression",
        "dress syndrome", "stevens-johnson syndrome", "sjs", "anaphylaxis",
        "hypersensitivity", "methemoglobinemia", "myocardial infarction",
        "trigeminal neuralgia", "gastritis", "schizophrenia", "bronchiectasis",
        "migraine", "acne", "polycystic ovarian disease", "pcod", "stroke", "cva",
    ]
    # Use word-boundary matching so short aliases like "uti" do not match
    # unrelated words such as "utilises".
    profile["conditions"] = [
        c for c in conditions
        if re.search(r'\b' + re.escape(c) + r'\b', note_lower)
    ]

    # Expanded drug list with common medications from FDA databases and clinical practice
    drugs = [
        # Analgesics & antipyretics
        "paracetamol", "acetaminophen", "ibuprofen", "aspirin", "naproxen",
        "allopurinol",
        # Anticoagulants & antiplatelets
        "warfarin", "heparin", "clopidogrel", "dabigatran", "rivaroxaban", "apixaban",
        # Diabetes
        "metformin", "glipizide", "gliclazide", "pioglitazone", "sitagliptin",
        # Insulins
        "insulin", "glargine", "lispro", "aspart",
        # Antibiotics
        "amoxicillin", "ciprofloxacin", "metronidazole", "vancomycin", "ceftriaxone", "cefepime",
        "azithromycin", "doxycycline", "minocycline", "tetracycline", "erythromycin",
        "roxithromycin", "cephalexin", "meropenem", "ertapenem", "colistin", "polymyxin",
        "polymyxin b", "colistimethate", "colistimethate sodium",
        "rifampin", "rifampicin",
        # Antivirals & antiretrovirals
        "acyclovir", "valacyclovir", "oseltamivir", "zanamivir",
        # Antiemetics & GI agents
        "omeprazole", "rabeprazole", "lansoprazole", "pantoprazole", "ranitidine",
        "famotidine", "ondansetron", "metoclopramide", "domperidone", "prochlorperazine",
        # Cardiovascular
        "atorvastatin", "lisinopril", "amlodipine", "furosemide", "digoxin",
        "metoprolol", "atenolol", "propranolol", "verapamil", "diltiazem",
        "ramipril", "enalapril", "losartan", "valsartan", "spironolactone",
        "hydralazine", "immediate release nifedipine",
        # Opioids & analgesics
        "morphine", "codeine", "tramadol", "fentanyl", "oxycodone", "hydromorphone", "nortriptyline",
        # Sedatives & anxiolytics
        "diazepam", "lorazepam", "alprazolam", "clonazepam", "midazolam",
        # Corticosteroids
        "prednisolone", "prednisone", "dexamethasone", "methylprednisolone",
        "hydrocortisone", "betamethasone", "triamcinolone", "hydrocortisone butyrate",
        # Antihistamines
        "cetirizine", "loratadine", "fexofenadine", "chlorpheniramine", "diphenhydramine",
        # Bronchodilators & respiratory
        "salbutamol", "albuterol", "formoterol", "salmeterol", "theophylline",
        "ipratropium", "tiotropium",
        # Antidepressants & anxiolytics
        "fluoxetine", "sertraline", "paroxetine", "citalopram", "escitalopram",
        "venlafaxine", "duloxetine", "amitriptyline", "nortriptyline",
        # Anticonvulsants
        "phenytoin", "carbamazepine", "valproic acid", "lamotrigine", "levetiracetam",
        # Antirheumatic & immunosuppressants
        "methotrexate", "sulfasalazine", "azathioprine", "cyclosporine", "tacrolimus",
        # Antihistamine
        "chlorpheniramine maleate", "chlorpheniramine",
        # Other common medications
        "levothyroxine", "iodine", "propylthiouracil", "methimazole",
        "estrogen", "norethindrone", "cyproterone", "ethinyl estradiol", "cyproterone acetate",
        "finasteride", "minoxidil", "sildenafil", "tadalafil", "quinidine",
        "simvastatin", "pravastatin", "rosuvastatin", "gemfibrozil",
        "chloroquine", "hydroxychloroquine", "mefloquine",
        "glutathione", "isoglycyrrhizinate", "mg isoglycyrrhizinate",
        "thiazide", "thiazide diuretics", "hydrochlorothiazide"
    ]
    profile["drugs"] = [d for d in drugs if re.search(r'\b' + re.escape(d) + r'\b', note_lower)]

    return profile


def format_profile_summary(profile: dict) -> str:
    parts = []
    if profile.get("age"):   parts.append(f"Age: {profile['age']}")
    if profile.get("gender"): parts.append(f"Gender: {profile['gender'].capitalize()}")
    if profile.get("conditions"): parts.append(f"Conditions: {', '.join(profile['conditions'])}")
    if profile.get("drugs"):  parts.append(f"Drugs: {', '.join(profile['drugs'])}")
    return "<br>".join(parts) if parts else "Profile could not be extracted"
