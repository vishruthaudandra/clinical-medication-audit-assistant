# Clinical Medication Audit Assistant

A Streamlit-based clinical decision support tool for reviewing patient notes, checking medication safety, retrieving grounded evidence, and generating auditable reports.

## What it does

The app takes either a sample case note or pasted clinical text and runs it through a multi-step audit pipeline:

1. Extracts a basic patient profile from the note
2. Retrieves protocol, guideline, FDA label, warning letter, and RxNorm evidence from a local vector store
3. Checks drug-drug interactions and condition-based contraindications
4. Runs a structured clinical reasoning and audit model
5. Scores confidence, completeness, and contradiction signals
6. Produces a clinician-facing report with a PDF export option
7. Supports a documented clinician override workflow
8. Includes a chat view for asking questions about the current audit

## Key features

- Multi-agent workflow: `Intake -> Librarian -> Verification -> Auditor`
- Retrieval-augmented grounding with a local Chroma database
- Symptom, drug, and condition extraction from free-text notes
- Drug interaction checks using openFDA and RxNorm, plus curated fallback rules
- Contraindication checks for common high-risk conditions
- Confidence scoring with a component breakdown and narrative explanation
- Temporal reasoning and similar-case retrieval
- Hallucination/grounding checks to reduce unsupported claims
- Clinician override logging with structured justification and audit hash
- PDF audit report export
- Chat interface for follow-up questions on the current case

## Repository structure

```text
app.py                     # Streamlit front-end and main workflow
fetch_cases.py             # Optional helper to fetch clinical case notes from PMC
evaluate_reasoning.py      # Offline reasoning/evaluation harness
requirements.txt           # Python dependencies
src/
  intake_agent.py          # Profile extraction from clinical notes
  librarian_agent.py       # Evidence loading, indexing, retrieval, case similarity
  verification_agent.py    # Drug interactions, contraindications, FDA/RxNorm lookups
  auditor_agent.py         # Audit synthesis, confidence scoring, LLM explanations
  clinical_reasoner.py     # Core clinical reasoning and rule set
  hallucination_detector.py # Grounding and faithfulness checks
  nudge_override_manager.py # Override logging and accountability
  eu_ai_act_compliance.py  # Compliance/disclaimer text generation
  evaluation_metrics.py    # Optional evaluation metrics tracker
data/
  clinical_notes/          # Sample clinical cases
  protocols/               # Protocol PDFs
  warning letters/         # FDA warning-letter HTML sources
  starter_sources/         # Seed guidelines, labels, and RxNorm lookups
  chroma_db/               # Generated vector database cache
```

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Set your Groq API key

The auditor uses Groq for LLM-based explanation generation.

```powershell
$env:GROQ_API_KEY="your_api_key_here"
```

You can also place it in a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

### 4. Run the app

```powershell
streamlit run app.py
```

## How to use it

1. Open the Streamlit app
2. Choose a sample case from `data/clinical_notes/` or paste a note manually
3. Click `RUN AUDIT`
4. Review the output tabs:
   - Summary verdict
   - Confidence breakdown
   - Clinical timeline
   - Similar cases
   - Ask MedAudit chat
5. Export the report as PDF if needed
6. If a clinician overrides the recommendation, complete the structured justification fields and log the override

## Data sources

The system can work with the bundled local sources in this repository:

- Clinical case notes in `data/clinical_notes/`
- Protocol PDFs in `data/protocols/`
- FDA warning letter HTML files in `data/warning letters/`
- Drug labels and reference files in `data/starter_sources/`

At runtime, the librarian builds or refreshes the Chroma database from these sources. The generated index lives in `data/chroma_db/`.
The first run may take a little longer while the local index is created.

## Optional utilities

### Fetch additional cases

`fetch_cases.py` can pull case-report style text from PubMed Central into `data/clinical_notes/`.

```powershell
python fetch_cases.py
```

### Evaluate reasoning

`evaluate_reasoning.py` runs a lightweight offline evaluation pass over the bundled cases.

```powershell
python evaluate_reasoning.py
```

## Environment notes

- The app reads `GROQ_API_KEY` for LLM-based audit narration.
- openFDA and RxNorm lookups require network access.
- The local vector store is cached in `data/chroma_db/` and is regenerated when the source files change.
- Override actions are intentionally verbose and auditable to support accountability.

## Important note

MedAudit is a clinical decision support prototype, not a replacement for clinician judgment. Final medical decisions should always be made by a qualified human reviewer.
