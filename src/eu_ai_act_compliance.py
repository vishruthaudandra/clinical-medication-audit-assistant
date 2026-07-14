# src/eu_ai_act_compliance.py
# EU AI Act transparency and accountability sections

from datetime import datetime
from typing import Dict, List

class EUAIActCompliance:
    """
    Generate compliance sections for EU AI Act requirements:
    - Transparency on AI system design
    - Accountability and human oversight
    - Data handling and retention
    - Risk mitigation measures
    """

    @staticmethod
    def generate_transparency_section() -> str:
        """EU AI Act: Transparency about the AI system."""
        return f"""
TRANSPARENCY AND SYSTEM DESIGN
{'='*60}

System Name: MedAudit
Version: 1.0 (Phase 1 + 2)
Purpose: Clinical protocol compliance auditing and drug safety verification
Classification: High-risk AI system (pursuant to EU AI Act Article 6)

ARCHITECTURE:
• Multi-Agent Retrieval-Augmented Generation (RAG) system
• 4 specialized agents: Intake → Librarian → Verification → Auditor
• Dual-run architecture for confidence scoring and hallucination detection

DECISION LOGIC:
• Protocol-based matching (Chroma vector DB, semantic similarity)
• Drug interaction checking (openFDA API + RxNorm + curated database)
• Confidence scoring: 5-component model (protocol match, drug risk, data completeness, contradiction, second opinion)
• Grounded faithfulness verification: LLM outputs validated against clinical data

INPUT DATA SOURCES:
• Clinical notes (patient narrative)
• Clinical protocol / guideline sources
• FDA warning letters and other regulatory background
• Drug interaction databases (openFDA, RxNorm, curated interactions db)
• Patient profile extraction (age, gender, conditions, medications)

OUTPUT INTERPRETATION:
• Verdict: "Yes" (violation), "No" (compliant), "Possible" (risk detected)
• Severity: High / Medium / Low / None
• Confidence: Integer 0-100% (represents system certainty, NOT clinical certainty)

⚠️ NOT a clinical diagnosis tool. Decision support only.
    Clinician judgment ALWAYS supersedes algorithmic output.
    System output requires human review for high-impact decisions.
"""

    @staticmethod
    def generate_accountability_section(audit_result: Dict, user_name: str = "Unknown") -> str:
        """EU AI Act: Accountability chain."""

        confidence_score = audit_result.get("confidence", 0)
        hallucination_data = audit_result.get("hallucination_detection", {})
        grounding_score = hallucination_data.get("grounding_score", 0)
        hallucination_risk = hallucination_data.get("hallucination_risk", "UNKNOWN")

        return f"""
ACCOUNTABILITY AND HUMAN OVERSIGHT
{'='*60}

DECISION CHAIN:
1. System generates verdict and confidence score
2. Grounding check validates output against source data
   → Grounding Score: {grounding_score}%
   → Hallucination Risk: {hallucination_risk}
3. Human clinician reviews system output and reasoning
4. Clinician makes final clinical decision
5. If clinician overrides: detailed justification logged

CLINICIAN RESPONSIBILITY:
• User: {user_name} (responsible for final clinical decision)
• Authority: Licensed clinician with appropriate clinical expertise
• Accountability: Clinician bears final responsibility for patient care

CONFIDENCE SCORING EXPLANATION:
• Reported confidence {confidence_score}% reflects algorithmic certainty,
  NOT clinical certainty or probability of actual violation
• Based on: protocol matching, drug risk signals, data completeness,
  contradictory evidence, second-opinion agreement
• High confidence scores CAN reflect hallucination (rare but possible)
• Low scores MAY still reflect true clinical issues with limited evidence

AUDIT TRAIL:
• All system inputs logged
• All system outputs logged
• Clinician override reasons logged (if applicable)
• Timestamps recorded for all decisions
• No system outputs deleted without audit trail backup

ESCALATION PROCEDURES:
• High-risk findings (Severity: High, Confidence ≥80%):
  Recommend immediate escalation to senior clinician review
• Conflicting verdicts between runs: Flag for manual review
- Grounding risk HIGH: Reduced confidence in output
"""

    @staticmethod
    def generate_data_handling_section() -> str:
        """EU AI Act: Data handling and retention."""
        return f"""
DATA HANDLING AND RETENTION
{'='*60}

DATA INPUTS COLLECTED:
• Clinical note text (may contain PII/PHI)
• Patient demographics (age, gender)
• Patient conditions and medications
• Laboratory values and measurements

DATA ACCESS AND STORAGE:
• Clinical notes: Processed in memory, NOT permanently stored by system
• Audit results: Stored locally in audit trail
• Metrics data: Anonymous aggregated only (no case identifiers)
• User information: Clinician ID for accountability chain

DATA RETENTION POLICY:
• Audit trails: Retained for 7 years (per medical record requirements)
• Cached vectors: Cleared after session
• Temporary files: Automatically deleted after processing
• Metrics data: Indefinite (contains no PII)

PHI/PII PROTECTION:
• No transmission of clinical data to external services
  (except FDA APIs for drug data - which receive drug names only, no patient data)
• No third-party data sharing without explicit consent
• Encryption recommended for local storage
• Network transmission: HTTPS recommended for deployment

GDPR COMPLIANCE:
• Data subject can request deletion of associated audit trails
• Pseudonymization: Replace clinician names with IDs in shared reports
• Data minimization: Only collects fields necessary for audit
• Purpose limitation: Data used only for clinical auditing

REGULATORY COMPLIANCE:
• HIPAA: Compliant when deployed in HIPAA-covered environments
• EU GDPR: Requires Data Processing Agreement if on shared servers
• FDA 21 CFR Part 11: Audit trail meets electronic records requirements
"""

    @staticmethod
    def generate_risk_mitigation_section(audit_result: Dict) -> str:
        """EU AI Act: Risk mitigation and safeguards."""

        confidence = audit_result.get("confidence", 0)
        hallucination_risk = audit_result.get("hallucination_detection", {}).get("hallucination_risk", "UNKNOWN")
        missing_info = audit_result.get("missing_info", [])

        risks = []
        if confidence < 50:
            risks.append("Low confidence: System uncertain. Prioritize manual review.")
        if hallucination_risk == "HIGH":
            risks.append("High hallucination risk: Output may contain unsupported claims.")
        if len(missing_info) > 3:
            risks.append(f"Incomplete data ({len(missing_info)} fields missing): Audit reliability reduced.")
        if confidence >= 80 and len(missing_info) > 0:
            risks.append("High confidence + missing data: Apparent contradiction. Review carefully.")

        if not risks:
            risks.append("No major risk factors detected.")

        return f"""
RISK MITIGATION AND SAFEGUARDS
{'='*60}

IDENTIFIED RISKS FOR THIS AUDIT:
{chr(10).join(f"• {risk}" for risk in risks)}

SYSTEM SAFEGUARDS:
1. Dual runs + second opinion agreement (reduces hallucination risk)
  2. Grounding check (validates output against source data)
3. Confidence scoring with component breakdown (transparency)
4. Missing information flagging (data quality indicator)
5. Mandatory clinician override documentation (accountability)
6. Contradictory evidence detection (shows nuance)
7. Similar case retrieval (contextual validation)

RECOMMENDED USER ACTIONS:
• Always review "Sources Used" — verify protocols were actually consulted
• Check the "Grounding Check" score — low scores mean higher uncertainty
• Read "Confidence Components" — understand what drove the verdict
• Note any flagged grounding issues before making a clinical decision
• For overrides: Document your clinical reasoning (required for audit trail)

FAILURE MODES TO WATCH FOR:
• System hallucinating drug names that weren't mentioned
• Protocols retrieved but not actually violated
• Confidence score inflated due to data completeness penalties
• Edge cases not covered in protocol database

HUMAN OVERRIDE REQUIREMENTS:
• Mandatory when: Confidence <30% OR Hallucination Risk = HIGH
• Recommended when: Missing info > 3 fields OR Second opinion disagrees
• Encouraged always: Final clinical judgment supersedes system output
"""

    @staticmethod
    def generate_compliance_disclaimer() -> str:
        """General disclaimer acknowledging regulatory status."""
        return f"""
REGULATORY DISCLAIMERS
{'='*60}

CLASSIFICATION:
• EU AI Act: High-risk AI system (clinical decision support)
• FDA Software as a Medical Device (SaMD): Potentially Class II
  (Depends on deployment context and intended use marketing)

USE STATEMENT:
MedAudit is intended as a CLINICAL DECISION SUPPORT TOOL ONLY.
It is NOT a diagnostic tool, NOT a replacement for clinician judgment,
and NOT FDA-cleared or approved.

LIMITATIONS:
• Cannot detect all protocol violations (coverage depends on loaded protocols)
• May miss drug interactions not in databases
• Cannot interpret narrative text as comprehensively as human clinician
• Confidence scores are algorithmic, not clinical probabilities
• Performance not validated on all patient populations

LIABILITY:
• Clinician bears responsibility for final clinical decisions
• System developers and deployers not liable for patient outcomes
  resulting from clinician use of system output
• Deployment organization responsible for staff training and oversight

CONSENT AND DOCUMENTATION:
• Clinician acknowledges understanding of system limitations
• System operation logged for regulatory inspection/audit
• Audit trails maintained per institutional policy

DATE: {datetime.now().strftime('%Y-%m-%d')}
VERSION: MedAudit v1.0 Phase 2
"""

    @staticmethod
    def generate_full_compliance_report(audit_result: Dict, user_name: str = "Unknown") -> str:
        """Generate complete compliance document for export."""
        sections = [
            EUAIActCompliance.generate_transparency_section(),
            EUAIActCompliance.generate_accountability_section(audit_result, user_name),
            EUAIActCompliance.generate_data_handling_section(),
            EUAIActCompliance.generate_risk_mitigation_section(audit_result),
            EUAIActCompliance.generate_compliance_disclaimer(),
        ]
        return "\n\n".join(sections)
