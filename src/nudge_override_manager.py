# src/nudge_override_manager.py
# Enhanced override system with forced justification + XAI persuasion

from datetime import datetime
from typing import Dict, List, Tuple

class NudgeOverrideManager:
    """
    Manages clinical overrides with:
    - Forced structured justification (not just free text)
    - XAI-based persuasion (evidence against override shown)
    - Audit trail with signatures and timestamps
    """

    def __init__(self):
        self.overrides_log = []

    def generate_persuasion_prompt(self, audit_result: Dict, patient_profile: Dict) -> str:
        """
        Generate persuasive XAI message explaining why the violation was flagged.
        This is shown BEFORE user can override, designed to make them think twice.
        """
        violation = audit_result.get("violation", "Unknown")
        confidence = audit_result.get("confidence", 0)
        drugs_at_risk = ", ".join(audit_result.get("drugs_at_risk", [])) or "Unknown drugs"
        explanation = audit_result.get("explanation", "")
        severity = audit_result.get("severity", "Unknown")
        fda_precedent = audit_result.get("fda_precedent", "None")
        evidence_for = audit_result.get("evidence_for", [])

        message = [
            "Why MedAudit Flagged This Case",
            f"Violation: {violation.upper()} | Severity: {severity.upper()} | Confidence: {confidence}%",
            f"Clinical concern: {explanation}",
            f"Drugs involved: {drugs_at_risk}",
            "Key evidence supporting this flag:",
        ]

        for i, evidence in enumerate(evidence_for[:3], 1):
            message.append(f"{i}. {evidence}")

        if fda_precedent.lower() != "none":
            message.append(f"FDA precedent: {fda_precedent}")

        if confidence >= 70:
            message.append(
                f"High confidence alert: the system is {confidence}% confident in this violation."
            )
            message.append(
                "Overriding a high-confidence flag should only be done with strong clinical justification."
            )
        elif confidence >= 50:
            message.append(f"Moderate confidence: the system is {confidence}% confident.")
            message.append("Ensure your override addresses the specific evidence points above.")

        patient_factors = []
        if patient_profile.get("age") and patient_profile["age"] < 18:
            patient_factors.append("Pediatric patient - dosing and interactions are critical")
        if patient_profile.get("conditions"):
            patient_factors.append(f"Comorbidities: {', '.join(patient_profile['conditions'])} - may complicate treatment")
        if patient_profile.get("age") and patient_profile["age"] > 75:
            patient_factors.append("Elderly patient - increased sensitivity to drug interactions")

        if patient_factors:
            message.append("Patient risk factors:")
            for factor in patient_factors:
                message.append(f"- {factor}")

        message.append("If you choose to override, you MUST provide detailed clinical justification below.")

        return "\n".join(message)

    @staticmethod
    def build_structured_justification_form() -> Dict[str, str]:
        """
        Return structured fields required for override justification.
        Not just free text - clinically meaningful categories.
        """
        return {
            "alternative_diagnosis": "What is your alternative clinical diagnosis or reasoning?",
            "risk_mitigation": "How will you mitigate the identified risks?",
            "monitoring_plan": "What monitoring/follow-up plan will you implement?",
            "clinical_judgment": "Why does your clinical judgment override the algorithmic finding?",
            "patient_context": "Any additional patient context not in the note?",
            "clinician_name": "Your name/ID (for accountability)",
        }

    def validate_justification(self, justification: Dict[str, str]) -> Tuple[bool, List[str]]:
        """
        Validate that justification is meaningful, not just placeholder text.
        Returns (is_valid, list_of_issues)
        """
        issues = []
        min_length = 50  # Minimum characters per field

        for field, value in justification.items():
            value = "" if value is None else str(value)
            if field == "clinician_name":
                if not value or len(value.strip()) < 2:
                    issues.append("Clinician name/ID is required for audit trail")
            elif not value or len(value.strip()) < min_length:
                issues.append(f"'{field}' must be at least {min_length} characters (currently: {len(value.strip())})")

        return len(issues) == 0, issues

    def record_override(self, case_name: str, audit_result: Dict, justification: Dict,
                       clinician_id: str = "Unknown") -> Dict:
        """
        Record override with full audit trail.
        """
        override_entry = {
            "timestamp": datetime.now().isoformat(),
            "case": case_name,
            "predicted_violation": audit_result.get("violation"),
            "predicted_confidence": audit_result.get("confidence"),
            "predicted_severity": audit_result.get("severity"),
            "clinician_id": clinician_id,
            "justification_fields": {k: ("" if v is None else str(v))[:200] for k, v in justification.items()},
            "override_reason": ("" if justification.get("clinical_judgment") is None else str(justification.get("clinical_judgment"))),
            "audit_trail_hash": self._generate_hash(audit_result, justification)
        }

        self.overrides_log.append(override_entry)
        return override_entry

    def _generate_hash(self, audit_result: Dict, justification: Dict) -> str:
        """
        Generate hash of audit + override for tamper detection.
        """
        import hashlib
        content = f"{audit_result.get('violation')}{audit_result.get('confidence')}" \
                  f"{justification.get('clinical_judgment', '')}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def export_overrides_audit_trail(self, filepath: str = "overrides_audit_trail.json"):
        """
        Export all overrides as structured audit log.
        """
        import json
        data = {
            "overrides_count": len(self.overrides_log),
            "exported_at": datetime.now().isoformat(),
            "overrides": self.overrides_log
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def get_override_statistics(self) -> Dict:
        """
        Return aggregate statistics on overrides.
        """
        if not self.overrides_log:
            return {"total_overrides": 0, "message": "No overrides yet"}

        total = len(self.overrides_log)
        violations_overridden = sum(1 for o in self.overrides_log if "yes" in str(o.get("predicted_violation", "")).lower())
        high_confidence_overridden = sum(1 for o in self.overrides_log if (o.get("predicted_confidence") or 0) >= 70)

        return {
            "total_overrides": total,
            "violations_overridden": violations_overridden,
            "high_confidence_overridden": high_confidence_overridden,
            "high_confidence_override_rate": round(high_confidence_overridden / total, 2) if total > 0 else 0,
            "average_confidence_overridden": round(sum((o.get("predicted_confidence") or 0) for o in self.overrides_log) / total, 1) if total > 0 else 0
        }

# Global override manager
override_manager = NudgeOverrideManager()
