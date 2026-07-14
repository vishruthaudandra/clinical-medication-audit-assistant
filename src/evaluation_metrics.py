# src/evaluation_metrics.py
# Precision, Recall, F1, Calibration metrics for audit system

import json
from typing import Dict, List
from datetime import datetime

class AuditMetricsTracker:
    """Track audit performance metrics across multiple cases."""

    def __init__(self):
        self.audits = []
        self.predictions = {"true_positive": 0, "true_negative": 0, "false_positive": 0, "false_negative": 0}

    def record_audit(self, case_name: str, predicted_violation: str, confidence: int,
                    actual_violation: str = None, notes: str = ""):
        """
        Record an audit result for later evaluation.

        Args:
            case_name: Name of test case
            predicted_violation: Model's prediction (Yes/No/Possible)
            confidence: Confidence score (0-100)
            actual_violation: Ground truth (Yes/No/Possible) - for evaluation mode
            notes: Any additional notes
        """
        self.audits.append({
            "timestamp": datetime.now().isoformat(),
            "case": case_name,
            "predicted": predicted_violation,
            "confidence": confidence,
            "actual": actual_violation,
            "notes": notes
        })
        if actual_violation:
            self.update_prediction_stats(predicted_violation, actual_violation, confidence)

    def update_prediction_stats(self, predicted: str, actual: str, confidence: int):
        """Update confusion matrix based on prediction vs actual."""
        # Simplify: treat "Yes" and "Possible" as "violation detected"
        pred_positive = "yes" in predicted.lower() or "possible" in predicted.lower()
        actual_positive = "yes" in actual.lower() or "possible" in actual.lower()

        if pred_positive and actual_positive:
            self.predictions["true_positive"] += 1
        elif pred_positive and not actual_positive:
            self.predictions["false_positive"] += 1
        elif not pred_positive and actual_positive:
            self.predictions["false_negative"] += 1
        else:
            self.predictions["true_negative"] += 1

    def calculate_precision(self) -> float:
        """TP / (TP + FP) — How many predicted violations were actually violations?"""
        tp = self.predictions["true_positive"]
        fp = self.predictions["false_positive"]

        if tp + fp == 0:
            return 0.0
        return tp / (tp + fp)

    def calculate_recall(self) -> float:
        """TP / (TP + FN) — What % of actual violations did we catch?"""
        tp = self.predictions["true_positive"]
        fn = self.predictions["false_negative"]

        if tp + fn == 0:
            return 0.0
        return tp / (tp + fn)

    def calculate_f1(self) -> float:
        """Harmonic mean of precision and recall."""
        precision = self.calculate_precision()
        recall = self.calculate_recall()

        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    def calculate_specificity(self) -> float:
        """TN / (TN + FP) — What % of actual negatives did we correctly identify?"""
        tn = self.predictions["true_negative"]
        fp = self.predictions["false_positive"]

        if tn + fp == 0:
            return 0.0
        return tn / (tn + fp)

    def calculate_calibration_curve(self) -> Dict:
        """Analyze how well confidence scores match actual correctness."""
        # Group audits by confidence buckets
        buckets = {
            "0-20": {"correct": 0, "total": 0},
            "20-40": {"correct": 0, "total": 0},
            "40-60": {"correct": 0, "total": 0},
            "60-80": {"correct": 0, "total": 0},
            "80-100": {"correct": 0, "total": 0},
        }

        for audit in self.audits:
            if audit["actual"] is None:
                continue  # Skip if no ground truth

            confidence = audit["confidence"]
            predicted_positive = "yes" in audit["predicted"].lower() or "possible" in audit["predicted"].lower()
            actual_positive = "yes" in audit["actual"].lower() or "possible" in audit["actual"].lower()

            is_correct = predicted_positive == actual_positive

            # Assign to bucket
            if confidence < 20:
                bucket = "0-20"
            elif confidence < 40:
                bucket = "20-40"
            elif confidence < 60:
                bucket = "40-60"
            elif confidence < 80:
                bucket = "60-80"
            else:
                bucket = "80-100"

            buckets[bucket]["total"] += 1
            if is_correct:
                buckets[bucket]["correct"] += 1

        # Calculate accuracy per bucket
        calibration = {}
        for bucket, data in buckets.items():
            if data["total"] > 0:
                accuracy = data["correct"] / data["total"]
                calibration[bucket] = {
                    "accuracy": round(accuracy, 3),
                    "n": data["total"],
                    "correct": data["correct"]
                }

        return calibration

    def get_metrics_summary(self) -> Dict:
        """Return all metrics in one summary."""
        tp = self.predictions["true_positive"]
        tn = self.predictions["true_negative"]
        fp = self.predictions["false_positive"]
        fn = self.predictions["false_negative"]

        total = tp + tn + fp + fn

        return {
            "total_audits": total,
            "confusion_matrix": {
                "true_positive": tp,
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn
            },
            "precision": round(self.calculate_precision(), 3),
            "recall": round(self.calculate_recall(), 3),
            "f1_score": round(self.calculate_f1(), 3),
            "specificity": round(self.calculate_specificity(), 3),
            "accuracy": round((tp + tn) / total if total > 0 else 0, 3),
            "calibration": self.calculate_calibration_curve()
        }

    def export_metrics_json(self, filepath: str):
        """Export all audits and metrics to JSON file."""
        data = {
            "audits": self.audits,
            "summary_metrics": self.get_metrics_summary(),
            "exported_at": datetime.now().isoformat()
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load_from_json(self, filepath: str):
        """Load audits from JSON file."""
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                self.audits = data.get("audits", [])
                self.predictions = {"true_positive": 0, "true_negative": 0, "false_positive": 0, "false_negative": 0}
                # Rebuild prediction stats from loaded audits
                for audit in self.audits:
                    if audit.get("actual"):
                        self.update_prediction_stats(audit["predicted"], audit["actual"], audit["confidence"])
        except FileNotFoundError:
            print(f"Metrics file not found: {filepath}")

# Global metrics tracker instance
metrics_tracker = AuditMetricsTracker()
