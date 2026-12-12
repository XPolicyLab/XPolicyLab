"""Summarize the failed rollouts available for one task, policy, and scene."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class FailureDiagnosis:
    annotation: dict
    sampled_frames: list[dict]
    source_sha256: str
    timing: dict | None


def failure_distribution(diagnoses: list[FailureDiagnosis], annotation_errors: int = 0) -> dict:
    buckets = defaultdict(list)
    for diagnosis in diagnoses:
        if diagnosis.timing is not None:
            annotation = diagnosis.annotation
            buckets[annotation["phase"], annotation["mode"]].append(diagnosis)

    conditions = []
    for (phase, mode), rows in sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0])):
        causes = Counter(row.annotation["observed_cause"][:180] for row in rows)
        conditions.append({
            "phase": phase, "mode": mode, "count": len(rows),
            "median_failure_progress": round(median(row.timing["failure_progress"] for row in rows), 4),
            "observed_cause": causes.most_common(1)[0][0],
        })

    localized = sum(row["count"] for row in conditions)
    return {
        "total_failed": len(diagnoses) + annotation_errors, "localized": localized,
        "uncertain": len(diagnoses) - localized, "annotation_errors": annotation_errors,
        "conditions": conditions,
    }
