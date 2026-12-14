"""Strict fixed-sample comparison of finished native-grade batch evidence.

No episode is launched, inferred successful, or dropped to improve a denominator.
Passing is an observed non-regression on this exact sample, not a population SR.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def _read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object: {path}")
    return value


def _path(value, parent):
    path = Path(value)
    return (path if path.is_absolute() else parent / path).resolve()


def _canonical(spec, model):
    if not isinstance(spec, dict) or not isinstance(model, dict):
        raise ValueError("Episode specification and model must be JSON objects")
    if not isinstance(spec.get("harness", {}), dict):
        raise ValueError("Episode harness profile must be an object")
    value = copy.deepcopy(spec)
    for key in ("episode_id", "implementation", "output", "output_dir", "out"):
        value.pop(key, None)
    if isinstance(value.get("harness"), dict):
        value["harness"].pop("implementation", None)
    return json.dumps({"episode_spec": value, "model": model}, sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _timeout(entry, result):
    if result.get("reason") in {"time_limit", "model_timeout", "actor_wall_time_limit"}:
        return True
    text = json.dumps({"entry": {key: entry.get(key) for key in ("error", "interruption_reason")},
                       "reason": result.get("reason"), "error": result.get("error")}, default=str).lower()
    return "timeout" in text or "deadline" in text or "time_limit" in text


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _case(entry, batch, batch_path):
    errors = []
    result, run, record, grade, header, key, spec = {}, {}, {}, {}, None, None, None
    output = _path(entry["output"], batch_path.parent)
    started = entry.get("completed") is True and entry.get("phase") == "completed"
    if not started:
        errors.append("episode_not_completed")
    if entry.get("invalid") is not False:
        errors.append("episode_report_invalid_or_unverified")
    if entry.get("returncode") != 0:
        errors.append("episode_process_failed")
    if entry.get("source_unchanged") is not True:
        errors.append("episode_source_not_verified_unchanged")
    try:
        run = _read(output / "run.json")
        result = _read(output / "result.json")
        if not isinstance(run.get("episode_spec"), dict) or not isinstance(run.get("model"), dict):
            raise ValueError("run.json lacks episode spec or model")
        spec = run["episode_spec"]
        key = _canonical(run["episode_spec"], run["model"])
        if run.get("script") is not None:
            errors.append("authored_script_is_not_a_model_policy_sample")
        if run["model"] != batch.get("model_config"):
            errors.append("episode_model_differs_from_batch_model")
        if result.get("valid") is not True or result.get("cleanup_errors") != []:
            errors.append("episode_infrastructure_or_cleanup_invalid")
        if entry.get("result") != result:
            errors.append("batch_embedded_result_differs_from_episode_result")
        reference = result.get("private_outcome_ref")
        if not isinstance(reference, str) or not reference:
            raise ValueError("Missing private native grade")
        grade_path = _path(reference, output)
        grade_path.relative_to(output)
        grade = _read(grade_path)
        if type(grade.get("success")) is not bool:
            errors.append("native_grade_has_no_boolean_success")
        if entry.get("task_evaluated") is not True or entry.get("task_succeeded") is not grade.get("success"):
            errors.append("batch_grade_flags_disagree_with_native_grade")
        record_path = _path(result["upstream_result_ref"], output)
        record_path.relative_to(output)
        record = _read(record_path)
        sam = bool(run["episode_spec"].get("harness", {}).get("local_seg"))
        if record.get("card", {}).get("segmentation_available") is not sam:
            errors.append("actual_segmentation_capability_does_not_match_profile")
        requests = sorted((record_path.parent / "model").glob("attempt-*/request.raw.json"))
        if not requests:
            errors.append("missing_actual_model_request")
        else:
            actual = _read(requests[0])
            header = {key: value for key, value in actual.items() if key not in {"messages", "tools"}}
            if header.get("model") != run["model"].get("model"):
                errors.append("actual_request_model_does_not_match_profile")
        implementation = run["episode_spec"].get("harness", {}).get("implementation", "riemann_rua")
        if implementation == "riemann_rua_baseline":
            baseline = _read(record_path.parent / "baseline-protocol.json")
            if (baseline.get("upstream_loop") is not True or baseline.get("deadline_budgets") != 1
                    or baseline.get("upstream_kernel") is not True
                    or baseline.get("original_task_recipes") is not True
                    or not isinstance(baseline.get("upstream_commit"), str) or not baseline.get("upstream_commit")
                    or baseline.get("gateway_lost_time_credit") is not False
                    or baseline.get("new_memory_prompt") is not False
                    or baseline.get("new_checkpoint_prompt") is not False):
                errors.append("baseline_boundary_protocol_is_not_declared")
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(f"missing_or_invalid_evidence:{type(error).__name__}:{error}")
        if not isinstance(spec, dict) or not isinstance(spec.get("harness", {}), dict):
            spec = None
        # Keep a pending case in the fixed sample. Its declared config can only
        # be used for matching when its archived batch hash still verifies.
        if key is None and entry.get("config"):
            try:
                config_path = _path(entry["config"], batch_path.parent)
                raw = config_path.read_bytes()
                if hashlib.sha256(raw).hexdigest() == entry.get("config_sha256"):
                    declared = json.loads(raw)
                    pending_key = _canonical(declared, batch["model_config"])
                    spec, key = declared, pending_key
            except (OSError, ValueError, KeyError, TypeError):
                pass
    timeout = _timeout(entry, result)
    if timeout:
        errors.append("episode_timeout")
    seconds, open_s = _number(record.get("seconds")), _number(record.get("open_s"))
    actor_seconds = max(0., seconds - open_s) if seconds is not None and open_s is not None else None
    return {"index": entry.get("index"), "output": str(output), "key": key,
            "implementation": spec.get("harness", {}).get("implementation", "riemann_rua") if isinstance(spec, dict) else None,
            "spec": spec, "model_request_parameters": header,
            "eligible": not errors, "errors": errors, "timeout": timeout,
            "unstarted_or_incomplete": not started,
            "native_success": grade.get("success") if type(grade.get("success")) is bool else None,
            "cost": {"policy_steps": _number(record.get("step")), "total_seconds": seconds,
                     "actor_seconds": actor_seconds, "tokens": record.get("tokens")}}


def _batch(path):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "batch-result.json"
    report = _read(path)
    entries = report.get("episodes")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Batch has no declared fixed episode sample")
    if any(not isinstance(entry, dict) or not isinstance(entry.get("output"), str)
           or not entry["output"] for entry in entries):
        raise ValueError("Every requested episode needs an output artifact directory")
    errors = []
    requested = report.get("requested_episode_count")
    if type(requested) is not int or requested <= 0 or requested != len(entries):
        errors.append("requested_sample_count_is_missing_or_inconsistent")
    indices = [entry.get("index") for entry in entries]
    if any(type(index) is not int for index in indices) or set(indices) != set(range(len(entries))):
        errors.append("episode_indices_are_not_a_complete_requested_manifest")
    if report.get("source_sha256_start") != report.get("source_sha256_end") or not report.get("source_sha256_start"):
        errors.append("batch_source_not_verified_unchanged")
    if report.get("remaining_owned") != {}:
        errors.append("batch_cleanup_not_verified")
    if report.get("deadline_reached"):
        errors.append("batch_deadline_reached")
    if report.get("error"):
        errors.append("batch_execution_error")
    if report.get("invalid_episodes"):
        errors.append("batch_declares_invalid_episodes")
    cases = [_case(entry, report, path) for entry in entries]
    keys = [(case["implementation"], case["key"]) for case in cases if case["key"] is not None]
    if len(keys) != len(set(keys)):
        errors.append("duplicate_episode_conditions_cannot_be_paired_unambiguously")
    return path, report, cases, errors


def _sam_identity(path):
    report = _read(path)
    if report.get("passed") is not True or report.get("owned_after_cleanup") != {}:
        raise ValueError("SAM service/probe or owned cleanup is not verified")
    identity = {key: report.get(key) for key in
                ("checkpoint_sha256", "seg_source_commit", "seg_builder_sha256")}
    if any(not isinstance(value, str) or not value for value in identity.values()):
        raise ValueError("SAM report lacks checkpoint/source fingerprints")
    return identity


def _summary(cases, errors):
    eligible = bool(cases) and not errors and all(case["eligible"] for case in cases)
    count = sum(case["native_success"] is True for case in cases)
    def total(key):
        values = [case["cost"][key] for case in cases]
        return sum(values) if all(value is not None for value in values) else None
    return {"requested_count": len(cases), "eligible_count": sum(case["eligible"] for case in cases),
            "native_success_count": count,
            "fixed_sample_success_rate": count / len(cases) if eligible else None,
            "infra_or_evidence_invalid_count": sum(any(reason != "episode_timeout" for reason in case["errors"]) for case in cases),
            "timeout_count": sum(case["timeout"] for case in cases),
            "unstarted_or_incomplete_count": sum(case["unstarted_or_incomplete"] for case in cases),
            "policy_steps_sum": total("policy_steps"), "actor_seconds_sum": total("actor_seconds"),
            "total_episode_seconds_sum": total("total_seconds"), "validation_errors": errors}


def compare_reports(baseline_path, candidate_path, *, baseline_sam_report=None, candidate_sam_report=None):
    """Return a comparison with a false gate for any incomplete or mismatched sample."""
    bp, baseline, old, old_errors = _batch(baseline_path)
    cp, candidate, new, new_errors = _batch(candidate_path)
    errors = []
    total_requested = len(old) + len(new)
    unassigned = 0
    if bp == cp:
        # Every requested config was admitted above, including pending ones.
        # Partition by declared implementation, never by successful completion.
        all_cases = old
        unknown = [case["index"] for case in all_cases
                   if case["implementation"] not in {"riemann_rua_baseline", "riemann_rua"}]
        if unknown:
            errors.append("mixed_batch_has_unassigned_requested_cases:" + repr(unknown))
            old_errors = old_errors + ["unassigned_requested_implementation"]
            new_errors = new_errors + ["unassigned_requested_implementation"]
        total_requested, unassigned = len(all_cases), len(unknown)
        old = [case for case in all_cases if case["implementation"] == "riemann_rua_baseline"]
        new = [case for case in all_cases if case["implementation"] == "riemann_rua"]
        if not old or not new:
            errors.append("mixed_batch_requires_both_declared_implementations")
    for field in ("model_config", "max_model_len", "weights_config_sha256", "parallel"):
        if field not in baseline or field not in candidate or baseline[field] != candidate[field]:
            errors.append("batch_condition_mismatch:" + field)
    if any(case["implementation"] != "riemann_rua_baseline" for case in old):
        errors.append("baseline_is_not_the_declared_riemann_rua_baseline")
    if any(case["implementation"] == "riemann_rua_baseline" for case in new):
        errors.append("candidate_is_still_the_baseline_implementation")
    old_map = {case["key"]: case for case in old if case["key"] is not None}
    new_map = {case["key"]: case for case in new if case["key"] is not None}
    if set(old_map) != set(new_map) or len(old_map) != len(old) or len(new_map) != len(new):
        errors.append("fixed_episode_conditions_do_not_match_one_to_one")
    if any(bool((case.get("spec") or {}).get("harness", {}).get("local_seg")) for case in old + new):
        try:
            if baseline_sam_report is None or candidate_sam_report is None:
                raise ValueError("SAM-enabled comparisons require both outer SAM service reports")
            if _sam_identity(baseline_sam_report) != _sam_identity(candidate_sam_report):
                errors.append("sam_checkpoint_or_source_mismatch")
        except (OSError, ValueError, TypeError) as error:
            errors.append("sam_identity_unverified:" + str(error))
    pairs = []
    for key in sorted(set(old_map) & set(new_map)):
        a, b = old_map[key], new_map[key]
        parameters_match = a["model_request_parameters"] is not None and a["model_request_parameters"] == b["model_request_parameters"]
        if not parameters_match:
            errors.append(f"effective_model_request_parameters_mismatch:{a['index']}:{b['index']}")
        pairs.append({"condition_sha256": hashlib.sha256(key.encode()).hexdigest(),
                      "baseline_index": a["index"], "candidate_index": b["index"],
                      "eligible": a["eligible"] and b["eligible"] and parameters_match,
                      "baseline_success": a["native_success"], "candidate_success": b["native_success"]})
    comparable = (not errors and not old_errors and not new_errors and len(pairs) == len(old) == len(new)
                  and all(pair["eligible"] for pair in pairs))
    counts = {"baseline": sum(pair["baseline_success"] is True for pair in pairs),
              "candidate": sum(pair["candidate_success"] is True for pair in pairs)}
    return {"schema": "riemann_rua.fixed-sample-comparison/v1", "small_sample_only": True,
            "same_service_batch": bp == cp,
            "total_requested_count": total_requested, "unassigned_requested_count": unassigned,
            "scope": "Observed native success counts on this exact matched sample; no population claim",
            "baseline_report": str(bp), "candidate_report": str(cp),
            "sample_comparable": comparable, "performance_gate": comparable and counts["candidate"] >= counts["baseline"],
            "matched_count": len(pairs), "matched_success_count": counts,
            "baseline": _summary(old, old_errors), "candidate": _summary(new, new_errors),
            "validation_errors": errors, "pairs": pairs,
            "cases": {"baseline": old, "candidate": new},
            "protocol_note": ("Baseline uses the retained upstream loop with one wall budget and no lost-time credit. "
                "Candidate additionally checks request/SDK deadlines; baseline may overrun an in-flight operation. "
                "Costs are reported separately, and any timeout blocks this gate.")}


# Single-batch reporting is an independent Riemann-RUA implementation informed by
# the purpose of Riemann-RUA's bench_score. Evidence validation uses _batch.
def _fingerprint(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()
    except (TypeError, ValueError):
        return None


def _metadata(value, field, issues, kinds=(dict,)):
    if not isinstance(value, kinds) or _fingerprint(value) is None:
        issues.append("malformed_condition_metadata:" + field)
        return None
    return value


def _native_artifacts(case):
    """Read only the grade already referenced by this episode's result."""
    output = Path(case["output"])
    run, result, grade = {}, {}, {}
    try:
        run = _read(output / "run.json")
        result = _read(output / "result.json")
        path = _path(result["private_outcome_ref"], output)
        path.relative_to(output)
        grade = _read(path)
    except (OSError, ValueError, KeyError, TypeError):
        pass  # _case already retains the corresponding validation error.
    return run, result, grade


def report_batch(batch_path):
    """Preserve every declared case; invalid evidence makes fixed-sample SR null."""
    path, batch, cases, comparison_errors = _batch(batch_path)
    # A comparison rejects timeouts. A report keeps their actual native outcome.
    notices = [error for error in comparison_errors if error == "batch_deadline_reached"]
    errors = [error for error in comparison_errors if error not in notices]
    counts = Counter((case["implementation"], case["key"]) for case in cases if case["key"] is not None)
    rows = []
    for entry, case in zip(batch["episodes"], cases):
        run, result, grade = _native_artifacts(case)
        issues = [error for error in case["errors"] if error != "episode_timeout"]
        if "valid" in grade and grade["valid"] is not True:
            issues.append("native_grade_not_valid")
        if case["key"] is not None and counts[(case["implementation"], case["key"])] > 1:
            issues.append("duplicate_episode_conditions")
        spec = case["spec"] or {}
        backend = _metadata(spec.get("backend", {}), "backend", issues)
        harness = _metadata(spec.get("harness", {}), "harness", issues) or {}
        init = _metadata(spec.get("init", {}), "init", issues)
        task = _metadata(spec.get("task"), "task", issues, (dict, str))
        model = _metadata(run.get("model", batch.get("model_config", {})), "model", issues)
        protocol = _metadata(spec.get("protocol", {}), "protocol", issues)
        parameters = _metadata(case["model_request_parameters"], "actual_request", issues)
        if "episode_id" in grade and any(owner.get("episode_id") != grade["episode_id"]
                for owner in (spec, result) if "episode_id" in owner):
            issues.append("native_grade_episode_identity_mismatch")
        if "benchmark" in grade and backend is not None and grade["benchmark"] != backend.get("name"):
            issues.append("native_grade_benchmark_mismatch")
        valid = not issues and type(grade.get("success")) is bool
        succeeded = grade["success"] if valid else None
        missing = case["unstarted_or_incomplete"] or any(
            error.startswith("missing_or_invalid_evidence:FileNotFoundError:") for error in issues)
        attempted = entry.get("started_unix") is not None or entry.get("phase") in {"running", "completed"}
        if valid:
            status = "timeout" if case["timeout"] else "success" if succeeded else "policy_failure"
        else:
            status = "timeout" if case["timeout"] and attempted else "missing" if missing else "infrastructure_error"
        rows.append({
            "index": case["index"], "output": case["output"], "status": status,
            "official_grade_valid": valid, "official_success": succeeded,
            "native_validity_flag": {"present": "valid" in grade, "value": grade.get("valid")},
            "validity_basis": "Normalized episode result and existing comparison reader; explicit native valid must be true",
            "implementation": case["implementation"],
            "task_outcome": ("success" if succeeded else "policy_failure") if valid else None,
            "timeout": case["timeout"], "reason": result.get("reason"),
            "outer_state": result.get("state"), "validation_errors": issues,
            "condition_sha256": hashlib.sha256(case["key"].encode()).hexdigest() if case["key"] else None,
            "conditions": {"benchmark": (backend or {}).get("name"), "task": task,
                "init": init, "seed": init.get("seed") if isinstance(init, dict) else None,
                "model": model.get("model") if isinstance(model, dict) else None,
                "model_profile_sha256": _fingerprint(model) if model is not None else None,
                "actual_model_request_parameters": parameters,
                "sam_enabled": bool(harness.get("local_seg")),
                "budget": {"protocol": protocol,
                    "harness": {key: harness[key] for key in ("actor_wall_timeout_s", "budget_s",
                        "max_model_turns", "max_turns", "request_timeout_s") if key in harness}}},
            "cost": case["cost"],
        })
    declared = batch.get("requested_episode_count")
    requested = declared if type(declared) is int and declared > 0 else len(rows)
    complete = not errors and len(rows) == requested and all(row["official_grade_valid"] for row in rows)
    successes = sum(row["official_success"] is True for row in rows)
    start, end = batch.get("source_sha256_start"), batch.get("source_sha256_end")
    return {"schema": "riemann_rua.single-batch-report/v1", "batch": str(path),
        "batch_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scope": "This declared sample only; no latest/best selection, retries, weighted score or population claim",
        "source_fingerprints": {"algorithm": "SHA256 of sorted compact JSON source maps",
            "start": _fingerprint(start), "end": _fingerprint(end),
            "unchanged": bool(start) and start == end},
        "requested_count": requested, "declared_requested_count": declared, "listed_count": len(rows),
        "unlisted_requested_count": max(0, requested - len(rows)),
        "validated_official_count": sum(row["official_grade_valid"] for row in rows),
        "native_success_count": successes, "fixed_sample_success_rate": successes / requested if complete else None,
        "evidence_complete": complete, "status_counts": dict(Counter(row["status"] for row in rows)),
        "validation_errors": errors, "notices": notices, "cases": rows}


def format_report(report):
    """A compact table plus the actual conditions and errors of every case."""
    rate = report["fixed_sample_success_rate"]
    lines = [f"Batch: {report['batch']}",
        f"Sources (canonical-map SHA256): start={report['source_fingerprints']['start']} end={report['source_fingerprints']['end']}",
        f"Sample: requested={report['requested_count']} listed={report['listed_count']} "
        f"validated={report['validated_official_count']}",
        f"Native successes: {report['native_success_count']}/{report['requested_count']}; "
        f"fixed SR={'unavailable' if rate is None else format(rate, '.3f')}",
        f"Evidence complete: {report['evidence_complete']} (evidence integrity, not task success)",
        "Index\tBenchmark\tTask\tSeed\tStatus\tOfficial success\tPolicy steps"]
    compact = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for case in report["cases"]:
        c = case["conditions"]
        lines.append("\t".join(str(value) for value in (case["index"], c["benchmark"], compact(c["task"]),
            c["seed"], case["status"], compact(case["official_success"]), case["cost"]["policy_steps"])))
        lines.append(f"  model={c['model']} profile={c['model_profile_sha256']} SAM={c['sam_enabled']} "
                     f"budget={compact(c['budget'])} init={compact(c['init'])}")
        if case["timeout"]:
            lines.append(f"  timeout: reason={case['reason']}; task_outcome={case['task_outcome']}; "
                         f"official_grade_valid={case['official_grade_valid']}")
        if not case["native_validity_flag"]["present"]:
            lines.append("  Native valid flag absent; validity depends on normalized episode and reader checks.")
        if case["validation_errors"]:
            lines.append("  validation errors: " + "; ".join(case["validation_errors"]))
    if report["unlisted_requested_count"]:
        lines.append(f"Missing manifest rows: {report['unlisted_requested_count']} (identities unknown)")
    if report["validation_errors"]:
        lines.append("Batch validation errors: " + "; ".join(report["validation_errors"]))
    if report["notices"]:
        lines.append("Notices: " + "; ".join(report["notices"]))
    lines.append(report["scope"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline-sam-report")
    parser.add_argument("--candidate-sam-report")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = compare_reports(args.baseline, args.candidate, baseline_sam_report=args.baseline_sam_report,
                             candidate_sam_report=args.candidate_sam_report)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        with Path(args.out).open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    return 0 if report["performance_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
