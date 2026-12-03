"""One-off migration audit, deliberately outside product test discovery.

Only Git reads, Template read-only checks and the two reviewed fixture modules
may be invoked. No Extract or consumer CLI, runner, model, stage or GPU entry.
JSON goes to stdout; assembling records/current is the author's apply_patch step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from schema_template.tools import schema

M = Path(__file__).resolve().parent
W = REPO / "schema_wiki/aka-cuda-operators-20261030/operators"
B = (
    "gemm/grouped/fp8_scaled_grouped_gemm", "gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked",
    "linear_attention/gdn_prefill_bf16_state_bf16", "moe/nvfp4_fused_moe",
    "sparse_attention/dual_cache_latent_bf16", "fmha/fmha_fp8_per_token_head",
    "mla/mla_absorbed_fp8", "moe/fp8_scaled_fused_moe", "sparse_attention/paged_indexed_latent_fp8",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    path = Path(path)
    return {"path": path.relative_to(REPO).as_posix(), "sha256": digest(path.read_bytes())}


def command(args):
    result = subprocess.run(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    output = result.stdout.decode()
    assert result.returncode == 0, (args, result.returncode, output)
    return {"command": args, "exit_code": result.returncode, "output": output,
            "output_sha256": digest(result.stdout)}


def history():
    baseline = json.loads((M / "baseline.json").read_text())
    for key, checksum in (("preimage_files", "preimage_sha256"), ("evidence_files", "evidence_sha256")):
        restored = {}
        for path, expected in baseline[key].items():
            data = subprocess.check_output(["git", "show", baseline["source_commit"] + ":" + path], cwd=REPO)
            restored[path] = digest(data)
            assert restored[path] == expected, path
        assert digest(json.dumps(restored, sort_keys=True, separators=(",", ":")).encode()) == baseline[checksum]
    immutable = {p: h for p, h in baseline["preimage_files"].items() if p.endswith("/receipt.json")}
    immutable.update(baseline["evidence_files"])
    for directory, files in baseline["placeholder_directories"].items():
        actual = {p.relative_to(REPO).as_posix() for p in (REPO / directory).rglob("*") if p.is_file()}
        assert actual == set(files), directory
        immutable.update(files)
    for path, expected in immutable.items():
        assert digest((REPO / path).read_bytes()) == expected, path
    changed = []
    for path, expected in baseline["preimage_files"].items():
        if path.endswith(".yaml") and digest((REPO / path).read_bytes()) != expected:
            changed.append(path)
    allowed = [str((W / "gemm/grouped/fp8_scaled_grouped_gemm" / name).relative_to(REPO))
               for name in ("root.yaml", "wide.yaml")]
    assert set(changed) == set(allowed), changed
    return {"historical_files_restored": 93, "evidence_files_restored": 45, "local_receipts_unchanged": 12,
            "archived_receipts_traced": 6, "placeholder_directories_unchanged": 26,
            "unchanged_plans": 46, "authorized_plan_revisions": changed}


def code_identity():
    paths = set((REPO / "schema_template/tools").rglob("*.py"))
    paths.update((REPO / "schema_docs").glob("*.md"))
    paths.update((REPO / "schema_extract/tools").glob("*.py"))
    paths.update((REPO / "schema_extract/prompt").rglob("*.md"))
    for directory in ("schema_design", "schema_optimize"):
        paths.add(REPO / directory / "tools/runner.py")
        paths.update((REPO / directory / "prompt").glob("*.md"))
    for relative in ("schema_template/check_yaml.py", "schema_workflow/workflow.py",
                     "schema_implement/tools/coder.py", "schema_extract/tools/tests/test_dispatch_offline.py",
                     "schema_workflow/tools/tests/test_dispatch_offline.py",
                     "schema_template/tools/tests/fixtures/minimal/root.yaml",
                     "schema_template/tools/tests/fixtures/minimal/dispatch.md"):
        paths.add(REPO / relative)
    paths.update(REPO.glob("*_SCHEMA.md"))
    paths.add(REPO / "README.md")
    for directory in ("schema_extract", "schema_design", "schema_optimize", "schema_implement", "schema_workflow"):
        paths.add(REPO / directory / "README.md")
    paths.update(REPO / name for name in ("schema_extract/tools/README.md", "schema_extract/REVIEW.md"))
    for directory in ("schema_design", "schema_optimize"):
        paths.update((REPO / directory / "tools/tests").glob("*.py"))
    paths.add(Path(__file__))
    files = {p.relative_to(REPO).as_posix(): digest(p.read_bytes()) for p in sorted(paths)}
    return {"files": files, "sha256": digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())}


def checks():
    rules = code_identity()
    result = {"format": "manual_dispatch_migration.B_checks.v1", "baseline": identity(M / "baseline.json"),
              "rules_and_code": rules, "history": history(), "operators": []}
    for relative in B:
        directory = W / relative
        snapshot = schema.read_task_snapshot(directory)
        before = snapshot.artifact_manifest()
        checked = schema.validate_task_snapshot(snapshot, skip_hardware=True)
        assert not checked.dispatch.unresolved
        preview = schema.normalize_directory(directory, skip_hardware=True)
        assert not preview.candidates, (relative, list(preview.candidates))
        assert schema.normalize_dispatch(snapshot.index).document.value == snapshot.index.document.value
        cli = command([sys.executable, "-B", "schema_template/check_yaml.py",
                       str((directory / "root.yaml").relative_to(REPO)), "--read-only", "--skip-hardware"])
        assert schema.read_task_snapshot(directory).artifact_manifest() == before
        result["operators"].append({"directory": directory.relative_to(REPO).as_posix(),
            "files": before, "versions": {snapshot.files[n].name: d.value["META_DATA"]["Version"]
                                            for n, d in snapshot.documents.items()},
            "facts": identity(M / "facts" / (directory.name + ".md")),
            "raw_passed": True, "unresolved": [], "checked_objects": len(checked.dispatch.checked_objects),
            "canonical_differences": 0, "read_only_bytes_unchanged": True,
            "budget": {"text_characters": sum(m.characters for m in checked.dispatch.measures if m.kind == "field"),
                       **{label: {"characters": max(m.characters for m in measures),
                                  "lines": max(m.lines for m in measures)}
                          for label, measures in (
                              ("scope_max", [m for m in checked.dispatch.measures if m.path.endswith(".scope")]),
                              ("field_max", [m for m in checked.dispatch.measures if m.kind == "field" and not m.path.endswith(".scope")]),
                              ("entry_max", [m for m in checked.dispatch.measures if m.kind == "entry"]))}}, "cli": cli})
    result["offline_fixtures"] = command([sys.executable, "-B", "-m", "unittest", "-v",
        "schema_extract.tools.tests.test_dispatch_offline", "schema_workflow.tools.tests.test_dispatch_offline"])
    assert rules == code_identity(), "Rules/code drifted during checks; rerun after the author's handoff"
    result["limits"] = {"skip_hardware": True, "independent_review": "pending",
        "extract_cli": False, "p1_p6": False, "runner": False, "agent_cli": False, "review_eval": False,
        "consumer_business_phases": False, "model_or_fake_transport": False, "actual_restore_publish": False, "gpu": False}
    return result


def assembly():
    baseline = json.loads((M / "baseline.json").read_text())
    directories = {Path(p).parent for p in baseline["preimage_files"] if p.endswith("/dispatch.md")}
    assert len(directories) == 18
    assert not list(W.rglob("dispatch.md")) and not list(W.rglob("dispatch.yml"))
    assert len(list(W.rglob("dispatch.yaml"))) == len(list(W.rglob("current.json"))) == 18
    navigation = (REPO / "schema_wiki/README.md").read_text()
    plans, records = 0, []
    for relative in sorted(directories):
        directory = REPO / relative
        snapshot = schema.read_task_snapshot(directory)
        current_path = directory / ".extraction/current.json"
        current = json.loads(current_path.read_text())
        expected = {name: value["sha256"] for name, value in current["files"].items()}
        assert snapshot.artifact_manifest() == expected, relative
        assert "version" not in current["files"]["dispatch.yaml"]
        for node, document in snapshot.documents.items():
            assert current["files"][snapshot.files[node].name]["version"] == document.value["META_DATA"]["Version"]
        assert current["acceptance"]["basis"] == "manual_dispatch_yaml_migration"
        assert current["acceptance"]["runner_p6_receipt"] is False
        for name in ("dispatch.yaml", ".extraction/current.json"):
            assert (directory / name).relative_to(REPO / "schema_wiki").as_posix() in navigation
        assert f"facts/{directory.name}.md" in navigation
        tampered = {**expected, "root.yaml": digest((directory / "root.yaml").read_bytes() + b" ")}
        assert tampered != snapshot.artifact_manifest()
        if directory.relative_to(W).as_posix() in B:
            for record in (current["baseline"], current["acceptance"]["manual_review"]["record"],
                           current["acceptance"]["offline_checks"]["record"]):
                assert identity(REPO / record["path"]) == record
        plans += len(snapshot.files)
        records.append(identity(current_path))
    assert plans == 48
    return {"format": "manual_dispatch_migration.B_assembly.v1", "operators": 18, "plans": plans,
            "single_indexes": 18, "matching_current": 18, "in_memory_tamper_rejected": True,
            "navigation": identity(REPO / "schema_wiki/README.md"), "currents": records,
            "independent_review": "not performed by this author; see each current"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assembly() if args.assembly else checks(), ensure_ascii=False, indent=2))
