"""Read-only B verification; --validate also reruns the 23 Template checks."""
from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "schema_template"))
from tools import schema


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_hash(path, expected):
    assert sha((ROOT / path).read_bytes()) == expected, path


def validate(directory):
    skip = directory.startswith("schema_wiki/")
    snapshot = schema.read_task_snapshot(ROOT / directory)
    raw = schema.validate_task_snapshot(snapshot, skip_hardware=skip)
    preview = schema.normalize_directory(ROOT / directory, skip_hardware=skip)
    schema.validate_task_snapshot(schema.TaskSnapshot(
        preview.files, preview.documents, preview.index), skip_hardware=skip)
    assert not preview.candidates, (directory, preview.candidates.keys())
    command = [sys.executable, "-B", "schema_template/check_yaml.py",
               directory + "/root.yaml", "--read-only"]
    if skip:
        command.append("--skip-hardware")
    result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=60)
    assert result.returncode == 0, (directory, result.stdout.decode(), result.stderr.decode())
    schema.check_snapshot_unchanged(snapshot.artifact_files, snapshot.artifact_hashes)
    return {"raw": "passed", "normalized_preview": "passed", "normalization_changes": [],
            "cli_exit_code": result.returncode,
            "cli_output_sha256": sha(result.stdout + result.stderr),
            "skip_hardware": skip, "checked_objects": len(raw.dispatch.checked),
            "read_only_bytes_unchanged": True}


def previous_current(current, old_index_hash):
    rename = {"historical_v2_revisions": "revisions",
              "historical_v2_acceptance": "acceptance"}
    old = {rename.get(k, k): copy.deepcopy(v) for k, v in current.items()
           if k not in {"reliability_followup", "revisions", "acceptance"}}
    old["files"]["dispatch.yaml"]["sha256"] = old_index_hash
    return (json.dumps(old, ensure_ascii=False, indent=2) + "\n").encode()


def verify(rerun=False):
    record_path = HERE / "B_checks.json"
    record = json.loads(record_path.read_text())
    old_ref = record["old_v2_manifest"]
    check_hash(old_ref["path"], old_ref["sha256"])
    old = json.loads((ROOT / old_ref["path"]).read_text())
    for path, digest in {**record["check_identity"], **record["evidence"]}.items():
        check_hash(path, digest)
    for path, digest in old["historical_records_only"].items():
        check_hash(path, digest)
    for path, digest in old["new_files"].items():
        if path.startswith("schema_discussion/dispatch_format_20261203/fields_v2/"):
            check_hash(path, digest)
    r5 = json.loads((ROOT / "schema_discussion/dispatch_format_20261203/manual_migration/acceptance/final_manifest.json").read_text())
    r5_files = {p: h for part in r5["assembly_files"]["partitions"] for p, h in part["files"].items()}
    for path, digest in r5_files.items():
        if path.startswith("schema_discussion/dispatch_format_20261203/manual_migration/facts/"):
            check_hash(path, digest)
    receipts = {p: h for p, h in r5_files.items() if p.endswith("receipt.json")}
    for part in r5["fixed_git"]["partitions"]:
        for spec, digest in part["files"].items():
            if spec.endswith("receipt.json"):
                receipts[spec.split(":", 1)[1]] = digest
    assert len(receipts) == 18
    for path, digest in receipts.items():
        check_hash(path, digest)
    for task in record["tasks"].values():
        for fact in task["facts"]:
            check_hash(fact, r5_files[fact])
    protected = json.loads((ROOT / "schema_discussion/dispatch_format_20261203/fields_v2/checks.json").read_text())["unchanged"]
    for group in protected.values():
        for path, digest in group.items():
            check_hash(path, digest)

    # Reconstruct only nine edited indexes and the navigation, never a source tree.
    patch = HERE / "B_before.patch"
    patched_paths = [line[6:] for line in patch.read_text().splitlines() if line.startswith("--- a/")]
    with tempfile.TemporaryDirectory(prefix="dispatch-B-diff-") as temporary:
        temp = Path(temporary)
        for path in patched_paths:
            dest = temp / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / path).read_bytes())
        result = subprocess.run(["git", "apply", "--unsafe-paths", "--directory=" + temporary,
                                 str(patch)], cwd=ROOT, capture_output=True)
        assert result.returncode == 0, result.stderr.decode()
        for path in patched_paths:
            assert sha((temp / path).read_bytes()) == old["new_files"][path], path

        total = changed = current_count = plans = 0
        for directory, task in record["tasks"].items():
            expected = {Path(p).name: h for p, h in old["new_files"].items()
                        if str(Path(p).parent) == directory and Path(p).suffix in {".yaml", ".yml"}}
            old_index_hash = expected["dispatch.yaml"]
            expected["dispatch.yaml"] = task["dispatch_sha256"]
            snapshot = schema.read_task_snapshot(ROOT / directory)
            assert snapshot.artifact_manifest() == expected, directory
            versions = {snapshot.files[k].name: d.value["META_DATA"]["Version"]
                        for k, d in snapshot.documents.items()}
            assert versions == task["plan_versions"], directory
            plans += len(versions)
            index_path = directory + "/dispatch.yaml"
            before_path = temp / index_path if index_path in patched_paths else ROOT / index_path
            assert sha(before_path.read_bytes()) == old_index_hash, index_path
            before = schema.loads_dispatch(before_path.read_text()).document.value
            after = copy.deepcopy(snapshot.index.document.value)
            actual_changes = []
            for name, plan in before["plans"].items():
                total += "selected_for" in plan
                assert ("selected_for" in plan) == ("selected_for" in after["plans"][name])
                if plan.get("selected_for") != after["plans"][name].get("selected_for"):
                    actual_changes.append(name)
                    after["plans"][name]["selected_for"] = plan["selected_for"]
            assert actual_changes == task["changed_selected_for"], directory
            assert before == after, directory
            changed += len(actual_changes)
            if directory.startswith("schema_wiki/"):
                path = directory + "/.extraction/current.json"
                current = json.loads((ROOT / path).read_text())
                assert sha(previous_current(current, old_index_hash)) == old["new_files"][path], path
                files = {name: {"sha256": digest, **({"version": versions[name]} if name in versions else {})}
                         for name, digest in expected.items()}
                assert set(current["files"]) == set(files), path
                for name, binding in files.items():
                    # Existing fixed source metadata is preserved by the inverse hash above.
                    assert all(current["files"][name].get(k) == v for k, v in binding.items()), (path, name)
                acceptance = current["acceptance"]
                assert acceptance["status"] == "author_self_check"
                assert acceptance["independent_review"]["status"] == "pending"
                assert acceptance["runner_p6_receipt"] is False
                assert acceptance["offline_checks"]["record"] == {
                    "path": str(record_path.relative_to(ROOT)), "sha256": sha(record_path.read_bytes()),
                    "result_task": directory}
                assert current["reliability_followup"]["previous_current_sha256"] == old["new_files"][path]
                current_count += 1
            if rerun:
                result = validate(directory)
                assert result == task["validation"], directory
                print(directory, "raw/preview/CLI passed", flush=True)
        assert (len(record["tasks"]), plans, total, changed, current_count) == (23, 59, 56, 13, 18)
    for path, digest in record["check_identity"].items():
        check_hash(path, digest)
    print("B: 23 tasks / 59 unchanged plans / 56 reviewed selected_for / 13 edits; "
          "18 current bindings; old indexes/current reconstructed by old v2 hashes; independent review pending.")


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--validate"]), "usage: B_verify.py [--validate]"
    verify(rerun=bool(sys.argv[1:]))
