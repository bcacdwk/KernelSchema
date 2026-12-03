"""A/R2 author checks: read-only Template APIs/CLI and Template unit tests only.

Run from the repository root with python -B; JSON goes to stdout. This script
does not write manifests, normalize files, import Extract, or execute kernels.
"""
from pathlib import Path
import dataclasses
import hashlib
import json
import subprocess
import sys

sys.path.insert(0, str(Path('schema_template').resolve()))
from tools.schema import (TaskSnapshot, check_snapshot_unchanged, normalize_directory,
                          read_task_snapshot, validate_task_snapshot)
from tools.task_index import normalize_dispatch

M = Path('schema_discussion/dispatch_format_20261203/manual_migration')
W = Path('schema_wiki/aka-cuda-operators-20261030/operators')
TASKS = [Path('schema_template/examples') / name for name in
         ('fa4_prefill', 'fa4_decode', 'gdn_prefill', 'qsa_prefill')]
TASKS += [W / name for name in ('gemm/dense/bf16_nvfp4_gemm',
          'linear_attention/gdn_conv_mtp_bf16_state_bf16',
          'mla/mla_expanded_fp8', 'mla/mla_nvfp4')]


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def run(command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    assert result.returncode == 0, result.stdout
    return {'command': command, 'exit_code': result.returncode,
            'output': result.stdout, 'output_sha256': sha(result.stdout.encode())}


def main():
    rules_paths = sorted([Path('schema_template/check_yaml.py'), Path(__file__)]
        + [p for p in Path('schema_template/tools').rglob('*.py')]
        + list(Path('schema_docs').glob('*.md'))
        + [Path('schema_discussion/dispatch_format_20261203/change_plan/04_implementation_plan.md')])
    rules = {str(p): sha(p.read_bytes()) for p in rules_paths}
    preimages = json.loads((M / 'A_R2_preimages.json').read_text())['files']
    protected = {p: h for p, h in preimages.items()
                 if (Path(p).suffix in {'.yaml', '.png'} or p.endswith('/receipt.json'))}
    assert all(sha(Path(p).read_bytes()) == h for p, h in protected.items())
    tests = run([sys.executable, '-B', '-m', 'unittest', 'discover',
                 '-s', 'schema_template/tools/tests', '-t', 'schema_template', '-v'])
    results = []
    for directory in TASKS:
        skip = directory.is_relative_to(W)
        snapshot = read_task_snapshot(directory)
        notices = []
        raw = validate_task_snapshot(snapshot, notices=notices, skip_hardware=skip)
        normalized = normalize_directory(directory, skip_hardware=skip)
        preview = validate_task_snapshot(TaskSnapshot(normalized.files, normalized.documents,
                                        normalized.index), skip_hardware=skip)
        assert not normalized.candidates, (directory, normalized.candidates.keys())
        assert normalized.index.document.value == snapshot.index.document.value
        assert normalize_dispatch(normalized.index).source == normalized.index.source
        raw_measures = [dataclasses.asdict(m) for m in raw.dispatch.measures]
        preview_measures = [dataclasses.asdict(m) for m in preview.dispatch.measures]
        assert raw_measures == preview_measures
        command = [sys.executable, '-B', 'schema_template/check_yaml.py',
                   str(directory / 'root.yaml'), '--read-only']
        if skip:
            command.append('--skip-hardware')
        cli = run(command)
        check_snapshot_unchanged(snapshot.artifact_files, snapshot.artifact_hashes)
        results.append({'task': directory.name, 'directory': str(directory),
            'files': {p.name: {'sha256': snapshot.documents[n].source_sha256,
                              'version': snapshot.documents[n].value['META_DATA']['Version']}
                      for n, p in snapshot.files.items()} | {
                         'dispatch.yaml': {'sha256': snapshot.index.source_sha256}},
            'raw_api': {'passed': True, 'skip_hardware': skip,
                        'checked': raw.dispatch.checked, 'unresolved': raw.dispatch.unresolved,
                        'checked_objects': raw.dispatch.checked_objects, 'notices': notices},
            'preview': {'passed': True, 'normalization_changes': [],
                        'decoded_values_equal_raw': True, 'idempotent': True},
            'measurements': {'policy': 'R2软测；Unicode码点/splitlines，保留空白、动态键及每次引用使用，不冻结硬阈值',
                             'variants': len(snapshot.index.document.value.get('variants', {})),
                             'raw': raw_measures, 'normalized_preview': preview_measures},
            'origins': {n: {a: dataclasses.asdict(o) for a, o in areas.items()}
                        for n, areas in raw.resolved.origins.items()},
            'cli': cli, 'read_only_bytes_unchanged': True})
    assert all(sha(Path(p).read_bytes()) == h for p, h in protected.items())
    assert rules == {str(p): sha(p.read_bytes()) for p in rules_paths}, 'rules changed during check'
    baseline = M / 'baseline.json'
    legacy = Path('schema_template/tools/tests/fixtures/minimal/dispatch.md')
    assert legacy.read_bytes() == subprocess.check_output(['git', 'show',
        'ef24b7f7b793cc5954e1bc14d65620f6ee82119d:' + str(legacy)])
    print(json.dumps({'author': 'A/R2主代理自审，未委派；独立验收待绑定',
        'python': sys.version, 'date': '2026-12-03',
        'rules_and_checker': {'files': rules, 'sha256': digest(rules), 'unchanged': True},
        'baseline': {'path': str(baseline), 'sha256': sha(baseline.read_bytes())},
        'protected_files': protected, 'legacy_fixture_preserved': True,
        'template_unit_tests': tests, 'results': results,
        'not_run': ['Extract CLI', 'Extract tests', '模型', 'P1–P6', 'runner', '实际恢复/发布', 'GPU'],
        'limits': 'Wiki显式跳过硬件；原值与预览均通过且零格式差异，不建立数值/性能或独立验收保证。'},
        ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
