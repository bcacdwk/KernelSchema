"""Read-only B assembly check. Only --validate imports the working Template."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
if not __debug__:
    raise SystemExit("Run without -O: verification assertions must be enabled")

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.relative_to(ROOT)
REVIEW = {"path": str(BASE / "selected_for_review.md"),
          "sha256": "ca5729202d084050bf3322d720106b97198859418d2093dc6298eda14bdb1a4c"}
PASSED = {"status": "passed", "scope": "仅通过第一轮 B 的 selected_for 语义、对应索引及移出事实去向；不认证全流程、P6、后轮或装配后的 current 字节。",
          "record": REVIEW}
PENDING = {"status": "pending", "scope": "当前实际字节及本轮条件/事实去向；不继承历史R5批准。"}
PENDING_SET = "381d548fa7c010b8e803cda7cb1d3e94005e7d60f85340c2d5459cae894fa3b9"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bound(path, digest):
    data = (ROOT / path).read_bytes()
    assert sha(data) == digest, path
    return data


def table_hash(entries):
    return sha(''.join(f'{entries[path]}  {path}\n' for path in sorted(entries)).encode())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def current_preimage(directory, old_files, old_index):
    path = directory + '/.extraction/current.json'
    data = (ROOT / path).read_bytes()
    current = json.loads(data)
    acceptance = current['acceptance']
    assert acceptance['status'] == 'author_self_check' and acceptance['runner_p6_receipt'] is False, path
    acceptance['independent_review'] = PASSED
    assert json_bytes(current) == data, f'{path}: assembled review / bytes'
    acceptance['independent_review'] = PENDING
    pending_hash = sha(json_bytes(current))
    rename = {'historical_v2_acceptance': 'acceptance', 'historical_v2_revisions': 'revisions'}
    previous = {rename.get(key, key): value for key, value in current.items()
                if key not in {'reliability_followup', 'revisions', 'acceptance'}}
    previous['files']['dispatch.yaml']['sha256'] = old_index
    assert sha(json_bytes(previous)) == old_files[path], f'{path}: v2 preimage'
    return path, pending_hash


def check_history():
    report = bound(REVIEW['path'], REVIEW['sha256']).decode()
    record_bytes = (HERE / 'B_checks.json').read_bytes()
    assert f'[B_checks.json](B_checks.json) 的 SHA256 为 `{sha(record_bytes)}`' in report, 'B_checks.json'
    record = json.loads(record_bytes)
    old_ref = record['old_v2_manifest']
    old = json.loads(bound(old_ref['path'], old_ref['sha256']))
    old_files = old['new_files']
    for path, digest in (record['evidence'] | old['historical_records_only']).items():
        bound(path, digest)
    for path, digest in old_files.items():
        if path.startswith(str(BASE.parent / 'fields_v2') + '/') or path.endswith('.png'):
            bound(path, digest)
    r5 = json.loads((HERE.parent / 'manual_migration/acceptance/final_manifest.json').read_bytes())
    for part in r5['assembly_files']['partitions']:
        for path, digest in part['files'].items():
            if path.startswith(str(BASE.parent / 'manual_migration/facts') + '/') or path.endswith('/receipt.json'):
                bound(path, digest)

    tasks = record['tasks']
    edited = [directory + '/dispatch.yaml' for directory, task in tasks.items() if task['changed_selected_for']]
    navigation = 'schema_wiki/README.md'
    pending = {}
    selected = changed = plans = 0
    with tempfile.TemporaryDirectory(prefix='dispatch-B-index-') as temporary:
        temp = Path(temporary)
        for path in [*edited, navigation]:
            target = temp / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / path).read_bytes())
        subprocess.run(['git', 'apply', str(HERE / 'B_before.patch')], cwd=temp, check=True)
        assert sha((temp / navigation).read_bytes()) == old_files[navigation], navigation
        for directory, task in tasks.items():
            folder = ROOT / directory
            versions = task['plan_versions']
            artifacts = {path.name for path in folder.iterdir() if path.suffix in {'.yaml', '.yml'} or path.name == 'dispatch.md'}
            assert artifacts == versions.keys() | {'dispatch.yaml'}, directory
            for name, version in versions.items():
                path = directory + '/' + name
                assert yaml.safe_load(bound(path, old_files[path]))['META_DATA']['Version'] == version, path
            plans += len(versions)
            path = directory + '/dispatch.yaml'
            after = yaml.safe_load(bound(path, task['dispatch_sha256']))
            before_bytes = ((temp if path in edited else ROOT) / path).read_bytes()
            assert sha(before_bytes) == old_files[path], f'{path}: v2 preimage'
            before = yaml.safe_load(before_bytes)
            differences = []
            for name, plan in before['plans'].items():
                if 'selected_for' in plan:
                    selected += 1
                    if plan['selected_for'] != after['plans'][name]['selected_for']:
                        differences.append(name)
                        after['plans'][name]['selected_for'] = plan['selected_for']
            assert before == after and differences == task['changed_selected_for'], path
            changed += len(differences)
            if directory.startswith('schema_wiki/'):
                current_path, pending_hash = current_preimage(directory, old_files, old_files[path])
                pending[current_path] = pending_hash
    assert (len(tasks), plans, selected, changed, len(edited), len(pending)) == (23, 59, 56, 13, 9, 18)
    assert table_hash(pending) == PENDING_SET, 'pre-assembly current bytes'
    print(f'B: 23 indexes / 59 plans / 56 selected_for / 13 edits. 18 scoped review references; '
          f'pending preimages {PENDING_SET}; v2 indexes, navigation and 18 current preimages match. '
          'R1 tool identities from reviewed B_checks.json; no R1 execution.')
    return record


def working_tools():
    paths = [ROOT / 'schema_template/check_yaml.py', *(ROOT / 'schema_docs').glob('[0-9]*.md')]
    tools = ROOT / 'schema_template/tools'
    paths.extend(path for path in tools.rglob('*.py') if 'tests' not in path.relative_to(tools).parts)
    return {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--exact-tools', action='store_true', help='also compare live rule/tool paths and bytes to the R1 record')
    mode.add_argument('--validate', action='store_true', help='also retest with current Template; do not compare to R1 output')
    args = parser.parse_args()
    record = check_history()
    if args.exact_tools:
        live, recorded = working_tools(), record['check_identity']
        differences = sorted(path for path in live.keys() | recorded.keys() if live.get(path) != recorded.get(path))
        assert not differences, f'working tree differs from recorded R1 tools: {differences}'
        print(f'Exact tools: {len(recorded)} working paths and hashes match the recorded R1 set.')
    elif args.validate:
        live = working_tools()
        print(f'CURRENT Template retest only: {len(live)} rule/tool files, SHA256 set {table_hash(live)}', flush=True)
        from B_verify import validate
        for directory in record['tasks']:
            print(directory, json.dumps(validate(directory)), flush=True)
        assert working_tools() == live, 'working tools changed during current retest'


if __name__ == '__main__':
    main()
