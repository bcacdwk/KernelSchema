"""Read-only A handoff verification; reconstruct old bytes only in a temporary dir."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RENAMES = dict(zip(
    ('plans', 'change_kind', 'affected_objects', 'changes', 'applies_when', 'supported_by'),
    ('designs', 'kind', 'at', 'delta', 'condition', 'basis')))


def digest(content):
    return hashlib.sha256(content).hexdigest()


def inverse_index(content):
    """Only fixed levels; one historical wrap is restored by preimage.patch."""
    return re.sub(r'^(plans|    (?:change_kind|affected_objects|changes|applies_when|supported_by)):',
                  lambda match: ' ' * (len(match[1]) - len(match[1].lstrip()))
                  + RENAMES[match[1].strip()] + ':', content.decode(), flags=re.M).encode()


def inverse_current(content):
    current = json.loads(content)
    original = {}
    for key, value in current.items():
        if key in {'fields_v2', 'revisions', 'acceptance'}:
            continue
        original[{'historical_v1_revisions': 'revisions',
                  'historical_v1_acceptance': 'acceptance'}.get(key, key)] = value
    original['files']['dispatch.yaml']['sha256'] = current['fields_v2']['previous_index_sha256']
    return (json.dumps(original, ensure_ascii=False, indent=2) + '\n').encode()


def verify():
    manifest = json.loads((HERE / 'manifest.json').read_text())
    checks = json.loads((HERE / 'checks.json').read_text())
    # The manifest has no self-hash; checks have no current/manifest hash.
    assert 'schema_discussion/dispatch_format_20261203/fields_v2/manifest.json' not in manifest['new_files']
    for name, expected in manifest['new_files'].items():
        assert digest((ROOT / name).read_bytes()) == expected, name
    for name, expected in checks['tool_and_rule_files'].items():
        assert digest((ROOT / name).read_bytes()) == expected, name
    current_count = 0
    for directory, task in checks['tasks'].items():
        for name, expected in task['artifacts'].items():
            assert digest((ROOT / directory / name).read_bytes()) == expected, (directory, name)
        if not directory.startswith('schema_wiki/'):
            continue
        current = json.loads((ROOT / directory / '.extraction/current.json').read_text())
        for name, record in current['files'].items():
            assert record['sha256'] == task['artifacts'][name], (directory, name)
        assert current['acceptance']['status'] == 'author_self_check'
        assert current['acceptance']['independent_review']['status'] == 'pending'
        record = current['acceptance']['offline_checks']['record']
        assert record['path'] == 'schema_discussion/dispatch_format_20261203/fields_v2/checks.json'
        assert record['sha256'] == digest((HERE / 'checks.json').read_bytes())
        assert record['result_task'] == directory
        assert current['fields_v2']['previous_index_sha256'] == task['previous_index_sha256']
        name = directory + '/.extraction/current.json'
        assert digest(inverse_current((ROOT / name).read_bytes())) == manifest['preimage']['files'][name]['sha256']
        current_count += 1
    assert current_count == 18
    for files in checks['unchanged'].values():
        for name, expected in files.items():
            assert digest((ROOT / name).read_bytes()) == expected, name
    indexes = {directory + '/dispatch.yaml' for directory in checks['tasks']}
    old_files = {name: record for name, record in manifest['preimage']['files'].items()
                 if name.startswith(('schema_docs/', 'schema_template/', 'schema_wiki/'))}
    with tempfile.TemporaryDirectory(prefix='dispatch-fields-v2-inverse-') as temp:
        target = Path(temp)
        for name in old_files:
            data = (ROOT / name).read_bytes()
            if name in indexes:
                data = inverse_index(data)
            elif name.endswith('/.extraction/current.json'):
                data = inverse_current(data)
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        result = subprocess.run(['git', 'apply', '--unsafe-paths', '--directory=' + temp,
                                 str(HERE / 'preimage.patch')], cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        for name, record in old_files.items():
            assert digest((target / name).read_bytes()) == record['sha256'], name
    print(f'Verified {len(checks["tasks"])} tasks, {current_count} current bindings; '
          f'reconstructed {len(old_files)} A preimage files, including uncommitted files; B not certified.')


if __name__ == '__main__':
    verify()
