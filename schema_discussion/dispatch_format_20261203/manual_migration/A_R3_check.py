"""A/R3 read-only measurements, Template checks and manifest audit.

No Extract import/CLI, model, runner, stage execution or GPU. JSON on stdout;
the author installs records with apply_patch after reviewing the output.
"""
from pathlib import Path
import argparse
import dataclasses
import hashlib
import json
import math
import re
import subprocess
import sys

sys.path.insert(0, str(Path('schema_template').resolve()))
from tools.schema import (TaskSnapshot, check_snapshot_unchanged, normalize_directory,
                          read_task_snapshot, validate_task_snapshot)
from tools.task_index import (DISPATCH_ENTRY_LIMIT, DISPATCH_FIELD_LIMIT, DISPATCH_SCOPE_LIMIT,
                              measure_dispatch, normalize_dispatch, read_dispatch,
                              validate_dispatch_structure)

M = Path('schema_discussion/dispatch_format_20261203/manual_migration')
W = Path('schema_wiki/aka-cuda-operators-20261030/operators')
COMMIT = 'ef24b7f7b793cc5954e1bc14d65620f6ee82119d'
A_NAMES = ('gemm/dense/bf16_nvfp4_gemm', 'linear_attention/gdn_conv_mtp_bf16_state_bf16',
           'mla/mla_expanded_fp8', 'mla/mla_nvfp4', 'fmha/fmha_bf16', 'fmha/fmha_mxfp8_qkv',
           'linear_attention/kda_raw_prefill_state_bf16', 'moe/bf16_fused_moe',
           'sparse_attention/paged_latent_mxfp8_nvfp4')
EXAMPLES = tuple(Path('schema_template/examples') / n for n in
                 ('fa4_prefill', 'fa4_decode', 'gdn_prefill', 'qsa_prefill'))
A_TASKS = (*EXAMPLES, *(W / n for n in A_NAMES))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    if path.is_absolute():
        path = path.relative_to(Path.cwd())
    return {'path': str(path), 'sha256': sha(path.read_bytes())}


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def fixed(path):
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(Path.cwd())
    return subprocess.check_output(['git', 'show', COMMIT + ':' + str(path)])


def physical(data):
    text = data.decode('utf-8')
    return {'sha256': sha(data), 'utf8_bytes': len(data), 'unicode_characters': len(text),
            'physical_lines': len(text.splitlines()),
            'nonempty_physical_lines': sum(bool(s.strip()) for s in text.splitlines()),
            'max_physical_line_characters': max(map(len, text.splitlines()), default=0)}


def legacy_sections(text):
    """Lexical MD sections, not invented YAML fields or decoded MD semantics."""
    headings = list(re.finditer(r'(?m)^(#{2,3}) ([^\n]+)\n', text))
    result = []
    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[match.start():end]
        result.append({'heading': match[2], 'level': len(match[1]),
                       'unicode_characters': len(body), 'logical_lines': len(body.splitlines())})
    return result


def facts_for(directory):
    if directory in EXAMPLES:
        return [M / 'facts/A_R3_templates.md', M / f'facts/A_R2_template_{directory.name}.md']
    paths = [M / f'facts/{directory.name}.md']
    if directory in A_TASKS[:8] and directory not in EXAMPLES:
        paths.append(M / 'facts/A_R3_compression.md')
    assert all(p.is_file() for p in paths), paths
    return paths


def distribution(items):
    result = {}
    for dimension in ('characters', 'lines'):
        ordered = sorted(items, key=lambda x: x[dimension])
        result[dimension] = {
            'min': ordered[0][dimension],
            'p50': ordered[math.ceil(len(ordered) * .5) - 1][dimension],
            'p95': ordered[math.ceil(len(ordered) * .95) - 1][dimension],
            'max': ordered[-1][dimension],
            'maxima_count': sum(x[dimension] == ordered[-1][dimension] for x in ordered),
            'maxima_examples': [{k: x[k] for k in ('file', 'path')} for x in ordered
                                if x[dimension] == ordered[-1][dimension]][:3]}
    return {'count': len(items), **result}


def measurements():
    baseline = json.loads((M / 'baseline.json').read_text())
    directories = sorted({Path(p).parent for p in baseline['preimage_files']
                          if p.endswith('/dispatch.md')})
    assert len(directories) == 18
    preimages = json.loads((M / 'A_R3_preimages.json').read_text())['files']
    crosswalk_path = M / 'A_R3_fact_crosswalk.json'
    crosswalk = json.loads(crosswalk_path.read_text())['tasks']
    results, buckets = [], {}
    for directory in [*EXAMPLES, *directories]:
        path = directory / 'dispatch.yaml'
        assert not path.with_suffix('.md').exists()
        index = read_dispatch(path)
        raw = measure_dispatch(index.document.value)
        validate_dispatch_structure(index)
        preview = normalize_dispatch(index)
        projected = measure_dispatch(preview.document.value)
        assert index.document.value == preview.document.value and raw == projected
        assert normalize_dispatch(preview).source == preview.source
        for item in raw:
            group = ('entry' if item.kind == 'entry' else
                     'scope' if item.path.endswith('.scope') else 'ordinary_field')
            buckets.setdefault(group, []).append({'file': str(path), **dataclasses.asdict(item)})
            if item.kind == 'field':
                field = ('dynamic_key' if item.path.endswith('<key>') else
                         'object_reference' if '.at[' in item.path else item.path.rsplit('.', 1)[-1])
                buckets.setdefault('field:' + field, []).append({'file': str(path), **dataclasses.asdict(item)})
        old = fixed(path.with_suffix('.md'))
        old_sections = legacy_sections(old.decode())
        # Stable names are retained by A; B may have split a compound old entry.
        old_variants = old.decode().split('## 变体与组合', 1)[-1]
        old_names = re.findall(r'(?m)^### ([^\n]+)', old_variants)
        variants = index.document.value.get('variants', {})
        records = []
        for old_name in old_names:
            destinations = crosswalk[directory.name]['old_heading_to_current_variants'][old_name]
            assert destinations and set(destinations) <= variants.keys()
            records.append({'old_heading': old_name, 'current_variants': destinations,
                            'facts_mapping': str(crosswalk_path)})
        result = {
            'directory': str(directory), 'owner': 'A' if directory in A_TASKS else 'B',
            'legacy_md': {'commit': COMMIT, 'path': str(path.with_suffix('.md')),
                          **physical(old), 'lexical_sections': old_sections,
                          'field_policy': 'MD无YAML解码字段；分节原样含标点/空白，不能冒充新字段统计'},
            'current_yaml': physical(index.source.encode()),
            'decoded_total_characters': sum(m.characters for m in raw if m.kind == 'field'),
            'decoded_total_logical_lines': sum(m.lines for m in raw if m.kind == 'field'),
            'designs': len(index.document.value['designs']), 'variants': len(variants),
            'raw_fields_and_entries': [[m.path, m.characters, m.lines, m.kind] for m in raw],
            'normalized_preview_fields_and_entries': [[m.path, m.characters, m.lines, m.kind]
                                                       for m in projected],
            'preview_physical': physical(preview.source.encode()),
            'decoded_values_equal': True, 'idempotent': True,
            'canonical_bytes': index.source == preview.source,
            'old_to_new_character_ratio': len(index.source) / len(old.decode()),
            'facts': [identity(p) for p in facts_for(directory)],
            'old_variant_destinations': records}
        prior = preimages.get(str(path))
        if prior:
            result['R3_start_yaml'] = {k: v for k, v in prior.items() if k != 'source'}
        results.append(result)
    assert len(results) == 22 and sum(x['designs'] for x in results) == 57
    assert all(x['canonical_bytes'] for x in results)
    assert all(sha((Path(x['directory']) / 'dispatch.yaml').read_bytes())
               == x['current_yaml']['sha256'] for x in results), 'index drift during measurement'
    return {
        'round': 'A/R3', 'baseline': identity(M / 'baseline.json'), 'checker': identity(Path(__file__)),
        'fact_crosswalk': identity(crosswalk_path),
        'measurement_policy': '解码Unicode码点/splitlines保留空白；动态键/at逐使用计数，固定结构键不计；物理字量另列',
        'field_columns': ['path', 'characters', 'lines', 'kind'],
        'hard_limits': {'ordinary_field': DISPATCH_FIELD_LIMIT, 'scope': DISPATCH_SCOPE_LIMIT,
                        'entry': DISPATCH_ENTRY_LIMIT},
        'soft_hints': {'variants': 12, 'total_characters': 10000},
        'calibration': '先手工删重与事实定位，再以短段落/边界说明/带对象的单条为单位校准；未按R2冗稿最大值定限',
        'distributions': {k: distribution(v) for k, v in buckets.items()},
        'over_limit_paths': [],
        'totals': {'tasks': 22, 'plans': 57, 'variants': sum(x['variants'] for x in results),
                   'old_unicode_characters': sum(x['legacy_md']['unicode_characters'] for x in results),
                   'new_unicode_characters': sum(x['current_yaml']['unicode_characters'] for x in results),
                   'old_utf8_bytes': sum(x['legacy_md']['utf8_bytes'] for x in results),
                   'new_utf8_bytes': sum(x['current_yaml']['utf8_bytes'] for x in results),
                   'decoded_characters': sum(x['decoded_total_characters'] for x in results)},
        'results': results}


def run(command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == 0, result.stdout
    return {'command': command, 'exit_code': result.returncode, 'output': result.stdout,
            'output_sha256': sha(result.stdout.encode())}


def checks():
    rule_paths = sorted({Path('schema_docs/0.common.md'), Path('schema_template/check_yaml.py'),
                         M / 'A_R3_check.py', *Path('schema_template/tools').rglob('*.py')})
    rules = {str(p): sha(p.read_bytes()) for p in rule_paths}
    baseline = json.loads((M / 'baseline.json').read_text())
    recovered = {p: sha(fixed(p)) for p in baseline['preimage_files']}
    assert recovered == baseline['preimage_files']
    assert digest(recovered) == baseline['preimage_sha256']
    for p, expected in baseline['evidence_files'].items():
        assert sha(fixed(p)) == expected == sha(Path(p).read_bytes()), p
    for directory, paths in baseline['placeholder_directories'].items():
        assert {str(p) for p in Path(directory).rglob('*') if p.is_file()} == set(paths)
        for p, expected in paths.items():
            assert sha(Path(p).read_bytes()) == expected, p
    for p, expected in recovered.items():
        if p.endswith('/receipt.json'):
            assert sha(Path(p).read_bytes()) == expected, p
    results = []
    for directory in A_TASKS:
        wiki = directory not in EXAMPLES
        snapshot = read_task_snapshot(directory)
        raw = validate_task_snapshot(snapshot, skip_hardware=wiki)
        normalized = normalize_directory(directory, skip_hardware=wiki)
        preview = validate_task_snapshot(TaskSnapshot(normalized.files, normalized.documents,
                                                     normalized.index), skip_hardware=wiki)
        assert not normalized.candidates, (directory, normalized.candidates.keys())
        assert raw.dispatch.measures == preview.dispatch.measures
        assert snapshot.index.document.value == normalized.index.document.value
        assert normalize_dispatch(normalized.index).source == normalized.index.source
        files = {path.name: {'sha256': snapshot.documents[n].source_sha256,
                            'version': snapshot.documents[n].value['META_DATA']['Version']}
                 for n, path in snapshot.files.items()}
        files['dispatch.yaml'] = {'sha256': snapshot.index.source_sha256}
        for n, path in snapshot.files.items():
            assert sha(fixed(path)) == snapshot.documents[n].source_sha256, path
        if not wiki:
            for path in directory.glob('*.png'):
                assert sha(fixed(path)) == sha(path.read_bytes()), path
        command = [sys.executable, '-B', 'schema_template/check_yaml.py',
                   str(directory / 'root.yaml'), '--read-only']
        if wiki:
            command.append('--skip-hardware')
        cli = run(command)
        check_snapshot_unchanged(snapshot.artifact_files, snapshot.artifact_hashes)
        results.append({'directory': str(directory), 'files': files, 'raw_strict_passed': True,
                        'preview_strict_passed': True, 'normalization_changes': [],
                        'checked': raw.dispatch.checked, 'unresolved': raw.dispatch.unresolved,
                        'checked_objects': raw.dispatch.checked_objects, 'notices': raw.dispatch.notices,
                        'origins': {n: {a: dataclasses.asdict(o) for a, o in areas.items()}
                                    for n, areas in raw.resolved.origins.items()},
                        'skip_hardware': wiki, 'read_only_bytes_unchanged': True, 'cli': cli})
    assert rules == {str(p): sha(p.read_bytes()) for p in rule_paths}, 'rules drift'
    return {'author': 'A/R3作者自审，未委派；独立验收待绑定', 'python': sys.version,
            'rules_and_checker': {'files': rules, 'sha256': digest(rules)},
            'baseline': identity(M / 'baseline.json'),
            'history': {'recovered_93_digest': digest(recovered), 'evidence_45_unchanged': True,
                        'original_receipts_unchanged': True, 'placeholders_26_unchanged': True},
            'template_unit_tests': json.loads((M / 'A_R3_unit_tests.json').read_text()),
            'results': results,
            'not_run': ['Extract CLI/tests', '模型', 'P1–P6', 'runner', '实际恢复/发布', 'GPU']}


def manifests():
    result = []
    for relative in A_NAMES:
        directory = W / relative
        path = directory / '.extraction/current.json'
        manifest = json.loads(path.read_text())
        actual = {p.name for p in directory.glob('*.yaml')}
        assert set(manifest['files']) == actual
        assert 'current.json' not in manifest['files']
        for name, item in manifest['files'].items():
            assert sha((directory / name).read_bytes()) == item['sha256']
            # An altered byte must not inherit the recorded approval.
            assert sha((directory / name).read_bytes() + b' ') != item['sha256']
        acceptance = manifest['acceptance']
        assert acceptance['basis'] == 'manual_dispatch_yaml_migration'
        assert acceptance['runner_p6_receipt'] is False
        assert acceptance['independent_review']['status'] == '待独立验收'
        refs = [manifest['baseline'], acceptance['offline_checks']['record'],
                acceptance['offline_checks']['measurements'], *acceptance['manual_review']['records']]
        for ref in refs:
            assert sha(Path(ref['path']).read_bytes()) == ref['sha256'], ref
        result.append({**identity(path), 'exact_files_and_hashes': True, 'tamper_rejected': True})
    return {'round': 'A/R3', 'independent_acceptance': 'pending', 'results': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checks', action='store_true')
    parser.add_argument('--manifests', action='store_true')
    parser.add_argument('--part', type=int, choices=range(6), help='measurement output page, four tasks each')
    args = parser.parse_args()
    result = manifests() if args.manifests else checks() if args.checks else measurements()
    if args.part is not None:
        result['results'] = result['results'][args.part * 4:(args.part + 1) * 4]
    print(json.dumps(result, ensure_ascii=False, indent=2))
