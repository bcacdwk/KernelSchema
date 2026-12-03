"""Read-only A/R4 recheck; reuse R3 history/raw/preview/CLI checks, emit one JSON.

Run from the repository root. No Extract, model, stage runner or GPU invocation.
Install the reviewed output and current-manifest patches with apply_patch.
"""
import json
from pathlib import Path
import re
import sys

import A_R3_check as a


def rules():
    paths = {Path('schema_docs/0.common.md'), Path('schema_template/check_yaml.py'),
             Path(__file__), a.M / 'A_R3_check.py',
             *Path('schema_template').rglob('README.md'),
             *Path('schema_template/tools').rglob('*.py'),
             *(p for p in Path('schema_template/tools/tests/fixtures').rglob('*') if p.is_file())}
    return {str(p.resolve().relative_to(Path.cwd())): a.sha(p.read_bytes()) for p in sorted(paths)}


def checks():
    identity = rules()
    unit = a.run([sys.executable, '-B', '-m', 'unittest', 'discover',
                  '-s', 'schema_template/tools/tests', '-t', 'schema_template', '-q'])
    unit['passed'] = int(re.search(r'Ran (\d+) tests', unit['output'])[1])
    report = a.checks()
    report.update(round='A/R4', author='A/R4作者自审，直接apply_patch、未委派；待独立验收',
                  template_unit_tests=unit,
                  rules_and_checker={'files': identity, 'sha256': a.digest(identity)})
    prior = {r['directory']: r for r in json.loads((a.M / 'A_R3_measurements.json').read_text())['results']}
    crosswalk = json.loads((a.M / 'A_R3_fact_crosswalk.json').read_text())['tasks']
    for r in report['results']:
        directory = Path(r['directory'])
        index = a.read_dispatch(directory / 'dispatch.yaml')
        assert index.source_sha256 == r['files']['dispatch.yaml']['sha256']
        measures = a.validate_dispatch_structure(index)
        groups = {'ordinary_field': [m for m in measures if m.kind == 'field' and m.path != 'dispatch.yaml.scope'],
                  'scope': [m for m in measures if m.path == 'dispatch.yaml.scope'],
                  'entry': [m for m in measures if m.kind == 'entry']}
        r['measurement'] = {'R3': prior[r['directory']]['current_yaml'],
                            'R4': a.physical(index.source.encode()),
                            'decoded_characters': sum(m.characters for m in measures if m.kind == 'field'),
                            'maxima': {k: {'characters': max(m.characters for m in v),
                                           'lines': max(m.lines for m in v)} for k, v in groups.items() if v}}
        r['checked_objects'] = len(r['checked_objects'])
        r['origins'] = {n: {area: o for area, o in areas.items() if o['provider'] != n}
                        for n, areas in r['origins'].items() if any(o['provider'] != n for o in areas.values())}
        names = index.document.value.get('variants', {})
        destinations = crosswalk[directory.name]['old_heading_to_current_variants'].values()
        assert set(names) == {name for items in destinations for name in items}
        r['variants'] = len(names)
        r['facts'] = [a.identity(p) for p in a.facts_for(directory)]
        r['facts'].append(a.identity(a.M / 'facts/A_R4_refinement.md'))
    report['budget'] = {'ordinary_field': a.DISPATCH_FIELD_LIMIT, 'scope': a.DISPATCH_SCOPE_LIMIT,
                        'entry': a.DISPATCH_ENTRY_LIMIT, 'variants_soft': 12, 'total_soft': 10000}
    baseline = json.loads((a.M / 'baseline.json').read_text())
    all_indices = [d / 'dispatch.yaml' for d in a.EXAMPLES]
    all_indices += [Path(p).with_suffix('.yaml') for p in baseline['preimage_files'] if p.endswith('/dispatch.md')]
    report['index_totals'] = {'A13_R3': sum(r['measurement']['R3']['unicode_characters'] for r in report['results']),
                             'A13_R4': sum(r['measurement']['R4']['unicode_characters'] for r in report['results']),
                             'all22_observed': sum(len(p.read_text()) for p in all_indices)}
    assert identity == rules(), 'rules drift during checks'
    return report


if __name__ == '__main__':
    print(json.dumps(checks(), ensure_ascii=False, indent=2))
