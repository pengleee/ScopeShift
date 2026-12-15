"""Compare regenerated analysis outputs with the committed ones (used by reproduce.sh).

    python tools/compare_outputs.py <committed checkout> <regenerated copy>

Paper tables, numbers and figures must be byte-identical. Result JSON files are
compared value by value: numbers may differ by floating-point rounding across
platforms (at most 1e-12 here), everything else must be equal.
"""
import json
import math
import pathlib
import sys

TOLERANCE = 1e-12
TABLES = {
    'Table 2': ['table_primary_raw.tex', 'table_primary_chat.tex'],
    'Table 3': ['table_controls_raw.tex', 'table_controls_chat.tex'],
    'Table 4': ['table_status_primary.tex'],
}


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out['structure'].append(path)
        for key in set(a) & set(b):
            walk(a[key], b[key], f'{path}/{key}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out['structure'].append(path)
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{path}[{i}]', out)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            out['structure'].append(path)
        elif not (math.isclose(a, b, rel_tol=0, abs_tol=TOLERANCE) or (math.isnan(a) and math.isnan(b))):
            out['numbers'].append((path, a, b))
        elif a != b:
            out['rounding'] = max(out['rounding'], abs(a - b))
    elif a != b:
        out['structure'].append(path)


def main(committed, regenerated):
    committed, regenerated = pathlib.Path(committed), pathlib.Path(regenerated)
    ok = True
    if (committed / 'manuscript' / 'generated').is_dir():
        print('## Tables and figures (byte-identical required)')
        generated = sorted(p.name for p in (committed / 'manuscript' / 'generated').iterdir())
        same = {name: (committed / 'manuscript/generated' / name).read_bytes() == (regenerated / 'manuscript/generated' / name).read_bytes()
                for name in generated}
        for label, files in TABLES.items():
            good = all(same[f] for f in files)
            ok &= good
            print(f"- {label} ({', '.join(files)}): {'identical' if good else 'DIFFERENT'}")
        for name in generated:
            if name.startswith('fig_'):
                ok &= same[name]
                print(f"- {name}: {'identical' if same[name] else 'DIFFERENT'}")
        others = [n for n in generated if not n.startswith('fig_') and not any(n in f for f in TABLES.values())]
        bad = [n for n in others if not same[n]]
        ok &= not bad
        print(f"- other generated files ({len(others)}, including numbers.tex): {'identical' if not bad else 'DIFFERENT: ' + ', '.join(bad)}")
    else:
        print('## Tables and figures: not committed in this repository; regenerated in',
              regenerated / 'manuscript' / 'generated')
    print('\n## Analysis results (study/results)')
    for path in sorted((committed / 'study' / 'results').glob('*.json')):
        new = regenerated / 'study' / 'results' / path.name
        out = {'structure': [], 'numbers': [], 'rounding': 0.0}
        walk(json.loads(path.read_text()), json.loads(new.read_text()), '', out)
        good = not out['structure'] and not out['numbers']
        ok &= good
        note = 'byte-identical' if path.read_bytes() == new.read_bytes() else f"equal up to rounding (max |diff| {out['rounding']:.1e})"
        print(f"- {path.name}: {note if good else 'DIFFERENT: ' + str((out['structure'] + out['numbers'])[:3])}")
    for path in sorted((committed / 'study' / 'results').glob('*.md')):
        good = path.read_bytes() == (regenerated / 'study' / 'results' / path.name).read_bytes()
        ok &= good
        print(f"- {path.name}: {'identical' if good else 'DIFFERENT'}")
    print('\nPASS' if ok else '\nFAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
