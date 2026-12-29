from pathlib import Path
import argparse
import csv
import json
import shutil
from collections import Counter
import yaml


def manifest(root):
    with (root / 'manifest.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def config(root, directory):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    rows = manifest(root)
    names = yaml.safe_load((root / 'data.yaml').read_text())['names']
    for split in ('train', 'val', 'test'):
        images = [root / 'images' / r['image'] for r in rows if r['split'] == split]
        if not images or not all(p.is_file() for p in images):
            raise ValueError(f'Invalid split: {split}')
        (directory / f'{split}.txt').write_text(''.join(f'{p.as_posix()}\n' for p in images))
    path = directory / 'data.yaml'
    path.write_text(yaml.safe_dump({
        'path': root.as_posix(), 'names': names,
        **{s: (directory / f'{s}.txt').as_posix() for s in ('train', 'val', 'test')}
    }, sort_keys=False))
    return path


def rewrite_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_v2(source, dest):
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if dest == source or dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError('Use a separate destination directory.')
    if dest.exists():
        raise FileExistsError(f'{dest} already exists. Choose a new directory.')
    shutil.copytree(source, dest)
    a = dest / 'labels/18322017_12ee58339c9e.txt'
    lines = a.read_text().splitlines()
    parts = lines[2].split()
    assert parts[0] == '19', 'Unexpected source label'
    parts[0] = '21'
    lines[2] = ' '.join(parts)
    a.write_text('\n'.join(lines) + '\n')

    b = dest / 'labels/18322004_a96a66464c95.txt'
    assert len(b.read_text().splitlines()) == 1 and b.read_text().split()[0] == '19'
    b.write_text('')  # P is dry cleaning, outside the project's class list.

    rows = manifest(dest)
    counts = {s: Counter() for s in ('train', 'val', 'test')}
    support = {i: set() for i in range(28)}
    for row in rows:
        labels = (dest / 'labels' / Path(row['image']).with_suffix('.txt')).read_text().splitlines()
        ids = [int(l.split()[0]) for l in labels if l.strip()]
        row['boxes'] = len(ids)
        row['classes'] = ' '.join(map(str, sorted(set(ids))))
        counts[row['split']].update(ids)
        for i in ids:
            support[i].add(row['source'])
    rewrite_csv(dest / 'manifest.csv', rows)
    names = yaml.safe_load((dest / 'data.yaml').read_text())['names']
    rewrite_csv(dest / 'class_counts.csv', [
        {'yolo_id': i, 'lecturer_id': i + 1, 'name': names[i],
         'boxes': sum(c[i] for c in counts.values()), 'sources': len(support[i]),
         **{s: c[i] for s, c in counts.items()}} for i in range(28)
    ])
    summary = json.loads((dest / 'summary.json').read_text())
    summary['objects'] = sum(sum(c.values()) for c in counts.values())
    summary['observed_classes'] = sum(bool(v) for v in support.values())
    summary['revision'] = 'v2: two training labels corrected; splits unchanged'
    (dest / 'summary.json').write_text(json.dumps(summary, indent=2))
    (dest / 'corrections_v2.json').write_text(json.dumps([
        {'image': a.with_suffix('.jpg').name, 'line': 3, 'old_id': 19, 'new_id': 21,
         'reason': 'Iron with three dots'},
        {'image': b.with_suffix('.jpg').name, 'line': 1, 'old_id': 19, 'new_id': None,
         'reason': 'Dry-clean P outside class list; retained as background'}
    ], indent=2))
    print(f'Dataset v2: {summary["images"]} images, {summary["objects"]} boxes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    prepare_v2(args.source, args.dest)
