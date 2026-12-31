"""Offline format checks and deterministic ZIP writer for FOR-wood v2."""
import csv
from collections import defaultdict
import hashlib
import io
import math
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def need(condition, message):
    if not condition:
        raise ValueError(message)


def check(payload, field, trees):
    rows = csv.reader(io.StringIO(payload.decode('utf-8-sig')))
    need(next(rows, None) == ['TreeID', 'Z', field], 'Unexpected header')
    seen = defaultdict(list)
    for row in rows:
        need(len(row) == 3, 'Unexpected number of columns')
        key, height, prediction = row
        need(key in trees, 'Unexpected test tree')
        z, d = float(height), float(prediction)
        need(math.isfinite(d) and math.isfinite(z) and z >= 0 and d > 0, 'Invalid value')
        profile = seen[key]
        need(not profile or z > profile[-1], 'Heights are not strictly increasing')
        if field == 'D':
            # This implementation writes the full scoring grid, without gaps.
            expected = (0.6, 1.3)[len(profile)] if len(profile) < 2 else float(len(profile))
            need(z == expected, 'Missing diameter grid position')
        else:
            need(d == len(profile) + 1, 'Incorrect whorl number')
        profile.append(z)
    need(set(seen) == trees, 'Missing test tree')
    if field == 'D':
        need(all(p[-1] >= 2 for p in seen.values()), 'Truncated diameter profile')
    return sum(map(len, seen.values()))


def main(data):
    with data.open('rb') as fp:
        need(hashlib.file_digest(fp, 'md5').hexdigest() == 'cb5f0fae16ed0824f964c35e7c91cd70',
             'Original FOR-wood v2 archive required')
    with zipfile.ZipFile(data) as archive:
        records = [Path(n) for n in archive.namelist() if n.lower().endswith('.laz')]
        trees = {n.stem for n in records if 'test' in n.parts}
        train = {n.stem for n in records if 'train' in n.parts}
        need(len(train) == 189 and trees and not train.intersection(trees), 'Invalid split')
        need(len(records) == len(train) + len(trees), 'Repeated or unassigned point cloud')
    target = ROOT / 'FOR-wood.zip'
    parts = {}
    for path, field in [('diam/stem_references.csv', 'D'),
                        ('whorl/branch_references.csv', 'whorl_number')]:
        file = ROOT / path
        parts[file.name] = file.read_bytes()
        print(file.name, check(parts[file.name], field, trees), 'rows')
    with zipfile.ZipFile(target, 'w') as out:
        for name, data in parts.items():
            out.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as archive:
        need(archive.testzip() is None and set(archive.namelist()) == set(parts), 'Invalid ZIP')
        for name, data in parts.items():
            need(archive.read(name) == data, 'Unexpected file content')
    print(len(trees), 'test trees checked in both tasks')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'forest.zip')
