"""Run both FOR-wood v2 estimators locally. No network or submission calls."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MD5 = 'cb5f0fae16ed0824f964c35e7c91cd70'


def command(script, *args):
    subprocess.run([sys.executable, '-B', str(ROOT / script), *map(str, args)],
                   cwd=ROOT, check=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', type=Path, default=ROOT / 'forest.zip')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--preview', action='store_true',
                        help='Check training data only. Does not create a submission.')
    args = parser.parse_args()
    data = args.archive.resolve(strict=True)
    if args.workers < 1:
        parser.error('Use a positive worker count.')
    if not args.preview:
        with data.open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() != MD5:
                parser.error('Use the original unmodified Zenodo v2 archive.')
    workers = ['--workers', args.workers]
    def branches():
        command('whorl/whorl.py', data, *workers, '--validate')
        if not args.preview:
            command('whorl/whorl.py', data, *workers)
    with ThreadPoolExecutor(2) as pool:
        branch_job = pool.submit(branches)
        command('diam/estimate.py', data, *workers, *(['--sample'] if args.preview else []))
        branch_job.result()
    if not args.preview:
        command('verify_bundle.py', data)
        print('Validated prediction archive:', ROOT / 'FOR-wood.zip')


if __name__ == '__main__':
    run()
