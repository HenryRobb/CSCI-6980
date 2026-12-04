"""Download release weights to notebook paths, verifying byte size and SHA-256."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_manifest():
    return json.loads((Path(__file__).with_name('model_assets.json')).read_text(encoding='utf-8'))['assets']


def verify(path, asset):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != asset['size_bytes']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == asset['sha256']


def download(asset, root, force=False, opener=urlopen):
    target = Path(root) / asset['destination']
    if verify(target, asset):
        return 'already verified'
    if target.exists() and not force:
        raise ValueError(f'{target} exists but fails verification; inspect it or use --force')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + '.', suffix='.part', delete=False) as out:
            temporary = Path(out.name)
            with opener(asset['url'], timeout=120) as response:
                received = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > asset['size_bytes']:
                        raise ValueError(f'Oversized response for {asset["release_file"]}')
                    out.write(chunk)
        if not verify(temporary, asset):
            raise ValueError(f'Size or SHA-256 mismatch for {asset["release_file"]}')
        temporary.replace(target)
        return 'downloaded and verified'
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('HOCKEY_DATA_ROOT', REPO_ROOT)))
    parser.add_argument('--variant', choices=['v2', 'v22', 'all'], default='v2')
    parser.add_argument('--checkpoint', choices=['best', 'last', 'both'], default='best')
    parser.add_argument('--check', action='store_true', help='Verify existing files without network access')
    parser.add_argument('--list', action='store_true', help='Print the full release-to-local mapping without downloading')
    parser.add_argument('--force', action='store_true', help='Replace existing files that fail verification')
    args = parser.parse_args()
    assets = load_manifest()
    if args.list:
        print(json.dumps(assets, indent=2))
        return 0
    failures = []
    for asset in assets:
        if args.variant not in ('all', asset['variant']) or args.checkpoint not in ('both', asset['checkpoint']):
            continue
        try:
            if args.check:
                if not verify(args.root / asset['destination'], asset):
                    raise ValueError(f'Missing or invalid: {asset["destination"]}')
                status = 'verified'
            else:
                status = download(asset, args.root.expanduser().resolve(), args.force)
            print(f'{asset["release_file"]} -> {asset["destination"]}: {status}')
        except (OSError, ValueError) as exc:
            failures.append(str(exc))
    for error in failures:
        print(error, file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
