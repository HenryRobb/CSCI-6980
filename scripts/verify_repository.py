"""Check paired dataset paths; optionally inspect an API tree without downloading data.

Metadata mode checks names and recorded sizes only, never binary contents or Drive parity.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
PAIRS = [('SHL/frames', 'SHL/annotations', 2101),
         ('YOLO_HOCKEY_DATASET/images/train', 'YOLO_HOCKEY_DATASET/labels/train', 1680),
         ('YOLO_HOCKEY_DATASET/images/val', 'YOLO_HOCKEY_DATASET/labels/val', 421)]


def paired_names(paths, images, labels):
    def stems(prefix, suffixes):
        return Counter(str(Path(p).relative_to(prefix).with_suffix('')) for p in paths
                       if Path(p).parent == Path(prefix) and Path(p).suffix.lower() in suffixes)
    im = stems(images, IMAGE_SUFFIXES)
    lab = stems(labels, {'.txt'})
    errors = []
    if not im:
        errors.append(f'No images in {images}')
    if not lab:
        errors.append(f'No labels in {labels}')
    for label, names in [('images', im), ('labels', lab)]:
        duplicates = sorted(k for k, v in names.items() if v > 1)
        if duplicates:
            errors.append(f'Duplicate {label} stems in {images}: {duplicates[:5]}')
    missing, orphan = sorted(im.keys() - lab.keys()), sorted(lab.keys() - im.keys())
    if missing:
        errors.append(f'{images}: {len(missing)} missing annotations, e.g. {missing[:5]}')
    if orphan:
        errors.append(f'{labels}: {len(orphan)} orphan annotations, e.g. {orphan[:5]}')
    return im, lab, errors


def validate_label(text, path, classes=7):
    errors = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue  # Empty annotations are valid negative images.
        try:
            fields = line.split()
            if len(fields) != 5:
                raise ValueError('expected class cx cy width height')
            cls = int(fields[0])
            cx, cy, width, height = map(float, fields[1:])
            if not 0 <= cls < classes:
                raise ValueError(f'class must be 0..{classes - 1}')
            if not all(math.isfinite(x) for x in (cx, cy, width, height)):
                raise ValueError('non-finite coordinate')
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError('coordinates must be normalized and dimensions positive')
        except ValueError as exc:
            errors.append(f'{path}:{line_no}: {exc}')
    return errors


def check_inventory(paths, archive=False):
    errors, reports, names = [], [], []
    for images, labels, expected in PAIRS:
        im, lab, err = paired_names(paths, images, labels)
        errors.extend(err)
        if archive and (sum(im.values()) != expected or sum(lab.values()) != expected):
            errors.append(f'{images}: archived split requires {expected} images and annotations')
        reports.append(f'{images}: {sum(im.values())} images / {sum(lab.values())} annotations')
        names.append(set(im))
    if names[1] & names[2]:
        errors.append(f'Train/val leakage: {len(names[1] & names[2])} shared stems')
    if archive and names[0] != names[1] | names[2]:
        errors.append('YOLO split union differs from SHL frame stems')
    return reports, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('HOCKEY_DATA_ROOT', Path(__file__).resolve().parents[1])))
    parser.add_argument('--tree-json', type=Path, help='GitHub recursive tree JSON; metadata-only checks')
    parser.add_argument('--archive', action='store_true', help='Require original counts, SHL coverage and archived model sizes')
    args = parser.parse_args()
    if args.tree_json:
        tree = json.loads(args.tree_json.read_text(encoding='utf-8'))
        if tree.get('truncated'):
            parser.error('Refusing a truncated tree; fetch a complete inventory')
        paths = {item['path']: item.get('size', 0) for item in tree['tree'] if item['type'] == 'blob'}
        print('METADATA ONLY: checking names and recorded sizes; no file bytes or Drive comparison.')
    else:
        root = args.root.expanduser().resolve()
        paths = {p.relative_to(root).as_posix(): p.stat().st_size
                 for prefix in ('SHL', 'YOLO_HOCKEY_DATASET', 'ReID_Checkpoints')
                 for p in (root / prefix).rglob('*') if p.is_file()}
        for name in ('resnet50_vip_reid.onnx', 'resnet50_vip_reid.onnx.data'):
            if (root / name).is_file():
                paths[name] = (root / name).stat().st_size
    reports, errors = check_inventory(paths, args.archive)
    if not args.tree_json:
        for prefix in ('SHL/annotations', 'YOLO_HOCKEY_DATASET/labels/train', 'YOLO_HOCKEY_DATASET/labels/val'):
            for name in paths:
                if Path(name).parent == Path(prefix) and name.endswith('.txt'):
                    errors.extend(validate_label((root / name).read_text(encoding='utf-8'), name))
    if args.archive:
        expected = {f'ReID_Checkpoints/resnet50_vip_reid_v1_epoch_{i}.pt': 100591651 for i in range(1, 9)}
        expected.update({'resnet50_vip_reid.onnx': 258051, 'resnet50_vip_reid.onnx.data': 98172928})
        for name, size in expected.items():
            if paths.get(name) != size:
                errors.append(f'Missing or unexpected archived file size: {name} (expected {size} bytes)')
    for report in reports:
        print(report)
    for error in errors[:50]:
        print('ERROR: ' + error, file=sys.stderr)
    if len(errors) > 50:
        print(f'... {len(errors)} errors total', file=sys.stderr)
    print(f'{"FAIL" if errors else "PASS"}: dataset integrity checks; release weights require download_models.py --check.')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
