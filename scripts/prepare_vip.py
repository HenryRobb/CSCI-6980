"""Copy personnel-level VIP-HTD sequences without modifying the upstream clone."""
import argparse
import json
from pathlib import Path
import shutil


def validate_sequence(sequence):
    gt = sequence / 'gt' / 'gt.txt'
    images = sequence / 'img1'
    if not gt.is_file() or not images.is_dir():
        raise ValueError(f'{sequence}: expected gt/gt.txt and img1/')
    count = 0
    for line_no, line in enumerate(gt.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(',')
        if len(fields) < 6:
            raise ValueError(f'{gt}:{line_no}: expected MOT-format frame,id,left,top,width,height')
        frame = int(fields[0])
        if not (images / f'{frame:06d}.jpg').is_file():
            raise ValueError(f'{sequence}: missing frame {frame:06d}.jpg referenced by annotations')
        count += 1
    if count == 0:
        raise ValueError(f'{gt}: no annotations')
    return count


def prepare(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    personnel = source / 'personnel-level-format'
    sequences, names = [], set()
    # Validate every input before creating output, and reject duplicate clip names.
    for split in ('train', 'validation', 'test'):
        split_dir = personnel / split
        if not split_dir.is_dir():
            raise ValueError(f'Missing upstream split: {split_dir}')
        clips = sorted(p for p in split_dir.iterdir() if p.is_dir())
        if not clips:
            raise ValueError(f'Empty upstream split: {split_dir}')
        for clip in clips:
            if clip.name in names:
                raise ValueError(f'Duplicate clip across splits: {clip.name}')
            names.add(clip.name)
            sequences.append((split, clip, validate_sequence(clip)))
    if source == destination or source in destination.parents:
        raise ValueError('Destination must be outside the upstream clone')
    destination.mkdir(parents=True, exist_ok=False)
    provenance = []
    for split, clip, count in sequences:
        shutil.copytree(clip, destination / clip.name)
        provenance.append({'clip': clip.name, 'upstream_split': split, 'annotations': count})
    (destination / 'source_sequences.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='VIP-HTD clone root')
    parser.add_argument('--destination', type=Path, required=True, help='A new flattened sequence folder')
    args = parser.parse_args()
    result = prepare(args.source, args.destination)
    print(f'Prepared {len(result)} sequences at {args.destination.resolve()}')


if __name__ == '__main__':
    main()
