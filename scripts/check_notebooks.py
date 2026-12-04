"""Check generalized notebook Python syntax and portability without ML dependencies."""
import ast
import json
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    failures, cells = [], 0
    notebooks = sorted(root.glob('*.ipynb')) + sorted((root / 'Earlier Scripts and Results').glob('*.ipynb'))
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding='utf-8'))
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] != 'code':
                continue
            cells += 1
            source = ''.join(cell['source'])
            try:
                ast.parse(source, filename=f'{path.name}:cell{index}')
            except SyntaxError as exc:
                failures.append(str(exc))
            for forbidden in ('/content/drive', '/content/player_data', 'from google.colab', '!pip ', '--ignore-requires-python'):
                if forbidden in source:
                    failures.append(f'{path.name}:cell{index}: nonportable setup {forbidden!r}')
            if cell.get('outputs') or cell.get('execution_count') is not None:
                failures.append(f'{path.name}:cell{index}: stale execution output')
    for error in failures:
        print(error, file=sys.stderr)
    print(f'{len(notebooks)} notebooks / {cells} code cells: {len(failures)} source-check failures')
    print('This checks source syntax and setup only; it does not execute models or validate results.')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
