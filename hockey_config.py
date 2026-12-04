"""Portable paths for the generalized notebooks. No ML imports at module import."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

CLASS_NAMES = ['centerIce', 'faceoff', 'goal', 'goaltender', 'player', 'puck', 'referee']


def env_path(name, default):
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


class ProjectConfig:
    def __init__(self, notebook):
        self.root = env_path('HOCKEY_PROJECT_ROOT', Path(__file__).parent)
        self.data_root = env_path('HOCKEY_DATA_ROOT', self.root)
        self.output_root = env_path('HOCKEY_OUTPUT_ROOT', self.root / 'runs')
        # Input and historical result directories must never become output roots.
        for parent in {self.root, self.data_root}:
            for name in ('SHL', 'YOLO_HOCKEY_DATASET', 'YOLO_Results', 'videos',
                         'clips', 'player_locations', 'ReID_Checkpoints', 'Earlier Scripts and Results'):
                archive = parent / name
                if self.output_root == archive or archive in self.output_root.parents:
                    raise ValueError(f'Choose an output root outside archived inputs: {archive}')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
        self.run_dir = self.output_root / f'{Path(notebook).stem}-{stamp}-{uuid4().hex[:8]}'
        self.run_dir.mkdir(parents=True, exist_ok=False)
        print(f'Inputs: {self.data_root}\nNew outputs: {self.run_dir}')

    def source(self, relative):
        return self.data_root / relative

    def output(self, relative):
        dest = self.run_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    def output_dir(self, relative):
        dest = self.output(relative)
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def input_path(self, variable, default):
        path = env_path(variable, self.source(default))
        if not path.is_file():
            raise FileNotFoundError(f'{variable}: {path}. See README.md for inputs and model downloads.')
        return path

    def detector(self):
        variant = os.environ.get('HOCKEY_YOLO_VARIANT', 'v2')
        if variant not in ('v2', 'v22'):
            raise ValueError('HOCKEY_YOLO_VARIANT must be v2 or v22')
        return str(self.input_path('HOCKEY_YOLO_WEIGHTS', f'YOLO_Results/hockey_model_{variant}/weights/best.pt'))

    def video(self, default):
        return str(self.input_path('HOCKEY_VIDEO', f'videos/{default}.mov'))

    def device(self):
        import torch
        requested = os.environ.get('HOCKEY_DEVICE', 'auto')
        if requested == 'auto':
            return 'cuda:0' if torch.cuda.is_available() else 'cpu'
        if requested == 'cpu' or requested.startswith('cuda:'):
            if requested.startswith('cuda:') and not torch.cuda.is_available():
                raise ValueError('CUDA was requested but is unavailable; set HOCKEY_DEVICE=cpu')
            return requested
        raise ValueError('HOCKEY_DEVICE must be auto, cpu, or cuda:N')

    def dataset_yaml(self, dataset=None):
        """Write an absolute, run-specific YAML; leave the tracked split untouched."""
        dataset = Path(dataset or self.source('YOLO_HOCKEY_DATASET')).resolve()
        for split in ('train', 'val'):
            if not (dataset / 'images' / split).is_dir():
                raise FileNotFoundError(f'Missing dataset images: {dataset / "images" / split}')
        dest = self.output('hockey_data.yaml')
        # JSON strings are valid YAML scalars, including spaces and Windows paths.
        dest.write_text('path: ' + json.dumps(str(dataset)) + '\ntrain: images/train\nval: images/val\n'
                        + 'names: ' + json.dumps(CLASS_NAMES) + '\n', encoding='utf-8')
        return str(dest)
