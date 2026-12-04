# CSCI-6980 — Generalized Hockey Research Workflows

This branch adapts Henry Robb's hockey computer vision master's project for independent use: configurable paths and inputs, CPU/CUDA selection, reproducible setup instructions, verified model downloads, and separate output directories. It retains the archived datasets, annotations, checkpoints, videos, metrics and historical training argument files.

**For Henry's original research code and saved notebook outputs, read [`main`](https://github.com/HenryRobb/CSCI-6980/tree/main).** Its [README](https://github.com/HenryRobb/CSCI-6980/blob/main/README.md) explains the research, experiments, artifacts, metric and preservation status. This is a separate adaptation branch; it is not intended to merge back into that archive.

The portability changes do not establish end-to-end ML reproducibility. See [verification status](docs/VERIFICATION.md) for what was actually tested and what still requires data, model execution and suitable hardware.

## 1. Get this branch

```bash
git clone --branch generalized --single-branch https://github.com/HenryRobb/CSCI-6980.git
cd CSCI-6980
```

The repository contains substantial binary research material, including images, videos and eight approximately 100 MB ReID checkpoints. Allow several GB for a full checkout, environments, model downloads and new outputs. VIP-HTD retraining needs additional space for its separate upstream clone and prepared data.

For an existing clone, preserve any local edits before switching:

```bash
git fetch origin
git switch generalized
```

## 2. Create a notebook environment

Use **Python 3.11** as the recommended baseline (BoxMOT 17 supports Python 3.9–3.12; the selected combined dependencies require newer Python than the lower end of that range). No notebook installs or downgrades packages automatically.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name hockey-generalized --display-name "Hockey generalized"
python -m jupyter lab
```

On Windows activate with `.venv\Scripts\Activate.ps1` in PowerShell. Select the **Hockey generalized** kernel in Jupyter. Install packages into the same environment used by that kernel.

The manifests pin the project's direct dependencies. They are a new baseline, **not a recovered historical lockfile**, and installation/resolution and full ML execution were not performed in the audit environment. Keep the result of `python -m pip freeze` with each experiment after installation succeeds.

- [`requirements-common.txt`](requirements-common.txt): detector/tracker, PyTorch/torchvision, data, plotting, ReID training, ONNX export and notebook dependencies.
- [`requirements.txt`](requirements.txt): common dependencies plus **CPU ONNX Runtime**, suitable for CPU/macOS use.
- [`requirements-gpu.txt`](requirements-gpu.txt): common dependencies plus **NVIDIA ONNX Runtime GPU**. Use a separate environment and a PyTorch build matching the CUDA/driver installation. Do not install both Runtime variants into one environment.

PyTorch 2.10.0/torchvision 0.25.0 are pinned to the versions visible in a saved detector setup log. Install the matching platform build using the [official PyTorch instructions](https://pytorch.org/get-started/locally/) before the rest of the manifest if necessary. A Linux CPU-only build can be selected through PyTorch's CPU wheel index. A successful package install alone does not prove GPU provider compatibility. NumPy 1.26.4 and OpenCV 4.11 are paired to avoid mixing NumPy 1.x with newer OpenCV wheels that require NumPy 2.

Video conversion cells in the older notebooks call `ffmpeg`, which must be installed separately and available on the system path. OpenCV must have a usable video decoder/encoder. The notebook source checker and repository utilities use only the Python standard library.

## 3. Check data and restore detector weights

Run from the checkout root:

```bash
python scripts/check_notebooks.py
python -m unittest discover -s tests -v
python scripts/verify_repository.py --archive
python scripts/download_models.py --list
python scripts/download_models.py
python scripts/download_models.py --check
```

The default download is **v2 best**, the detector selected by the original later tracking notebooks. To get v22 instead, or all four assets:

```bash
python scripts/download_models.py --variant v22
python scripts/download_models.py --variant all --checkpoint both
python scripts/download_models.py --variant all --checkpoint both --check
```

The downloader streams into a temporary file, checks exact bytes and SHA-256, and only then publishes the checkpoint at its destination. Already valid files are reused without network access. An existing file that fails verification is preserved unless `--force` is explicitly supplied. A failed/incomplete download never replaces the destination. `--check` and `--list` make no network requests.

The authoritative mapping is [`scripts/model_assets.json`](scripts/model_assets.json), recorded from the [`v1.0-assets` release](https://github.com/HenryRobb/CSCI-6980/releases/tag/v1.0-assets):

| Release filename | Exact bytes | Local destination |
| --- | ---: | --- |
| `v2_best.pt` | 155,775,197 | `YOLO_Results/hockey_model_v2/weights/best.pt` |
| `v2_last.pt` | 155,775,197 | `YOLO_Results/hockey_model_v2/weights/last.pt` |
| `v22_best.pt` | 155,778,781 | `YOLO_Results/hockey_model_v22/weights/best.pt` |
| `v22_last.pt` | 155,778,781 | `YOLO_Results/hockey_model_v22/weights/last.pt` |

Published SHA-256 values are identical for `best`/`last` within each variant. The manifest records this observation rather than inventing distinct digests. The audit inspected metadata; downloading real release files remains an execution-time verification step.

The original YOLO nano weights, eight custom ReID epoch files, and the two-file custom ONNX export are already tracked. Pretrained OSNet/ResNet50 ReID backbones may be acquired by BoxMOT when first used; provide a local file via `HOCKEY_REID_WEIGHTS` for offline use. Ultralytics and torchvision may also download base pretrained weights during training.

`verify_repository.py` checks matching image/label stems, duplicate stems, missing/orphan annotations, train/validation leakage, and label class/normalized-coordinate format. `--archive` additionally requires the original counts (2,101 SHL; 1,680 train; 421 val), SHL coverage, and archived checkpoint/ONNX sizes. Omit `--archive` for a new dataset with different counts; its label map must still match the seven-class configuration unless you also adapt the code/YAML. File sizes do not prove model loadability or Drive binary equality.

To inspect repository paths without downloading image/video bytes, pass a saved complete GitHub recursive tree JSON:

```bash
python scripts/verify_repository.py --tree-json /absolute/path/to/tree.json --archive
```

That mode explicitly reports **metadata only** and cannot parse annotation contents or validate binaries. It refuses a truncated API tree.

## 4. Configure inputs and output locations

All 18 notebooks begin with the same root-discovery approach and `ProjectConfig`. They search the kernel's working directory and parents for `hockey_config.py`. If the kernel starts elsewhere, set `HOCKEY_PROJECT_ROOT` before running the first setup cell.

Set environment variables before starting Jupyter, or in a separate first notebook cell **before** the configuration cell:

```python
import os
os.environ["HOCKEY_PROJECT_ROOT"] = "/absolute/path/to/CSCI-6980"
os.environ["HOCKEY_DEVICE"] = "cpu"
# Optional data mirror with the same relative directory layout:
# os.environ["HOCKEY_DATA_ROOT"] = "/absolute/path/to/research-inputs"
# Optional output location:
# os.environ["HOCKEY_OUTPUT_ROOT"] = "/absolute/path/to/new-experiments"
```

A full checkout needs no path settings when Jupyter starts in the checkout. Paths with spaces are supported. Use absolute paths for explicit file overrides; the input mirror should keep folders such as `videos/`, `player_locations/`, `SHL/`, `YOLO_HOCKEY_DATASET/`, `ReID_Checkpoints/`, and the ONNX pair in their original relative locations.

| Variable | Default / purpose |
| --- | --- |
| `HOCKEY_PROJECT_ROOT` | Code checkout containing `hockey_config.py`; automatically discovered from the working directory. |
| `HOCKEY_DATA_ROOT` | Input/artifact root; defaults to the code checkout. The verifier and downloader also honor it, or accept `--root`. |
| `HOCKEY_OUTPUT_ROOT` | New output root; defaults to `<checkout>/runs`. Each notebook setup creates a unique timestamped run directory. Archived input/result directories are rejected as output roots. |
| `HOCKEY_DEVICE` | `auto`, `cpu`, or `cuda:N`. Auto chooses CUDA if PyTorch detects it, otherwise CPU. MPS is not selected by this workflow. |
| `HOCKEY_YOLO_VARIANT` | `v2` by default; `v22` selects that variant's `best.pt`. |
| `HOCKEY_YOLO_WEIGHTS` | Explicit detector file overriding the selected release variant. |
| `HOCKEY_VIDEO` | Full input video path, including extension; defaults to `videos/tom_annotated.mov` in later tracking notebooks and `videos/sample.mov` in the local BoT-SORT example. |
| `HOCKEY_REID_WEIGHTS` | Alternate pretrained ReID file for the non-custom appearance trackers. Defaults to each notebook's original selected backbone. |
| `HOCKEY_CUSTOM_REID` | Explicit custom ONNX file; defaults to the tracked `resnet50_vip_reid.onnx`. Its archived default requires the `.onnx.data` companion. A new embedded-tensor ONNX export may be a single file. |
| `HOCKEY_TRACKER_CONFIG` | Alternate BoxMOT YAML; defaults to a per-run generated tracker configuration. Use the BoxMOT `parameter: {default: value}` structure. |
| `HOCKEY_CLASSES` | Comma-separated detector classes; default `3,4,6` (goaltender, player, referee). |
| `HOCKEY_CONFIDENCE`, `HOCKEY_IOU` | Override detector thresholds; otherwise each tracker notebook retains its original prediction thresholds. |
| `HOCKEY_GT_CSV`, `HOCKEY_TRACKER_CSV` | Evaluation inputs; default to archived `tom_annotated_coords.csv` and custom stitched trajectory CSV. `HOCKEY_TRACKER_CSV` also controls analytics input. |
| `HOCKEY_PLAYERS` | Evaluation ground-truth column names, default `H1,H2,H3,V1,V2,V3`. |
| `HOCKEY_PIXEL_THRESHOLD` | Matching radius for Custom_MOTA; default 50 pixels. |
| `HOCKEY_EPOCHS`, `HOCKEY_BATCH_SIZE` | Training overrides. Detector defaults: 100 epochs, batch 8. ReID defaults: 8 epochs, batch 128. |
| `HOCKEY_IMAGE_SIZE`, `HOCKEY_BASE_MODEL`, `HOCKEY_RUN_NAME` | Detector training defaults: 1280, `yolov8m.pt`, `hockey_model_v2`. |
| `HOCKEY_VIP_SOURCE`, `HOCKEY_VIP_DATA`, `HOCKEY_VIP_ZIP` | Upstream VIP-HTD clone, prepared flattened sequence directory, and optional ZIP creation (`1` enables it). See the guide. |
| `HOCKEY_REID_CHECKPOINT` | State dictionary to export; default `ReID_Checkpoints/resnet50_vip_reid_v1_epoch_8.pt`. |
| `HOCKEY_RINK_IMAGE`, `HOCKEY_CALIBRATION` | Analytics rink template and JSON camera/template point correspondences. See calibration format below. |
| `HOCKEY_RINK_LENGTH`, `HOCKEY_RINK_WIDTH`, `HOCKEY_VIDEO_FPS` | Analytics physical dimensions/frame rate; defaults 200 feet, 85 feet, 30 FPS. |

The training/formatting notebooks write a run-specific YAML with an absolute dataset root. The checked-in `YOLO_HOCKEY_DATASET/hockey_data.yaml` has relative image paths and no personal root; pass it by absolute filename if using it directly with Ultralytics. Saved `YOLO_Results/*/args.yaml` files remain untouched historical logs, not portable launch configurations.

## 5. Pick a workflow

### Evaluate saved trajectories without model execution

Open `MOTA_calculator.ipynb` and run top to bottom. By default it reads the archived ground truth and stitched custom tracker CSV, prints the table, and writes `evaluation.csv` to its unique run directory. To evaluate a new tracking run, set `HOCKEY_TRACKER_CSV` to that run's output and adjust player columns/radius as appropriate.

The CSV schema for ground truth includes `Ses-Frm` strings containing a session/frame tuple and player coordinate tuples; tracker CSVs need `Frame,ID,X_Coordinate,Y_Coordinate`. Frame numbering in the later tracking workflow begins at **1**. The earlier tracking notebook uses a different schema and zero-based frame indices; convert explicitly before using its output in this evaluator.

The score is project-specific **Custom_MOTA**: `1 - (misses + ID switches)/annotated player frames`, averaged per player. It does not count false positives or impose global one-to-one matching. It should not be reported as standard MOTChallenge MOTA.

### Run tracking with an archived detector

1. Restore v2 best using the downloader.
2. Choose `HOCKEY_DEVICE`, `HOCKEY_VIDEO`, detector variant/weights and optionally ReID/tracker settings.
3. Open one tracker notebook, run its setup, then execute top to bottom.
4. Use the printed run directory to locate `videos/` and `player_locations/` outputs.
5. For new evaluation, set `HOCKEY_TRACKER_CSV` in the evaluator to the new CSV.

| Notebook | Implementation |
| --- | --- |
| `YOLO_Tracking_ByteTrack.ipynb` | Motion-only ByteTrack baseline. |
| `YOLO_Tracking_BoTSORT.ipynb` | BoT-SORT with pretrained ReID weights. |
| `Local_YOLO_Tracking_BoTSORT.ipynb` | Local sample-video BoT-SORT example using the same portable configuration. |
| `YOLO_Tracking_StrongSORT.ipynb` | StrongSORT with appearance features. |
| `YOLO_Tracking_HybridSORT.ipynb` | HybridSORT with appearance features. |
| `YOLO_Tracking_DeepSORT.ipynb` | Deep **OC**-SORT (filename retained for historical correspondence). |
| `YOLO_customreid_Tracking_BoTSORT.ipynb` | Archived or new custom ONNX ReID, then stitching/orphan/proxy postprocessing and final CSV/video. |

For CPU, half precision is disabled. The custom ONNX path uses float32. OpenCV now fails early on unavailable videos, invalid dimensions/frame rate or unavailable output writers; Deep OC-SORT preserves frame advancement when a frame has no valid detections. Track row parsing follows BoxMOT's `x1,y1,x2,y2,id,confidence,class,det_index` order.

### Train a detector

Reuse the checked-in split and run `YOLO_Training.ipynb`. It writes new training artifacts under its run directory and leaves `YOLO_Results/` untouched. Choose batch/image size for your memory budget. Batch 8 is the portable default aligned with the saved v2 argument file; the original training notebook on `main` requests batch 32, associated with the v22 configuration. Those are different runs.

`HockeyAIFormatter.ipynb` is optional for a **new** split. It sorts source filenames before its seeded 80/20 split and writes a new dataset under the run directory. It never replaces the checked-in split. To train on its result, set `HOCKEY_DATA_ROOT` to the formatter's run directory, which contains the new `YOLO_HOCKEY_DATASET/`; other input paths then require explicit overrides or an appropriate input mirror. A regenerated split need not match the historical unsorted split.

### Train/export custom ReID

Follow the [VIP-HTD guide](vip_htd_re_id_setup_reproduction_guide.md): acquire upstream data → `VipToZip.ipynb` or `scripts/prepare_vip.py` → set `HOCKEY_VIP_DATA` → `reid_model_training.ipynb` → set `HOCKEY_REID_CHECKPOINT` → `format_custom_reid.ipynb` → set `HOCKEY_CUSTOM_REID` → custom BoT-SORT.

Training persists a sorted/seeded clip split manifest, saves checkpoints under its new run directory, and uses a portable zero-worker DataLoader. The export notebook derives classifier/embedding dimensions from the checkpoint and validates new ONNX output against PyTorch at batch sizes 1 and 2 when executed. These ML checks are provided in the notebook; they were not executed in this audit.

### Rink analytics and plots

`Hockey_Analytics.ipynb` reads a tracker CSV and template, projects skate positions with a homography, estimates distance/speed, and writes a visualization and `analytics.csv` to its run directory. The archived calibration applies to the original view. For new video, supply `HOCKEY_CALIBRATION` as a JSON file containing four corresponding points in each coordinate system:

```json
{
  "source_points": [[700,110],[1876,50],[6,706],[1826,1072]],
  "destination_points": [[1996,4],[1992,842],[1296,4],[1310,842]]
}
```

Those example values are the historical calibration, not a universal mapping. Set verified video FPS and rink dimensions. Estimates still depend on camera geometry, tracking jitter and the method's average pixel-to-foot scaling; they are not calibrated sports measurements for arbitrary broadcasts.

`Result_Graphs.ipynb` plots the original manually entered summary tables and writes graphics under its run directory. It does **not** discover/recalculate scores for new experiments. The three notebooks under `Earlier Scripts and Results/` have portable setup/output paths but remain exploratory workflows, with the historical methodology differences described in the main README.

## 6. Preserved research and behavior changes

All existing binary artifacts, annotation files, data splits, result CSVs and saved detector `args.yaml` logs are retained. Notebook output cells and execution metadata are cleared on this branch so stale outputs are not presented as the results of the edited code. The original notebooks and their outputs remain on `main`.

The branch also fixes issues that affect execution/interpretation: release name mismatch; mandatory personal Drive mounts; forced CUDA; output overwrites; hardcoded export class counts; misleading tracker parameter names; empty-detection frame skipping; RGB/ImageNet preprocessing for standalone custom stitching; and writing the **final** postprocessed CSV after smoothing/proxy fills. These changes, the sorted splits and environment baseline can alter results. They are documented improvements for new runs, not a claim of exact historical reproduction.

## 7. Preservation coverage and execution status

The [final Drive preservation audit](DRIVE_PRESERVATION_AUDIT.md) compares all 8,532 currently listed Drive files with a full fresh main-branch clone. It supersedes the earlier search-only inaccessible-folder findings. There are 8,504 exact file hashes, 16 line-ending-only CSV equivalents, four matching release checkpoints, and six equivalent native Docs/Sheets exports. Both stored CAR_VS_NYR clips match; seven other match folders have complete empty listings.

**All 8,532 current Drive files are covered under the author's equivalence criterion.** The VIP-HTD guide recreates the omitted dataset/ZIP through manual or scripted preparation. The omitted MOV only supplied an ice screenshot, which can be extracted from preserved footage using the [ice-reference guide](ice_reference_recreation.md). Full VIP-HTD rebuilding remains unexecuted; this is a validation limit rather than a preservation gap.

The strict archive verifier now runs against actual label contents and reports nine pre-existing out-of-range boxes across six SHL files, mirrored in train/validation copies (18 reported locations). The pairing and hash checks pass; the content check intentionally fails until a separately documented label cleanup is performed. The original research labels remain unchanged.

The [verification record](docs/VERIFICATION.md) distinguishes actual file preservation checks from utility tests and ML execution. Dependency-stack validation, VIP-HTD reconstruction, training, ONNX load/export, inference and score reproduction remain unexecuted.

Existing data, papers and dependencies retain their upstream terms. This branch does not grant new rights to third-party material.
