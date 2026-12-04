# VIP-HTD → Custom ResNet50 ReID → BoT-SORT

This guide's purpose is to recreate the omitted VIP-HTD dataset/archive: acquire the upstream frames and annotations, prepare the sequence layout, and optionally package a new `external_player_data.zip`. It also documents the downstream training, export and tracking workflow.

This is the portable workflow for the `generalized` branch. The [main-branch guide](https://github.com/HenryRobb/CSCI-6980/blob/main/vip_htd_re_id_setup_reproduction_guide.md) explains the original notebook paths, methodology and limitations. The [main README](https://github.com/HenryRobb/CSCI-6980/blob/main/README.md) maps the archived research artifacts.

## Reuse the archived model first, if appropriate

VIP-HTD acquisition and retraining are optional for inference. The repository contains eight `ReID_Checkpoints/resnet50_vip_reid_v1_epoch_N.pt` state dictionaries and the exported `resnet50_vip_reid.onnx` / `.onnx.data` pair. Keep both ONNX files together. Restore v2 best detector weights with `python scripts/download_models.py`, then run the custom BoT-SORT notebook with those archived inputs.

Retraining produces a new experiment. The historical upstream revision, exact unsorted clip split and full environment lock were not preserved, so the guide does not promise byte-identical weights or historical scores.

## 1. Environment

Follow the [README environment setup](README.md#2-create-a-notebook-environment). Use the CPU requirements or the separate NVIDIA Runtime requirements, a matching PyTorch build, and the same environment in Jupyter. No notebook forces a CUDA install or bypasses a Python package requirement.

The direct dependency baseline and ML workflow have not been installed/executed in the audit environment; see [verification status](docs/VERIFICATION.md). Do not treat source checks as proof of package or provider compatibility.

## 2. Acquire and record upstream data

Source: [harshap-ai/VIP-HTD](https://github.com/harshap-ai/VIP-HTD). Read its `readme.md`, licensing, provenance and citation. The upstream project describes 22 clips and separates persistent personnel identities from MOT-challenge identities. Use the personnel-level format for this ReID pipeline.

```bash
git clone https://github.com/harshap-ai/VIP-HTD.git /absolute/path/to/VIP-HTD
git -C /absolute/path/to/VIP-HTD rev-parse HEAD
```

Record that revision with the new experiment. The audit inspected upstream revision `2b3c35a0078d8e56e80b498acdf9b822a235cef4` and confirmed its 14 train, 1 validation and 7 test personnel sequence directories, each exposing `gt/`, `img1/` and `seqinfo.ini`. Reserve enough space for the full clone, copied frames, optional ZIP, environment and new checkpoints. Drive metadata records 14,200,271,821 bytes (14.20 GB / 13.23 GiB) for the original archive; its contents have not been reconstructed and compared in this audit. Keep the preparation process separate from any decision about deleting source copies.

The expected upstream structure is:

```text
VIP-HTD/personnel-level-format/
  train/<CLIP>/gt/gt.txt
  train/<CLIP>/img1/000001.jpg
  validation/<CLIP>/gt/gt.txt
  validation/<CLIP>/img1/000001.jpg
  test/<CLIP>/gt/gt.txt
  test/<CLIP>/img1/000001.jpg
```

These are full video frames and MOT-style annotations (`frame,id,left,top,width,height,...`), **not** `<clip>/<player_id>/*.jpg` identity crops. Training extracts crops on demand. Verify the acquired checkout contains the actual six-digit JPG files referenced by every annotation.

## 3. Prepare sequences

From the generalized project checkout:

```bash
python scripts/prepare_vip.py \
  --source /absolute/path/to/VIP-HTD \
  --destination /absolute/path/to/new-prepared-sequences
```

The destination must be new and outside the upstream clone. The script validates all three split directories, requires `gt/gt.txt` and `img1/`, checks annotation-referenced frame presence, rejects duplicate clip names across splits, and copies complete clip directories. It writes `source_sequences.json` to record the upstream split for each sequence. A failed copy may leave an incomplete destination; inspect it and choose a fresh destination on retry. The script never deletes the source or merges into an existing destination.

Alternatively open `VipToZip.ipynb` after setting `HOCKEY_VIP_SOURCE` to the upstream clone. It calls the same preparation function into a unique run directory. `HOCKEY_VIP_ZIP=1` optionally creates an archive; the original clone and prepared directories remain intact.

The prepared directory must contain clip folders directly:

```text
new-prepared-sequences/
  source_sequences.json
  <CLIP_A>/gt/gt.txt
  <CLIP_A>/img1/000001.jpg
  <CLIP_B>/gt/gt.txt
  <CLIP_B>/img1/000001.jpg
```

Do not point training at a parent containing an extra directory level, the upstream clone root, or an archive file. This workflow reads the prepared directory directly and does not automatically extract ZIP files.

### Manual preparation without the project script

You can prepare the same training input entirely in a file manager; `prepare_vip.py` is optional.

1. Obtain the upstream VIP-HTD files from the linked repository. You can use GitHub's **Code → Download ZIP** and extract it, or clone it. Confirm the actual frame images were acquired; a folder containing only annotations or Git LFS pointer text is insufficient.
2. Create a **new empty destination folder**, for example `external_player_data_manual`, outside the upstream checkout and outside the archived project inputs.
3. Open `VIP-HTD/personnel-level-format/train`. Copy each **whole clip folder** into the new destination, preserving its name and all contents. A copied clip must contain `gt/gt.txt` and `img1/` directly inside it.
4. Repeat for `personnel-level-format/validation` and `personnel-level-format/test`. If a clip name already exists, stop and compare it; do not silently replace or merge folders. Check every source clip has a destination, and record the upstream revision/download date and original split for each clip. The upstream README describes 22 sequences, but compare against the actual acquired revision rather than blindly forcing that count.
5. Open several copied clips and then check all annotations against their frames. Each annotation row's first value is a frame number: frame `1` requires `img1/000001.jpg`, frame `42` requires `img1/000042.jpg`, and so on. The next values are person ID and the box's left, top, width and height. The training notebook creates person crops from those full frames; do not create player-ID image directories instead.
6. The destination should contain `<CLIP>/gt/gt.txt` and `<CLIP>/img1/*.jpg`, **without** an extra `train/`, `validation/`, `test/` or nested destination-folder level. Retain the source data and a written inventory. On the generalized branch, set `HOCKEY_VIP_DATA` to this destination before opening the training notebook.
7. If using the original main-branch Colab extraction cell, select the **clip folders inside the destination** and compress those selected folders into `external_player_data.zip`. On extraction, the clip folders must appear directly under `/content/player_data`. Copy the ZIP to your own project storage and adapt the notebook's extraction path. The generalized notebook reads the prepared directory directly, so no ZIP is required there.

This manual method replaces only dataset preparation. Continue with the training → checkpoint selection → ONNX export → custom BoT-SORT steps below. The original upstream split is flattened and the research training code creates a new clip-level split; retain your source inventory so that choice is explicit. This guide supplies the intended reproducible replacement for the omitted ZIP: the prepared frames/annotations and, optionally, a newly packaged `external_player_data.zip`. Archive timestamps/compression can vary; the preservation goal is the usable training data. Full rebuilding has not been run in this audit.

## 4. Train and preserve the new split

Set the following in the environment or a first notebook cell before configuration:

```python
import os
os.environ["HOCKEY_VIP_DATA"] = "/absolute/path/to/new-prepared-sequences"
os.environ["HOCKEY_DEVICE"] = "cpu"  # or cuda:0 with a working CUDA environment
# Optional overrides; defaults are 8 epochs and batch 128.
# os.environ["HOCKEY_EPOCHS"] = "8"
# os.environ["HOCKEY_BATCH_SIZE"] = "32"
```

Run `reid_model_training.ipynb` top to bottom. It revalidates annotation-referenced frames, sorts clip names, seeds random/NumPy/PyTorch state, and makes a seeded **70/15/15 clip-level split**. It records the selected clips in the run's `reid_splits.json`. This deliberately follows the project's clip-resplitting approach; it **does not evaluate the official upstream test split**. The new sorted split can differ from the original unsorted one.

Training behavior:

- Person IDs are global within this dataset as `<clip>_<person_id>`. The training and validation datasets build separate label mappings.
- RGB crops are resized to **256 × 128 (H × W)**. Training adds random horizontal flips and color jitter. Both training and validation use ImageNet channel mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- ResNet50 pooled features feed a 2048-to-512 embedding layer and a training ID classifier. Evaluation returns the raw embedding; `forward()` does not explicitly L2-normalize it.
- Training combines cross-entropy and triplet margin loss (0.3), with MultiSimilarityMiner, AdamW (0.0003 learning rate, 1e-4 weight decay), and StepLR (step 5, gamma 0.1).
- Validation reports triplet loss. The created test split is recorded but not evaluated by this notebook. Zero-worker loaders improve portability; a smaller final batch is retained rather than silently dropping it.
- Checkpoints are written to `<printed run directory>/ReID_Checkpoints/resnet50_vip_reid_v1_epoch_N.pt`. The archived checkpoints are not replaced.

GPU kernel nondeterminism and environment differences can still affect training despite seeding. Keep the new split manifest, package freeze, device, configuration and upstream revision with the new checkpoints.

## 5. Export and validate the chosen checkpoint

To reuse archived epoch 8, no checkpoint override is needed. To export a new one:

```python
os.environ["HOCKEY_REID_CHECKPOINT"] = "/absolute/path/to/training-run/ReID_Checkpoints/resnet50_vip_reid_v1_epoch_8.pt"
```

Run `format_custom_reid.ipynb` top to bottom. It loads the state dictionary on the CPU with `weights_only=True`, derives class and embedding dimensions from its tensors, reconstructs the matching network, and exports into its **own new run directory**. It avoids downloading a redundant pretrained backbone just to load the checkpoint.

The archived architecture uses 512-dimensional output features. A hardcoded `992` is no longer required: that value in the original exporter was a classifier shape assumption, not a universal VIP-HTD identity count. Input is float32 RGB NCHW `(batch,3,256,128)` after ImageNet normalization; names are `images` and `embedding`, with dynamic batching.

The final validation cell checks the new graph with ONNX, loads it in CPU ONNX Runtime, and compares batch-1 and batch-2 outputs to PyTorch. Run and retain those results before using the export. Exporter/opset behavior is version-dependent; these provided validation cells have not been executed in this audit.

New exports can embed tensors or create external data files. Preserve every sidecar referenced by a graph at its referenced relative location. The archived pair specifically consists of a 258,051-byte `.onnx` graph and a 98,172,928-byte `.onnx.data` file. Avoid replacing that archive with a newly trained export.

## 6. Run custom BoT-SORT

Restore the detector to its mapped destination:

```bash
python scripts/download_models.py --variant v2
python scripts/download_models.py --variant v2 --check
```

`v2_best.pt` maps to `YOLO_Results/hockey_model_v2/weights/best.pt` (155,775,197 bytes). `v22_best.pt` maps to `YOLO_Results/hockey_model_v22/weights/best.pt` (155,778,781 bytes). `last` has the analogous mapping. Full published digests and URLs are in `scripts/model_assets.json`. V2 is the original tracking default; set `HOCKEY_YOLO_VARIANT=v22` only when intentionally selecting that detector experiment.

Set `HOCKEY_CUSTOM_REID` to the new ONNX graph if using a new export, and optionally set `HOCKEY_VIDEO` and `HOCKEY_TRACKER_CONFIG`. Otherwise the custom notebook uses the archived ONNX pair and `videos/tom_annotated.mov`.

Run `YOLO_customreid_Tracking_BoTSORT.ipynb`. The factory uses the pinned BoxMOT API with `tracker_type='botsort'`, a YAML config, `reid_weights`, device selection and float32 inference. Factory-level Ultralytics `with_reid` flags are not used; BoT-SORT enables appearance features through its model/constructor configuration. CPU/CUDA choices apply consistently to the detector, tracker and standalone ONNX session.

The notebook writes raw trajectory CSV/video and then performs appearance/spatiotemporal stitching, orphan reassignment and proxy occlusion filling. The standalone stitching extractor now converts BGR to RGB and applies ImageNet normalization before extracting/L2-normalizing features. It also writes the final dataframe after all postprocessing, so the saved final CSV corresponds to the dataframe used by the final renderer. These corrections can change the original research outputs.

## 7. Evaluate the exact new output

Set `HOCKEY_TRACKER_CSV` to the **new run's** raw or final stitched CSV and use `MOTA_calculator.ipynb`. Defaults otherwise read the archived custom stitched CSV. Record the detector/ReID variants, source video, player set, radius and postprocessing stages when reporting results.

The evaluator implements project-specific Custom_MOTA with misses and ID switches, a pixel-radius match and prior-ID preference. It omits false-positive penalties/global one-to-one assignment; it is not standard MOTChallenge MOTA. Changing preprocessing, tracker parameters or splits invalidates assumptions of exact historical comparability.

For rink analytics, supply the camera/template calibration and verified FPS for a new source. The historical points, 200 × 85 foot dimensions and 30 FPS are example defaults, not a general broadcast calibration.

## Verification and unresolved preservation

The [final Drive preservation audit](DRIVE_PRESERVATION_AUDIT.md) supersedes the earlier search-only findings. It compares all currently listed Drive files with a fresh GitHub clone: 8,504 exact SHA-256 matches, 16 CSVs differing only in line endings, four release checkpoints with matching hashes, and six equivalent native-document/spreadsheet exports. The GPU report's ten embedded images also match. Seven match folders return complete empty listings; both CAR_VS_NYR clips match by hash.

The author clarified that the omitted `Dart_Empy_Ice.mov` was only used to obtain an ice screenshot; the [ice-reference recreation guide](ice_reference_recreation.md) replaces that function using preserved footage. This VIP-HTD guide is the intended reproducible replacement for `external_player_data.zip`, with manual/script preparation and optional ZIP creation. Both items are covered under the agreed equivalence criterion. Full VIP-HTD rebuilding remains unexecuted, which is an execution-validation limit rather than a preservation gap.

The audit did not run training, ONNX loading/export, GPU/CPU tracking or historical-score reproduction. Full annotation validation also found nine pre-existing out-of-range boxes across six source labels, mirrored in the detector splits; these are preserved unchanged and detailed in the audit.
