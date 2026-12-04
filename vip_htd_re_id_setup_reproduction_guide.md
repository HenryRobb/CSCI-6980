# VIP-HTD and the Custom ResNet50 ReID Research Pipeline

This guide explains the original notebooks on `main`, corrects the earlier layout/model descriptions, and identifies where local settings must be adapted. The original executable notebooks and archived results are preserved. For configurable paths, dependency manifests, validation scripts and isolated outputs, use the separately maintained [`generalized` branch](https://github.com/HenryRobb/CSCI-6980/tree/generalized).

## 1. Choose reuse or retraining

**Reuse the archived model:** the repository already includes eight checkpoints in `ReID_Checkpoints/` and the exported `resnet50_vip_reid.onnx` plus `resnet50_vip_reid.onnx.data`. You do not need to download VIP-HTD to use that feature extractor for tracking. Keep the two ONNX files in the same directory; the graph references its external tensor file.

**Retrain:** acquire VIP-HTD, prepare its sequence directories, run `reid_model_training.ipynb`, then export the chosen checkpoint with `format_custom_reid.ipynb`. The original large `external_player_data.zip` is not tracked. Its earlier approximate 13.23 GB size is a historical estimate, not a measured download in this audit; reserve ample disk space for the upstream clone, copied frames, archive and training outputs.

Retraining is not a promise of byte-identical weights or identical scores. The original notebook does not preserve a complete environment lock, initialization RNG state or exact clip split manifest. Its unsorted directory enumeration can change the seeded split. The archived checkpoints are the evidence of the original training run.

## 2. Upstream data, provenance and layout

Upstream: [harshap-ai/VIP-HTD](https://github.com/harshap-ai/VIP-HTD). Read its `readme.md`, license, acquisition notes and citation before reuse. The upstream README describes 22 clips and distinguishes persistent personnel identities from MOT-challenge track identities. Use **`personnel-level-format`** for the research ReID training path.

Clone into a new workspace, without deleting or replacing original research data:

```bash
git clone https://github.com/harshap-ai/VIP-HTD.git VIP-HTD
git -C VIP-HTD rev-parse HEAD
```

Record the returned revision in your experiment notes. The original project did not record its upstream revision; use of today's upstream checkout cannot establish exact historical parity. Acquisition time and storage depend on the upstream revision and transfer method. Confirm the full frame data was retrieved, rather than assuming a successful clone proves completeness.

The expected structure is **full frames plus bounding-box annotations**, not pre-cropped identity folders:

```text
VIP-HTD/
  personnel-level-format/
    train/<CLIP>/gt/gt.txt
    train/<CLIP>/img1/000001.jpg
    validation/<CLIP>/gt/gt.txt
    validation/<CLIP>/img1/000001.jpg
    test/<CLIP>/gt/gt.txt
    test/<CLIP>/img1/000001.jpg
```

The training reader consumes comma-separated `frame_id, person_id, left, top, width, height, ...` rows and resolves each frame as a six-digit JPG. It crops bounding boxes **on demand**. A directory such as `<CLIP>/<PERSON_ID>/*.jpg` is not the input expected by this code.

## 3. Prepare data with `VipToZip.ipynb`

The original notebook clones to `/content/VIP-HTD`, copies each clip from the three personnel-level split directories into `/content/temp_dataset_format`, then writes `/content/external_player_data.zip` and copies it to the author's Drive project root. Adapt those paths for your own machine or use the generalized branch's `scripts/prepare_vip.py`.

The archive root must contain clip directories directly:

```text
external_player_data/
  <CLIP_A>/gt/gt.txt
  <CLIP_A>/img1/000001.jpg
  <CLIP_B>/gt/gt.txt
  <CLIP_B>/img1/000001.jpg
```

Avoid an extra `external_player_data/external_player_data/` nesting level. Check every annotation-referenced frame exists, all three source splits were examined, and clip names are unique before flattening. The original notebook silently skips missing split directories and merges existing destination directories; it does not perform those validations.

Flattening removes the upstream train/validation/test directory partition. The research training code subsequently makes its **own clip-level 70/15/15 split** with `random_state=42`. This protocol differs from evaluating on the upstream official test split. The generalized workflow sorts the clip list and saves the resulting split manifest; it is still a project-specific split, not an official VIP-HTD benchmark protocol.

## 4. Environment and original training behavior

The original notebooks use Google Colab/Drive, PyTorch/torchvision, OpenCV, Pillow, NumPy, scikit-learn, pytorch-metric-learning and tqdm. Tracking uses Ultralytics and BoxMOT; later notebooks pin `boxmot==17.0.0`. ONNX export uses `onnx`/`onnxscript`, and inference uses the CPU or GPU ONNX Runtime package as appropriate.

There is no recovered historical environment lock on `main`. Install and record a consistent environment for your platform rather than mixing the original notebooks' unpinned installs, forced Python-version overrides and CUDA-specific installation cells. The generalized branch documents a pinned direct-dependency baseline for Python 3.11 and separates CPU and NVIDIA ONNX Runtime requirements. Do not install both Runtime variants into the same environment. See [BoxMOT's version-specific source](https://github.com/mikel-brostrom/boxmot/tree/v17.0.0) and [PyTorch installation guidance](https://pytorch.org/get-started/locally/) for platform details.

In `reid_model_training.ipynb`:

1. Adapt the Drive mount and `external_player_data.zip` extraction cell. The original extracts into `/content/player_data`.
2. The **final call** is `train_reid_pipeline(dataset_path="/content/player_data", save_name="resnet50_vip_reid_v1", num_epochs=8, batch_size=128)`. There is no `DATA_DIR` variable to update in the original notebook.
3. `create_clip_splits()` selects clip names; `HockeyReIDDataset` reads annotations and crops frames. Identities are made unique as `<clip>_<person_id>`; training and validation build their own ID mappings.
4. Training crops are resized to **256 × 128 (height × width)**, converted from BGR to RGB, augmented with horizontal flips/color jitter, and normalized with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. Validation omits the random augmentations. These transforms are in the training notebook; the export notebook is not a dataset formatter.
5. The architecture is ResNet50 pooled features → linear 2048-to-512 embedding → ID classifier. Training returns `(embedding, logits)`; `.eval()` returns the **raw 512-dimensional embedding**, without an explicit L2-normalization layer in `forward()`.
6. The objective is cross-entropy ID classification plus triplet margin loss (margin 0.3), with a MultiSimilarityMiner. AdamW uses learning rate 0.0003 and weight decay 1e-4; StepLR reduces the learning rate after five epochs. Validation reports triplet loss, and the created test split is not evaluated by this notebook.
7. The original save expression writes `<Drive project root>/resnet50_vip_reid_v1_epoch_N.pt`. The repository archives those files under **`ReID_Checkpoints/`**, and the export notebook reads epoch 8 from that subdirectory. Move/copy new checkpoints intentionally or update `weights_path`; those paths are not automatically identical in the original code.

Eight epochs are saved. A hardcoded `992` in the export notebook is a classifier dimension assumption, not a guaranteed identity count for a fresh clone, every split or all 22 upstream sequences.

## 5. Export a chosen checkpoint

`format_custom_reid.ipynb` recreates the architecture and loads epoch 8. Its `weights_path` and `onnx_save_path` must be adapted. For a new checkpoint, derive the class/embedding dimensions from the actual state dictionary and load it onto the CPU:

```python
state = torch.load(weights_path, map_location="cpu", weights_only=True)
num_classes = state["classifier.weight"].shape[0]
embedding_dim = state["embedding.weight"].shape[0]
model = ResNet50ReID(num_classes=num_classes, embedding_dim=embedding_dim)
model.load_state_dict(state)
model.eval()
```

The exported input is float32 RGB NCHW, shaped `(batch, 3, 256, 128)` after ImageNet normalization; output is `(batch, 512)` for the archived architecture. The notebook uses input name `images`, output name `embedding`, and dynamic batch axes. Exporter behavior and opset defaults vary with PyTorch versions; record them for a new export and validate it with ONNX and ONNX Runtime before using it in a tracker.

The **archived** export has two files: a 258,051-byte graph and a 98,172,928-byte `.onnx.data` file. New exports can use embedded tensors or external data depending on exporter/settings; two files are not a universal rule for all ONNX models. Any external files referenced by the graph must be present at their referenced relative paths. Keep a newly exported model separate from the archived pair.

## 6. Detector assets and BoT-SORT integration

The original `YOLO_customreid_Tracking_BoTSORT.ipynb` selects:

```text
MODEL_PATH: YOLO_Results/hockey_model_v2/weights/best.pt
reid_weights: <project root>/resnet50_vip_reid.onnx
video_name: tom_annotated
```

Restore release assets using this mapping:

| Release asset | Bytes | Destination |
| --- | ---: | --- |
| `v2_best.pt` | 155,775,197 | `YOLO_Results/hockey_model_v2/weights/best.pt` |
| `v2_last.pt` | 155,775,197 | `YOLO_Results/hockey_model_v2/weights/last.pt` |
| `v22_best.pt` | 155,778,781 | `YOLO_Results/hockey_model_v22/weights/best.pt` |
| `v22_last.pt` | 155,778,781 | `YOLO_Results/hockey_model_v22/weights/last.pt` |

Download from the [`v1.0-assets` release](https://github.com/HenryRobb/CSCI-6980/releases/tag/v1.0-assets). The generalized downloader records exact published SHA-256 digests as well as sizes. The two variants are separate experiments; v22 is not the original tracking default. Use a different detector only when intentionally documenting that change.

The custom tracker creates `create_tracker(tracker_type='botsort', tracker_config=config_path, reid_weights=reid_weights, device='cuda:0', half=False)`. BoxMOT's factory expects a `Path` for ReID weights and a YAML mapping whose parameter entries contain `default` values. The original notebook generates this tracker YAML itself. Passing custom weights selects the feature model; the factory does not accept an Ultralytics-style top-level `with_reid` keyword. In the inspected BoxMOT source, BoT-SORT's own constructor defaults `with_reid=True`.

The original notebook forces CUDA. CPU use requires adapting both the tracker **and** detector device selection and ONNX Runtime provider choices. The generalized branch performs this selection consistently. Its configuration also selects v2/v22 explicitly and supports new input videos/weight files.

## 7. Postprocessing and interpreting evaluation

The custom notebook performs appearance/spatiotemporal stitching, orphan reassignment, proxy occlusion filling and a final video render. Its standalone appearance comparison L2-normalizes embeddings, but the original crop preparation uses BGR scaled to `[0,1]` without the training ImageNet normalization. The original also writes its stitched CSV before subsequent dataframe edits. Thus a final rendered video may not represent exactly the saved intermediate CSV. The generalized version corrects these implementation details; this can change outputs and does not reproduce the original numbers automatically.

`MOTA_calculator.ipynb` compares selected trajectory CSVs against `player_locations/tom_annotated_coords.csv`. Its score is `1 - (misses + ID switches) / annotated player frames`, with a 50-pixel radius, prior-ID preference, and an unweighted mean across selected players. It omits a false-positive penalty and global one-to-one assignment. Report it as **Custom_MOTA**, rather than standard MOTChallenge MOTA, and record which postprocessing stages produced the evaluated CSV.

The fixed homography and 30 FPS in `Hockey_Analytics.ipynb` are specific to the archived view. New camera views require calibration and verified frame rate before distance/speed estimates are meaningful.

## 8. What remains unverified

This guide was checked against the repository notebook code, release metadata and upstream documentation. The audit did not download/compare the original Drive binaries, acquire the full VIP-HTD dataset, execute training, load the archived ONNX model, run tracking, or reproduce the recorded scores. Drive match folders exposed no files through the connected service, so full original clip preservation remains unresolved. Upstream acquisition instructions are not proof that missing Drive clips are identical to upstream data.
