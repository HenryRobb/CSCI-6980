# CSCI-6980 — Hockey Computer Vision Research

Henry Robb's master's project archive for CSCI-6980: hockey object detection, multi-object player tracking, appearance-based re-identification (ReID), tracking evaluation, and rink analytics.

This repository records the research as it was developed: notebooks, manually annotated coordinates, fixed detector dataset splits, trained checkpoints, experiment configurations, exported results, and example videos. It includes early approaches alongside later detector/tracker and custom ReID experiments.

## Choose a branch

| Branch | Purpose | What to expect |
| --- | --- | --- |
| [`main`](https://github.com/HenryRobb/CSCI-6980/tree/main) | Henry's original research archive | Original notebook code, saved notebook outputs, datasets, models, configurations and results. Repository documentation explains the work and its limitations. |
| [`generalized`](https://github.com/HenryRobb/CSCI-6980/tree/generalized) | Portable workflows for new users and new experiments | Configurable roots and inputs, CPU/CUDA selection, dependency manifests, model downloader with size/hash checks, isolated run outputs, dataset verification, and corrected VIP-HTD preparation instructions. Start there to run or adapt the code. |
| [`research-reproducibility`](https://github.com/HenryRobb/CSCI-6980/tree/research-reproducibility) | Earlier, unimplemented audit branch | Created during the initial audit; it had no changes beyond the original archive when the generalized work began. |

The `generalized` branch is maintained separately; it is not a proposal to replace the original research on `main`. Portability and implementation corrections there can change execution behavior and do not certify the historical scores. On `main`, the documentation update leaves the original research artifacts and executable notebooks intact. The research baseline before the documentation update is commit [`ba618f7`](https://github.com/HenryRobb/CSCI-6980/commit/ba618f734d19e511d3a2a25089ad596203c27cb5).

## Research workflow

```text
SHL frames + annotations
    -> fixed YOLO_HOCKEY_DATASET train/val split
    -> YOLO detector training
    -> detector + ByteTrack / BoT-SORT / StrongSORT / HybridSORT / Deep OC-SORT
    -> player coordinate CSVs + annotated videos
    -> custom per-player tracking evaluation
    -> rink projection, distance/speed estimates, and comparison plots

VIP-HTD personnel-level sequences
    -> on-the-fly player crops
    -> ResNet50 + 512-dimensional embedding + ID classifier
    -> ReID checkpoints -> ONNX feature extractor
    -> custom BoT-SORT + track stitching / occlusion postprocessing
```

The detector labels are `centerIce` (0), `faceoff` (1), `goal` (2), `goaltender` (3), `player` (4), `puck` (5), and `referee` (6). Later tracking notebooks usually filter detections to classes **3, 4, and 6**. Those IDs refer to detection categories; player identities are assigned by the trackers or VIP-HTD annotations.

## Repository map

| Path | Contents and role |
| --- | --- |
| [`SHL/`](SHL/) | Source hockey frames and YOLO-style annotation text files: `frames/` and `annotations/`. |
| [`YOLO_HOCKEY_DATASET/`](YOLO_HOCKEY_DATASET/) | Preserved detector train/validation images and labels, plus `hockey_data.yaml`. Use the checked-in splits when studying the saved experiments. |
| [`YOLO_Results/`](YOLO_Results/) | Detector training arguments, CSV metrics and visualizations; nano model weights in `hockey_run1/`; example inference/tracking outputs. Large medium model weights are in the release described below. |
| [`ReID_Checkpoints/`](ReID_Checkpoints/) | Eight custom ResNet50 state dictionaries, epochs 1–8, named `resnet50_vip_reid_v1_epoch_N.pt`. |
| [`resnet50_vip_reid.onnx`](resnet50_vip_reid.onnx) and [`resnet50_vip_reid.onnx.data`](resnet50_vip_reid.onnx.data) | Exported custom ReID graph and external tensor data. Keep both files together. |
| [`player_locations/`](player_locations/) | Ground truth (`tom_annotated_coords.csv` / `.xlsx`) and tracker trajectory CSVs, including custom and stitched variants. |
| [`videos/`](videos/) | Source examples (`sample.mov`, `tom_annotated.mov`, `Brown_P1.mov`) and saved tracking/stitched videos; 19 files total in the audited snapshot. |
| [`clips/`](clips/) | Two archived clips under `CAR_VS_NYR/`. This does not establish preservation of every Drive match folder. |
| [`CPU Mota Results.docx`](CPU%20Mota%20Results.docx), [`GPU Mota Results.docx`](GPU%20Mota%20Results.docx) | Historical evaluation reports; consult these alongside the notebook outputs and CSVs. |
| [`Rink_Template.jpeg`](Rink_Template.jpeg), [`Rink_Analytics_Paths.jpeg`](Rink_Analytics_Paths.jpeg) | Rink background and saved projected path visualization. |
| [`Earlier Scripts and Results/`](Earlier%20Scripts%20and%20Results/) | Initial Faster R-CNN/YOLO/tracking notebooks, `TrackingInfo.docx`, and early CSV/XLSX tracking exports. |
| [`YOLO Papers/`](YOLO%20Papers/) | Three reference PDFs and a semester bibliography document. |
| [`vip_htd_re_id_setup_reproduction_guide.md`](vip_htd_re_id_setup_reproduction_guide.md) | Dataset acquisition, correct sequence layout, training/export details, checkpoint mapping and known reproducibility gaps. |

## Notebook index and execution order

There is no single application entry point. The notebooks represent different stages and alternatives; they should not all be run sequentially without inspecting their settings.

| Stage | Notebook | Inputs / outputs and interpretation |
| --- | --- | --- |
| Detector data preparation, optional | [`HockeyAIFormatter.ipynb`](HockeyAIFormatter.ipynb) | Copies SHL frames/annotations into an 80/20 YOLO split and writes YAML. The existing checked-in split should normally be reused. The source file order was not sorted, so running the formatter again can assign different images despite the fixed random seed. |
| Detector training | [`YOLO_Training.ipynb`](YOLO_Training.ipynb) | YOLOv8m training against `hockey_data.yaml`. The notebook specifies 100 epochs, 1280-pixel images and batch 32. Saved experiment argument files, rather than the current cell alone, identify individual recorded runs. |
| Motion-only baseline | [`YOLO_Tracking_ByteTrack.ipynb`](YOLO_Tracking_ByteTrack.ipynb) | Detector + ByteTrack, generating trajectory CSV and annotated video. |
| Appearance-based tracking | [`YOLO_Tracking_BoTSORT.ipynb`](YOLO_Tracking_BoTSORT.ipynb) | Detector + BoT-SORT; experiments select OSNet x0.25, OSNet x1.0, or ResNet50 pretrained ReID weights. |
| Alternative trackers | [`YOLO_Tracking_StrongSORT.ipynb`](YOLO_Tracking_StrongSORT.ipynb), [`YOLO_Tracking_HybridSORT.ipynb`](YOLO_Tracking_HybridSORT.ipynb) | Similar detector/ReID comparisons with different tracking algorithms. |
| Additional exploratory tracker | [`YOLO_Tracking_DeepSORT.ipynb`](YOLO_Tracking_DeepSORT.ipynb) | Despite the filename, the code creates **`deepocsort`**, not a plain DeepSORT tracker. |
| Local execution experiment | [`Local_YOLO_Tracking_BoTSORT.ipynb`](Local_YOLO_Tracking_BoTSORT.ipynb) | BoT-SORT variant using the working directory, rather than the personal Colab project root. It still contains GPU assumptions and requires path review. |
| External ReID data | [`VipToZip.ipynb`](VipToZip.ipynb) | Clones VIP-HTD, copies personnel-level sequences out of its train/validation/test folders, and archives them. This is optional when using the included checkpoints/ONNX export. |
| Custom ReID training | [`reid_model_training.ipynb`](reid_model_training.ipynb) | Reads `img1/` frames and `gt/gt.txt`, crops people at load time, creates clip-level splits, and trains ResNet50 with classification and triplet losses for eight epochs. |
| Custom ReID export | [`format_custom_reid.ipynb`](format_custom_reid.ipynb) | Loads epoch 8 and exports a 512-dimensional feature extractor to ONNX. Its classifier size is hardcoded to 992; derive this from the selected state dictionary when using a different checkpoint. |
| Custom ReID tracking and postprocessing | [`YOLO_customreid_Tracking_BoTSORT.ipynb`](YOLO_customreid_Tracking_BoTSORT.ipynb) | Custom ONNX ReID with BoT-SORT, followed by spatiotemporal/appearance stitching, orphan reassignment, proxy occlusion filling and rendering. |
| Evaluation | [`MOTA_calculator.ipynb`](MOTA_calculator.ipynb) | Compares a selected tracker CSV to manually annotated coordinates. Defaults to six overtime players and a 50-pixel matching radius. See the metric definition below. |
| Rink analytics | [`Hockey_Analytics.ipynb`](Hockey_Analytics.ipynb) | Projects trajectories onto the rink template using fixed camera calibration; estimates distance and average speed, and draws paths. |
| Comparison graphics | [`Result_Graphs.ipynb`](Result_Graphs.ipynb) | Plots **manually entered historical summary values**. It does not recompute those numbers from trajectory CSVs. |
| Earlier experiments | [`InitialTryRNN.ipynb`](Earlier%20Scripts%20and%20Results/InitialTryRNN.ipynb), [`InitialTryYOLO.ipynb`](Earlier%20Scripts%20and%20Results/InitialTryYOLO.ipynb), [`YOLOTracking.ipynb`](Earlier%20Scripts%20and%20Results/YOLOTracking.ipynb) | Exploratory stages. `InitialTryRNN` actually implements Faster R-CNN, and the early YOLO setup uses placeholder class names. Use the later seven-class YAML for the main detector workflow. |

To inspect the research without retraining: read the evaluation reports, `YOLO_Results/*/results.csv`, saved trajectory CSVs, notebook outputs and example videos. To execute a portable version: switch to `generalized` and follow its README. To study custom ReID: follow the VIP-HTD guide, then training → export → custom BoT-SORT → evaluation/analytics.

## Detector experiments and release weights

The saved configurations distinguish these detector runs:

| Saved run | Base detector | Requested epochs | Image size | Batch size |
| --- | --- | --- | --- | --- |
| `hockey_run1` | YOLOv8n | 20 | 640 | 16 |
| `hockey_model_v2` | YOLOv8m | 100 | 1280 | 8 |
| `hockey_model_v22` | YOLOv8m | 100 | 1280 | 32 |

These are configuration values, not proof that every requested epoch completed. Check each run's `results.csv`, `args.yaml`, and saved outputs for the recorded progress. A suffix such as `v22` is a run directory name and should not be treated as proof that it is universally the best detector.

Four large checkpoints are published in the [`v1.0-assets` release](https://github.com/HenryRobb/CSCI-6980/releases/tag/v1.0-assets). Download and **rename** each asset into the path expected by the notebooks:

| Release file | Exact size (bytes) | Notebook destination |
| --- | ---: | --- |
| [`v2_best.pt`](https://github.com/HenryRobb/CSCI-6980/releases/download/v1.0-assets/v2_best.pt) | 155,775,197 | `YOLO_Results/hockey_model_v2/weights/best.pt` |
| [`v2_last.pt`](https://github.com/HenryRobb/CSCI-6980/releases/download/v1.0-assets/v2_last.pt) | 155,775,197 | `YOLO_Results/hockey_model_v2/weights/last.pt` |
| [`v22_best.pt`](https://github.com/HenryRobb/CSCI-6980/releases/download/v1.0-assets/v22_best.pt) | 155,778,781 | `YOLO_Results/hockey_model_v22/weights/best.pt` |
| [`v22_last.pt`](https://github.com/HenryRobb/CSCI-6980/releases/download/v1.0-assets/v22_last.pt) | 155,778,781 | `YOLO_Results/hockey_model_v22/weights/last.pt` |

The original later tracking notebooks select **v2 `best.pt`**. Use that mapping when investigating their defaults; selecting v22 changes the detector. The generalized branch's downloader makes the mapping explicit and verifies the release's published SHA-256 digests. Release metadata reports identical hashes for `best` and `last` within each of these two variants; the names alone therefore do not establish distinct model contents.

`hockey_run1/weights/best.pt` and `last.pt` are already tracked. The eight ReID epoch files are also tracked (100,591,651 bytes each), as are the custom ONNX graph (258,051 bytes) and its external data file (98,172,928 bytes).

## Interpreting results

`MOTA_calculator.ipynb` computes a project-specific, per-player score:

```text
Custom_MOTA = 1 - (false negatives + identity switches) / annotated player frames
```

It matches candidate track centers within a pixel radius, favors the previously associated ID if still nearby, and averages the resulting player scores without weighting by track length. **It does not include a false-positive penalty or enforce global one-to-one matching.** Treat it as the project's custom coverage/identity score, not a standard MOTChallenge/CLEAR MOTA benchmark. The default player set is `H1,H2,H3,V1,V2,V3`; the regulation-period alternative is commented in the notebook.

For example, the manually entered comparison data in `Result_Graphs.ipynb` contains ByteTrack at 91.86% / 13.15 FPS and BoT-SORT with the pretrained ResNet50 at 96.35% / 7.53 FPS. These are archived plotting inputs, not freshly verified measurements or a claim about every video/hardware combination. They are separate from the later custom VIP-HTD ReID and stitching work.

`Hockey_Analytics.ipynb` uses four fixed camera/template point correspondences, a 200 × 85 foot rink and 30 FPS. Its distance/speed estimates depend on those assumptions and calibration. A new camera view needs new anchor points and a verified frame rate. Tracking centers are used for evaluation; analytics reconstructs skate position from center Y plus half the box height when height is available.

The original custom postprocessing saves an intermediate stitched CSV before all subsequent smoothing/proxy operations; its final rendered video can therefore reflect later dataframe edits that are not in that saved CSV. Its standalone stitching crop preprocessing also differs from the RGB/ImageNet preprocessing used in training. The generalized branch addresses these implementation issues; changes can affect scores.

## Running the original notebooks

`main` is a research record, not a fully portable package. Many notebooks mount Google Drive and use the author's personal project path. Dependencies are installed in individual cells, some versions vary across notebooks, several operations assume a CUDA GPU, and some output paths point directly to archived result directories. Do not interpret a successful clone as proof that every notebook can run unchanged on a new machine.

If you intentionally reproduce the original environment, work in a separate copy, inspect every setup/input/output cell, restore release weights to the mapped locations, and record the exact packages, device, selected detector/ReID model, source video, thresholds and postprocessing stages. Review saved `args.yaml` files as historical evidence; they intentionally retain the paths used during the experiments. The [generalized branch](https://github.com/HenryRobb/CSCI-6980/tree/generalized) provides the consolidated setup and safer output handling.

## Preservation and verification status

The [final Drive preservation audit](DRIVE_PRESERVATION_AUDIT.md) traversed 35 directories across 49 listing pages and classified all **8,532 files** currently returned under the original Drive project. This supersedes the earlier search-only inventory and inaccessible-folder assumptions.

| Status | Files |
| --- | ---: |
| SHA-256 identical to the corresponding GitHub file | 8,504 |
| CSV contents identical after CRLF-to-LF conversion | 16 |
| Large YOLO checkpoints with matching release hashes | 4 |
| Equivalent native Docs/Sheets exports, with text/data checked and GPU report images matched | 6 |
| Reproducible VIP-HTD ZIP/dataset, documented in the guide | 1 |
| Recoverable ice screenshot, extracted from preserved footage | 1 |

**All 8,532 current Drive files are accounted for under the author's criterion of preserved content or equivalent recreation.** The VIP-HTD guide recreates the omitted dataset/ZIP. The author confirmed that the omitted MOV only supplied an ice screenshot; the [ice-reference guide](ice_reference_recreation.md) explains extracting a replacement from preserved footage. Full dataset rebuilding and ML execution remain untested; they are separate from this preservation-coverage conclusion.

The current direct listings show seven empty match folders and two CAR_VS_NYR clips; both clips are preserved byte-for-byte. This does not establish historical deleted-file coverage.

Dataset filename pairing passes: 2,101 SHL image/annotation pairs, 1,680 train and 421 validation pairs, no split overlap, and full SHL split coverage. All of these files match Drive by SHA-256. Content validation additionally identified nine pre-existing annotations with normalized center X above 1, across six source files and their split copies. They remain unchanged; strict validation reports them rather than silently altering the research data.

The fresh-clone/content audit does not execute ML training, ONNX loading, video inference or historical-score reproduction. See the audit and the generalized branch's verification record for the exact checks and remaining limits.

## Notes for automated readers and future contributors

- Use `main` for evidence of Henry's original methods, saved outputs and results; use `generalized` for runnable adaptation work.
- Treat notebooks as the executable methodology and saved configurations/results as evidence of particular runs. Filenames alone can be misleading (`InitialTryRNN` and `DeepSORT` are examples).
- Distinguish source videos, annotated videos, manually created ground truth, tracker predictions, detector annotations and ReID identities.
- Preserve the checked-in detector splits, manual annotations, checkpoint/ONNX pairs and historical experiment outputs. Generate new results in a separate location.
- Do not substitute the plot's manually entered numbers for a new evaluation, or describe the custom score as standard MOTA.
- Record detector variant, ReID model, tracker configuration, video, device, package versions and postprocessing when reporting a new result.
- The repository does not establish a new blanket license for third-party data or papers. Follow the upstream dataset/software terms and citations; VIP-HTD provenance is linked in the reproduction guide.
