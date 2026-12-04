# Verification record — December 4, 2026

## Scope

Baseline research commit: `ba618f734d19e511d3a2a25089ad596203c27cb5`. Before this work, `main` and `research-reproducibility` both pointed to that commit. The generalized branch is separate, with no PR or planned merge to main. Main changes are limited to the README and repository-only VIP-HTD guide.

The environment had standard-library Python 3.9 but no PyTorch, NumPy, pandas, PyYAML, IPython, notebook validator or GPU execution stack. Source/configuration files and the complete recursive repository metadata tree were retrieved through the connected GitHub service. This was a source-only local test workspace, not a full fresh clone of all binary data.

## Checks performed

- Unit tests for verified download reuse, corrupt/oversized/interrupted response handling, atomic replacement, refusal to overwrite without force, and temporary-file cleanup.
- Pairing tests covering missing/orphan annotations, duplicate image stems, invalid classes/coordinates, empty negative labels and train/validation leakage.
- Configuration tests covering paths with spaces, an external input root, unique run outputs, preservation of tracked YAML, and rejection of archived directories as output roots.
- VIP preparation tests covering preservation/refusal to overwrite, missing annotation-referenced frames, and duplicate clip names across splits.
- Python source compilation of the helper scripts and every code cell in all 18 generalized notebooks, plus checks for personal Drive setup and stale outputs. These are source checks, not full notebook execution.
- Complete GitHub tree metadata inventory: 2,101 SHL image/annotation pairs, 1,680 training pairs and 421 validation pairs; no unmatched stems, duplicate stems, train/validation filename overlap or missing SHL split coverage. Archived ReID checkpoint and ONNX pair sizes matched the recorded snapshot.
- Release metadata inspection: exact sizes, URLs and SHA-256 digests for all four `v1.0-assets` files are recorded in `scripts/model_assets.json`.
- Readback and repository-tree comparison after publication verify the limited main changes and preservation of unchanged artifacts on the generalized branch.

## Re-run checks

From the generalized checkout root:

```bash
python scripts/check_notebooks.py
python -m compileall -q hockey_config.py scripts tests
python -m unittest discover -s tests -v
python scripts/verify_repository.py --archive
python scripts/download_models.py --variant all --checkpoint both --check
```

The last command requires actual release assets. The dataset command on a full clone additionally parses annotation contents. The metadata-only equivalent is `python scripts/verify_repository.py --tree-json /absolute/path/tree.json --archive`; it checks names and recorded sizes only. The `.onnx` size check is not a model-load test, and size verification does not replace hashing.

## Not executed / not verified

- Full fresh binary clone and byte-content dataset validation. Inventory checks used remote paths/sizes, rather than decoded image or label files.
- Dependency installation/resolution, `pip check`, or platform-specific GPU/provider compatibility. The pinned direct-dependency baseline is proposed for execution, not a tested environment lock.
- Actual release binary transfers or hashing of downloaded release files; the manifest digests are published metadata. Unit tests use synthetic bytes.
- VIP-HTD download, complete upstream frame validation and training. The preparation script was tested with small synthetic sequence fixtures only.
- ReID/detector training, ONNX export/load/equivalence tests, GPU/CPU tracking, video codec output, calibration accuracy or historical-score reproduction.
- Drive/GitHub binary checksums or complete original clip coverage. The Drive connector exposed 11 top-level project items and eight match directories, but returned no files inside those match folders, `videos`, or `ReID_Checkpoints`. An empty listing is inconclusive.

GitHub contains only `clips/CAR_VS_NYR/001.mp4` and `002.mp4`; seven of the eight Drive match-folder names have no corresponding files under `clips/`. Even for the two archived clips, binary equality against Drive remains unverified. Fetching upstream VIP-HTD later would not, by itself, prove equivalence to the original Drive clips.

## Changes that can alter outputs

Sorted seeded data preparation/splits, environment versions, tracker parameter naming corrections, CPU/CUDA precision choice, empty-frame handling, custom stitching RGB/ImageNet normalization and final CSV persistence can change outputs relative to the original notebooks. The original code/results remain on main. No new performance or accuracy claims are made from this adaptation.
