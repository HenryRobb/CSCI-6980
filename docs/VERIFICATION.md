# Verification record — December 4, 2026

The [final Drive preservation audit](../DRIVE_PRESERVATION_AUDIT.md) supersedes the initial search-only, metadata-only preservation review. It gives the complete current inventory, per-category evidence, recoverable ice reference, external archive reconstruction method and known original label defects.

## Actual preservation checks completed

- Fully cloned main commit `ea9806de9ad4845026e08c158aef234e61a77a36`: 8,529 tracked files. Independently computed SHA-256 for every tracked file.
- Traversed all returned pages of the Drive project: 31 root items, 35 directories including root, 49 pages, 8,532 files. No listing errors or unresolved shortcuts.
- Retrieved SHA-256 metadata for all 8,526 non-native Drive files. Of these, 8,504 exactly match GitHub file hashes and 16 CSVs are byte-identical after CRLF-to-LF conversion. All four actual release assets were downloaded and verified against expected sizes/SHA-256, then passed an offline check; these hashes also match Drive.
- Compared all populated values from two native Sheets with archived XLSX data, including a formula-mode read; compared all retrieved text from four native Docs with Word exports. All ten embedded images in the GPU report match a fresh export by SHA-256.
- Confirmed both CAR_VS_NYR clips by hash. Seven other match folders have complete empty listings, superseding the earlier inaccessible-folder characterization. This does not audit historical deleted content.
- Confirmed image/annotation filename pairing: 2,101 SHL, 1,680 train, 421 validation, no overlap and full SHL split coverage.
- Ran full annotation parsing against the fresh clone. It finds nine pre-existing source boxes with center X above 1, mirrored in train/validation labels (18 reported locations). The strict verifier exits with failure for those preserved data defects; these were not visible to the earlier metadata-only check.

All 8,532 current Drive files are covered under the author's equivalence criterion: 8,530 verified counterparts, the documented VIP-HTD dataset/ZIP recreation route, and an ice screenshot recoverable from preserved footage. The author confirmed that the omitted MOV itself is dispensable. See the [ice-reference guide](../ice_reference_recreation.md). Full VIP-HTD rebuilding remains unexecuted and is recorded as an execution-validation limit.

## Portable-code checks completed

- **12 unit tests passed:** download reuse, corrupt/oversized/interrupted response handling, atomic replacement and cleanup; invalid/missing/orphan/duplicate annotations; split leakage; paths with spaces and external data roots; unique outputs; archived-directory output protection; and VIP preparation preservation, missing frames and duplicate names.
- **18 notebooks / 176 code cells passed** Python syntax and portability checks, including checks for stale output and mandatory personal Drive setup.
- All 18 configuration cells executed with simulated CPU availability. That check tests root discovery and output creation, not real PyTorch availability or model execution.
- Helper scripts and tests compiled successfully with a workspace-local bytecode cache.
- Published source-file hashes were compared with the locally checked files. Main changes remain documentation only; original research artifacts are preserved. No PR or merge was created.

## Re-run checks

From the generalized checkout root:

```bash
python scripts/check_notebooks.py
python -m compileall -q hockey_config.py scripts tests
python -m unittest discover -s tests -v
python scripts/verify_repository.py --archive
python scripts/download_models.py --variant all --checkpoint both --check
```

The archive verification command is **expected to fail** on the nine original out-of-range source boxes and their split copies. File pairing and size checks pass. Do not interpret that failure as missing files or silently modify historical annotations to make the command green. A data-cleaning experiment belongs on the generalized branch with its effects recorded.

`--tree-json /absolute/path/tree.json --archive` checks names and recorded sizes only and therefore cannot detect these label-content defects. It refuses a truncated tree. Release `--check` requires downloaded assets and verifies exact sizes/hashes. No size or checksum check establishes model loadability by itself.

## Still not executed

- Installation/resolution and `pip check` for the proposed complete ML dependency baseline; actual CPU/CUDA/ONNX provider compatibility.
- Full VIP-HTD acquisition, sequence/frame/annotation parity with the original ZIP, or byte-identical ZIP reproduction. Upstream revision `2b3c35a0078d8e56e80b498acdf9b822a235cef4` was inspected for the 14/1/7 personnel sequence layout and every clip's `gt/`, `img1/`, `seqinfo.ini` structure; the original research's upstream revision is unknown.
- Detector/ReID training, real ONNX loading/export/equivalence, video inference/codec output, calibration accuracy or historical-score reproduction.
- The original `Dart_Empy_Ice.mov` bytes are not mirrored. They are not required under the author's clarified criterion, since a suitable frame from preserved footage supplies the needed ice-reference image.
- Google collaboration metadata, comments, permissions and revision history are outside the content-equivalence audit. Native document page layout was not rendered/compared.

## Behavior changes on generalized

Sorted seeded data preparation/splits, dependency versions, tracker parameter-name corrections, CPU/CUDA precision selection, empty-frame handling, custom stitching RGB/ImageNet normalization and final CSV persistence can change results relative to main. The original code/results remain on main. No new performance or accuracy claims follow from source checks or file preservation.
