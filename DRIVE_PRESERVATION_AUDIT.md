# Google Drive Preservation Audit — December 4, 2026

**One confirmed source-file gap remains: `videos/Dart_Empy_Ice.mov`. Do not delete the original Drive project yet.** Almost all material is already preserved in GitHub with content verification; the external VIP-HTD ZIP has a documented reconstruction route, but that reconstruction has not been executed and compared with the original ZIP.

This report supersedes the earlier search-based statements that only 11 root items were visible and that clip/video/checkpoint contents could not be listed. Direct paginated folder listing exposed the complete current inventory. Search results were not a complete folder inventory.

## Scope and evidence

- Source: the [original Drive project folder](https://drive.google.com/drive/folders/1JhcXbhnFNf00m0eD6k5okwt-K7V_5fzl).
- GitHub snapshot compared: main commit `ea9806de9ad4845026e08c158aef234e61a77a36`, a full fresh clone containing 8,529 tracked files.
- Drive traversal: **31 immediate root items**, **35 directories including the root**, **49 listing pages**, **8,532 files**. All returned continuation tokens were followed; no listing errors or unresolved shortcuts were found.
- All **8,526 non-native Drive files** exposed SHA-256 checksums, which were retrieved successfully. Every tracked file in the GitHub clone was independently hashed locally.
- The remaining six Drive files are four native Google Docs and two native Google Sheets; these were compared with their Word/Excel exports at the text/data level. The image-bearing GPU report's ten embedded images were also compared by SHA-256 against a fresh native DOCX export.
- An 8,532-row per-file CSV inventory accompanies this audit in the chat output. It records relative paths, classifications, counterpart paths, byte sizes and available checksums, without publishing individual Drive access URLs.

The GitHub snapshot was read-only for this audit. The documentation updates preserve all original notebooks, annotations, datasets, models and results on main. The generalized branch remains a separate adaptation branch, with no PR or merge requested.

## Complete file classification

| Classification | Drive files | Verification |
| --- | ---: | --- |
| Exact files already tracked in GitHub | **8,504** | Drive SHA-256 equals the independently computed hash of the corresponding GitHub file. This includes dataset images/labels, notebooks, eight ReID checkpoints, both custom ONNX files, archived videos/clips, papers, metrics and other stored artifacts. |
| CSVs with line-ending-only differences | **16** | Replacing CRLF with LF makes the bytes identical. Row order, headers, values and numeric text are unchanged; no numeric tolerance or re-evaluation was needed. |
| Large YOLO checkpoints in the release | **4** | Drive checksums match the release's published SHA-256 values and exact byte sizes. See the release transfer check below. |
| Native Google Docs with Word equivalents | **4** | Complete retrieved document text matches exported Word text after whitespace normalization. The GPU report also preserves all ten image contents byte-for-byte. |
| Native Google Sheets with Excel equivalents | **2** | All populated cell values match the archived XLSX data: 137 rows × 18 populated columns for ground truth; 1,429 rows × 7 populated columns for early trajectories. Formula-mode reads returned the same values, with no additional formula expressions. |
| External archive with a reconstruction guide | **1** | `external_player_data.zip`; upstream layout checked and manual/script preparation documented. Full reconstruction and comparison remain unexecuted. |
| Missing source video | **1** | `videos/Dart_Empy_Ice.mov` has no GitHub counterpart or established reconstruction recipe. |
| **Total** | **8,532** | Every currently listed Drive file is classified. |

Matching exported native document content does not preserve Google collaboration metadata, revision history or guarantee identical page layout. This audit addresses the research content, data and stored binaries, rather than Drive sharing state or historical deletions.

## Confirmed missing video

Exact Drive name: **`videos/Dart_Empy_Ice.mov`** (the spelling `Empy` is the source filename).

- Size: **254,996,600 bytes**.
- SHA-256: `25666ed2901ce4dc88894b32e4cd6d68b85a9a09b8f9f7db4a6d9153bbb827ff`.
- GitHub status: absent from the compared tree and existing release assets.
- Reconstruction status: no source acquisition/extraction recipe establishes an equivalent original video. It should not be substituted with another rink video on the basis of its name.

**Required preservation action:** copy the original video to a GitHub release or another durable archive, verify the above checksum, and add its download/location mapping to the repository. At approximately 255 MB it exceeds GitHub's ordinary per-file Git limit, so it should be handled as a release asset rather than added as a regular Git blob. The connected GitHub editing tools do not expose release-asset upload, and this audit has not uploaded the file. Until that action is complete, the repository cannot be certified as containing or recreating every source file.

## VIP-HTD archive: equivalent reconstruction, not an identical ZIP promise

Drive `external_player_data.zip` is **14,200,271,821 bytes** (approximately 14.20 GB / 13.23 GiB), SHA-256 `ef673e798d95ba6d16561bc8bfb6aec5e80e295e3906cf4147532d036fdc1c5b`.

It is intentionally absent from GitHub. The [VIP-HTD guide](vip_htd_re_id_setup_reproduction_guide.md) now includes a **manual file-manager preparation method** as well as the script/notebook path. A person can acquire the upstream source, copy complete clip sequences from the three split folders into a new directory, retain each `gt/gt.txt` and `img1/` layout, check duplicates and frame references, and optionally create the ZIP expected by the original Colab extraction cell.

At the inspected upstream commit [`2b3c35a`](https://github.com/harshap-ai/VIP-HTD/tree/2b3c35a0078d8e56e80b498acdf9b822a235cef4), personnel-level format has **22 sequences**: 14 train, 1 validation and 7 test. Every sequence directory exposes `gt/`, `img1/` and `seqinfo.ini`. This confirms the documented source organization. It does not prove that every frame was downloaded, or establish parity with the original Drive ZIP; the research did not record the upstream revision used to create that ZIP.

Keep the original ZIP until a replacement has been built and its sequence/frame/annotation inventory compared. ZIP timestamps/compression can differ even for equivalent extracted research data. Archived ReID checkpoints and ONNX files are already preserved and do not require retraining to recover the original model.

## Clip-folder coverage

The complete direct listings currently return:

| Drive match folder | Listed files | GitHub counterpart |
| --- | ---: | --- |
| `CAR_VS_NYR` | 2 | Both `001.mp4` and `002.mp4` are SHA-256 identical to GitHub. |
| `CAR_VS_BOS`, `CGY_VS_DAL`, `CHI_VS_TOR`, `CNTRL_VS_PAC_2019`, `PIT_VS_SJ`, `PIT_VS_WAS`, `STL_VS_SJ` | 0 each | No file missing from the current returned inventory. Git does not preserve empty folders. |

This supersedes the earlier assertion that seven match folders' contents were inaccessible. It is a statement about the current complete listing, not proof that those folders never held files or that historically deleted files can be recovered.

## Dataset preservation and newly observed label issues

All detector images and annotations match Drive by SHA-256. Basename checks confirm 2,101 SHL pairs, 1,680 training pairs and 421 validation pairs, no missing/orphan pairs, no train/validation filename overlap, and full SHL coverage by the checked-in split.

Full annotation-content validation, now run against the fresh clone, reports **nine out-of-range boxes across six SHL annotation files**, mirrored in the corresponding train/validation labels (18 reported locations across source and split copies). Each has normalized center X greater than 1. These are preserved source-data issues, not missing files or changes introduced by the generalized branch.

| Source annotation | Lines |
| --- | --- |
| `SHL/annotations/0089a51f-938b-42c3-94c0-df9e1a06b13b.txt` | 11 |
| `SHL/annotations/812fd6c5-1f8b-4bfe-a7fb-8b4457c18c97.txt` | 11 |
| `SHL/annotations/d1c4a334-650a-4025-90d5-8f3499dbcd83.txt` | 5, 11 |
| `SHL/annotations/ec82ed5d-e4ef-42ee-98a6-45ec16006adc.txt` | 10, 11, 15 |
| `SHL/annotations/ee8439f7-59e1-4acb-9e21-9525adfa75d5.txt` | 11 |
| `SHL/annotations/f4b8c0c2-81cb-4915-8090-e15f5d0cf29e.txt` | 16 |

The strict generalized verifier consequently exits with a failure when parsing the original archive, even though all file-pairing and preservation checks pass. No labels have been silently clipped, dropped or corrected. Any future cleanup should be a separate documented experiment on the generalized branch; it would change the training data and potentially the results.

## Release transfer check

**All four actual release assets were downloaded and passed size/SHA-256 verification.** A second offline `--check` passed for all four. Their verified hashes equal the original Drive checkpoint hashes. This proves the available release binaries match the Drive copies; it does not load or execute the models.

## Execution limits

The archive was freshly cloned and its stored binaries/content compared; that is stronger than the earlier metadata-only review. It does **not** execute detector/ReID training, ONNX loading/export, video inference, calibration or historical-score reproduction. The generalized dependency environment has not been installed or validated as a complete ML stack. The utility tests and notebook source checks are recorded separately in the generalized verification guide.

The preservation conclusion is therefore: **8,530 current Drive files have verified GitHub/release equivalents; one external ZIP has a documented but unvalidated reconstruction route; one original video still needs preservation.**
