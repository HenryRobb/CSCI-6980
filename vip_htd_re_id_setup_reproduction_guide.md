# Reconstructing the VIP-HTD Dataset & Custom ResNet50 Re-ID Pipeline

Because the raw `VIP-HTD` dataset archive (`external_player_data.zip`, ~13.23 GB) exceeds GitHub's repository and release asset file limits, it is excluded from this repository. Follow the step-by-step instructions below to pull the upstream dataset, reformat the identity directories, retrain the custom ResNet50 Re-ID model (or export it to ONNX), and integrate it into the BoT-SORT tracking pipeline.

---

## 1. Environment & Dependency Prerequisites

Ensure your environment matches the exact package versions used in this repository to prevent Python 3.12+ / NumPy 2.x incompatibilities with `boxmot`:

```bash
# Install GPU-enabled PyTorch (CUDA 12.1)
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

# Install tracking, ONNX export, and utility dependencies
pip install ultralytics boxmot==17.0.0 onnx onnxruntime-gpu "numpy<2"
```

---

## 2. Clone the Upstream VIP-HTD Repository

The raw player crops and annotations are hosted in the public **VIP-HTD** (Video-based Ice Hockey Player Tracking Dataset) repository.

1. Open a terminal (or a Google Colab cell) and clone the upstream repository:
   ```bash
   git clone https://github.com/harshap-ai/VIP-HTD.git
   ```
   *(Note: Because the repository contains tens of thousands of individual player crop images totaling ~14 GiB, cloning over the network takes roughly 10–15 minutes depending on connection speed.)*

2. Verify that the `personnel-level-format/` directory exists inside the cloned folder and contains the `train/`, `validation/`, and `test/` subdirectories.

---

## 3. Reformat the Dataset Directory Structure (`VipToZip.ipynb`)

The training pipeline expects a flattened directory structure organized by game clip and player identity (`<CLIP_NAME>/<PLAYER_ID>/*.jpg`) rather than nested `train/validation/test` splits.

1. Open `VipToZip.ipynb` in Jupyter or Google Colab.
2. Update the path variables at the top of the extraction cell to match your local or Colab directory:
   ```python
   import shutil
   from pathlib import Path

   source_repo = Path("./VIP-HTD")                  # Path to cloned VIP-HTD repo
   temp_dest_dir = Path("./external_player_data")   # Output directory for flattened clips

   personnel_dir = source_repo / "personnel-level-format"
   original_splits = ["train", "validation", "test"]

   for split in original_splits:
       split_dir = personnel_dir / split
       if split_dir.exists():
           for clip_folder in split_dir.iterdir():
               if clip_folder.is_dir():
                   destination_clip_path = temp_dest_dir / clip_folder.name
                   shutil.copytree(clip_folder, destination_clip_path, dirs_exist_ok=True)
                   print(f"Extracted: {clip_folder.name}")
   ```
3. *(Optional — Archiving for Cloud Persistence)* If running in Google Colab and saving the dataset as a single archive for faster future sessions, compress the flattened folder and delete the raw clone to reclaim disk space:
   ```python
   shutil.make_archive("./external_player_data", "zip", temp_dest_dir)
   ```
   ```bash
   rm -rf ./VIP-HTD ./external_player_data
   ```
4. Once complete, `./external_player_data` will contain **22 game clip sequences** encompassing **992 unique player identities**.

---

## 4. Train & Export the Custom ResNet50 Re-ID Model

If you want to retrain the domain-adapted ResNet50 Re-ID feature extractor from scratch on the reconstructed `VIP-HTD` dataset (rather than using the pre-exported `resnet50_vip_reid.onnx` weights already included in this repository):

### A. Training (`reid_model_training.ipynb`)
1. Open `reid_model_training.ipynb` and point `DATA_DIR` to `./external_player_data`.
2. Ensure `format_custom_reid.ipynb` logic is applied so images are resized to `256 x 128` (`H x W`) and normalized with standard ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
3. Run the training loop. The network uses a **ResNet50** backbone outputting **512-dimensional L2-normalized embeddings**, trained jointly with **Cross-Entropy ID Classification Loss** and **Triplet Margin Loss**.
4. Save the resulting checkpoint (e.g., `resnet50_vip_reid_v1.pt`).

### B. Exporting to ONNX for BoxMOT Compatibility
`boxmot==17.0.0` loads custom feature extractors via ONNX rather than raw PyTorch `.pt` state dictionaries. Export the trained model in `.eval()` mode (so `forward()` returns only the 512-D embedding tensor):

```python
import torch

# Initialize architecture and load trained weights
model = ResNet50ReID(num_classes=992, embedding_dim=512)
model.load_state_dict(torch.load("resnet50_vip_reid_v1.pt", map_location="cpu"))
model.eval()

# Export to ONNX (256x128 RGB crop input -> 512-D embedding output)
dummy_input = torch.randn(1, 3, 256, 128)
torch.onnx.export(
    model,
    dummy_input,
    "resnet50_vip_reid.onnx",
    input_names=["images"],
    output_names=["embedding"],
    opset_version=17
)
```

> **Important ONNX External Data Note:** PyTorch's ONNX exporter splits large weight tensors into two files: `resnet50_vip_reid.onnx` (graph definition) and `resnet50_vip_reid.onnx.data` (binary weights, ~93.6 MB). **Both files must remain in the exact same directory** when loading the model.

---

## 5. Run BoT-SORT Tracking with the Custom Re-ID Weights

Once `resnet50_vip_reid.onnx` (and `.onnx.data`) plus your YOLOv8 detector weights (`v22_best.pt` from the `v1.0-assets` GitHub Release) are in place:

1. Open `YOLO_customreid_Tracking_BoTSORT.ipynb`.
2. Verify that `MODEL_PATH` points to `v22_best.pt` and `reid_weights` points to `Path("resnet50_vip_reid.onnx")`.
3. Confirm the tracker initialization uses `boxmot==17.0.0` syntax (passing `reid_weights` directly activates Re-ID automatically without needing an Ultralytics `with_reid` flag):
   ```python
   from pathlib import Path
   from boxmot import create_tracker

   tracker = create_tracker(
       tracker_type="botsort",
       tracker_config=config_path,
       reid_weights=Path("resnet50_vip_reid.onnx"),
       device="cuda:0",
       half=True
   )
   ```
4. Execute the notebook to generate torso-aligned `(Cx, Cy)` player trajectory CSVs, then pass the output into `MOTA_calculator.ipynb` (with orphan-blip smoothing enabled) to reproduce the benchmark scores.