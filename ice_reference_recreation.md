# Recreating the Ice Reference Screenshot

`videos/Dart_Empy_Ice.mov` was used to obtain a screenshot of the ice before play. The project author confirmed that the original video is dispensable: a suitable frame from the preserved videos can supply the required ice-reference image. This makes the reference's purpose recoverable without archiving that particular MOV.

## Manual method

1. Open a preserved source video, such as `videos/Brown_P1.mov`, `videos/tom_annotated.mov`, or `videos/sample.mov`, in a video player.
2. Scrub to a sharp frame that clearly shows the ice and rink markings needed for the task. Prefer an unannotated source video and a frame with the fewest obstructions in the relevant area.
3. Pause and take a screen capture or use the player's frame/snapshot export. Crop out player controls and save the image as `ice_reference.png`.
4. Record the source filename and approximate timestamp with the screenshot. When using it for calibration, choose the appropriate camera/view and establish matching point correspondences for that image.

The required artifact is an adequate view of the ice. The exact original pre-game frame and original MOV bytes are not required under the author's clarified preservation criterion.

## Optional frame export with FFmpeg

From the repository root, with FFmpeg installed:

```bash
ffmpeg -ss 00:00:10 -i videos/Brown_P1.mov -frames:v 1 ice_reference.png
```

Change the input video and timestamp to the frame you selected. Write the screenshot to a new output location when running an experiment, so archived research images remain intact.

## Optional OpenCV method

The generalized branch's environment already includes OpenCV. This snippet can be run independently in a notebook:

```python
from pathlib import Path
import cv2

source = Path("videos/Brown_P1.mov")
output = Path("runs/ice_reference.png")
seconds = 10.0  # Replace with the timestamp selected by inspecting the video.
output.parent.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(str(source))
try:
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read a frame from {source} at {seconds}s")
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"Could not save {output}")
finally:
    cap.release()
```

Choose the reference frame visually; these examples demonstrate extraction rather than automatically selecting the most suitable view.
