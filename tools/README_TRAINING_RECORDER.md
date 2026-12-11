# Wardex Action-Recognition Training Data Recorder

`tools/record_training_data.py` is a **separate, on-demand** dataset recorder. It never starts automatically with Wardex — it only runs when you launch it.

## Quick Start

1. **Auto-record around live Wardex triggers (recommended while Wardex is running):**
   ```powershell
   python tools\record_training_data.py --cameras cam_24,cam_27,cam_28
   ```
   Or double-click `tools\record_training_data.bat`.

2. **Record labeled staged demos (continuous 15s clips or manual `Enter` captures):**
   ```powershell
   python tools\record_training_data.py --cameras cam_28 --capture continuous --label concealment --clip-sec 15
   ```

3. **Run standalone if Wardex is closed (direct RTSP + local ONNX Pose/BoT-SORT):**
   ```powershell
   python tools\record_training_data.py --mode rtsp --cameras cam_24
   ```

## Interactive Terminal Commands
- **`Enter`**: Capture a pre/post sample on all active cameras immediately.
- **`r cam_24 concealment`**: Capture a sample on `cam_24` with label `concealment`.
- **`l normal_browsing`**: Change the active label for subsequent captures.
- **`q`**: Stop cleanly.

## Recorded Sample Structure (`training_data/session_<UTC>/samples/<sample_id>/`)
- `raw_full.mp4` — Clean un-annotated full-frame video (for VideoMAE / SlowFast / VLM fine-tuning).
- `person_crop_t<id>.mp4` — Stabilized `384x384` person-centered crop video.
- `tracks_pose.jsonl` — Per-frame tracks, bboxes, 17 COCO keypoints, bag boxes, and motion ROI.
- `skeleton_t<id>.npz` — Ready-to-load NumPy tensors (`keypoints` `(T,17,3)`, `keypoints_px` `(T,17,3)`, `bboxes` `(T,4)`, `timestamps` `(T,)`, `bag_proximity` `(T,)`, `roi_flags` `(T,2)` `[in_aisle_poly, wrist_in_shelf_poly]`).
- `metadata.json` — Camera metadata, polygon/rect ROIs, Stage 1 cues, VLM verdict (auto-attached when VLM finishes), and human label.
