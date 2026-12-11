# Stage 1 inference logic (current runtime)

Stage 1 is everything that runs **before** any language model: decode → ROI → motion gate → pose →
context objects → tracking → behaviour state machine. It runs once per camera, as an Apex `<ApexFlow>`
executed by `apex_vision.sdk.ApexRuntimeEngine` with the `theft_recognition_plugin` tool set.

## Where the code lives

| Layer | File |
|---|---|
| Engine entry / orchestrator | `ai_engine/main.py` → `ai_engine/inference/gpu_scheduler.py::EngineOrchestrator(ApexRuntimeEngine)` |
| Per-camera pipeline build (parameters) | `ApexVision/apex_vision/sdk/runtime.py` (~L478 `_build_camera_pipeline`) |
| Node tools | `ApexVision/plugins/theft_recognition_plugin/` — `motion_gate_tool.py`, `pose_detector_tool.py`, `context_detector_tool.py`, `botsort_tool.py`, `behavior_gate_tool.py` → `behavior_core.py`, `shelf_delta.py`, `reid_embedder.py`, `batch_broker.py` |
| Flow definition | `runtime_data/wardex.apex` (one `ApexFlow` per camera) |
| Camera/zone config | `runtime_data/cameras.json` (regenerated from the SQLite `SETTINGS`/`CAMERAS` rows) |

> `ai_engine/tracking/*` and `ai_engine/rtsp/stream_worker.py` are the standalone mirror of the same
> logic; the running engine reports `runtime: apex_vision` and executes the flows, so the plugin is
> the authoritative implementation.

## Pipeline per camera

```
Image Source → ROI Zone Manager → Motion Gate → YOLO Pose → Context Object Detector
     68×…         zones → pixels    activity/zoom   persons+17kpt   bags/baskets/phones
                                                          ↓
                                              BoT-SORT Tracker (ReID)
                                                          ↓
                                              Behavior Gate (state machine)
                                                          ↓  candidate + 2×3 grid + ring frames
                                              VLM Audit (Stage 2)
```

### 1. Image Source

- `source_type = File` when the URL is an existing local file, else `IP Stream`.
- One decoder per camera: `cv2.VideoCapture` (FFmpeg/OpenCV, user-mode). Local MP4s loop and reset
  the ring buffer at EOF; RTSP uses `CAP_PROP_BUFFERSIZE=1` and reconnects on read errors.
- `sub_stream_url` is carried in the config but **not opened** — Stage 1 analyses the main stream.

### 2. ROI Zone Manager

- Converts normalised rect/polygon zones to pixel geometry; exposes `Zones`, `Union_ROI`,
  `Aisle_Crop` (union crop when zones cover < 75 % of the frame).
- Zones drive the motion mask and the behaviour gate's shelf/aisle membership. Cameras without
  zones still run (motion mask = whole frame).

### 3. Motion Gate (CPU, cheap gate)

- Downscale to **160×90**, grayscale, 5×5 Gaussian blur.
- Absolute difference against a background reference refreshed every **0.35 s**.
- A pixel is "changed" when `|Δ| > 16`; motion fires when the changed ratio inside the union of ROI
  zones is ≥ **0.5 %**.
- Hysteresis: once fired, `Active` stays true for **3 s** (`tail_sec`) after the last motion.
- Emits `Motion_ROI`: a square crop (≥ **300 px** side) centred on the motion bounding box, only when
  that crop is < 65 % of the frame. Pose can use it as a second-chance search window.
- **Bypass optimisation:** when idle *and* no track is armed *and* not preview-only, the node
  publishes `Inactive_Branches = node_pose,node_bags,node_tracker,node_behavior,node_vlm`, so frames
  with an empty aisle cost only the motion diff. A camera with an armed track keeps the full
  pipeline running even after motion stops.

### 4. Scheduler / FPS model

- `target_fps` (default **8**, clamped 2–15); `idle_fps` (default **3**).
- A camera runs at `target_fps` when it is "hot" — motion active, a track armed, or a local file whose
  clip detection has not finished — otherwise it runs at `idle_fps`.
- One frame in flight per camera, dispatched to a `ThreadPoolExecutor` (8 worker threads), so cameras
  are independent and a slow model only delays its own camera.

### 5. YOLO Pose (person detector + skeleton)

- `models/yolo11n-pose.onnx`, 640×640 letterbox, `confidence 0.25`, NMS IoU `0.5`, CPU/DirectML.
- Outputs person boxes plus **17 COCO keypoints**; skeletons are not drawn for the engine path.
- Shares one ONNX session per model across all cameras through `DynamicBatchBroker`: up to **8**
  images coalesced with a **6 ms** wait (DirectML forces batch = 1). This is why the health payload
  shows `avg_batch_size ≈ 2.5` for pose.
- If the full frame yields no persons, the motion zoom crop is re-run as a fallback.

### 6. Context Object Detector (bags, baskets, phones, bottles)

- `models/yolo11n.onnx`, 640 letterbox, classes:
  `backpack, handbag, suitcase, tote bag, shopping basket, shopping cart, cell phone, smartphone, bottle`.
- `confidence 0.25`, NMS IoU `0.45`.
- Strided: runs every **3rd** frame normally, every **2nd** frame while a track is armed; results are
  reused for up to **0.55 s**; skipped entirely when the frame has no persons.
- These boxes become "vessels" for the behaviour cues (bag in frame, basket = benign, phone = suppress)
  and feed `armed_bag_contact`.

### 7. BoT-SORT Tracker

- `botsort.yaml`, ReID enabled, `frame_rate 8`, GMC off; assigns stable track IDs and trails.
- Emits per-track phase (REACH / TUCK / BLADED / CROUCH) and the `armed` flag used by the overlay.

### 8. Behaviour Gate — the state machine that decides

Per track, every processed frame:

1. **Zone bookkeeping** — enters/exits the aisle/shelf zones, accumulates `dwell`.
2. **Cues** from keypoints + vessels:
   - `reach` — wrist above/beyond a shelf edge, arm extended;
   - `tuck` — wrists converge into the torso/hip band and stay there (`tuck_confirm_sec` 0.3 s);
   - `bladed` — torso turned away from camera with hands hidden (`GARMENT_HOLD_SEC` 1.4 s);
   - `crouch` — hips/knees collapse below shelf height near a bag;
   - `bag_stuff` / `garment_hide` / `crouch_hide` — sustained concealment next to a personal bag or
     under clothing.
3. **Shelf-delta corroboration** — a localised shelf-occupancy comparison (before/after patch around
   the reach) can confirm "item left the shelf".
4. **Suppression** — store basket/cart in hand, phone distraction, and staff ReID match
   (180 s suppression) all veto triggering.
5. **Arming** — first frame where a trigger hits (`path A`: reach + delta/sustained cue; `path B`:
   corroborated hand-in-bag entry on a near-stationary shopper — see "Path B tightening" below)
   sets `armed_ts`, snapshots the peak evidence frame, bags, ReID
   embedding and colour histogram. This is the red **ARMED** overlay state.
6. **Release / dispatch** — while armed the gate samples frames into the 12 s ring buffer and waits:
   - quiet for `release_wait` (effective **≤ 1.5 s**) → `natural_release` candidate;
   - leaves the zone → `zone_exit` candidate;
   - track lost > **0.8 s** → finalise from buffered samples;
   - browsing/suppressed/no-evidence → reset the episode silently.
7. **Cooldown** — after a dispatch, the track cannot re-arm for `cooldown_sec` (≤ 25 s).
8. **Candidate assembly** — 2×3 chronological grid + ring frames (≤ `max_sequence_frames`, 6–16) +
   reasons list, handed to the VLM node.

## Effective runtime parameters (this machine)

| Parameter | Admin UI / cameras.json | Applied at runtime |
|---|---|---|
| `dwell_sec` | 3.0 | **min(value, 1.5)** → 1.5 |
| `release_wait_sec` | 3.5 | **min(value, 1.5)** → 1.5 |
| `cooldown_sec` | 25 | 25 (capped at 25) |
| `target_fps` / `idle_fps` | 8 / 3 | 8 active, 3 idle |
| motion gate | — | 16 / 0.5 % / 3 s / 0.35 s / 300 px |
| pose | pose model from settings | yolo11n-pose, conf 0.25, IoU 0.5 |
| bags | fixed | conf 0.25, stride 3 (2 armed), cache 0.55 s |
| tracker | fixed | BoT-SORT + ReID, fps 8 |
| behaviour | `strict_path_b=false`, `high_recall_mode=true` | always forced by the runtime |
| max sequence | 14 | 14 |

Consequence worth knowing: **Dwell and Release Wait cannot exceed 1.5 s** today — the runtime clamps
them when it builds the flows, so raising them in Admin Settings has no effect. The runtime also
overwrites the flow's node parameters from `cameras.json` on every start, so hand-editing those node
values in the Apex Flow Editor is discarded at the next engine launch.

## Measured behaviour on the current box

- 10 configured cameras (6 local MP4 files, 4 unreachable RTSP), CPUExecutionProvider (no GPU).
- Pose: 303 214 batched requests / 120 423 batches (avg 2.52 per batch); bags: 2 892 requests.
- 8 worker threads, `idle_fps 3`, engine process ≈ 2 GB RAM, ~7.7 of 16 logical cores while all ten
  streams are being decoded — i.e. Stage 1 is CPU-bound at this camera count, not network-bound.

## Tuning cheat-sheet

| Goal | Knob |
|---|---|
| Fewer false candidates | lower `dwell` isn't possible (<1.5 s); use `cooldown` ↑, tighter ROI zones, or `strict_path_b` in code |
| Faster capture start | motion gate `tail_sec` ↑ / `ratio_thresh` ↓ |
| Less CPU | fewer cameras, `target_fps` ↓, `idle_fps` ↓, GPU provider (DirectML/CUDA), sub-stream input (needs code change) |
| Fewer bag detections | `infer_stride` ↑ (costs recall on concealment) |
| Less VLM spend | `max_sequence_frames` ↓, alert threshold ↑, daily budget |

---

## Path B tightening (2026-12-02)

Path B ("shelf-free tuck") used to arm on `(in_core OR occluded) and norm_speed <= 0.45`, i.e. a
shopper whose wrists were momentarily undetected while moving slowly. That produced `shelf_free_tuck`
candidates on ordinary browsing and on walkers, with no shelf, bag or garment evidence.

Guards now applied in `behavior_core.py` (`_path_b_garment_condition` + inline checks):

| Guard | Default | Effect |
|---|---|---|
| `path_b_require_bag` | `True` | Path B needs wrist contact with a personal bag (no shelf-free arming on hand-at-torso alone) |
| `path_b_max_speed` | `0.25` body-heights/s | near-stationary only (was 0.45 for the garment cue) |
| `path_b_min_stopped_sec` | `1.5` s | must stand still before Path B becomes eligible (was 1.0 s) |
| `path_b_ignore_occlusion_only` | `True` | an occlusion cue (`elbow seen, wrist missing`) never satisfies the cue |
| `path_b_bag_hold_sec` | `0.60` s | sustained hand-in-bag time (was 0.35 s in high-recall mode) |
| `path_b_require_bag_crouch` | `True` | crouch concealment needs bag contact or a confirmed shelf delta |
| `path_b_require_fresh_bag_entry` | `True` | the hand must have been outside the bag within `path_b_bag_fresh_sec` (1.5 s); resting inside an open tote = carrying, not stuffing |
| occlusion corroboration (`raw_tucked`) | always | `occluded` only counts as a tuck when combined with `in_personal_bag`, `in_core` or `two_hands_torso` |

All eight are exposed as Behaviour Gate node parameters (visible in the Apex editor) and read with
those defaults when the runtime rebuilds a flow, so no `runtime.py` change is required. Setting
`path_b_require_bag=False` restores a recall-biased variant that also accepts tight-core + bladed.

Regression coverage: `ApexVision/tests/test_path_b_tightening.py` (cue-level truth table) and
`ApexVision/tests/test_path_b_scenarios.py` (synthetic `step()` scenarios: walking with undetected
wrists, stationary browsing, walking with a bag nearby, fresh stuffing, and carrying an open bag).
