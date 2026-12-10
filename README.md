# Real-Time Vehicle Detection, Tracking, and Speed Estimation

Academic Digital Image and Video Processing laboratory project implementing monocular highway vehicle detection, multi-object tracking, perspective homography mapping, and smoothed vehicle speed estimation on `highway.mp4`.

## Experiment Configuration

- **Input video:** `highway.mp4` (`2160 x 3840`, `~29.97 FPS`, `907` frames, `~30.26 s`)
- **Experiment parameter:** `K = 2`
- **Smoothing window:** `5 + (K mod 6) = 7` frames (`~0.200 s` span across 6 frame intervals)
- **Detector:** Pretrained Ultralytics `YOLOv8n` (`yolov8n.pt`) for COCO vehicle classes (`car`, `motorcycle`, `bus`, `truck`)
- **Tracker:** `ByteTrack` (`bytetrack.yaml`) via Ultralytics tracking API
- **Calibration defaults:** `LANE_WIDTH_METRES = 3.5 m`, `ROAD_LENGTH_METRES = 20.0 m` (**ASSUMED** longitudinal distance until physically measured on-site)

---

## Project Structure

```text
vehicle_speed_estimation/
├── highway.mp4
├── main.py                  # End-to-end pipeline entry point
├── config.py                # Centralized parameters and thresholds
├── calibration.py           # Stage A: Interactive 4-point homography calibration & BEV
├── vehicle_detection.py     # Stage B: YOLOv8n vehicle detection wrapper
├── vehicle_tracking.py      # Stages C & D: ByteTrack + bottom-centre road projection
├── speed_estimation.py      # Stage E: 7-frame least-squares speed estimation & safeguards
├── visualization.py         # Stage F: Video annotation, Pandas CSV export, Matplotlib plot
├── requirements.txt
├── README.md
├── calibration/
│   ├── homography.npy
│   ├── calibration_points.json
│   └── birds_eye_view.png
├── output/
│   ├── annotated_video.mp4
│   ├── vehicle_speeds.csv
│   └── speed_graph.png
└── utils/
    ├── __init__.py
    └── video_utils.py       # Video I/O, aspect-preserving display resize, CUDA/CPU check
```

---

## How to Run

Activate the existing virtual environment and run the main script:

```bash
source venv/bin/activate
python main.py
```

Optional flags:

- `python main.py --recalibrate` — Force interactive 4-point homography recalibration.
- `python main.py --no-display` — Process and save outputs without opening an OpenCV window.
- `python calibration.py` — Run Stage A calibration standalone.

During live playback, press **`Q`** in the video window to quit early (frames processed up to that point are still saved and exported).

---

## How to Select Calibration Points (Stage A)

When calibration runs interactively on frame 0:

1. Select a **short, locally straight and planar** section of one highway lane in the near foreground (avoid the distant curved highway section).
2. Click **exactly four points** in this mandatory order:
   - **Point 1:** Near-left lane boundary -> maps to `(0.0, 0.0)` m
   - **Point 2:** Near-right lane boundary -> maps to `(3.5, 0.0)` m
   - **Point 3:** Far-right lane boundary -> maps to `(3.5, 20.0)` m
   - **Point 4:** Far-left lane boundary -> maps to `(0.0, 20.0)` m
3. Controls:
   - **Left-click:** Place point
   - **`Z` / `U` / `Backspace`:** Undo last point
   - **`R`:** Restart selection
   - **`Enter` / `Space` / `C`:** Confirm 4 points and compute homography
   - **`Q` / `Esc`:** Quit calibration

> **Important Calibration Limitation:** Do not judge calibration accuracy merely by whether the warped bird's-eye view looks rectangular. A homography maps *any* convex quadrilateral to a rectangle; if the assumed `20.0 m` longitudinal spacing differs from the true physical distance on the road, all speed estimates will be scaled proportionally. Furthermore, because `highway.mp4` curves in the distance, the planar homography only applies reliably to the local planar region near the calibrated patch.

---

## Output Files & Interpretation

- **`output/annotated_video.mp4`**: Full-resolution (`2160 x 3840`) annotated video at `29.97 FPS` showing the calibrated lane polygon, bounding boxes colored by track ID, bottom-centre road contact dots, `CLASS | ID | SPEED` labels, and a status HUD with a warning whenever an assumed longitudinal distance is used.
- **`output/vehicle_speeds.csv`**: Tabular measurements exported via Pandas with columns:
  - `Frame`, `Timestamp` (`frame_number / FPS`), `Track_ID`, `Vehicle_Class`, `X_Metres`, `Y_Metres`, `Speed_MPS`, `Speed_KMPH`, `Detection_Confidence`.
  - Only valid observations inside the calibrated planar road region with a complete 7-frame window and passing all sanity safeguards are exported. Invalid/warming-up observations are never silently replaced with `0`.
- **`output/speed_graph.png`**: Time-series plot of estimated speed (`km/h`) against video timestamp (`s`) per `Track_ID`.

---

## Error Analysis (Stage D of Experiment)

### A. Frame Rate Error

The video runs at approximately `29.97 FPS` (`30000 / 1001` NTSC frame rate), so each frame interval is:

$$\Delta t_{\text{frame}} = \frac{1}{29.97} \approx 0.03337\text{ s}$$

Over a 7-frame regression window (6 inter-frame intervals), the total temporal baseline is:

$$\Delta t_{\text{window}} = 6 \times 0.03337 \approx 0.2002\text{ s}$$

- **Why video timestamps are mandatory:** Using wall-clock processing time instead of `frame_number / FPS` would introduce massive artificial speed fluctuations whenever YOLO/CPU load varies.
- **Residual timing error sources:** Constant-frame-rate metadata (`29.97 FPS`) can still exhibit slight frame-timing jitter, dropped/duplicated frames during encoding, and rolling-shutter exposure skew (`~5–15 ms`), shifting the effective capture instant of moving vehicles at different vertical image positions.

### B. Perspective and Homography Error

A `3 x 3` planar homography $H$ maps image pixels $(u, v)$ onto a flat road plane $(X, Y, Z=0)$:

1. **Assumed longitudinal scale (`20.0 m`):** Lane width alone (~`3.5 m`) fixes lateral scale, not longitudinal scale. Because `ROAD_LENGTH = 20.0 m` is an **assumed** placeholder until physically measured on-site (for example, UK motorway dashed lane-line pitches are typically `9.0 m` rather than `10.0 m`, meaning two pitches span `~18 m` or less depending on road class), any relative error in longitudinal calibration distance transfers **1-to-1 linearly** into estimated speed:
   $$v_{\text{estimated}} = v_{\text{true}} \cdot \frac{L_{\text{assumed}}}{L_{\text{true}}}$$
   For example, if the true distance between the selected near and far dashes were `15.0 m` instead of `20.0 m`, speeds would read `20 / 15 = 1.33x` (`+33%`) too high even with perfect tracking.
2. **Pixel clicking & foreshortening:** A `2–3 px` click error at the near edge (`~120 px/m`) is only `~0.02 m`, whereas at the far edge or beyond (`< 30 px/m`) a `2–3 px` error causes `~0.10+ m` error and stretches longitudinal scale nonlinearly.
3. **Road curvature and non-planarity:** In `highway.mp4`, the road curves horizontally and slopes vertically in the upper third of the frame. Applying a single local flat-plane homography far up the curve produces systematic projection distortion, which is why the estimator restricts valid speed calculation to the local planar ROI (`Y in [-15, 55] m`, `X in [-12, 20] m`).

### C. Tracking Error

1. **Detection dropouts & class flicker:** Distant or low-contrast vehicles may drop below `conf = 0.25` for a few frames or flicker between `car` and `truck`. Missing frames widen gaps or end tracks prematurely.
2. **Occlusion:** Larger vehicles (trucks/buses) can partially occlude smaller cars in adjacent lanes, compressing or shifting bounding boxes.
3. **ByteTrack ID switches:** If ByteTrack swaps an ID between two nearby vehicles or reuses an ID across a gap, mixing old and new `(X, Y)` coordinates would yield extreme false speeds. The estimator mitigates this with frame-gap resets (`MAX_FRAME_GAP = 10`), step-distance jump checks (`MAX_POSITION_JUMP_METRES = 12.0 m`), and consecutive speed-jump rejection (`MAX_SPEED_JUMP_KMPH = 45.0 km/h`).

### D. Tracking Point Error

1. **Why bottom-centre is used instead of box centre:** Homography models the `Z = 0` road surface. A vehicle's bounding-box geometric centre sits roughly `0.7–1.5 m` above the road (`Z > 0`). From an elevated roadside camera, projecting an elevated point through a ground-plane homography introduces **parallax error** (it maps onto the road *behind* the vehicle, further away from the camera, inflating apparent `Y` and distorting longitudinal velocity). The bottom-centre `( (x1 + x2)/2, y2 )` is the closest 2D bounding-box approximation to the vehicle's road contact patch.
2. **Remaining localization bias:** Because the camera views vehicles at an oblique angle, `y2` often lands on the lower front/rear bumper overhang or shadow rather than the exact midpoint between the four tires, and bounding boxes expand/contract slightly (`±3–10 px`) as aspect ratio changes along the road.

### E. Smoothing Error

Speed is computed by ordinary least-squares (OLS) linear regression over `7` consecutive valid observations (`X(t) = v_x t + c_x`, `Y(t) = v_y t + c_y`, $v = \sqrt{v_x^2 + v_y^2}$):

- **Noise attenuation:** Compared to raw 2-frame finite differences (where `±5 px` jitter over `1` frame at `~40 px/m` creates `±0.125 m / 0.0334 s ≈ ±13.5 km/h` instant noise), fitting a line across 7 samples (`6` intervals) reduces uncorrelated endpoint position noise substantially.
- **Response lag trade-off:** A trailing 7-frame window assumes approximately constant velocity over `0.20 s`, introducing an average lag of `~3 frames (~0.10 s)` during acceleration or braking and attenuating brief speed transients.

### F. Illustrative Numerical Error Budget

> **Note:** No ground-truth radar, lidar, or GPS telemetry exists for `highway.mp4`. The values below are **illustrative assumptions** demonstrating how uncertainty components combine, not experimentally measured accuracies.

We distinguish four uncertainty categories:

1. **Calibration Scale Uncertainty (Systematic Bias — Dominant Term):**
   - Suppose `ROAD_LENGTH = 20.0 m` is assumed, while the true physical marker spacing is within `±15%–30%` (e.g., `15–18 m` vs `20 m`).
   - This acts as a **systematic multiplicative scale error** of `~15%–30%` across all speeds until replaced with a field-measured longitudinal distance.
2. **Measurement Uncertainty (Random Distance & Timing Errors):**
   - Assume over one 7-frame window (`~0.200 s` at `100 km/h ≈ 27.8 m/s`), the vehicle travels `d ≈ 5.56 m`.
   - Illustrative effective regression displacement uncertainty from bounding-box jitter and residual projection error: $\sigma_d \approx 0.25\text{ m} \Rightarrow \text{distance\_error} = 0.25 / 5.56 \approx 4.5\%$.
   - Illustrative frame-timing / shutter jitter uncertainty over the `0.200 s` window: $\sigma_t \approx 0.004\text{ s} \Rightarrow \text{timing\_error} = 0.004 / 0.200 = 2.0\%$.
   - Combining independent random terms in quadrature:
     $$\text{relative\_error} = \sqrt{\text{distance\_error}^2 + \text{timing\_error}^2} = \sqrt{0.045^2 + 0.020^2} \approx 4.9\%$$
     (At `100 km/h`, `±4.9%` corresponds to roughly `±4.9 km/h` random precision spread.)
3. **Tracking Noise:**
   - Single-frame bounding-box jitter (`~2–6 px`) and occasional missed frames (`1–2` frames) are largely smoothed by the 7-frame linear fit, though larger jumps (e.g., `car`/`truck` box resize or partial occlusion) can momentarily bias velocity before safeguards reject extreme spikes.
4. **Model Limitations:**
   - Planar homography cannot model vertical road grade, road curvature outside the calibrated straight patch, or vehicle suspension pitch/height offset of `y2` above `Z = 0`.
