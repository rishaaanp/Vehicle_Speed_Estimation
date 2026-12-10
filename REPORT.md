# Laboratory Project Report: Real-Time Vehicle Detection, Tracking, and Speed Estimation Using Computer Vision

**Course:** Digital Image and Video Processing  
**Experiment Parameter:** $K = 2 \implies \text{Smoothing Window} = 5 + (2 \bmod 6) = 7\text{ frames}$  
**Input Video:** [highway.mp4](file:///home/user/Desktop/vehicle_speed_estimation/highway.mp4) (`2160 × 3840`, `29.97 FPS`, `907` frames, `30.26 s`)

---

## 1. Objective & Experiment Questions

This laboratory project implements an end-to-end monocular computer vision pipeline to detect highway vehicles, track them across consecutive frames, map their road contact points to metric road-plane coordinates, and estimate smoothed vehicle speeds in $\text{km/h}$:

- **Part A:** Compute a planar image-to-road homography matrix $H$ from four points of known real-world spacing.
- **Part B:** Detect and track vehicles using pretrained `YOLOv8n` + `ByteTrack`, and project each bounding box's bottom-centre point onto the road plane.
- **Part C:** Estimate each vehicle's speed in $\text{km/h}$ using least-squares linear regression smoothed over a rolling window of $5 + (K \bmod 6) = 7$ observations ($K = 2$).
- **Part D:** Analyze the principal error sources (frame rate, perspective/homography, tracking, tracking-point selection, and smoothing) and construct an illustrative numerical error budget.

---

## 2. System Architecture & Technology Stack

| Component | Technology / Library | Project Module |
| :--- | :--- | :--- |
| Configuration & Constants | Python `pathlib` | [config.py](file:///home/user/Desktop/vehicle_speed_estimation/config.py) |
| Video I/O & Compute Device | OpenCV, PyTorch (`cuda` / `cpu` auto-select) | [video_utils.py](file:///home/user/Desktop/vehicle_speed_estimation/utils/video_utils.py) |
| Stage A: Homography Calibration | OpenCV (`getPerspectiveTransform`, `warpPerspective`), NumPy | [calibration.py](file:///home/user/Desktop/vehicle_speed_estimation/calibration.py) |
| Stage B: Vehicle Detection | Ultralytics `YOLOv8n` (`yolov8n.pt`) | [vehicle_detection.py](file:///home/user/Desktop/vehicle_speed_estimation/vehicle_detection.py) |
| Stages C & D: Tracking & Mapping | `ByteTrack`, `cv2.perspectiveTransform` | [vehicle_tracking.py](file:///home/user/Desktop/vehicle_speed_estimation/vehicle_tracking.py) |
| Stage E: Speed Estimation | NumPy (`polyfit`), `collections.deque` | [speed_estimation.py](file:///home/user/Desktop/vehicle_speed_estimation/speed_estimation.py) |
| Stage F: Visualization & Export | OpenCV, Pandas, Matplotlib | [visualization.py](file:///home/user/Desktop/vehicle_speed_estimation/visualization.py) |
| Pipeline Orchestrator | Python CLI (`main.py`) | [main.py](file:///home/user/Desktop/vehicle_speed_estimation/main.py) |

```mermaid
flowchart LR
    V["Input Video (highway.mp4)"] --> CAL["Stage A: 4-Point Calibration (H)"]
    V --> DET["Stage B: YOLOv8n Detection"]
    DET --> TRK["Stage C: ByteTrack (Track_ID)"]
    CAL --> PROJ["Stage D: Bottom-Centre Projection"]
    TRK --> PROJ
    PROJ --> SPD["Stage E: 7-Frame OLS Speed Estimator"]
    SPD --> VIS["Stage F: Annotated Video, CSV & Graph"]
```

---

## 3. Methodology

### 3.1 Stage A — Planar Homography Calibration

A fixed elevated camera views a curved multi-lane dual carriageway (`2160 × 3840` portrait orientation). Because a single homography assumes a **flat road plane**, calibration was restricted to a short, locally straight foreground lane section on the left carriageway between two white dashed lane-divider lines:

| Point | Role | Image Pixel $(u, v)$ | World Plane $(X, Y)\text{ [m]}$ |
| :---: | :--- | :---: | :---: |
| **P1** | Near-left lane boundary | $(545.0,\ 3225.0)$ | $(0.0,\ 0.0)$ |
| **P2** | Near-right lane boundary | $(974.0,\ 3215.0)$ | $(3.5,\ 0.0)$ |
| **P3** | Far-right lane boundary | $(1060.0,\ 2030.0)$ | $(3.5,\ 20.0)$ |
| **P4** | Far-left lane boundary | $(805.0,\ 2030.0)$ | $(0.0,\ 20.0)$ |

> [!IMPORTANT]
> Standard highway lane width is taken as `3.5 m`, while longitudinal distance `ROAD_LENGTH_METRES = 20.0 m` is explicitly flagged as an **ASSUMED** value in [config.py](file:///home/user/Desktop/vehicle_speed_estimation/config.py#L24-L25) and [calibration_points.json](file:///home/user/Desktop/vehicle_speed_estimation/calibration/calibration_points.json#L47-L52). Lane width alone cannot fix longitudinal depth scale; until a physically measured distance is supplied, estimated speeds scale linearly with the assumed `20.0 m` spacing.

The `3 × 3` homography $H$ was computed via `cv2.getPerspectiveTransform()` (matrix condition number $1.11 \times 10^5$, normalized so $w > 0$ at the calibrated patch centroid). Geometric validation checks quadrilateral area, convexity, perspective ordering, and warns if far points extend into the distant curved section (`y < 0.32 × height`).

![Bird's-eye view of the calibrated 3.5 m x 20.0 m lane section](/home/user/.gemini/antigravity/brain/a37707ad-6f1a-4baf-86ae-09b41dff2793/birds_eye_view.png)

*Figure 1: Warped bird's-eye view patch ([birds_eye_view.png](file:///home/user/Desktop/vehicle_speed_estimation/calibration/birds_eye_view.png)) showing the green `[0, 3.5] × [0, 20.0] m` calibrated region aligned along the foreground dashed lane markings. Rectangularity confirms local coplanarity of the markers, not metric scale accuracy.*

---

### 3.2 Stages B & C — Vehicle Detection and Tracking

- **Detector:** Pretrained `YOLOv8n` (`yolov8n.pt`) executed on `cpu` at `imgsz = 1280`, confidence threshold `0.25`, IoU threshold `0.45`, and `agnostic_nms = True` (suppressing duplicate overlapping boxes across different vehicle classes on the same object).
- **Target COCO Classes:** `2: car`, `3: motorcycle`, `5: bus`, `7: truck`.
- **Tracker:** `ByteTrack` (`bytetrack.yaml`, `persist=True`) assigns and preserves a unique integer `Track_ID` across consecutive frames, mapping detections back to original `2160 × 3840` pixel coordinates.

---

### 3.3 Stage D — Bottom-Centre Point Transformation

For each tracked bounding box $(x_1, y_1, x_2, y_2)$, the image tracking point is the **bottom-centre**:

$$c_x = \frac{x_1 + x_2}{2}, \qquad c_y = y_2$$

This point approximates where the vehicle contacts the `Z = 0` road surface rather than using the elevated bounding-box geometric centre. Before calling `cv2.perspectiveTransform()`, `transform_point_to_road()` checks the homogeneous denominator $w = H_{20}c_x + H_{21}c_y + H_{22}$ against the calibrated road plane's sign to prevent horizon singularities ($w \to 0$) from producing inverted or unbounded coordinates.

---

### 3.4 Stage E — 7-Frame Rolling Least-Squares Speed Estimation

For each `Track_ID`, observations $(t_i, X_i, Y_i)$ are stored using exact **video timestamps** rather than wall-clock inference time:

$$t_i = \frac{\text{frame\_number}_i}{\text{FPS}}, \qquad \Delta t_{\text{frame}} = \frac{1}{29.97} \approx 0.03337\text{ s}$$

Once a track accumulates `7` valid observations (`~0.2002 s` across `6` frame intervals), orthogonal velocity components $(v_x, v_y)$ are estimated by ordinary least-squares (OLS) linear regression (`np.polyfit` with time shifted by $t_0$ for numerical stability):

$$X(t) = v_x t + c_x, \qquad Y(t) = v_y t + c_y$$

$$v_{\text{m/s}} = \sqrt{v_x^2 + v_y^2}, \qquad v_{\text{km/h}} = 3.6 \times v_{\text{m/s}}$$

**Safeguards (invalid states are never silently replaced with `0`):**
1. **Warm-up guard:** No speed is computed until `7` valid observations exist (`WINDOW n/7`).
2. **Calibrated Planar ROI:** Only coordinates inside `X in [-12.0, 20.0] m` and `Y in [-15.0, 55.0] m` are accepted; distant curved-road and off-road detections are tagged `OUTSIDE ROI`.
3. **Gap & ID-switch guard:** Tracks missing for `> 10` frames or jumping `> 12.0 m` in a single frame step reset their rolling buffer.
4. **Speed sanity guard:** Estimates `> 220.0 km/h` or frame-to-frame speed jumps `> 45.0 km/h` are rejected.

---

## 4. Experimental Results (`highway.mp4`)

Processing all **907 frames** (`30.26 s`) of `highway.mp4` produced:
- **Annotated video:** [annotated_video.mp4](file:///home/user/Desktop/vehicle_speed_estimation/output/annotated_video.mp4) (`2160 × 3840`, `29.97 FPS`, `907` frames, `425.8 MB`, verified in VLC).
- **CSV export:** [vehicle_speeds.csv](file:///home/user/Desktop/vehicle_speed_estimation/output/vehicle_speeds.csv) (`2,039` valid observations across `59` unique `Track_ID`s out of `99` total tracker IDs seen across the full frame; `0` null entries).
- **Class breakdown (CSV rows):** `car`: `1,642`, `truck`: `268`, `bus`: `129`.

### 4.1 Summary Statistics (Under Assumed `20.0 m` Calibration)

| Subset | Observations | Unique Track IDs | Mean ($\text{km/h}$) | Median ($\text{km/h}$) | Std Dev ($\text{km/h}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All Valid Observations** | 2,039 | 59 | 124.82 | 124.90 | 14.83 |
| **Left Carriageway** ($X < 7.0\text{ m}$, moving away) | 1,297 | 35 | 120.13 | 118.55 | — |
| **Right Carriageway** ($X \ge 7.0\text{ m}$, oncoming) | 742 | 24 | 133.01 | 134.18 | — |

### 4.2 Longest Tracked Vehicles

| `Track_ID` | Valid Rows | Time Span ($\text{s}$) | Mean $X$ ($\text{m}$) | Longitudinal Range $Y$ ($\text{m}$) | Mean Speed ($\text{km/h}$) | Speed Std ($\text{km/h}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **238** | 55 | 16.92 – 18.72 | -1.79 | 3.11 – 54.85 | 103.21 | 2.22 |
| **71** | 53 | 7.47 – 9.21 | -1.67 | 0.16 – 54.23 | 110.95 | 5.58 |
| **20** | 51 | 2.74 – 4.40 | -2.21 | 2.56 – 54.30 | 111.29 | 3.37 |
| **331** | 49 | 23.69 – 25.29 | 1.36 | 4.39 – 54.59 | 112.62 | 2.81 |
| **184** | 48 | 13.65 – 15.22 | 1.97 | 5.11 – 54.73 | 113.24 | 4.25 |
| **140** | 46 | 12.05 – 13.55 | -1.80 | 9.78 – 54.02 | 106.22 | 3.24 |

### 4.3 Visual Output & Speed Trajectories

![Annotated highway frame 450 showing multi-lane detection, tracking, and ROI filtering](/home/user/.gemini/antigravity/brain/a37707ad-6f1a-4baf-86ae-09b41dff2793/annotated_frame_450.jpg)

*Figure 2: Frame 450 from [annotated_video.mp4](file:///home/user/Desktop/vehicle_speed_estimation/output/annotated_video.mp4). Foreground vehicles (`ID 184`, `ID 188`, `ID 205`, `ID 122`) display smoothed speeds, while vehicles on the far curve (`ID 177`, `ID 180`, `ID 144`) and the parked off-road van (`ID 189`) are cleanly excluded as `OUTSIDE ROI`.*

![Vehicle speed vs time graph across 7-frame regression windows](/home/user/.gemini/antigravity/brain/a37707ad-6f1a-4baf-86ae-09b41dff2793/speed_graph.png)

*Figure 3: Smoothed vehicle speed trajectories ([speed_graph.png](file:///home/user/Desktop/vehicle_speed_estimation/output/speed_graph.png)). Note the smooth stability of individual tracks (`~2–4 km/h` standard deviation), the gentle upward drift toward `Y ≈ 50–55 m` from road curvature/foreshortening, and the two bottom-border box-clipping outliers (`ID 71` at `7.47 s`, `ID 211` at `17.75 s`).*

---

## 5. Error Analysis (Stage D)

### A. Frame Rate Error
- At `29.97 FPS`, each frame step is $\Delta t_{\text{frame}} = 1 / 29.97 \approx 0.03337\text{ s}$, giving a `7`-frame window span of `6 × 0.03337 = 0.2002 s`.
- Using `frame_number / FPS` eliminates CPU/GPU processing jitter, leaving only small capture/encoding timing uncertainties (frame-interval jitter, rolling-shutter exposure skew across the `3840`-px vertical axis).

### B. Perspective & Homography Error
1. **Assumed `20.0 m` Scale Bias (Dominant Error):** Because `ROAD_LENGTH_METRES = 20.0` is an unmeasured assumption (for instance, UK motorway dashed line pitches are typically `9.0 m` per dash+gap cycle or less, so two cycles are `~18 m` or shorter), any scale error transfers 1-to-1 to speed:
   $$v_{\text{true}} = v_{\text{estimated}} \times \frac{L_{\text{true}}}{L_{\text{assumed}}}$$
   This explains why median speeds (`~119–134 km/h`) read slightly above typical motorway cruising speeds.
2. **Foreshortening & Road Curvature:** Pixel resolution per metre drops rapidly with distance, and `highway.mp4` begins curving/sloping past `Y ≈ 40 m`. In Figure 3, receding tracks gently drift upward by `~10–15 km/h` as they approach `Y = 55 m`, while oncoming tracks start slightly higher at `Y ≈ 46 m` and settle lower in the foreground.
3. **Cross-Carriageway Extrapolation:** The right carriageway (`X ≈ 11–19 m`) sits `~10–15 m` laterally outside the calibrated left-carriageway lane (`X in [0, 3.5] m`), slightly magnifying any road camber/superelevation mismatch (`134.2 km/h` vs `118.6 km/h` median).

### C. Tracking & Classification Error
- **ID Switches & Dropouts:** Occlusions or missed detections (`conf < 0.25`) can fragment tracks into new `Track_ID`s (`99` tracker IDs vs `59` tracks reaching `≥ 7` valid ROI frames). Gap and position-jump resets prevent bridging mismatched positions.
- **Class Flicker:** From an elevated rear-oblique viewpoint, `YOLOv8n` occasionally alternates labels (`car` / `truck` / `bus`) on SUVs, vans, and HGVs (visible on `Track_ID 2`, `5`, `31`, `331` in the CSV), though `ByteTrack` maintains continuous `Track_ID` trajectories.

### D. Tracking Point Error
- **Why bottom-centre:** Projecting the geometric box centre (`Z > 0`) onto the `Z = 0` road plane creates parallax displacement behind the vehicle. Bottom-centre `((x1+x2)/2, y2)` minimizes elevation parallax.
- **Observed Edge-Clipping Artifact:** When a vehicle enters or exits the bottom border of the frame (`y2 ≈ 3839 px`), `y2` becomes clamped while the rest of the box moves. This directly caused the two outliers in Figure 3:
  - `Track_ID 71` starting at `82.93 km/h` (`t = 7.47 s`, `Y = 0.16 m`) as it entered from the bottom border.
  - `Track_ID 211` dropping from `108.08 km/h` (`t = 17.48 s`) down to `11.01 km/h` (`t = 17.75 s`) as it exited the bottom-right corner and `y2` stalled at the image boundary.

### E. Smoothing Error
- Seven-frame OLS regression (`0.2002 s` window) substantially suppresses single-frame `±2–5 px` bounding-box quantization noise compared to 2-frame finite differences, as reflected in the `2.2–4.3 km/h` intra-track standard deviations of long tracks (`ID 238`, `331`, `140`, `20`).
- **Trade-off:** A trailing `7`-frame window introduces an average response lag of `~3` frames (`~0.10 s`) during rapid acceleration or braking.

### F. Illustrative Numerical Error Budget

> [!NOTE]
> No ground-truth radar, lidar, or GPS reference exists for `highway.mp4`. The random error figures below are **illustrative estimates** showing how independent uncertainties combine, distinct from the systematic calibration scale bias.

1. **Calibration Scale Uncertainty (Systematic Bias):** If true marker spacing across the selected two-dash span is `15–18 m` instead of the assumed `20.0 m`, speeds carry a systematic multiplicative overestimate of **~11%–33%**.
2. **Random Measurement Uncertainty:** Over one `0.2002 s` window at `100 km/h` (`27.78 m/s`, travel distance `d ≈ 5.56 m`), assuming an illustrative regression displacement uncertainty $\sigma_d \approx 0.25\text{ m}$ (`distance_error = 4.5%`) and effective frame-timing uncertainty $\sigma_t \approx 0.004\text{ s}$ (`timing_error = 2.0%`):
   $$\text{relative\_error} = \sqrt{\text{distance\_error}^2 + \text{timing\_error}^2} = \sqrt{0.045^2 + 0.020^2} \approx 4.9\%$$
3. **Tracking & Model Limitations:** Frame-border clipping (causes isolated end-of-track dips such as `11.01 km/h` on `ID 211`), planar road assumption, and elevated-view bounding-box overhang limit absolute accuracy unless combined with on-site measured longitudinal calibration markers and an image-border margin guard.

---

## 6. Conclusion

The complete pipeline fulfills all four laboratory requirements on `highway.mp4`, producing a VLC-compatible annotated video, `2,039` structured CSV speed measurements across `59` tracked vehicles, and speed-vs-time plots. Within the calibrated planar foreground region, 7-frame OLS regression achieves smooth per-vehicle velocity trajectories (`~2–5 km/h` standard deviation), while clearly illustrating why a physically measured longitudinal reference distance, local planar ROI boundaries, and bounding-box contact-point safeguards are critical for metric accuracy.
