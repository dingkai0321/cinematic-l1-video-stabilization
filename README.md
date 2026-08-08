# Cinematic-L1 Video Stabilization

A paper-style implementation of **Cinematic-L1 video stabilization with a log-homography model**. The pipeline estimates full projective camera motion, optimizes a piecewise-smooth virtual camera path, and renders stabilized video while constraining crop, field of view, and geometric distortion.

> This repository is an independent educational reproduction, not an official implementation by the original paper's authors.

## Results

Each preview compares the original footage with the proposed Cinematic-L1 result and two independent smoothing baselines.

| Running_2 | Climbing_4 |
| --- | --- |
| ![Running video: original, Cinematic-L1, moving-average, and Gaussian comparison](assets/running-comparison.gif) | ![Climbing video: original, Cinematic-L1, moving-average, and Gaussian comparison](assets/climbing-comparison.gif) |

The Running_2 example shows smoother virtual-camera motion while retaining a natural forward movement. In the more difficult Climbing_4 sequence, Cinematic-L1 reduces jitter while preserving more of the visible frame than the two smoothing baselines.

### Additional qualitative results

The still frames below provide a closer view of crop retention and geometric distortion across four test scenes. Each image uses the same layout: original (top left), Cinematic-L1 (top right), moving-average baseline (bottom left), and Gaussian baseline (bottom right).

| Night sequence | Climbing_4 |
| --- | --- |
| ![Four-way stabilization comparison on a night sequence](assets/night-comparison.jpg) | ![Four-way stabilization comparison on Climbing_4](assets/climbing-still-comparison.jpg) |

| Running_2 | Outdoor sequence |
| --- | --- |
| ![Four-way stabilization comparison on Running_2](assets/running-still-comparison.jpg) | ![Four-way stabilization comparison on an outdoor sequence](assets/outdoor-comparison.jpg) |

### Trajectory analysis

The blue curves show the estimated adjacent log-homography translation, while the orange curves show the optimized Cinematic-L1 derivative. The optimized paths suppress high-frequency jitter while retaining intentional low-frequency camera motion.

| Sequence 1 | Sequence 2 |
| --- | --- |
| ![Sequence 1 horizontal translation trajectory](assets/transX1.png) | ![Sequence 2 horizontal translation trajectory](assets/transX2.png) |
| ![Sequence 1 vertical translation trajectory](assets/transY1.png) | ![Sequence 2 vertical translation trajectory](assets/transY2.png) |

## How it works

1. Detect SIFT or ORB features and match consecutive frames.
2. Estimate full frame-to-frame homographies with RANSAC.
3. Normalize homographies to `SL(3)` and map them into log space.
4. Optimize correction paths with first-, second-, and third-order L1 motion terms.
5. Apply crop/FOV constraints and penalties for affine, projective, and keystone distortion.
6. Warp and crop each frame, then generate stabilized and baseline videos.

The implementation supports both global optimization and overlapping-window optimization for longer sequences.

## Installation

Python 3.9 or newer is recommended.

```bash
git clone https://github.com/dingkai0321/cinematic-l1-video-stabilization.git
cd cinematic-l1-video-stabilization/cinematic_l1_stabilizer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Input data

The test videos are hosted separately to keep the repository small. Download them from the [project Google Drive folder](https://drive.google.com/drive/folders/1c9GVNO_XDAK4Ve2ckekjlDN5PGuppEPT?usp=drive_link) and place them in `cinematic_l1_stabilizer/data/`.

```text
cinematic_l1_stabilizer/
└── data/
    ├── Running_2.mp4
    └── Climbing_4.mp4
```

You can also use any local MP4 video.

## Usage

From the `cinematic_l1_stabilizer` directory:

```bash
python cinematic_l1.py \
  --input data/Running_2.mp4 \
  --output_dir outputs/running_2
```

For a quick test, limit the number of frames and processing width:

```bash
python cinematic_l1.py \
  --input data/Running_2.mp4 \
  --output_dir outputs/quick_test \
  --resize_width 480 \
  --max_frames 120
```

For a longer sequence, enable windowed optimization. The stride must be greater than 3 and smaller than the window length:

```bash
python cinematic_l1.py \
  --input data/Climbing_4.mp4 \
  --output_dir outputs/climbing_4 \
  --window_length 180 \
  --window_stride 120
```

Run `python cinematic_l1.py --help` for all feature, solver, crop, distortion, and baseline options.

## Outputs

For an input named `input.mp4`, the selected output directory contains:

| File | Description |
| --- | --- |
| `input_cinematic_l1_full_paper.mp4` | Cinematic-L1 stabilization result |
| `input_moving_average_baseline.mp4` | Moving-average baseline |
| `input_gaussian_baseline.mp4` | Gaussian baseline |
| `input_comparison.mp4` | Four-panel qualitative comparison |
| `metrics_summary.csv` | Motion-derivative and correction metrics |
| `trajectory_plot_*.png` | Translation and keystone trajectory plots |
| `run_config.json` | Exact command-line configuration |

## Repository structure

```text
.
├── assets/                         # Animated comparisons, still results, and plots
├── cinematic_l1_stabilizer/
│   ├── cinematic_l1.py             # Complete stabilization pipeline
│   ├── requirements.txt
│   └── data/README.md               # Input-video instructions
└── README.md
```

## Current limitations

- Strong rolling-shutter motion remains difficult because one homography models the entire frame.
- A single global homography cannot fully represent parallax or independently moving objects.
- Global CVXPY optimization can be slow on long, high-resolution videos; windowed mode reduces memory pressure.

## Tech stack

Python, OpenCV, NumPy, SciPy, CVXPY, Matplotlib, tqdm, OSQP, and Clarabel.
