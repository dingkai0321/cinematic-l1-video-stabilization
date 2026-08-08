from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.linalg import expm, logm
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from tqdm import tqdm

try:
    import cvxpy as cp
except Exception as exc:  # pragma: no cover
    cp = None
    CVXPY_IMPORT_ERROR = exc
else:
    CVXPY_IMPORT_ERROR = None


EPS = 1e-9


@dataclass
class VideoData:
    frames: List[np.ndarray]
    fps: float
    width: int
    height: int
    input_path: str


@dataclass
class HomographyAnalysis:
    F_norm: np.ndarray       # shape [n,3,3], F_norm[0]=I, F_norm[t] maps frame t -> t-1
    f_log: np.ndarray        # shape [n,9], f_log[0]=0, log(F_norm[t]) flattened row-major
    inlier_counts: List[int]
    match_counts: List[int]
    status: List[str]


@dataclass
class OptimizationResult:
    p: np.ndarray            # shape [n,9]
    solver_status: str
    objective_value: float
    windowed: bool


# ------------------------- coordinate transforms -------------------------

def pixel_to_center_normalized_matrix(width: int, height: int) -> np.ndarray:
    """Map pixel coordinates to centered normalized coordinates.

    x_norm = (x - width/2) / max(width, height)
    y_norm = (y - height/2) / max(width, height)
    """
    s = float(max(width, height))
    return np.array([[1.0 / s, 0.0, -width / (2.0 * s)],
                     [0.0, 1.0 / s, -height / (2.0 * s)],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def frame_rect_bounds_norm(width: int, height: int) -> Tuple[float, float, float, float]:
    s = float(max(width, height))
    return -width / (2 * s), width / (2 * s), -height / (2 * s), height / (2 * s)


def crop_corners_norm(width: int, height: int, crop_ratio: float) -> np.ndarray:
    xmin, xmax, ymin, ymax = frame_rect_bounds_norm(width, height)
    cx = 0.5 * crop_ratio * (xmax - xmin)
    cy = 0.5 * crop_ratio * (ymax - ymin)
    return np.array([[-cx, -cy], [cx, -cy], [cx, cy], [-cx, cy]], dtype=np.float64)


def crop_rect_pixels(width: int, height: int, crop_ratio: float) -> Tuple[int, int, int, int]:
    cw = int(round(width * crop_ratio))
    ch = int(round(height * crop_ratio))
    x0 = max(0, (width - cw) // 2)
    y0 = max(0, (height - ch) // 2)
    return x0, y0, cw, ch


# ------------------------- homography log/exp utils -------------------------

def normalize_to_sl3(H: np.ndarray) -> np.ndarray:
    """Normalize a homography to determinant 1 for SL(3,R)-style log-homography."""
    H = np.asarray(H, dtype=np.float64)
    if not np.isfinite(H).all():
        return np.eye(3, dtype=np.float64)
    det = float(np.linalg.det(H))
    if abs(det) < 1e-12 or det < 0:
        # Negative determinant is unusual for camera-motion homographies and causes log issues.
        # Keep the matrix usable by normalizing H[2,2] and falling back if still invalid.
        if abs(H[2, 2]) > EPS:
            H = H / H[2, 2]
        det = float(np.linalg.det(H))
        if det <= 0 or abs(det) < 1e-12:
            return np.eye(3, dtype=np.float64)
    H = H / (det ** (1.0 / 3.0))
    # Homographies are projective; keep the sign convention stable.
    if H[2, 2] < 0:
        H = -H
        det = float(np.linalg.det(H))
        if det > 0:
            H = H / (det ** (1.0 / 3.0))
    return H


def safe_logm_sl3(H: np.ndarray) -> np.ndarray:
    H = normalize_to_sl3(H)
    try:
        L = logm(H)
        L = np.real_if_close(L, tol=1000).astype(np.float64)
    except Exception:
        L = np.zeros((3, 3), dtype=np.float64)
    if not np.isfinite(L).all():
        L = np.zeros((3, 3), dtype=np.float64)
    # Project back to trace-zero Lie algebra sl(3).
    L = L - np.eye(3) * (np.trace(L) / 3.0)
    return L


def safe_expm_sl3(p_vec: np.ndarray) -> np.ndarray:
    P = np.asarray(p_vec, dtype=np.float64).reshape(3, 3)
    P = P - np.eye(3) * (np.trace(P) / 3.0)
    try:
        H = expm(P)
        H = np.real_if_close(H, tol=1000).astype(np.float64)
    except Exception:
        H = np.eye(3, dtype=np.float64)
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        H = np.eye(3, dtype=np.float64)
    return normalize_to_sl3(H)


def flatten(M: np.ndarray) -> np.ndarray:
    return np.asarray(M, dtype=np.float64).reshape(-1)


def unflatten(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).reshape(3, 3)


# ------------------------- video IO -------------------------

def read_video(path: str, resize_width: Optional[int] = None, max_frames: Optional[int] = None) -> VideoData:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if resize_width is not None and resize_width > 0 and frame.shape[1] != resize_width:
            scale = resize_width / frame.shape[1]
            new_h = int(round(frame.shape[0] * scale))
            frame = cv2.resize(frame, (resize_width, new_h), interpolation=cv2.INTER_AREA)
        frames.append(frame)
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if len(frames) < 4:
        raise ValueError("Need at least 4 frames for first/second/third-order L1 stabilization.")
    h, w = frames[0].shape[:2]
    return VideoData(frames=frames, fps=float(fps), width=w, height=h, input_path=path)


def write_video(path: str, frames: Sequence[np.ndarray], fps: float) -> None:
    if not frames:
        raise ValueError("No frames to write.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    for f in frames:
        if f.shape[:2] != (h, w):
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(f)
    writer.release()


# ------------------------- feature analysis -------------------------

def create_feature_detector(name: str, max_features: int):
    name = name.lower()
    if name == "sift":
        if hasattr(cv2, "SIFT_create"):
            return cv2.SIFT_create(nfeatures=max_features), "sift"
        print("[warn] SIFT not available in this OpenCV build. Falling back to ORB.")
    return cv2.ORB_create(nfeatures=max_features, fastThreshold=7), "orb"


def match_features(desc_prev, desc_cur, feature_name: str, ratio: float = 0.75):
    if desc_prev is None or desc_cur is None:
        return []
    if feature_name == "sift":
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        knn = matcher.knnMatch(desc_cur, desc_prev, k=2)  # current -> previous
    except cv2.error:
        return []
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def estimate_homographies(video: VideoData, feature: str, max_features: int, ransac_thresh: float) -> HomographyAnalysis:
    detector, feature_name = create_feature_detector(feature, max_features)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in video.frames]
    key_desc = []
    print("Detecting features...")
    for g in tqdm(gray):
        kp, desc = detector.detectAndCompute(g, None)
        key_desc.append((kp, desc))

    T = pixel_to_center_normalized_matrix(video.width, video.height)
    T_inv = np.linalg.inv(T)
    n = len(video.frames)
    F_norm = np.zeros((n, 3, 3), dtype=np.float64)
    F_norm[0] = np.eye(3)
    f_log = np.zeros((n, 9), dtype=np.float64)
    inliers, matches, status = [0], [0], ["identity"]

    prev_H_px = np.eye(3, dtype=np.float64)
    print("Estimating frame-to-frame full homographies...")
    for t in tqdm(range(1, n)):
        kp_prev, desc_prev = key_desc[t - 1]
        kp_cur, desc_cur = key_desc[t]
        good = match_features(desc_prev, desc_cur, feature_name)
        matches.append(len(good))
        if len(good) >= 8:
            src = np.float32([kp_cur[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)  # current
            dst = np.float32([kp_prev[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)  # previous
            H_px, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh, maxIters=3000, confidence=0.995)
            if H_px is not None and np.isfinite(H_px).all():
                nin = int(mask.sum()) if mask is not None else 0
                if nin >= 8:
                    # Normalize pixel-space matrix convention, then convert to centered normalized coords.
                    H_px = H_px / (H_px[2, 2] if abs(H_px[2, 2]) > EPS else 1.0)
                    # Reject destructive estimates.
                    det = np.linalg.det(H_px[:2, :2])
                    if 0.2 < abs(det) < 5.0:
                        F_norm[t] = normalize_to_sl3(T @ H_px @ T_inv)
                        f_log[t] = flatten(safe_logm_sl3(F_norm[t]))
                        inliers.append(nin)
                        status.append("ransac")
                        prev_H_px = H_px
                        continue
        # Fallback: reuse small previous motion, but strongly damp it.
        H_px = np.eye(3, dtype=np.float64) + 0.25 * (prev_H_px - np.eye(3, dtype=np.float64))
        F_norm[t] = normalize_to_sl3(T @ H_px @ T_inv)
        f_log[t] = flatten(safe_logm_sl3(F_norm[t]))
        inliers.append(0)
        status.append("fallback")

    return HomographyAnalysis(F_norm=F_norm, f_log=f_log, inlier_counts=inliers, match_counts=matches, status=status)


# ------------------------- linearized geometry -------------------------

def point_jacobian_identity(x: float, y: float) -> np.ndarray:
    """Jacobian of homography-induced displacement at identity wrt row-major 3x3 log matrix.

    For exp(h) ~= I + h and point [x, y, 1]^T:
      dx = h00*x + h01*y + h02 - x*(h20*x + h21*y + h22)
      dy = h10*x + h11*y + h12 - y*(h20*x + h21*y + h22)
    """
    return np.array([
        [x, y, 1.0, 0.0, 0.0, 0.0, -x * x, -x * y, -x],
        [0.0, 0.0, 0.0, x, y, 1.0, -x * y, -y * y, -y],
    ], dtype=np.float64)


def corner_jacobian(corners: np.ndarray) -> np.ndarray:
    return np.vstack([point_jacobian_identity(float(x), float(y)) for x, y in corners])


def lin_point_expr(p_t, point: np.ndarray):
    J = point_jacobian_identity(float(point[0]), float(point[1]))
    return point + J @ p_t


def add_valid_pixel_constraints(constraints: list, p_t, crop_corners: np.ndarray, width: int, height: int):
    xmin, xmax, ymin, ymax = frame_rect_bounds_norm(width, height)
    for c in crop_corners:
        expr = lin_point_expr(p_t, c)
        constraints += [expr[0] >= xmin, expr[0] <= xmax, expr[1] >= ymin, expr[1] <= ymax]


def add_fov_constraints(constraints: list, p_t, crop_corners: np.ndarray, width: int, height: int, crop_ratio: float, fov_slack: float = 0.98):
    """First-order field-of-view constraints using side length and area Jacobians.

    Important implementation detail:
    The paper says the transformed crop-window area and side lengths are *linearized*
    using the Jacobian.  Therefore the CVXPY constraints must be affine.  We must not
    compute polygon area from the affine transformed points directly, because that creates
    products of optimization variables and violates DCP.
    """
    xmin, xmax, ymin, ymax = frame_rect_bounds_norm(width, height)
    frame_w = xmax - xmin
    frame_h = ymax - ymin
    min_w = fov_slack * crop_ratio * frame_w
    min_h = fov_slack * crop_ratio * frame_h
    min_area = fov_slack * (crop_ratio ** 2) * frame_w * frame_h

    # Linearized corner positions: c_i + J_i p.
    Js = [point_jacobian_identity(float(c[0]), float(c[1])) for c in crop_corners]
    pts = [crop_corners[k] + Js[k] @ p_t for k in range(4)]

    # Side length Jacobian.  For the centered axis-aligned crop rectangle, these reduce
    # to affine width/height changes in x/y.  They are DCP-safe affine expressions.
    top_width = pts[1][0] - pts[0][0]
    bottom_width = pts[2][0] - pts[3][0]
    left_height = pts[3][1] - pts[0][1]
    right_height = pts[2][1] - pts[1][1]
    constraints += [top_width >= min_w, bottom_width >= min_w, left_height >= min_h, right_height >= min_h]

    # Area Jacobian, not bilinear area of transformed affine points.
    # A(c) = 1/2 sum_i cross(c_i, c_{i+1}).
    # dA = 1/2 sum_i [dx_i*y_{i+1} + x_i*dy_{i+1} - dy_i*x_{i+1} - y_i*dx_{i+1}].
    # Since dx_i,dy_i are linear in p_t and all c_i are constants, this expression is affine.
    base_area = 0.0
    dA_expr = 0.0
    for i in range(4):
        j = (i + 1) % 4
        xi, yi = float(crop_corners[i, 0]), float(crop_corners[i, 1])
        xj, yj = float(crop_corners[j, 0]), float(crop_corners[j, 1])
        Ji, Jj = Js[i], Js[j]
        dxi, dyi = Ji[0, :] @ p_t, Ji[1, :] @ p_t
        dxj, dyj = Jj[0, :] @ p_t, Jj[1, :] @ p_t
        base_area += xi * yj - yi * xj
        dA_expr += dxi * yj + xi * dyj - dyi * xj - yi * dxj
    area_expr = 0.5 * base_area + 0.5 * dA_expr
    constraints.append(area_expr >= min_area)

# ------------------------- optimization -------------------------

def estimate_keystone_translation_ratio(f_log: np.ndarray) -> Tuple[float, float]:
    tx = f_log[1:, 2]
    ty = f_log[1:, 5]
    kx = f_log[1:, 6]
    ky = f_log[1:, 7]
    def slope(k, t):
        denom = float(np.dot(t, t))
        if denom < 1e-12:
            return 0.0
        return float(np.dot(k, t) / denom)
    return slope(kx, tx), slope(ky, ty)


def solve_l1_window(f_log_window: np.ndarray,
                    width: int,
                    height: int,
                    crop_ratio: float,
                    args,
                    fixed_prefix: Optional[np.ndarray] = None) -> OptimizationResult:
    if cp is None:
        raise ImportError(f"cvxpy is required for the exact convex optimization version. Original import error: {CVXPY_IMPORT_ERROR}")
    n = f_log_window.shape[0]
    p = cp.Variable((n, 9))
    constraints = []
    terms = []

    # L2 fidelity term.
    terms.append(0.5 * args.w0 * cp.sum_squares(p))

    # L1 derivative terms following Eq. (4) in the paper.
    if n >= 2:
        e1 = p[1:n, :] + f_log_window[1:n, :] - p[0:n-1, :]
        terms.append(args.w1 * cp.norm1(e1))
    if n >= 3:
        e2 = p[2:n, :] + f_log_window[2:n, :] - 2 * p[1:n-1, :] - f_log_window[1:n-1, :] + p[0:n-2, :]
        terms.append(args.w2 * cp.norm1(e2))
    if n >= 4:
        e3 = (p[3:n, :] + f_log_window[3:n, :] - 3 * p[2:n-1, :] - 2 * f_log_window[2:n-1, :]
              + 3 * p[1:n-2, :] + f_log_window[1:n-2, :] - p[0:n-3, :])
        terms.append(args.w3 * cp.norm1(e3))

    # Per-frame trace zero and box bounds.
    constraints += [p[:, 0] + p[:, 4] + p[:, 8] == 0]
    constraints += [p <= args.log_bound, p >= -args.log_bound]

    # Fix first three frames for windowed Markov initialization.
    if fixed_prefix is not None:
        k = min(3, fixed_prefix.shape[0], n)
        constraints.append(p[:k, :] == fixed_prefix[:k, :])

    crop_corners = crop_corners_norm(width, height, crop_ratio)
    Rx, Ry = estimate_keystone_translation_ratio(f_log_window)

    for i in range(n):
        p_t = p[i, :]
        add_valid_pixel_constraints(constraints, p_t, crop_corners, width, height)
        add_fov_constraints(constraints, p_t, crop_corners, width, height, crop_ratio, args.fov_slack)

        # Distortion mitigation from paper section 2.5.
        # Affine diagonal: ||a-d||^2; off-diagonal: ||b+c||^2.
        terms.append(args.affine_distortion_weight * cp.square(p_t[0] - p_t[4]))
        terms.append(args.affine_distortion_weight * cp.square(p_t[1] + p_t[3]))
        # Keystone/projective magnitude and keystone-translation ratio preservation.
        terms.append(args.projective_distortion_weight * (cp.square(p_t[6]) + cp.square(p_t[7])))
        terms.append(args.keystone_ratio_weight * (cp.square(p_t[6] - Rx * p_t[2]) + cp.square(p_t[7] - Ry * p_t[5])))
        # Additional hard limit on projective log entries to prevent invalid perspective corrections.
        constraints += [p_t[6] <= args.projective_bound, p_t[6] >= -args.projective_bound,
                        p_t[7] <= args.projective_bound, p_t[7] >= -args.projective_bound]


    problem = cp.Problem(cp.Minimize(cp.sum(terms)), constraints)
    solvers = []
    if args.solver:
        solvers.append(args.solver.upper())
    solvers += ["CLARABEL", "OSQP", "SCS"]
    last_error = None
    for solver in solvers:
        try:
            problem.solve(solver=solver, verbose=args.verbose_solver, max_iter=args.max_solver_iter)
            if p.value is not None and problem.status in {"optimal", "optimal_inaccurate"}:
                return OptimizationResult(p=np.asarray(p.value, dtype=np.float64), solver_status=str(problem.status),
                                          objective_value=float(problem.value), windowed=False)
        except Exception as exc:
            last_error = exc
            continue
    raise RuntimeError(f"CVXPY failed to solve the optimization. Last error: {last_error}; status={problem.status}")


def solve_global_or_windowed(f_log: np.ndarray, width: int, height: int, args) -> OptimizationResult:
    n = f_log.shape[0]
    if args.window_length <= 0 or args.window_length >= n:
        print("Solving global L1 log-homography optimization...")
        return solve_l1_window(f_log, width, height, args.crop_ratio, args)

    lw = int(args.window_length)
    ls = int(args.window_stride)
    if ls <= 3 or ls >= lw:
        raise ValueError("For windowed L1, require 3 < window_stride < window_length.")
    print(f"Solving windowed L1 optimization: window_length={lw}, stride={ls}")
    p_all = np.zeros((n, 9), dtype=np.float64)
    fixed_until = 0
    sw = 0
    first = True
    statuses = []
    obj_values = []
    while sw < n:
        ew = min(n, sw + lw)
        fixed_prefix = None if first else p_all[sw:sw+3]
        result = solve_l1_window(f_log[sw:ew], width, height, args.crop_ratio, args, fixed_prefix=fixed_prefix)
        p_win = result.p
        statuses.append(result.solver_status)
        obj_values.append(result.objective_value)
        if ew == n:
            p_all[sw:ew] = p_win
            fixed_until = ew
            break
        fix_len = min(ls, ew - sw)
        p_all[sw:sw+fix_len] = p_win[:fix_len]
        fixed_until = sw + fix_len
        sw += ls - 3
        first = False
    if fixed_until < n:
        # Should rarely happen; fill remaining with last solved values if needed.
        p_all[fixed_until:n] = p_all[fixed_until-1]
    return OptimizationResult(p=p_all, solver_status="windowed:" + ";".join(statuses), objective_value=float(np.sum(obj_values)), windowed=True)


# ------------------------- rendering -------------------------

def border_mode_from_string(name: str) -> int:
    return {
        "constant": cv2.BORDER_CONSTANT,
        "reflect": cv2.BORDER_REFLECT,
        "replicate": cv2.BORDER_REPLICATE,
    }.get(name.lower(), cv2.BORDER_CONSTANT)


def render_from_corrections(video: VideoData, p: np.ndarray, crop_ratio: float, output_size: Optional[Tuple[int, int]], border_mode: str) -> List[np.ndarray]:
    T = pixel_to_center_normalized_matrix(video.width, video.height)
    T_inv = np.linalg.inv(T)
    x0, y0, cw, ch = crop_rect_pixels(video.width, video.height, crop_ratio)
    out_frames = []
    bm = border_mode_from_string(border_mode)
    for frame, p_t in tqdm(list(zip(video.frames, p)), desc="Rendering"):
        P_norm = safe_expm_sl3(p_t)
        P_px = T_inv @ P_norm @ T
        P_inv = np.linalg.inv(P_px)
        warped = cv2.warpPerspective(frame, P_inv, (video.width, video.height), flags=cv2.INTER_LINEAR,
                                     borderMode=bm, borderValue=(0, 0, 0))
        crop = warped[y0:y0+ch, x0:x0+cw]
        if output_size is not None:
            crop = cv2.resize(crop, output_size, interpolation=cv2.INTER_AREA)
        out_frames.append(crop)
    return out_frames


def cumulative_log_paths(F_norm: np.ndarray) -> np.ndarray:
    n = F_norm.shape[0]
    H = np.eye(3, dtype=np.float64)
    logs = np.zeros((n, 9), dtype=np.float64)
    for t in range(n):
        if t == 0:
            H = np.eye(3, dtype=np.float64)
        else:
            H = normalize_to_sl3(H @ F_norm[t])
        logs[t] = flatten(safe_logm_sl3(H))
    return logs


def baseline_corrections(F_norm: np.ndarray, kind: str, radius: int, sigma: float) -> np.ndarray:
    path = cumulative_log_paths(F_norm)

    if kind == "moving_average":
        radius = max(1, int(radius))
        size = 2 * radius + 1
        smoothed = uniform_filter1d(path, size=size, axis=0, mode="nearest")

    elif kind == "gaussian":
        smoothed = gaussian_filter1d(path, sigma=max(0.1, float(sigma)), axis=0, mode="nearest")

    else:
        raise ValueError(kind)

    # Approximation: S_t = Ftilde_t P_t, so p_t ~= log(S_t) - log(Ftilde_t).
    p = smoothed - path

    # Keep correction log-homographies in trace-zero form.
    tr = (p[:, 0] + p[:, 4] + p[:, 8]) / 3.0
    p[:, 0] -= tr
    p[:, 4] -= tr
    p[:, 8] -= tr

    return p


def make_comparison_video(original: List[np.ndarray], l1: List[np.ndarray], ma: List[np.ndarray], gauss: List[np.ndarray]) -> List[np.ndarray]:
    n = min(len(original), len(l1), len(ma), len(gauss))
    h, w = l1[0].shape[:2]
    labels = ["Original", "Cinematic-L1 full log-homography", "Moving average baseline", "Gaussian baseline"]
    output = []
    for i in range(n):
        o = cv2.resize(original[i], (w, h), interpolation=cv2.INTER_AREA)
        imgs = [o, l1[i], ma[i], gauss[i]]
        labelled = []
        for img, label in zip(imgs, labels):
            canvas = img.copy()
            cv2.rectangle(canvas, (0, 0), (min(w, 520), 32), (0, 0, 0), -1)
            cv2.putText(canvas, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            labelled.append(canvas)
        top = np.hstack([labelled[0], labelled[1]])
        bottom = np.hstack([labelled[2], labelled[3]])
        output.append(np.vstack([top, bottom]))
    return output


# ------------------------- metrics/output -------------------------

def derivative_metrics(f_log: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    out = {}
    if len(p) >= 2:
        e1 = p[1:] + f_log[1:] - p[:-1]
        out["mean_abs_e1"] = float(np.mean(np.abs(e1)))
    if len(p) >= 3:
        e2 = p[2:] + f_log[2:] - 2 * p[1:-1] - f_log[1:-1] + p[:-2]
        out["mean_abs_e2"] = float(np.mean(np.abs(e2)))
    if len(p) >= 4:
        e3 = p[3:] + f_log[3:] - 3 * p[2:-1] - 2 * f_log[2:-1] + 3 * p[1:-2] + f_log[1:-2] - p[:-3]
        out["mean_abs_e3"] = float(np.mean(np.abs(e3)))
    out["mean_correction_norm"] = float(np.mean(np.linalg.norm(p, axis=1)))
    out["max_correction_norm"] = float(np.max(np.linalg.norm(p, axis=1)))
    return out


def save_csv_dict(path: str, d: Dict[str, float]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in d.items():
            writer.writerow([k, v])



def plot_trajectory(path: str, f_log: np.ndarray, p: np.ndarray) -> None:
    import matplotlib.pyplot as plt
    t = np.arange(len(p))
    # Four elements used in the paper's example plots: translation and keystone.
    names = [(2, "transX"), (5, "transY"), (6, "keyX"), (7, "keyY")]
    for idx, name in names:
        plt.figure(figsize=(8, 3))
        # Adjacent stabilized derivative proxy for element idx.
        if len(p) >= 2:
            stab = p[1:, idx] + f_log[1:, idx] - p[:-1, idx]
            plt.plot(t[1:], f_log[1:, idx], label="input adjacent log-H")
            plt.plot(t[1:], stab, label="L1 stabilized derivative")
        else:
            plt.plot(t, f_log[:, idx], label="input")
        plt.title(name)
        plt.xlabel("frame")
        plt.legend()
        plt.tight_layout()
        stem = Path(path).with_suffix("")
        plt.savefig(str(stem) + f"_{name}.png", dpi=160)
        plt.close()


# ------------------------- CLI -------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", default="outputs/final")
    parser.add_argument("--resize_width", type=int, default=720)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--feature", choices=["sift", "orb"], default="sift")
    parser.add_argument("--max_features", type=int, default=5000)
    parser.add_argument("--ransac_thresh", type=float, default=3.0)

    # Paper objective weights.
    parser.add_argument("--w0", type=float, default=3.0)
    parser.add_argument("--w1", type=float, default=4.0)
    parser.add_argument("--w2", type=float, default=20.0)
    parser.add_argument("--w3", type=float, default=60.0)

    # Crop/FOV constraints.
    parser.add_argument("--crop_ratio", type=float, default=0.84)
    parser.add_argument("--fov_slack", type=float, default=0.98)
    parser.add_argument("--border_mode", choices=["constant", "reflect", "replicate"], default="constant")

    # Distortion mitigation.
    parser.add_argument("--log_bound", type=float, default=0.35)
    parser.add_argument("--projective_bound", type=float, default=0.08)
    parser.add_argument("--affine_distortion_weight", type=float, default=8.0)
    parser.add_argument("--projective_distortion_weight", type=float, default=120.0)
    parser.add_argument("--keystone_ratio_weight", type=float, default=20.0)

    # Windowed L1.
    parser.add_argument("--window_length", type=int, default=0)
    parser.add_argument("--window_stride", type=int, default=0)

    # Baselines.
    parser.add_argument("--moving_average_radius", type=int, default=15)
    parser.add_argument("--gaussian_sigma", type=float, default=12.0)

    # Solver.
    parser.add_argument("--solver", default="")
    parser.add_argument("--max_solver_iter", type=int, default=20000)
    parser.add_argument("--verbose_solver", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    resize_width = args.resize_width if args.resize_width and args.resize_width > 0 else None
    max_frames = args.max_frames if args.max_frames and args.max_frames > 0 else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video = read_video(args.input, resize_width=resize_width, max_frames=max_frames)
    base = Path(args.input).stem
    print(f"Loaded {len(video.frames)} frames: {video.width}x{video.height}, fps={video.fps:.2f}")

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    analysis = estimate_homographies(video, args.feature, args.max_features, args.ransac_thresh)

    opt = solve_global_or_windowed(analysis.f_log, video.width, video.height, args)

    metrics = derivative_metrics(analysis.f_log, opt.p)
    metrics["objective_value"] = opt.objective_value
    metrics["windowed"] = 1.0 if opt.windowed else 0.0
    save_csv_dict(str(output_dir / "metrics_summary.csv"), metrics)
    plot_trajectory(str(output_dir / "trajectory_plot.png"), analysis.f_log, opt.p)

    x0, y0, cw, ch = crop_rect_pixels(video.width, video.height, args.crop_ratio)
    output_size = (cw, ch)
    l1_frames = render_from_corrections(video, opt.p, args.crop_ratio, output_size, args.border_mode)
    ma_p = baseline_corrections(analysis.F_norm, "moving_average", args.moving_average_radius, args.gaussian_sigma)
    gauss_p = baseline_corrections(analysis.F_norm, "gaussian", args.moving_average_radius, args.gaussian_sigma)
    ma_frames = render_from_corrections(video, ma_p, args.crop_ratio, output_size, args.border_mode)
    gauss_frames = render_from_corrections(video, gauss_p, args.crop_ratio, output_size, args.border_mode)

    # Original cropped only, independent of every stabilization correction.
    original_cropped = [f[y0:y0+ch, x0:x0+cw].copy() for f in video.frames]

    out_l1 = output_dir / f"{base}_cinematic_l1_full_paper.mp4"
    out_ma = output_dir / f"{base}_moving_average_baseline.mp4"
    out_ga = output_dir / f"{base}_gaussian_baseline.mp4"
    out_comp = output_dir / f"{base}_comparison.mp4"
    write_video(str(out_l1), l1_frames, video.fps)
    write_video(str(out_ma), ma_frames, video.fps)
    write_video(str(out_ga), gauss_frames, video.fps)
    comp = make_comparison_video(original_cropped, l1_frames, ma_frames, gauss_frames)
    write_video(str(out_comp), comp, video.fps)

    print("\nDone.")
    print(f"Main result: {out_l1}")
    print(f"Comparison:  {out_comp}")
    print(f"Metrics:     {output_dir / 'metrics_summary.csv'}")
    print(f"Solver:      {opt.solver_status}")


if __name__ == "__main__":
    main()
