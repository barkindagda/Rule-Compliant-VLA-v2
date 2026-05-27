"""
CARLA Waypoint Visualiser
==========================
Uses future frame positions (t+5, t+10, t+15) from loc_x/loc_y as
surrogate waypoints. At 10Hz these correspond to 0.5s, 1.0s, 1.5s ahead.

At 20 km/h: ~2.8m, 5.6m, 8.3m ahead — all visible in the image.
Minimum distance for a ground point to project into the image: 3.3m.

Controls:
  → / Right Arrow : next frame
  ← / Left Arrow  : previous frame
  r               : random frame
  q / Escape      : quit

Usage:
  python visualise_waypoints.py --session /path/to/Town02/session_folder
  python visualise_waypoints.py --session /path/to/session --start 300
"""

import os
import sys
import math
import argparse
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.widgets as widgets
from PIL import Image


# ============================================================
#  CONFIG
# ============================================================
IMG_W       = 520
IMG_H       = 520
CAM_FOV_DEG = 90.0
CAM_MOUNT_X = 1.6    # metres forward of vehicle origin
CAM_MOUNT_Z = 1.7    # metres above ground

# Future frame offsets used as surrogate waypoints
# t+5 = 0.5s, t+10 = 1.0s, t+15 = 1.5s ahead at 10 Hz
FUTURE_OFFSETS = [5, 10, 15, 20, 25, 30]

WP_LABELS = [f"t+{o}" for o in FUTURE_OFFSETS]
WP_COLORS  = ["#FF3333", "#FF6600", "#FF9900", "#FFCC00", "#FFEE00", "#AAFFAA"]
STAR_SIZE  = 300


# ============================================================
#  CAMERA INTRINSICS
# ============================================================
def build_K(w, h, fov_deg):
    f  = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0, w/2.0],
                     [0, f, h/2.0],
                     [0, 0, 1.0 ]], dtype=np.float64)


# ============================================================
#  COORDINATE TRANSFORM
#  Uses get_displacement_vector logic from data collection script.
#  Returns (forward, lateral) in ego frame.
# ============================================================
def world_to_ego(wp_x, wp_y, ego_x, ego_y, yaw_deg):
    """
    Converts world (wp_x, wp_y) to ego-relative (forward, lateral).

    Replicates get_displacement_vector() from the data collection script:
      relative_pos = wp - ego
      R rotates by yaw (CARLA convention: clockwise, atan2(dy,dx))
      T swaps axes: output = [lateral, forward]

    We undo the T swap to return (forward, lateral).
    """
    theta = math.radians(yaw_deg)
    dx = wp_x - ego_x
    dy = wp_y - ego_y

    # Rotation matrix (same as in data collection)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # R @ [dx, dy, 0]
    x_rot =  cos_t * dx + sin_t * dy
    y_rot = -sin_t * dx + cos_t * dy

    # T swaps x and y: [lateral, forward] = T @ [x_rot, y_rot]
    lateral = x_rot   # after T: col 0 = y_rot*0 + x_rot*1 = x_rot... wait
    forward = y_rot   # after T: col 1 = x_rot

    # T = [[0,1,0],[1,0,0],[0,0,1]] so:
    # result[0] = y_rot  (this is lateral after T)
    # result[1] = x_rot  (this is forward after T)
    lateral = y_rot
    forward = x_rot

    return forward, lateral


# ============================================================
#  PROJECTION
# ============================================================
def project(forward, lateral, K):
    """
    Projects ego-relative (forward, lateral) ground-plane point onto image.

    Camera frame:
      cam_fwd   = forward - CAM_MOUNT_X   (depth, optical axis)
      cam_right = lateral
      cam_down  = CAM_MOUNT_Z             (camera above ground)

    CARLA camera axes → pinhole axes:
      pinhole_X = cam_right   (right)
      pinhole_Y = cam_down    (down)
      pinhole_Z = cam_fwd     (forward / depth)

    Returns (u, v) or None if behind camera.
    """
    cam_fwd   = forward - CAM_MOUNT_X
    cam_right = lateral
    cam_down  = CAM_MOUNT_Z

    if cam_fwd < 0.05:
        return None

    f  = K[0, 0]
    cx = K[0, 2]
    cy = K[1, 2]

    u = f * (cam_right / cam_fwd) + cx
    v = f * (cam_down  / cam_fwd) + cy

    return float(u), float(v)


# ============================================================
#  YAW ESTIMATION
# ============================================================
def get_yaw_deg(df, idx):
    """
    Estimates vehicle yaw in CARLA degrees from consecutive positions.
    Scans up to 50 frames in both directions to handle stationary frames.
    """
    ego_x = float(df.iloc[idx]["loc_x"])
    ego_y = float(df.iloc[idx]["loc_y"])

    for delta in range(1, 51):
        for j in [idx + delta, idx - delta]:
            if 0 <= j < len(df):
                dx = float(df.iloc[j]["loc_x"]) - ego_x
                dy = float(df.iloc[j]["loc_y"]) - ego_y
                if j < idx:
                    dx, dy = -dx, -dy
                if math.sqrt(dx*dx + dy*dy) > 0.05:
                    return math.degrees(math.atan2(dy, dx))

    return 0.0


# ============================================================
#  DATA LOADING
# ============================================================
def load_session(session_path):
    csv_path = os.path.join(session_path, "vehicle_state.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"No vehicle_state.csv in {session_path}")
    df = pd.read_csv(csv_path)
    print(f"[Visualiser] {len(df)} rows")
    return df


def load_image(session_path, img_rel_path):
    path = os.path.join(session_path, str(img_rel_path))
    if not os.path.isfile(path):
        return np.full((IMG_H, IMG_W, 3), 40, dtype=np.uint8)
    try:
        return np.array(Image.open(path).convert("RGB").resize((IMG_W, IMG_H)))
    except Exception as e:
        print(f"  [WARN] {e}")
        return np.full((IMG_H, IMG_W, 3), 40, dtype=np.uint8)


# ============================================================
#  DRAW
# ============================================================
def draw_frame(ax, df, idx, session_path, K):
    ax.clear()
    row   = df.iloc[idx]
    total = len(df)

    img = load_image(session_path, row.get("img_path", ""))
    ax.imshow(img, extent=[0, IMG_W, IMG_H, 0])
    ax.set_xlim(0, IMG_W)
    ax.set_ylim(IMG_H, 0)
    ax.axis("off")

    ego_x = float(row["loc_x"])
    ego_y = float(row["loc_y"])
    speed = float(row.get("speed_kmh", row.get("speed", 0.0)))
    yaw   = get_yaw_deg(df, idx)

    print(f"\n[Frame {idx}] ego=({ego_x:.3f},{ego_y:.3f})  "
          f"speed={speed:.2f}km/h  yaw={yaw:.1f}°")

    # ------------------------------------------------------------------ #
    # Collect projected pixel positions for all future frames.
    # For stationary frames we still look ahead — the vehicle will move
    # eventually so the trajectory is still meaningful.
    # ------------------------------------------------------------------ #
    projected_points = []   # list of (u, v, label, dist, color)
    legend_patches   = []

    for i, offset in enumerate(FUTURE_OFFSETS):
        future_idx = idx + offset
        if future_idx >= len(df):
            continue

        future_row = df.iloc[future_idx]
        wp_x = float(future_row["loc_x"])
        wp_y = float(future_row["loc_y"])

        forward, lateral = world_to_ego(wp_x, wp_y, ego_x, ego_y, yaw)
        dist = math.sqrt((wp_x-ego_x)**2 + (wp_y-ego_y)**2)

        print(f"  t+{offset}: dist={dist:.3f}m  fwd={forward:.3f}m  lat={lateral:.3f}m", end="")

        px = project(forward, lateral, K)

        if px is None:
            print(f"  → behind camera")
            continue

        u, v = px
        in_img = 0 <= u <= IMG_W and 0 <= v <= IMG_H
        print(f"  → u={u:.1f} v={v:.1f} {'✓' if in_img else 'outside'}")

        if -50 <= u <= IMG_W+50 and -50 <= v <= IMG_H+50:
            u_c = float(np.clip(u, 1, IMG_W-1))
            v_c = float(np.clip(v, 1, IMG_H-1))
            projected_points.append((u_c, v_c, f"t+{offset}", dist, WP_COLORS[i % len(WP_COLORS)]))

    # ------------------------------------------------------------------ #
    # Draw smooth cubic spline through all visible projected points.
    # Start the curve from the bottom-centre of the image (ego position).
    # ------------------------------------------------------------------ #
    if projected_points:
        # Build point list: ego (bottom-centre) + all projected waypoints
        all_u = [IMG_W / 2.0] + [p[0] for p in projected_points]
        all_v = [IMG_H * 0.98]  + [p[1] for p in projected_points]

        if len(all_u) >= 3:
            # Parametric cubic spline through the projected points
            from scipy.interpolate import CubicSpline
            t_param = np.linspace(0, 1, len(all_u))
            t_fine  = np.linspace(0, 1, 300)
            cs_u = CubicSpline(t_param, all_u)
            cs_v = CubicSpline(t_param, all_v)
            curve_u = cs_u(t_fine)
            curve_v = cs_v(t_fine)

            # Clip to image bounds
            mask = (curve_u >= 0) & (curve_u <= IMG_W) & (curve_v >= 0) & (curve_v <= IMG_H)
            if mask.any():
                # Draw curve with a gradient colour from red (near) to green (far)
                from matplotlib.collections import LineCollection
                points = np.array([curve_u[mask], curve_v[mask]]).T.reshape(-1, 1, 2)
                segs   = np.concatenate([points[:-1], points[1:]], axis=1)
                lc = LineCollection(segs, cmap="RdYlGn", linewidth=2.5, zorder=4, alpha=0.85)
                lc.set_array(np.linspace(0, 1, len(segs)))
                ax.add_collection(lc)

        elif len(all_u) == 2:
            # Only one point — draw straight line from ego
            ax.plot(all_u, all_v, color="#FF9900", lw=2.5, zorder=4, alpha=0.85)

        # Draw stars on each waypoint
        for u_c, v_c, lbl, dist, color in projected_points:
            ax.scatter(u_c, v_c, marker="*", s=STAR_SIZE,
                       color=color, edgecolors="white",
                       linewidths=0.7, zorder=6)
            lx = u_c + 13 if u_c < IMG_W - 80 else u_c - 80
            ax.text(lx, v_c, f"{lbl}\n{dist:.1f}m",
                    color=color, fontsize=7, va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6))

        # Legend — show only the plotted points
        for u_c, v_c, lbl, dist, color in projected_points:
            legend_patches.append(mpatches.Patch(
                color=color, label=f"{lbl}: {dist:.2f}m ahead"))

    else:
        ax.text(IMG_W/2, IMG_H*0.55,
                "No waypoints visible\n(all future frames behind camera or out of range)",
                color="white", ha="center", va="center", fontsize=10,
                bbox=dict(fc="#222222", alpha=0.8, pad=8))

    if legend_patches:
        ax.legend(handles=legend_patches, loc="upper left", fontsize=7,
                  facecolor="#111111", labelcolor="white",
                  framealpha=0.85, edgecolor="#444444")

    ax.text(IMG_W-4, 4,
            f"frame={int(row.get('frame_id', idx))}  speed={speed:.1f}km/h\n"
            f"ego=({ego_x:.2f},{ego_y:.2f})\n"
            f"yaw={yaw:.1f}°  {row.get('road_manuevuer', row.get('maneuver','?'))}",
            color="#cccccc", fontsize=6.5, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.65))

    ax.set_title(
        f"[{idx+1}/{total}]  {os.path.basename(str(row.get('img_path','?')))}  "
        f"speed={speed:.1f}km/h  yaw={yaw:.1f}°",
        color="white", fontsize=9, pad=4)


def run_browser(df, session_path, start_idx):
    K     = build_K(IMG_W, IMG_H, CAM_FOV_DEG)
    total = len(df)
    state = {"idx": max(0, min(start_idx, total-1))}

    fig = plt.figure(figsize=(8.5, 8.5), facecolor="#1a1a1a")
    ax  = fig.add_axes([0.0, 0.09, 1.0, 0.89])
    ax.set_facecolor("#1a1a1a")

    ax_prev = fig.add_axes([0.06, 0.01, 0.14, 0.055])
    ax_next = fig.add_axes([0.80, 0.01, 0.14, 0.055])
    ax_rand = fig.add_axes([0.38, 0.01, 0.24, 0.055])

    btn_prev = widgets.Button(ax_prev, "◀  Prev", color="#2a2a2a", hovercolor="#444")
    btn_next = widgets.Button(ax_next, "Next  ▶", color="#2a2a2a", hovercolor="#444")
    btn_rand = widgets.Button(ax_rand, "⚄  Random", color="#2a2a2a", hovercolor="#444")
    for b in [btn_prev, btn_next, btn_rand]:
        b.label.set_color("white")

    def refresh():
        draw_frame(ax, df, state["idx"], session_path, K)
        fig.canvas.draw_idle()

    def go(delta=None, rnd=False):
        state["idx"] = (random.randint(0, total-1) if rnd
                        else (state["idx"] + delta) % total)
        refresh()

    btn_prev.on_clicked(lambda e: go(-1))
    btn_next.on_clicked(lambda e: go(+1))
    btn_rand.on_clicked(lambda e: go(rnd=True))

    def on_key(ev):
        if   ev.key in ("right", "d"):   go(+1)
        elif ev.key in ("left",  "a"):   go(-1)
        elif ev.key == "r":              go(rnd=True)
        elif ev.key in ("q", "escape"):  plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.text(0.5, 0.003, "← / → to browse    r = random    q = quit",
             ha="center", color="#555555", fontsize=7.5)

    refresh()
    plt.show()


# ============================================================
#  ENTRY POINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CARLA Waypoint Visualiser")
    parser.add_argument(
        "--session",
        default=(
            "/home/cavlab/Barkin/VLA_project/CARLA_Data/"
            "collected_data/Town02/2025_11_22_23_13_39"
        ),
        help="Path to a Town02+ session folder (contains vehicle_state.csv and images/)",
    )
    parser.add_argument(
        "--start", type=int, default=300,
        help="Frame to start from — use a frame where the vehicle is moving (default: 300)",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.session):
        print(f"[ERROR] Session folder not found: {args.session}")
        sys.exit(1)

    df = load_session(args.session)
    run_browser(df, args.session, start_idx=args.start)