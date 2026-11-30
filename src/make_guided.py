import sys
import os
from pathlib import Path

# Automatically find the parent directory (the root of the project) and add it to the path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

# Removed the duplicate and incorrect "Obstacles" import
from src.core.collision.shapes import CircleShape, Obstacle
from src.core.guide.geometric_rrt import plan_path
from src.core.guide.resample import resample_path
from src.core.guide.tracker import ActiveGuideTracker
from src.core.robot.unicycle import Unicycle2Model

# 1. Environment & Obstacle Setup
world_size = 10.0
start_pos = np.array([1.0, 1.2])
goal_pos = np.array([9.0, 8.8])

# 4 Disc Obstacles creating an S-curve corridor
obstacles = [
    Obstacle(x=4.0, y=3.0, shape=CircleShape(radius=1.2)),
    Obstacle(x=6.5, y=6.5, shape=CircleShape(radius=1.3)),
    Obstacle(x=2.5, y=6.8, shape=CircleShape(radius=0.9)),
    Obstacle(x=7.5, y=3.2, shape=CircleShape(radius=1.0)),
]

# 2. Plan and Resample Geometric Guide
rng = np.random.default_rng(101)
raw_path = plan_path(
    start=start_pos,
    goal=goal_pos,
    obstacles=obstacles,
    world_size=world_size,
    radius=0.25, # Clearance inflation
    shortcut=True,
    rng=rng,
)
if raw_path is None:
    raise RuntimeError("Failed to plan guide path")

resampled_guide = resample_path(raw_path, delta=0.2)
tracker = ActiveGuideTracker(
    resampled_guide,
    delta=0.2,
    lookahead_distances=(0.3, 0.6, 0.9),
    goal_radius=0.25,
)

# 3. Kinodynamic Robot Setup
robot = Unicycle2Model(
    v_max=1.0,
    v_min=0.0,
    omega_max=1.5708,
    omega_min=-1.5708,
    a_max=2.0,
    alpha_max=5.0,
    shape=CircleShape(radius=0.13),
)

state = np.array([start_pos[0], start_pos[1], 0.0, 0.0, 0.0], dtype=np.float64)
tracker.reset(state[:2])

dt = 0.1
max_steps = 260

# Simulation loop and record state history
traj_states = []
traj_statuses = []
traj_actions = []
traj_rewards = []

cum_progress = 0.0

for step in range(max_steps):
    status = tracker.update(state)
    traj_states.append(state.copy())
    traj_statuses.append(status)
    cum_progress += status.progress

    # Step Reward (Equation 6)
    r_progress = 2.0 * status.progress
    r_step = -0.02
    r_et = -0.1 * status.cross_track_error
    r_goal = 20.0 if status.goal_reached else 0.0
    r_step_total = r_progress + r_step + r_et + r_goal
    traj_rewards.append(r_step_total)

    if status.goal_reached and float(state[3]) < 0.15:
        # Arrived at goal: hold goal position for 24 frames for clear viewing
        traj_actions.append(np.array([0.0, 0.0]))
        for _ in range(24):
            traj_states.append(state.copy())
            traj_statuses.append(status)
            traj_actions.append(np.array([0.0, 0.0]))
            traj_rewards.append(0.0)
        break

    # Lookahead tracking control using lambda = 0.6m lookahead (indices 2, 3)
    bx, by = float(status.lookahead_body[2]), float(status.lookahead_body[3])
    heading_err = float(np.arctan2(by, bx))

    # Cruising and Braking schedule: 0.75 m/s cruising, smooth turn slowdown
    turn_factor = max(0.4, 1.0 - abs(heading_err) / 1.5)
    target_v = 0.75 * turn_factor

    # Controlled deceleration when approaching terminal waypoint
    if status.length_left < 1.2:
        target_v = min(target_v, max(0.08, 0.5 * status.length_left))
    if status.goal_reached:
        target_v = 0.0

    curr_v = float(state[3])
    curr_omega = float(state[4])

    a = np.clip(3.0 * (target_v - curr_v), robot.a_min, robot.a_max)
    alpha = np.clip(5.0 * heading_err - 2.0 * curr_omega, robot.alpha_min, robot.alpha_max)
    action = np.array([a, alpha])
    traj_actions.append(action)

    state = robot.step(state, action, dt)

print(f"Simulation completed in {len(traj_states)} frames (Goal reached: {traj_statuses[-1].goal_reached}). Generating animation frames...")

# 4. Render Frames
frames = []

for k in range(0, len(traj_states), 2): # Render every 2nd step (0.2s timestep / 15-20 fps)
    st_k = traj_states[k]
    status_k = traj_statuses[k]
    act_k = traj_actions[min(k, len(traj_actions)-1)]
    rew_k = traj_rewards[min(k, len(traj_rewards)-1)]
    
    cur_x, cur_y, cur_th, cur_v, cur_w = st_k
    
    fig = plt.figure(figsize=(14, 8), dpi=120)
    # 2 columns: Left = Workspace Map, Right = Live Telemetry & Control Panel
    ax_map = fig.add_axes([0.05, 0.08, 0.58, 0.84])
    ax_hud = fig.add_axes([0.68, 0.08, 0.28, 0.84])
    
    # -----------------------------
    # Render Workspace Map
    # -----------------------------
    ax_map.set_facecolor('#f8f9fa')
    ax_map.set_xlim(0, world_size)
    ax_map.set_ylim(0, world_size)
    ax_map.set_aspect('equal')
    ax_map.grid(True, ls='--', alpha=0.35, color='#bdc3c7')
    ax_map.set_title("Guided Kinodynamic Navigation — Real-Time Tracking (§3.2)", fontsize=13, fontweight='bold', pad=10)
    ax_map.set_xlabel("Workspace X (meters)", fontsize=10)
    ax_map.set_ylabel("Workspace Y (meters)", fontsize=10)

    # Arena border walls
    ax_map.plot([0, world_size, world_size, 0, 0], [0, 0, world_size, world_size, 0], color='#2c3e50', lw=3)

    # Obstacles
    for obs in obstacles:
        # Obstacle disc
        disc = plt.Circle((obs.x, obs.y), obs.shape.radius, facecolor='#e74c3c', alpha=0.25, edgecolor='#c0392b', lw=2)
        ax_map.add_patch(disc)
        # Safety clearance inflation
        clearance = plt.Circle((obs.x, obs.y), obs.shape.radius + 0.13, fill=False, edgecolor='#e74c3c', lw=1, ls=':')
        ax_map.add_patch(clearance)

    # Reference Guide Path
    ax_map.plot(resampled_guide[:, 0], resampled_guide[:, 1], color='#3498db', lw=2, ls='--', alpha=0.7, label='Reference Guide $G$ ($\delta=0.2$m)')
    ax_map.scatter(resampled_guide[:, 0], resampled_guide[:, 1], color='#3498db', s=12, alpha=0.5)

    # Start and Goal markers
    ax_map.scatter([start_pos[0]], [start_pos[1]], color='#27ae60', marker='^', s=110, zorder=4, label='Start')
    ax_map.scatter([goal_pos[0]], [goal_pos[1]], color='#f1c40f', edgecolor='#2c3e50', marker='*', s=220, zorder=4, label='Goal')

    # Trajectory breadcrumbs (past path)
    past_x = [s[0] for s in traj_states[:k+1]]
    past_y = [s[1] for s in traj_states[:k+1]]
    ax_map.plot(past_x, past_y, color='#2ecc71', lw=2.5, label='Executed Path')

    # Active Anchor Point g_{m_t}
    anchor_idx = status_k.anchor_idx
    anchor_xy = resampled_guide[anchor_idx]
    ax_map.scatter([anchor_xy[0]], [anchor_xy[1]], color='#e67e22', s=80, marker='s', zorder=5, label=f'Anchor $g_{{m_t}}$ ($m_t={anchor_idx}$)')
    
    # Cross-track error line (between robot and anchor)
    ax_map.plot([cur_x, anchor_xy[0]], [cur_y, anchor_xy[1]], color='#e67e22', lw=2, ls=':', label=f'Cross-Track Error $e_t={status_k.cross_track_error:.2f}$m')

    # Forward Lookahead Points along Guide (in world frame)
    for l_idx, lam in enumerate([0.3, 0.6, 0.9]):
        t_idx = min(len(resampled_guide) - 1, anchor_idx + int(np.round(lam / 0.2)))
        g_lam = resampled_guide[t_idx]
        ax_map.scatter([g_lam[0]], [g_lam[1]], color='#9b59b6', s=50 + l_idx*20, zorder=6, label='Lookaheads $\lambda_j$' if l_idx==0 else None)
        # Line from robot to primary lookahead
        if l_idx == 0:
            ax_map.plot([cur_x, g_lam[0]], [cur_y, g_lam[1]], color='#8e44ad', lw=1.5, ls='--', alpha=0.8)

    # Robot body (Circle radius 0.13m)
    body_patch = plt.Circle((cur_x, cur_y), 0.13, facecolor='#2ecc71', edgecolor='#27ae60', lw=2.5, zorder=7)
    ax_map.add_patch(body_patch)

    # Heading arrow
    head_len = 0.35
    ax_map.arrow(cur_x, cur_y, head_len*np.cos(cur_th), head_len*np.sin(cur_th),
                 head_width=0.09, head_length=0.08, fc='#2c3e50', ec='#2c3e50', lw=2, zorder=8)

    # Velocity arrow (if moving)
    if cur_v > 0.05:
        v_len = 0.35 * (cur_v / robot.v_max)
        ax_map.arrow(cur_x, cur_y, v_len*np.cos(cur_th), v_len*np.sin(cur_th),
                     head_width=0.06, head_length=0.06, fc='#3498db', ec='#2980b9', lw=2, zorder=8)

    if status_k.goal_reached:
        goal_halo = plt.Circle((goal_pos[0], goal_pos[1]), 0.45, fill=False, edgecolor='#27ae60', lw=2.5, ls='--', zorder=9)
        ax_map.add_patch(goal_halo)
        ax_map.text(goal_pos[0], goal_pos[1] + 0.55, "GOAL REACHED!", ha='center', fontsize=10, fontweight='bold', color='#27ae60',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='#e8f8f5', edgecolor='#27ae60', lw=1.5), zorder=10)

    ax_map.legend(loc='lower right', fontsize=8, framealpha=0.9)

    # -----------------------------
    # Render HUD / Live Telemetry
    # -----------------------------
    ax_hud.set_facecolor('#ffffff')
    ax_hud.set_xlim(0, 1)
    ax_hud.set_ylim(0, 1)
    ax_hud.set_xticks([])
    ax_hud.set_yticks([])
    for spine in ax_hud.spines.values():
        spine.set_color('#bdc3c7')
    
    t_sec = k * dt
    status_text = "CRUISING"
    status_color = "#27ae60"
    if status_k.length_left < 1.0:
        status_text = "CONTROLLED BRAKING"
        status_color = "#e67e22"
    if status_k.goal_reached:
        status_text = "ARRIVED AT GOAL (SUCCESS)"
        status_color = "#2980b9"

    # Status & Progress Panel Text
    y_pos = 0.95
    ax_hud.text(0.5, y_pos, "LIVE TELEMETRY (HUD)", ha='center', fontsize=12, fontweight='bold', color='#2c3e50')
    
    y_pos -= 0.055
    ax_hud.text(0.08, y_pos, f"Status: {status_text}", fontsize=10, fontweight='bold', color=status_color)
    
    y_pos -= 0.045
    ax_hud.text(0.08, y_pos, f"Sim Time: {t_sec:.1f} s  |  Step: {k}", fontsize=9, color='#34495e')

    y_pos -= 0.04
    ax_hud.axhline(y_pos, color='#ecf0f1', lw=1.5)
    
    # State Readouts
    y_pos -= 0.035
    ax_hud.text(0.08, y_pos, "Kinodynamic State §3.1:", fontsize=9.5, fontweight='bold', color='#2c3e50')
    y_pos -= 0.04
    ax_hud.text(0.12, y_pos, f"Position (x, y):  ({cur_x:.2f}, {cur_y:.2f}) m", fontsize=9, color='#34495e')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Heading θ:         {np.degrees(cur_th):.1f}°", fontsize=9, color='#34495e')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Speed v:             {cur_v:.2f} m/s  (max: 1.0)", fontsize=9, color='#34495e')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Angular rate ω:  {cur_w:.2f} rad/s", fontsize=9, color='#34495e')

    # Linear Speed Bar
    y_pos -= 0.035
    v_norm = min(1.0, max(0.0, cur_v / robot.v_max))
    bg_bar = patches.Rectangle((0.1, y_pos), 0.8, 0.02, facecolor='#ecf0f1', edgecolor='#bdc3c7')
    ax_hud.add_patch(bg_bar)
    fg_bar = patches.Rectangle((0.1, y_pos), 0.8 * v_norm, 0.02, facecolor='#3498db', edgecolor=None)
    ax_hud.add_patch(fg_bar)

    y_pos -= 0.04
    ax_hud.axhline(y_pos, color='#ecf0f1', lw=1.5)

    # Guide Tracking Status
    y_pos -= 0.035
    ax_hud.text(0.08, y_pos, "Guide Tracking §3.2:", fontsize=9.5, fontweight='bold', color='#2c3e50')
    y_pos -= 0.04
    ax_hud.text(0.12, y_pos, f"Anchor Index mt:    {status_k.anchor_idx} / {len(resampled_guide)-1}", fontsize=9, color='#34495e')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Cross-Track e_t:    {status_k.cross_track_error:.3f} m", fontsize=9, color='#e67e22' if status_k.cross_track_error > 0.13 else '#27ae60')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Arc Length st:       {status_k.arc_length:.2f} m", fontsize=9, color='#34495e')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Length Left:         {status_k.length_left:.2f} m", fontsize=9, color='#34495e')

    y_pos -= 0.04
    ax_hud.axhline(y_pos, color='#ecf0f1', lw=1.5)

    # Control Commands & Reward
    y_pos -= 0.035
    ax_hud.text(0.08, y_pos, "Controls & Eq.(6) Reward:", fontsize=9.5, fontweight='bold', color='#2c3e50')
    y_pos -= 0.04
    ax_hud.text(0.12, y_pos, f"Linear Accel a:    {act_k[0]:+.2f} m/s²", fontsize=9, color='#2c3e50')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Angular Accel α:  {act_k[1]:+.2f} rad/s²", fontsize=9, color='#2c3e50')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Step Progress Δs: {status_k.progress:.2f} m", fontsize=9, color='#27ae60')
    y_pos -= 0.035
    ax_hud.text(0.12, y_pos, f"Step Reward rt:    {rew_k:+.3f}", fontsize=9, fontweight='bold', color='#27ae60' if rew_k > 0 else '#c0392b')

    # Save frame to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf)
    frames.append(img.copy())
    buf.close()

# 5. Save Animated GIF
out_gif_path = "/home/rajarshi/.gemini/antigravity-cli/brain/25393173-9373-49c1-90e3-f5fba04415bc/guided_navigation.gif"
frames[0].save(
    out_gif_path,
    save_all=True,
    append_images=frames[1:],
    duration=65, # ~15 fps
    loop=0,
)
print(f"Successfully generated animated GIF: {out_gif_path}")

# Also copy to workspace outputs for convenience
import shutil
# Make sure the directory exists before copying
os.makedirs("/home/rajarshi/Desktop/project/kinodynamic-marl/outputs", exist_ok=True)
shutil.copy(out_gif_path, "/home/rajarshi/Desktop/project/kinodynamic-marl/outputs/guided_navigation.gif")
print("Saved copy to outputs/guided_navigation.gif")