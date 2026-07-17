#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂轨迹规划交互仿真 - 三次多项式及其他方法

Python 3.8+
依赖: numpy, matplotlib
"""

import csv
import heapq
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox
import numpy as np


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

EPS = 1e-9
TWO_PI = 2.0 * math.pi


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return (angle + math.pi) % TWO_PI - math.pi


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class JointWaypoint:
    t: float
    q: np.ndarray
    v: np.ndarray = field(default_factory=lambda: np.array([np.nan, np.nan], dtype=float))
    a: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0], dtype=float))

    def copy(self) -> "JointWaypoint":
        return JointWaypoint(float(self.t), self.q.copy(), self.v.copy(), self.a.copy())


@dataclass
class CartesianWaypoint:
    t: float
    xy: np.ndarray
    elbow: str = "auto"

    def copy(self) -> "CartesianWaypoint":
        return CartesianWaypoint(float(self.t), self.xy.copy(), self.elbow)


@dataclass
class Obstacle:
    x: float
    y: float
    r: float = 0.22


class RobotArm:
    """Two-link planar manipulator model."""

    def __init__(self, l1: float = 1.2, l2: float = 1.0) -> None:
        self.l1 = float(l1)
        self.l2 = float(l2)

    def set_lengths(self, l1: float, l2: float) -> None:
        self.l1 = float(l1)
        self.l2 = float(l2)

    def forward(self, theta1: float, theta2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward kinematics: return base, elbow and end-effector positions."""
        base = np.array([0.0, 0.0])
        elbow = np.array([self.l1 * math.cos(theta1), self.l1 * math.sin(theta1)])
        end = elbow + np.array(
            [
                self.l2 * math.cos(theta1 + theta2),
                self.l2 * math.sin(theta1 + theta2),
            ]
        )
        return base, elbow, end

    def inverse(self, x: float, y: float) -> List[np.ndarray]:
        """Analytic inverse kinematics; returns elbow-down and elbow-up solutions."""
        r2 = x * x + y * y
        c2 = (r2 - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        if c2 < -1.0 - 1e-8 or c2 > 1.0 + 1e-8:
            return []
        c2 = clamp(c2, -1.0, 1.0)
        s2_abs = math.sqrt(max(0.0, 1.0 - c2 * c2))
        solutions = []
        for s2 in (s2_abs, -s2_abs):
            theta2 = math.atan2(s2, c2)
            k1 = self.l1 + self.l2 * c2
            k2 = self.l2 * s2
            theta1 = math.atan2(y, x) - math.atan2(k2, k1)
            solutions.append(np.array([wrap_to_pi(theta1), wrap_to_pi(theta2)], dtype=float))
        return solutions

    def choose_ik(self, x: float, y: float, previous: Optional[np.ndarray] = None, elbow: str = "auto") -> Optional[np.ndarray]:
        """Choose an IK solution by elbow preference or nearest joint-space distance."""
        solutions = self.inverse(x, y)
        if not solutions:
            return None
        if elbow == "down":
            return solutions[0]
        if elbow == "up":
            return solutions[-1]
        if previous is None:
            return min(solutions, key=lambda q: abs(q[0]) + abs(q[1]))
        return min(solutions, key=lambda q: np.linalg.norm(np.vectorize(wrap_to_pi)(q - previous)))

    def workspace_radii(self) -> Tuple[float, float]:
        return abs(self.l1 - self.l2), self.l1 + self.l2


class TrajectoryPlanner:
    """Joint-space trajectory planner with cubic, quintic and trapezoid profiles."""

    def __init__(self) -> None:
        self.n_samples = 900

    @staticmethod
    def _sort_waypoints(points: Sequence[JointWaypoint], total_time: float) -> List[JointWaypoint]:
        pts = [p.copy() for p in points]
        pts.sort(key=lambda p: p.t)
        for p in pts:
            p.t = clamp(float(p.t), 0.0, total_time)
        for i in range(1, len(pts)):
            if pts[i].t <= pts[i - 1].t + 1e-4:
                pts[i].t = min(total_time, pts[i - 1].t + 1e-4)
        return pts

    def plan(
        self,
        points: Sequence[JointWaypoint],
        total_time: float,
        method: str = "cubic",
        auto_smooth: bool = True,
        vmax: float = 1.5,
        amax: float = 2.0,
    ) -> Dict[str, np.ndarray]:
        if len(points) < 2:
            raise ValueError("At least two waypoints are required.")
        pts = self._sort_waypoints(points, total_time)
        times = np.linspace(0.0, total_time, self.n_samples)
        q = np.zeros((self.n_samples, 2))
        v = np.zeros_like(q)
        a = np.zeros_like(q)

        for joint in range(2):
            t_nodes = np.array([p.t for p in pts], dtype=float)
            q_nodes = np.array([p.q[joint] for p in pts], dtype=float)
            v_nodes = np.array([p.v[joint] for p in pts], dtype=float)
            a_nodes = np.array([p.a[joint] for p in pts], dtype=float)

            if method == "cubic":
                v_used = self._resolve_cubic_velocities(t_nodes, q_nodes, v_nodes, auto_smooth)
                q[:, joint], v[:, joint], a[:, joint] = self._sample_piecewise_cubic(times, t_nodes, q_nodes, v_used)
            elif method == "quintic":
                v_used = np.where(np.isnan(v_nodes), 0.0, v_nodes)
                q[:, joint], v[:, joint], a[:, joint] = self._sample_piecewise_quintic(
                    times, t_nodes, q_nodes, v_used, a_nodes
                )
            elif method == "trapezoid":
                q[:, joint], v[:, joint], a[:, joint] = self._sample_piecewise_trapezoid(
                    times, t_nodes, q_nodes, vmax, amax
                )
            else:
                raise ValueError(f"Unknown trajectory method: {method}")

        return {"t": times, "q": q, "v": v, "a": a, "waypoints": pts}

    def _resolve_cubic_velocities(
        self, t: np.ndarray, q: np.ndarray, v: np.ndarray, auto_smooth: bool
    ) -> np.ndarray:
        """Resolve missing velocities; optionally solve natural cubic-spline slopes."""
        known = ~np.isnan(v)
        if not auto_smooth:
            out = np.where(known, v, 0.0)
            return out
        if len(t) <= 2:
            out = np.where(known, v, 0.0)
            return out
        if known.all():
            return v.copy()
        smooth = self._natural_cubic_slopes(t, q)
        smooth[known] = v[known]
        return smooth

    @staticmethod
    def _natural_cubic_slopes(t: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Compute first derivatives of a natural cubic spline without scipy."""
        n = len(t)
        h = np.diff(t)
        if n == 2 or np.any(h <= 0):
            return np.array([(q[1] - q[0]) / max(h[0], EPS)] * n)

        lower = np.zeros(n)
        diag = np.ones(n)
        upper = np.zeros(n)
        rhs = np.zeros(n)

        diag[0] = 2.0 * h[0]
        upper[0] = h[0]
        rhs[0] = 3.0 * (q[1] - q[0])

        for i in range(1, n - 1):
            lower[i] = h[i]
            diag[i] = 2.0 * (h[i - 1] + h[i])
            upper[i] = h[i - 1]
            rhs[i] = 3.0 * (
                h[i] * (q[i] - q[i - 1]) / h[i - 1]
                + h[i - 1] * (q[i + 1] - q[i]) / h[i]
            )

        lower[-1] = h[-1]
        diag[-1] = 2.0 * h[-1]
        rhs[-1] = 3.0 * (q[-1] - q[-2])
        return TrajectoryPlanner._solve_tridiagonal(lower, diag, upper, rhs)

    @staticmethod
    def _solve_tridiagonal(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Thomas algorithm for tridiagonal linear systems."""
        n = len(diag)
        c = upper.copy()
        d = diag.copy()
        b = rhs.copy()
        for i in range(1, n):
            factor = lower[i] / max(d[i - 1], EPS)
            d[i] -= factor * c[i - 1]
            b[i] -= factor * b[i - 1]
        x = np.zeros(n)
        x[-1] = b[-1] / max(d[-1], EPS)
        for i in range(n - 2, -1, -1):
            x[i] = (b[i] - c[i] * x[i + 1]) / max(d[i], EPS)
        return x

    @staticmethod
    def _segment_indices(samples: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(nodes, samples, side="right") - 1
        return np.clip(idx, 0, len(nodes) - 2)

    def _sample_piecewise_cubic(
        self, samples: np.ndarray, t: np.ndarray, q: np.ndarray, v: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        out_q = np.zeros_like(samples)
        out_v = np.zeros_like(samples)
        out_a = np.zeros_like(samples)
        idxs = self._segment_indices(samples, t)
        for i in range(len(t) - 1):
            mask = idxs == i
            if not np.any(mask):
                continue
            dt = max(t[i + 1] - t[i], EPS)
            tau = samples[mask] - t[i]
            a0 = q[i]
            a1 = v[i]
            a2 = (3.0 * (q[i + 1] - q[i]) / dt - 2.0 * v[i] - v[i + 1]) / dt
            a3 = (2.0 * (q[i] - q[i + 1]) / dt + v[i] + v[i + 1]) / (dt * dt)
            out_q[mask] = a0 + a1 * tau + a2 * tau**2 + a3 * tau**3
            out_v[mask] = a1 + 2.0 * a2 * tau + 3.0 * a3 * tau**2
            out_a[mask] = 2.0 * a2 + 6.0 * a3 * tau
        return out_q, out_v, out_a

    def _sample_piecewise_quintic(
        self,
        samples: np.ndarray,
        t: np.ndarray,
        q: np.ndarray,
        v: np.ndarray,
        acc: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        out_q = np.zeros_like(samples)
        out_v = np.zeros_like(samples)
        out_a = np.zeros_like(samples)
        idxs = self._segment_indices(samples, t)
        for i in range(len(t) - 1):
            mask = idxs == i
            if not np.any(mask):
                continue
            dt = max(t[i + 1] - t[i], EPS)
            tau = samples[mask] - t[i]
            c0 = q[i]
            c1 = v[i]
            c2 = 0.5 * acc[i]
            dq = q[i + 1] - (c0 + c1 * dt + c2 * dt**2)
            dv = v[i + 1] - (c1 + 2.0 * c2 * dt)
            da = acc[i + 1] - (2.0 * c2)
            mat = np.array(
                [
                    [dt**3, dt**4, dt**5],
                    [3.0 * dt**2, 4.0 * dt**3, 5.0 * dt**4],
                    [6.0 * dt, 12.0 * dt**2, 20.0 * dt**3],
                ],
                dtype=float,
            )
            c3, c4, c5 = np.linalg.solve(mat, np.array([dq, dv, da], dtype=float))
            out_q[mask] = c0 + c1 * tau + c2 * tau**2 + c3 * tau**3 + c4 * tau**4 + c5 * tau**5
            out_v[mask] = c1 + 2.0 * c2 * tau + 3.0 * c3 * tau**2 + 4.0 * c4 * tau**3 + 5.0 * c5 * tau**4
            out_a[mask] = 2.0 * c2 + 6.0 * c3 * tau + 12.0 * c4 * tau**2 + 20.0 * c5 * tau**3
        return out_q, out_v, out_a

    def _sample_piecewise_trapezoid(
        self,
        samples: np.ndarray,
        t: np.ndarray,
        q: np.ndarray,
        vmax: float,
        amax: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        out_q = np.zeros_like(samples)
        out_v = np.zeros_like(samples)
        out_a = np.zeros_like(samples)
        idxs = self._segment_indices(samples, t)
        vmax = max(abs(vmax), 1e-3)
        amax = max(abs(amax), 1e-3)
        for i in range(len(t) - 1):
            mask = idxs == i
            if not np.any(mask):
                continue
            duration = max(t[i + 1] - t[i], EPS)
            tau = samples[mask] - t[i]
            dq = q[i + 1] - q[i]
            direction = 1.0 if dq >= 0 else -1.0
            dist = abs(dq)
            if dist < EPS:
                out_q[mask] = q[i]
                out_v[mask] = 0.0
                out_a[mask] = 0.0
                continue

            # If constraints cannot finish inside the user-specified time, scale v_peak down.
            v_peak_time = amax * duration / 2.0
            v_peak_dist = 2.0 * math.sqrt(amax * dist / 2.0)
            v_peak = min(vmax, v_peak_time, v_peak_dist)
            if v_peak <= EPS:
                v_peak = dist / duration

            t_acc = v_peak / amax
            d_acc = 0.5 * amax * t_acc * t_acc
            if 2.0 * d_acc >= dist:
                t_acc = math.sqrt(dist / amax)
                t_flat = 0.0
                t_profile = 2.0 * t_acc
            else:
                t_flat = (dist - 2.0 * d_acc) / v_peak
                t_profile = 2.0 * t_acc + t_flat

            # Stretch the profile to exactly match segment duration while preserving shape.
            scale = duration / max(t_profile, EPS)
            tau_p = tau / scale
            vel_scale = 1.0 / scale
            acc_scale = 1.0 / (scale * scale)

            pos = np.zeros_like(tau)
            vel = np.zeros_like(tau)
            acc = np.zeros_like(tau)
            m1 = tau_p <= t_acc
            m2 = (tau_p > t_acc) & (tau_p <= t_acc + t_flat)
            m3 = tau_p > t_acc + t_flat
            pos[m1] = 0.5 * amax * tau_p[m1] ** 2
            vel[m1] = amax * tau_p[m1]
            acc[m1] = amax
            pos[m2] = d_acc + v_peak * (tau_p[m2] - t_acc)
            vel[m2] = v_peak
            acc[m2] = 0.0
            td = tau_p[m3] - t_acc - t_flat
            pos[m3] = d_acc + v_peak * t_flat + v_peak * td - 0.5 * amax * td**2
            vel[m3] = v_peak - amax * td
            acc[m3] = -amax
            pos = np.clip(pos, 0.0, dist)
            out_q[mask] = q[i] + direction * pos
            out_v[mask] = direction * vel * vel_scale
            out_a[mask] = direction * acc * acc_scale
        return out_q, out_v, out_a


class InteractiveSimulator:
    """Matplotlib based interactive simulator and editor."""

    METHOD_LABELS = {
        "三次多项式": "cubic",
        "五次多项式": "quintic",
        "梯形速度": "trapezoid",
    }
    METHOD_NAMES = {v: k for k, v in METHOD_LABELS.items()}
    WAYPOINT_ACTIONS = {
        "start": "start",
        "begin": "start",
        "起点": "start",
        "end": "end",
        "goal": "end",
        "target": "end",
        "终点": "end",
        "via": "via",
        "add": "via",
        "wp": "via",
        "waypoint": "via",
        "mid": "via",
        "途径点": "via",
        "途经点": "via",
        "中间点": "via",
        "经过点": "via",
        "路径点": "via",
    }

    def __init__(self) -> None:
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.config_path = os.path.join(self.base_dir, "arm_params.json")
        self.default_json_path = os.path.join(self.base_dir, "waypoints.json")
        self.default_csv_path = os.path.join(self.base_dir, "trajectory.csv")

        config = self._load_config()
        self.robot = RobotArm(config.get("L1", 1.2), config.get("L2", 1.0))
        self.planner = TrajectoryPlanner()

        self.total_time = float(config.get("T", 5.0))
        self.method = "cubic"
        self.auto_smooth = True
        self.show_workspace = True
        self.show_ee_trace = True
        self.add_mode = True
        self.space_mode = "joint"
        self.playing = False
        self.play_speed = 1.0
        self.current_time = 0.0
        self.last_wall_time = time.time()
        self.vmax = 1.5
        self.amax = 2.0
        self.q_limits = np.array([[-math.pi, math.pi], [-math.pi, math.pi]], dtype=float)
        self.max_speed_limit = 4.0

        self.joint_waypoints = [
            JointWaypoint(0.0, np.array([0.0, 0.0], dtype=float), np.array([0.0, 0.0], dtype=float)),
            JointWaypoint(
                self.total_time,
                np.array([math.pi / 2.0, -math.pi / 4.0], dtype=float),
                np.array([0.0, 0.0], dtype=float),
            ),
        ]
        self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        self.obstacles: List[Obstacle] = []

        self.selected_joint = 0
        self.drag_kind: Optional[str] = None
        self.drag_index: Optional[int] = None
        self.drag_joint: Optional[int] = None
        self.drag_obstacle_edge = False
        self.trajectory: Optional[Dict[str, np.ndarray]] = None
        self.comparison: Dict[str, Dict[str, np.ndarray]] = {}
        self.trace_points: List[Tuple[float, float]] = []
        self.collision_active = False
        self.avoidance_status = ""
        self.suppress_slider_event = False

        self._build_figure()
        self._connect_events()
        self.recompute(reset_time=True)
        self.anim = FuncAnimation(
            self.fig,
            self._animate,
            interval=1000.0 / 60.0,
            blit=False,
            cache_frame_data=False,
        )

    def _load_config(self) -> Dict[str, float]:
        if not os.path.exists(self.config_path):
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _build_figure(self) -> None:
        self.fig = plt.figure(figsize=(15.5, 8.8), constrained_layout=False)
        self.fig.canvas.manager.set_window_title("机械臂轨迹规划交互仿真 - 三次多项式及其他方法")
        outer = gridspec.GridSpec(
            1,
            2,
            width_ratios=[1.0, 2.0],
            left=0.035,
            right=0.99,
            top=0.96,
            bottom=0.04,
            wspace=0.08,
            figure=self.fig,
        )

        self.ax_arm = self.fig.add_subplot(outer[0, 0])
        right = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[0, 1], height_ratios=[1.65, 2.75], hspace=0.16
        )
        plots = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=right[0], hspace=0.12)
        self.ax_q = self.fig.add_subplot(plots[0])
        self.ax_v = self.fig.add_subplot(plots[1], sharex=self.ax_q)
        self.ax_a = self.fig.add_subplot(plots[2], sharex=self.ax_q)
        self.axes_curves = [self.ax_q, self.ax_v, self.ax_a]
        control = gridspec.GridSpecFromSubplotSpec(
            14,
            7,
            subplot_spec=right[1],
            width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.15],
            height_ratios=[0.78, 0.78, 0.78, 0.68, 0.68, 0.68, 0.68, 0.68, 0.95, 0.95, 1.0, 1.0, 1.0, 1.0],
            wspace=0.78,
            hspace=1.0,
        )

        self._setup_arm_axes()
        self._setup_curve_axes()
        self._setup_control_widgets(control)

    def _setup_arm_axes(self) -> None:
        reach = self.robot.l1 + self.robot.l2 + 0.35
        self.ax_arm.set_aspect("equal", adjustable="box")
        self.ax_arm.set_xlim(-reach, reach)
        self.ax_arm.set_ylim(-reach, reach)
        self.ax_arm.grid(True, color="0.88", linewidth=0.7)
        self.ax_arm.set_title("机械臂动画 / 笛卡尔编辑区")
        self.ax_arm.set_xlabel("x")
        self.ax_arm.set_ylabel("y")

        self.workspace_outer = Circle((0, 0), self.robot.l1 + self.robot.l2, fill=False, ls="--", lw=1.0, ec="0.55")
        self.workspace_inner = Circle((0, 0), abs(self.robot.l1 - self.robot.l2), fill=False, ls=":", lw=1.0, ec="0.6")
        self.ax_arm.add_patch(self.workspace_outer)
        self.ax_arm.add_patch(self.workspace_inner)
        self.link1_line, = self.ax_arm.plot([], [], color="#e45756", lw=7, solid_capstyle="round", label="L1")
        self.link2_line, = self.ax_arm.plot([], [], color="#4c78a8", lw=7, solid_capstyle="round", label="L2")
        self.joint_scatter = self.ax_arm.scatter(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            s=[70, 62, 82],
            c=["#222222", "#555555", "#111111"],
            zorder=5,
        )
        self.ee_trace_line, = self.ax_arm.plot([], [], "--", color="#2ca02c", lw=1.4, alpha=0.75, label="末端轨迹")
        self.ee_plan_line, = self.ax_arm.plot([], [], color="#2ca02c", lw=1.6, alpha=0.5, label="规划路径")
        self.cart_wp_scatter = self.ax_arm.scatter([], [], s=54, marker="s", c="#2ca02c", edgecolors="white", zorder=6)
        self.ee_compare_lines: List = []
        self.obstacle_patches: List[Circle] = []
        self.ax_arm.legend(loc="upper right", fontsize=8)

    def _setup_curve_axes(self) -> None:
        labels = [("关节角度 q(t) / rad", self.ax_q), ("角速度 w(t) / rad/s", self.ax_v), ("角加速度 a(t) / rad/s^2", self.ax_a)]
        for label, ax in labels:
            ax.grid(True, color="0.9", linewidth=0.7)
            ax.set_ylabel(label)
        self.ax_a.set_xlabel("时间 / s")

        self.q_lines = [
            self.ax_q.plot([], [], color="#e45756", lw=2.0, label="theta1")[0],
            self.ax_q.plot([], [], color="#4c78a8", lw=2.0, label="theta2")[0],
        ]
        self.v_lines = [
            self.ax_v.plot([], [], color="#e45756", lw=1.8, label="omega1")[0],
            self.ax_v.plot([], [], color="#4c78a8", lw=1.8, label="omega2")[0],
        ]
        self.a_lines = [
            self.ax_a.plot([], [], color="#e45756", lw=1.8, label="alpha1")[0],
            self.ax_a.plot([], [], color="#4c78a8", lw=1.8, label="alpha2")[0],
        ]
        self.compare_lines: List = []
        self.limit_highlights: List = []
        self.time_markers = [ax.axvline(0.0, color="0.15", lw=1.0, alpha=0.75) for ax in self.axes_curves]
        self.wp_scatters = [
            self.ax_q.scatter([], [], s=58, c="#e45756", edgecolors="white", zorder=6),
            self.ax_q.scatter([], [], s=58, c="#4c78a8", edgecolors="white", zorder=6),
        ]
        self.ax_q.legend(loc="upper right", ncol=2, fontsize=8)
        self.ax_v.legend(loc="upper right", ncol=2, fontsize=8)
        self.ax_a.legend(loc="upper right", ncol=2, fontsize=8)

    def _setup_control_widgets(self, control: gridspec.GridSpecFromSubplotSpec) -> None:
        def ax_at(row: int, col: int, colspan: int = 1, rowspan: int = 1):
            ax = self.fig.add_subplot(control[row : row + rowspan, col : col + colspan])
            return ax

        self.btn_play = Button(ax_at(0, 0), "播放")
        self.btn_reset = Button(ax_at(0, 1), "重置")
        self.btn_mode = Button(ax_at(0, 2), "模式:关节")
        self.btn_add_mode = Button(ax_at(0, 3), "添加:开")
        self.btn_clear = Button(ax_at(0, 4), "清除点")
        self.btn_export = Button(ax_at(0, 5), "导出CSV")
        self.btn_save = Button(ax_at(0, 6), "保存JSON")
        self.btn_load = Button(ax_at(1, 6), "加载JSON")

        self.slider_time = Slider(ax_at(1, 0, 3), "时间", 0.0, self.total_time, valinit=0.0, valstep=0.001)
        self.slider_speed = Slider(ax_at(1, 3, 2), "速度倍率", 0.1, 5.0, valinit=self.play_speed)
        self.slider_total_time = Slider(ax_at(1, 5), "T", 1.0, 20.0, valinit=self.total_time)

        self.slider_l1 = Slider(ax_at(2, 0, 2), "L1", 0.5, 2.0, valinit=self.robot.l1)
        self.slider_l2 = Slider(ax_at(2, 2, 2), "L2", 0.5, 2.0, valinit=self.robot.l2)
        self.slider_vmax = Slider(ax_at(2, 4), "Vmax", 0.1, 8.0, valinit=self.vmax)
        self.slider_amax = Slider(ax_at(2, 5), "Amax", 0.1, 12.0, valinit=self.amax)

        self.slider_speed_limit = Slider(
            ax_at(3, 0, 6), "速度上限", 0.2, 10.0, valinit=self.max_speed_limit, valfmt="%.1f"
        )
        self.slider_q1min = Slider(
            ax_at(4, 0, 6), "q1下限", -math.pi, math.pi, valinit=self.q_limits[0, 0], valfmt="%+.2f"
        )
        self.slider_q1max = Slider(
            ax_at(5, 0, 6), "q1上限", -math.pi, math.pi, valinit=self.q_limits[0, 1], valfmt="%+.2f"
        )
        self.slider_q2min = Slider(
            ax_at(6, 0, 6), "q2下限", -math.pi, math.pi, valinit=self.q_limits[1, 0], valfmt="%+.2f"
        )
        self.slider_q2max = Slider(
            ax_at(7, 0, 6), "q2上限", -math.pi, math.pi, valinit=self.q_limits[1, 1], valfmt="%+.2f"
        )

        self.radio_method = RadioButtons(ax_at(8, 0, rowspan=2), ("三次多项式", "五次多项式", "梯形速度"), active=0)
        self.radio_joint = RadioButtons(ax_at(8, 1, rowspan=2), ("关节1", "关节2"), active=0)
        self.check_options = CheckButtons(
            ax_at(8, 2, rowspan=2),
            ("工作空间", "末端轨迹", "自动平滑"),
            (self.show_workspace, self.show_ee_trace, self.auto_smooth),
        )

        self.textbox_edit = TextBox(ax_at(8, 3, 4), "输入", initial="")
        self.textbox_file = TextBox(ax_at(9, 3, 4), "文件", initial=self.default_json_path)
        self.ax_table = ax_at(10, 0, 5, 4)
        self.ax_status = ax_at(10, 5, 2, 4)
        for ax in (self.ax_table, self.ax_status):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("0.72")
        self.table_text = self.ax_table.text(0.01, 0.98, "", va="top", ha="left", fontsize=7.6)
        self.status_text = self.ax_status.text(0.02, 0.78, "就绪", va="top", ha="left", fontsize=9)

        self._set_trapezoid_widgets_visible(False)

        self.btn_play.on_clicked(self._on_play)
        self.btn_reset.on_clicked(self._on_reset)
        self.btn_mode.on_clicked(self._on_mode)
        self.btn_add_mode.on_clicked(self._on_add_mode)
        self.btn_clear.on_clicked(self._on_clear)
        self.btn_export.on_clicked(self._on_export)
        self.btn_save.on_clicked(self._on_save)
        self.btn_load.on_clicked(self._on_load)
        self.slider_time.on_changed(self._on_time_slider)
        self.slider_speed.on_changed(self._on_speed_slider)
        self.slider_total_time.on_changed(self._on_total_time_slider)
        self.slider_l1.on_changed(self._on_length_slider)
        self.slider_l2.on_changed(self._on_length_slider)
        self.slider_vmax.on_changed(self._on_trap_slider)
        self.slider_amax.on_changed(self._on_trap_slider)
        for slider in (
            self.slider_q1min,
            self.slider_q1max,
            self.slider_q2min,
            self.slider_q2max,
            self.slider_speed_limit,
        ):
            slider.on_changed(self._on_limits_slider)
        self.radio_method.on_clicked(self._on_method)
        self.radio_joint.on_clicked(self._on_joint_select)
        self.check_options.on_clicked(self._on_check)
        self.textbox_edit.on_submit(self._on_text_submit)

    def _connect_events(self) -> None:
        self.fig.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

    def _set_trapezoid_widgets_visible(self, visible: bool) -> None:
        for widget in (self.slider_vmax, self.slider_amax):
            widget.ax.set_visible(visible)

    def _joint_to_cart_waypoints(self, points: Sequence[JointWaypoint]) -> List[CartesianWaypoint]:
        out = []
        for p in points:
            _, _, ee = self.robot.forward(float(p.q[0]), float(p.q[1]))
            out.append(CartesianWaypoint(p.t, ee))
        return out

    def _cart_to_joint_waypoints(self, points: Sequence[CartesianWaypoint]) -> List[JointWaypoint]:
        out: List[JointWaypoint] = []
        prev = None
        for p in sorted(points, key=lambda item: item.t):
            q = self.robot.choose_ik(float(p.xy[0]), float(p.xy[1]), prev, p.elbow)
            if q is None:
                self._set_status("存在不可达笛卡尔路径点，已保留上一可行角度")
                q = prev.copy() if prev is not None else np.array([0.0, 0.0])
            out.append(JointWaypoint(p.t, q, np.array([np.nan, np.nan]), np.array([0.0, 0.0])))
            prev = q
        if len(out) >= 1:
            out[0].v[:] = 0.0
            out[-1].v[:] = 0.0
        return out

    def recompute(self, reset_time: bool = True) -> None:
        """Replan, redraw curves and reset animation state when requested."""
        self.total_time = float(self.slider_total_time.val) if hasattr(self, "slider_total_time") else self.total_time
        self._normalize_waypoint_times()
        active_points = self.joint_waypoints if self.space_mode == "joint" else self._cart_to_joint_waypoints(self.cart_waypoints)
        self.avoidance_status = ""
        try:
            nominal = self.planner.plan(
                active_points,
                self.total_time,
                self.method,
                self.auto_smooth,
                self.vmax,
                self.amax,
            )
            if self.obstacles and self._trajectory_collides(nominal):
                avoid_points = self._build_obstacle_avoiding_waypoints(active_points)
                self.trajectory = self._sample_linear_joint_trajectory(avoid_points)
                inserted = max(0, len(avoid_points) - len(active_points))
                self.avoidance_status = f"避障路径+{inserted}点" if inserted else "避障路径"
                self.comparison = {}
            else:
                self.trajectory = nominal
                self.comparison = self._build_comparison(active_points)
        except Exception as exc:
            self._set_status(f"规划失败: {exc}")
            return
        if reset_time:
            self.current_time = 0.0
            self.trace_points.clear()
            self.suppress_slider_event = True
            self.slider_time.valmax = self.total_time
            self.slider_time.ax.set_xlim(self.slider_time.valmin, self.slider_time.valmax)
            self.slider_time.set_val(0.0)
            self.suppress_slider_event = False
        else:
            self.current_time = clamp(self.current_time, 0.0, self.total_time)
        self._update_all_static()
        self._update_frame(self.current_time)
        self.fig.canvas.draw_idle()

    def _normalize_waypoint_times(self) -> None:
        for collection in (self.joint_waypoints, self.cart_waypoints):
            if not collection:
                continue
            collection.sort(key=lambda p: p.t)
            for p in collection:
                p.t = clamp(float(p.t), 0.0, self.total_time)
            if len(collection) >= 2:
                collection[0].t = 0.0
                collection[-1].t = self.total_time
            for i in range(1, len(collection)):
                if collection[i].t <= collection[i - 1].t + 1e-3:
                    collection[i].t = min(self.total_time, collection[i - 1].t + 1e-3)

    def _build_comparison(self, points: Sequence[JointWaypoint]) -> Dict[str, Dict[str, np.ndarray]]:
        methods = ["cubic", "quintic"]
        if self.method == "trapezoid":
            methods.append("trapezoid")
        out = {}
        for method in methods:
            if method == self.method:
                continue
            try:
                out[method] = self.planner.plan(points, self.total_time, method, self.auto_smooth, self.vmax, self.amax)
            except Exception:
                pass
        return out

    def _trajectory_collides(self, trajectory: Dict[str, np.ndarray]) -> bool:
        for q in trajectory["q"][::3]:
            if self._configuration_collides(q, 0.0):
                return True
        return False

    def _build_obstacle_avoiding_waypoints(self, points: Sequence[JointWaypoint]) -> List[JointWaypoint]:
        pts = [p.copy() for p in sorted(points, key=lambda item: item.t)]
        if len(pts) < 2:
            return pts
        out: List[JointWaypoint] = []
        current_q = pts[0].q.copy()
        for i in range(len(pts) - 1):
            end = pts[i + 1]
            q_path = self._plan_joint_segment_astar(current_q, end.q)
            if q_path is None:
                raise ValueError("障碍物阻断路径或端点处于障碍物内")
            q_path = self._shortcut_joint_path(q_path)
            timed = self._time_joint_path(q_path, pts[i].t, end.t)
            if i > 0:
                timed = timed[1:]
            out.extend(timed)
            current_q = q_path[-1].copy()
        if out:
            out[0].v[:] = 0.0
            out[-1].v[:] = 0.0
        return out

    def _plan_joint_segment_astar(self, q_start: np.ndarray, q_goal: np.ndarray) -> Optional[List[np.ndarray]]:
        q_start = np.array(q_start, dtype=float)
        q_goal = np.array(q_goal, dtype=float)
        variants = [q_goal]
        for k1 in (-1, 0, 1):
            for k2 in (-1, 0, 1):
                if k1 == 0 and k2 == 0:
                    continue
                variants.append(q_goal + np.array([k1 * TWO_PI, k2 * TWO_PI], dtype=float))
        variants.sort(key=lambda q: float(np.linalg.norm(q - q_start)))

        for candidate in variants:
            path = self._plan_joint_segment_astar_once(q_start, candidate)
            if path is not None:
                return path
        return None

    def _plan_joint_segment_astar_once(self, q_start: np.ndarray, q_goal: np.ndarray) -> Optional[List[np.ndarray]]:
        clearance = 0.035
        if self._configuration_collides(q_start, clearance) or self._configuration_collides(q_goal, clearance):
            return None
        if not self._edge_collides(q_start, q_goal, clearance):
            return [q_start, q_goal]

        grid_size = 71
        (q1_lo, q1_hi), (q2_lo, q2_hi) = self._planning_bounds(q_start, q_goal)
        q1_values = np.linspace(q1_lo, q1_hi, grid_size)
        q2_values = np.linspace(q2_lo, q2_hi, grid_size)
        start_idx = self._nearest_grid_index(q_start, q1_values, q2_values)
        goal_idx = self._nearest_grid_index(q_goal, q1_values, q2_values)
        if start_idx == goal_idx:
            return None

        neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        open_heap = [(float(np.linalg.norm(q_start - q_goal)), 0.0, start_idx)]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        best_cost = {start_idx: 0.0}
        closed = set()
        free_cache: Dict[Tuple[int, int], bool] = {}

        def idx_q(idx: Tuple[int, int]) -> np.ndarray:
            if idx == start_idx:
                return q_start
            if idx == goal_idx:
                return q_goal
            return np.array([q1_values[idx[0]], q2_values[idx[1]]], dtype=float)

        def is_free(idx: Tuple[int, int]) -> bool:
            if idx in free_cache:
                return free_cache[idx]
            q = idx_q(idx)
            free_cache[idx] = not self._configuration_collides(q, clearance)
            return free_cache[idx]

        while open_heap:
            _priority, cost, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_idx:
                return self._reconstruct_joint_path(came_from, current, start_idx, goal_idx, q_start, q_goal, q1_values, q2_values)
            closed.add(current)
            current_q = idx_q(current)

            for di, dj in neighbors:
                nb = (current[0] + di, current[1] + dj)
                if nb[0] < 0 or nb[0] >= grid_size or nb[1] < 0 or nb[1] >= grid_size:
                    continue
                if nb in closed or not is_free(nb):
                    continue
                nb_q = idx_q(nb)
                if self._edge_collides(current_q, nb_q, clearance):
                    continue
                step_cost = float(np.linalg.norm(nb_q - current_q))
                new_cost = cost + step_cost
                if new_cost >= best_cost.get(nb, float("inf")):
                    continue
                best_cost[nb] = new_cost
                came_from[nb] = current
                priority = new_cost + float(np.linalg.norm(nb_q - q_goal))
                heapq.heappush(open_heap, (priority, new_cost, nb))
        return None

    def _planning_bounds(self, q_start: np.ndarray, q_goal: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        bounds = []
        for j in range(2):
            limit_lo = min(float(self.q_limits[j, 0]), float(self.q_limits[j, 1]))
            limit_hi = max(float(self.q_limits[j, 0]), float(self.q_limits[j, 1]))
            lo = min(limit_lo, float(q_start[j]), float(q_goal[j])) - 0.08
            hi = max(limit_hi, float(q_start[j]), float(q_goal[j])) + 0.08
            if hi - lo < 0.2:
                center = 0.5 * (lo + hi)
                lo = center - 0.1
                hi = center + 0.1
            bounds.append((lo, hi))
        return bounds[0], bounds[1]

    @staticmethod
    def _nearest_grid_index(q: np.ndarray, q1_values: np.ndarray, q2_values: np.ndarray) -> Tuple[int, int]:
        i = int(np.argmin(np.abs(q1_values - q[0])))
        j = int(np.argmin(np.abs(q2_values - q[1])))
        return i, j

    def _reconstruct_joint_path(
        self,
        came_from: Dict[Tuple[int, int], Tuple[int, int]],
        current: Tuple[int, int],
        start_idx: Tuple[int, int],
        goal_idx: Tuple[int, int],
        q_start: np.ndarray,
        q_goal: np.ndarray,
        q1_values: np.ndarray,
        q2_values: np.ndarray,
    ) -> List[np.ndarray]:
        idx_path = [current]
        while current != start_idx:
            current = came_from[current]
            idx_path.append(current)
        idx_path.reverse()
        q_path = []
        for idx in idx_path:
            if idx == start_idx:
                q_path.append(q_start.copy())
            elif idx == goal_idx:
                q_path.append(q_goal.copy())
            else:
                q_path.append(np.array([q1_values[idx[0]], q2_values[idx[1]]], dtype=float))
        return q_path

    def _shortcut_joint_path(self, q_path: List[np.ndarray]) -> List[np.ndarray]:
        if len(q_path) <= 2:
            return q_path
        clearance = 0.035
        out = [q_path[0]]
        i = 0
        while i < len(q_path) - 1:
            j = len(q_path) - 1
            while j > i + 1 and self._edge_collides(q_path[i], q_path[j], clearance):
                j -= 1
            out.append(q_path[j])
            i = j
        return out

    def _time_joint_path(self, q_path: List[np.ndarray], t0: float, t1: float) -> List[JointWaypoint]:
        if len(q_path) <= 1:
            return [JointWaypoint(t0, q_path[0].copy(), np.array([np.nan, np.nan]), np.array([0.0, 0.0]))]
        lengths = [0.0]
        for i in range(1, len(q_path)):
            lengths.append(lengths[-1] + float(np.linalg.norm(q_path[i] - q_path[i - 1])))
        total = lengths[-1]
        if total < EPS:
            times = np.linspace(t0, t1, len(q_path))
        else:
            times = [t0 + (t1 - t0) * length / total for length in lengths]
        return [
            JointWaypoint(float(times[i]), q.copy(), np.array([np.nan, np.nan]), np.array([0.0, 0.0]))
            for i, q in enumerate(q_path)
        ]

    def _sample_linear_joint_trajectory(self, points: Sequence[JointWaypoint]) -> Dict[str, np.ndarray]:
        pts = [p.copy() for p in sorted(points, key=lambda item: item.t)]
        if len(pts) < 2:
            raise ValueError("At least two waypoints are required.")
        t_nodes = np.array([p.t for p in pts], dtype=float)
        for i in range(1, len(t_nodes)):
            if t_nodes[i] <= t_nodes[i - 1] + 1e-6:
                t_nodes[i] = min(self.total_time, t_nodes[i - 1] + 1e-6)
        q_nodes = np.array([p.q for p in pts], dtype=float)
        times = np.linspace(0.0, self.total_time, self.planner.n_samples)
        q = np.column_stack([np.interp(times, t_nodes, q_nodes[:, j]) for j in range(2)])
        dt = max(times[1] - times[0], EPS) if len(times) > 1 else 1.0
        edge_order = 2 if len(times) > 2 else 1
        v = np.gradient(q, dt, axis=0, edge_order=edge_order)
        a = np.gradient(v, dt, axis=0, edge_order=edge_order)
        return {"t": times, "q": q, "v": v, "a": a, "waypoints": pts}

    def _configuration_collides(self, q: np.ndarray, clearance: float = 0.0) -> bool:
        base, elbow, end = self.robot.forward(float(q[0]), float(q[1]))
        for obs in self.obstacles:
            c = np.array([obs.x, obs.y])
            radius = obs.r + clearance
            if self._segment_distance(base, elbow, c) <= radius or self._segment_distance(elbow, end, c) <= radius:
                return True
        return False

    def _edge_collides(self, q0: np.ndarray, q1: np.ndarray, clearance: float = 0.0) -> bool:
        dist = float(np.linalg.norm(q1 - q0))
        steps = max(3, int(math.ceil(dist / 0.025)) + 1)
        for alpha in np.linspace(0.0, 1.0, steps):
            q = (1.0 - alpha) * q0 + alpha * q1
            if self._configuration_collides(q, clearance):
                return True
        return False

    def _update_all_static(self) -> None:
        if self.trajectory is None:
            return
        t = self.trajectory["t"]
        q = self.trajectory["q"]
        v = self.trajectory["v"]
        a = self.trajectory["a"]
        for j in range(2):
            self.q_lines[j].set_data(t, q[:, j])
            self.v_lines[j].set_data(t, v[:, j])
            self.a_lines[j].set_data(t, a[:, j])

        for line in self.compare_lines:
            line.remove()
        self.compare_lines.clear()
        style = {"alpha": 0.35, "ls": "--", "lw": 1.2}
        for method, data in self.comparison.items():
            suffix = self.METHOD_NAMES.get(method, method)
            for j, color in enumerate(("#e45756", "#4c78a8")):
                self.compare_lines.append(self.ax_q.plot(data["t"], data["q"][:, j], color=color, label=f"{suffix}-q{j+1}", **style)[0])
                self.compare_lines.append(self.ax_v.plot(data["t"], data["v"][:, j], color=color, **style)[0])
                self.compare_lines.append(self.ax_a.plot(data["t"], data["a"][:, j], color=color, **style)[0])

        self._update_cartesian_plan_lines()
        self._update_limit_highlights()
        self._update_waypoint_markers()
        self._update_obstacles()
        self._update_workspace()
        self._update_tables()
        for ax in self.axes_curves:
            ax.set_xlim(0.0, self.total_time)
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)
        self.ax_q.legend(loc="upper right", ncol=2, fontsize=8)

    def _update_cartesian_plan_lines(self) -> None:
        if self.trajectory is None:
            return
        xy = self._trajectory_to_xy(self.trajectory)
        self.ee_plan_line.set_data(xy[:, 0], xy[:, 1])
        for line in self.ee_compare_lines:
            line.remove()
        self.ee_compare_lines.clear()
        colors = {"cubic": "#e45756", "quintic": "#4c78a8", "trapezoid": "#72b7b2"}
        for method, data in self.comparison.items():
            cmp_xy = self._trajectory_to_xy(data)
            line, = self.ax_arm.plot(
                cmp_xy[:, 0],
                cmp_xy[:, 1],
                ls="--",
                lw=1.2,
                color=colors.get(method, "0.35"),
                alpha=0.35,
            )
            self.ee_compare_lines.append(line)

    def _trajectory_to_xy(self, trajectory: Dict[str, np.ndarray]) -> np.ndarray:
        q = trajectory["q"]
        xy = np.zeros((len(q), 2))
        for i, item in enumerate(q):
            _, _, end = self.robot.forward(float(item[0]), float(item[1]))
            xy[i] = end
        return xy

    def _update_limit_highlights(self) -> None:
        for artist in self.limit_highlights:
            artist.remove()
        self.limit_highlights.clear()
        if self.trajectory is None:
            return
        t = self.trajectory["t"]
        q = self.trajectory["q"]
        v = self.trajectory["v"]
        for j in range(2):
            lo, hi = self.q_limits[j]
            mask = (q[:, j] < min(lo, hi)) | (q[:, j] > max(lo, hi))
            self._add_highlight_segments(self.ax_q, t, q[:, j], mask)
            vm = np.abs(v[:, j]) > self.max_speed_limit
            self._add_highlight_segments(self.ax_v, t, v[:, j], vm)

    def _add_highlight_segments(self, ax, t: np.ndarray, y: np.ndarray, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        start = None
        for i, bad in enumerate(mask):
            if bad and start is None:
                start = i
            if start is not None and ((not bad) or i == len(mask) - 1):
                end = i if not bad else i + 1
                line, = ax.plot(t[start:end], y[start:end], color="#f2c94c", lw=5.0, alpha=0.7, zorder=2)
                self.limit_highlights.append(line)
                start = None

    def _update_waypoint_markers(self) -> None:
        pts = sorted(self.joint_waypoints, key=lambda p: p.t)
        for j in range(2):
            offsets = np.array([[p.t, p.q[j]] for p in pts], dtype=float) if pts else np.empty((0, 2))
            self.wp_scatters[j].set_offsets(offsets)

        if self.space_mode == "cartesian":
            cpts = sorted(self.cart_waypoints, key=lambda p: p.t)
            offsets = np.array([p.xy for p in cpts], dtype=float) if cpts else np.empty((0, 2))
            self.cart_wp_scatter.set_offsets(offsets)
            self.cart_wp_scatter.set_visible(True)
        else:
            self.cart_wp_scatter.set_visible(False)

    def _update_workspace(self) -> None:
        inner, outer = self.robot.workspace_radii()
        self.workspace_outer.set_radius(outer)
        self.workspace_inner.set_radius(inner)
        self.workspace_outer.set_visible(self.show_workspace)
        self.workspace_inner.set_visible(self.show_workspace and inner > 1e-5)
        reach = outer + 0.35
        self.ax_arm.set_xlim(-reach, reach)
        self.ax_arm.set_ylim(-reach, reach)

    def _update_obstacles(self) -> None:
        while len(self.obstacle_patches) < len(self.obstacles):
            patch = Circle((0.0, 0.0), 0.1, fc="#999999", ec="#444444", alpha=0.35, zorder=3)
            self.ax_arm.add_patch(patch)
            self.obstacle_patches.append(patch)
        while len(self.obstacle_patches) > len(self.obstacles):
            self.obstacle_patches.pop().remove()
        for patch, obs in zip(self.obstacle_patches, self.obstacles):
            patch.center = (obs.x, obs.y)
            patch.radius = obs.r

    def _update_tables(self) -> None:
        rows = []
        if self.space_mode == "joint":
            rows.append("关节路径点: idx | t | q1 | q2 | v1 | v2 | a1 | a2")
            for i, p in enumerate(sorted(self.joint_waypoints, key=lambda item: item.t)):
                v1 = "nan" if np.isnan(p.v[0]) else f"{p.v[0]:+.2f}"
                v2 = "nan" if np.isnan(p.v[1]) else f"{p.v[1]:+.2f}"
                rows.append(
                    f"{i:02d} {p.t:5.2f} {p.q[0]:+6.2f} {p.q[1]:+6.2f} {v1:>6} {v2:>6} {p.a[0]:+6.2f} {p.a[1]:+6.2f}"
                )
        else:
            rows.append("笛卡尔路径点: idx | t | x | y | elbow")
            for i, p in enumerate(sorted(self.cart_waypoints, key=lambda item: item.t)):
                rows.append(f"{i:02d} {p.t:5.2f} {p.xy[0]:+6.2f} {p.xy[1]:+6.2f} {p.elbow}")
        if self.space_mode == "joint":
            rows.append("输入: start,q1,q2 | end,q1,q2 | via,t,q1,q2")
            rows.append("强制笛卡尔: cart,start,x,y | cart,end,x,y | cart,via,t,x,y")
        else:
            rows.append("输入: start,x,y | end,x,y | via,t,x,y")
            rows.append("强制关节: joint,start,q1,q2 | joint,end,q1,q2 | joint,via,t,q1,q2")
        rows.append("操作: 左键添加/拖动, 右键删除, 双击后在输入框提交精确值")
        rows.append("障碍物: Shift+左键添加, 拖动圆心移动, 拖边改半径")
        rows.append("避障: 有障碍物时自动规划绕障关节路径")
        self.table_text.set_text("\n".join(rows[:11]))

    def _animate(self, _frame: int):
        now = time.time()
        dt = now - self.last_wall_time
        self.last_wall_time = now
        if self.playing and self.trajectory is not None:
            self.current_time += dt * self.play_speed
            if self.current_time >= self.total_time:
                self.current_time = self.total_time
                self.playing = False
                self.btn_play.label.set_text("播放")
            self._update_frame(self.current_time)
            self.suppress_slider_event = True
            self.slider_time.set_val(self.current_time)
            self.suppress_slider_event = False
        return []

    def _update_frame(self, t: float) -> None:
        if self.trajectory is None:
            return
        q = self._sample_current_q(t)
        base, elbow, end = self.robot.forward(float(q[0]), float(q[1]))
        collision = self._check_collision(base, elbow, end)
        self.collision_active = collision
        color1, color2 = ("#d62728", "#d62728") if collision else ("#e45756", "#4c78a8")
        self.link1_line.set_data([base[0], elbow[0]], [base[1], elbow[1]])
        self.link2_line.set_data([elbow[0], end[0]], [elbow[1], end[1]])
        self.link1_line.set_color(color1)
        self.link2_line.set_color(color2)
        self.joint_scatter.set_offsets(np.array([base, elbow, end]))
        if self.show_ee_trace and (not self.trace_points or np.linalg.norm(np.array(self.trace_points[-1]) - end) > 0.005):
            self.trace_points.append((float(end[0]), float(end[1])))
            if len(self.trace_points) > 1500:
                self.trace_points = self.trace_points[-1500:]
        if self.show_ee_trace and self.trace_points:
            arr = np.array(self.trace_points)
            self.ee_trace_line.set_data(arr[:, 0], arr[:, 1])
            self.ee_trace_line.set_visible(True)
        else:
            self.ee_trace_line.set_data([], [])
            self.ee_trace_line.set_visible(False)
        for marker in self.time_markers:
            marker.set_xdata([t, t])
        self._set_status("碰撞警告" if collision else self._status_base_text())
        self.fig.canvas.draw_idle()

    def _sample_current_q(self, t: float) -> np.ndarray:
        if self.trajectory is None:
            return np.zeros(2)
        tt = self.trajectory["t"]
        q = self.trajectory["q"]
        return np.array([np.interp(t, tt, q[:, 0]), np.interp(t, tt, q[:, 1])])

    def _check_collision(self, base: np.ndarray, elbow: np.ndarray, end: np.ndarray) -> bool:
        for obs in self.obstacles:
            c = np.array([obs.x, obs.y])
            if self._segment_distance(base, elbow, c) <= obs.r or self._segment_distance(elbow, end, c) <= obs.r:
                return True
        return False

    @staticmethod
    def _segment_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < EPS:
            return float(np.linalg.norm(p - a))
        u = clamp(float(np.dot(p - a, ab) / denom), 0.0, 1.0)
        closest = a + u * ab
        return float(np.linalg.norm(p - closest))

    def _status_base_text(self) -> str:
        parts = [self.METHOD_NAMES.get(self.method, self.method), f"{self.current_time:4.2f}/{self.total_time:4.2f}s"]
        parts.append("笛卡尔" if self.space_mode == "cartesian" else "关节")
        if self.add_mode:
            parts.append("添加模式")
        if self.avoidance_status:
            parts.append(self.avoidance_status)
        return " | ".join(parts)

    def _set_status(self, text: str) -> None:
        self.status_text.set_text(text)

    def _on_play(self, _event) -> None:
        self.playing = not self.playing
        self.last_wall_time = time.time()
        self.btn_play.label.set_text("暂停" if self.playing else "播放")

    def _on_reset(self, _event) -> None:
        self.playing = False
        self.btn_play.label.set_text("播放")
        self.current_time = 0.0
        self.trace_points.clear()
        self.suppress_slider_event = True
        self.slider_time.set_val(0.0)
        self.suppress_slider_event = False
        self._update_frame(0.0)

    def _on_mode(self, _event) -> None:
        if self.space_mode == "joint":
            self.space_mode = "cartesian"
            self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
            self.btn_mode.label.set_text("模式:笛卡尔")
        else:
            self.space_mode = "joint"
            self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
            self.btn_mode.label.set_text("模式:关节")
        self.recompute(reset_time=True)

    def _on_add_mode(self, _event) -> None:
        self.add_mode = not self.add_mode
        self.btn_add_mode.label.set_text("添加:开" if self.add_mode else "添加:关")
        self._update_tables()
        self.fig.canvas.draw_idle()

    def _on_clear(self, _event) -> None:
        if self.space_mode == "joint":
            self.joint_waypoints = [
                JointWaypoint(0.0, np.array([0.0, 0.0]), np.array([0.0, 0.0])),
                JointWaypoint(self.total_time, np.array([math.pi / 2.0, -math.pi / 4.0]), np.array([0.0, 0.0])),
            ]
            self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        else:
            self.cart_waypoints = self._joint_to_cart_waypoints(
                [
                    JointWaypoint(0.0, np.array([0.0, 0.0])),
                    JointWaypoint(self.total_time, np.array([math.pi / 2.0, -math.pi / 4.0])),
                ]
            )
            self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
        self.recompute(reset_time=True)

    def _on_export(self, _event) -> None:
        if self.trajectory is None:
            return
        path = os.path.join(self.base_dir, "trajectory.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "theta1", "theta2", "omega1", "omega2", "alpha1", "alpha2"])
            for i, t in enumerate(self.trajectory["t"]):
                writer.writerow(
                    [
                        f"{t:.8f}",
                        f"{self.trajectory['q'][i, 0]:.10f}",
                        f"{self.trajectory['q'][i, 1]:.10f}",
                        f"{self.trajectory['v'][i, 0]:.10f}",
                        f"{self.trajectory['v'][i, 1]:.10f}",
                        f"{self.trajectory['a'][i, 0]:.10f}",
                        f"{self.trajectory['a'][i, 1]:.10f}",
                    ]
                )
        self._set_status(f"已导出: {path}")

    def _on_save(self, _event) -> None:
        path = self.textbox_file.text.strip() or self.default_json_path
        data = {
            "space_mode": self.space_mode,
            "total_time": self.total_time,
            "method": self.method,
            "L1": self.robot.l1,
            "L2": self.robot.l2,
            "joint_waypoints": [
                {"t": p.t, "q": p.q.tolist(), "v": self._nan_to_none(p.v), "a": p.a.tolist()} for p in self.joint_waypoints
            ],
            "cart_waypoints": [{"t": p.t, "xy": p.xy.tolist(), "elbow": p.elbow} for p in self.cart_waypoints],
            "obstacles": [{"x": o.x, "y": o.y, "r": o.r} for o in self.obstacles],
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._set_status(f"已保存: {path}")
        except OSError as exc:
            self._set_status(f"保存失败: {exc}")

    @staticmethod
    def _nan_to_none(values: np.ndarray) -> List[Optional[float]]:
        return [None if np.isnan(v) else float(v) for v in values]

    def _on_load(self, _event) -> None:
        path = self.textbox_file.text.strip() or self.default_json_path
        if not os.path.exists(path):
            self._set_status(f"文件不存在: {path}")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            self._set_status(f"加载失败: {exc}")
            return
        try:
            self.total_time = float(data.get("total_time", self.total_time))
            self.slider_total_time.set_val(clamp(self.total_time, 1.0, 20.0))
            self.robot.set_lengths(float(data.get("L1", self.robot.l1)), float(data.get("L2", self.robot.l2)))
            self.slider_l1.set_val(clamp(self.robot.l1, 0.5, 2.0))
            self.slider_l2.set_val(clamp(self.robot.l2, 0.5, 2.0))
            self.joint_waypoints = []
            for item in data.get("joint_waypoints", []):
                v = np.array([np.nan if value is None else float(value) for value in item.get("v", [np.nan, np.nan])])
                self.joint_waypoints.append(
                    JointWaypoint(
                        float(item["t"]),
                        np.array(item["q"], dtype=float),
                        v,
                        np.array(item.get("a", [0.0, 0.0]), dtype=float),
                    )
                )
            self.cart_waypoints = [
                CartesianWaypoint(float(item["t"]), np.array(item["xy"], dtype=float), item.get("elbow", "auto"))
                for item in data.get("cart_waypoints", [])
            ]
            if len(self.joint_waypoints) < 2:
                self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
            if len(self.cart_waypoints) < 2:
                self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
            self.obstacles = [Obstacle(float(o["x"]), float(o["y"]), float(o.get("r", 0.22))) for o in data.get("obstacles", [])]
            mode = data.get("space_mode", self.space_mode)
            self.space_mode = "cartesian" if mode == "cartesian" else "joint"
            self.btn_mode.label.set_text("模式:笛卡尔" if self.space_mode == "cartesian" else "模式:关节")
            method = data.get("method", self.method)
            if method in self.METHOD_NAMES:
                self.method = method
            self.recompute(reset_time=True)
            self._set_status(f"已加载: {path}")
        except Exception as exc:
            self._set_status(f"配置格式错误: {exc}")

    def _on_time_slider(self, value: float) -> None:
        if self.suppress_slider_event:
            return
        self.current_time = clamp(float(value), 0.0, self.total_time)
        self._update_frame(self.current_time)

    def _on_speed_slider(self, value: float) -> None:
        self.play_speed = float(value)

    def _on_total_time_slider(self, value: float) -> None:
        old = max(self.total_time, EPS)
        self.total_time = float(value)
        scale = self.total_time / old
        for collection in (self.joint_waypoints, self.cart_waypoints):
            for p in collection:
                p.t *= scale
        self.recompute(reset_time=True)

    def _on_length_slider(self, _value: float) -> None:
        self.robot.set_lengths(float(self.slider_l1.val), float(self.slider_l2.val))
        if self.space_mode == "joint":
            self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        else:
            self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
        self.recompute(reset_time=True)

    def _on_trap_slider(self, _value: float) -> None:
        self.vmax = float(self.slider_vmax.val)
        self.amax = float(self.slider_amax.val)
        if self.method == "trapezoid":
            self.recompute(reset_time=True)

    def _on_limits_slider(self, _value: float) -> None:
        self.q_limits[0, 0] = float(self.slider_q1min.val)
        self.q_limits[0, 1] = float(self.slider_q1max.val)
        self.q_limits[1, 0] = float(self.slider_q2min.val)
        self.q_limits[1, 1] = float(self.slider_q2max.val)
        self.max_speed_limit = float(self.slider_speed_limit.val)
        self._update_limit_highlights()
        self.fig.canvas.draw_idle()

    def _on_method(self, label: str) -> None:
        self.method = self.METHOD_LABELS.get(label, "cubic")
        self._set_trapezoid_widgets_visible(self.method == "trapezoid")
        self.recompute(reset_time=True)

    def _on_joint_select(self, label: str) -> None:
        self.selected_joint = 0 if label == "关节1" else 1

    def _on_check(self, label: str) -> None:
        if label == "工作空间":
            self.show_workspace = not self.show_workspace
        elif label == "末端轨迹":
            self.show_ee_trace = not self.show_ee_trace
        elif label == "自动平滑":
            self.auto_smooth = not self.auto_smooth
            if self.method == "cubic":
                self.recompute(reset_time=True)
                return
        self._update_workspace()
        self._update_frame(self.current_time)
        self.fig.canvas.draw_idle()

    def _on_mouse_press(self, event) -> None:
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        if event.inaxes == self.ax_arm:
            self._arm_mouse_press(event)
        elif event.inaxes == self.ax_q:
            self._joint_mouse_press(event)

    def _arm_mouse_press(self, event) -> None:
        if event.button == 1 and getattr(event, "key", None) == "shift":
            self.obstacles.append(Obstacle(float(event.xdata), float(event.ydata)))
            self.recompute(reset_time=False)
            return
        obs_hit = self._nearest_obstacle(event.xdata, event.ydata)
        if obs_hit is not None:
            idx, on_edge = obs_hit
            if event.button == 3:
                self.obstacles.pop(idx)
                self.recompute(reset_time=False)
                return
            self.drag_kind = "obstacle"
            self.drag_index = idx
            self.drag_obstacle_edge = on_edge
            return

        if self.space_mode != "cartesian":
            return
        idx = self._nearest_cart_waypoint(event.xdata, event.ydata)
        if idx is not None:
            if event.button == 3:
                self._delete_cart_waypoint(idx)
                return
            if event.dblclick:
                self.drag_kind = "edit_cart"
                self.drag_index = idx
                self._prime_textbox_for_cart(idx)
                return
            self.drag_kind = "cart"
            self.drag_index = idx
            return
        if self.add_mode and event.button == 1:
            self._add_cart_waypoint(float(event.xdata), float(event.ydata))

    def _joint_mouse_press(self, event) -> None:
        idx, joint = self._nearest_joint_waypoint(event.xdata, event.ydata)
        if idx is not None:
            if event.button == 3:
                self._delete_joint_waypoint(idx)
                return
            if event.dblclick:
                self.drag_kind = "edit_joint"
                self.drag_index = idx
                self.drag_joint = joint
                self._prime_textbox_for_joint(idx)
                return
            self.drag_kind = "joint"
            self.drag_index = idx
            self.drag_joint = joint
            return
        if self.space_mode == "joint" and self.add_mode and event.button == 1:
            self._add_joint_waypoint(float(event.xdata), float(event.ydata), self.selected_joint)

    def _on_mouse_release(self, _event) -> None:
        if self.drag_kind in {"joint", "cart", "obstacle"}:
            self.recompute(reset_time=True if self.drag_kind in {"joint", "cart"} else False)
        self.drag_kind = None
        self.drag_index = None
        self.drag_joint = None
        self.drag_obstacle_edge = False

    def _on_mouse_move(self, event) -> None:
        if self.drag_kind is None or event.xdata is None or event.ydata is None:
            return
        if self.drag_kind == "joint" and event.inaxes == self.ax_q:
            pts = sorted(self.joint_waypoints, key=lambda p: p.t)
            idx = int(self.drag_index)
            joint = int(self.drag_joint)
            p = pts[idx]
            if idx not in (0, len(pts) - 1):
                p.t = clamp(float(event.xdata), 0.0, self.total_time)
            p.q[joint] = float(event.ydata)
            self.joint_waypoints = pts
            self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
            self.recompute(reset_time=False)
        elif self.drag_kind == "cart" and event.inaxes == self.ax_arm:
            pts = sorted(self.cart_waypoints, key=lambda p: p.t)
            idx = int(self.drag_index)
            pts[idx].xy = np.array([float(event.xdata), float(event.ydata)])
            self.cart_waypoints = pts
            self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
            self.recompute(reset_time=False)
        elif self.drag_kind == "obstacle" and event.inaxes == self.ax_arm:
            obs = self.obstacles[int(self.drag_index)]
            if self.drag_obstacle_edge:
                obs.r = clamp(math.hypot(float(event.xdata) - obs.x, float(event.ydata) - obs.y), 0.03, 2.0)
            else:
                obs.x = float(event.xdata)
                obs.y = float(event.ydata)
            self._update_obstacles()
            self._update_frame(self.current_time)

    def _nearest_joint_waypoint(self, x: float, y: float) -> Tuple[Optional[int], Optional[int]]:
        pts = sorted(self.joint_waypoints, key=lambda p: p.t)
        if not pts:
            return None, None
        x_span = max(self.ax_q.get_xlim()[1] - self.ax_q.get_xlim()[0], EPS)
        y_span = max(self.ax_q.get_ylim()[1] - self.ax_q.get_ylim()[0], EPS)
        best = (None, None, float("inf"))
        for i, p in enumerate(pts):
            for j in range(2):
                d = math.hypot((p.t - x) / x_span, (p.q[j] - y) / y_span)
                if d < best[2]:
                    best = (i, j, d)
        if best[2] < 0.035:
            return best[0], best[1]
        return None, None

    def _nearest_cart_waypoint(self, x: float, y: float) -> Optional[int]:
        pts = sorted(self.cart_waypoints, key=lambda p: p.t)
        if not pts:
            return None
        x_span = max(self.ax_arm.get_xlim()[1] - self.ax_arm.get_xlim()[0], EPS)
        y_span = max(self.ax_arm.get_ylim()[1] - self.ax_arm.get_ylim()[0], EPS)
        distances = [math.hypot((p.xy[0] - x) / x_span, (p.xy[1] - y) / y_span) for p in pts]
        idx = int(np.argmin(distances))
        return idx if distances[idx] < 0.04 else None

    def _nearest_obstacle(self, x: float, y: float) -> Optional[Tuple[int, bool]]:
        for i, obs in enumerate(self.obstacles):
            dist = math.hypot(x - obs.x, y - obs.y)
            if abs(dist - obs.r) < 0.08:
                return i, True
            if dist < obs.r:
                return i, False
        return None

    def _add_joint_waypoint(self, t: float, q_value: float, joint: int) -> None:
        t = clamp(t, 0.0, self.total_time)
        current_q = self._sample_current_q(t)
        q = current_q.copy()
        q[joint] = q_value
        wp = JointWaypoint(t, q, np.array([np.nan, np.nan]), np.array([0.0, 0.0]))
        self.joint_waypoints.append(wp)
        self.joint_waypoints.sort(key=lambda p: p.t)
        self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        self.recompute(reset_time=True)

    def _delete_joint_waypoint(self, idx: int) -> None:
        pts = sorted(self.joint_waypoints, key=lambda p: p.t)
        if len(pts) <= 2 or idx in (0, len(pts) - 1):
            self._set_status("起点/终点不能删除")
            return
        pts.pop(idx)
        self.joint_waypoints = pts
        self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        self.recompute(reset_time=True)

    def _add_cart_waypoint(self, x: float, y: float) -> None:
        t = self.current_time
        self.cart_waypoints.append(CartesianWaypoint(t, np.array([x, y], dtype=float)))
        self.cart_waypoints.sort(key=lambda p: p.t)
        self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
        self.recompute(reset_time=True)

    def _delete_cart_waypoint(self, idx: int) -> None:
        pts = sorted(self.cart_waypoints, key=lambda p: p.t)
        if len(pts) <= 2 or idx in (0, len(pts) - 1):
            self._set_status("起点/终点不能删除")
            return
        pts.pop(idx)
        self.cart_waypoints = pts
        self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
        self.recompute(reset_time=True)

    def _prime_textbox_for_joint(self, idx: int) -> None:
        pts = sorted(self.joint_waypoints, key=lambda p: p.t)
        p = pts[idx]
        v1 = "" if np.isnan(p.v[0]) else f"{p.v[0]:.6g}"
        v2 = "" if np.isnan(p.v[1]) else f"{p.v[1]:.6g}"
        self.textbox_edit.set_val(
            f"joint,{idx},{p.t:.6g},{p.q[0]:.6g},{p.q[1]:.6g},{v1},{v2},{p.a[0]:.6g},{p.a[1]:.6g}"
        )
        self._set_status("格式: joint,idx,t,q1,q2,v1,v2,a1,a2")

    def _prime_textbox_for_cart(self, idx: int) -> None:
        pts = sorted(self.cart_waypoints, key=lambda p: p.t)
        p = pts[idx]
        self.textbox_edit.set_val(f"cart,{idx},{p.t:.6g},{p.xy[0]:.6g},{p.xy[1]:.6g},{p.elbow}")
        self._set_status("格式: cart,idx,t,x,y,auto|up|down")

    def _on_text_submit(self, text: str) -> None:
        normalized = text.replace("，", ",").replace("；", ",").replace(";", ",")
        parts = [p.strip() for p in normalized.split(",")]
        if not parts or not parts[0]:
            return
        try:
            prefix = parts[0].lower()
            if prefix in {"joint", "j", "关节"}:
                action = self.WAYPOINT_ACTIONS.get(parts[1].lower()) if len(parts) > 1 else None
                if action is None:
                    self._apply_joint_text(parts)
                else:
                    self._apply_waypoint_text("joint", action, parts[2:])
            elif prefix in {"cart", "c", "xy", "笛卡尔"}:
                action = self.WAYPOINT_ACTIONS.get(parts[1].lower()) if len(parts) > 1 else None
                if action is None:
                    self._apply_cart_text(parts)
                else:
                    self._apply_waypoint_text("cartesian", action, parts[2:])
            elif prefix in self.WAYPOINT_ACTIONS:
                self._apply_waypoint_text(self.space_mode, self.WAYPOINT_ACTIONS[prefix], parts[1:])
            else:
                self._set_status("输入: start/end/via 或 joint/cart,...")
        except Exception as exc:
            self._set_status(f"输入格式错误: {exc}")

    def _apply_joint_text(self, parts: List[str]) -> None:
        if len(parts) < 5:
            raise ValueError("joint,idx,t,q1,q2[,v1,v2,a1,a2]")
        idx = int(parts[1])
        pts = sorted(self.joint_waypoints, key=lambda p: p.t)
        p = pts[idx]
        if idx not in (0, len(pts) - 1):
            p.t = clamp(float(parts[2]), 0.0, self.total_time)
        p.q = np.array([float(parts[3]), float(parts[4])], dtype=float)
        if len(parts) >= 7:
            p.v = np.array([self._parse_optional_float(parts[5]), self._parse_optional_float(parts[6])], dtype=float)
        if len(parts) >= 9:
            p.a = np.array([float(parts[7]), float(parts[8])], dtype=float)
        self.joint_waypoints = pts
        self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        self.recompute(reset_time=True)

    def _apply_cart_text(self, parts: List[str]) -> None:
        if len(parts) < 5:
            raise ValueError("cart,idx,t,x,y[,auto|up|down]")
        idx = int(parts[1])
        pts = sorted(self.cart_waypoints, key=lambda p: p.t)
        p = pts[idx]
        if idx not in (0, len(pts) - 1):
            p.t = clamp(float(parts[2]), 0.0, self.total_time)
        p.xy = np.array([float(parts[3]), float(parts[4])], dtype=float)
        if len(parts) >= 6 and parts[5] in {"auto", "up", "down"}:
            p.elbow = parts[5]
        self.cart_waypoints = pts
        self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
        self.recompute(reset_time=True)

    def _apply_waypoint_text(self, space: str, action: str, values: List[str]) -> None:
        if space == "joint":
            self._apply_joint_waypoint_text(action, values)
        else:
            self._apply_cart_waypoint_text(action, values)

    def _apply_joint_waypoint_text(self, action: str, values: List[str]) -> None:
        pts = sorted(self.joint_waypoints, key=lambda p: p.t)
        if action in {"start", "end"}:
            if len(values) < 2:
                raise ValueError("start/end,q1,q2")
            q = np.array([float(values[0]), float(values[1])], dtype=float)
            idx = 0 if action == "start" else -1
            pts[idx].t = 0.0 if action == "start" else self.total_time
            pts[idx].q = q
            status = "已更新关节起点" if action == "start" else "已更新关节终点"
        else:
            if len(values) < 3:
                raise ValueError("via,t,q1,q2")
            t = self._clamp_via_time(float(values[0]))
            q = np.array([float(values[1]), float(values[2])], dtype=float)
            pts.append(JointWaypoint(t, q, np.array([np.nan, np.nan]), np.array([0.0, 0.0])))
            status = "已添加关节途径点"
        self.joint_waypoints = sorted(pts, key=lambda p: p.t)
        self.cart_waypoints = self._joint_to_cart_waypoints(self.joint_waypoints)
        self.recompute(reset_time=True)
        self._set_status(status)

    def _apply_cart_waypoint_text(self, action: str, values: List[str]) -> None:
        pts = sorted(self.cart_waypoints, key=lambda p: p.t)
        if action in {"start", "end"}:
            if len(values) < 2:
                raise ValueError("start/end,x,y[,auto|up|down]")
            xy = np.array([float(values[0]), float(values[1])], dtype=float)
            elbow = self._parse_elbow(values[2]) if len(values) >= 3 else "auto"
            self._require_reachable(xy)
            idx = 0 if action == "start" else -1
            pts[idx].t = 0.0 if action == "start" else self.total_time
            pts[idx].xy = xy
            pts[idx].elbow = elbow
            status = "已更新笛卡尔起点" if action == "start" else "已更新笛卡尔终点"
        else:
            if len(values) < 3:
                raise ValueError("via,t,x,y[,auto|up|down]")
            t = self._clamp_via_time(float(values[0]))
            xy = np.array([float(values[1]), float(values[2])], dtype=float)
            elbow = self._parse_elbow(values[3]) if len(values) >= 4 else "auto"
            self._require_reachable(xy)
            pts.append(CartesianWaypoint(t, xy, elbow))
            status = "已添加笛卡尔途径点"
        self.cart_waypoints = sorted(pts, key=lambda p: p.t)
        self.joint_waypoints = self._cart_to_joint_waypoints(self.cart_waypoints)
        self.recompute(reset_time=True)
        self._set_status(status)

    def _clamp_via_time(self, t: float) -> float:
        margin = min(1e-3, max(self.total_time * 0.001, EPS))
        if self.total_time <= 2.0 * margin:
            return clamp(t, 0.0, self.total_time)
        return clamp(t, margin, self.total_time - margin)

    def _parse_elbow(self, text: str) -> str:
        value = text.strip().lower()
        if value in {"", "auto", "自动"}:
            return "auto"
        if value in {"up", "上", "肘上"}:
            return "up"
        if value in {"down", "下", "肘下"}:
            return "down"
        raise ValueError("elbow 只能是 auto/up/down")

    def _require_reachable(self, xy: np.ndarray) -> None:
        if not self.robot.inverse(float(xy[0]), float(xy[1])):
            raise ValueError(f"笛卡尔点不可达: x={xy[0]:.3g}, y={xy[1]:.3g}")

    @staticmethod
    def _parse_optional_float(text: str) -> float:
        if text == "" or text.lower() in {"nan", "none", "auto"}:
            return np.nan
        return float(text)

    def run(self) -> None:
        plt.show()


def main() -> None:
    sim = InteractiveSimulator()
    sim.run()


if __name__ == "__main__":
    main()
