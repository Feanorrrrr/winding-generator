from __future__ import annotations

from dataclasses import dataclass
from math import tan, radians
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# All slanted segments use the same fixed geometric angle.
LINE_ANGLE_DEG = 10.0
PHASE_COLORS = ("#d62728", "#2ca02c", "#1f77b4")  # red, green, blue
SLOT_SIDE_OFFSET = 0.35  # draw on the slot rectangle left/right edge


@dataclass(frozen=True)
class _CoilConnection:
    """One coil in magnetic order for one phase."""

    row_idx: int
    phase_idx: int
    start_slot: int  # 0-based slot index
    end_slot: int    # 0-based slot index
    sign: int        # C2 sign for this row/phase (+1 / -1)


def _validate_inputs(C1: np.ndarray, C2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    C1 = np.asarray(C1, dtype=int)
    C2 = np.asarray(C2, dtype=int)

    if C1.ndim != 2 or C2.ndim != 2:
        raise ValueError("C1 and C2 must both be 2D matrices.")
    if C1.shape[0] != C1.shape[1]:
        raise ValueError(f"C1 must be square, got shape {C1.shape}.")
    if C1.shape[1] != C2.shape[0]:
        raise ValueError(
            f"Shape mismatch: C1 is {C1.shape}, C2 is {C2.shape}; "
            "require C1.shape[1] == C2.shape[0]."
        )

    n_slot, n_coil = C1.shape
    _ = n_slot
    for k in range(n_coil):
        col = C1[:, k]
        pos = np.where(col == 1)[0]
        neg = np.where(col == -1)[0]
        if pos.size != 1 or neg.size != 1:
            raise ValueError(
                f"C1 column {k} must contain exactly one +1 and one -1."
            )
        bad = np.where((col != 0) & (col != 1) & (col != -1))[0]
        if bad.size > 0:
            raise ValueError(f"C1 column {k} contains invalid nonzero values.")

    n_phase = C2.shape[1]
    for k in range(n_coil):
        nz = np.where(C2[k, :] != 0)[0]
        if nz.size != 1:
            raise ValueError(
                f"C2 row {k} must contain exactly one nonzero phase entry."
            )
        val = int(C2[k, nz[0]])
        if val not in (-1, 1):
            raise ValueError(f"C2 row {k} nonzero value must be +/-1, got {val}.")

    if n_phase < 1:
        raise ValueError("C2 must have at least one phase column.")
    return C1, C2


def _extract_phase_coils(C1: np.ndarray, C2: np.ndarray) -> List[List[_CoilConnection]]:
    """
    Build per-phase ordered coil list, strictly following C2 row order.
    Direction rule for drawing:
    - start_slot always uses C1(+1) side
    - end_slot always uses C1(-1) side
    C2 only determines which phase this coil belongs to (and row order).
    """
    n_coil, n_phase = C2.shape
    phase_coils: List[List[_CoilConnection]] = [[] for _ in range(n_phase)]

    for row in range(n_coil):
        p = int(np.where(C2[row, :] != 0)[0][0])
        sgn = int(C2[row, p])

        col = C1[:, row]
        s_pos = int(np.where(col == 1)[0][0])
        s_neg = int(np.where(col == -1)[0][0])

        start_slot = s_pos
        end_slot = s_neg

        phase_coils[p].append(
            _CoilConnection(
                row_idx=row,
                phase_idx=p,
                start_slot=start_slot,
                end_slot=end_slot,
                sign=sgn,
            )
        )
    return phase_coils

def _periodic_candidates(slot_zero_based: int, n_slot: int) -> List[float]:
    base = float(slot_zero_based + 1)  # use 1-based x-position for labels
    return [base + m * n_slot for m in range(-1, 4)]

def _unwrap_slots(slot_seq: Sequence[int], n_slot: int) -> List[float]:
    """
    Unwrap periodic slot indices to a continuous x-sequence.
    """
    if not slot_seq:
        return []

    out: List[float] = []
    cands0 = _periodic_candidates(slot_seq[0], n_slot)
    x0 = min(cands0, key=lambda v: abs(v - (slot_seq[0] + 1.0)))
    out.append(x0)

    for s in slot_seq[1:]:
        prev = out[-1]
        cands = _periodic_candidates(s, n_slot)
        x = min(cands, key=lambda v: abs(v - prev))
        out.append(x)
    return out

def _fit_to_display_window(xs: Sequence[float], n_slot: int, repeat_slots: int) -> List[float]:
    """
    Shift unwrapped x values to the visible range [1, n_slot + repeat_slots].
    """
    if not xs:
        return []
    lo = 1.0
    hi = float(n_slot + repeat_slots)
    mean_x = float(np.mean(xs))
    k = round((lo + hi) * 0.5 - mean_x)  # integer-ish shift first
    shifted = [x + k for x in xs]
    # If still out of range, apply periodic n_slot shifts.
    out: List[float] = []
    for x in shifted:
        while x < lo:
            x += n_slot
        while x > hi:
            x -= n_slot
        out.append(x)
    return out

def _draw_slot_frame(ax, n_slot: int, repeat_slots: int, slot_h: float = 1.0) -> None:
    total = n_slot + repeat_slots
    for i in range(total):
        x_center = i + 1
        rect = Rectangle(
            (x_center - 0.35, 0.0),
            0.7,
            slot_h,
            linewidth=1.0,
            edgecolor="#666666",
            facecolor="none",
            zorder=1,
        )
        ax.add_patch(rect)

        slot_label = (i % n_slot) + 1
        ax.text(
            x_center,
            -0.08,
            str(slot_label),
            ha="center",
            va="top",
            fontsize=10,
            color="#333333",
            zorder=5,
        )

def _line_intersection(
    x1: float,
    y1: float,
    m1: float,
    x2: float,
    y2: float,
    m2: float,
) -> Tuple[float, float]:
    """Intersection of two lines y-y0 = m(x-x0)."""
    if abs(m1 - m2) < 1e-12:
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))
    x = (y2 - y1 + m1 * x1 - m2 * x2) / (m1 - m2)
    y = y1 + m1 * (x - x1)
    return x, y


def _compute_upper_lower_focal_points(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    angle_deg: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Compute upper/lower focal points from two endpoints and a ray angle.

    Rule:
    - The left endpoint emits rays toward right side.
    - The right endpoint emits rays toward left side.
    - Upper focal point uses upward rays with the same absolute angle.
    - Lower focal point uses downward rays with the same absolute angle.
    """
    (x1, y1), (x2, y2) = p1, p2
    slope = tan(radians(angle_deg))

    if x1 <= x2:
        x_left, y_left = x1, y1
        x_right, y_right = x2, y2
    else:
        x_left, y_left = x2, y2
        x_right, y_right = x1, y1

    upper = _line_intersection(
        x_left, y_left, +slope,
        x_right, y_right, -slope,
    )
    lower = _line_intersection(
        x_left, y_left, -slope,
        x_right, y_right, +slope,
    )
    return upper, lower


def _select_pair_display_positions(
    slot_a: int,
    slot_b: int,
    *,
    n_slot: int,
    repeat_slots: int,
) -> Tuple[float, float]:
    """Pick periodic x positions for one coil in visible half-period window."""
    lo = 1.0
    hi = float(n_slot + repeat_slots)
    a_base = float(slot_a + 1)
    b_base = float(slot_b + 1)

    # User-specified rule:
    # If the first side (slot_a) is already in the second half-cycle,
    # render the second side (slot_b) in the appended half-period section.
    half_cycle = repeat_slots
    if a_base > half_cycle:
        b_shifted = b_base + n_slot if b_base <= half_cycle else b_base
        if lo <= a_base <= hi and lo <= b_shifted <= hi:
            return a_base, b_shifted

    candidates_a = _periodic_candidates(slot_a, n_slot)
    candidates_b = _periodic_candidates(slot_b, n_slot)

    best_a = candidates_a[0]
    best_b = candidates_b[0]
    best_cost = float("inf")
    for xa in candidates_a:
        for xb in candidates_b:
            span = abs(xa - xb)
            penalty = 0.0
            if xa < lo:
                penalty += (lo - xa) * 10.0
            elif xa > hi:
                penalty += (xa - hi) * 10.0
            if xb < lo:
                penalty += (lo - xb) * 10.0
            elif xb > hi:
                penalty += (xb - hi) * 10.0
            cost = span + penalty
            if cost < best_cost:
                best_cost = cost
                best_a = xa
                best_b = xb

    while best_a < lo and best_b < lo:
        best_a += n_slot
        best_b += n_slot
    while best_a > hi and best_b > hi:
        best_a -= n_slot
        best_b -= n_slot
    return best_a, best_b

def _draw_phase(
    ax,
    *,
    phase_idx: int,
    coils: Sequence[_CoilConnection],
    n_slot: int,
    repeat_slots: int,
    color: str,
    line_angle_deg: float,
) -> List:
    """
    Draw one phase and return all created artists (for show/hide toggle).
    """
    artists: List = []
    _ = phase_idx
    if not coils:
        return artists

    # Occupancy map per phase: first side in a slot goes to left edge, second to right edge.
    slot_used = np.zeros(n_slot, dtype=int)

    for coil in coils:
        x_pos, x_neg = _select_pair_display_positions(
            coil.start_slot,
            coil.end_slot,
            n_slot=n_slot,
            repeat_slots=repeat_slots,
        )

        # C1(+1) endpoint => up arrow
        occ_pos = int(slot_used[coil.start_slot])
        x_pos_edge = x_pos + (-SLOT_SIDE_OFFSET if occ_pos == 0 else SLOT_SIDE_OFFSET)
        slot_used[coil.start_slot] += 1

        # C1(-1) endpoint => down arrow
        occ_neg = int(slot_used[coil.end_slot])
        x_neg_edge = x_neg + (-SLOT_SIDE_OFFSET if occ_neg == 0 else SLOT_SIDE_OFFSET)
        slot_used[coil.end_slot] += 1

        arr_pos = ax.annotate(
            "",
            xy=(x_pos_edge, 0.92),
            xytext=(x_pos_edge, 0.12),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.6),
            zorder=6,
        )
        arr_neg = ax.annotate(
            "",
            xy=(x_neg_edge, 0.12),
            xytext=(x_neg_edge, 0.92),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.6),
            zorder=6,
        )
        artists.extend([arr_pos, arr_neg])

        # Upper branch: use the two upper endpoints (y=1.0).
        p_top_a = (x_pos_edge, 1.0)
        p_top_b = (x_neg_edge, 1.0)
        (x_up, y_up), _ = _compute_upper_lower_focal_points(
            p_top_a,
            p_top_b,
            line_angle_deg,
        )

        # Lower branch: use the two lower endpoints (y=0.0).
        p_bot_a = (x_pos_edge, 0.0)
        p_bot_b = (x_neg_edge, 0.0)
        _, (x_dn, y_dn) = _compute_upper_lower_focal_points(
            p_bot_a,
            p_bot_b,
            line_angle_deg,
        )

        top1 = Line2D([p_top_a[0], x_up], [p_top_a[1], y_up], color=color, lw=1.4, alpha=0.95, zorder=4)
        top2 = Line2D([p_top_b[0], x_up], [p_top_b[1], y_up], color=color, lw=1.4, alpha=0.95, zorder=4)
        bot1 = Line2D([p_bot_a[0], x_dn], [p_bot_a[1], y_dn], color=color, lw=1.4, alpha=0.95, zorder=4)
        bot2 = Line2D([p_bot_b[0], x_dn], [p_bot_b[1], y_dn], color=color, lw=1.4, alpha=0.95, zorder=4)
        ax.add_line(top1)
        ax.add_line(top2)
        ax.add_line(bot1)
        ax.add_line(bot2)
        artists.extend([top1, top2, bot1, bot2])
    return artists

def create_winding_diagram_figure(
    C1,
    C2,
    *,
    line_angle_deg: float = LINE_ANGLE_DEG,
) -> Tuple[Figure, object, Dict[int, List]]:
    """
    Build winding diagram figure from C1/C2.
    Returns:
    - fig
    - ax
    - phase_artists: dict {phase_idx: [artists...]} for visibility control
    """
    C1v, C2v = _validate_inputs(C1, C2)
    n_slot = C1v.shape[0]
    n_phase = C2v.shape[1]
    repeat_slots = max(1, n_slot // 2)  # half period extension

    phase_coils = _extract_phase_coils(C1v, C2v)

    fig = Figure(figsize=(14, 4.8), dpi=100)
    ax = fig.add_subplot(1, 1, 1)

    _draw_slot_frame(ax, n_slot=n_slot, repeat_slots=repeat_slots, slot_h=1.0)

    phase_artists: Dict[int, List] = {}
    for p in range(n_phase):
        color = PHASE_COLORS[p % len(PHASE_COLORS)]
        artists = _draw_phase(
            ax,
            phase_idx=p,
            coils=phase_coils[p],
            n_slot=n_slot,
            repeat_slots=repeat_slots,
            color=color,
            line_angle_deg=line_angle_deg,
        )
        phase_artists[p] = artists
    ax.set_xlim(0.2, n_slot + repeat_slots + 0.8)
    ax.set_ylim(-1.4 - 0.25 * max(0, n_phase - 1), 2.1 + 0.25 * max(0, n_phase - 1))
    ax.set_aspect("auto")
    ax.axis("off")
    fig.tight_layout()
    return fig, ax, phase_artists

def show_winding_diagram_dialog(
    parent: Optional[QWidget],
    C1,
    C2,
    *,
    title: str = "Winding Diagram",
    subtitle: Optional[str] = None,
    line_angle_deg: float = LINE_ANGLE_DEG,
) -> None:
    """
    Popup dialog for winding diagram with per-phase show/hide buttons.
    """
    C1v, C2v = _validate_inputs(C1, C2)
    n_phase = C2v.shape[1]

    fig, _, phase_artists = create_winding_diagram_figure(
        C1v,
        C2v,
        line_angle_deg=line_angle_deg,
    )

    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(1300, 620)

    root = QVBoxLayout(dlg)
    top_label = QLabel(f"Winding Diagram from C1/C2 | Phases = {n_phase} | Angle = {line_angle_deg:.1f}°")
    top_label.setAlignment(Qt.AlignCenter)
    top_label.setStyleSheet("font-weight: 600; font-size: 14px;")
    root.addWidget(top_label)

    if subtitle:
        sub = QLabel(subtitle)
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #555;")
        root.addWidget(sub)

    body = QHBoxLayout()
    root.addLayout(body, stretch=1)

    canvas = FigureCanvas(fig)
    body.addWidget(canvas, stretch=1)

    side = QVBoxLayout()
    side.addWidget(QLabel("Phase visibility"))

    buttons: List[QPushButton] = []

    for p in range(n_phase):
        btn = QPushButton(f"Phase {p + 1}")
        btn.setCheckable(True)
        btn.setChecked(True)
        color = PHASE_COLORS[p % len(PHASE_COLORS)]
        btn.setStyleSheet(
            "QPushButton {"
            f"border: 1px solid {color}; color: {color}; padding: 6px 10px;"
            "}"
            "QPushButton:checked {"
            f"background: {color}; color: white;"
            "}"
        )

        def _make_toggle(phase_idx: int):
            def _toggle(checked: bool):
                for artist in phase_artists.get(phase_idx, []):
                    artist.set_visible(checked)
                canvas.draw_idle()

            return _toggle

        btn.toggled.connect(_make_toggle(p))
        buttons.append(btn)
        side.addWidget(btn)

    side.addStretch(1)
    body.addLayout(side, stretch=0)

    dlg.exec()
