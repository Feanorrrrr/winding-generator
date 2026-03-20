# This file contains winding diagram drawing logic.
# It builds figure artists from validated C1 and C2 matrices.

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from Geometry import (
    computeUpperLowerFocalPoints,
    createDegreeArc,
    selectPairDisplayPositions,
)


_DEFAULT_CONFIG: Dict[str, Any] = {
    "default_line_angle_deg": 10.0,
    "phase_colors": ["#d62728", "#2ca02c", "#1f77b4"],
    "slot_side_offset": 0.35,
    "phase_arrow_line_width": 1.6,
    "phase_branch_line_width": 1.4,
    "jo_arc_deg": 30.0,
    "jo_line_style": "dashed",
    "jo_line_width": 0.6,
    "jo_up_or_down": 0,
    "jo_n_points": 120,
    "phase_start_end_arrow_length": 0.45,
    "phase_start_end_arrow_line_width": 1.4,
    "phase_marker_outer_size": 10.0,
    "phase_marker_inner_size": 6.0,
    "phase_marker_line_width": 1.2,
}


def _loadConfig() -> Dict[str, Any]:
    configData = dict(_DEFAULT_CONFIG)
    configPath = Path(__file__).with_name("DiagramConfig.json")
    if configPath.exists():
        try:
            loadedConfig = json.loads(configPath.read_text(encoding="utf-8"))
            if isinstance(loadedConfig, dict):
                configData.update(loadedConfig)
        except Exception:
            # Keep defaults if json file is invalid.
            pass
    return configData


_CFG = _loadConfig()

# Drawing constants (json-configurable)
DEFAULT_LINE_ANGLE_DEG = float(_CFG["default_line_angle_deg"])
PHASE_COLORS = tuple(_CFG["phase_colors"])
SLOT_SIDE_OFFSET = float(_CFG["slot_side_offset"])
PHASE_ARROW_LINE_WIDTH = float(_CFG["phase_arrow_line_width"])
PHASE_BRANCH_LINE_WIDTH = float(_CFG["phase_branch_line_width"])
JOA_ARC_DEG = float(_CFG["jo_arc_deg"])
JOA_LINE_STYLE = str(_CFG["jo_line_style"])
JOA_LINE_WIDTH = float(_CFG["jo_line_width"])
JOA_UP_OR_DOWN = int(_CFG["jo_up_or_down"])
JOA_N_POINTS = int(_CFG["jo_n_points"])
PHASE_SE_ARROW_LENGTH = float(_CFG["phase_start_end_arrow_length"])
PHASE_SE_ARROW_LINE_WIDTH = float(_CFG["phase_start_end_arrow_line_width"])
PHASE_MARKER_OUTER_SIZE = float(
    _CFG.get("phase_marker_outer_size", float(_CFG.get("phase_marker_outer_radius", 0.07)) * 140.0)
)
PHASE_MARKER_INNER_SIZE = float(
    _CFG.get("phase_marker_inner_size", float(_CFG.get("phase_marker_inner_radius", 0.04)) * 140.0)
)
PHASE_MARKER_LINE_WIDTH = float(_CFG["phase_marker_line_width"])


@dataclass(frozen=True)
class _CoilConnection:
    """One coil in magnetic order for one phase."""

    rowIdx: int
    phaseIdx: int
    startSlot: int  # 0-based slot index
    endSlot: int    # 0-based slot index
    sign: int        # C2 sign for this row/phase (+1 / -1)


def _extractPhaseCoils(C1: np.ndarray, C2: np.ndarray) -> List[List[_CoilConnection]]:
    """Build per-phase ordered coil list, strictly following C2 row order."""
    nCoil, nPhase = C2.shape
    phaseCoils: List[List[_CoilConnection]] = [[] for _ in range(nPhase)]

    for rowIdx in range(nCoil):
        phaseIdx = int(np.where(C2[rowIdx, :] != 0)[0][0])
        signValue = int(C2[rowIdx, phaseIdx])

        columnData = C1[:, rowIdx]
        startSlot = int(np.where(columnData == 1)[0][0])
        endSlot = int(np.where(columnData == -1)[0][0])

        phaseCoils[phaseIdx].append(
            _CoilConnection(
                rowIdx=rowIdx,
                phaseIdx=phaseIdx,
                startSlot=startSlot,
                endSlot=endSlot,
                sign=signValue,
            )
        )
    return phaseCoils


def _drawSlotFrame(ax, nSlot: int, repeatSlots: int, slotHeight: float = 1.0) -> None:
    totalSlots = nSlot + repeatSlots
    for slotIdx in range(totalSlots):
        xCenter = slotIdx + 1
        rect = Rectangle(
            (xCenter - 0.35, 0.0),
            0.7,
            slotHeight,
            linewidth=1.0,
            edgecolor="#666666",
            facecolor="none",
            zorder=1,
        )
        ax.add_patch(rect)

        slotLabel = (slotIdx % nSlot) + 1
        ax.text(
            xCenter,
            0.5 * slotHeight,
            str(slotLabel),
            ha="center",
            va="center",
            fontsize=10,
            color="#333333",
            zorder=5,
        )


def _drawJoArrow(
    ax,
    lowerFocusPoints: Sequence[Tuple[float, float]],
    *,
    color: str,
    arcDeg: float = JOA_ARC_DEG,
    lineStyle: str = JOA_LINE_STYLE,
    lineWidth: float = JOA_LINE_WIDTH,
    upOrDown: int = JOA_UP_OR_DOWN,
) -> List:
    """Draw jumping-order arc arrows between consecutive lower focal points."""
    artists: List = []
    pointCount = len(lowerFocusPoints)
    if pointCount < 2:
        return artists

    for idx in range(pointCount - 1):
        startPoint = lowerFocusPoints[idx]
        endPoint = lowerFocusPoints[idx + 1]

        arc = createDegreeArc(
            startPoint,
            endPoint,
            arcDeg,
            lineStyle,
            lineWidth,
            upOrDown,
            color=color,
            zorder=5,
            nPoints=JOA_N_POINTS,
        )
        ax.add_line(arc)
        artists.append(arc)

        # Arrow direction follows tangent at arc endpoint.
        xData = arc.get_xdata()
        yData = arc.get_ydata()
        if len(xData) >= 2:
            arr = ax.annotate(
                "",
                xy=(xData[-1], yData[-1]),
                xytext=(xData[-2], yData[-2]),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    lw=max(1.0, lineWidth),
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=6,
            )
            artists.append(arr)
    return artists


def _drawPhaseStartEndArrows(
    ax,
    *,
    firstLeftMid: Tuple[float, float],
    lastRightMid: Tuple[float, float],
    color: str,
    arrowLen: float = PHASE_SE_ARROW_LENGTH,
    lineWidth: float = PHASE_SE_ARROW_LINE_WIDTH,
) -> List:
    """
    Draw start/end arrows for one phase.
    - Start arrow: vertical up, pointing to first coil left-lower slanted edge midpoint.
    - End arrow: vertical down, starting from last coil right-lower slanted edge midpoint.
    """
    artists: List = []
    xStart, yStart = firstLeftMid
    xEnd, yEnd = lastRightMid

    arrStart = ax.annotate(
        "",
        xy=(xStart, yStart),
        xytext=(xStart, yStart - arrowLen),
        arrowprops=dict(arrowstyle="->", color=color, lw=lineWidth),
        zorder=7,
    )
    arrEnd = ax.annotate(
        "",
        xy=(xEnd, yEnd - arrowLen),
        xytext=(xEnd, yEnd),
        arrowprops=dict(arrowstyle="->", color=color, lw=lineWidth),
        zorder=7,
    )

    # Use marker circles in point units so they stay circular under aspect changes.
    # Start marker: two hollow concentric circles at arrow tail.
    startTailCenter = (xStart, yStart - arrowLen)
    startOuter = ax.plot(
        startTailCenter[0],
        startTailCenter[1],
        marker="o",
        markersize=PHASE_MARKER_OUTER_SIZE,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=PHASE_MARKER_LINE_WIDTH,
        linestyle="None",
        zorder=8,
    )[0]
    startInner = ax.plot(
        startTailCenter[0],
        startTailCenter[1],
        marker="o",
        markersize=PHASE_MARKER_INNER_SIZE,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=PHASE_MARKER_LINE_WIDTH,
        linestyle="None",
        zorder=8,
    )[0]

    # End marker: arrow head points to concentric circles, inner one filled.
    endHeadCenter = (xEnd, yEnd - arrowLen)
    endOuter = ax.plot(
        endHeadCenter[0],
        endHeadCenter[1],
        marker="o",
        markersize=PHASE_MARKER_OUTER_SIZE,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=PHASE_MARKER_LINE_WIDTH,
        linestyle="None",
        zorder=8,
    )[0]
    endInner = ax.plot(
        endHeadCenter[0],
        endHeadCenter[1],
        marker="o",
        markersize=PHASE_MARKER_INNER_SIZE,
        markerfacecolor=color,
        markeredgecolor=color,
        markeredgewidth=PHASE_MARKER_LINE_WIDTH,
        linestyle="None",
        zorder=8,
    )[0]

    artists.extend([arrStart, arrEnd, startOuter, startInner, endOuter, endInner])
    return artists


def _drawPhase(
    ax,
    *,
    phaseIdx: int,
    coils: Sequence[_CoilConnection],
    nSlot: int,
    repeatSlots: int,
    color: str,
    lineAngleDeg: float,
) -> List:
    """Draw one phase and return all created artists (for show/hide toggle)."""
    artists: List = []
    _ = phaseIdx
    if not coils:
        return artists

    # Occupancy map per phase: first side in a slot goes to left edge, second to right edge.
    slotUsed = np.zeros(nSlot, dtype=int)
    lowerFocusPoints: List[Tuple[float, float]] = []
    lowerLeftMidpoints: List[Tuple[float, float]] = []
    lowerRightMidpoints: List[Tuple[float, float]] = []

    for coil in coils:
        xPos, xNeg = selectPairDisplayPositions(
            coil.startSlot,
            coil.endSlot,
            nSlot=nSlot,
            repeatSlots=repeatSlots,
        )

        # C1(+1) endpoint => up arrow
        occPos = int(slotUsed[coil.startSlot])
        xPosEdge = xPos + (-SLOT_SIDE_OFFSET if occPos == 0 else SLOT_SIDE_OFFSET)
        slotUsed[coil.startSlot] += 1

        # C1(-1) endpoint => down arrow
        occNeg = int(slotUsed[coil.endSlot])
        xNegEdge = xNeg + (-SLOT_SIDE_OFFSET if occNeg == 0 else SLOT_SIDE_OFFSET)
        slotUsed[coil.endSlot] += 1

        arrPos = ax.annotate(
            "",
            xy=(xPosEdge, 0.92),
            xytext=(xPosEdge, 0.12),
            arrowprops=dict(arrowstyle="->", color=color, lw=PHASE_ARROW_LINE_WIDTH),
            zorder=6,
        )
        arrNeg = ax.annotate(
            "",
            xy=(xNegEdge, 0.12),
            xytext=(xNegEdge, 0.92),
            arrowprops=dict(arrowstyle="->", color=color, lw=PHASE_ARROW_LINE_WIDTH),
            zorder=6,
        )
        artists.extend([arrPos, arrNeg])

        # Upper branch: use the two upper endpoints (y=1.0).
        topPointA = (xPosEdge, 1.0)
        topPointB = (xNegEdge, 1.0)
        (xUp, yUp), _ = computeUpperLowerFocalPoints(
            topPointA,
            topPointB,
            lineAngleDeg,
        )

        # Lower branch: use the two lower endpoints (y=0.0).
        bottomPointA = (xPosEdge, 0.0)
        bottomPointB = (xNegEdge, 0.0)
        _, (xDown, yDown) = computeUpperLowerFocalPoints(
            bottomPointA,
            bottomPointB,
            lineAngleDeg,
        )

        top1 = Line2D([topPointA[0], xUp], [topPointA[1], yUp], color=color, lw=PHASE_BRANCH_LINE_WIDTH, alpha=0.95, zorder=4)
        top2 = Line2D([topPointB[0], xUp], [topPointB[1], yUp], color=color, lw=PHASE_BRANCH_LINE_WIDTH, alpha=0.95, zorder=4)
        bot1 = Line2D([bottomPointA[0], xDown], [bottomPointA[1], yDown], color=color, lw=PHASE_BRANCH_LINE_WIDTH, alpha=0.95, zorder=4)
        bot2 = Line2D([bottomPointB[0], xDown], [bottomPointB[1], yDown], color=color, lw=PHASE_BRANCH_LINE_WIDTH, alpha=0.95, zorder=4)
        ax.add_line(top1)
        ax.add_line(top2)
        ax.add_line(bot1)
        ax.add_line(bot2)
        artists.extend([top1, top2, bot1, bot2])

        labelUp = ax.text(
            xUp,
            yUp + 0.06,
            str(coil.rowIdx + 1),
            ha="center",
            va="bottom",
            fontsize=9,
            color=color,
            zorder=7,
        )
        artists.append(labelUp)

        lowerFocusPoints.append((xDown, yDown))

        # Store left/right lower slanted edge midpoints in coil order.
        if bottomPointA[0] <= bottomPointB[0]:
            leftPoint, rightPoint = bottomPointA, bottomPointB
        else:
            leftPoint, rightPoint = bottomPointB, bottomPointA
        lowerLeftMidpoints.append(((leftPoint[0] + xDown) * 0.5, (leftPoint[1] + yDown) * 0.5))
        lowerRightMidpoints.append(((rightPoint[0] + xDown) * 0.5, (rightPoint[1] + yDown) * 0.5))

    artists.extend(
        _drawJoArrow(
            ax,
            lowerFocusPoints,
            color=color,
        )
    )
    if lowerLeftMidpoints and lowerRightMidpoints:
        artists.extend(
            _drawPhaseStartEndArrows(
                ax,
                firstLeftMid=lowerLeftMidpoints[0],
                lastRightMid=lowerRightMidpoints[-1],
                color=color,
            )
        )
    return artists


def createWindingDiagramFigure(
    C1,
    C2,
    *,
    lineAngleDeg: float = DEFAULT_LINE_ANGLE_DEG,
) -> Tuple[Figure, object, Dict[int, List]]:
    """
    Build winding diagram figure from C1/C2.
    Returns:
    - fig
    - ax
    - phase_artists: dict {phase_idx: [artists...]} for visibility control
    """
    C1v = np.asarray(C1, dtype=int)
    C2v = np.asarray(C2, dtype=int)
    nSlot = C1v.shape[0]
    nPhase = C2v.shape[1]
    repeatSlots = max(1, nSlot // 2)  # half period extension

    phaseCoils = _extractPhaseCoils(C1v, C2v)

    fig = Figure(figsize=(14, 4.8), dpi=100)
    ax = fig.add_subplot(1, 1, 1)

    _drawSlotFrame(ax, nSlot=nSlot, repeatSlots=repeatSlots, slotHeight=1.0)

    phaseArtists: Dict[int, List] = {}
    for phaseIdx in range(nPhase):
        color = PHASE_COLORS[phaseIdx % len(PHASE_COLORS)]
        artists = _drawPhase(
            ax,
            phaseIdx=phaseIdx,
            coils=phaseCoils[phaseIdx],
            nSlot=nSlot,
            repeatSlots=repeatSlots,
            color=color,
            lineAngleDeg=lineAngleDeg,
        )
        phaseArtists[phaseIdx] = artists
    ax.set_xlim(0.2, nSlot + repeatSlots + 0.8)
    ax.set_ylim(-1.4 - 0.25 * max(0, nPhase - 1), 2.1 + 0.25 * max(0, nPhase - 1))
    ax.set_aspect("auto")
    ax.axis("off")
    fig.tight_layout()
    return fig, ax, phaseArtists
