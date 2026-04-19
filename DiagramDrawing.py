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
    "radial_inner_radius": 1.8,
    "radial_outer_radius": 2.6,
    "radial_outer_arc_extra_deg": 0.0,
    "radial_slot_label_offset": 0.4,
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
RADIAL_INNER_RADIUS = float(_CFG["radial_inner_radius"])
RADIAL_OUTER_RADIUS = float(_CFG["radial_outer_radius"])
RADIAL_OUTER_ARC_EXTRA_DEG = float(_CFG["radial_outer_arc_extra_deg"])
RADIAL_SLOT_LABEL_OFFSET = float(_CFG["radial_slot_label_offset"])


def drawRadialSlot(
    centerPos: Tuple[float, float],
    innerRadius: float,
    outerRadius: float,
    centerAngleDeg: float,
    initialAngleDeg: float,
    outerArcExtraDeg: float = RADIAL_OUTER_ARC_EXTRA_DEG,
) -> Dict[str, Any]:
    """
    Build artists/geometric points for one radial slot shape.

    Parameters:
    - centerPos: (cx, cy)
    - innerRadius: small radius
    - outerRadius: big radius
    - centerAngleDeg: angle between two radial sides (degrees)
    - initialAngleDeg: first side angle from +x, CCW (degrees)
    - outerArcExtraDeg: extra degrees added to outer arc input angle

    Geometry:
    - Side 1: ray segment at initialAngleDeg, from innerRadius to outerRadius.
    - Side 2: ray segment at initialAngleDeg + centerAngleDeg.
    - Connect two inner endpoints with straight line.
    - Connect two outer endpoints with createDegreeArc using
      degree=(2*centerAngleDeg + outerArcExtraDeg).
    """
    outerArcDeg = 2.0 * float(centerAngleDeg) + float(outerArcExtraDeg)

    cx, cy = centerPos
    theta1 = np.deg2rad(float(initialAngleDeg))
    theta2 = np.deg2rad(float(initialAngleDeg) + float(centerAngleDeg))

    inner1 = (cx + innerRadius * np.cos(theta1), cy + innerRadius * np.sin(theta1))
    outer1 = (cx + outerRadius * np.cos(theta1), cy + outerRadius * np.sin(theta1))
    inner2 = (cx + innerRadius * np.cos(theta2), cy + innerRadius * np.sin(theta2))
    outer2 = (cx + outerRadius * np.cos(theta2), cy + outerRadius * np.sin(theta2))

    side1 = Line2D(
        [inner1[0], outer1[0]],
        [inner1[1], outer1[1]],
        color="#666666",
        lw=1.2,
        zorder=4,
    )
    side2 = Line2D(
        [inner2[0], outer2[0]],
        [inner2[1], outer2[1]],
        color="#666666",
        lw=1.2,
        zorder=4,
    )
    innerChord = Line2D(
        [inner1[0], inner2[0]],
        [inner1[1], inner2[1]],
        color="#666666",
        lw=1.2,
        zorder=4,
    )

    # Build both arc candidates and keep the one farther from center
    # at its middle sample point (outer side).
    arcDown = createDegreeArc(
        outer1,
        outer2,
        outerArcDeg,
        "solid",
        1.2,
        0,
        color="#666666",
        zorder=4,
        nPoints=120,
    )
    arcUp = createDegreeArc(
        outer1,
        outer2,
        outerArcDeg,
        "solid",
        1.2,
        1,
        color="#666666",
        zorder=4,
        nPoints=120,
    )

    midIdxDown = len(arcDown.get_xdata()) // 2
    midIdxUp = len(arcUp.get_xdata()) // 2
    distDown = float(
        np.hypot(
            arcDown.get_xdata()[midIdxDown] - cx,
            arcDown.get_ydata()[midIdxDown] - cy,
        )
    )
    distUp = float(
        np.hypot(
            arcUp.get_xdata()[midIdxUp] - cx,
            arcUp.get_ydata()[midIdxUp] - cy,
        )
    )
    outerArc = arcDown if distDown >= distUp else arcUp

    artists: List = [side1, side2, innerChord, outerArc]
    points: Dict[str, Tuple[float, float]] = {
        "inner_1": inner1,
        "outer_1": outer1,
        "inner_2": inner2,
        "outer_2": outer2,
    }
    return {"artists": artists, "points": points}

def createRadialSlotLayoutFigure(
    nSlot: int,
    *,
    centerPos: Tuple[float, float] = (0.0, 0.0),
    innerRadius: float = RADIAL_INNER_RADIUS,
    outerRadius: float = RADIAL_OUTER_RADIUS,
    slotLabelOffset: float = RADIAL_SLOT_LABEL_OFFSET,
) -> Tuple[Figure, object]:
    """
    Create radial slot layout figure.

    Rule:
    - There are nSlot slots and nSlot empty sectors.
    - Split 360 degrees into 2*nSlot equal parts.
    - Slot center-angle = 180 / nSlot.
    - Each slot uses same center/inner/outer radius and center-angle;
      only initial angle differs by 2*slotAngle for alternating empty sectors.
    - After all slots, draw two concentric circles at center;
      inner one is filled (start-head style).
    """
    if nSlot <= 0:
        raise ValueError("nSlot must be positive.")

    fig = Figure(figsize=(7.2, 7.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1)

    slotMidpoints = _drawRadialSlotsAndLabels(
        ax=ax,
        nSlot=nSlot,
        centerPos=centerPos,
        innerRadius=innerRadius,
        outerRadius=outerRadius,
        slotLabelOffset=slotLabelOffset,
        drawCenterMarkers=True,
    )

    cx, cy = centerPos
    pad = max(outerRadius * 0.35, slotLabelOffset + 0.2)
    limit = outerRadius + pad
    ax.set_xlim(cx - limit, cx + limit)
    ax.set_ylim(cy - limit, cy + limit)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    _ = slotMidpoints
    return fig, ax


def _drawRadialSlotsAndLabels(
    *,
    ax,
    nSlot: int,
    centerPos: Tuple[float, float],
    innerRadius: float,
    outerRadius: float,
    slotLabelOffset: float,
    drawCenterMarkers: bool,
) -> List[Tuple[float, float]]:
    """Draw radial slot geometry/labels and return slot center points."""
    slotAngleDeg = 180.0 / float(nSlot)   # equals 360 / (2*nSlot)
    stepAngleDeg = 2.0 * slotAngleDeg     # leave one empty sector between slots

    cx, cy = centerPos
    slotMidpoints: List[Tuple[float, float]] = []
    radialArtists: List = []
    slotCenterAnglesDeg: List[float] = []

    # Slot numbering convention:
    # - Slot 1 is closest to +Y direction (top of the plot).
    # - Slot indices increase clockwise.
    firstSlotInitialAngleDeg = 90.0 - 0.5 * slotAngleDeg
    for slotIdx in range(nSlot):
        initialAngleDeg = firstSlotInitialAngleDeg - slotIdx * stepAngleDeg
        slotObj = drawRadialSlot(
            centerPos=centerPos,
            innerRadius=innerRadius,
            outerRadius=outerRadius,
            centerAngleDeg=slotAngleDeg,
            initialAngleDeg=initialAngleDeg,
        )
        for artist in slotObj["artists"]:
            ax.add_line(artist)
            radialArtists.append(artist)

        # Slot midpoint: average radius, center angle of this slot sector.
        midRadius = 0.5 * (innerRadius + outerRadius)
        centerAngleDeg = initialAngleDeg + 0.5 * slotAngleDeg
        midAngleRad = np.deg2rad(centerAngleDeg)
        midX = cx + midRadius * np.cos(midAngleRad)
        midY = cy + midRadius * np.sin(midAngleRad)
        slotMidpoints.append((midX, midY))
        slotCenterAnglesDeg.append(centerAngleDeg)

    if drawCenterMarkers:
        # Mark every slot midpoint with the same concentric marker (black).
        for mx, my in slotMidpoints:
            ax.plot(
                mx,
                my,
                marker="o",
                markersize=PHASE_MARKER_OUTER_SIZE,
                markerfacecolor="none",
                markeredgecolor="#000000",
                markeredgewidth=PHASE_MARKER_LINE_WIDTH,
                linestyle="None",
                zorder=8,
            )
            ax.plot(
                mx,
                my,
                marker="o",
                markersize=PHASE_MARKER_INNER_SIZE,
                markerfacecolor="#000000",
                markeredgecolor="#000000",
                markeredgewidth=PHASE_MARKER_LINE_WIDTH,
                linestyle="None",
                zorder=9,
            )

    # Draw slot numbers outside each slot, following the same numbering
    # convention as linear view (1..nSlot).
    labelRadius = outerRadius + slotLabelOffset
    for slotIdx, centerAngleDeg in enumerate(slotCenterAnglesDeg):
        angleRad = np.deg2rad(centerAngleDeg)
        labelX = cx + labelRadius * np.cos(angleRad)
        labelY = cy + labelRadius * np.sin(angleRad)
        ax.text(
            labelX,
            labelY,
            str(slotIdx + 1),
            ha="center",
            va="center",
            fontsize=10,
            color="#333333",
            zorder=10,
        )
    _ = radialArtists
    return slotMidpoints


def _getSideUpFlags(sign: int) -> Tuple[bool, bool]:
    """
    Return (firstSideIsUp, secondSideIsUp) in display convention.
    Current convention has been flipped to match requested visualization.
    """
    currentForward = sign >= 0
    if currentForward:
        return False, True
    return True, False


def _drawRadialDirectionMarker(
    ax,
    *,
    centerPoint: Tuple[float, float],
    isUp: bool,
    color: str,
) -> List:
    """Draw radial slot-center marker: up='x in circle', down='dot in circle'."""
    artists: List = []
    xCoord, yCoord = centerPoint
    outer = ax.plot(
        xCoord,
        yCoord,
        marker="o",
        markersize=PHASE_MARKER_OUTER_SIZE,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=PHASE_MARKER_LINE_WIDTH,
        linestyle="None",
        zorder=8,
    )[0]
    artists.append(outer)

    if isUp:
        inner = ax.plot(
            xCoord,
            yCoord,
            marker="x",
            markersize=PHASE_MARKER_INNER_SIZE,
            markeredgecolor=color,
            markeredgewidth=PHASE_MARKER_LINE_WIDTH,
            linestyle="None",
            zorder=9,
        )[0]
    else:
        inner = ax.plot(
            xCoord,
            yCoord,
            marker="o",
            markersize=PHASE_MARKER_INNER_SIZE,
            markerfacecolor=color,
            markeredgecolor=color,
            markeredgewidth=PHASE_MARKER_LINE_WIDTH,
            linestyle="None",
            zorder=9,
        )[0]
    artists.append(inner)
    return artists


def _createOuterSemicircle(
    *,
    startPoint: Tuple[float, float],
    endPoint: Tuple[float, float],
    centerPos: Tuple[float, float],
    color: str,
) -> Line2D:
    """Create near-semicircle arc and keep the outer (farther from center) one."""
    # Geometry.createDegreeArc requires 0 < degree < 180.
    # Use a value very close to 180 to visually match a semicircle.
    nearSemicircleDeg = 179.0
    arcDown = createDegreeArc(
        startPoint,
        endPoint,
        nearSemicircleDeg,
        "solid",
        PHASE_BRANCH_LINE_WIDTH,
        0,
        color=color,
        zorder=5,
        nPoints=JOA_N_POINTS,
    )
    arcUp = createDegreeArc(
        startPoint,
        endPoint,
        nearSemicircleDeg,
        "solid",
        PHASE_BRANCH_LINE_WIDTH,
        1,
        color=color,
        zorder=5,
        nPoints=JOA_N_POINTS,
    )

    cx, cy = centerPos
    downMid = len(arcDown.get_xdata()) // 2
    upMid = len(arcUp.get_xdata()) // 2
    distDown = float(np.hypot(arcDown.get_xdata()[downMid] - cx, arcDown.get_ydata()[downMid] - cy))
    distUp = float(np.hypot(arcUp.get_xdata()[upMid] - cx, arcUp.get_ydata()[upMid] - cy))
    return arcDown if distDown >= distUp else arcUp


def _drawRadialPhase(
    ax,
    *,
    coils: Sequence[_CoilConnection],
    slotCenters: Sequence[Tuple[float, float]],
    centerPos: Tuple[float, float],
    color: str,
) -> List:
    """Draw one phase on radial layout and return artists."""
    artists: List = []
    for coil in coils:
        firstSideIsUp, secondSideIsUp = _getSideUpFlags(coil.sign)
        firstCenter = slotCenters[coil.startSlot]
        secondCenter = slotCenters[coil.endSlot]

        artists.extend(
            _drawRadialDirectionMarker(
                ax,
                centerPoint=firstCenter,
                isUp=firstSideIsUp,
                color=color,
            )
        )
        artists.extend(
            _drawRadialDirectionMarker(
                ax,
                centerPoint=secondCenter,
                isUp=secondSideIsUp,
                color=color,
            )
        )

        # Current direction along the coil connection follows C2 sign.
        if coil.sign >= 0:
            arcStart, arcEnd = firstCenter, secondCenter
        else:
            arcStart, arcEnd = secondCenter, firstCenter

        arc = _createOuterSemicircle(
            startPoint=arcStart,
            endPoint=arcEnd,
            centerPos=centerPos,
            color=color,
        )
        ax.add_line(arc)
        artists.append(arc)

        xData = arc.get_xdata()
        yData = arc.get_ydata()
        midIdx = len(xData) // 2
        arr = ax.annotate(
            "",
            xy=(xData[min(len(xData) - 1, midIdx + 1)], yData[min(len(yData) - 1, midIdx + 1)]),
            xytext=(xData[max(0, midIdx - 1)], yData[max(0, midIdx - 1)]),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=max(1.0, PHASE_BRANCH_LINE_WIDTH),
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=6,
        )
        artists.append(arr)
    return artists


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
    edgeConnections: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    *,
    color: str,
    arcDeg: float = JOA_ARC_DEG,
    lineStyle: str = JOA_LINE_STYLE,
    lineWidth: float = JOA_LINE_WIDTH,
    upOrDown: int = JOA_UP_OR_DOWN,
) -> List:
    """Draw jumping-order arcs from previous 2nd side to next 1st side."""
    artists: List = []
    if len(edgeConnections) == 0:
        return artists

    for startPoint, endPoint in edgeConnections:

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
    # Start marker: filled inner circle (start).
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
        markerfacecolor=color,
        markeredgecolor=color,
        markeredgewidth=PHASE_MARKER_LINE_WIDTH,
        linestyle="None",
        zorder=8,
    )[0]

    # End marker: hollow inner circle (end).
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
        markerfacecolor="none",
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
    slotUsed: np.ndarray,
    color: str,
    lineAngleDeg: float,
) -> List:
    """Draw one phase and return all created artists (for show/hide toggle)."""
    artists: List = []
    _ = phaseIdx
    if not coils:
        return artists

    # Global occupancy map across all phases:
    # first side in a slot -> left edge, second side -> right edge.
    firstSideLowerPoints: List[Tuple[float, float]] = []
    secondSideLowerPoints: List[Tuple[float, float]] = []
    lowerLeftMidpoints: List[Tuple[float, float]] = []
    lowerRightMidpoints: List[Tuple[float, float]] = []

    for coil in coils:
        xPos, xNeg = selectPairDisplayPositions(
            coil.startSlot,
            coil.endSlot,
            nSlot=nSlot,
            repeatSlots=repeatSlots,
        )

        firstSideIsUp, secondSideIsUp = _getSideUpFlags(coil.sign)

        # First side in C1 (value +1) slot edge placement.
        occPos = int(slotUsed[coil.startSlot])
        xPosEdge = xPos + (-SLOT_SIDE_OFFSET if occPos == 0 else SLOT_SIDE_OFFSET)
        slotUsed[coil.startSlot] += 1

        # Second side in C1 (value -1) slot edge placement.
        occNeg = int(slotUsed[coil.endSlot])
        xNegEdge = xNeg + (-SLOT_SIDE_OFFSET if occNeg == 0 else SLOT_SIDE_OFFSET)
        slotUsed[coil.endSlot] += 1

        if firstSideIsUp:
            posHead, posTail = (xPosEdge, 0.92), (xPosEdge, 0.12)
        else:
            posHead, posTail = (xPosEdge, 0.12), (xPosEdge, 0.92)

        if secondSideIsUp:
            negHead, negTail = (xNegEdge, 0.92), (xNegEdge, 0.12)
        else:
            negHead, negTail = (xNegEdge, 0.12), (xNegEdge, 0.92)

        arrPos = ax.annotate(
            "",
            xy=posHead,
            xytext=posTail,
            arrowprops=dict(arrowstyle="->", color=color, lw=PHASE_ARROW_LINE_WIDTH),
            zorder=6,
        )
        arrNeg = ax.annotate(
            "",
            xy=negHead,
            xytext=negTail,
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

        firstSideLowerPoints.append(bottomPointA)
        secondSideLowerPoints.append(bottomPointB)

        # Store left/right lower slanted edge midpoints in coil order.
        if bottomPointA[0] <= bottomPointB[0]:
            leftPoint, rightPoint = bottomPointA, bottomPointB
        else:
            leftPoint, rightPoint = bottomPointB, bottomPointA
        lowerLeftMidpoints.append(((leftPoint[0] + xDown) * 0.5, (leftPoint[1] + yDown) * 0.5))
        lowerRightMidpoints.append(((rightPoint[0] + xDown) * 0.5, (rightPoint[1] + yDown) * 0.5))

    joEdgeConnections = [
        (secondSideLowerPoints[idx], firstSideLowerPoints[idx + 1])
        for idx in range(len(firstSideLowerPoints) - 1)
    ]
    artists.extend(_drawJoArrow(ax, joEdgeConnections, color=color))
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

    # Share slot occupancy across all phases so different phases do not overlap
    # on the same slot side.
    slotUsed = np.zeros(nSlot, dtype=int)
    phaseArtists: Dict[int, List] = {}
    for phaseIdx in range(nPhase):
        color = PHASE_COLORS[phaseIdx % len(PHASE_COLORS)]
        artists = _drawPhase(
            ax,
            phaseIdx=phaseIdx,
            coils=phaseCoils[phaseIdx],
            nSlot=nSlot,
            repeatSlots=repeatSlots,
            slotUsed=slotUsed,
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


def createRadialWindingDiagramFigure(
    C1,
    C2,
    *,
    centerPos: Tuple[float, float] = (0.0, 0.0),
    innerRadius: float = RADIAL_INNER_RADIUS,
    outerRadius: float = RADIAL_OUTER_RADIUS,
    slotLabelOffset: float = RADIAL_SLOT_LABEL_OFFSET,
) -> Tuple[Figure, object, Dict[int, List]]:
    """
    Build radial winding diagram from C1/C2.
    Returns:
    - fig
    - ax
    - phase_artists: dict {phase_idx: [artists...]} for visibility control
    """
    C1v = np.asarray(C1, dtype=int)
    C2v = np.asarray(C2, dtype=int)
    nSlot = C1v.shape[0]
    nPhase = C2v.shape[1]
    phaseCoils = _extractPhaseCoils(C1v, C2v)

    fig = Figure(figsize=(7.8, 7.8), dpi=100)
    ax = fig.add_subplot(1, 1, 1)

    slotCenters = _drawRadialSlotsAndLabels(
        ax=ax,
        nSlot=nSlot,
        centerPos=centerPos,
        innerRadius=innerRadius,
        outerRadius=outerRadius,
        slotLabelOffset=slotLabelOffset,
        drawCenterMarkers=False,
    )

    phaseArtists: Dict[int, List] = {}
    for phaseIdx in range(nPhase):
        color = PHASE_COLORS[phaseIdx % len(PHASE_COLORS)]
        artists = _drawRadialPhase(
            ax,
            coils=phaseCoils[phaseIdx],
            slotCenters=slotCenters,
            centerPos=centerPos,
            color=color,
        )
        phaseArtists[phaseIdx] = artists

    cx, cy = centerPos
    pad = max(outerRadius * 0.55, slotLabelOffset + 0.35)
    limit = outerRadius + pad
    ax.set_xlim(cx - limit, cx + limit)
    ax.set_ylim(cy - limit, cy + limit)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig, ax, phaseArtists
