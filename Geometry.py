# This file contains reusable geometry helpers for diagram drawing.
# It computes focal points, periodic positions, and arc line artists.

from __future__ import annotations
from math import atan2, cos, pi, radians, sin, tan
from typing import List, Sequence, Tuple
import numpy as np
from matplotlib.lines import Line2D


def periodicCandidates(slotZeroBased: int, nSlot: int) -> List[float]:
    """Return periodic x candidates for one slot index."""
    baseValue = float(slotZeroBased + 1)  # use 1-based x-position for labels
    return [baseValue + idx * nSlot for idx in range(-1, 4)]

def unwrapSlots(slotSeq: Sequence[int], nSlot: int) -> List[float]:
    """Unwrap periodic slot indices to a continuous x-sequence."""
    if not slotSeq:
        return []

    outValues: List[float] = []
    candidates0 = periodicCandidates(slotSeq[0], nSlot)
    x0 = min(candidates0, key=lambda value: abs(value - (slotSeq[0] + 1.0)))
    outValues.append(x0)

    for slotIndex in slotSeq[1:]:
        prevValue = outValues[-1]
        candidates = periodicCandidates(slotIndex, nSlot)
        xValue = min(candidates, key=lambda value: abs(value - prevValue))
        outValues.append(xValue)
    return outValues


def fitToDisplayWindow(xs: Sequence[float], nSlot: int, repeatSlots: int) -> List[float]:
    """Shift unwrapped x values to the visible range [1, n_slot + repeat_slots]."""
    if not xs:
        return []
    lowerBound = 1.0
    upperBound = float(nSlot + repeatSlots)
    meanValue = float(np.mean(xs))
    shiftValue = round((lowerBound + upperBound) * 0.5 - meanValue)  # integer-ish shift first
    shiftedValues = [value + shiftValue for value in xs]

    outValues: List[float] = []
    for xValue in shiftedValues:
        while xValue < lowerBound:
            xValue += nSlot
        while xValue > upperBound:
            xValue -= nSlot
        outValues.append(xValue)
    return outValues


def lineIntersection(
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
    xValue = (y2 - y1 + m1 * x1 - m2 * x2) / (m1 - m2)
    yValue = y1 + m1 * (xValue - x1)
    return xValue, yValue


def computeUpperLowerFocalPoints(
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
    slopeValue = tan(radians(angle_deg))

    if x1 <= x2:
        xLeft, yLeft = x1, y1
        xRight, yRight = x2, y2
    else:
        xLeft, yLeft = x2, y2
        xRight, yRight = x1, y1

    upper = lineIntersection(
        xLeft, yLeft, +slopeValue,
        xRight, yRight, -slopeValue,
    )
    lower = lineIntersection(
        xLeft, yLeft, -slopeValue,
        xRight, yRight, +slopeValue,
    )
    return upper, lower


def selectPairDisplayPositions(
    slotA: int,
    slotB: int,
    *,
    nSlot: int,
    repeatSlots: int,
) -> Tuple[float, float]:
    """Pick periodic x positions for one coil in visible half-period window."""
    lo = 1.0
    hi = float(nSlot + repeatSlots)
    a_base = float(slotA + 1)
    b_base = float(slotB + 1)

    # User-specified rule:
    # If the first side (slot_a) is already in the second half-cycle,
    # render the second side (slot_b) in the appended half-period section.
    half_cycle = repeatSlots
    if a_base > half_cycle:
        b_shifted = b_base + nSlot if b_base <= half_cycle else b_base
        if lo <= a_base <= hi and lo <= b_shifted <= hi:
            return a_base, b_shifted

    candidates_a = periodicCandidates(slotA, nSlot)
    candidates_b = periodicCandidates(slotB, nSlot)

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
        best_a += nSlot
        best_b += nSlot
    while best_a > hi and best_b > hi:
        best_a -= nSlot
        best_b -= nSlot
    return best_a, best_b


def _normalizeAngle(rad: float) -> float:
    """Normalize angle to [0, 2*pi)."""
    return rad % (2.0 * pi)


def _styleToLinestyle(lineStyle: str) -> str:
    """
    Map line style labels to matplotlib linestyle.
    Supported:
    - solid
    - dashed
    - dashdot
    - dotted
    """
    styleMap = {
        "solid": "-",
        "-": "-",
        "dashed": "--",
        "--": "--",
        "dashdot": "-.",
        "-.": "-.",
        "dotted": ":",
        ":": ":",
    }
    styleKey = lineStyle.strip().lower()
    if lineStyle in styleMap:
        return styleMap[lineStyle]
    if styleKey in styleMap:
        return styleMap[styleKey]
    raise ValueError(
        "Unsupported line style. Use one of: solid, dashed, dashdot, dotted."
    )


def _rotateAboutOrigin(x: float, y: float, angleRad: float) -> Tuple[float, float]:
    """Rotate point (x, y) about origin by angleRad."""
    cosValue = cos(angleRad)
    sinValue = sin(angleRad)
    return x * cosValue - y * sinValue, x * sinValue + y * cosValue


def createDegreeArc(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    a: float,
    lineStyle: str,
    lineWidth: float,
    upOrDown: int,
    *,
    color: str = "#000000",
    zorder: int = 4,
    nPoints: int = 160,
) -> Line2D:
    """
    Create an arc line connecting p1 and p2 with specified degree a.

    Algorithm:
    - Use angle (90 - a/2) to compute upper/lower focal points.
    - If upOrDown == 1, choose lower focal point as center.
      If upOrDown == 0, choose upper focal point as center.
    - Use center->p1 distance as radius.
    - Only keep the shorter arc segment between p1 and p2.

    Returns a matplotlib Line2D artist. Caller can add it via ax.add_line(...).
    """
    if not (0.0 < float(a) < 180.0):
        raise ValueError("a must satisfy 0 < a < 180 (degrees).")
    if upOrDown not in (0, 1):
        raise ValueError("upOrDown must be 0 (down) or 1 (up).")
    if lineWidth <= 0:
        raise ValueError("lineWidth must be positive.")
    if nPoints < 2:
        raise ValueError("nPoints must be >= 2.")

    x1, y1 = p1
    x2, y2 = p2
    deltaX = x2 - x1
    deltaY = y2 - y1
    chordLen = float(np.hypot(deltaX, deltaY))
    if chordLen <= 1e-12:
        raise ValueError("Invalid geometry: p1 and p2 are too close.")

    # Build local frame where p1->p2 is horizontal.
    thetaValue = atan2(deltaY, deltaX)
    p1Local = (0.0, 0.0)
    p2Local = (chordLen, 0.0)

    focusAngle = 90.0 - float(a) / 2.0
    upperLocal, lowerLocal = computeUpperLowerFocalPoints(p1Local, p2Local, focusAngle)
    centerXLocal, centerYLocal = lowerLocal if upOrDown == 1 else upperLocal

    radiusValue = float(np.hypot(p1Local[0] - centerXLocal, p1Local[1] - centerYLocal))
    if radiusValue <= 1e-12:
        raise ValueError("Invalid geometry: arc radius is too small.")

    # In local frame p2 must be on the same circle by construction.
    radius2Value = float(np.hypot(p2Local[0] - centerXLocal, p2Local[1] - centerYLocal))
    if abs(radius2Value - radiusValue) > 1e-9 * max(1.0, radiusValue):
        raise ValueError("Invalid geometry after local transform.")

    theta1 = _normalizeAngle(atan2(p1Local[1] - centerYLocal, p1Local[0] - centerXLocal))
    theta2 = _normalizeAngle(atan2(p2Local[1] - centerYLocal, p2Local[0] - centerXLocal))

    # Choose shorter path from theta1 to theta2.
    deltaCcw = (theta2 - theta1) % (2.0 * pi)
    deltaCw = (theta1 - theta2) % (2.0 * pi)
    if deltaCcw <= deltaCw:
        angles = theta1 + np.linspace(0.0, deltaCcw, int(nPoints))
    else:
        angles = theta1 - np.linspace(0.0, deltaCw, int(nPoints))

    xLocalValues = centerXLocal + radiusValue * np.cos(angles)
    yLocalValues = centerYLocal + radiusValue * np.sin(angles)

    # Transform local arc points back to global coordinates.
    xValues = np.empty_like(xLocalValues)
    yValues = np.empty_like(yLocalValues)
    for idx in range(xLocalValues.shape[0]):
        xRotated, yRotated = _rotateAboutOrigin(
            float(xLocalValues[idx]),
            float(yLocalValues[idx]),
            thetaValue,
        )
        xValues[idx] = xRotated + x1
        yValues[idx] = yRotated + y1

    linestyle = _styleToLinestyle(lineStyle)
    return Line2D(xValues, yValues, color=color, lw=float(lineWidth), linestyle=linestyle, zorder=zorder)
