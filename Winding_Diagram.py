# This file validates diagram inputs and shows the diagram dialog.
# It connects the UI layer to the diagram drawing module.

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from DiagramDrawing import DEFAULT_LINE_ANGLE_DEG, PHASE_COLORS, createWindingDiagramFigure

# All slanted segments use the same fixed geometric angle.
LINE_ANGLE_DEG = DEFAULT_LINE_ANGLE_DEG


def _validateInputs(C1: np.ndarray, C2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c1Matrix = np.asarray(C1, dtype=int)
    c2Matrix = np.asarray(C2, dtype=int)

    if c1Matrix.ndim != 2 or c2Matrix.ndim != 2:
        raise ValueError("C1 and C2 must both be 2D matrices.")
    if c1Matrix.shape[0] != c1Matrix.shape[1]:
        raise ValueError(f"C1 must be square, got shape {c1Matrix.shape}.")
    if c1Matrix.shape[1] != c2Matrix.shape[0]:
        raise ValueError(
            f"Shape mismatch: C1 is {c1Matrix.shape}, C2 is {c2Matrix.shape}; "
            "require C1.shape[1] == C2.shape[0]."
        )

    _, nCoil = c1Matrix.shape
    for coilIndex in range(nCoil):
        columnData = c1Matrix[:, coilIndex]
        posIndex = np.where(columnData == 1)[0]
        negIndex = np.where(columnData == -1)[0]
        if posIndex.size != 1 or negIndex.size != 1:
            raise ValueError(
                f"C1 column {coilIndex} must contain exactly one +1 and one -1."
            )
        badIndex = np.where((columnData != 0) & (columnData != 1) & (columnData != -1))[0]
        if badIndex.size > 0:
            raise ValueError(f"C1 column {coilIndex} contains invalid nonzero values.")

    nPhase = c2Matrix.shape[1]
    for coilIndex in range(nCoil):
        nonzeroIndex = np.where(c2Matrix[coilIndex, :] != 0)[0]
        if nonzeroIndex.size != 1:
            raise ValueError(
                f"C2 row {coilIndex} must contain exactly one nonzero phase entry."
            )
        phaseValue = int(c2Matrix[coilIndex, nonzeroIndex[0]])
        if phaseValue not in (-1, 1):
            raise ValueError(f"C2 row {coilIndex} nonzero value must be +/-1, got {phaseValue}.")

    if nPhase < 1:
        raise ValueError("C2 must have at least one phase column.")
    return c1Matrix, c2Matrix


def showWindingDiagramDialog(
    parent: Optional[QWidget],
    C1,
    C2,
    *,
    title: str = "Winding Diagram",
    subtitle: Optional[str] = None,
    lineAngleDeg: float = LINE_ANGLE_DEG,
) -> None:
    """
    Popup dialog for winding diagram with per-phase show/hide buttons.
    """
    c1Matrix, c2Matrix = _validateInputs(C1, C2)
    nPhase = c2Matrix.shape[1]

    fig, _, phaseArtists = createWindingDiagramFigure(
        c1Matrix,
        c2Matrix,
        lineAngleDeg=lineAngleDeg,
    )

    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(1300, 620)

    root = QVBoxLayout(dlg)
    topLabel = QLabel(f"Winding Diagram from C1/C2 | Phases = {nPhase} | Angle = {lineAngleDeg:.1f}°")
    topLabel.setAlignment(Qt.AlignCenter)
    topLabel.setStyleSheet("font-weight: 600; font-size: 14px;")
    root.addWidget(topLabel)

    if subtitle:
        subtitleLabel = QLabel(subtitle)
        subtitleLabel.setAlignment(Qt.AlignCenter)
        subtitleLabel.setStyleSheet("color: #555;")
        root.addWidget(subtitleLabel)

    body = QHBoxLayout()
    root.addLayout(body, stretch=1)

    canvas = FigureCanvas(fig)
    body.addWidget(canvas, stretch=1)

    side = QVBoxLayout()
    side.addWidget(QLabel("Phase visibility"))

    buttons: List[QPushButton] = []

    for phaseIndex in range(nPhase):
        btn = QPushButton(f"Phase {phaseIndex + 1}")
        btn.setCheckable(True)
        btn.setChecked(True)
        color = PHASE_COLORS[phaseIndex % len(PHASE_COLORS)]
        btn.setStyleSheet(
            "QPushButton {"
            f"border: 1px solid {color}; color: {color}; padding: 6px 10px;"
            "}"
            "QPushButton:checked {"
            f"background: {color}; color: white;"
            "}"
        )

        def _makeToggle(phaseIdx: int):
            def _toggle(checked: bool):
                for artist in phaseArtists.get(phaseIdx, []):
                    artist.set_visible(checked)
                canvas.draw_idle()

            return _toggle

        btn.toggled.connect(_makeToggle(phaseIndex))
        buttons.append(btn)
        side.addWidget(btn)

    side.addStretch(1)
    body.addLayout(side, stretch=0)

    dlg.exec()
