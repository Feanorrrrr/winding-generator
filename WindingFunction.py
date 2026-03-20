# This file computes and displays winding functions.
# It builds WF from C1 and C2 and renders phase plots.

from __future__ import annotations

from typing import Optional

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLabel,
    QScrollArea,
    QWidget,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas


def computeWindingFunction(C1, C2) -> np.ndarray:

    C1 = np.asarray(C1)
    C2 = np.asarray(C2)

    if C1.ndim != 2 or C2.ndim != 2:
        raise ValueError("C1 and C2 must be 2D matrices.")

    if C1.shape[1] != C2.shape[0]:
        raise ValueError(
            f"Shape mismatch: C1 is {C1.shape} (slot x coil), "
            f"C2 is {C2.shape} (coil x phase). Need C1.shape[1] == C2.shape[0]."
        )

    C3 = C1 @ C2

    cs = np.cumsum(C3, axis=0)
    wf = cs - np.mean(cs, axis=0, keepdims=True)
    return wf


def showWindingFunctionDialog(
    parent: Optional[QWidget],
    C1,
    C2,
    *,
    title: str = "Winding function (WF)",
    subtitle: Optional[str] = None,
) -> None:
    """
    Pop up a dialog with winding function stairs plots for all phases.

    - Each phase gets its own subplot row.
    - If nPhase is large, the plot area becomes tall and is placed in a scroll area.
    """
    windingFunction = computeWindingFunction(C1, C2)
    nSlot, nPhase = windingFunction.shape

    # ----- Qt dialog -----
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(900, 700)

    layout = QVBoxLayout(dlg)

    header = QLabel(f"WF from C1·C2 | Slots = {nSlot}, Phases = {nPhase}")
    header.setAlignment(Qt.AlignCenter)
    header.setStyleSheet("font-weight: 600; font-size: 14px;")
    layout.addWidget(header)

    if subtitle:
        sub = QLabel(subtitle)
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #555;")
        layout.addWidget(sub)

    # ----- Matplotlib figure -----
    perPhaseInch = 1.6
    figWidth = 9.0
    figHeight = max(3.0, perPhaseInch * nPhase)

    fig = Figure(figsize=(figWidth, figHeight), dpi=100)
    canvas = FigureCanvas(fig)

    axes = fig.subplots(nPhase, 1, sharex=True) if nPhase > 1 else [fig.add_subplot(1, 1, 1)]
    fig.subplots_adjust(hspace=0.35)

    slotIndex = np.arange(1, nSlot + 1)

    for phaseIndex in range(nPhase):
        ax = axes[phaseIndex]
        phaseValues = windingFunction[:, phaseIndex]

        ax.step(slotIndex, phaseValues, where="post")
        ax.grid(True, alpha=0.3)
        ax.set_ylabel(f"Phase {phaseIndex + 1}")

        if phaseIndex == 0:
            ax.set_title("Winding Function (stairs / step plot)")

    axes[-1].set_xlabel("Slot index")

    container = QWidget()
    containerLayout = QVBoxLayout(container)
    containerLayout.setContentsMargins(0, 0, 0, 0)
    containerLayout.addWidget(canvas)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(container)

    layout.addWidget(scroll, stretch=1)

    dlg.exec()
