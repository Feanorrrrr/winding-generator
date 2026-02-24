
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

def compute_winding_function(C1, C2) -> np.ndarray:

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


def show_winding_function_dialog(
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
    - If n_phase is large, the plot area becomes tall and is placed in a scroll area.
    """
    WF = compute_winding_function(C1, C2)
    n_slot, n_phase = WF.shape

    # ----- Qt dialog -----
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(900, 700)

    layout = QVBoxLayout(dlg)

    header = QLabel(f"WF from C1·C2 | Slots = {n_slot}, Phases = {n_phase}")
    header.setAlignment(Qt.AlignCenter)
    header.setStyleSheet("font-weight: 600; font-size: 14px;")
    layout.addWidget(header)

    if subtitle:
        sub = QLabel(subtitle)
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #555;")
        layout.addWidget(sub)

    # ----- Matplotlib figure -----
    per_phase_inch = 1.6
    fig_w = 9.0
    fig_h = max(3.0, per_phase_inch * n_phase)

    fig = Figure(figsize=(fig_w, fig_h), dpi=100)
    canvas = FigureCanvas(fig)

    axes = fig.subplots(n_phase, 1, sharex=True) if n_phase > 1 else [fig.add_subplot(1, 1, 1)]
    fig.subplots_adjust(hspace=0.35)

    x = np.arange(1, n_slot + 1)

    for k in range(n_phase):
        ax = axes[k]
        y = WF[:, k]

        ax.step(x, y, where="post")
        ax.grid(True, alpha=0.3)
        ax.set_ylabel(f"Phase {k + 1}")

        if k == 0:
            ax.set_title("Winding Function (stairs / step plot)")

    axes[-1].set_xlabel("Slot index")

    container = QWidget()
    container_layout = QVBoxLayout(container)
    container_layout.setContentsMargins(0, 0, 0, 0)
    container_layout.addWidget(canvas)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(container)

    layout.addWidget(scroll, stretch=1)

    dlg.exec()
