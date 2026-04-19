# This file computes and displays winding functions.
# It builds WF from C1 and C2 and renders phase plots.

from __future__ import annotations

from typing import Optional

import numpy as np

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLabel,
    QScrollArea,
    QWidget,
    QHBoxLayout,
    QPushButton,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas


class _CustomTitleBar(QWidget):
    def __init__(self, parentWindow: QDialog):
        super().__init__(parentWindow)
        self._dragOffset: Optional[QPoint] = None
        self._parentWindow = parentWindow
        self._buildUi()

    def _buildUi(self):
        self.setFixedHeight(40)
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 6, 8, 6)
        row.setSpacing(6)

        self.titleLabel = QLabel(self._parentWindow.windowTitle())
        self.titleLabel.setStyleSheet("font-weight: 600;")
        row.addWidget(self.titleLabel)
        row.addStretch(1)

        self.btnAlwaysOnTop = QPushButton("📌")
        self.btnAlwaysOnTop.setCheckable(True)
        self.btnAlwaysOnTop.setToolTip("Always on top")
        self.btnAlwaysOnTop.setFixedSize(34, 26)
        row.addWidget(self.btnAlwaysOnTop)

        self.btnMinimize = QPushButton("—")
        self.btnMinimize.setToolTip("Minimize")
        self.btnMinimize.setFixedSize(34, 26)
        row.addWidget(self.btnMinimize)

        self.btnMaxRestore = QPushButton("□")
        self.btnMaxRestore.setToolTip("Maximize/Restore")
        self.btnMaxRestore.setFixedSize(34, 26)
        row.addWidget(self.btnMaxRestore)

        self.btnClose = QPushButton("✕")
        self.btnClose.setToolTip("Close")
        self.btnClose.setFixedSize(34, 26)
        self.btnClose.setStyleSheet("QPushButton:hover { background: #e81123; color: white; }")
        row.addWidget(self.btnClose)

    def setMaximizedState(self, isMaximized: bool):
        self.btnMaxRestore.setText("❐" if isMaximized else "□")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self._parentWindow.isMaximized():
            self._dragOffset = event.globalPosition().toPoint() - self._parentWindow.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragOffset is not None and event.buttons() & Qt.LeftButton:
            self._parentWindow.move(event.globalPosition().toPoint() - self._dragOffset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._dragOffset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self._parentWindow.isMaximized():
                self._parentWindow.showNormal()
            else:
                self._parentWindow.showMaximized()
            self.setMaximizedState(self._parentWindow.isMaximized())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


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
    # Use an independent top-level dialog so closing it never closes main window.
    dlg = QDialog(None)
    dlg.setWindowTitle(title)
    dlg.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
    dlg.setAttribute(Qt.WA_QuitOnClose, False)
    dlg.resize(900, 700)

    layout = QVBoxLayout(dlg)
    layout.setContentsMargins(1, 1, 1, 1)
    layout.setSpacing(0)

    titleBar = _CustomTitleBar(dlg)
    layout.addWidget(titleBar)

    body = QWidget()
    bodyLayout = QVBoxLayout(body)
    bodyLayout.setContentsMargins(10, 10, 10, 10)
    bodyLayout.setSpacing(6)

    def _toggleAlwaysOnTop(checked: bool):
        wasMaximized = dlg.isMaximized()
        windowGeometry = dlg.geometry()
        dlg.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        dlg.show()
        if wasMaximized:
            dlg.showMaximized()
        else:
            dlg.setGeometry(windowGeometry)
        titleBar.btnAlwaysOnTop.setChecked(checked)
        titleBar.setMaximizedState(dlg.isMaximized())

    def _toggleMaxRestore():
        if dlg.isMaximized():
            dlg.showNormal()
        else:
            dlg.showMaximized()
        titleBar.setMaximizedState(dlg.isMaximized())

    titleBar.btnAlwaysOnTop.toggled.connect(_toggleAlwaysOnTop)
    titleBar.btnMinimize.clicked.connect(dlg.showMinimized)
    titleBar.btnMaxRestore.clicked.connect(_toggleMaxRestore)
    titleBar.btnClose.clicked.connect(dlg.close)

    header = QLabel(f"WF from C1·C2 | Slots = {nSlot}, Phases = {nPhase}")
    header.setAlignment(Qt.AlignCenter)
    header.setStyleSheet("font-weight: 600; font-size: 14px;")
    bodyLayout.addWidget(header)

    if subtitle:
        sub = QLabel(subtitle)
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #555;")
        bodyLayout.addWidget(sub)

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

    bodyLayout.addWidget(scroll, stretch=1)
    layout.addWidget(body, stretch=1)

    dlg.exec()
