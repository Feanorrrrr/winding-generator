# This file validates diagram inputs and shows the diagram dialog.
# It connects the UI layer to the diagram drawing module.

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from DiagramDrawing import (
    DEFAULT_LINE_ANGLE_DEG,
    PHASE_COLORS,
    createRadialWindingDiagramFigure,
    createWindingDiagramFigure,
)

# All slanted segments use the same fixed geometric angle.
LINE_ANGLE_DEG = DEFAULT_LINE_ANGLE_DEG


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

    linearFig, _, linearPhaseArtists = createWindingDiagramFigure(
        c1Matrix,
        c2Matrix,
        lineAngleDeg=lineAngleDeg,
    )
    radialFig, _, radialPhaseArtists = createRadialWindingDiagramFigure(
        c1Matrix,
        c2Matrix,
    )

    # Use an independent top-level dialog so closing it never closes main window.
    dlg = QDialog(None)
    dlg.setWindowTitle(title)
    dlg.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
    dlg.setAttribute(Qt.WA_QuitOnClose, False)
    dlg.resize(1300, 620)

    root = QVBoxLayout(dlg)
    root.setContentsMargins(1, 1, 1, 1)
    root.setSpacing(0)

    titleBar = _CustomTitleBar(dlg)
    root.addWidget(titleBar)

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

    topLabel = QLabel(f"Winding Diagram from C1/C2 | Phases = {nPhase} | Angle = {lineAngleDeg:.1f}°")
    topLabel.setAlignment(Qt.AlignCenter)
    topLabel.setStyleSheet("font-weight: 600; font-size: 14px;")
    bodyLayout.addWidget(topLabel)

    if subtitle:
        subtitleLabel = QLabel(subtitle)
        subtitleLabel.setAlignment(Qt.AlignCenter)
        subtitleLabel.setStyleSheet("color: #555;")
        bodyLayout.addWidget(subtitleLabel)

    navigatorRow = QHBoxLayout()
    bodyLayout.addLayout(navigatorRow)
    navigatorRow.addWidget(QLabel("Navigator:"))
    btnLinear = QPushButton("Linear")
    btnRadial = QPushButton("Radial")
    for navBtn in (btnLinear, btnRadial):
        navBtn.setCheckable(True)
        navBtn.setMinimumWidth(90)
    btnLinear.setChecked(True)
    navigatorRow.addWidget(btnLinear)
    navigatorRow.addWidget(btnRadial)
    navigatorRow.addStretch(1)

    stackedPages = QStackedWidget()
    bodyLayout.addWidget(stackedPages, stretch=1)

    linearPage = QWidget()
    linearBody = QHBoxLayout(linearPage)

    canvas = FigureCanvas(linearFig)
    linearBody.addWidget(canvas, stretch=1)

    radialCanvas = FigureCanvas(radialFig)
    phaseButtonsByIndex: List[List[QPushButton]] = [[] for _ in range(nPhase)]

    def _setPhaseVisible(phaseIdx: int, checked: bool, sourceButton: Optional[QPushButton] = None):
        for artist in linearPhaseArtists.get(phaseIdx, []):
            artist.set_visible(checked)
        for artist in radialPhaseArtists.get(phaseIdx, []):
            artist.set_visible(checked)

        for btn in phaseButtonsByIndex[phaseIdx]:
            if btn is sourceButton:
                continue
            block = btn.blockSignals(True)
            btn.setChecked(checked)
            btn.blockSignals(block)

        canvas.draw_idle()
        radialCanvas.draw_idle()

    def _buildPhaseVisibilityPanel() -> QVBoxLayout:
        panel = QVBoxLayout()
        panel.addWidget(QLabel("Phase visibility"))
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
            btn.toggled.connect(
                lambda checked, p=phaseIndex, b=btn: _setPhaseVisible(p, checked, b)
            )
            phaseButtonsByIndex[phaseIndex].append(btn)
            panel.addWidget(btn)
        panel.addStretch(1)
        return panel

    linearBody.addLayout(_buildPhaseVisibilityPanel(), stretch=0)
    stackedPages.addWidget(linearPage)

    radialPage = QWidget()
    radialLayout = QHBoxLayout(radialPage)
    radialLayout.addWidget(radialCanvas, stretch=1)
    radialLayout.addLayout(_buildPhaseVisibilityPanel(), stretch=0)
    stackedPages.addWidget(radialPage)

    def _setLinearMode():
        btnLinear.setChecked(True)
        btnRadial.setChecked(False)
        stackedPages.setCurrentIndex(0)

    def _setRadialMode():
        btnLinear.setChecked(False)
        btnRadial.setChecked(True)
        stackedPages.setCurrentIndex(1)

    btnLinear.clicked.connect(_setLinearMode)
    btnRadial.clicked.connect(_setRadialMode)

    root.addWidget(body, stretch=1)
    dlg.exec()
