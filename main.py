# This file builds the main desktop UI for winding generation.
# It validates user input and opens matrix and diagram views.

import sys
from typing import Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QLineEdit,
    QComboBox,
    QPushButton,
    QPlainTextEdit,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
)

from C1 import generate_C1
from C2 import generate_C2
from WindingFunction import showWindingFunctionDialog
from WindingDiagram import showWindingDiagramDialog


def _format_matrix(mat: np.ndarray, maxRows: int = 200, maxCols: int = 50) -> str:
    """Pretty-print matrix into a readable text block."""
    mat = np.asarray(mat)
    r, c = mat.shape

    rowLimit = min(r, maxRows)
    colLimit = min(c, maxCols)

    view = mat[:rowLimit, :colLimit]

    txt = np.array2string(
        view,
        max_line_width=200,
        threshold=10_000,
        separator=" ",
    )

    suffixParts = []
    if r > rowLimit:
        suffixParts.append(f"... (+{r-rowLimit} more rows)")
    if c > colLimit:
        suffixParts.append(f"... (+{c-colLimit} more cols)")
    if suffixParts:
        txt += "\n" + " ".join(suffixParts)

    return txt


class _CustomTitleBar(QWidget):
    def __init__(self, parentWindow: "MainWindow"):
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
            self._parentWindow.onToggleMaxRestore()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Winding generator")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self._buildUi()
        self._connectSignals()

    def _buildUi(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(1, 1, 1, 1)
        root.setSpacing(0)

        self.titleBar = _CustomTitleBar(self)
        root.addWidget(self.titleBar)

        body = QWidget()
        bodyLayout = QVBoxLayout(body)
        bodyLayout.setContentsMargins(10, 10, 10, 10)
        bodyLayout.setSpacing(6)

        # ========== Top: Inputs ==========
        top = QVBoxLayout()

        # Slot number
        rowSlot = QHBoxLayout()
        rowSlot.addWidget(QLabel("Slot number"))
        self.slotInput = QLineEdit()
        self.slotInput.setPlaceholderText("slot number must be a positive integer")
        self.slotInput.setValidator(QIntValidator(1, 10**9, self))
        rowSlot.addWidget(self.slotInput)

        # Phase number
        rowPhase = QHBoxLayout()
        rowPhase.addWidget(QLabel("Phase number"))
        self.phaseInput = QLineEdit()
        self.phaseInput.setPlaceholderText("phase number must be a positive integer")
        self.phaseInput.setValidator(QIntValidator(1, 10**9, self))
        rowPhase.addWidget(self.phaseInput)

        # Winding type
        rowType = QHBoxLayout()
        rowType.addWidget(QLabel("Winding type"))
        self.typeCombo = QComboBox()

        # UI label -> internal key
        self.typeItems = [
            ("Fractional-slot concentrated", "fractional_slot_concentrated"),
            ("Full-pitch distributed", "full_pitch_distributed"),
            ("Short-pitch distributed", "short_pitch_distributed"),
            ("Concentric", "concentric"),
            ("Hairpin (Coming soon)", "hairpin"),
        ]
        for label, key in self.typeItems:
            self.typeCombo.addItem(label, userData=key)
        rowType.addWidget(self.typeCombo)

        # Buttons
        rowButton = QHBoxLayout()
        self.btnWindingFunction = QPushButton("Winding function")
        self.btnWindingDiagram = QPushButton("Winding Diagram")
        self.btnGenerate = QPushButton("Generate C1 & C2")
        rowButton.addWidget(self.btnWindingFunction)
        rowButton.addWidget(self.btnWindingDiagram)
        rowButton.addWidget(self.btnGenerate)
        top.addLayout(rowSlot)
        top.addLayout(rowPhase)
        top.addLayout(rowType)
        top.addLayout(rowButton)

        # ========== Bottom: Outputs ==========
        bottom = QVBoxLayout()

        bottom.addWidget(QLabel("C1"))
        self.c1Output = QPlainTextEdit()
        self.c1Output.setReadOnly(True)
        bottom.addWidget(self.c1Output)

        bottom.addWidget(QLabel("C2"))
        self.c2Output = QPlainTextEdit()
        self.c2Output.setReadOnly(True)
        bottom.addWidget(self.c2Output)

        bodyLayout.addLayout(top)
        bodyLayout.addSpacing(6)
        bodyLayout.addLayout(bottom)
        root.addWidget(body, stretch=1)

        self.resize(780, 680)

    def _connectSignals(self):
        # Buttons
        self.btnWindingFunction.clicked.connect(self.onShowWindingFunction)
        self.btnWindingDiagram.clicked.connect(self.onShowWindingDiagram)
        self.btnGenerate.clicked.connect(self.onGenerateMatrices)
        self.titleBar.btnAlwaysOnTop.toggled.connect(self.onToggleAlwaysOnTop)
        self.titleBar.btnMinimize.clicked.connect(self.showMinimized)
        self.titleBar.btnMaxRestore.clicked.connect(self.onToggleMaxRestore)
        self.titleBar.btnClose.clicked.connect(self.close)

        # Auto-clear on any input change
        self.slotInput.textChanged.connect(self.clearOutputs)
        self.phaseInput.textChanged.connect(self.clearOutputs)
        self.typeCombo.currentIndexChanged.connect(self.clearOutputs)

    def onToggleAlwaysOnTop(self, checked: bool):
        # Applying this flag requires re-showing the window.
        wasMaximized = self.isMaximized()
        windowGeometry = self.geometry()

        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        self.show()

        if wasMaximized:
            self.showMaximized()
        else:
            self.setGeometry(windowGeometry)
        self.titleBar.btnAlwaysOnTop.setChecked(checked)
        self.titleBar.setMaximizedState(self.isMaximized())

    def onToggleMaxRestore(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self.titleBar.setMaximizedState(self.isMaximized())

    def clearOutputs(self):
        self.c1Output.clear()
        self.c2Output.clear()

    def _warn(self, msg: str, title: str = "Invalid Input"):
        QMessageBox.warning(self, title, msg)

    def _getInputs(self) -> Optional[Tuple[int, int, str, str]]:
        slotText = self.slotInput.text().strip()
        phaseText = self.phaseInput.text().strip()

        try:
            nSlot = int(slotText)
            nPhase = int(phaseText)
        except ValueError:
            self._warn("Please enter positive integers for slot and phase.")
            return None

        if nSlot <= 0 or nPhase <= 0:
            self._warn("slot and phase must be positive integers.")
            return None

        typeLabel = self.typeCombo.currentText()
        typeKey = self.typeCombo.currentData()
        return nSlot, nPhase, typeLabel, typeKey

    def _computeC1C2(self, nSlot: int, nPhase: int, typeKey: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calls modular functions and returns (C1, C2).
        Raises exceptions upward for UI handler to display.
        """
        C1 = generate_C1(typeKey, nSlot, nPhase)
        C2 = generate_C2(typeKey, nSlot, nPhase)
        return np.asarray(C1), np.asarray(C2)

    def onGenerateMatrices(self):
        args = self._getInputs()
        if args is None:
            return
        nSlot, nPhase, typeLabel, typeKey = args

        try:
            C1, C2 = self._computeC1C2(nSlot, nPhase, typeKey)
        except NotImplementedError as e:
            self._warn(str(e), title="Not Implemented")
            return
        except Exception as e:
            self._warn(str(e), title="Error")
            return

        # Display in output boxes
        self.c1Output.setPlainText(_format_matrix(C1))
        self.c2Output.setPlainText(_format_matrix(C2))

    def onShowWindingFunction(self):
        args = self._getInputs()
        if args is None:
            return
        nSlot, nPhase, typeLabel, typeKey = args

        try:
            C1, C2 = self._computeC1C2(nSlot, nPhase, typeKey)
        except NotImplementedError as e:
            self._warn(str(e), title="Not Implemented")
            return
        except Exception as e:
            self._warn(str(e), title="Error")
            return

        subtitle = f"Slots={nSlot}, Phases={nPhase}, Type={typeLabel}"
        showWindingFunctionDialog(self, C1, C2, subtitle=subtitle)

    def onShowWindingDiagram(self):
        args = self._getInputs()
        if args is None:
            return
        nSlot, nPhase, typeLabel, typeKey = args

        try:
            C1, C2 = self._computeC1C2(nSlot, nPhase, typeKey)
        except NotImplementedError as e:
            self._warn(str(e), title="Not Implemented")
            return
        except Exception as e:
            self._warn(str(e), title="Error")
            return

        subtitle = f"Slots={nSlot}, Phases={nPhase}, Type={typeLabel}"
        showWindingDiagramDialog(self, C1, C2, subtitle=subtitle)


def runApp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    mainWindow = MainWindow()
    mainWindow.show()

    app.exec()


if __name__ == "__main__":
    runApp()
