# This file builds the main desktop UI for winding generation.
# It validates user input and opens matrix and diagram views.

import sys
from typing import Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt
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
from Winding_Diagram import showWindingDiagramDialog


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


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Winding generator")
        self._buildUi()
        self._connectSignals()

    def _buildUi(self):
        root = QVBoxLayout(self)

        # ========== Top: Inputs ==========
        top = QVBoxLayout()

        # Slot number
        rowSlot = QHBoxLayout()
        rowSlot.addWidget(QLabel("Slot number"))
        self.slotInput = QLineEdit()
        self.slotInput.setPlaceholderText("slot number should be a multiple of phase number and greater than 0")
        rowSlot.addWidget(self.slotInput)

        # Phase number
        rowPhase = QHBoxLayout()
        rowPhase.addWidget(QLabel("Phase number"))
        self.phaseInput = QLineEdit()
        self.phaseInput.setPlaceholderText("phase number should be a integer factor of slot number and greater than 0")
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

        root.addLayout(top)
        root.addSpacing(6)
        root.addLayout(bottom)

        self.resize(780, 680)

    def _connectSignals(self):
        # Buttons
        self.btnWindingFunction.clicked.connect(self.onShowWindingFunction)
        self.btnWindingDiagram.clicked.connect(self.onShowWindingDiagram)
        self.btnGenerate.clicked.connect(self.onGenerateMatrices)

        # Auto-clear on any input change
        self.slotInput.textChanged.connect(self.clearOutputs)
        self.phaseInput.textChanged.connect(self.clearOutputs)
        self.typeCombo.currentIndexChanged.connect(self.clearOutputs)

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
            self._warn("Please enter valid integers for slot and phase.")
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
