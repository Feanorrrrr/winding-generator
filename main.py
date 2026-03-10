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
from WindingFunction import show_winding_function_dialog
from Winding_Diagram import show_winding_diagram_dialog


def _format_matrix(mat: np.ndarray, max_rows: int = 200, max_cols: int = 50) -> str:
    """Pretty-print matrix into a readable text block."""
    mat = np.asarray(mat)
    r, c = mat.shape

    rr = min(r, max_rows)
    cc = min(c, max_cols)

    view = mat[:rr, :cc]

    txt = np.array2string(
        view,
        max_line_width=200,
        threshold=10_000,
        separator=" ",
    )

    suffix = []
    if r > rr:
        suffix.append(f"... (+{r-rr} more rows)")
    if c > cc:
        suffix.append(f"... (+{c-cc} more cols)")
    if suffix:
        txt += "\n" + " ".join(suffix)

    return txt

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Winding generator")
        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        root = QVBoxLayout(self)

        # ========== Top: Inputs ==========
        top = QVBoxLayout()

        # Slot number
        row_slot = QHBoxLayout()
        row_slot.addWidget(QLabel("Slot number"))
        self.slot_input = QLineEdit()
        self.slot_input.setPlaceholderText("slot number should be a multiple of phase number and greater than 0")
        row_slot.addWidget(self.slot_input)

        # Phase number
        row_phase = QHBoxLayout()
        row_phase.addWidget(QLabel("Phase number"))
        self.phase_input = QLineEdit()
        self.phase_input.setPlaceholderText("phase number should be a integer factor of slot number and greater than 0")
        row_phase.addWidget(self.phase_input)

        # Winding type
        row_type = QHBoxLayout()
        row_type.addWidget(QLabel("Winding type"))
        self.type_combo = QComboBox()

        # UI label -> internal key
        self.type_items = [
            ("Fractional-slot concentrated", "fractional_slot_concentrated"),
            ("Full-pitch distributed", "full_pitch_distributed"),
            ("Short-pitch distributed", "short_pitch_distributed"),
            ("Concentric", "concentric"),
            ("Hairpin (Coming soon)", "hairpin"),
        ]
        for label, key in self.type_items:
            self.type_combo.addItem(label, userData=key)
        row_type.addWidget(self.type_combo)

        # Buttons
        row_btn = QHBoxLayout()
        self.btn_winding_function = QPushButton("Winding function")
        self.btn_winding_diagram = QPushButton("Winding Diagram")
        self.btn_generate = QPushButton("Generate C1 & C2")
        row_btn.addWidget(self.btn_winding_function)
        row_btn.addWidget(self.btn_winding_diagram)
        row_btn.addWidget(self.btn_generate)
        top.addLayout(row_slot)
        top.addLayout(row_phase)
        top.addLayout(row_type)
        top.addLayout(row_btn)

        # ========== Bottom: Outputs ==========
        bottom = QVBoxLayout()

        bottom.addWidget(QLabel("C1"))
        self.c1_output = QPlainTextEdit()
        self.c1_output.setReadOnly(True)
        bottom.addWidget(self.c1_output)

        bottom.addWidget(QLabel("C2"))
        self.c2_output = QPlainTextEdit()
        self.c2_output.setReadOnly(True)
        bottom.addWidget(self.c2_output)

        root.addLayout(top)
        root.addSpacing(6)
        root.addLayout(bottom)

        self.resize(780, 680)

    def _connect_signals(self):
        # Buttons
        self.btn_winding_function.clicked.connect(self.on_show_winding_function)
        self.btn_winding_diagram.clicked.connect(self.on_show_winding_diagram)
        self.btn_generate.clicked.connect(self.on_generate_matrices)

        # Auto-clear on any input change
        self.slot_input.textChanged.connect(self.clear_outputs)
        self.phase_input.textChanged.connect(self.clear_outputs)
        self.type_combo.currentIndexChanged.connect(self.clear_outputs)

    def clear_outputs(self):
        self.c1_output.clear()
        self.c2_output.clear()

    def _warn(self, msg: str, title: str = "Invalid Input"):
        QMessageBox.warning(self, title, msg)

    def _get_inputs(self) -> Optional[Tuple[int, int, str, str]]:
        s_txt = self.slot_input.text().strip()
        p_txt = self.phase_input.text().strip()

        try:
            n_slot = int(s_txt)
            n_phase = int(p_txt)
        except ValueError:
            self._warn("Please enter valid integers for slot and phase.")
            return None

        if n_slot <= 0 or n_phase <= 0:
            self._warn("slot and phase must be positive integers.")
            return None

        type_label = self.type_combo.currentText()
        type_key = self.type_combo.currentData()
        return n_slot, n_phase, type_label, type_key

    def _compute_C1_C2(self, n_slot: int, n_phase: int, type_key: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calls modular functions and returns (C1, C2).
        Raises exceptions upward for UI handler to display.
        """
        C1 = generate_C1(type_key, n_slot, n_phase)
        C2 = generate_C2(type_key, n_slot, n_phase)
        return np.asarray(C1), np.asarray(C2)

    def on_generate_matrices(self):
        args = self._get_inputs()
        if args is None:
            return
        n_slot, n_phase, type_label, type_key = args

        try:
            C1, C2 = self._compute_C1_C2(n_slot, n_phase, type_key)
        except NotImplementedError as e:
            self._warn(str(e), title="Not Implemented")
            return
        except Exception as e:
            self._warn(str(e), title="Error")
            return

        # Display in output boxes
        self.c1_output.setPlainText(_format_matrix(C1))
        self.c2_output.setPlainText(_format_matrix(C2))

    def on_show_winding_function(self):
        args = self._get_inputs()
        if args is None:
            return
        n_slot, n_phase, type_label, type_key = args

        try:
            C1, C2 = self._compute_C1_C2(n_slot, n_phase, type_key)
        except NotImplementedError as e:
            self._warn(str(e), title="Not Implemented")
            return
        except Exception as e:
            self._warn(str(e), title="Error")
            return

        subtitle = f"Slots={n_slot}, Phases={n_phase}, Type={type_label}"
        show_winding_function_dialog(self, C1, C2, subtitle=subtitle)

    def on_show_winding_diagram(self):
        args = self._get_inputs()
        if args is None:
            return
        n_slot, n_phase, type_label, type_key = args

        try:
            C1, C2 = self._compute_C1_C2(n_slot, n_phase, type_key)
        except NotImplementedError as e:
            self._warn(str(e), title="Not Implemented")
            return
        except Exception as e:
            self._warn(str(e), title="Error")
            return

        subtitle = f"Slots={n_slot}, Phases={n_phase}, Type={type_label}"
        show_winding_diagram_dialog(self, C1, C2, subtitle=subtitle)

def runApp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    mainWindow = MainWindow()
    mainWindow.show()

    app.exec()

if __name__ == "__main__":
    runApp()
