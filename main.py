import sys
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit,
    QComboBox, QPushButton, QPlainTextEdit,
    QMessageBox, QVBoxLayout, QHBoxLayout, QDialog
)
from PySide6.QtCore import Qt


class DiagramWindow(QDialog):
    def __init__(self, slot, phase, wtype, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Winding Diagram")

        layout = QVBoxLayout()

        label1 = QLabel("Here shows the Winding Diagram.")
        label2 = QLabel(f"Slots = {slot}, Phases = {phase}, Type = {wtype}")

        layout.addWidget(label1)
        layout.addWidget(label2)

        self.setLayout(layout)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Winding generator")
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout()

        # ===== 上半区：交互区 =====
        input_layout = QVBoxLayout()

        # Slot / Phase 输入
        slot_layout = QHBoxLayout()
        slot_label = QLabel("Slot number")
        self.slot_input = QLineEdit()
        slot_layout.addWidget(slot_label)
        slot_layout.addWidget(self.slot_input)

        phase_layout = QHBoxLayout()
        phase_label = QLabel("Phase number")
        self.phase_input = QLineEdit()
        phase_layout.addWidget(phase_label)
        phase_layout.addWidget(self.phase_input)

        # Winding type
        type_layout = QHBoxLayout()
        type_label = QLabel("Winding type")
        self.type_combo = QComboBox()
        self.type_combo.addItems(["type1", "type2", "type3"])
        type_layout.addWidget(type_label)
        type_layout.addWidget(self.type_combo)

        # Buttons
        button_layout = QHBoxLayout()
        self.diagram_button = QPushButton("Winding Diagram")
        self.generate_button = QPushButton("Generate C1 & C2")
        button_layout.addWidget(self.diagram_button)
        button_layout.addWidget(self.generate_button)

        input_layout.addLayout(slot_layout)
        input_layout.addLayout(phase_layout)
        input_layout.addLayout(type_layout)
        input_layout.addLayout(button_layout)

        # ===== 下半区：输出区 =====
        output_layout = QVBoxLayout()

        c1_label = QLabel("C1")
        self.c1_output = QPlainTextEdit()
        self.c1_output.setReadOnly(True)

        c2_label = QLabel("C2")
        self.c2_output = QPlainTextEdit()
        self.c2_output.setReadOnly(True)

        output_layout.addWidget(c1_label)
        output_layout.addWidget(self.c1_output)
        output_layout.addWidget(c2_label)
        output_layout.addWidget(self.c2_output)

        # 合并上下分区
        main_layout.addLayout(input_layout)
        main_layout.addLayout(output_layout)

        self.setLayout(main_layout)

        # ===== 信号连接 =====
        self.diagram_button.clicked.connect(self.show_diagram)
        self.generate_button.clicked.connect(self.generate_c1_c2)

        self.slot_input.textChanged.connect(self.clear_outputs)
        self.phase_input.textChanged.connect(self.clear_outputs)
        self.type_combo.currentIndexChanged.connect(self.clear_outputs)

    # ===== 工具函数 =====
    def validate_inputs(self):
        slot_text = self.slot_input.text().strip()
        phase_text = self.phase_input.text().strip()

        try:
            slot = int(slot_text)
            phase = int(phase_text)
        except ValueError:
            QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter valid integers for slot and phase."
            )
            return None

        return slot, phase

    def clear_outputs(self):
        self.c1_output.clear()
        self.c2_output.clear()

    # ===== 按钮行为 =====
    def show_diagram(self):
        result = self.validate_inputs()
        if result is None:
            return

        slot, phase = result
        wtype = self.type_combo.currentText()

        dialog = DiagramWindow(slot, phase, wtype, self)
        dialog.exec()

    def generate_c1_c2(self):
        result = self.validate_inputs()
        if result is None:
            return

        self.c1_output.setPlainText("C1 will be shown here.")
        self.c2_output.setPlainText("C2 will be shown here.")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(600, 500)
    window.show()
    sys.exit(app.exec())

