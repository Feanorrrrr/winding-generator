# Winding Generator - Setup and Run Guide

This project is a desktop application based on PySide6. It generates and displays winding-related matrices (`C1`, `C2`), winding-function plots, and winding diagrams.

## 1. Required environment

- Python `3.10` or higher (the code uses `match/case`)
- pip (usually installed with Python)

## 2. Required Python packages

- `numpy`
- `PySide6`
- `matplotlib`
- `PySide6-Addons`

Install example:

```bash
pip install numpy PySide6 PySide6-Addons matplotlib
```

## 3. How Qt is applied in the current code

- `main.py` builds the main desktop UI with PySide6 widgets.
- `WindingFunction.py` embeds Matplotlib canvases into Qt dialogs (`FigureCanvasQTAgg`).
- `WindingDiagram.py` builds the Diagram dialog and provides a navigator:
  - `Linear`: existing linear slot-diagram view with phase visibility toggles.
  - `Radial`: radial winding-diagram view with phase visibility toggles.
- `DiagramDrawing.py` contains drawing logic for both linear and radial rendering.
- `Geometry.py` contains reusable geometry helpers (focal points, arcs, periodic mapping).

## 4. Local files required by the code

When running `main.py`, modules are imported directly from the same directory. Make sure these files are in the same folder:
- `main.py` (entry point)
- `C1.py`
- `C2.py`
- `WindingFunction.py`
- `WindingDiagram.py`
- `DiagramDrawing.py`
- `Geometry.py`
- `DiagramConfig.json`

## 5. Diagram modes

- `Linear` mode:
  - Uses tensor-based winding connection drawing (from `C1`, `C2`).
  - `C1` is used for coil-side pairing and electrical order.
  - `C2` is used for per-coil phase assignment and current-direction sign.
  - Supports per-phase show/hide controls.
- `Radial` mode:
  - Uses the same `C1`/`C2` coil data as linear mode.
  - Slot numbering follows:
    - `Slot 1` at the top (closest to `+Y` direction).
    - Slot numbers increase clockwise.
    - Slot labels are drawn outside the slot ring.
  - Slot-center current markers follow linear direction semantics:
    - Up direction: `x` inside a circle.
    - Down direction: filled dot inside a circle.
  - Coil connection between the two slot centers is rendered as an outer near-semicircle arc.
  - A direction arrow is drawn near the midpoint of each radial arc.
  - Supports per-phase show/hide controls, synchronized with linear mode.

## 6. Diagram configuration (`DiagramConfig.json`)

The following keys affect diagram behavior and style:

- Linear/phase style:
  - `default_line_angle_deg`
  - `phase_colors`
  - `slot_side_offset`
  - `phase_arrow_line_width`
  - `phase_branch_line_width`
  - `phase_start_end_arrow_length`
  - `phase_start_end_arrow_line_width`
  - `phase_marker_outer_size`
  - `phase_marker_inner_size`
  - `phase_marker_line_width`
- Jumping-order arc style:
  - `jo_arc_deg`
  - `jo_line_style`
  - `jo_line_width`
  - `jo_up_or_down`
  - `jo_n_points`
- Radial mode style:
  - `radial_inner_radius`
  - `radial_outer_radius`
  - `radial_outer_arc_extra_deg`
  - `radial_slot_label_offset`

## 7. Run

Run this command inside the `WindingGenerator` directory:

```bash
python main.py
```

## 8. Extra resource download
No external datasets, model files, or network APIs are required.

## 9. Common issues
- `No module named PySide6`: PySide6 is not installed in the active Python environment.
- Plot/dialog window cannot open: usually a local GUI or Qt runtime issue.
- `QtWebEngine` related import/runtime error (Although in the code, webengine is not used, some users report they have encountered such problem): install or repair `PySide6-Addons` in the same interpreter environment.
- If radial drawing raises an arc-angle error, make sure local code is updated to use a near-semicircle (`< 180°`) arc parameter.
