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
- `Winding_Diagram.py` embeds and controls interactive winding-diagram plotting in Qt dialogs.

## 4. Local files required by the code

When running `main.py`, modules are imported directly from the same directory. Make sure these files are in the same folder:
- `main.py` (entry point)
- `C1.py`
- `C2.py`
- `WindingFunction.py`
- `Winding_Diagram.py`

## 5. Run

Run this command inside the `Winding generator` directory:

```bash
python main.py
```

## 7. Extra resource download
No external datasets, model files, or network APIs are required.

## 8. Common issues
- `No module named PySide6`: PySide6 is not installed in the active Python environment.
- Plot/dialog window cannot open: usually a local GUI or Qt runtime issue.
- `QtWebEngine` related import/runtime error (Although in the code, webengine is not used, some users report they have encountered such problem): install or repair `PySide6-Addons` in the same interpreter environment.
