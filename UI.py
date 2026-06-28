import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QPushButton, QFileDialog, QLabel, QSlider, QSpinBox,
    QVBoxLayout, QHBoxLayout, QGroupBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QSizePolicy, QStatusBar, QFrame, QScrollArea, QMessageBox
)
from PyQt5.QtCore import Qt, QLocale
from PyQt5.QtGui import QFont, QColor
import pyqtgraph as pg
from file_loader  import load_raw_file
from roi_analyzer import analyze
from exporter     import save_to_excel


# theme stylesheet 
DARK_QSS = """
QWidget {
    background-color: #1a1d23;
    color: #d4d8e0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

/* Sidebar panel */
#sidebar {
    background-color: #1f2330;
    border-right: 1px solid #2e3347;
    min-width: 280px;
    max-width: 280px;
}

/* Section group boxes */
QGroupBox {
    background-color: #252a38;
    border: 1px solid #2e3347;
    border-radius: 6px;
    margin-top: 6px;
    padding-top: 24px;
    padding-left: 8px;
    padding-right: 8px;
    padding-bottom: 8px;
    font-weight: 600;
    font-size: 11px;
    color: #7b8ab8;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
QGroupBox::title {
    subcontrol-origin: padding;
    subcontrol-position: top left;
    padding: 4px 6px;
    left: 10px;
    top: 4px;
}

/* Buttons */
QPushButton {
    border-radius: 5px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 12px;
    border: none;
}
QPushButton#btn_load {
    background-color: #2e3347;
    color: #a8b0cc;
}
QPushButton#btn_load:hover {
    background-color: #363d56;
    color: #d4d8e0;
}
QPushButton#btn_load:pressed {
    background-color: #282d40;
}
QPushButton#btn_save {
    background-color: #3a6bc4;
    color: #ffffff;
}
QPushButton#btn_save:hover {
    background-color: #4878d4;
}
QPushButton#btn_save:pressed {
    background-color: #2f5aab;
}
QPushButton#btn_save:disabled {
    background-color: #262c3e;
    color: #505878;
}
QPushButton#btn_reset {
    background-color: transparent;
    color: #505878;
    border: 1px solid #2e3347;
    font-size: 11px;
    padding: 5px 10px;
}
QPushButton#btn_reset:hover {
    color: #7b8ab8;
    border-color: #3a4460;
}

/* Sliders */
QSlider::groove:horizontal {
    height: 3px;
    background: #2e3347;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #3a6bc4;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #4878d4;
}
QSlider::sub-page:horizontal {
    background: #3a6bc4;
    border-radius: 2px;
}

/* SpinBox */
QSpinBox {
    background-color: #1a1d23;
    border: 1px solid #2e3347;
    border-radius: 4px;
    padding: 2px 4px;
    color: #d4d8e0;
    min-width: 62px;
    max-width: 62px;
}
QSpinBox:focus {
    border-color: #3a6bc4;
}
QSpinBox::up-button, QSpinBox::down-button {
    width: 14px;
    background: #252a38;
    border: none;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background: #2e3347;
}

/* Results table */
QTableWidget {
    background-color: #1a1d23;
    gridline-color: #2e3347;
    border: 1px solid #2e3347;
    border-radius: 5px;
    selection-background-color: #2e3347;
}
QTableWidget::item {
    padding: 5px 8px;
    color: #d4d8e0;
}
QHeaderView::section {
    background-color: #252a38;
    color: #7b8ab8;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
    padding: 5px 8px;
    border: none;
    border-bottom: 1px solid #2e3347;
    border-right: 1px solid #2e3347;
    text-transform: uppercase;
}

/* Scroll area */
QScrollArea { border: none; }
QScrollBar:vertical {
    background: #1a1d23;
    width: 6px;
}
QScrollBar::handle:vertical {
    background: #2e3347;
    border-radius: 3px;
}

/* Status label at bottom */
#status_label {
    background-color: #15181f;
    color: #505878;
    padding: 5px 12px;
    font-size: 11px;
    border-top: 1px solid #2e3347;
}

/* Divider */
#divider {
    color: #2e3347;
}
"""

DEFAULTS = {
    "al_width":    54,
    "al_offset":    0,
    "threshold": 40000,
    "gap":         10,
    "water_width": 20,
    "crop_top":     0,
    "crop_bottom":  0,
}


class SliderSpinRow(QWidget):
    """A paired slider + spinbox control row."""
    def __init__(self, label, min_val, max_val, default, parent=None):
        super().__init__(parent)
        self._label_text = label

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 2)
        outer.setSpacing(3)

        lbl = QLabel(label)
        lbl.setStyleSheet("color: #8a94b0; font-size: 11px;")
        outer.addWidget(lbl)

        row = QHBoxLayout()
        row.setSpacing(8)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(min_val, max_val)
        self.slider.setValue(default)

        self.spin = QSpinBox()
        self.spin.setRange(min_val, max_val)
        self.spin.setValue(default)
        self.spin.setLocale(QLocale(QLocale.English, QLocale.UnitedStates))

        # Keep in sync
        self.slider.valueChanged.connect(self.spin.setValue)
        self.spin.valueChanged.connect(self.slider.setValue)

        row.addWidget(self.slider)
        row.addWidget(self.spin)
        outer.addLayout(row)

    def value(self):
        return self.slider.value()

    def setValue(self, v):
        self.slider.setValue(v)

    def valueChanged(self):
        return self.slider.valueChanged


class MainWindow(QWidget):

    def __init__(self):
        super().__init__()
        # self.setWindowTitle("Dual Energy ROI Analyzer")
        self.resize(1440, 900)

        self.img_he    = None
        self.img_le    = None
        self.base_name = None
        self._last_result = None

        self.setStyleSheet(DARK_QSS)
        pg.setConfigOption("background", "#1a1d23")
        pg.setConfigOption("foreground", "#7b8ab0")

        self._init_ui()

    # UI construction 

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Main horizontal split: sidebar | image view
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        root.addLayout(body, stretch=1)

        # Sidebar 
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 16, 14, 14)
        sidebar_layout.setSpacing(10)

        # Title
        title = QLabel("Fixed setup Data Analyzer")
        title.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #d4d8e0; letter-spacing: 0.3px;"
        )
        sidebar_layout.addWidget(title)

        # sub = QLabel("Dual-Energy Region Analysis")
        # sub.setStyleSheet("font-size: 10px; color: #505878; margin-top: -4px;")
        # sidebar_layout.addWidget(sub)

        self._add_divider(sidebar_layout)

        # Buttons
        self.btn_load = QPushButton("Load RAW File")
        self.btn_load.setObjectName("btn_load")
        self.btn_load.clicked.connect(self.load_file)
        sidebar_layout.addWidget(self.btn_load)

        self.btn_save = QPushButton("Save to Excel")
        self.btn_save.setObjectName("btn_save")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_file)
        sidebar_layout.addWidget(self.btn_save)

        # Scrollable controls area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        scroll_layout.setSpacing(10)
        scroll.setWidget(scroll_content)

        # Group: Detection 
        grp_detect = QGroupBox("Detection")
        g1 = QVBoxLayout(grp_detect)
        g1.setSpacing(6)
        self.sl_thresh = self._make_row(g1, "Threshold",       0, 65535, DEFAULTS["threshold"])
        scroll_layout.addWidget(grp_detect)

        # Group: Aluminum 
        grp_al = QGroupBox("Aluminum ROI")
        g2 = QVBoxLayout(grp_al)
        g2.setSpacing(6)
        self.sl_al_width  = self._make_row(g2, "Width",  1,   100, DEFAULTS["al_width"])
        self.sl_al_offset = self._make_row(g2, "Offset", -96,  96, DEFAULTS["al_offset"])
        scroll_layout.addWidget(grp_al)

        # Group: Water
        grp_water = QGroupBox("Water ROI")
        g3 = QVBoxLayout(grp_water)
        g3.setSpacing(6)
        self.sl_gap   = self._make_row(g3, "Distance from Al", 0, 100, DEFAULTS["gap"])
        self.sl_width = self._make_row(g3, "Width",            1, 100, DEFAULTS["water_width"])
        scroll_layout.addWidget(grp_water)

        # Group: Crop 
        grp_crop = QGroupBox("Crop")
        g4 = QVBoxLayout(grp_crop)
        g4.setSpacing(6)
        self.sl_top    = self._make_row(g4, "Top",    0, 300, DEFAULTS["crop_top"])
        self.sl_bottom = self._make_row(g4, "Bottom", 0, 300, DEFAULTS["crop_bottom"])
        scroll_layout.addWidget(grp_crop)

        scroll_layout.addStretch()

        sidebar_layout.addWidget(scroll, stretch=1)

        self._add_divider(sidebar_layout)

        # Results table 
        results_label = QLabel("MEASUREMENTS")
        results_label.setStyleSheet(
            "font-size: 10px; font-weight: 700; color: #505878; letter-spacing: 0.8px;"
        )
        sidebar_layout.addWidget(results_label)

        self.table = QTableWidget(3, 3)
        self.table.setHorizontalHeaderLabels(["ROI", "HE", "LE"])
        self.table.setVerticalHeaderLabels(["", "", ""])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setFixedHeight(160)
        sidebar_layout.addWidget(self.table)
        self._reset_table()

        body.addWidget(sidebar)

        # Image view 
        self.view = pg.GraphicsLayoutWidget()
        self.plot = self.view.addPlot()
        self.plot.invertY(True)
        self.plot.setAspectLocked(True)
        self.plot.getViewBox().setMouseMode(pg.ViewBox.RectMode)
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        body.addWidget(self.view, stretch=1)

        # Status bar 
        self.status_label = QLabel("No file loaded  —  Open a RAW .txt file to begin.")
        self.status_label.setObjectName("status_label")
        root.addWidget(self.status_label)

    # Helpers 

    def _make_row(self, layout, label, min_val, max_val, default):
        row = SliderSpinRow(label, min_val, max_val, default)
        row.slider.valueChanged.connect(self.update_display)
        layout.addWidget(row)
        return row

    def _add_divider(self, layout):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #2e3347; margin: 4px 0;")
        layout.addWidget(line)

    def _reset_table(self):
        rows = ["Aluminum", "Water L", "Water R"]
        for r, name in enumerate(rows):
            self.table.setItem(r, 0, self._cell(name, header=True))
            self.table.setItem(r, 1, self._cell("—"))
            self.table.setItem(r, 2, self._cell("—"))

    def _cell(self, text, header=False):
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        if header:
            item.setForeground(QColor("#7b8ab8"))
            f = item.font()
            f.setWeight(QFont.DemiBold)
            item.setFont(f)
        return item

    # Slots 

    def load_file(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open RAW File", "", "*.txt")
        if not file_name:
            return

        self.img_he, self.img_le, self.base_name = load_raw_file(file_name)
        short = file_name.split("/")[-1]
        self.status_label.setText(f"Loaded  →  {short}")
        self.update_display()

    def save_file(self):
        if self._last_result is None or self.base_name is None:
            return

        saved_path = save_to_excel(self.base_name, self._last_result)
        short = saved_path.split("/")[-1]
        self.status_label.setText(f"Saved  →  {short}")

        msg = QMessageBox(self)
        msg.setWindowTitle("Saved")
        msg.setText("Excel file saved successfully.")
        msg.setInformativeText(short)
        msg.setIcon(QMessageBox.Information)
        msg.setStandardButtons(QMessageBox.Ok)
        msg.exec_()

    def update_display(self):
        if self.img_he is None:
            return

        params = {
            "threshold":   self.sl_thresh.value(),
            "al_width":    self.sl_al_width.value(),
            "al_offset":   self.sl_al_offset.value(),
            "gap":         self.sl_gap.value(),
            "water_width": self.sl_width.value(),
            "crop_top":    self.sl_top.value(),
            "crop_bottom": self.sl_bottom.value(),
        }

        result = analyze(self.img_he, self.img_le, **params)

        if result is None:
            self.image_item.setImage(self.img_le)
            self._reset_table()
            return

        self._last_result = result
        self.btn_save.setEnabled(True)

        # Overlay
        disp = cv2.normalize(
            result.img_crop_le, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)

        x, y, rw, rh = result.al_x, result.al_y, result.al_w, result.al_h
        lx = result.left_x
        rx = result.right_x
        ww = result.water_width

        cv2.rectangle(disp, (x,  y), (x+rw,  y+rh), (220, 100,  80), 1)  # Aluminum
        cv2.rectangle(disp, (lx, y), (lx+ww, y+rh), ( 60, 140, 220), 1)  # Water Left
        cv2.rectangle(disp, (rx, y), (rx+ww, y+rh), ( 60, 140, 220), 1)  # Water Right

        self.image_item.setImage(disp)
        self.plot.autoRange()

        # Results table
        r = result
        data = [
            (r.mean_al_he,  r.mean_al_le),
            (r.mean_wl_he,  r.mean_wl_le),
            (r.mean_wr_he,  r.mean_wr_le),
        ]
        row_names = ["Aluminum", "Water L", "Water R"]
        for i, (name, (he_val, le_val)) in enumerate(zip(row_names, data)):
            self.table.setItem(i, 0, self._cell(name, header=True))
            self.table.setItem(i, 1, self._cell(f"{he_val:.2f}"))
            self.table.setItem(i, 2, self._cell(f"{le_val:.2f}"))

        self.status_label.setText(
            f"Analysis complete  ·  Al HE {r.mean_al_he:.1f}  "
            f"WL HE {r.mean_wl_he:.1f}  WR HE {r.mean_wr_he:.1f}"
        )