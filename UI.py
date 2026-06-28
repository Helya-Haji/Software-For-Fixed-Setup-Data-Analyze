import cv2
import numpy as np
from PyQt5.QtWidgets import QWidget, QPushButton, QFileDialog, QLabel, QSlider, QVBoxLayout, QHBoxLayout
from PyQt5.QtCore import Qt
import pyqtgraph as pg
from file_loader  import load_raw_file
from roi_analyzer import analyze
from exporter     import save_to_excel


class MainWindow(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dual Energy ROI Analyzer")
        self.resize(1400, 900)

        self.img_he    = None
        self.img_le    = None
        self.base_name = None
        self._last_result = None

        self._init_ui()


    def _init_ui(self):
        layout = QHBoxLayout(self)

        controls = QVBoxLayout()

        # Buttons
        self.btn_load = QPushButton("Load RAW File")
        self.btn_load.clicked.connect(self.load_file)
        controls.addWidget(self.btn_load)

        self.btn_save = QPushButton("Save to Excel")
        self.btn_save.clicked.connect(self.save_file)
        controls.addWidget(self.btn_save)

        # Sliders
        self.sl_al_width,  self.lbl_al_width  = self._add_slider(controls, "Aluminum Width",  1,     100,   54)
        self.sl_al_offset, self.lbl_al_offset = self._add_slider(controls, "Aluminum Offset", -96,   96,     0)
        self.sl_thresh,    self.lbl_thresh     = self._add_slider(controls, "Threshold",       0,     65535, 40000)
        self.sl_gap,       self.lbl_gap        = self._add_slider(controls, "Water Distance",  0,     100,   10)
        self.sl_width,     self.lbl_width      = self._add_slider(controls, "Water Width",     1,     100,   20)
        self.sl_top,       self.lbl_top        = self._add_slider(controls, "Crop Top",        0,     300,    0)
        self.sl_bottom,    self.lbl_bottom     = self._add_slider(controls, "Crop Bottom",     0,     300,    0)

        controls.addStretch()

        self.result_label = QLabel()
        self.result_label.setMinimumWidth(350)
        controls.addWidget(self.result_label)

        layout.addLayout(controls)

        # Image view
        self.view = pg.GraphicsLayoutWidget()
        self.plot = self.view.addPlot()
        self.plot.invertY(True)
        self.plot.setAspectLocked(True)
        self.plot.getViewBox().setMouseMode(pg.ViewBox.RectMode)
        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        layout.addWidget(self.view)

    def _add_slider(self, parent_layout, label, min_val, max_val, default):
        """Helper: create a label + slider pair, connect to update_display."""
        lbl = QLabel(f"{label}: {default}")
        sl  = QSlider(Qt.Horizontal)
        sl.setRange(min_val, max_val)
        sl.setValue(default)
        sl.valueChanged.connect(self.update_display)
        parent_layout.addWidget(lbl)
        parent_layout.addWidget(sl)
        return sl, lbl

    def load_file(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open RAW File", "", "*.txt")
        if not file_name:
            return

        self.img_he, self.img_le, self.base_name = load_raw_file(file_name)
        self.update_display()

    def save_file(self):
        if self._last_result is None or self.base_name is None:
            return

        saved_path = save_to_excel(self.base_name, self._last_result)
        self.result_label.setText(self.result_label.text() + f"\n\nSaved → {saved_path.split('/')[-1]}")

    def update_display(self):
        if self.img_he is None:
            return

        # Read slider values and update labels
        params = {
            "threshold":   self.sl_thresh.value(),
            "al_width":    self.sl_al_width.value(),
            "al_offset":   self.sl_al_offset.value(),
            "gap":         self.sl_gap.value(),
            "water_width": self.sl_width.value(),
            "crop_top":    self.sl_top.value(),
            "crop_bottom": self.sl_bottom.value(),
        }

        self.lbl_thresh.setText(f"Threshold: {params['threshold']}")
        self.lbl_al_width.setText(f"Aluminum Width: {params['al_width']}")
        self.lbl_al_offset.setText(f"Aluminum Offset: {params['al_offset']}")
        self.lbl_gap.setText(f"Water Distance: {params['gap']}")
        self.lbl_width.setText(f"Water Width: {params['water_width']}")
        self.lbl_top.setText(f"Crop Top: {params['crop_top']}")
        self.lbl_bottom.setText(f"Crop Bottom: {params['crop_bottom']}")

        # Run analysis
        result = analyze(self.img_he, self.img_le, **params)

        if result is None:
            self.image_item.setImage(self.img_le)
            return

        self._last_result = result

        # Draw overlay on LE image
        disp = cv2.normalize(
            result.img_crop_le, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)

        x, y, rw, rh = result.al_x, result.al_y, result.al_w, result.al_h
        lx = result.left_x
        rx = result.right_x
        ww = result.water_width

        cv2.rectangle(disp, (x,  y), (x+rw,  y+rh), (220, 100,  80), 1)  # Aluminum
        cv2.rectangle(disp, (lx, y), (lx+ww, y+rh), ( 60, 100, 200), 1)  # Water Left
        cv2.rectangle(disp, (rx, y), (rx+ww, y+rh), ( 60, 100, 200), 1)  # Water Right

        self.image_item.setImage(disp)
        self.plot.autoRange()

        # Results text
        r = result
        self.result_label.setText(
            f"HE\n"
            f"  Aluminum   : {r.mean_al_he:.2f}\n"
            f"  Water Left : {r.mean_wl_he:.2f}\n"
            f"  Water Right: {r.mean_wr_he:.2f}\n\n"
            f"LE\n"
            f"  Aluminum   : {r.mean_al_le:.2f}\n"
            f"  Water Left : {r.mean_wl_le:.2f}\n"
            f"  Water Right: {r.mean_wr_le:.2f}"
        )
