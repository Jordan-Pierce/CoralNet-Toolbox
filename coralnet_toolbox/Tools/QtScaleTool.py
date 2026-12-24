from PyQt5.QtCore import Qt, QLineF
from PyQt5.QtGui import QMouseEvent, QPen, QColor
from PyQt5.QtWidgets import (QDialog, QWidget, QVBoxLayout, QFormLayout, 
                             QDoubleSpinBox, QComboBox, QLabel, QHBoxLayout,
                             QDialogButtonBox, QMessageBox, QGraphicsLineItem,
                             QGroupBox, QPushButton)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.Tools.QtTool import Tool, fine_dash_pen
from coralnet_toolbox.Icons import get_icon, get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class ScaleToolDialog(QDialog):
    """
    A modeless dialog for the ScaleTool, allowing user input for scale calculation.
    """
    def __init__(self, tool, parent=None):
        super().__init__(parent)
        # Get references from the tool
        self.tool = tool
        self.annotation_window = self.tool.annotation_window
        self.main_window = self.annotation_window.main_window

        self.setWindowTitle("Scale Tool")
        self.setWindowIcon(get_window_icon("scale.svg"))
        self.resize(450, 350)

        # This dialog is modeless
        self.setModal(False) 

        self.main_layout = QVBoxLayout(self)

        # Create scale tab
        self.scale_tab = self.create_scale_tab()
        self.main_layout.addWidget(self.scale_tab)

        # --- Dialog Buttons ---
        # Apply is an ActionRole button because Windows puts a standard Apply after Close
        self.button_box = QDialogButtonBox(QDialogButtonBox.Close)
        self.apply_button = mark_primary(self.button_box.addButton("Apply", QDialogButtonBox.ActionRole))
        self.apply_button.setToolTip("Apply pixel calibration to highlighted images")
        
        self.main_layout.addWidget(self.button_box)
        
        # --- Status Label (at bottom of dialog) ---
        self.status_label = QLabel("No images highlighted")
        self.status_label.setAlignment(Qt.AlignLeft)
        self.main_layout.addWidget(self.status_label)
        
        # Signal connection will be made in activate() when image_window is guaranteed to exist
        self._signal_connected = False

    def create_scale_tab(self):
        """Create the 'Set Scale' tab for XY calibration."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Add Information groupbox
        info_groupbox = QGroupBox("Information")
        info_layout = QVBoxLayout()
        instruction_label = QLabel(
            "Draw a line across a known distance to calibrate image pixel size.\n\n"
            "1. Enter the known real-world length.\n"
            "2. Draw a line across that object in the image.\n"
            "3. Click 'Apply' to calibrate highlighted images."
        )
        instruction_label.setWordWrap(True)
        info_layout.addWidget(instruction_label)
        info_groupbox.setLayout(info_layout)
        layout.addWidget(info_groupbox)
        
        scale_layout = QFormLayout()
        
        # Units
        self.units_combo = QComboBox()
        self.units_combo.addItems(["mm", "cm", "m", "km", "in", "ft", "yd", "mi"])
        self.units_combo.setCurrentText("m")
        self.units_combo.setToolTip("Unit of measurement for the real-world distance.\nSelect the unit matching your known length.")
        # Recalculate on unit change so the displayed scale stays in step
        self.units_combo.currentTextChanged.connect(self.tool.calculate_scale)
        scale_layout.addRow("Units:", self.units_combo)

        # Known length
        self.known_length_input = QDoubleSpinBox()
        self.known_length_input.setRange(0.001, 1000000.0)
        self.known_length_input.setValue(1.0)
        self.known_length_input.setDecimals(3)
        self.known_length_input.valueChanged.connect(self.tool.calculate_scale)
        self.known_length_input.setToolTip("Real-world distance of the object you'll draw across.\nUsed to calibrate pixel-to-distance conversion.")
        scale_layout.addRow("Known Length:", self.known_length_input)

        # Pixel length
        self.pixel_length_label = QLabel("Draw a line on the image")
        scale_layout.addRow("Pixel Length:", self.pixel_length_label)
        
        # Current/New scale
        self.calculated_scale_label = QLabel("N/A")
        scale_layout.addRow("Scale:", self.calculated_scale_label)
        
        layout.addLayout(scale_layout)
        
        # Clear Line button
        self.clear_line_button = QPushButton("Clear Line")
        self.clear_line_button.clicked.connect(self.clear_scale_line)
        self.clear_line_button.setToolTip("Clear the drawn line and reset the pixel length measurement.")
        layout.addWidget(self.clear_line_button)

        # Remove Scale button
        self.remove_highlighted_button = QPushButton("Remove Scale from Highlighted Images")
        self.remove_highlighted_button.setToolTip("Permanently remove scale calibration from highlighted images.")
        self.remove_highlighted_button.setStyleSheet("QPushButton { color: #d32f2f; }")
        layout.addWidget(self.remove_highlighted_button)

        layout.addStretch()
        
        return tab

    def get_selected_image_paths(self):
        """Get the selected image paths - only highlighted rows."""
        return self.main_window.image_window.table_model.get_highlighted_paths()

    def update_status_label(self):
        """Update the status label."""
        highlighted_paths = self.main_window.image_window.table_model.get_highlighted_paths()
        count = len(highlighted_paths)
        self.status_label.setText(f"{count} images highlighted" if count != 1 else "1 image highlighted")
        self.update_apply_button_state()

    def update_apply_button_state(self):
        """Enable Apply only when there is a measurement to apply.

        Requires both a completed line (a drawn measurement, not the existing
        scale loaded for display) and at least one highlighted image, so the
        button cannot be pressed while the pixel length still reads
        'Draw a line on the image'.
        """
        has_measurement = self.tool.calculated_scale_value is not None
        has_targets = bool(self.main_window.image_window.table_model.get_highlighted_paths())
        self.apply_button.setEnabled(has_measurement and has_targets)

        if not has_measurement:
            self.apply_button.setToolTip("Draw a line across a known distance first")
        elif not has_targets:
            self.apply_button.setToolTip("Highlight at least one image to apply the scale to")
        else:
            self.apply_button.setToolTip("Apply pixel calibration to highlighted images")

        # Removing scale needs a target but not a measurement
        self.remove_highlighted_button.setEnabled(has_targets)

    def show_status_message(self, message, msecs=4000):
        """Report an outcome on the main window status bar."""
        self.main_window.status_bar.showMessage(message, msecs)

    def reset_fields(self):
        """Resets the dialog fields."""
        self.pixel_length_label.setText("Draw a line on the image")
        # Don't reset scale label - keep showing current scale
        self.update_apply_button_state()

    def clear_scale_line(self):
        """Clears the current scale line."""
        self.tool.stop_current_drawing()
        self.reset_fields()
        self.tool.load_existing_scale()

    def showEvent(self, event):
        """Handles the show event."""
        super().showEvent(event)
        self.update_status_label()

    def closeEvent(self, event):
        """Handles the close event."""
        self.cleanup()
        event.accept()

    def reject(self):
        """Handles the reject event."""
        self.cleanup()
        super().reject()

    def cleanup(self):
        """Clean up temporary graphics, reset UI to defaults, and deactivate tool."""
        self.tool.stop_current_drawing()
        
        self.reset_fields()
        self.tool.load_existing_scale()
        # Clear preview line
        if self.tool.preview_line.scene():
            self.annotation_window.scene.removeItem(self.tool.preview_line)
        
        self.tool.is_drawing = False
        self.tool.start_point = None
        self.tool.end_point = None
        self.tool.pixel_length = 0.0
        
        self.main_window.untoggle_all_tools()
        self.tool.deactivate()


class ScaleTool(Tool):
    """
    Tool for setting image scale.
    """
    def __init__(self, annotation_window):
        super().__init__(annotation_window)
        self.cursor = Qt.CrossCursor
        self.dialog = ScaleToolDialog(self, self.annotation_window)
        
        # --- Button Connections ---
        self.dialog.apply_button.clicked.connect(self.apply_scale)
        
        close_btn = self.dialog.button_box.button(QDialogButtonBox.Close)
        close_btn.clicked.connect(self.deactivate)

        # XY Scale tab connections
        self.dialog.remove_highlighted_button.clicked.connect(self.remove_scale_highlighted)

        # --- Drawing State ---
        self.is_drawing = False
        self.start_point = None
        self.end_point = None
        self.pixel_length = 0.0

        # --- Measurement State ---
        # Held numerically rather than parsed back out of the label text,
        # and used to decide whether Apply has anything to act on.
        self.calculated_scale_value = None
        self.calculated_scale_units = None

        # --- Graphics Items ---
        # Line for scale setting
        self.preview_line = QGraphicsLineItem()
        # Fine dashed line, same as the cut line, so short lengths drawn at
        # high zoom are not swallowed by one coarse dash.
        self.preview_line.setPen(fine_dash_pen(QColor(230, 62, 0)))
        self.preview_line.setZValue(100)
        
        self.show_crosshair = True

    def activate(self):
        super().activate()
        
        # Add items to scene
        if not self.preview_line.scene():
            self.annotation_window.scene.addItem(self.preview_line)
        
        self.stop_current_drawing()
        self.dialog.reset_fields()

        # Adopt the unit the user already chose in the main window, rather
        # than snapping back to the 'm' the combo was built with
        current_unit = self.main_window.current_unit_scale
        if current_unit and self.dialog.units_combo.findText(current_unit) != -1:
            self.dialog.units_combo.blockSignals(True)
            self.dialog.units_combo.setCurrentText(current_unit)
            self.dialog.units_combo.blockSignals(False)
        
        # Connect signal to update highlighted count (only once)
        if not self.dialog._signal_connected:
            self.main_window.image_window.table_model.rowsChanged.connect(self.dialog.update_status_label)
            self.main_window.image_window.imageChanged.connect(self.on_image_changed)
            # Connect rasterUpdated to ensure UI stays in sync with data changes
            self.main_window.image_window.raster_manager.rasterUpdated.connect(self.on_image_changed)
            self.dialog._signal_connected = True
        
        # Automatically highlight the current image if one is loaded
        current_image_path = self.annotation_window.current_image_path
        if current_image_path:
            highlighted_paths = self.main_window.image_window.table_model.get_highlighted_paths()
            if current_image_path not in highlighted_paths:
                self.main_window.image_window.table_model.set_highlighted_paths([current_image_path])
        
        self.dialog.update_status_label()
        self.load_existing_scale()

        self.dialog.show()
        self.dialog.activateWindow()
        # Again, now the measurement from last time has been reset.
        self.report_state()

    def deactivate(self):
        if not self.active:
            return
        super().deactivate()
        self.dialog.hide()
        self.preview_line.hide()
        self.is_drawing = False

    def stop_current_drawing(self):
        """Stop any active drawing and clear graphics."""
        self.is_drawing = False
        self.start_point = None
        self.end_point = None
        self.pixel_length = 0.0
        self.calculated_scale_value = None
        self.calculated_scale_units = None
        
        if self.preview_line.scene():
            self.preview_line.hide()

        self.dialog.update_apply_button_state()

    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press."""
        if event.button() == Qt.LeftButton:
            scene_pos = self.annotation_window.mapToScene(event.pos())
            
            if not self.is_drawing:
                self.start_point = scene_pos
                self.end_point = scene_pos
                self.is_drawing = True
            else:
                self.end_point = scene_pos
                self.is_drawing = False
                self.calculate_scale()
            self.report_state()

    def status_hint(self):
        """Say whether the next click starts or ends the measuring line."""
        if self.is_drawing:
            return "Left click to end the line  |  Backspace or Esc: cancel it"
        if self.calculated_scale_value is not None:
            return ("Set the known length in the dialog, then Apply"
                    "  |  Left click to draw a new line"
                    "  |  Backspace or Esc: clear it")
        return "Left click, move, left click to draw a line across a known distance"

    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move for drawing."""
        # Call parent to handle crosshair
        super().mouseMoveEvent(event)
        
        scene_pos = self.annotation_window.mapToScene(event.pos())
        
        # Compare against None: QPointF(0, 0) is falsy, so a truthiness test
        # would drop a line anchored on the image's top-left pixel
        if self.is_drawing and self.start_point is not None:
            self.end_point = scene_pos
            
            # Update Line
            line = QLineF(self.start_point, self.end_point)
            self.preview_line.setLine(line)
            self.preview_line.show()
            
            # Update Text
            pixel_length = line.length()
            self.dialog.pixel_length_label.setText(f"{pixel_length:.2f} pixels")

    def mouseReleaseEvent(self, event: QMouseEvent):
        pass

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Backspace, Qt.Key_Escape):
            self.stop_current_drawing()
            self.dialog.reset_fields()
            self.report_state()

    def load_existing_scale(self):
        """Loads and displays existing scale data."""
        current_path = self.annotation_window.current_image_path
        if not current_path:
            self.dialog.calculated_scale_label.setText("N/A")
            return
        
        raster = self.main_window.image_window.raster_manager.get_raster(current_path)
        if not raster or raster.scale_x is None:
            self.dialog.calculated_scale_label.setText("N/A")
            return
        
        scale_value = raster.scale_x
        units = raster.scale_units if raster.scale_units else "metre"
        self.dialog.calculated_scale_label.setText(f"{scale_value:.6f} {units}/pixel")

    def calculate_scale(self):
        """Calculate pixel scale."""
        if self.start_point is None or self.end_point is None:
            return
        line = QLineF(self.start_point, self.end_point)
        pixel_length = line.length()
        if pixel_length == 0: 
            return
        
        known_length = self.dialog.known_length_input.value()
        units = self.dialog.units_combo.currentText()
        scale = known_length / pixel_length

        self.pixel_length = pixel_length
        self.calculated_scale_value = scale
        self.calculated_scale_units = units

        self.dialog.calculated_scale_label.setText(f"{scale:.6f} {units}/pixel")
        self.dialog.pixel_length_label.setText(f"{pixel_length:.2f} pixels")
        self.dialog.update_apply_button_state()

    def apply_scale(self):
        """Apply XY scale to highlighted images."""
        highlighted_paths = self.dialog.get_selected_image_paths()
        if not highlighted_paths: 
            return
        
        # Read the measurement from state rather than re-parsing the label,
        # so a scale merely loaded for display can never be applied
        scale_value = self.calculated_scale_value
        units = self.calculated_scale_units
        if scale_value is None or units is None:
            return

        # Convert the scale value to meters (standardized internal unit)
        from coralnet_toolbox.utilities import convert_scale_units
        scale_value_meters = convert_scale_units(scale_value, units, 'm')
        
        raster_manager = self.main_window.image_window.raster_manager
        current_path = self.annotation_window.current_image_path
        
        for path in highlighted_paths:
            raster = raster_manager.get_raster(path)
            if raster:
                # Always store in meters with 'm' as the unit
                raster.update_scale(scale_value_meters, scale_value_meters, 'm',
                                    source='manual (scale tool)')
                raster_manager.rasterUpdated.emit(path)
                
        if current_path in highlighted_paths:
            # Refresh view dimensions
            w, h = self.annotation_window.get_image_dimensions()
            self.annotation_window.update_view_dimensions(w, h)
            
        count = len(highlighted_paths)
        self.dialog.show_status_message(
            f"Scale applied to {count} image{'s' if count != 1 else ''} "
            f"({scale_value:.6f} {units}/pixel)."
        )
        self.stop_current_drawing()

    def remove_scale_highlighted(self):
        """Remove scale from highlighted."""
        highlighted_paths = self.dialog.get_selected_image_paths()
        if not highlighted_paths:
            return

        count = len(highlighted_paths)
        message = (
            f"Are you sure you want to remove scale from {count} highlighted image{'s' if count != 1 else ''}?\n\n"
            "This cannot be undone.\n\n"
            "Note: This only applies to scale set within the application."
        )

        reply = QMessageBox.question(
            self.dialog,
            "Remove Scale",
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return
        
        raster_manager = self.main_window.image_window.raster_manager
        current_path = self.annotation_window.current_image_path
        
        for path in highlighted_paths:
            raster = raster_manager.get_raster(path)
            if raster:
                raster.remove_scale()
                raster_manager.rasterUpdated.emit(path)
                
        if current_path in highlighted_paths:
            w, h = self.annotation_window.get_image_dimensions()
            self.annotation_window.update_view_dimensions(w, h)

        self.load_existing_scale()

        self.dialog.show_status_message(
            f"Removed scale from {count} image{'s' if count != 1 else ''}."
        )

    def on_image_changed(self):
        """Handle image change events to update UI state."""
        self.load_existing_scale()
        self.stop_current_drawing()
