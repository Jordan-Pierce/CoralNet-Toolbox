import random
import numpy as np

from PyQt5.QtCore import Qt, pyqtSignal, QPointF, QRectF
from PyQt5.QtGui import QPen, QBrush, QColor, QPolygonF, QMouseEvent, QFont, QPainter
from PyQt5.QtWidgets import (QApplication, QVBoxLayout, QDialog, QHBoxLayout,
                             QPushButton, QComboBox, QSpinBox, QMessageBox, QLabel,
                             QFormLayout, QGroupBox, QGraphicsRectItem)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.Tools.QtTool import Tool

from coralnet_toolbox.Annotations.QtPatchAnnotation import PatchAnnotation
from coralnet_toolbox.Annotations.QtPolygonAnnotation import PolygonAnnotation
from coralnet_toolbox.Annotations.QtRectangleAnnotation import RectangleAnnotation
from coralnet_toolbox.Annotations.QtMultiPolygonAnnotation import MultiPolygonAnnotation

from coralnet_toolbox.WorkArea import WorkArea
from coralnet_toolbox.Common.QtMarginInput import MarginInput

from coralnet_toolbox.QtProgressBar import ProgressBar

from coralnet_toolbox.Icons import get_icon, get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class PatchGraphic(QGraphicsRectItem):
    def __init__(self, x, y, size, color, label_text, parent=None):
        super().__init__(x, y, size, size, parent)
        self.base_color = color
        self.label_text = label_text

        self.default_brush = QBrush(QColor(color.red(), color.green(), color.blue(), 50))
        self.setBrush(self.default_brush)
        self._update_pen()
        

    def is_graphics_item_valid(self):
        try:
            return self.scene() is not None
        except RuntimeError:
            return False

    def _update_pen(self):
        """Create a marching ants dashed pen."""
        pen = QPen(self.base_color, 2)
        pen.setCosmetic(True)
        # PyQt uses setDashPattern; provide floats for compatibility
        pen.setDashPattern([4.0, 4.0])
        self.setPen(pen)
    



    def paint(self, painter, option, widget=None):
        """Draw the marching ants rectangle and the floating nametag."""
        # 1. Draw the base rectangle using QGraphicsRectItem's native logic
        super().paint(painter, option, widget)
        
        # 2. Draw the floating nametag
        painter.setRenderHint(QPainter.Antialiasing)
        font = QFont("Arial", 6, QFont.Bold)
        painter.setFont(font)
        
        fm = painter.fontMetrics()
        text_width = fm.horizontalAdvance(self.label_text)
        text_height = fm.height()
        
        pad_x, pad_y = 4, 2
        
        # Position at top-left, slightly inside the patch
        r = self.rect()
        bg_rect = QRectF(r.left() + 2, r.top() + 2, text_width + pad_x * 2, text_height + pad_y * 2)
        
        # Opaque background using the label's color
        bg_color = QColor(self.base_color)
        bg_color.setAlpha(255)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(bg_rect, 4, 4)
        
        # Draw the text significantly darker than the label color for high contrast
        text_color = bg_color.darker(150) 
        painter.setPen(text_color)
        painter.drawText(bg_rect, Qt.AlignCenter, self.label_text)
    
    def itemChange(self, change, value):
        return super().itemChange(change, value)
            


class PatchSamplingDialog(QDialog):
    annotationsSampled = pyqtSignal(list, bool)

    def __init__(self, tool, parent=None):
        super().__init__(parent)
        self.tool = tool
        
        self.annotation_window = tool.annotation_window
        self.main_window = tool.annotation_window.main_window
        self.label_window = tool.annotation_window.main_window.label_window
        self.image_window = tool.annotation_window.main_window.image_window
        
        self.setWindowTitle("Sample Annotations")
        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)

        self.layout = QVBoxLayout(self)

        # Setup the info/instructions layout
        self.setup_info_layout()
        # Setup the sampling configuration layout
        self.setup_sampling_config_layout()
        # Setup the propagation and exclusion layout
        self.setup_propagation_exclusion_layout()
        # Setup the annotation configuration layout
        self.setup_annotation_config_layout()
        # Setup the bottom button controls
        self.setup_buttons_layout()

        self.sampled_annotations = []

        # Initialize graphics list
        self.annotation_graphics = []
        # Add margin work area attribute
        self.margin_work_area = None
        
        # Add status label for highlighted images count
        self.status_label = QLabel("No images highlighted")
        self.status_label.setAlignment(Qt.AlignLeft)
        self.layout.addWidget(self.status_label)
        
        # Connect to table model signals to update highlighted count when rows are highlighted
        self.image_window.table_model.rowsChanged.connect(self.update_status_label)
        
    def setup_info_layout(self):
        """
        Set up the info layout with explanatory text.
        """
        group_box = QGroupBox("Information")
        layout = QVBoxLayout()

        info_label = QLabel(
            "Specify your sampling parameters below and highlight rows within the ImageWindow to sample.\n"
            "Draw a rectangle to select the area for sampling."
        )
        info_label.setOpenExternalLinks(True)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        group_box.setLayout(layout)
        self.layout.addWidget(group_box)

    def setup_sampling_config_layout(self):
        """Set up the core sampling method and count configuration."""
        group_box = QGroupBox("Sampling Configuration")
        layout = QFormLayout()

        # Sampling Method
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Random", "Stratified Random", "Uniform"])
        self.method_combo.currentIndexChanged.connect(self.preview_annotations)
        self.method_combo.setToolTip("Random: Unbiased sampling.\nStratified Random: Equal distribution across categories.\nUniform: Grid-based even spacing.")
        layout.addRow("Sampling Method:", self.method_combo)

        # Number of Annotations
        self.num_annotations_spinbox = QSpinBox()
        self.num_annotations_spinbox.setMinimum(1)
        self.num_annotations_spinbox.setMaximum(10000)
        self.num_annotations_spinbox.setValue(10)
        self.num_annotations_spinbox.valueChanged.connect(self.preview_annotations)
        self.num_annotations_spinbox.setToolTip("Number of annotations to generate in the selected region(s).")
        layout.addRow("Number of Annotations:", self.num_annotations_spinbox)

        # Annotation Size
        self.annotation_size_spinbox = QSpinBox()
        self.annotation_size_spinbox.setMinimum(32)
        self.annotation_size_spinbox.setMaximum(10000)
        self.annotation_size_spinbox.setValue(self.annotation_window.annotation_size)
        self.annotation_size_spinbox.valueChanged.connect(self.preview_annotations)
        self.annotation_size_spinbox.setToolTip("Patch size in pixels (width/height). Larger patches capture more context.")
        layout.addRow("Annotation Size:", self.annotation_size_spinbox)

        group_box.setLayout(layout)
        self.layout.addWidget(group_box)

    def setup_propagation_exclusion_layout(self):
        """Set up the propagation and exclusion options configuration."""
        group_box = QGroupBox("Propagation and Exclusion")
        layout = QFormLayout()

        # Sample Label
        self.label_combo = QComboBox()
        for label in self.label_window.labels:
            self.label_combo.addItem(label.short_label_code, label.id)
        self.label_combo.setCurrentIndex(0)
        self.label_combo.currentIndexChanged.connect(self.preview_annotations)
        self.label_combo.setToolTip("Label to assign to all sampled patches.")
        layout.addRow("Sample As:", self.label_combo)

        # Propagate Labels
        self.propagate_labels_combo = QComboBox()
        self.propagate_labels_combo.addItems(["False", "True"])
        self.propagate_labels_combo.setCurrentIndex(0)
        self.propagate_labels_combo.currentIndexChanged.connect(self.preview_annotations)
        self.propagate_labels_combo.currentIndexChanged.connect(self.on_propagate_labels_changed)
        self.propagate_labels_combo.setToolTip("Patches sampled on existing annotations will inherit the label it lands on.")
        layout.addRow("Propagate Labels:", self.propagate_labels_combo)

        # Exclude Regions
        self.exclude_regions_combo = QComboBox()
        self.exclude_regions_combo.addItems(["False", "True"])
        self.exclude_regions_combo.setCurrentIndex(0)
        self.exclude_regions_combo.currentIndexChanged.connect(self.preview_annotations)
        self.exclude_regions_combo.currentIndexChanged.connect(self.on_exclude_regions_changed)
        self.exclude_regions_combo.setToolTip("Avoid sampling over existing annotations.\n"
                                              "Prevents overlap with already-labeled regions, "
                                              "including labeled mask pixels.")
        layout.addRow("Avoid Annotations:", self.exclude_regions_combo)

        group_box.setLayout(layout)
        self.layout.addWidget(group_box)

    def setup_annotation_config_layout(self):
        """Set up the annotation size and margin configuration."""
        # Margin Offsets
        self.margin_input = MarginInput()
        self.margin_input.value_type.currentIndexChanged.connect(self.preview_annotations)
        self.margin_input.type_combo.currentIndexChanged.connect(self.preview_annotations)
        for spin in self.margin_input.margin_spins:
            spin.valueChanged.connect(self.preview_annotations)
        for double in self.margin_input.margin_doubles:
            double.valueChanged.connect(self.preview_annotations)

        # Add margin label and input directly to main layout
        self.layout.addWidget(self.margin_input)

    def setup_buttons_layout(self):
        """Set up the bottom button controls."""
        button_layout = QHBoxLayout()

        button_layout.addStretch()

        # Preview Button
        self.preview_button = QPushButton("Preview")
        self.preview_button.clicked.connect(self.preview_annotations)
        self.preview_button.setToolTip("Show a preview of annotations using current parameters.")
        button_layout.addWidget(self.preview_button)

        # Accept Button
        self.accept_button = mark_primary(QPushButton("Accept"))
        self.accept_button.clicked.connect(self.accept_annotations)
        self.accept_button.setToolTip("Create and apply all sampled annotations.")
        button_layout.addWidget(self.accept_button)

        # Cancel Button
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)

        self.layout.addLayout(button_layout)

    def showEvent(self, event):
        """Handle dialog show event."""
        super().showEvent(event)
        
        # Automatically highlight the current image if one is loaded
        current_image_path = self.annotation_window.current_image_path
        if current_image_path:
            # Check if current image is already highlighted
            highlighted_paths = self.image_window.table_model.get_highlighted_paths()
            if current_image_path not in highlighted_paths:
                # Highlight only the current image
                self.image_window.table_model.set_highlighted_paths([current_image_path])
        
        self.update_label_combo()
        self.update_status_label()

    def closeEvent(self, event):
        """Handle dialog close event."""
        self.cleanup()
        event.accept()

    def reject(self):
        """Handle dialog rejection."""
        self.cleanup()
        super().reject()
        
    def cleanup(self):
        """Clean up temporary graphics, reset UI to defaults, and deactivate tool."""
        # Reset spinboxes and combos to default values
        self.method_combo.setCurrentIndex(0)  # Random
        self.num_annotations_spinbox.setValue(10)
        self.annotation_size_spinbox.setValue(self.annotation_window.annotation_size)
        self.label_combo.setCurrentIndex(0)
        self.propagate_labels_combo.setCurrentIndex(0)  # False
        self.exclude_regions_combo.setCurrentIndex(0)  # False
        
        # Temporarily disconnect margin input signals to prevent triggering preview during reset
        for spin in self.margin_input.margin_spins:
            try:
                spin.valueChanged.disconnect(self.preview_annotations)
            except TypeError:
                pass  # Already disconnected
        for double in self.margin_input.margin_doubles:
            try:
                double.valueChanged.disconnect(self.preview_annotations)
            except TypeError:
                pass  # Already disconnected
        
        # Reset margin inputs to 0
        for spin in self.margin_input.margin_spins:
            spin.setValue(0)
        for double in self.margin_input.margin_doubles:
            double.setValue(0.0)
            
        # Clear temporary graphics
        self.clear_graphics()
        
        # Deactivate the tool
        self.tool.deactivate()
        
        # Untoggle all tools in the main window
        self.main_window.untoggle_all_tools()
        
    def update_label_combo(self):
        """Update the label combo box with the current labels."""
        self.label_combo.clear()
        for label in self.label_window.labels:
            self.label_combo.addItem(label.short_label_code, label.id)
        self.label_combo.setCurrentIndex(0)
    
    def update_status_label(self):
        """Update the status label to show the number of images highlighted."""
        highlighted_paths = self.image_window.table_model.get_highlighted_paths()
        count = len(highlighted_paths)
        if count == 0:
            self.status_label.setText("No images highlighted")
        elif count == 1:
            self.status_label.setText("1 image highlighted")
        else:
            self.status_label.setText(f"{count} images highlighted")
        
    def on_propagate_labels_changed(self, idx):
        """Handle changes to the propagate labels combo box."""
        propagate = self.propagate_labels_combo.currentText() == "True"
        if propagate:
            # turn off avoid‐regions
            self.exclude_regions_combo.setCurrentIndex(0)
            self.exclude_regions_combo.setDisabled(True)
        else:
            self.exclude_regions_combo.setDisabled(False)
        self.preview_annotations()

    def on_exclude_regions_changed(self, idx):
        """Handle changes to the exclude regions combo box."""
        exclude = self.exclude_regions_combo.currentText() == "True"
        if exclude:
            # turn off propagate
            self.propagate_labels_combo.setCurrentIndex(0)
            self.propagate_labels_combo.setDisabled(True)
        else:
            self.propagate_labels_combo.setDisabled(False)
        self.preview_annotations()

    # Vector shapes a sampled patch can inherit its label from. Patches are left
    # out: an existing point's square footprint is not a region of its class.
    REGION_TYPES = (PolygonAnnotation, RectangleAnnotation, MultiPolygonAnnotation)

    def _existing_mask(self, image_path):
        """The image's MaskAnnotation if it already has one (never creates it), else None."""
        raster = self.image_window.raster_manager.get_raster(image_path)
        return getattr(raster, 'mask_annotation', None)

    def _region_label_lookup(self, image_path):
        """Return ``label_at(point)``: the label of the region under ``point`` on ``image_path``.

        Reads that image's own mask (from its raster, never creating one) and its
        own vector regions, so preview and commit, and every highlighted image,
        propagate the same way. The mask is checked first; masks and vectors
        never overlap. ``label_at`` returns None where no region is hit.
        """
        mask = self._existing_mask(image_path)
        regions = [a for a in self.annotation_window.get_image_annotations(image_path)
                   if isinstance(a, self.REGION_TYPES)]

        def label_at(point):
            if mask is not None:
                # Strip the LOCK_BIT so locked and unlocked pixels read alike.
                class_id = int(mask.get_class_at_point(point)) & (mask.LOCK_BIT - 1)
                label = mask.class_id_to_label_map.get(class_id) if class_id else None
                if label is not None:
                    return label
            # The painter path honors holes and every MultiPolygon island.
            for ann in regions:
                if ann.get_cached_painter_path().contains(point):
                    return ann.label
            return None

        return label_at

    def sample_annotations(self, method, num_annotations, annotation_size,
                           margins, image_width, image_height, exclude_regions=False, exclude_polygons=None,
                           exclude_mask=None):
        """Sample annotations using the specified method, optionally excluding regions.

        With ``exclude_regions``, a patch is rejected if its square overlaps any
        of ``exclude_polygons`` or any labeled pixel of ``exclude_mask`` (the
        image's MaskAnnotation, or None).
        """
        if not margins:
            return []

        left, top, right, bottom = margins
        annotations = []

        def rect_overlaps_any_polygon(x, y, size, polygons):
            """Check if the rectangle (x, y, size, size) overlaps any polygon in polygons."""
            rect = QRectF(x, y, size, size)
            rect_poly = QPolygonF([
                rect.topLeft(),
                rect.topRight(),
                rect.bottomRight(),
                rect.bottomLeft(),
            ])
            for poly in polygons:
                if poly.intersects(rect_poly):
                    return True
            return False

        # Prepare polygons for exclusion if needed
        polygons = []
        if exclude_regions and exclude_polygons:
            polygons = exclude_polygons
        mask = exclude_mask if exclude_regions else None

        def blocked(x, y):
            """Whether the patch square at (x, y) overlaps an excluded polygon or mask class."""
            if polygons and rect_overlaps_any_polygon(x, y, annotation_size, polygons):
                return True
            if mask is not None:
                x, y = int(x), int(y)
                window = mask.mask_data[y:y + annotation_size, x:x + annotation_size]
                # Strip the LOCK_BIT: the locked, empty pixels under vector
                # annotations are not mask content (the polygons cover those).
                return bool((window & (mask.LOCK_BIT - 1)).any())
            return False

        if method == "Random":
            min_spacing = annotation_size // 2
            x_min = left
            x_max = image_width - annotation_size - right
            y_min = top
            y_max = image_height - annotation_size - bottom

            num_candidates = max(num_annotations * 10, 1000)
            x_candidates = np.random.randint(x_min, x_max + 1, num_candidates)
            y_candidates = np.random.randint(y_min, y_max + 1, num_candidates)
            candidates = np.column_stack((x_candidates, y_candidates))

            selected = []
            remaining_indices = np.arange(num_candidates)

            while len(selected) < num_annotations and remaining_indices.size > 0:
                idx = np.random.choice(remaining_indices)
                current = candidates[idx]
                x, y = current
                # Exclude if overlaps any polygon
                if blocked(x, y):
                    # Remove this candidate and continue
                    remaining_indices = remaining_indices[remaining_indices != idx]
                    continue
                selected.append(current)

                dx = np.abs(candidates[remaining_indices, 0] - x)
                dy = np.abs(candidates[remaining_indices, 1] - y)
                overlap_mask = ~((dx < min_spacing) & (dy < min_spacing))
                remaining_indices = remaining_indices[overlap_mask]

            annotations = [(x, y, annotation_size) for x, y in selected]

            # If still short, fill remaining positions without spacing checks
            if len(annotations) < num_annotations:
                needed = num_annotations - len(annotations)
                tries = 0
                while needed > 0 and tries < 10 * needed:
                    x = np.random.randint(x_min, x_max + 1)
                    y = np.random.randint(y_min, y_max + 1)
                    if blocked(x, y):
                        tries += 1
                        continue
                    annotations.append((x, y, annotation_size))
                    needed -= 1
                    tries += 1

        elif method in ["Uniform", "Stratified Random"]:
            grid_size = int(num_annotations ** 0.5)
            usable_width = image_width - left - right - annotation_size
            usable_height = image_height - top - bottom - annotation_size

            x_step = usable_width / max(1, grid_size - 1)
            y_step = usable_height / max(1, grid_size - 1)

            for i in range(grid_size):
                for j in range(grid_size):
                    if len(annotations) >= num_annotations:
                        break

                    if method == "Uniform":
                        x = left + int(i * x_step)
                        y = top + int(j * y_step)
                    else:  # Stratified Random
                        x = int(left + i * x_step + random.uniform(0, x_step))
                        y = int(top + j * y_step + random.uniform(0, y_step))

                    x = max(left, min(x, image_width - annotation_size - right))
                    y = max(top, min(y, image_height - annotation_size - bottom))

                    # Exclude if overlaps any polygon
                    if blocked(x, y):
                        continue

                    annotations.append((x, y, annotation_size))

        return annotations[:num_annotations]

    def update_annotation_graphics(self):
        """Create and display annotation preview graphics, including margin visualization."""
        self.clear_graphics()
    
        # Get current parameters
        method = self.method_combo.currentText()
        num_annotations = self.num_annotations_spinbox.value()
        annotation_size = self.annotation_size_spinbox.value()
        sample_label = self.label_window.get_label_by_short_code(self.label_combo.currentText())
        propagate = self.propagate_labels_combo.currentText() == "True"
        exclude_regions = False if propagate else (self.exclude_regions_combo.currentText() == "True")
    
        if not sample_label:
            return
    
        try:
            # Validate margins before sampling
            margins = self.margin_input.get_margins(*self.annotation_window.get_image_dimensions())
        except ValueError as e:
            QMessageBox.warning(self, "Invalid Margins", str(e))
            return
    
        # Create a work area to represent the valid annotation area (inside margins)
        image_width, image_height = self.annotation_window.get_image_dimensions()
        left, top, right, bottom = margins
        
        # Calculate inner rectangle (area inside margins)
        inner_x = left
        inner_y = top
        inner_width = image_width - left - right
        inner_height = image_height - top - bottom
        
        # Create a work area for the margin visualization and store as attribute
        self.margin_work_area = WorkArea(inner_x, 
                                         inner_y, 
                                         inner_width, 
                                         inner_height, 
                                         self.annotation_window.current_image_path)
        
        
        # Create graphics using the WorkArea's own method
        margin_graphics = self.margin_work_area.create_graphics(self.annotation_window.scene, 
                                                                include_shadow=True, 
                                                                image_rect=self.annotation_window.get_image_rect())
        self.annotation_graphics.append(margin_graphics)
    
        # Prepare polygons (and the mask) to exclude if needed
        polygons = []
        exclude_mask = None
        if exclude_regions:
            # Get all annotation polygons for the current image
            image_annotations = self.annotation_window.get_image_annotations()
            polygons = [a.get_polygon() for a in image_annotations]
            exclude_mask = self._existing_mask(self.annotation_window.current_image_path)

        # Sample new annotations
        self.sampled_annotations = self.sample_annotations(
            method,
            num_annotations,
            annotation_size,
            margins,
            image_width,
            image_height,
            exclude_regions=exclude_regions,
            exclude_polygons=polygons,
            exclude_mask=exclude_mask
        )
    
        # Create graphics for each annotation, using propagated label if needed
        label_at = (self._region_label_lookup(self.annotation_window.current_image_path)
                    if propagate else None)
        for x, y, size in self.sampled_annotations:
            found = label_at(QPointF(x + size // 2, y + size // 2)) if label_at else None
            used_label = found if found is not None else sample_label

            # --- Pass the color AND the short label code ---
            graphic = PatchGraphic(x, y, size, used_label.color, used_label.short_label_code)
            # -----------------------------------------------
            
            
            self.annotation_window.scene.addItem(graphic)
            self.annotation_graphics.append(graphic)
            
        self.annotation_window.viewport().update()

    def preview_annotations(self):
        """Preview sampled annotations."""
        # Make cursor busy
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.update_annotation_graphics()
            
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Error", f"Error previewing annotations: {str(e)}")
            return
        
        finally:
            # Restore cursor to default
            QApplication.restoreOverrideCursor()

    def accept_annotations(self):
        """Accept the sampled annotations and add them to the current image."""
        self.add_sampled_annotations(self.method_combo.currentText(),
                                     self.num_annotations_spinbox.value(),
                                     self.annotation_size_spinbox.value())
        self.cleanup()
        self.accept()

    def add_sampled_annotations(self, method, num_annotations, annotation_size):
        """Add the sampled annotations to the current image."""
        # Set the cursor to waiting (busy) cursor
        QApplication.setOverrideCursor(Qt.WaitCursor)

        # Clear the graphics
        self.clear_graphics()

        # Gets the label from LabelWindow
        sample_label = self.label_window.get_label_by_short_code(self.label_combo.currentText())
        if not sample_label:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Error", "Selected label not found")
            return

        # Get highlighted image paths
        image_paths = self.image_window.table_model.get_highlighted_paths()
        if not image_paths:
            QApplication.restoreOverrideCursor()
            msg = "Please highlight at least one image row to apply annotations to highlighted images."
            QMessageBox.warning(self, "No Selection", msg)
            return

        # Prepare flags
        propagate = self.propagate_labels_combo.currentText() == "True"
        exclude_regions = False if propagate else (self.exclude_regions_combo.currentText() == "True")

        # Create and show the progress bar
        progress_bar = ProgressBar(self, title="Sampling Annotations")
        progress_bar.show()
        progress_bar.start_progress(len(image_paths) * num_annotations)

        try:
            sampled_annotations = []  # Initialize ONCE outside the loop

            for image_path in image_paths:

                # Get the raster from the manager
                raster = self.image_window.raster_manager.get_raster(image_path)
                if not raster:
                    print(f"Warning: Could not get raster for {image_path}")
                    continue

                # Get image dimensions from the raster
                width = raster.width
                height = raster.height

                # Validate margins for each image
                margins = self.margin_input.get_margins(width, height)
                
                # Prepare polygons (and the mask) to exclude if needed
                polygons = []
                exclude_mask = None
                if exclude_regions:
                    # Get all annotation polygons for this image
                    image_annotations = self.annotation_window.get_image_annotations(image_path)
                    polygons = [a.get_polygon() for a in image_annotations]
                    exclude_mask = self._existing_mask(image_path)

                # Sample the annotations given params
                annotations_coords = self.sample_annotations(method,
                                                             num_annotations,
                                                             annotation_size,
                                                             margins,
                                                             width,
                                                             height,
                                                             exclude_regions=exclude_regions,
                                                             exclude_polygons=polygons,
                                                             exclude_mask=exclude_mask)

                # Propagate from THIS image's mask and regions, not the one on screen.
                label_at = self._region_label_lookup(image_path) if propagate else None
                for x, y, size in annotations_coords:
                    center = QPointF(x + size // 2, y + size // 2)
                    found = label_at(center) if label_at else None
                    used_label = found if found is not None else sample_label

                    # Create the annotation with the determined label
                    new_annotation = PatchAnnotation(
                        center,
                        size,
                        used_label,
                        image_path,
                        transparency=self.main_window.get_transparency_value(),
                        show_confidence=False
                    )
                    sampled_annotations.append(new_annotation)  # Appends to the SHARED list
                    progress_bar.update_progress()
                
                # Update the raster's annotation info for each processed image
                self.image_window.update_image_annotations(image_path)

            # Add all sampled annotations to the annotation window in one BULK operation
            if sampled_annotations:
                self.annotation_window.add_annotations(sampled_annotations, record_action=True)
                
                # --- PHANTOM ARCHITECTURE UPDATE ---
                # We NO LONGER force the creation of Qt graphics items here.
                # Instead, render them as sleeping phantoms using the fast readonly pass.
                if self.annotation_window.current_image_path in image_paths:
                    self.annotation_window.refresh_phantom_annotations()
                    self.annotation_window.viewport().update()
                # --------------------------------------------------------------------------

        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Error", f"Error adding sampled annotations: {str(e)}")
            raise e
        finally:
            progress_bar.stop_progress()
            progress_bar.close()
            QApplication.restoreOverrideCursor()

    def update_margins_from_rectangle(self, rect):
        """Update margin inputs based on a drawn rectangle.
        
        Args:
            rect (QRectF): Rectangle drawn by the user in scene coordinates
        """
        if not self.annotation_window.active_image:
            return
            
        # Get image dimensions
        image_width, image_height = self.annotation_window.get_image_dimensions()
        
        # Calculate margins from rectangle bounds
        left = int(rect.left())
        top = int(rect.top())
        right = int(image_width - rect.right())
        bottom = int(image_height - rect.bottom())
        
        # Clamp to valid ranges
        left = max(0, min(left, image_width))
        top = max(0, min(top, image_height))
        right = max(0, min(right, image_width))
        bottom = max(0, min(bottom, image_height))
        
        # Switch to Multiple Values mode if not already
        if self.margin_input.type_combo.currentIndex() != 1:
            self.margin_input.type_combo.setCurrentIndex(1)
            
        # Switch to Pixels mode if not already
        if self.margin_input.value_type.currentIndex() != 0:
            self.margin_input.value_type.setCurrentIndex(0)
        
        # Update margin values (order: Top, Right, Bottom, Left)
        self.margin_input.margin_spins[0].setValue(top)     # Top
        self.margin_input.margin_spins[1].setValue(right)   # Right
        self.margin_input.margin_spins[2].setValue(bottom)  # Bottom
        self.margin_input.margin_spins[3].setValue(left)    # Left
        
        # Automatically trigger preview
        self.preview_annotations()

    def clear_graphics(self):
        """Remove all annotation preview graphics, including margin visualizations."""
        for graphic in self.annotation_graphics:
            # Remove from scene if it belongs to one
            if graphic.scene():
                graphic.scene().removeItem(graphic)
        self.annotation_graphics.clear()
        self.annotation_graphics = []

        if self.margin_work_area is not None:
            self.margin_work_area.remove_from_scene()
            self.margin_work_area = None
        self.annotation_window.viewport().update()
        
        self.sampled_annotations = []


class PatchSamplingTool(Tool):
    """
    Tool for sampling patch annotations with interactive rectangle drawing to define margins.
    """
    def __init__(self, annotation_window):
        super().__init__(annotation_window)
        self.cursor = Qt.CrossCursor
        self.show_crosshair = True
        
        # Create the dialog (owned by the tool)
        self.dialog = PatchSamplingDialog(self, annotation_window)
        
        # Drawing state
        self.is_drawing = False
        self.start_point = None
        self.end_point = None
        self.rectangle_graphic = None

    def activate(self):
        """Activate the patch sampling tool"""
        super().activate()
        
        # Show the dialog
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def deactivate(self):
        """Deactivate the patch sampling tool"""
        if not self.active:
            return
            
        # Stop any current drawing
        self.stop_current_drawing()
        
        super().deactivate()
        
        # Hide the dialog
        self.dialog.hide()
        
        # Clear all graphics
        self.dialog.clear_graphics()

    def stop_current_drawing(self):
        """Stop current rectangle drawing operation"""
        if self.is_drawing:
            self.is_drawing = False
            self.start_point = None
            self.end_point = None
            
            # Remove rectangle graphic if exists
            if self.rectangle_graphic:
                if self.rectangle_graphic.scene():
                    self.annotation_window.scene.removeItem(self.rectangle_graphic)
                self.rectangle_graphic = None

    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press - start drawing rectangle"""
        # Return early if tool is not active or dialog is not visible
        if not self.active or not self.dialog.isVisible():
            return
            
        if event.button() == Qt.LeftButton:
            scene_pos = self.annotation_window.mapToScene(event.pos())
            
            # Check if cursor is in the image bounds
            if not self.annotation_window.cursorInWindow(event.pos()):
                return
                
            if not self.is_drawing:
                # Start drawing
                self.is_drawing = True
                self.start_point = scene_pos
                self.end_point = scene_pos
                
                # Create rectangle graphic
                self._create_rectangle_graphic()
            else:
                # Finish drawing
                self.end_point = scene_pos
                self._finalize_rectangle()
            self.report_state()

    def status_hint(self):
        """Say whether the next click starts or ends the sampling area."""
        if self.is_drawing:
            return "Left click to finish the sampling area"
        return ("Left click, move, left click to draw the sampling area"
                "  |  It sets the margins in the dialog")

    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move - update rectangle preview and crosshair"""
        # Return early if tool is not active or dialog is not visible
        if not self.active or not self.dialog.isVisible():
            return
            
        # Call parent to handle crosshair
        super().mouseMoveEvent(event)
        
        if self.is_drawing:
            scene_pos = self.annotation_window.mapToScene(event.pos())
            self.end_point = scene_pos
            self._update_rectangle_graphic()

    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release"""
        pass

    def _create_rectangle_graphic(self):
        """Create the rectangle graphic for visual feedback"""
        if self.rectangle_graphic:
            if self.rectangle_graphic.scene():
                self.annotation_window.scene.removeItem(self.rectangle_graphic)
                
        # Create a semi-transparent rectangle
        rect = QRectF(self.start_point, self.end_point).normalized()
        self.rectangle_graphic = QGraphicsRectItem(rect)
        
        # Style the rectangle
        pen = QPen(QColor(0, 168, 230), 2, Qt.DashLine)
        pen.setCosmetic(True)
        brush = QBrush(QColor(0, 168, 230, 30))
        
        self.rectangle_graphic.setPen(pen)
        self.rectangle_graphic.setBrush(brush)
        self.rectangle_graphic.setZValue(1000)
        
        self.annotation_window.scene.addItem(self.rectangle_graphic)

    def _update_rectangle_graphic(self):
        """Update the rectangle graphic as user drags"""
        if self.rectangle_graphic and self.start_point and self.end_point:
            rect = QRectF(self.start_point, self.end_point).normalized()
            self.rectangle_graphic.setRect(rect)

    def _finalize_rectangle(self):
        """Finalize the drawn rectangle and update dialog margins"""
        if not self.start_point or not self.end_point:
            self.stop_current_drawing()
            return
            
        # Get the normalized rectangle
        rect = QRectF(self.start_point, self.end_point).normalized()
        
        # Remove the drawing graphic
        if self.rectangle_graphic:
            if self.rectangle_graphic.scene():
                self.annotation_window.scene.removeItem(self.rectangle_graphic)
            self.rectangle_graphic = None
        
        # Reset drawing state
        self.is_drawing = False
        self.start_point = None
        self.end_point = None
        
        # Update dialog margins from the drawn rectangle
        self.dialog.update_margins_from_rectangle(rect)
