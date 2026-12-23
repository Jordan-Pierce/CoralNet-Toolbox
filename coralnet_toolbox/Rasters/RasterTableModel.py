import os
from typing import Any, List, Optional

from PyQt5.QtCore import Qt, QAbstractTableModel, QModelIndex, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QBrush

from coralnet_toolbox.Icons import get_icon
from coralnet_toolbox.Rasters import RasterManager
from coralnet_toolbox.Rasters.QtRaster import MARK_COMPLETE, MARK_NEGATIVE
from coralnet_toolbox.Rasters.extracted_images import active_set


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class RasterTableModel(QAbstractTableModel):
    """
    Custom table model for displaying a list of Raster objects.
    """
    # Signals
    rowsChanged = pyqtSignal()  # Emitted when rows are highlighted/unhighlighted
    checkboxStateChanged = pyqtSignal(str, bool)  # Image path, new checkbox state
    taskMarkChanged = pyqtSignal(str)  # Image path whose Active Learning mark changed
    
    # Column indices
    CHECKBOX_COL = 0
    Z_COL = 1
    ANNOTATION_COUNT_COL = 2
    FILENAME_COL = 3
    
    # Row colors. Highlighted rows are also the view's selected rows, so the
    # theme's selection colour is what actually shows for them.
    HIGHLIGHTED_COLOR = QColor(173, 216, 230)  # Light blue
    SELECTED_COLOR = QColor(144, 238, 144)     # Light green
    # Dark text on the light row colours; the theme's text is light
    ROW_TEXT_COLOR = QColor(20, 20, 20)

    def __init__(self, raster_manager: RasterManager, parent=None):
        """
        Initialize the model.
        
        Args:
            raster_manager (RasterManager): Reference to the raster manager
            parent: Parent widget
        """
        super().__init__(parent)
        self.raster_manager = raster_manager
        self.filtered_paths: List[str] = []
        # True between beginRemoveRows and endRemoveRows; the view's selection
        # changes then, and highlight writes must wait for the removal to end
        self.removing_rows = False
        self._mark_icons = {}  # Built on first use; data() asks on every paint

        self.column_headers = ["\u2713", "Z", "#", "Image"]
        
        # Column widths
        self.column_widths = [30, 30, 80, -1]  # -1 means stretch
        
        # Connect to manager signals
        self.raster_manager.rasterAdded.connect(self.on_raster_added)
        self.raster_manager.rasterRemoved.connect(self.on_raster_removed)
        self.raster_manager.rasterUpdated.connect(self.on_raster_updated)
        
    def rowCount(self, parent=None) -> int:
        """Return the number of rows in the model."""
        return len(self.filtered_paths)
        
    def columnCount(self, parent=None) -> int:
        """Return the number of columns in the model."""
        return len(self.column_headers)
        
    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole) -> Any:
        """Return header data for the model."""
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.column_headers[section]
        return None
        
    # raster_type -> the name the tooltip shows
    RASTER_TYPE_NAMES = {
        'ImageRaster': "Image",
        'OrthoRaster': "Orthomosaic",
        'VideoRaster': "Video",
    }

    # Active Learning marks: (icon, colour) beside the image name, and the words
    # the tooltip uses. Complete wins when an image carries both.
    MARK_ICONS = {
        MARK_COMPLETE: ("complete.svg", "#3fae6d"),
        MARK_NEGATIVE: ("negative.svg", "#9aa0a6"),
    }
    MARK_TASK_NAMES = {'detect': "Detection", 'segment': "Segmentation"}

    def _mark_icon(self, marks: dict):
        for mark, (name, colour) in self.MARK_ICONS.items():
            if mark in marks.values():
                if mark not in self._mark_icons:
                    self._mark_icons[mark] = get_icon(name, tint=colour)
                return self._mark_icons[mark]
        return None

    @classmethod
    def _marks_text(cls, marks: dict) -> str:
        return ", ".join(f"{mark.capitalize()} for {cls.MARK_TASK_NAMES.get(task, task)}"
                         for task, mark in sorted(marks.items()))

    @classmethod
    def _raster_type_name(cls, raster) -> str:
        raster_type = getattr(raster, 'raster_type', '')
        return cls.RASTER_TYPE_NAMES.get(raster_type, raster_type or "Unknown")

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> Any:
        """Return data for the given index and role."""
        if not index.isValid() or index.row() >= len(self.filtered_paths):
            return None
            
        # Get the raster for this row
        path = self.filtered_paths[index.row()]
        raster = self.raster_manager.get_raster(path)
        
        if not raster:
            return None
            
        # Use the full basename here and let the table view elide as needed.
        raster.set_display_name(max_length=len(raster.basename))
        
        if role == Qt.DisplayRole:
            if index.column() == self.CHECKBOX_COL:
                return "\u2713" if raster.checkbox_state else ""
            elif index.column() == self.Z_COL:
                # Display a dot if z_channel is present
                return "\u2022" if (raster.z_channel is not None or raster.z_channel_path) else ""
            elif index.column() == self.FILENAME_COL:
                return raster.display_name
            elif index.column() == self.ANNOTATION_COUNT_COL:
                return str(raster.annotation_count)
                
        elif role == Qt.DecorationRole:
            if index.column() == self.FILENAME_COL and raster.task_marks:
                return self._mark_icon(raster.task_marks)

        elif role == Qt.TextAlignmentRole:
            return Qt.AlignCenter
        
        elif role == Qt.FontRole:
            # Bold the selected raster's text
            if raster.is_selected:
                font = QFont()
                font.setBold(True)
                return font
                
        elif role == Qt.BackgroundRole:
            # Set background color based on selection/highlight state
            if raster.is_selected:
                return QBrush(self.SELECTED_COLOR)
            elif raster.is_highlighted:
                return QBrush(self.HIGHLIGHTED_COLOR)

        elif role == Qt.ForegroundRole:
            if raster.is_selected or raster.is_highlighted:
                return QBrush(self.ROW_TEXT_COLOR)

        elif role == Qt.ToolTipRole:
            if index.column() == self.FILENAME_COL:
                # VideoRaster: show video-specific info
                try:
                    from coralnet_toolbox.Rasters.VideoRaster import VideoRaster as _VR
                    if isinstance(raster, _VR):
                        duration_s = raster.frame_count / raster.fps if raster.fps > 0 else 0
                        tooltip_parts = [
                            f"<b>Path:</b> {path}",
                            f"<b>Type:</b> {self._raster_type_name(raster)}",
                            f"<b>Dimensions:</b> {raster.width}x{raster.height}",
                            f"<b>FPS:</b> {raster.fps:.2f}",
                            f"<b>Frames:</b> {raster.frame_count}",
                            f"<b>Duration:</b> {duration_s:.1f}s",
                        ]
                        return "<br>".join(tooltip_parts)
                except ImportError:
                    pass

                dimensions = raster.metadata.get('dimensions', f"{raster.width}x{raster.height}")
                
                tooltip_parts = [
                    f"<b>Path:</b> {path}",
                    f"<b>Type:</b> {self._raster_type_name(raster)}",
                    f"<b>Dimensions:</b> {dimensions}",
                ]

                # Add scale information if it exists
                if raster.scale_x and raster.scale_units:
                    tooltip_parts.append(f"<b>Scale:</b> {raster.scale_x:.6f} {raster.scale_units}/pixel")

                # Add z_channel information if it exists
                if raster.z_channel is not None:
                    z_info_parts = ["<b>Z-Channel:</b>"]
                    if raster.z_unit:
                        z_info_parts.append(f"Unit: {raster.z_unit}")
                    if raster.z_channel_path:
                        z_info_parts.append(f"Path: {raster.z_channel_path}")
                    if raster.z_nodata is not None:
                        z_info_parts.append(f"NoData: {raster.z_nodata}")
                    tooltip_parts.append(" | ".join(z_info_parts))

                # Add feature map information if it exists
                if raster.has_feature_map():
                    tooltip_parts.append(
                        f"<b>Feature Map:</b> {raster.feature_map_model_id} ({raster.feature_map_dim}-D)"
                    )
                else:
                    tooltip_parts.append("<b>Feature Map:</b> No")

                tooltip_parts.extend([
                    f"<b>Annotations:</b> {'Yes' if raster.has_annotations else 'No'}",
                    f"<b>Predictions:</b> {'Yes' if raster.has_predictions else 'No'}"
                ])

                if raster.task_marks:
                    tooltip_parts.append(f"<b>Marked:</b> {self._marks_text(raster.task_marks)}")

                if raster.has_work_areas():
                    tooltip_parts.append(f"<b>Work Areas:</b> {raster.count_work_items()}")

                # Extract Work Areas links
                extracted_set = active_set(raster)
                if extracted_set is not None:
                    count = len(extracted_set['tile_paths'])
                    tooltip_parts.append(f"<b>Extracted:</b> {count} Work Area Image{'s' if count != 1 else ''}, "
                                         "not merged back yet")
                tile_of = getattr(raster, 'tile_of', None)
                if tile_of:
                    tooltip_parts.append(f"<b>Extracted from:</b> {os.path.basename(tile_of['parent_path'])}")

                return "<br>".join(tooltip_parts)

            elif index.column() == self.ANNOTATION_COUNT_COL:
                tooltip_text = ""
                vector_annotations = list(getattr(raster, 'annotations', []) or [])
                mask_annotation = getattr(raster, 'mask_annotation', None)
                vector_count = len(vector_annotations)
                mask_has_content = bool(getattr(raster, 'has_mask_content', False))
                mask_count = 1 if mask_has_content else 0
                total_count = raster.annotation_count
                if total_count == 0 and (vector_count or mask_count):
                    total_count = vector_count + mask_count
                
                if total_count > 0:
                    tooltip_text += f"<b>Total annotations:</b> {total_count}"

                    if vector_annotations:
                        tooltip_text += f"<br><br><b>Vector annotations:</b> {vector_count}"
                    
                    # Add annotation counts per label using a for loop
                    if hasattr(raster, 'label_counts') and raster.label_counts:
                        label_items = []
                        for label, count in raster.label_counts.items():
                            label_items.append(f"<li>{label}: {count}</li>")
                        label_counts_text = "".join(label_items)
                        tooltip_text += f"<br><br><b>Annotations by label:</b><ul>{label_counts_text}</ul>"
                    
                    # Add annotation counts per type using a for loop
                    if hasattr(raster, 'annotation_types') and raster.annotation_types:
                        type_items = []
                        for type_name, count in raster.annotation_types.items():
                            type_items.append(f"<li>{type_name}: {count}</li>")
                        type_counts_text = "".join(type_items)
                        tooltip_text += f"<br><b>Annotations by type:</b><ul>{type_counts_text}</ul>"

                    if mask_has_content:
                        tooltip_text += f"<br><br><b>Mask annotation:</b> 1"
                
                mask_stats = raster.mask_statistics
                if mask_stats is None and mask_has_content and mask_annotation is not None:
                    try:
                        mask_stats = mask_annotation.get_class_statistics()
                    except Exception:
                        mask_stats = None

                if mask_stats:
                    mask_items = []
                    # Sort by label code for consistent order
                    sorted_stats = sorted(mask_stats.items()) 
                    
                    for label, stat_dict in sorted_stats:
                        # Get the percentage directly from the cached stats
                        percentage = stat_dict.get('percentage', 0)
                        pixel_count = stat_dict.get('pixel_count', 0)
                        
                        if percentage > 0:
                            # Format as "Label: 12.34% (123 px)"
                            mask_items.append(f"<li>{label}: {percentage:.2f}% ({pixel_count:,} px)</li>")
                    
                    if mask_items:
                        mask_stats_text = "".join(mask_items)
                        tooltip_text += f"<br><b>Mask label percentages:</b><ul>{mask_stats_text}</ul>"
                        
                return tooltip_text

        return None
        
    def flags(self, index: QModelIndex) -> Qt.ItemFlags:
        """Return flags for the given index."""
        if not index.isValid():
            return Qt.NoItemFlags
            
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable
    
    def add_path(self, path: str):
        """
        Efficiently add a single path by signaling a row insertion.
        
        Args:
            path (str): The image path to add.
        """
        if self.raster_manager.has_image_path(path) and path not in self.filtered_paths:
            # The position for the new row is at the end of the current list
            row_position = len(self.filtered_paths)
            
            # Signal that we are about to insert one row at this position
            self.beginInsertRows(QModelIndex(), row_position, row_position)
            
            # Add the data
            self.filtered_paths.append(path)
            
            # Signal that the insertion is complete
            self.endInsertRows()
            
    def highlight_path(self, path: str, highlighted: bool = True, emit_signals: bool = True):
        """
        Set the highlight state for a specific path
        
        Args:
            path (str): Image path to highlight/unhighlight
            highlighted (bool): Whether to highlight (True) or unhighlight (False)
            emit_signals (bool): Whether to emit signals (set False for batch operations)
        """
        raster = self.raster_manager.get_raster(path)
        if raster:
            # Only update if state is changing
            if raster.is_highlighted != highlighted:
                raster.set_highlighted(highlighted)
                
                # Update the view (only if emitting signals)
                if emit_signals:
                    row = self.get_row_for_path(path)
                    if row >= 0:
                        self.dataChanged.emit(
                            self.index(row, 0),
                            self.index(row, self.columnCount() - 1)
                        )
                    
                    # Emit signal to notify listeners of highlighting change
                    self.rowsChanged.emit()
                    
    def clear_highlights(self):
        """Clear all highlighted paths"""
        # Find all highlighted rasters and update in batch
        highlighted_rows = []
        for row, path in enumerate(self.filtered_paths):
            raster = self.raster_manager.get_raster(path)
            if raster and raster.is_highlighted:
                raster.set_highlighted(False)
                highlighted_rows.append(row)
        
        # Emit a single update signal for all changed rows
        if highlighted_rows:
            min_row = min(highlighted_rows)
            max_row = max(highlighted_rows)
            self.dataChanged.emit(
                self.index(min_row, 0),
                self.index(max_row, self.columnCount() - 1)
            )
            self.rowsChanged.emit()

    def set_highlighted_paths(self, paths: List[str]):
        """
        Set the highlighted state for a list of paths, clearing all others.
        
        Args:
            paths (List[str]): List of image paths to highlight
        """
        # One pass over the visible rows. The view's selection runs through
        # here on every row a drag crosses, and the list scans this used to do
        # per path made selecting thousands of rows quadratic.
        wanted = set(paths)
        changed_rows = []
        for row, path in enumerate(self.filtered_paths):
            raster = self.raster_manager.get_raster(path)
            if raster is None:
                continue
            highlighted = path in wanted
            if raster.is_highlighted != highlighted:
                raster.set_highlighted(highlighted)
                changed_rows.append(row)

        # Emit a single update signal for all changed rows
        if changed_rows:
            self.dataChanged.emit(
                self.index(changed_rows[0], 0),
                self.index(changed_rows[-1], self.columnCount() - 1)
            )
            self.rowsChanged.emit()

    def clear_highlights_except(self, paths_to_keep: List[str]):
        """
        Clear highlights except for the given paths.
        
        Args:
            paths_to_keep (List[str]): Paths to keep highlighted
        """
        for path in self.get_highlighted_paths():
            if path not in paths_to_keep:
                self.highlight_path(path, False)

    def get_highlighted_paths(self) -> List[str]:
        """
        Get a list of all highlighted paths
        
        Returns:
            List[str]: List of highlighted image paths
        """
        highlighted_paths = []
        for path in self.filtered_paths:
            raster = self.raster_manager.get_raster(path)
            if raster and raster.is_highlighted:
                highlighted_paths.append(path)
        return highlighted_paths
        
    def set_filtered_paths(self, paths: List[str]):
        """
        Set the filtered paths to display in the model.
        
        Args:
            paths (List[str]): List of image paths to display
        """
        self.beginResetModel()
        self.filtered_paths = [p for p in paths
                               if self.raster_manager.has_image_path(p)]
        self.endResetModel()
        
    def get_path_at_row(self, row: int) -> Optional[str]:
        """
        Get the image path at the given row.
        
        Args:
            row (int): Row index
            
        Returns:
            str or None: Image path or None if invalid
        """
        if 0 <= row < len(self.filtered_paths):
            return self.filtered_paths[row]
        return None
        
    def get_row_for_path(self, path: str) -> int:
        """
        Get the row index for the given image path.
        
        Args:
            path (str): Image path
            
        Returns:
            int: Row index, or -1 if not found
        """
        try:
            return self.filtered_paths.index(path)
        except ValueError:
            return -1
            
    def set_selected_path(self, path: str):
        """
        Set the selected path and update the model.
        
        Args:
            path (str): Image path to select
        """
        # Get currently selected paths first
        selected_paths = []
        for p in self.filtered_paths:
            raster = self.raster_manager.get_raster(p)
            if raster and raster.is_selected:
                selected_paths.append(p)
        
        # Clear any previous selection
        for p in selected_paths:
            raster = self.raster_manager.get_raster(p)
            if raster:
                raster.set_selected(False)
                row = self.get_row_for_path(p)
                if row >= 0:
                    self.dataChanged.emit(
                        self.index(row, 0),
                        self.index(row, self.columnCount() - 1)
                    )
        
        # Set new selection
        raster = self.raster_manager.get_raster(path)
        if raster:
            # Only update if state is changing
            if not raster.is_selected:
                raster.set_selected(True)
                row = self.get_row_for_path(path)
                if row >= 0:
                    self.dataChanged.emit(
                        self.index(row, 0),
                        self.index(row, self.columnCount() - 1)
                    )
    
    def get_selected_path(self) -> Optional[str]:
        """
        Get the currently selected path.
        
        Returns:
            str or None: Selected path or None if no selection
        """
        for path in self.filtered_paths:
            raster = self.raster_manager.get_raster(path)
            if raster and raster.is_selected:
                return path
        return None
                
    def set_checkbox_state(self, path: str, state: bool) -> bool:
        """Set a raster's checkbox state, refresh its row, and report the change.

        Every checkbox write goes through here so the "Checked" filter has a
        single signal to watch. Returns False without emitting when the state is
        already correct, which stops repeated writes - re-viewing an image that
        is already checked, for instance - from kicking off a filter pass.

        Args:
            path (str): Image path whose checkbox is being set
            state (bool): The new checkbox state

        Returns:
            bool: True if the state actually changed
        """
        raster = self.raster_manager.get_raster(path)
        state = bool(state)
        if raster is None or raster.checkbox_state == state:
            return False

        raster.checkbox_state = state
        self.update_raster_data(path)
        self.checkboxStateChanged.emit(path, state)
        return True

    def set_task_mark(self, path: str, task: str, mark: Optional[str]) -> bool:
        """Mark an image complete or negative for one task, or clear it with None.

        The one place marks are written, so the row and the Marked filters
        always hear about it.

        Args:
            path (str): Image path being marked
            task (str): 'detect' or 'segment'
            mark (str | None): MARK_COMPLETE, MARK_NEGATIVE, or None

        Returns:
            bool: True if the mark actually changed
        """
        raster = self.raster_manager.get_raster(path)
        if raster is None or raster.task_marks.get(task) == mark:
            return False

        if mark is None:
            del raster.task_marks[task]
        else:
            raster.task_marks[task] = mark
        self.update_raster_data(path)
        self.taskMarkChanged.emit(path)
        return True

    def update_raster_data(self, path: str):
        """
        Update display for a specific raster.
        
        Args:
            path (str): Image path to update
        """
        row = self.get_row_for_path(path)
        if row >= 0:
            self.dataChanged.emit(
                self.index(row, 0),
                self.index(row, self.columnCount() - 1)
            )
            
    def on_raster_added(self, path: str):
        """Handler for when a raster is added to the manager."""
        # If we want to automatically add new rasters to filtered list:
        # if path not in self.filtered_paths:
        #     self.beginInsertRows(QModelIndex(), len(self.filtered_paths), len(self.filtered_paths))
        #     self.filtered_paths.append(path)
        #     self.endInsertRows()
        pass
        
    def on_raster_removed(self, path: str):
        """Handler for when a raster is removed from the manager."""
        row = self.get_row_for_path(path)
        if row >= 0:
            self.removing_rows = True
            try:
                self.beginRemoveRows(QModelIndex(), row, row)
                self.filtered_paths.remove(path)
                self.endRemoveRows()
            finally:
                self.removing_rows = False
            
    def on_raster_updated(self, path: str):
        """Handler for when a raster is updated in the manager."""
        self.update_raster_data(path)