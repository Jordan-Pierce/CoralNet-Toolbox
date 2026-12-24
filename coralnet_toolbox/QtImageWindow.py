import warnings

import os
from contextlib import contextmanager

import rasterio

from PyQt5.QtCore import Qt, pyqtSignal, QTimer, QPoint, QItemSelection, QItemSelectionModel, QEvent
from PyQt5.QtGui import QKeyEvent, QKeySequence, QStandardItem, QStandardItemModel
from PyQt5.QtWidgets import (QSizePolicy, QMessageBox, QWidget, QVBoxLayout, QLabel, 
                             QComboBox, QHBoxLayout, QTableView, QHeaderView, QApplication, 
                             QMenu, QPushButton, QStyle, QFormLayout, QFrame, 
                             QLineEdit, QFileDialog, QToolBar, QCheckBox, QToolTip)

from coralnet_toolbox.Rasters import RasterManager
from coralnet_toolbox.Rasters import ImageFilter
from coralnet_toolbox.Rasters import RasterTableModel
from coralnet_toolbox.Rasters import extracted_images
from coralnet_toolbox.Rasters.QtRaster import MARK_COMPLETE, MARK_NEGATIVE

from coralnet_toolbox.Z import ZImportDialog

from coralnet_toolbox.QtProgressBar import ProgressBar

from coralnet_toolbox.Icons import get_icon
from coralnet_toolbox import theme as app_theme
from coralnet_toolbox.utilities import show_status

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

# Fewer images than this are deleted too fast for a progress bar to be read
DELETE_PROGRESS_MIN = 25


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class NoArrowKeyTableView(QTableView):
    def __init__(self, image_window, parent=None):
        super().__init__(parent)
        self.image_window = image_window

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Up, Qt.Key_Down):
            event.ignore()
            return
        elif event.key() == Qt.Key_A and event.modifiers() & Qt.ControlModifier:
            self.image_window.highlight_all_rows(take_focus=False)
            return
        elif event.matches(QKeySequence.Copy):
            # Full paths of the highlighted rows, not Qt's default of the
            # current cell's text (just the file name)
            self.image_window.copy_highlighted_paths()
            return
        super().keyPressEvent(event)


class CheckableComboBox(QComboBox):
    """
    A custom QComboBox that displays checkable items in its dropdown list
    and stays open to allow for multiple selections.
    """
    # Signal to emit when the check state changes
    filterChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        
        # Use a non-editable QLineEdit to display selected items
        self.line_edit = QLineEdit(self)
        self.line_edit.setReadOnly(True)
        self.setLineEdit(self.line_edit)

        self.placeholder_text = "Select filters..."
        self.line_edit.setText(self.placeholder_text)
        
        # Flag to prevent recursive signal handling
        self._block_signals = False

        # Connect the itemChanged signal from the model
        self.model().itemChanged.connect(self.on_item_changed)
        
        # Install an event filter on the view's viewport
        # to prevent the popup from closing when an item is clicked.
        self.view().viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        """
        Event filter to keep the popup open and manually toggle checks.
        """
        if obj == self.view().viewport() and event.type() == event.MouseButtonRelease:
            # Check if the click was on a valid item index
            index = self.view().indexAt(event.pos())
            if index.isValid():
                
                # Get the item that was clicked
                item = self.model().itemFromIndex(index)
                if item:
                    # Find the current state and set the new, opposite state
                    state = item.checkState()
                    new_state = Qt.Checked if state == Qt.Unchecked else Qt.Unchecked
                    
                    # Manually set the new check state
                    # This will correctly trigger the on_item_changed signal
                    item.setCheckState(new_state)

                # We still return True to prevent the popup from closing
                # after the click.
                return True 
        
        # Pass on all other events
        return super().eventFilter(obj, event)

    def hidePopup(self):
        """
        Override hidePopup to update the display text when the popup closes.
        """
        self.update_display_text()
        super().hidePopup()
        
    def addItem(self, text):
        """Add a checkable item to the list."""
        super().addItem(text)
        
        # Get the QStandardItem we just added
        item = self.model().item(self.count() - 1)
        
        # Set it to be checkable
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Unchecked)

    def on_item_changed(self, item):
        """Handle when an item's check state is changed."""
        if self._block_signals:
            return  # Prevent recursion

        self._block_signals = True
        
        text = item.text()
        state = item.checkState()

        # --- Enforce Mutual Exclusivity ---
        # "Has Mask" implies annotations exist, so it also contradicts "No Annotations".
        if state == Qt.Checked:
            if text == "Has Annotations":
                self.uncheck_item("No Annotations")
            elif text == "Has Mask":
                self.uncheck_item("No Annotations")
            elif text == "Needs Review":
                self.uncheck_item("No Annotations")
            elif text == "No Annotations":
                self.uncheck_item("Has Annotations")
                self.uncheck_item("Has Mask")
                self.uncheck_item("Needs Review")
        # ----------------------------------

        # The line edit is the only thing telling the user what is being
        # filtered by, and it used to be refreshed only when the popup closed.
        # Anything that checks an item without opening the popup -- Active
        # Learning's Review Predictions, which applies "Needs Review" itself --
        # therefore filtered the list correctly while the control went on
        # displaying the previous filter, or "Select filters...".
        self.update_display_text()
        self.filterChanged.emit()
        self._block_signals = False

    def check_item(self, text):
        """Find an item by its text and check it.

        Setting the state goes through on_item_changed, so the mutual
        exclusivity rules apply and filterChanged is emitted, exactly as if the
        user had ticked it.
        """
        for i in range(self.count()):
            item = self.model().item(i)
            if item.text() == text and item.checkState() != Qt.Checked:
                item.setCheckState(Qt.Checked)
                return True
        return False

    def uncheck_item(self, text):
        """Find an item by its text and uncheck it."""
        for i in range(self.count()):
            item = self.model().item(i)
            if item.text() == text and item.checkState() == Qt.Checked:
                item.setCheckState(Qt.Unchecked)
                break

    def update_display_text(self):
        """Update the QLineEdit to show the currently checked items."""
        checked = self.get_checked_items()
        if not checked:
            self.line_edit.setText(self.placeholder_text)
        else:
            self.line_edit.setText(", ".join(checked))

    def get_checked_items(self):
        """Return a list of strings for all checked items."""
        checked = []
        for i in range(self.count()):
            item = self.model().item(i)
            if item.checkState() == Qt.Checked:
                checked.append(item.text())
        return checked


class SearchableCheckableComboBox(QComboBox):
    """
    An editable QComboBox whose dropdown holds checkable items.

    Typing narrows the dropdown to the items containing the text, and Enter
    checks the highlighted (or first) match. With items checked, the filter is
    those exact names, any of them; with none checked, the typed text is a
    substring filter, as the plain search bars were.
    """
    # Signal to emit when the search terms change
    filterChanged = pyqtSignal()

    # Keys the open dropdown keeps; everything else edits the search text
    VIEW_KEYS = (Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown,
                 Qt.Key_Home, Qt.Key_End, Qt.Key_Escape, Qt.Key_Tab, Qt.Key_Backtab)

    def __init__(self, placeholder_text, parent=None):
        super().__init__(parent)
        self.placeholder_text = placeholder_text

        # Flag to ignore signals from programmatic changes
        self._updating = False

        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        # The built-in inline completer rewrites the typed text; the dropdown
        # does the matching instead
        self.setCompleter(None)
        self.lineEdit().setClearButtonEnabled(True)
        self.lineEdit().textChanged.connect(self._on_text_changed)

        self.setModel(QStandardItemModel(self))
        self.model().itemChanged.connect(self._on_item_changed)

        # Line edit: Enter checks a match. View: clicks toggle checks without
        # closing, and typing is handed back to the line edit.
        self.lineEdit().installEventFilter(self)
        self.view().installEventFilter(self)
        self.view().viewport().installEventFilter(self)

        self._refresh_display()

    def eventFilter(self, obj, event):
        """Keep the dropdown open for checking and typing."""
        view = self.view()
        if obj is view.viewport() and event.type() == QEvent.MouseButtonRelease:
            index = view.indexAt(event.pos())
            if index.isValid():
                self._toggle_row(index.row())
                # Returning True keeps the popup open after the click
                return True

        elif obj is view and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                index = view.currentIndex()
                row = index.row() if index.isValid() and not view.isRowHidden(index.row()) else self._first_visible_row()
                if row >= 0:
                    self._toggle_row(row)
                return True
            if event.key() not in self.VIEW_KEYS:
                # The popup has focus, so typing would otherwise be lost
                QApplication.sendEvent(self.lineEdit(), event)
                return True

        elif obj is self.lineEdit() and event.type() == QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Return, Qt.Key_Enter):
                row = self._first_visible_row()
                if row >= 0:
                    self._toggle_row(row)
                return True
            if key == Qt.Key_Backspace and not self.lineEdit().text():
                # Backspace on an empty search drops the last checked item
                checked = self.get_checked_items()
                if checked:
                    self.set_item_checked(checked[-1], False)
                return True
            if key == Qt.Key_Down:
                self.showPopup()
                return True
            if key == Qt.Key_Up:
                # Stepping currentIndex would overwrite the search text
                return True

        # Pass on all other events
        return super().eventFilter(obj, event)

    def wheelEvent(self, event):
        """Ignore the wheel; stepping the current item would replace the search."""
        event.ignore()

    def showPopup(self):
        """Show the dropdown, narrowed to the current search text."""
        self._apply_row_filter(self.lineEdit().text())
        super().showPopup()

    def hidePopup(self):
        """Drop leftover search text once items are checked; it no longer filters."""
        super().hidePopup()
        if self.get_checked_items() and self.lineEdit().text():
            self.lineEdit().clear()

    def set_items(self, names):
        """
        Replace the items, keeping the checks and search text that still apply.

        Args:
            names (iterable): Item texts, in display order.
        """
        checked = set(self.get_checked_items())
        text = self.lineEdit().text()
        names = list(names)

        self._updating = True
        try:
            # A fresh model is one reset, not a signal per appended row
            model = QStandardItemModel(self)
            for name in names:
                item = QStandardItem(name)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if name in checked else Qt.Unchecked)
                model.appendRow(item)
            self.setModel(model)
            model.itemChanged.connect(self._on_item_changed)

            # setModel picks item 0 as current, which overwrites the edit text
            self.setCurrentIndex(-1)
            self.lineEdit().setText(text)
        finally:
            self._updating = False

        self._apply_row_filter(text)
        self._refresh_display()

        # A checked name that disappeared (e.g., a deleted label) no longer filters
        if checked - set(names):
            self.filterChanged.emit()

    def get_checked_items(self):
        """Return a list of strings for all checked items."""
        model = self.model()
        return [model.item(row).text() for row in range(model.rowCount())
                if model.item(row).checkState() == Qt.Checked]

    def set_item_checked(self, text, checked):
        """Find an item by its text and set its check state."""
        state = Qt.Checked if checked else Qt.Unchecked
        for item in self.model().findItems(text):
            if item.checkState() != state:
                item.setCheckState(state)

    def search_terms(self):
        """
        Return what to filter by: a frozenset of the checked names (exact
        match), or the typed text (substring match) when nothing is checked.
        """
        checked = self.get_checked_items()
        if checked:
            return frozenset(checked)
        return self.lineEdit().text()

    def _toggle_row(self, row):
        """Flip the check state of one row."""
        item = self.model().item(row)
        if item:
            item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)

    def _first_visible_row(self):
        """Return the first row the search text leaves visible, or -1."""
        for row in range(self.model().rowCount()):
            if not self.view().isRowHidden(row):
                return row
        return -1

    def _apply_row_filter(self, text):
        """Hide the dropdown rows that do not contain the search text."""
        needle = text.lower()
        model = self.model()
        view = self.view()
        for row in range(model.rowCount()):
            view.setRowHidden(row, bool(needle) and needle not in model.item(row).text().lower())

    def _on_text_changed(self, text):
        """Narrow the dropdown as the user types."""
        if self._updating:
            return
        self._apply_row_filter(text)
        if text and not self.view().isVisible():
            self.showPopup()
        # Typed text only filters while nothing is checked
        if not self.get_checked_items():
            self.filterChanged.emit()

    def _on_item_changed(self, item):
        """Handle when an item's check state is changed."""
        if self._updating:
            return
        self._refresh_display()
        self.filterChanged.emit()

    def _refresh_display(self):
        """Show the checked items in the empty line edit."""
        checked = self.get_checked_items()
        if checked:
            self.lineEdit().setPlaceholderText(f"{len(checked)} selected: {', '.join(checked)}")
        else:
            self.lineEdit().setPlaceholderText(self.placeholder_text)


class ImageWindow(QWidget):
    # Signals
    imageSelected = pyqtSignal(str)  # Path of selected image
    imageChanged = pyqtSignal()  # When image changes
    imageLoaded = pyqtSignal(str)  # When image is fully loaded
    filterChanged = pyqtSignal(int)  # Number of filtered images
    rasterAdded = pyqtSignal(str)  # Path of added raster
    rasterRemoved = pyqtSignal(str)  # Path of removed raster
    zChannelRemoved = pyqtSignal(str)  # Path of raster with removed z-channel

    def __init__(self, main_window):
        """Initialize the ImageWindow widget."""
        super().__init__()
        self.main_window = main_window
        self.annotation_window = main_window.annotation_window

        self.is_loading = False

        # Initialize managers and supporting objects
        self.raster_manager = RasterManager()
        self.image_filter = ImageFilter(self.raster_manager)
        self.selected_image_path = None
        self.hover_row = -1
        # Set while the table's selection and the highlights are being made to
        # match, so each side's change signal doesn't echo back to the other
        self._syncing_highlights = False

        # Connect manager signals
        self.raster_manager.rasterAdded.connect(self.on_raster_added)
        self.raster_manager.rasterRemoved.connect(self.on_raster_removed)
        self.raster_manager.rasterUpdated.connect(self.on_raster_updated)
        self.raster_manager.zChannelUpdated.connect(self.on_z_channel_updated)
        
        # Connect filter signals
        self.image_filter.filteringStarted.connect(self.on_filtering_started)
        self.image_filter.filteringFinished.connect(self.on_filtering_finished)
        
        # Setup UI components
        self.setup_ui()
        
        # Connect signals
        self.setup_signals()
        
        # Initialize timer and dialog flags
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.timeout.connect(self.filter_images)
        # Ask before deleting images; "Don't ask again" clears it for the session
        self.show_confirmation_dialog = True
        
    def setup_ui(self):
        """Set up the user interface. The payload is ONLY the table view now."""
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Instantiate the widgets so __init__ can connect signals
        self._init_filter_widgets()
        self._init_info_widgets()
        self._init_table_widget()
        self._init_action_widgets()
        
        # Build and add the payload (the table) to the main layout
        self.layout.addWidget(self.tableView)
        
        # Create the tooltip for previews
        self.preview_tooltip = ImagePreviewTooltip()

    def _init_filter_widgets(self):
        """Set up the filter section widgets without adding to main layout."""
        self.filter_content_widget = QWidget()
        self.filter_content_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.filter_layout = QVBoxLayout(self.filter_content_widget)
        self.filter_layout.setContentsMargins(4, 4, 4, 4) # Add slight padding for toolbar aesthetics
        
        self.search_layout = QFormLayout()
        self.search_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.search_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.search_layout.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.search_layout.setHorizontalSpacing(app_theme.scale_int(8))
        self.search_layout.setVerticalSpacing(app_theme.scale_int(6))
        self.filter_layout.addLayout(self.search_layout)

        # --- Setup Filter ComboBox ---
        self.filter_combo = CheckableComboBox(self)
        self.filter_combo.addItem("Highlighted")
        self.filter_combo.addItem("Checked")
        self.filter_combo.addItem("Image")
        self.filter_combo.addItem("Ortho")
        self.filter_combo.addItem("Video")
        self.filter_combo.addItem("Has Z-Channel")
        self.filter_combo.addItem("Has Predictions")
        self.filter_combo.addItem("Has Annotations")
        self.filter_combo.addItem("Has Mask")
        self.filter_combo.addItem("No Annotations")
        self.filter_combo.addItem("Needs Review")
        self.filter_combo.addItem("Marked Complete")
        self.filter_combo.addItem("Marked Negative")
        self.filter_combo.addItem("Validation")
        self.filter_combo.setCurrentIndex(-1)
        self.filter_combo.filterChanged.connect(self.schedule_filter)
        self.filter_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.filter_combo.setToolTip(
            "Filter images by type (Image, Ortho, Video), Z-channel presence,\n"
            "predictions, annotation status, mask presence, checked state, and\n"
            "highlight state.\n"
            "Select multiple filters to apply all criteria.\n"
            "Needs Review shows images carrying annotations nobody has confirmed yet,\n"
            "which is where model predictions land.\n"
            "Marked Complete and Marked Negative show images marked in Active Learning.\n"
            "Validation shows the images Active Learning scores rounds on.")

        # Setup filter/search controls
        self.search_layout.addRow("Filters:", self.filter_combo)

        # Setup image search
        self.search_bar_images = SearchableCheckableComboBox("Type to search images", self)
        self.search_bar_images.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.search_bar_images.filterChanged.connect(self.schedule_filter)
        self.search_bar_images.setToolTip(
            "Search for images by filename.\n"
            "Type to narrow the list, then check one or more images (Enter checks the\n"
            "top match).\n"
            "With images checked, shows any of them; with none checked, matches names\n"
            "containing the text.")
        self.search_layout.addRow("Search Images:", self.search_bar_images)

        # Setup label search
        self.search_bar_labels = SearchableCheckableComboBox("Type to search labels", self)
        self.search_bar_labels.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.search_bar_labels.filterChanged.connect(self.schedule_filter)
        self.search_bar_labels.setToolTip(
            "Search for images by annotation label name.\n"
            "Type to narrow the list, then check one or more labels (Enter checks the\n"
            "top match).\n"
            "With labels checked, shows images containing any of them; with none\n"
            "checked, matches labels containing the text.")
        self.search_layout.addRow("Search Labels:", self.search_bar_labels)

    def _init_info_widgets(self):
        """Instantiate info labels and home button."""
        home_button_size = app_theme.scale_int(26)
        self.home_button = QPushButton("", self)
        self.home_button.setToolTip("Center table on current image")
        self.home_button.setIcon(get_icon("home.svg"))  
        self.home_button.setFixedSize(home_button_size, home_button_size)
        self.home_button.setStyleSheet("padding: 0px; margin: 0px;")
        self.home_button.setIconSize(app_theme.scale_size(16))
        self.home_button.setFlat(True)    
        self.home_button.clicked.connect(self.center_table_on_current_image)

        self.current_image_index_label = QLabel("Current: None", self)
        self.current_image_index_label.setAlignment(Qt.AlignCenter)
        self.current_image_index_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.highlighted_count_label = QLabel("Highlighted: 0", self)
        self.highlighted_count_label.setAlignment(Qt.AlignCenter)
        self.highlighted_count_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.image_count_label = QLabel("Total: 0", self)
        self.image_count_label.setAlignment(Qt.AlignCenter)
        self.image_count_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _init_table_widget(self):
        """Instantiate and configure the central table view."""
        self.tableView = NoArrowKeyTableView(self)
        self.tableView.setSelectionBehavior(QTableView.SelectRows)
        self.tableView.setSelectionMode(QTableView.ExtendedSelection)
        self.tableView.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tableView.customContextMenuRequested.connect(self.show_context_menu)
        self.tableView.setMouseTracking(True)
        self.tableView.setWordWrap(False)
        self.tableView.setTextElideMode(Qt.ElideRight)
        self.tableView.viewport().installEventFilter(self)
        self.tableView.installEventFilter(self)
        
        self.table_model = RasterTableModel(self.raster_manager, self)
        self.tableView.setModel(self.table_model)
        self.table_model.checkboxStateChanged.connect(self.on_checkbox_state_changed)
        self.table_model.taskMarkChanged.connect(self.on_task_mark_changed)
        
        # Interactive on the fixed-content columns lets the user drag-resize
        # them; the Image column stays Stretch so it always absorbs whatever
        # space the others don't use — growing/shrinking a column reallocates
        # space within the table instead of growing the table itself.
        header = self.tableView.horizontalHeader()
        last_col = self.table_model.columnCount() - 1
        for col in range(self.table_model.columnCount()):
            if col == last_col:
                header.setSectionResizeMode(col, QHeaderView.Stretch)
            else:
                header.setSectionResizeMode(col, QHeaderView.Interactive)

        # Seed the fixed-content columns with the model's intended default
        # widths; the last column (-1 sentinel) is left to Stretch.
        for col, width in enumerate(self.table_model.column_widths):
            if width > 0:
                self.tableView.setColumnWidth(col, width)

        self.tableView.horizontalHeader().setStyleSheet(
            app_theme.scale_qss(
                """
            QHeaderView::section {
            background-color: %s;
            padding: 4px;
            border: 1px solid %s;
            color: %s;
            }
        """ % (app_theme.SURFACE_COLOR.name(), app_theme.SURFACE_BORDER_COLOR.name(), app_theme.TEXT_PRIMARY_COLOR.name()))
        )
        
        # The table's selection *is* the highlight. Qt's extended selection
        # handles click, Ctrl+click, Shift+click and drag; highlights set in
        # code (Ctrl+A, the context menu, other tools) are pushed back into the
        # selection, including after a filter rebuilds the rows.
        self.tableView.selectionModel().selectionChanged.connect(self._on_table_selection_changed)
        self.table_model.rowsChanged.connect(self._sync_selection_from_highlights)
        self.table_model.modelReset.connect(self._sync_selection_from_highlights)
        self.tableView.doubleClicked.connect(self.on_table_double_clicked)

    def _init_action_widgets(self):
        """Instantiate bulk action buttons. Replaced two buttons with a single toggle button."""
        self.toggle_highlight_button = QPushButton("Toggle Highlighted", self)
        self.toggle_highlight_button.setToolTip("Highlight all filtered images or unhighlight if all highlighted")
        self.toggle_highlight_button.clicked.connect(self.toggle_highlighted)
        # Disabled by default until there are filtered rows
        self.toggle_highlight_button.setEnabled(False)

    def trigger_highlight_all_shortcut(self):
        """Invoke the same Ctrl+A shortcut path used by the table view."""
        if not self.table_model.filtered_paths:
            return

        self.tableView.setFocus(Qt.ShortcutFocusReason)
        key_event = QKeyEvent(QEvent.KeyPress, Qt.Key_A, Qt.ControlModifier, "a")
        QApplication.sendEvent(self.tableView, key_event)

    def toggle_highlighted(self):
        """Toggle highlight state: highlight all if any unhighlighted, unhighlight all if all highlighted."""
        # No-op if there are no filtered paths
        filtered = getattr(self.table_model, 'filtered_paths', [])
        if not filtered:
            return

        # Use the model API to get currently highlighted paths
        try:
            highlighted = self.table_model.get_highlighted_paths()
        except Exception:
            highlighted = []

        # If all filtered rows are highlighted, unhighlight all; otherwise highlight all
        if highlighted and len(highlighted) == len(filtered):
            self.unhighlight_all_rows()
        else:
            self.highlight_all_rows(take_focus=True)

    def refresh_scaling(self):
        """Refresh scale-sensitive controls after the global UI scale changes."""
        home_button_size = app_theme.scale_int(26)
        self.home_button.setFixedSize(home_button_size, home_button_size)
        self.home_button.setStyleSheet("padding: 0px; margin: 0px;")
        self.home_button.setIconSize(app_theme.scale_size(16))
        self.tableView.horizontalHeader().setStyleSheet(
            app_theme.scale_qss(
                """
            QHeaderView::section {
            background-color: %s;
            padding: 4px;
            border: 1px solid %s;
            color: %s;
            }
        """ % (app_theme.SURFACE_COLOR.name(), app_theme.SURFACE_BORDER_COLOR.name(), app_theme.TEXT_PRIMARY_COLOR.name()))
        )
        
    # --- DOCK WRAPPER HOOKS ---

    def create_filter_toolbar(self) -> QToolBar:
        """Create the top toolbar containing the search and filter form."""
        toolbar = QToolBar("Image Filters")
        toolbar.setMovable(False)
        
        # Simply mount the entire filter widget into the toolbar
        self.filter_content_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        toolbar.addWidget(self.filter_content_widget)
        
        return toolbar

    def create_info_toolbar(self) -> QToolBar:
        """Create a toolbar for the table statistics and home button."""
        toolbar = QToolBar("Image Info")
        toolbar.setMovable(False)

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(app_theme.scale_int(6))

        layout.addWidget(self.home_button, 0)
        layout.addWidget(self.current_image_index_label, 1)
        layout.addWidget(self.highlighted_count_label, 1)
        layout.addWidget(self.image_count_label, 1)

        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        toolbar.addWidget(container)

        return toolbar

    def create_action_toolbar(self) -> QToolBar:
        """Create the bottom toolbar for bulk table actions."""
        toolbar = QToolBar("Image Actions")
        toolbar.setMovable(False)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # Use the new toggle button in place of separate highlight/unhighlight buttons
        if hasattr(self, 'toggle_highlight_button'):
            self.toggle_highlight_button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            layout.addWidget(self.toggle_highlight_button)

        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        toolbar.addWidget(container)

        return toolbar
        
    def setup_signals(self):
        """Set up signal connections."""
        # Connect annotation signals
        self.annotation_window.annotationCreated.connect(self.update_annotation_count)
        self.annotation_window.annotationDeleted.connect(self.update_annotation_count)
        # Update raster table and counts when annotation labels change
        self.annotation_window.annotationLabelChanged.connect(self.on_annotation_label_changed)
        self.annotation_window.annotationsLabelsChanged.connect(self.on_annotations_labels_changed)
        # An annotation being verified changes no label and creates nothing, so
        # none of the signals above fire for it -- and the raster's unverified
        # counters, which the Needs Review filter reads, went on holding what was
        # true before the user confirmed anything.
        self.annotation_window.annotationModified.connect(self.on_annotation_modified)
        
        # Connect our own signals
        self.imageLoaded.connect(self.on_image_loaded)
        self.filterChanged.connect(self.update_image_count_label)

    def on_annotation_label_changed(self, ann_id, new_label=None):
        """Handler called when a single annotation's label changes.

        Looks up the annotation's image path and refreshes annotation info
        for that raster so the table and tooltips update immediately.
        """
        try:
            # ann_id may be None or invalid; guard defensively
            if not ann_id:
                return
            annotation = self.annotation_window.annotations_dict.get(ann_id)
            if annotation and getattr(annotation, 'image_path', None):
                self.update_image_annotations(annotation.image_path)
                if "Needs Review" in self.filter_combo.get_checked_items():
                    self.schedule_filter()
        except Exception:
            pass

    def on_annotation_modified(self, ann_id):
        """Handler for a single annotation changing in place.

        Verification is the case that matters: it creates nothing, deletes
        nothing and changes no label, so without this the raster keeps the
        unverified count it had before, and an image the user has just finished
        reviewing stays in the Needs Review list describing work that is done.

        The re-filter is scheduled only while that filter is on, matching
        on_checkbox_state_changed -- rebuilding the table on every annotation
        edit would cost more than it tells anyone.
        """
        try:
            if not ann_id:
                return
            annotation = self.annotation_window.annotations_dict.get(ann_id)
            image_path = getattr(annotation, 'image_path', None) if annotation else None
            if not image_path:
                return
            self.update_image_annotations(image_path, update_counts=False)
            if "Needs Review" in self.filter_combo.get_checked_items():
                self.schedule_filter()
        except Exception:
            pass

    def on_annotations_labels_changed(self, changes):
        """Handler for multiple label changes.

        `changes` is expected to be a list of tuples: (annotation_id, old_label, new_label)
        We aggregate affected image paths and update them once each.

        Optimized: for large batches, avoid O(N) dict lookups to find affected image paths.
        Instead use the annotation_window's current_image_path directly (which covers the
        common case) and fall back to full iteration only for small batches.
        """
        try:
            if not changes:
                return

            _LARGE_BATCH = 2000
            images_to_update = set()

            if len(changes) > _LARGE_BATCH:
                # For large batches the changed annotations almost always all belong to
                # the current image (user selected all on canvas then relabeled).
                # Skip the O(N) dict-lookup loop and just update the current image.
                current_path = getattr(self.annotation_window, 'current_image_path', None)
                if current_path:
                    images_to_update.add(current_path)
                # Also check the first annotation in the list to catch cross-image cases
                # without iterating the whole list.
                try:
                    ann_id = changes[0][0]
                    annotation = self.annotation_window.annotations_dict.get(ann_id)
                    if annotation and getattr(annotation, 'image_path', None):
                        images_to_update.add(annotation.image_path)
                except Exception:
                    pass
            else:
                annotations_dict = self.annotation_window.annotations_dict
                for item in changes:
                    try:
                        ann_id = item[0]
                        annotation = annotations_dict.get(ann_id)
                        if annotation and getattr(annotation, 'image_path', None):
                            images_to_update.add(annotation.image_path)
                    except Exception:
                        continue

            # update_counts=False: skip per-image update_annotation_count call;
            # call it once below instead of once per image.
            for image_path in images_to_update:
                self.update_image_annotations(image_path, update_counts=False)

            # One consolidated annotation count refresh
            try:
                self.main_window.label_window.update_annotation_count()
            except Exception:
                pass

            if "Needs Review" in self.filter_combo.get_checked_items():
                self.schedule_filter()
        except Exception:
            pass
        
    def schedule_filter(self):
        """Schedule filtering after a short delay to avoid excessive updates."""
        self.search_timer.stop()
        self.search_timer.start(300)  # 300ms delay
        
    # Filter toggling removed; filters are always visible now.
        
    @contextmanager
    def busy_cursor(self):
        """Context manager for setting busy cursor."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()
            
    def show_error(self, title, message):
        """Show an error message dialog."""
        QMessageBox.warning(self, title, message)
            
    #
    # Event handlers and overrides
    #
    
    def eventFilter(self, source, event):
        """Event filter to track mouse movement over table rows and handle scrolling."""
        # If the table view hasn't been created yet, skip custom handling
        if not hasattr(self, 'tableView'):
            return super().eventFilter(source, event)

        # Handle wheel events on the table view to customize scrolling
        if source is self.tableView and event.type() == QEvent.Wheel:
            # Get the direction of the scroll
            delta = event.angleDelta().y()
            
            # Get the current vertical scrollbar
            vscroll = self.tableView.verticalScrollBar()
            current_value = vscroll.value()
            
            # Calculate new position based on single row scrolling
            if delta > 0:
                # Scroll up by one row
                vscroll.setValue(current_value - self.tableView.rowHeight(0))
            else:
                # Scroll down by one row
                vscroll.setValue(current_value + self.tableView.rowHeight(0))
                
            # Event has been handled
            return True
        
        # Handle mouse movement events for showing image previews
        if source is self.tableView.viewport():
            if event.type() == QEvent.Enter:
                # Mouse entered the table viewport
                pass
            elif event.type() == QEvent.ToolTip:
                # The preview and the row's tooltip are both tooltip windows, and
                # whichever opened last covers the other: hold the row's back
                # while Ctrl asks for the preview
                if (QApplication.keyboardModifiers() & Qt.ControlModifier
                        or self.preview_tooltip.isVisible()):
                    return True
            elif event.type() == QEvent.Leave:
                # Mouse left the table viewport
                self.hide_image_preview()
                self.hover_row = -1
            elif event.type() == QEvent.MouseMove:
                # Mouse moved within the table viewport
                pos = event.pos()
                index = self.tableView.indexAt(pos)
                row = index.row()
                
                if row != self.hover_row:
                    # Mouse moved to a different row
                    self.hide_image_preview()
                    self.hover_row = row
                    
                    # Only show preview if Ctrl is pressed
                    modifiers = QApplication.keyboardModifiers()
                    if (row >= 0 and row < len(self.table_model.filtered_paths)
                        and modifiers & Qt.ControlModifier):
                        # Show preview immediately
                        self.show_image_preview()
                else:
                    # If still on the same row, check if Ctrl was just pressed
                    modifiers = QApplication.keyboardModifiers()
                    if (row >= 0 and row < len(self.table_model.filtered_paths)
                        and modifiers & Qt.ControlModifier):
                        if not self.preview_tooltip.isVisible():
                            self.show_image_preview()
                    else:
                        self.hide_image_preview()
        
        return super().eventFilter(source, event)
        
    def closeEvent(self, event):
        """Handle the window close event."""
        self.hide_image_preview()
        QApplication.restoreOverrideCursor()
        super().closeEvent(event)
        
    def dragEnterEvent(self, event):
        """Ignore drag enter events."""
        event.ignore()

    def dropEvent(self, event):
        """Ignore drop events."""
        event.ignore()

    def dragMoveEvent(self, event):
        """Ignore drag move events."""
        event.ignore()
        
    def dragLeaveEvent(self, event):
        """Ignore drag leave events."""
        event.ignore()
        
    #
    # Signal handlers
    #
    
    def _on_table_selection_changed(self, selected=None, deselected=None):
        """The user changed the table's selection: highlight exactly those rows.

        Highlights used to be set by a mouse-press handler alone, so a drag --
        which Qt extends row by row in its own selection -- showed many rows
        selected while every action that reads highlights saw only the first.
        """
        # Mid-removal the model must not be written to; the removed row's
        # highlight goes with its raster anyway
        if self._syncing_highlights or self.table_model.removing_rows:
            return

        rows = sorted({index.row() for index in self.tableView.selectionModel().selectedRows()})
        paths = [path for path in map(self.table_model.get_path_at_row, rows) if path]

        self._syncing_highlights = True
        try:
            self.table_model.set_highlighted_paths(paths)
        finally:
            self._syncing_highlights = False
        self._on_highlights_changed()

    def _sync_selection_from_highlights(self):
        """Highlights were set in code: select exactly those rows in the table."""
        if self._syncing_highlights:
            return
        selection_model = self.tableView.selectionModel()
        if selection_model is None:
            return

        # One range per run of consecutive rows, not one per row
        selection = QItemSelection()
        last_column = self.table_model.columnCount() - 1
        highlighted = set(self.table_model.get_highlighted_paths())
        run_start = None
        for row, path in enumerate(self.table_model.filtered_paths + [None]):
            if path is not None and path in highlighted:
                if run_start is None:
                    run_start = row
            elif run_start is not None:
                selection.select(self.table_model.index(run_start, 0),
                                 self.table_model.index(row - 1, last_column))
                run_start = None

        self._syncing_highlights = True
        try:
            selection_model.select(selection, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        finally:
            self._syncing_highlights = False
        self._on_highlights_changed()

    def _on_highlights_changed(self):
        """Refresh what follows the highlighted rows."""
        self.update_highlighted_count_label()

        # If BatchInferenceDialog is open, push updated highlighted paths so
        # it can adjust video-related controls dynamically.
        try:
            if hasattr(self.main_window, 'batch_inference_dialog') and \
               self.main_window.batch_inference_dialog and \
               self.main_window.batch_inference_dialog.isVisible():
                highlighted = self.table_model.get_highlighted_paths()
                # Apply same VideoRaster filtering as open_batch_inference_dialog:
                # if mix of Rasters+VideoRasters, strip the VideoRasters
                video_hl = [p for p in highlighted
                            if (lambda r: r is not None and
                                getattr(r, 'raster_type', '') == 'VideoRaster')(
                                    self.raster_manager.get_raster(p))]
                raster_hl = [p for p in highlighted if p not in video_hl]
                if video_hl and raster_hl:
                    highlighted = raster_hl
                self.main_window.batch_inference_dialog.update_highlighted_images(highlighted)
        except Exception:
            # Swallow any errors coming from cross-widget signaling
            pass

    def on_table_double_clicked(self, index):
        """Handle double click on table view (selects image and loads it)."""
        if not index.isValid():
            return
            
        # Get the path at the clicked row
        path = self.table_model.get_path_at_row(index.row())
        if path:
            self.load_image_by_path(path)
        
    def on_raster_added(self, path):
        """Handler for when a raster is added."""
        self.rasterAdded.emit(path)
        self.update_search_bars()
        self.filter_images()
        
    def on_raster_removed(self, path):
        """Handler for when a raster is removed."""
        self.rasterRemoved.emit(path)
        self.update_search_bars()
        self.filter_images()
        
    def on_raster_updated(self, path):
        """Handler for when a raster is updated (scale, annotations, etc.)."""
        self.update_current_image_index_label()
    
    def on_z_channel_updated(self, path):
        """Handler for when a raster's z-channel is updated."""
        # If this raster is currently being displayed, refresh the z-channel visualization
        if path == self.annotation_window.current_image_path:
            self.annotation_window.refresh_z_channel_visualization()
            
            # Force status bar Z-value refresh at current mouse position
            # This ensures changes to z_nodata are immediately reflected
            if hasattr(self.annotation_window, 'update_z_value_at_mouse_position'):
                raster = self.raster_manager.get_raster(path)
                self.annotation_window.update_z_value_at_mouse_position(raster)
        
    def on_filtering_started(self):
        """Handler for when filtering starts."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        
    def on_filtering_finished(self, filtered_paths):
        """Handler for when filtering finishes."""
        # Update the table model with filtered paths
        self.table_model.set_filtered_paths(filtered_paths)
        
        # Update labels
        self.update_current_image_index_label()
        self.update_highlighted_count_label()  # Update highlighted count
        self.filterChanged.emit(len(filtered_paths))

        # Enable/disable the toggle highlight button based on whether there are filtered rows
        try:
            if hasattr(self, 'toggle_highlight_button'):
                self.toggle_highlight_button.setEnabled(bool(filtered_paths))
        except Exception:
            pass
        
        # Restore selection if possible
        if self.selected_image_path in filtered_paths:
            self.table_model.set_selected_path(self.selected_image_path)
            self.set_current_row_for_path(self.selected_image_path)
        elif filtered_paths and not self.selected_image_path:
            # Load the first image if none is selected
            self.load_first_filtered_image()
            
        QApplication.restoreOverrideCursor()
        
    def on_image_loaded(self, path):
        """Handler for when an image is loaded."""
        self.selected_image_path = path
        
    def on_toggle(self, new_state: bool):
        """
        Sets the checked state for all currently highlighted rows.

        Args:
            new_state (bool): The new state to set (True for checked, False for unchecked).
        """
        highlighted_paths = self.table_model.get_highlighted_paths()
        if not highlighted_paths:
            return

        for path in highlighted_paths:
            # The model owns the write so the "Checked" filter hears about it
            self.table_model.set_checkbox_state(path, new_state)

    def on_checkbox_state_changed(self, path: str, state: bool):
        """Re-filter when a checkbox changes while the "Checked" filter is on.

        Without this, rows the user just checked or unchecked would keep their
        old visibility until something else triggered a filter pass. Uses the
        debounced schedule so a bulk toggle over many rows costs one pass.

        Args:
            path (str): Image path whose checkbox changed
            state (bool): The new checkbox state
        """
        if "Checked" in self.filter_combo.get_checked_items():
            self.schedule_filter()

    def on_task_mark_changed(self, _path: str):
        """Re-filter when a mark changes while a Marked filter is on."""
        if any(name in self.filter_combo.get_checked_items() for name in self.MARK_FILTERS):
            self.schedule_filter()
            
    #
    # Public methods
    #
    
    def add_image(self, image_path):
        """
        Add an image to the window.
        
        Args:
            image_path (str): Path to the image
            
        Returns:
            bool: True if the image was added successfully, False otherwise
        """
        # Check if image is already loaded
        if self.raster_manager.has_image_path(image_path):
            return True
            
        try:
            # Add the raster to the manager
            result = self.raster_manager.add_raster(image_path)
            if not result:
                # The manager records why; without it this reports "failed" and
                # nothing the user can act on.
                raise ValueError(self.raster_manager.last_error or "Failed to load the image")
                
            # Immediately update filtered paths to include the new image
            # This ensures the image will be visible in the table right away
            if len(self.table_model.filtered_paths) == len(self.raster_manager.image_paths) - 1:
                # No filters are active, so efficiently add the new path to the model
                self.table_model.add_path(image_path)
            else:
                # Filters are active, so run filtering again
                self.filter_images()
                
            return True
                
        except Exception as e:
            self.show_error("Image Loading Error", 
                            f"Error loading image {os.path.basename(image_path)}:\n{str(e)}")
            return False
                
    @property
    def current_raster(self):
        """Get the currently selected Raster object."""
        if self.selected_image_path:
            return self.raster_manager.get_raster(self.selected_image_path)
        return None
        
    @property
    def filtered_count(self):
        """Get the count of filtered images."""
        return len(self.table_model.filtered_paths)
        
    def update_annotation_count(self, annotation_id):
        """
        Update annotation count when an annotation is created or deleted.
        
        Args:
            annotation_id: ID of the annotation
        """
        # Get the image path for the annotation
        if annotation_id in self.annotation_window.annotations_dict:
            # Get the image path from the annotation
            image_path = self.annotation_window.annotations_dict[annotation_id].image_path
        else:
            # It's already been deleted, so get the current image path
            image_path = self.annotation_window.current_image_path
            
        # Update the annotations for the raster
        self.update_image_annotations(image_path)
            
    def update_image_annotations(self, image_path, update_counts=True):
        """
        Update annotation information for a specific image.
        
        Args:
            image_path (str): Path to the image
            update_counts (bool): Whether to update the annotation counts in the label window
        """
        # For video virtual frame paths (e.g. video.mp4::frame_5), resolve to the
        # video path and aggregate annotations across all frames so the VideoRaster
        # row in the table shows the correct total count.
        if '::frame_' in image_path:
            video_path = image_path.rsplit('::frame_', 1)[0]
            prefix = video_path + '::frame_'
            all_annotations = []
            for key, anns in self.annotation_window.image_annotations_dict.items():
                if key.startswith(prefix):
                    all_annotations.extend(anns)
            self.raster_manager.update_annotation_info(video_path, all_annotations)
            self._add_video_mask_counts(video_path, prefix)
        else:
            # Check if this is a bare VideoRaster path (all frame annotations are stored
            # under virtual ::frame_ keys, so get_image_annotations() would return [] for
            # the bare path, which would reset the count to 0).
            raster = self.raster_manager.get_raster(image_path)
            if raster is not None and getattr(raster, 'raster_type', '') == 'VideoRaster':
                prefix = image_path + '::frame_'
                all_annotations = []
                for key, anns in self.annotation_window.image_annotations_dict.items():
                    if key.startswith(prefix):
                        all_annotations.extend(anns)
                self.raster_manager.update_annotation_info(image_path, all_annotations)
                self._add_video_mask_counts(image_path, prefix)
            else:
                annotations = self.annotation_window.get_image_annotations(image_path)
                self.raster_manager.update_annotation_info(image_path, annotations)

        # This raster's per-label counts just changed, so the Label Window's
        # count bars and tooltips are stale. Every path that changes those
        # counts comes through here -- batch adds from importers and project
        # open, batch inference, bulk deletes -- including the ones that emit
        # no per-annotation signal. The refresh is debounced, so a loop over
        # thousands of images still costs one recount.
        label_window = getattr(self.main_window, 'label_window', None)
        if label_window is not None:
            label_window.update_tooltips()

        if update_counts:
            self.main_window.label_window.update_annotation_count()
        
    def _add_video_mask_counts(self, video_path: str, prefix: str):
        """Add per-frame mask-annotation counts to a VideoRaster's annotation_count.

        update_annotation_info only knows about vector annotations and the shared
        raster-level mask.  Per-frame masks live on the VideoRaster itself, with
        annotation_window.batch_results_cache holding the derived display
        overlays.  Each frame that has a non-empty mask counts as +1.
        """
        try:
            import numpy as np
            raster = self.raster_manager.get_raster(video_path)
            if raster is None:
                return

            # The raster's own store is authoritative and, unlike the display
            # cache, is already populated for a project that was just reopened
            # and whose frames have not been displayed yet.
            masked_indices = set()
            try:
                masked_indices |= raster.get_frame_mask_indices()
            except AttributeError:
                pass  # not a VideoRaster

            cache = getattr(self.annotation_window, 'batch_results_cache', None) or {}
            for key, cached in cache.items():
                if not (isinstance(key, str) and key.startswith(prefix) and cached):
                    continue
                if not isinstance(cached, dict):
                    continue  # raw Ultralytics Results (detect/segment), not a mask
                has_content = False
                mask_arr = cached.get('mask_arr')
                if mask_arr is not None:
                    try:
                        has_content = bool(np.any(mask_arr))
                    except Exception:
                        has_content = cached.get('mask_qimage') is not None
                elif cached.get('mask_qimage') is not None:
                    has_content = True
                if has_content:
                    try:
                        masked_indices.add(int(key.rsplit('::frame_', 1)[1]))
                    except (ValueError, IndexError):
                        pass

            mask_frame_count = len(masked_indices)
            if mask_frame_count > 0:
                # update_annotation_info already counted the shared raster mask as 1
                # if has_mask_content is True.  Replace that with the per-frame count
                # so the number reflects actual annotated frames.
                shared_mask_counted = 1 if raster.has_mask_content else 0
                raster.annotation_count = (
                    raster.annotation_count - shared_mask_counted + mask_frame_count
                )
                raster.has_annotations = True
        except Exception:
            pass

    def update_current_image_annotations(self):
        """Update annotations for the currently selected image."""
        if self.selected_image_path:
            self.update_image_annotations(self.selected_image_path)
        
    def load_image_by_path(self, image_path, update=False):
        """
        Load an image by its path.
        
        Args:
            image_path (str): Path to the image
            update (bool): Whether to update the image even if it's already selected
        """
        if self.is_loading:
            return
            
        self.is_loading = True  # Set the lock
        
        try:
            # Validate path
            if not self.raster_manager.has_image_path(image_path):
                return
            
            # Check if already selected
            if image_path == self.selected_image_path and not update:
                return
            
            with self.busy_cursor():
                try:
                    # Unhighlight all rows
                    self.unhighlight_all_rows()
                    
                    # Mark as checked when viewed
                    self.table_model.set_checkbox_state(image_path, True)
                    
                    # Update selection
                    self.selected_image_path = image_path
                    self.table_model.set_selected_path(image_path)
                    self.set_current_row_for_path(image_path)
                    
                    # Update index label
                    self.update_current_image_index_label()
                    
                    # This single call now handles the staged load (low-res -> high-res)
                    # We pass the raster object directly to avoid a duplicate lookup
                    self.annotation_window.set_image(image_path)
                    
                    # Emit signals
                    self.imageSelected.emit(image_path)
                    self.imageChanged.emit()
                    self.imageLoaded.emit(image_path)
                    
                except Exception as e:
                    # If set_image fails, it will handle its own errors, 
                    # but we catch any other unexpected errors here.
                    self.show_error("Image Loading Error",
                                    f"Error loading image {os.path.basename(image_path)}:\n{str(e)}")
        
        finally:
            self.is_loading = False  # Release the lock

    def open_image(self, image_path):
        """Open an image from outside the Image window, as a table double-click would.

        Anything that changes the open image (the Explorer's Ctrl+Right-click,
        for one) must come through here or load_image_by_path rather than call
        annotation_window.set_image directly. set_image only swaps the canvas:
        the table's open row, selected_image_path and every imageLoaded /
        imageSelected listener (work areas, z-channel, scale) stay on the
        previous image, and double-clicking that previous image then does
        nothing because it still counts as open.

        Accepts a video frame path ('clip.mp4::frame_N'). The table row is the
        video, so that is what gets loaded; the frame is then shown on top.

        Args:
            image_path (str): Path to the image, or a video frame path
        """
        base_path = image_path.rsplit('::frame_', 1)[0] if '::frame_' in image_path else image_path
        self.load_image_by_path(base_path)
        if base_path != image_path and self.selected_image_path == base_path:
            self.annotation_window.set_image(image_path)

    def set_current_row_for_path(self, path):
        """
        Make the row for a given path the table's current row, without selecting it.

        The table's selection is the highlight, so selecting the open image's
        row here would highlight it. The open image is marked by the model
        instead (bold, green).

        Args:
            path (str): Path of the open image
        """
        row = self.table_model.get_row_for_path(path)
        selection_model = self.tableView.selectionModel()
        if row >= 0 and selection_model:
            selection_model.setCurrentIndex(self.table_model.index(row, 0), QItemSelectionModel.NoUpdate)

    def center_table_on_current_image(self):
        """Center the table view on the current image."""
        if not self.selected_image_path:
            return
            
        # Get the row index
        row = self.table_model.get_row_for_path(self.selected_image_path)
        if row >= 0:
            # Get the model index
            index = self.table_model.index(row, 0)
            
            # Scroll to the index
            self.tableView.scrollTo(index, QTableView.PositionAtCenter)
            
    # Filter name -> the Active Learning mark it asks for
    MARK_FILTERS = {"Marked Complete": MARK_COMPLETE, "Marked Negative": MARK_NEGATIVE}

    def active_learning_paths(self, checked_filters):
        """Images passing the Marked Complete, Marked Negative and Validation filters.

        None when none of them is on, so an empty set means that nothing passes.
        """
        marks = [mark for name, mark in self.MARK_FILTERS.items() if name in checked_filters]
        validation = "Validation" in checked_filters
        if not marks and not validation:
            return None

        if validation:
            # Imported on use: Active Learning imports this module's neighbours
            from coralnet_toolbox.MachineLearning.ActiveLearning.QtBase import round_split

        paths = set()
        for path in self.raster_manager.image_paths:
            raster = self.raster_manager.get_raster(path)
            if raster is None or not all(mark in raster.task_marks.values() for mark in marks):
                continue
            if validation and round_split(path, raster) != 'val':
                continue
            paths.add(path)
        return paths

    def filter_images(self, use_threading: bool = True):
        """Filter images based on current criteria."""
        # Get filter criteria
        # A frozenset of checked names (exact) or the typed text (substring)
        search_text = self.search_bar_images.search_terms()
        search_label = self.search_bar_labels.search_terms()
        
        # --- Get values from the new CheckableComboBox ---
        checked_filters = self.filter_combo.get_checked_items()
        
        highlighted_only = "Highlighted" in checked_filters
        raster_type_map = {
            "Image": "ImageRaster",
            "Ortho": "OrthoRaster",
            "Video": "VideoRaster",
        }
        allowed_raster_types = {
            raster_type_map[item] for item in checked_filters if item in raster_type_map
        }
        if not allowed_raster_types:
            allowed_raster_types = None

        require_z_channel = "Has Z-Channel" in checked_filters
        has_predictions = "Has Predictions" in checked_filters
        has_annotations = "Has Annotations" in checked_filters
        has_mask = "Has Mask" in checked_filters
        no_annotations = "No Annotations" in checked_filters
        require_checked = "Checked" in checked_filters
        needs_review = "Needs Review" in checked_filters
        # --- End new logic ---
        
        
        # Get highlighted paths if needed
        highlighted_paths = self.table_model.get_highlighted_paths() if highlighted_only else None
        
        # Run the filter (skip threading for initial import/load for speed)
        self.image_filter.filter_images(
            search_text=search_text,
            search_label=search_label,
            require_annotations=has_annotations,
            require_no_annotations=no_annotations,
            require_predictions=has_predictions,
            require_mask=has_mask,
            allowed_raster_types=allowed_raster_types,
            require_z_channel=require_z_channel,
            require_checked=require_checked,
            require_unverified=needs_review,
            selected_paths=highlighted_paths,
            use_threading=use_threading,
            allowed_paths=self.active_learning_paths(checked_filters)
        )
        
    def update_current_image_index_label(self):
        """Update the label showing current image index."""
        if self.selected_image_path:
            # Get the index in filtered paths
            row = self.table_model.get_row_for_path(self.selected_image_path)
            if row >= 0:
                # Show 1-based index
                self.current_image_index_label.setText(f"Current: {row + 1}")
                return
                
        # No valid selection
        self.current_image_index_label.setText("Current: None")
        
    def update_image_count_label(self, count=None):
        """
        Update the label showing total image count.
        
        Args:
            count (int): Count to display (optional)
        """
        if count is None:
            count = len(self.table_model.filtered_paths)
            
        self.image_count_label.setText(f"Total: {count}")
        
    def update_highlighted_count_label(self):
        """Update the label showing highlighted image count."""
        highlighted_paths = self.table_model.get_highlighted_paths()
        count = len(highlighted_paths)
        self.highlighted_count_label.setText(f"Highlighted: {count}")

    def show_image_preview(self):
        """Show image preview tooltip for the current hover row."""
        if self.hover_row < 0 or self.hover_row >= len(self.table_model.filtered_paths):
            return
            
        # Get the path and raster
        path = self.table_model.get_path_at_row(self.hover_row)
        if not path:
            return
            
        # Get the thumbnail
        pixmap = self.raster_manager.get_thumbnail(path, longest_edge=256)
        if not pixmap:
            return
            
        # Set image and show tooltip
        self.preview_tooltip.set_image(pixmap)
        
        # Position tooltip near the row
        visual_rect = self.tableView.visualRect(self.table_model.index(self.hover_row, 1))
        pos = self.tableView.viewport().mapToGlobal(
            QPoint(visual_rect.right(), visual_rect.center().y())
        )
        # A row tooltip already open would cover the preview
        QToolTip.hideText()
        self.preview_tooltip.show_at(pos)
        
    def hide_image_preview(self):
        """Hide the image preview tooltip."""
        self.preview_tooltip.hide()
        
    def update_search_bars(self):
        """Update items in the search bars, keeping checks and search text."""
        try:
            # Get image names
            image_names = set()
            for path in self.raster_manager.image_paths:
                raster = self.raster_manager.get_raster(path)
                if raster:
                    image_names.add(raster.basename)
                    
            # Get label names
            label_names = set()
            # Check if label_window exists in main_window
            if hasattr(self.main_window, 'label_window') and self.main_window.label_window is not None:
                for label in self.main_window.label_window.labels:
                    if hasattr(label, 'short_label_code'):
                        label_names.add(label.short_label_code)
            # Alternative location for labels might be in annotation_window
            elif hasattr(self.annotation_window, 'labels'):
                for label in self.annotation_window.labels:
                    if hasattr(label, 'short_label_code'):
                        label_names.add(label.short_label_code)
        except Exception as e:
            print(f"Error updating search bars: {str(e)}")
            return

        self.search_bar_images.set_items(sorted(image_names))
        self.search_bar_labels.set_items(sorted(label_names))

    def load_first_filtered_image(self):
        """Load the first image in the filtered list."""
        if not self.table_model.filtered_paths:
            return
            
        # Clear the scene first
        self.annotation_window.clear_scene()
        
        # Load the first image
        self.load_image_by_path(self.table_model.filtered_paths[0])
                    
    def cycle_previous_image(self):
        """Load the previous image in the filtered list."""
        if not self.selected_image_path or not self.table_model.filtered_paths:
            return
            
        # Get current index
        current_index = self.table_model.get_row_for_path(self.selected_image_path)
        if current_index < 0:
            return
            
        # Get previous index
        prev_index = (current_index - 1) % len(self.table_model.filtered_paths)
        
        # Load the previous image
        self.load_image_by_path(self.table_model.get_path_at_row(prev_index))
        
    def cycle_next_image(self):
        """Load the next image in the filtered list."""
        if not self.selected_image_path or not self.table_model.filtered_paths:
            return
            
        # Get current index
        current_index = self.table_model.get_row_for_path(self.selected_image_path)
        if current_index < 0:
            return
            
        # Get next index
        next_index = (current_index + 1) % len(self.table_model.filtered_paths)
        
        # Load the next image
        self.load_image_by_path(self.table_model.get_path_at_row(next_index))
        
    def highlight_all_rows(self, take_focus: bool = True):
        """Highlight all rows in the filtered view; the table's selection follows."""
        self.table_model.set_highlighted_paths(self.table_model.filtered_paths)

        if take_focus and self.table_model.filtered_paths:
            self.tableView.setFocus(Qt.OtherFocusReason)

    def copy_highlighted_paths(self):
        """Put the highlighted images' full paths on the clipboard, one per line.

        Converted to the platform's separators so they paste cleanly into a
        file browser or terminal; inside the app paths stay forward-slashed.
        """
        paths = self.table_model.get_highlighted_paths()
        if not paths:
            return
        QApplication.clipboard().setText("\n".join(os.path.normpath(p) for p in paths))
        noun = "path" if len(paths) == 1 else f"{len(paths)} paths"
        self._show_status(f"Copied {noun} to the clipboard.")

    def unhighlight_all_rows(self):
        """Clear all highlights; the table's selection follows."""
        self.table_model.clear_highlights()

        if self.selected_image_path:
            self.table_model.set_selected_path(self.selected_image_path)
            self.set_current_row_for_path(self.selected_image_path)

        # Update the highlighted count label
        self.update_highlighted_count_label()
        
    def show_context_menu(self, position):
        """
        Show the context menu for the table, including the toggle check state action.
        
        Args:
            position (QPoint): Position to show the menu
        """
        # Get the path corresponding to the right-clicked row
        index = self.tableView.indexAt(position)
        path_at_cursor = self.table_model.get_path_at_row(index.row()) if index.isValid() else None

        # Get the currently highlighted paths from the model
        highlighted_paths = self.table_model.get_highlighted_paths()

        # If the user right-clicked on a row that wasn't already highlighted,
        # then we assume they want to act on this row alone.
        if path_at_cursor and path_at_cursor not in highlighted_paths:
            self.table_model.set_highlighted_paths([path_at_cursor])
            highlighted_paths = [path_at_cursor]
        
        # If no rows are highlighted, do nothing.
        if not highlighted_paths:
            return

        context_menu = QMenu(self)
        count = len(highlighted_paths)
        
        # Add the check/uncheck action
        target_path = path_at_cursor if path_at_cursor is not None else (highlighted_paths[0] if highlighted_paths else None)
        raster_under_cursor = self.raster_manager.get_raster(target_path) if target_path is not None else None
        if raster_under_cursor:
            is_checked = raster_under_cursor.checkbox_state
            if is_checked:
                action_text = f"Uncheck {count} Highlighted Raster{'s' if count > 1 else ''}"
            else:
                action_text = f"Check {count} Highlighted Raster{'s' if count > 1 else ''}"
            toggle_check_action = context_menu.addAction(action_text)
            toggle_check_action.triggered.connect(lambda checked=False, state=not is_checked: self.on_toggle(state))

        context_menu.addSeparator()
        
        # Add batch inference action
        batch_inference_action = context_menu.addAction(
            f"Batch Inference ({count} Highlighted Raster{'s' if count > 1 else ''})"
        )
        batch_inference_action.triggered.connect(
            lambda: self.open_batch_inference_dialog(highlighted_paths)
        )
        
        context_menu.addSeparator()

        highlighted_rasters = [self.raster_manager.get_raster(path) for path in highlighted_paths]

        # Single VideoRaster: offer frame extraction (and annotation re-creation).
        _single_video = (count == 1 and highlighted_rasters[0] is not None and
                         getattr(highlighted_rasters[0], 'raster_type', '') == 'VideoRaster')
        if _single_video:
            extract_frames_action = context_menu.addAction("Extract Frames...")
            extract_frames_action.triggered.connect(
                lambda checked=False, p=highlighted_paths[0]: self._open_extract_frames_dialog(p)
            )
            context_menu.addSeparator()

        # Work Areas sub-menu (images and orthomosaics only)
        self._add_work_areas_menu(context_menu, highlighted_paths, highlighted_rasters)

        # Videos take neither a z-channel nor a feature map, so these sub-menus
        # count only the other rasters and are left out when there are none
        non_video = [r for r in highlighted_rasters
                     if r is not None and getattr(r, 'raster_type', '') != 'VideoRaster']

        # Create Z-Channel sub-menu
        if non_video:
            z_channel_menu = context_menu.addMenu("Z-Channel...")

            # Add import z-channel action
            import_z_channel_action = z_channel_menu.addAction(
                f"Import for {len(non_video)} Highlighted Raster{'s' if len(non_video) > 1 else ''}"
            )
            import_z_channel_action.triggered.connect(
                lambda: self.import_z_channel_highlighted_images()
            )

            # Add remove z-channel action, only when there is one to remove
            with_z_channel = [r for r in non_video if r.has_z_channel_metadata()]
            if with_z_channel:
                z_channel_menu.addSeparator()
                remove_z_channel_action = z_channel_menu.addAction(
                    f"Remove from {len(with_z_channel)} Highlighted Raster{'s' if len(with_z_channel) > 1 else ''}"
                )
                remove_z_channel_action.triggered.connect(
                    lambda: self.remove_z_channel_highlighted_images()
                )

        # Create Features sub-menu (Tier-1 dense feature maps), only when there is
        # one to remove. Checked without loading: has_feature_map() reads the map
        # from disk. A video is included here so a map it wrongly got can be removed.
        with_feature_map = [r for r in highlighted_rasters if r is not None and
                            (getattr(r, 'feature_map_path', None) or getattr(r, '_feature_map', None) is not None)]
        if with_feature_map:
            feature_menu = context_menu.addMenu("Features...")
            remove_feature_action = feature_menu.addAction(
                f"Remove from {len(with_feature_map)} Highlighted Raster{'s' if len(with_feature_map) > 1 else ''}"
            )
            remove_feature_action.triggered.connect(
                lambda: self.remove_feature_map_highlighted_images()
            )

        # Marking images complete or negative is Active Learning's (see
        # ActiveLearning/QtBase.py); this window only shows and filters by marks.

        context_menu.addSeparator()

        # Add delete actions
        delete_images_action = context_menu.addAction(
            f"Delete {count} Highlighted Raster{'s' if count > 1 else ''}\tDel"
        )
        delete_images_action.triggered.connect(lambda: self.delete_highlighted_images())
        delete_annotations_action = context_menu.addAction(
            f"Delete Annotations for {count} Highlighted Raster{'s' if count > 1 else ''}"
        )
        delete_annotations_action.triggered.connect(
            lambda: self.delete_highlighted_images_annotations()
        )

        context_menu.exec_(self.tableView.viewport().mapToGlobal(position))

    def _open_extract_frames_dialog(self, video_path: str):
        """Open the Extract Frames dialog pre-loaded with a VideoRaster.

        The dialog runs in video-raster mode: the video file is locked, the
        Keyframes selection mode is available, and the user may opt to re-create
        the video frames' annotations on the imported still images.
        """
        raster = self.raster_manager.get_raster(video_path)
        if raster is None or getattr(raster, 'raster_type', '') != 'VideoRaster':
            return
        from coralnet_toolbox.IO.QtImportFrames import ImportFrames
        dialog = ImportFrames(self.main_window, parent=self, video_raster=raster)
        dialog.exec_()

    def _add_work_areas_menu(self, context_menu, highlighted_paths, highlighted_rasters):
        """Add the Work Areas sub-menu when any highlighted raster is an image or orthomosaic.

        Extract is shown greyed out, with the reason in its label, when none of
        them can be extracted: Qt menus show no tooltips by default.
        """
        image_rasters = [r for r in highlighted_rasters if r is not None and
                         getattr(r, 'raster_type', '') in extracted_images.SOURCE_RASTER_TYPES]
        if not image_rasters:
            return

        work_areas_menu = context_menu.addMenu("Work Areas")

        reasons = [extracted_images.extraction_block_reason(r) for r in image_rasters]
        extractable = sum(1 for reason in reasons if reason is None)
        if extractable:
            label = f"Extract Work Areas ({extractable} Raster{'s' if extractable > 1 else ''})..."
        else:
            # The first reason that applies, most specific first
            reason = next(r for r in (extracted_images.REASON_ALREADY_EXTRACTED,
                                      extracted_images.REASON_EXTRACTED_IMAGE,
                                      extracted_images.REASON_NO_WORK_AREAS) if r in reasons)
            label = f"Extract Work Areas ({reason})"
        extract_action = work_areas_menu.addAction(label)
        extract_action.setEnabled(bool(extractable))
        extract_action.triggered.connect(
            lambda checked=False, paths=list(highlighted_paths): self._open_extract_work_areas_dialog(paths)
        )

        # Merge Back, Highlight and Unlink act on the sets the highlighted rows belong to
        sets = self._extracted_sets(highlighted_paths)
        if sets:
            work_areas_menu.addSeparator()

            # Merge Back takes a whole set, so one set at a time
            if len(sets) == 1:
                set_id, (parent_path, _) = next(iter(sets.items()))
                if parent_path in highlighted_paths:
                    merge_label = "Merge Back Work Area Images..."
                else:
                    merge_label = f"Merge Back Into {os.path.basename(parent_path)}..."
                merge_action = work_areas_menu.addAction(merge_label)
                merge_action.triggered.connect(
                    lambda checked=False, p=parent_path, s=set_id: self.merge_back_extracted_images(p, s)
                )
            else:
                merge_action = work_areas_menu.addAction(f"Merge Back ({len(sets)} sets, one at a time)")
                merge_action.setEnabled(False)

            highlight_action = work_areas_menu.addAction("Highlight Work Area Images")
            highlight_action.triggered.connect(
                lambda checked=False, paths=list(highlighted_paths): self.highlight_extracted_images(paths)
            )
            unlink_action = work_areas_menu.addAction("Unlink Work Area Images...")
            unlink_action.triggered.connect(
                lambda checked=False, paths=list(highlighted_paths): self.unlink_extracted_images(paths)
            )

    def _open_extract_work_areas_dialog(self, raster_paths):
        """Open Extract Work Areas for the highlighted rasters; it lists any it skips, and why."""
        from coralnet_toolbox.IO.QtExtractWorkAreas import ExtractWorkAreas
        dialog = ExtractWorkAreas(self.main_window, raster_paths, parent=self)
        dialog.exec_()

    def _extracted_sets(self, paths):
        """{set_id: (parent_path, record)} for the sets the given rasters are parents or images of."""
        sets = {}
        for path in paths:
            parent_path, record = extracted_images.find_set(self.raster_manager, path)
            if record is not None:
                sets[record['set_id']] = (parent_path, record)
        return sets

    def merge_back_extracted_images(self, parent_path, set_id):
        """Open Merge Back for one set of extracted images."""
        parent = self.raster_manager.get_raster(parent_path)
        record = next((r for r in getattr(parent, 'tile_sets', None) or [] if r['set_id'] == set_id), None)
        if record is None:
            return
        from coralnet_toolbox.IO.QtMergeBack import MergeBack
        dialog = MergeBack(self.main_window, parent_path, record, parent=self)
        dialog.exec_()

    def highlight_extracted_images(self, paths):
        """Highlight the extracted images of the sets the given rasters belong to."""
        tile_paths = []
        for _, record in self._extracted_sets(paths).values():
            tile_paths.extend(extracted_images.tile_paths_in_project(self.raster_manager, record))
        if tile_paths:
            self.table_model.set_highlighted_paths(list(dict.fromkeys(tile_paths)))
            self.update_highlighted_count_label()

    def unlink_extracted_images(self, paths):
        """Dissolve the sets the given rasters belong to, after confirming."""
        sets = self._extracted_sets(paths)
        if not sets:
            return

        image_count = sum(len(extracted_images.tile_paths_in_project(self.raster_manager, record))
                          for _, record in sets.values())
        parent_paths = [parent_path for parent_path, _ in sets.values()]
        parent_names = ", ".join(os.path.basename(path) for path in parent_paths)

        # What the parents return to: Active Learning never uses orthomosaics or
        # videos, only plain images, so an orthomosaic only goes back to Export
        image_names = [os.path.basename(path) for path in parent_paths
                       if getattr(self.raster_manager.get_raster(path), 'raster_type', '') == 'ImageRaster']
        ortho_names = [os.path.basename(path) for path in parent_paths
                       if os.path.basename(path) not in image_names]
        returns = []
        if image_names:
            returns.append(f"{', '.join(image_names)} will be used by Active Learning and Export again.")
        if ortho_names:
            returns.append(f"{', '.join(ortho_names)} will be included in Export again.")

        reply = QMessageBox.question(
            self,
            "Unlink Work Area Images",
            f"Unlink {image_count} Work Area Image{'s' if image_count != 1 else ''} from {parent_names}?\n\n"
            "They stay in the project as ordinary images, and their annotations are not changed. "
            + " ".join(returns),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        from coralnet_toolbox.Rasters.merge_back import TILE_DATA_KEYS
        with self.busy_cursor():
            for set_id, (parent_path, record) in sets.items():
                # Their annotations' record of where they were copied from means
                # nothing once the set is gone, and would mislead a later merge
                for tile_path in extracted_images.tile_paths_in_project(self.raster_manager, record):
                    for annotation in self.annotation_window.image_annotations_dict.get(tile_path, []):
                        if isinstance(getattr(annotation, 'data', None), dict):
                            for key in TILE_DATA_KEYS:
                                annotation.data.pop(key, None)
                for changed_path in extracted_images.unlink_set(self.raster_manager, parent_path, set_id):
                    self.raster_manager.rasterUpdated.emit(changed_path)
        self._show_status(f"Unlinked {image_count} Work Area Image{'s' if image_count != 1 else ''} "
                          f"from {parent_names}", 10000)

    def open_batch_inference_dialog(self, highlighted_image_paths):
        """
        Open the batch inference dialog with the highlighted images.

        Args:
            highlighted_image_paths (list): List of image paths to process
        """
        # Ensure images are highlighted
        if not highlighted_image_paths:
            QMessageBox.warning(
                self,
                "No Images Selected",
                "Please highlight one or more images before opening batch inference."
            )
            return

        # Classify highlighted paths into VideoRasters vs regular Rasters
        video_paths = []
        raster_paths = []
        for path in highlighted_image_paths:
            raster = self.raster_manager.get_raster(path)
            if raster is not None and getattr(raster, 'raster_type', '') == 'VideoRaster':
                video_paths.append(path)
            else:
                raster_paths.append(path)

        if video_paths and raster_paths:
            # Mixed selection: silently drop VideoRasters and proceed with Rasters only
            highlighted_image_paths = raster_paths
        elif video_paths and not raster_paths:
            # Only VideoRasters selected
            if len(video_paths) > 1:
                QMessageBox.warning(
                    self,
                    "Multiple Videos Selected",
                    "Only one video can be used with batch inference at a time."
                )
                return
            # Single VideoRaster — allow normally (highlighted_image_paths unchanged)
        
        # Check if any models are available
        batch_dialog = self.main_window.batch_inference_dialog
        batch_dialog.update_model_availability()
        
        if not batch_dialog.model_dialogs:
            QMessageBox.warning(
                self,
                "No Models Available",
                "Please load a model before opening batch inference."
            )
            return
        
        # Update the batch inference dialog with the highlighted images
        batch_dialog.highlighted_images = highlighted_image_paths
        # Show the dialog modelessly so users can change highlighted rows while it is open
        try:
            batch_dialog.setModal(False)
            batch_dialog.setWindowModality(Qt.NonModal)
            # Ensure the dialog stays on top of the main window while modeless
            batch_dialog.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        except Exception:
            pass

        # Refresh the dialog display to reflect the initial highlighted selection
        try:
            if hasattr(batch_dialog, 'inference_type_combo') and batch_dialog.inference_type_combo.currentText() == 'Tiled':
                batch_dialog.update_status_label_for_tiled()
            else:
                batch_dialog.update_status_label()
        except Exception:
            pass

        batch_dialog.show()
        batch_dialog.raise_()
        batch_dialog.activateWindow()

    def import_z_channel_highlighted_images(self):
        """Open file dialog and ZImportDialog to import z-channel files for highlighted images."""
        # Get all highlighted paths
        highlighted_paths = self.table_model.get_highlighted_paths()
        
        if not highlighted_paths:
            return

        # Videos cannot take a z-channel: one file would have to describe every
        # frame, and there is no per-frame z-channel to import it into. Drop
        # them here rather than in the dialog, so the file picker's filters are
        # built from the images that can actually receive one.
        video_paths = [
            path for path in highlighted_paths
            if getattr(self.raster_manager.get_raster(path), 'raster_type', None) == 'VideoRaster'
        ]
        if video_paths:
            highlighted_paths = [p for p in highlighted_paths if p not in set(video_paths)]

        if not highlighted_paths:
            QMessageBox.information(
                self,
                "No Eligible Rasters",
                f"Z-channels cannot be imported for videos, and all "
                f"{len(video_paths)} highlighted raster{'s are' if len(video_paths) > 1 else ' is'} "
                f"a video.\n\nHighlight at least one image or orthomosaic and try again."
            )
            return
        
        # Build intelligent filters based on image basenames
        image_basenames = [os.path.splitext(os.path.basename(path))[0] for path in highlighted_paths]
        unique_basenames = sorted(set(image_basenames))
        
        filter_strings = ["Image Files (*.tif *.tiff *.png *.bmp *.jp2 *.jpg *.jpeg)"]
        
        # Add a combined filter for all selected image basenames
        if unique_basenames:
            # Create a single filter that matches all selected basenames
            basename_patterns = " ".join([f"{bn}.*" for bn in unique_basenames])
            num_images = len(unique_basenames)
            filter_label = f"Selected Images ({num_images})" if num_images > 1 else f"{unique_basenames[0]} Files"
            filter_strings.append(f"{filter_label} ({basename_patterns})")
        
        filter_strings.append("All Files (*)")
        combined_filter = ";;".join(filter_strings)
        
        # Open file dialog to select z-channel files
        z_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Z-Channel Files",
            "",
            combined_filter
        )
        
        if not z_files:
            return
        
        # Create and show ZImportDialog with highlighted image paths and selected z-files
        # Sort both lists for consistent ordering
        image_paths = sorted(highlighted_paths)
        z_channel_files = sorted(z_files)
        
        # The import is launched from a selection of rasters, so their types are
        # already known -- hand them over so the dialog can prefill each row's
        # z-channel data type (elevation for orthomosaics, depth for images)
        # instead of making the user set every row by hand.
        raster_types = {}
        for path in image_paths:
            raster = self.raster_manager.get_raster(path)
            if raster is not None:
                raster_types[path] = getattr(raster, 'raster_type', None)

        if video_paths:
            count = len(video_paths)
            QMessageBox.information(
                self,
                "Videos Skipped",
                f"{count} highlighted video{'s were' if count > 1 else ' was'} skipped: "
                f"a z-channel applies to a single image, and there is no per-frame "
                f"z-channel for video.\n\nPairing the remaining "
                f"{len(image_paths)} raster{'s' if len(image_paths) > 1 else ''}."
            )

        # Create the pairing widget and keep a reference to prevent garbage collection
        self.pairing_widget = ZImportDialog(image_paths, z_channel_files, raster_types=raster_types)
        
        # Connect the mapping_confirmed signal to handle the confirmed mapping
        self.pairing_widget.mapping_confirmed.connect(self.on_z_channel_mapping_confirmed)
        
        # Show the widget
        self.pairing_widget.exec_()
    
    def on_z_channel_mapping_confirmed(self, mapping):
        """Handle confirmed z-channel mapping from ZImportDialog.
        
        Args:
            mapping (dict): {image_path: {"z_path": z_channel_path, "units": unit_str, "z_data_type": type_str}}
        """
        if not mapping:
            return
        
        successful_count = 0
        failed_count = 0
        failed_images = []
        
        # Show progress bar and set busy cursor
        QApplication.setOverrideCursor(Qt.WaitCursor)
        progress_bar = ProgressBar(self, title="Importing Z-Channels")
        progress_bar.show()
        progress_bar.start_progress(len(mapping))
        
        try:
            # Apply the z-channel to each raster
            for image_path, z_info in mapping.items():
                # Extract z_path, units, and z_data_type from mapping
                if isinstance(z_info, dict):
                    z_channel_path = z_info.get("z_path")
                    z_unit = z_info.get("units")
                    z_data_type = z_info.get("z_data_type")
                else:
                    # Fallback for old-style mappings (just paths)
                    z_channel_path = z_info
                    z_unit = None
                    z_data_type = None
                
                raster = self.raster_manager.get_raster(image_path)
                if raster:
                    try:
                        # Load z-channel from file with units and data type
                        success = raster.load_z_channel_from_file(
                            z_channel_path, 
                            z_unit=z_unit,
                            z_data_type=z_data_type
                        )
                        if success:
                            # Data type is now set during load_z_channel_from_file
                            # No automatic transformations - user specified the data type,
                            # so we trust the values are already in the correct format.
                            # Transformations and calibrations are done in ScaleTool.
                                    
                            successful_count += 1
                            # Note: load_z_channel_from_file -> add_z_channel automatically emits zChannelUpdated
                        else:
                            failed_count += 1
                            failed_images.append(os.path.basename(image_path))
                    except Exception as e:
                        failed_count += 1
                        failed_images.append(os.path.basename(image_path))
                        print(f"Exception loading z-channel for {image_path}: {str(e)}")
                
                # Update progress
                progress_bar.update_progress()
            
            # Show appropriate message based on results
            if failed_count > 0:
                # Show warning if there were any failures
                failed_list = "\n".join(f"  • {img}" for img in failed_images[:10])
                if len(failed_images) > 10:
                    failed_list += f"\n  ... and {len(failed_images) - 10} more"
                
                message = (
                    f"Z-Channel Import Results:\n\n"
                    f"✓ Successfully loaded: {successful_count}\n"
                    f"✗ Failed to load: {failed_count}\n\n"
                    f"Failed images:\n{failed_list}"
                )
                QMessageBox.warning(
                    self,
                    "Z-Channel Import - Partial Success",
                    message
                )
            elif successful_count > 0:
                # Show success message only if all loaded successfully
                QMessageBox.information(
                    self,
                    "Z-Channel Imported",
                    f"Z-channel imported for {successful_count} image{'s' if successful_count > 1 else ''}."
                )
        finally:
            # Restore cursor and close progress bar
            progress_bar.stop_progress()
            progress_bar.close()
            QApplication.restoreOverrideCursor()
        
    def remove_z_channel_highlighted_images(self):
        """Remove z-channel from the highlighted images."""
        # Only the highlighted rasters that have a z-channel to remove; videos never do
        highlighted_paths = []
        for path in self.table_model.get_highlighted_paths():
            raster = self.raster_manager.get_raster(path)
            if (raster is not None and getattr(raster, 'raster_type', '') != 'VideoRaster'
                    and raster.has_z_channel_metadata()):
                highlighted_paths.append(path)

        if not highlighted_paths:
            return

        # Confirm removal
        count = len(highlighted_paths)
        plural = 's' if count > 1 else ''
        reply = QMessageBox.question(
            self,
            "Confirm Z-Channel Removal",
            f"Are you sure you want to remove the z-channel from {count} raster{plural}?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Show progress bar and set busy cursor
            QApplication.setOverrideCursor(Qt.WaitCursor)
            progress_bar = ProgressBar(self, title="Removing Z-Channels")
            progress_bar.show()
            progress_bar.start_progress(len(highlighted_paths))
            
            try:
                # Remove z-channel from each raster
                for path in highlighted_paths:
                    raster = self.raster_manager.get_raster(path)
                    if raster:
                        raster.remove_z_channel()
                        # Emit signal to update UI
                        self.raster_manager.rasterUpdated.emit(path)
                        # Emit signal for z-channel removal
                        self.zChannelRemoved.emit(path)
                    
                    # Update progress
                    progress_bar.update_progress()
                
                # If current image is in the list, refresh the annotation window
                if self.selected_image_path in highlighted_paths:
                    self.annotation_window.update_scene()
                
                # Show success message
                QMessageBox.information(
                    self,
                    "Z-Channel Removed",
                    f"Z-channel removed from {count} image{plural}."
                )
            finally:
                # Restore cursor and close progress bar
                progress_bar.stop_progress()
                progress_bar.close()
                QApplication.restoreOverrideCursor()

    def remove_feature_map_highlighted_images(self):
        """Remove dense feature maps from the highlighted images."""
        highlighted_paths = self.table_model.get_highlighted_paths()

        if not highlighted_paths:
            return

        # Only act on rasters that actually have a feature map.
        targets = []
        for path in highlighted_paths:
            raster = self.raster_manager.get_raster(path)
            if raster is not None and getattr(raster, "has_feature_map", lambda: False)():
                targets.append((path, raster))

        if not targets:
            QMessageBox.information(
                self,
                "No Feature Maps",
                "None of the highlighted rasters have a feature map to remove.",
            )
            return

        count = len(targets)
        plural = 's' if count > 1 else ''
        reply = QMessageBox.question(
            self,
            "Confirm Feature Map Removal",
            f"Are you sure you want to remove the feature map from {count} raster{plural}?",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        progress_bar = ProgressBar(self, title="Removing Feature Maps")
        progress_bar.show()
        progress_bar.start_progress(count)

        try:
            for path, raster in targets:
                try:
                    raster.clear_feature_map()
                    self.raster_manager.rasterUpdated.emit(path)
                except Exception as e:
                    print(f"Failed to remove feature map for {path}: {e}")
                progress_bar.update_progress()

            QMessageBox.information(
                self,
                "Feature Maps Removed",
                f"Feature map removed from {count} raster{plural}."
            )
        finally:
            progress_bar.stop_progress()
            progress_bar.close()
            QApplication.restoreOverrideCursor()

    def delete_current_image(self, confirm: bool = True):
        """Delete the open image and move on to the next one (Alt+Delete)."""
        if self.selected_image_path:
            self.confirm_and_delete_images([self.selected_image_path], confirm=confirm)

    def delete_highlighted_images(self, confirm: bool = True):
        """Delete the highlighted images (Delete in the table, or its context menu)."""
        # Get all highlighted paths, the same way we do in filter_images
        highlighted_paths = self.table_model.get_highlighted_paths()
        if highlighted_paths:
            self.confirm_and_delete_images(highlighted_paths, confirm=confirm)

    def confirm_and_delete_images(self, image_paths, confirm: bool = True) -> bool:
        """Delete images from the project, asking first unless told not to.

        Files on disk are never touched.

        Args:
            image_paths (list): Paths to delete
            confirm (bool): Ask first, unless the user said not to this session

        Returns:
            bool: True if the images were deleted
        """
        image_paths = [path for path in image_paths if self.raster_manager.has_image_path(path)]
        if not image_paths:
            return False
        if confirm and self.show_confirmation_dialog and not self._confirm_image_deletion(image_paths):
            return False

        # Tools hold items in the open image's scene, which deleting it clears.
        # Deleting other images leaves the user's tool as it was.
        if self.selected_image_path in image_paths:
            self.main_window.untoggle_all_tools()
        self.delete_images(image_paths)
        self._show_status(f"Deleted {self._describe_images(image_paths)} from the project.")
        return True

    def _confirm_image_deletion(self, paths) -> bool:
        """Ask before deleting images. True to go ahead."""
        count = len(paths)
        plural = 's' if count > 1 else ''
        message = (f"Delete {count} raster{plural} from the project?\n"
                   "This will delete all associated annotations. Files on disk are not touched.")

        # Deleting a raster whose work areas were extracted leaves its images behind, unlinked
        parents = [path for path in paths
                   if extracted_images.has_active_set(self.raster_manager.get_raster(path))]
        if parents:
            message += (f"\n\n{len(parents)} of these {'has' if len(parents) == 1 else 'have'} Work Area "
                        "Images in this project. The Work Area Images stay, as ordinary images.")

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Question)
        msg_box.setWindowTitle("Confirm Image Deletion")
        msg_box.setText(message)
        msg_box.setInformativeText("Hold Shift with Delete or Alt+Delete to skip this question.")
        msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg_box.setDefaultButton(QMessageBox.Yes)
        checkbox = QCheckBox("Don't ask again this session")
        msg_box.setCheckBox(checkbox)

        if msg_box.exec_() != QMessageBox.Yes:
            return False
        if checkbox.isChecked():
            self.show_confirmation_dialog = False
        return True

    def _image_after_deletion(self, doomed):
        """The image to open in place of the open one, deleted along with ``doomed``.

        The one that moves up into its row, or the one above it when it was
        last, as a file browser does.
        """
        filtered = self.table_model.filtered_paths
        current_index = self.table_model.get_row_for_path(self.selected_image_path)
        if current_index < 0:
            # Current image is filtered out of the table; any survivor will do
            return next((p for p in filtered if p not in doomed), None)
        following = next((p for p in filtered[current_index + 1:] if p not in doomed), None)
        if following is not None:
            return following
        return next((p for p in reversed(filtered[:current_index]) if p not in doomed), None)

    @staticmethod
    def _describe_images(paths) -> str:
        """One image by name, more by count."""
        if len(paths) == 1:
            return os.path.basename(paths[0])
        return f"{len(paths)} images"

    def _show_status(self, message: str, msecs: int = 3000):
        """Post to the status bar, tolerating a window that has none yet."""
        show_status(self.main_window, message, msecs)

    def delete_highlighted_images_annotations(self):
        """Delete annotations for the highlighted images."""
        # Get all highlighted paths, the same way we do in filter_images
        highlighted_paths = self.table_model.get_highlighted_paths()
        
        if not highlighted_paths:
            return
            
        # Confirm deletion
        plural = 's' if len(highlighted_paths) > 1 else ''
        reply = QMessageBox.question(
            self,
            "Confirm Multiple Annotation Deletions",
            f"Are you sure you want to delete annotations for {len(highlighted_paths)} raster{plural}?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Untoggle tools
            self.main_window.untoggle_all_tools()
            # Temporarily disconnect annotation signals
            self.annotation_window.annotationCreated.disconnect(self.update_annotation_count)
            self.annotation_window.annotationDeleted.disconnect(self.update_annotation_count)
            
            try:
                # Show progress
                progress_bar = ProgressBar(self, title="Deleting Annotations")
                progress_bar.show()
                progress_bar.start_progress(len(highlighted_paths))
                
                # Delete annotations
                for path in highlighted_paths:
                    # Delete the annotations
                    self.annotation_window.delete_image_annotations(path)
                    
                    # Update the raster
                    self.update_image_annotations(path)
                    
                    # Update progress
                    progress_bar.update_progress()
                    
            finally:
                # Restore signals
                self.annotation_window.annotationCreated.connect(self.update_annotation_count)
                self.annotation_window.annotationDeleted.connect(self.update_annotation_count)

                # Refresh video tick marks in case any deleted path was a video
                try:
                    self.annotation_window._update_video_annotation_marks()
                except Exception:
                    pass

                # Close progress bar
                if 'progress_bar' in locals() and progress_bar:
                    progress_bar.stop_progress()
                    progress_bar.close()
                    
            # Reapply filters
            self.filter_images()
                
    def delete_images(self, image_paths):
        """
        Delete multiple images and their annotations, without asking.

        confirm_and_delete_images() asks first. Files on disk are never touched.

        Args:
            image_paths (list): List of paths to delete
        """
        # Make sure paths are valid
        image_paths = [path for path in image_paths
                       if self.raster_manager.has_image_path(path)]
        if not image_paths:
            return
            
        # Check if current image is being deleted
        is_current_deleted = self.selected_image_path in image_paths
        
        # Determine next image to select. This used to take the first surviving
        # row at or above the current one, which was always the top of the list.
        next_image = None
        if is_current_deleted and self.table_model.filtered_paths:
            next_image = self._image_after_deletion(set(image_paths))

        # Show progress. Not for a few: they go by too fast to read, and a modal
        # bar flashing up on every Alt+Delete only slows a run of them down.
        with self.busy_cursor():
            progress_bar = None
            if len(image_paths) >= DELETE_PROGRESS_MIN:
                progress_bar = ProgressBar(self, title="Deleting Images")
                progress_bar.show()
                progress_bar.start_progress(len(image_paths))
            
            # Temporarily disconnect raster manager signals to avoid triggering filters on each removal
            self.raster_manager.rasterAdded.disconnect(self.on_raster_added)
            self.raster_manager.rasterRemoved.disconnect(self.on_raster_removed)
            
            try:
                # Delete each image
                for path in image_paths:
                    # Remove from annotation window
                    self.annotation_window.delete_image(path)
                    
                    # Remove from raster manager
                    self.raster_manager.remove_raster(path, collect_garbage=False)
                    
                    # Update progress
                    if progress_bar is not None:
                        progress_bar.update_progress()

                # No gc.collect() here: cleanup() already closed the dataset and
                # dropped the pixel, mask and z buffers, so a full collection only
                # reclaimed small cycles, and cost ~0.2 s or more per delete.

                # Update UI
                if next_image:
                    self.load_image_by_path(next_image)
                elif is_current_deleted or not self.raster_manager.image_paths:
                    # Nothing left in the table to open in its place. Left
                    # set, the path would point at an image that is gone.
                    self.selected_image_path = None
                    self.annotation_window.clear_scene()

                self.update_search_bars()
                self.update_image_count_label(len(self.table_model.filtered_paths))
                self.update_current_image_index_label()
                self.update_highlighted_count_label()
                    
            finally:
                # Restore signals
                self.raster_manager.rasterAdded.connect(self.on_raster_added)
                self.raster_manager.rasterRemoved.connect(self.on_raster_removed)

                # Close progress bar
                if progress_bar is not None:
                    progress_bar.stop_progress()
                    progress_bar.close()


class ImagePreviewTooltip(QFrame):
    """
    A custom tooltip widget that displays an image preview and information text.
    """
    def __init__(self, parent=None):
        """Initialize the ImagePreviewTooltip."""
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        
        # Configure appearance
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Raised)
        self.setStyleSheet(
            app_theme.scale_qss(
                """
            QFrame {
                background-color: %s;
                border: 1px solid %s;
                border-radius: 6px;
                color: %s;
            }
        """ % (app_theme.SURFACE_COLOR.name(), app_theme.SURFACE_BORDER_COLOR.name(), app_theme.TEXT_PRIMARY_COLOR.name()))
        )
        
        # Create layout
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(8, 8, 8, 8)
        self.layout.setSpacing(4)  # Add spacing between elements
        
        # Create image label
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(64, 64)
        self.layout.addWidget(self.image_label)
        
        # Initially hidden
        self.hide()
        
    def set_image(self, pixmap):
        """
        Set the preview image.
        
        Args:
            pixmap (QPixmap): Image to display
        """
        if pixmap and not pixmap.isNull():
            self.image_label.setPixmap(pixmap)
            
            # Adjust widget size based on the pixmap
            size = pixmap.size()
            self.image_label.setMinimumSize(size)
            self.image_label.setMaximumSize(size)
        
            # Ensure proper sizing
            self.adjustSize()
        else:
            self.hide()
            
    def show_at(self, global_pos):
        """Position and show the tooltip at the specified global position."""
        # Position tooltip to bottom-right of cursor
        x, y = global_pos.x() + 15, global_pos.y() + 15

        # Get the screen that contains the cursor position
        screen = QApplication.screenAt(global_pos)
        if not screen:
            screen = QApplication.primaryScreen()

        # Get screen geometry and tooltip size
        screen_rect = screen.geometry()
        tooltip_size = self.sizeHint()

        # Adjust position to stay on screen
        if x + tooltip_size.width() > screen_rect.right():
            x = global_pos.x() - tooltip_size.width() - 15
        if y + tooltip_size.height() > screen_rect.bottom():
            y = global_pos.y() - tooltip_size.height() - 15

        # Set position and show
        self.move(x, y)
        self.show()
