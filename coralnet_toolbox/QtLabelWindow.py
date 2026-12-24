import re
import html
import math
import uuid
import random
from contextlib import contextmanager

from PyQt5.QtCore import QMimeData, QTimer, Qt, pyqtSignal, QRectF, pyqtProperty, QEvent, QPoint
from PyQt5.QtGui import (QColor, QPainter, QPen, QBrush, QFontMetrics, QLinearGradient, QDrag, qGray)
from PyQt5.QtWidgets import (QSizePolicy, QMessageBox, QCheckBox, QToolButton, QWidget, QHBoxLayout,
                             QVBoxLayout, QColorDialog, QLineEdit, QDialog,
                             QPushButton, QApplication, QScrollArea,
                             QGraphicsDropShadowEffect, QGraphicsOpacityEffect, QToolBar,
                             QListWidget, QListWidgetItem, QComboBox, QLabel,
                             QMenu, QActionGroup, QToolTip, QFrame, QGridLayout)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.Icons import get_icon, get_window_icon
from coralnet_toolbox import theme as app_theme

# Theme tokens (moved here from coralnet_toolbox/theme.py)
# Colors
BACKGROUND = app_theme.BACKGROUND_COLOR
SURFACE = app_theme.SURFACE_COLOR
PRIMARY = app_theme.ACCENT_COLOR
TEXT_PRIMARY = app_theme.TEXT_PRIMARY_COLOR
TEXT_SECONDARY = app_theme.TEXT_SECONDARY_COLOR
BORDER = app_theme.SURFACE_BORDER_COLOR
FIELD_STYLE = f"background-color: {SURFACE.name()}; color: {TEXT_PRIMARY.name()}; border: 1px solid {BORDER.name()}; border-radius: 4px; padding: 3px 6px;"
FIELD_STYLE_EDITABLE = f"background-color: {app_theme.SURFACE_ELEVATED_COLOR.name()}; color: {TEXT_PRIMARY.name()}; border: 1px solid {PRIMARY.name()}; border-radius: 4px; padding: 3px 6px;"

# Shadow / elevation
SHADOW_COLOR = QColor(0, 0, 0, 80)
ELEVATION_BLUR = 8
ELEVATION_OFFSET = (2, 2)

# Sizes
LABEL_HEIGHT = 34
SWATCH_SIZE = 14
SWATCH_RADIUS = 4
LABEL_SPACING = 6

# Active-label emphasis: while a label is active it glows, sits a little wider
# with a gap above and below, and every other label fades back
EMPHASIS_NORMAL = "normal"
EMPHASIS_ACTIVE = "active"
EMPHASIS_DIMMED = "dimmed"
ACTIVE_GLOW_BLUR = 22
ACTIVE_GLOW_ALPHA = 230
ACTIVE_GAP = 4
DIMMED_OPACITY = 0.55

# Count bars: the Label rows double as a per-label histogram
COUNT_SCOPE_IMAGE = "image"
COUNT_SCOPE_PROJECT = "project"
COUNT_SCOPE_NAMES = {COUNT_SCOPE_IMAGE: "Current Image", COUNT_SCOPE_PROJECT: "Whole Project"}
BAR_TRACK = app_theme.SURFACE_COLOR
# Counts are refreshed this long after the last change, so a burst of changes
# (an import, a batch delete, dragging an annotation) costs one recount
COUNT_REFRESH_DEBOUNCE_MS = 150

# Field guide: holding Ctrl over a label shows crops of annotations carrying it
FIELD_GUIDE_EXAMPLES = 4
FIELD_GUIDE_COLUMNS = 2
FIELD_GUIDE_TILE = 128
# Crops not made yet cost a read from their image, so only try this many
FIELD_GUIDE_MAX_READS = 8

# The app stylesheet styles QPushButton but leaves QToolButton flat, and a menu
# button has to be a QToolButton -- so match the neighbouring push buttons here.
COUNT_BUTTON_STYLE = f"""
QToolButton {{
    background-color: {SURFACE.name()};
    border: 1px solid #2e3348;
    border-radius: 5px;
    padding: 5px 18px 5px 8px;
}}
QToolButton:hover {{
    background-color: {app_theme.SURFACE_ELEVATED_COLOR.name()};
    border-color: #3d5aad;
}}
QToolButton:checked {{
    background-color: {app_theme.ACCENT_SOFT_COLOR.name()};
    border-color: {PRIMARY.name()};
}}
QToolButton::menu-button {{
    border: none;
    width: 14px;
}}
QToolButton::menu-arrow {{
    image: url("{app_theme.SPINBOX_DOWN_ARROW_ICON}");
    width: 8px;
    height: 8px;
}}
"""


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


@contextmanager
def busy_cursor():
    """Show the wait cursor for the duration of a block, restoring it even if an error is raised."""
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def _paint_selection_ring(painter, rect):
    """Outline a selected label: a dark outer line and a white inner one, so it reads on any label colour."""
    painter.setBrush(Qt.NoBrush)
    pen = QPen(QColor(0, 0, 0, 200))
    pen.setWidthF(1.0)
    painter.setPen(pen)
    painter.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))
    pen = QPen(QColor(app_theme.TEXT_BRIGHT_COLOR))
    pen.setWidthF(2.0)
    painter.setPen(pen)
    painter.drawRect(rect.adjusted(2, 2, -2, -2))


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class LabelDisplay(QWidget):
    """A widget responsible for the visual rendering and interaction of a label."""
    selected = pyqtSignal()  # Signal to emit when this display part is selected

    def __init__(self, label_instance, parent=None):
        super().__init__(parent)
        self.label = label_instance  # Reference back to the main Label container
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)  # Ensure hover events are captured accurately

    def enterEvent(self, event):
        """Handle mouse entering the widget."""
        self.label.is_hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        """Handle mouse leaving the widget."""
        self.label.is_hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        """Handle mouse press events for selection."""
        # We only care about left-clicks for selection here
        if event.button() == Qt.LeftButton:
            self.selected.emit()
        # Right-clicks are now handled by the main Label widget for drag-and-drop
        super().mousePressEvent(event)
        
    def paintEvent(self, event):
        """Paint the label widget with a modern look and feel."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        if self.label.count_bar is not None:
            self._paint_count_bar(painter, rect)
            return

        selected = self.label.is_selected

        # --- 1. Background Gradient (lifted when selected) ---
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        base_color = QColor(self.label.color)
        if selected:
            gradient.setColorAt(0, base_color.lighter(135))
            gradient.setColorAt(1, base_color.lighter(115))
        elif self.label.is_hovered:
            gradient.setColorAt(0, base_color.lighter(130))
            gradient.setColorAt(1, base_color.lighter(110))
        else:
            gradient.setColorAt(0, base_color.lighter(115))
            gradient.setColorAt(1, base_color)
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.NoPen)
        painter.drawRect(rect)

        # --- 1.5 Left accent bar for identity (the lifted fill replaces it when selected) ---
        accent_width = 6
        if not selected:
            accent_rect = QRectF(rect.left(), rect.top(), accent_width, rect.height())
            painter.setBrush(QBrush(QColor(self.label.color)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(accent_rect, 3, 3)

        # --- 2. Selection ring ---
        if selected:
            _paint_selection_ring(painter, rect)

        # --- 3. Dynamic Text Color ---
        r, g, b, _ = base_color.getRgb()
        luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        text_color = Qt.black if luminance > 0.5 else Qt.white
        painter.setPen(QPen(text_color))

        # --- 4. Draw Text (avoid the accent area; bold when selected) ---
        font = painter.font()
        font.setBold(selected)
        painter.setFont(font)
        font_metrics = QFontMetrics(painter.font())
        text_rect = rect.adjusted(accent_width + 6, 0, -6, 0)
        truncated_text = font_metrics.elidedText(self.label.short_label_code, Qt.ElideRight, int(text_rect.width() - 10))
        painter.setPen(QPen(text_color))
        painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, truncated_text)

    def _paint_count_bar(self, painter, rect):
        """Paint the row as a bar, filled to the fraction the Label Window worked out for it.

        The label at the top of the distribution fills the whole row and so
        looks exactly like the plain label; every other row is the same label,
        cut short. The colour accent always survives, even at zero, so a row
        never loses its identity.
        """
        count, fraction = self.label.count_bar
        base_color = QColor(self.label.color)
        accent_width = 6

        # --- 1. Track: the full row, so every bar is measured against the same width ---
        track = QColor(BAR_TRACK)
        if self.label.is_selected:
            # Tint the track, or a short bar's selection would be a few pixels wide
            track = QColor(
                int(track.red() * 0.75 + base_color.red() * 0.25),
                int(track.green() * 0.75 + base_color.green() * 0.25),
                int(track.blue() * 0.75 + base_color.blue() * 0.25),
            )
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(track))
        painter.drawRect(rect)

        # --- 2. Fill, never narrower than the accent so a nonzero count is visible ---
        fill_width = rect.width() * max(0.0, min(1.0, fraction))
        if count > 0:
            fill_width = max(fill_width, accent_width + 3)
        else:
            fill_width = accent_width
        fill_rect = QRectF(rect.left(), rect.top(), fill_width, rect.height())

        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        if self.label.is_hovered:
            gradient.setColorAt(0, base_color.lighter(130))
            gradient.setColorAt(1, base_color.lighter(110))
        else:
            gradient.setColorAt(0, base_color.lighter(115))
            gradient.setColorAt(1, base_color)
        painter.setBrush(QBrush(gradient))
        painter.drawRect(fill_rect)

        if self.label.is_selected:
            _paint_selection_ring(painter, rect)

        # --- 3. Name on the left, count on the right (bold when selected) ---
        font = painter.font()
        font.setBold(self.label.is_selected)
        painter.setFont(font)
        font_metrics = QFontMetrics(painter.font())
        padding = 6
        count_text = f"{count:,}"
        count_width = font_metrics.horizontalAdvance(count_text)
        count_rect = QRectF(rect.right() - padding - count_width, rect.top(), count_width, rect.height())
        name_rect = rect.adjusted(accent_width + padding, 0, -(count_width + 2 * padding), 0)
        name = font_metrics.elidedText(self.label.short_label_code, Qt.ElideRight, int(max(0, name_rect.width())))

        # The text is drawn twice, clipped once to the fill and once to the
        # track, because the fill edge can land anywhere -- including through
        # the middle of a word -- and each side needs its own contrast.
        r, g, b, _ = base_color.getRgb()
        luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        on_fill = QColor(Qt.black) if luminance > 0.5 else QColor(Qt.white)
        on_track = QColor(TEXT_PRIMARY if count > 0 else TEXT_SECONDARY)
        track_rect = QRectF(fill_rect.right(), rect.top(), rect.right() - fill_rect.right(), rect.height())

        for clip, color in ((fill_rect, on_fill), (track_rect, on_track)):
            if clip.width() <= 0:
                continue
            painter.save()
            painter.setClipRect(clip)
            painter.setPen(QPen(color))
            painter.drawText(name_rect, Qt.AlignVCenter | Qt.AlignLeft, name)
            painter.drawText(count_rect, Qt.AlignVCenter | Qt.AlignRight, count_text)
            painter.restore()


class Label(QWidget):
    colorChanged = pyqtSignal(QColor)
    selected = pyqtSignal(object)
    label_deleted = pyqtSignal(object)
    visibilityChanged = pyqtSignal(bool)  # Signal emitted when visibility checkbox is toggled

    def __init__(self, short_label_code, long_label_code, color=QColor(255, 255, 255), label_id=None, pen_width=2):
        """Initialize the Label widget."""
        super().__init__()

        # --- Basic properties ---
        self.id = str(uuid.uuid4()) if label_id is None else label_id
        self.short_label_code = short_label_code
        self.long_label_code = long_label_code
        self.color = color
        self.pen_width = pen_width
        self.transparency = 128
        self.is_selected = False
        self.is_hovered = False
        self.drag_start_position = None
        # (count, fraction of the largest count) while the Label Window shows
        # count bars; None paints the plain label
        self.count_bar = None
        # One of EMPHASIS_*; the Label Window sets it as the active label changes
        self.emphasis = EMPHASIS_NORMAL

        # --- Layout and Child Widgets ---
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(
            app_theme.scale_int(5),
            app_theme.scale_int(2),
            app_theme.scale_int(5),
            app_theme.scale_int(2),
        )
        self.main_layout.setSpacing(app_theme.scale_int(LABEL_SPACING))

        # 1. The visual display part of the label
        self.display_widget = LabelDisplay(self)
        self.display_widget.selected.connect(self._handle_selection)

        # 2. Small color swatch for quick recognition
        self.color_swatch = QLabel()
        self.color_swatch.setFixedSize(app_theme.scale_int(SWATCH_SIZE), app_theme.scale_int(SWATCH_SIZE))
        self.color_swatch.setStyleSheet(
            app_theme.scale_qss(
                f"background-color: {self.color.name()}; border-radius: {SWATCH_RADIUS}px; border: 1px solid {BORDER.name()};"
            )
        )
        self.color_swatch.setToolTip("Label color")

        # 3. Visibility toggle - compact icon button (eye)
        self.visibility_checkbox = QToolButton()
        self._visible_icon = get_icon("show.svg")
        self._invisible_icon = get_icon("hide.svg")
        self.visibility_checkbox.setIconSize(app_theme.scale_size(16))
        self.visibility_checkbox.setCheckable(True)
        self.visibility_checkbox.setChecked(True)
        self.visibility_checkbox.setToolTip("Show/hide annotations for this label")
        # Make it visually flat by default (material-style)
        try:
            self.visibility_checkbox.setAutoRaise(True)
        except Exception:
            pass
        # Connect to a compatibility-friendly handler that accepts bool or int
        self.visibility_checkbox.toggled.connect(self._on_visibility_changed)
        # Sync icon/text when toggled to reflect visible/invisible state
        self.visibility_checkbox.toggled.connect(self.sync_visibility_icon)
        # Initialize icon state
        self.sync_visibility_icon(self.visibility_checkbox.isChecked())

        # Add widgets to the layout: swatch, flexible display, and toggle
        self.main_layout.addWidget(self.color_swatch)
        self.main_layout.addWidget(self.display_widget, 1)
        self.main_layout.addWidget(self.visibility_checkbox)


        self.refresh_scaling()

    def refresh_scaling(self):
        """Refresh the label widget after a UI scale change."""
        self.main_layout.setSpacing(app_theme.scale_int(LABEL_SPACING))
        self.color_swatch.setFixedSize(app_theme.scale_int(SWATCH_SIZE), app_theme.scale_int(SWATCH_SIZE))
        self.color_swatch.setStyleSheet(
            app_theme.scale_qss(
                f"background-color: {self.color.name()}; border-radius: {SWATCH_RADIUS}px; border: 1px solid {BORDER.name()};"
            )
        )
        self.visibility_checkbox.setIconSize(app_theme.scale_size(16))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip(self.long_label_code)
        # Margins, height and graphics effect all depend on the emphasis
        self._apply_emphasis()
        self.display_widget.update()

    def set_emphasis(self, emphasis):
        """Switch between EMPHASIS_NORMAL, EMPHASIS_ACTIVE and EMPHASIS_DIMMED; a no-op if unchanged."""
        if emphasis != self.emphasis:
            self.emphasis = emphasis
            self._apply_emphasis()

    def _apply_emphasis(self):
        """Size the row and pick its graphics effect for the current emphasis.

        Active: no side margins, so it sits wider than its neighbours, a gap
        above and below, and a glow in the label colour. Dimmed: faded back so
        the active row stands out. Normal: the subtle drop shadow.

        A widget holds a single graphics effect, and setGraphicsEffect deletes
        the one it replaces, so each switch builds a fresh effect.
        """
        active = self.emphasis == EMPHASIS_ACTIVE
        side = 0 if active else 5
        gap = ACTIVE_GAP if active else 0
        self.main_layout.setContentsMargins(
            app_theme.scale_int(side),
            app_theme.scale_int(2 + gap),
            app_theme.scale_int(side),
            app_theme.scale_int(2 + gap),
        )
        self.setFixedHeight(app_theme.scale_int(LABEL_HEIGHT + 2 * gap))

        if active:
            effect = QGraphicsDropShadowEffect(self)
            glow = QColor(self.color)
            glow.setAlpha(ACTIVE_GLOW_ALPHA)
            effect.setColor(glow)
            effect.setBlurRadius(app_theme.scale_int(ACTIVE_GLOW_BLUR))
            effect.setOffset(0, 0)
        elif self.emphasis == EMPHASIS_DIMMED:
            effect = QGraphicsOpacityEffect(self)
            effect.setOpacity(DIMMED_OPACITY)
        else:
            effect = QGraphicsDropShadowEffect(self)
            effect.setBlurRadius(app_theme.scale_int(ELEVATION_BLUR))
            effect.setColor(SHADOW_COLOR)
            effect.setOffset(app_theme.scale_int(ELEVATION_OFFSET[0]), app_theme.scale_int(ELEVATION_OFFSET[1]))
        self.setGraphicsEffect(effect)

    def _handle_selection(self):
        """Internal slot to handle clicks from the display widget."""
        self.is_selected = not self.is_selected
        self.display_widget.update()  # Triggers a repaint of the child widget
        self.selected.emit(self)

    def mousePressEvent(self, event):
        """Handle mouse press events for initiating drag."""
        if event.button() == Qt.RightButton:
            if not self.is_selected:
                self._handle_selection()  # Select the label if not already selected
            self.drag_start_position = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """Handle mouse move events for dragging."""
        if event.buttons() == Qt.RightButton and self.drag_start_position:
            if (event.pos() - self.drag_start_position).manhattanLength() < QApplication.startDragDistance():
                return
            drag = QDrag(self)
            mime_data = QMimeData()
            mime_data.setText(self.id)
            drag.setMimeData(mime_data)
            drag.exec_(Qt.MoveAction)
            self.drag_start_position = None  # Reset after drag
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """Handle mouse release events to stop dragging."""
        if event.button() == Qt.RightButton:
            self.drag_start_position = None
        super().mouseReleaseEvent(event)
        

    def is_graphics_item_valid(self):
        """
        Checks if the widget is still valid and visible.
        
        Returns:
            bool: True if the widget is visible, False otherwise.
        """
        try:
            # For a QWidget, we can check if it's visible
            return self.isVisible()
        except RuntimeError:
            # This can happen if the C++ part of the item is deleted
            return False

    @property
    def is_visible(self):
        """Returns True if the visibility checkbox is checked, False otherwise."""
        return self.visibility_checkbox.isChecked()
    
    def sync_visibility_icon(self, visible=None):
        """
        Show the eye icon matching the visibility state.

        Wired to toggled, so callers that set the checkbox with signals blocked
        (e.g. LabelWindow.toggle_all_labels) must call this themselves, or the
        button's checked highlight and its icon disagree.
        """
        if visible is None:
            visible = self.visibility_checkbox.isChecked()
        try:
            icon = self._visible_icon if visible else self._invisible_icon
            if icon:
                self.visibility_checkbox.setIcon(icon)
            else:
                self.visibility_checkbox.setText("👁" if visible else "")
        except Exception:
            pass

    def _on_visibility_changed(self, state):
        """Handle visibility checkbox state changes."""
        # Accept both Qt checkbox integer states and QToolButton bool toggles
        if isinstance(state, bool):
            is_visible = state
        else:
            is_visible = (state == 2)
        self.visibilityChanged.emit(is_visible)

    def select(self):
        """Programmatically select the label."""
        if not self.is_selected:
            self.is_selected = True
            self.display_widget.update()
            self.selected.emit(self)

    def deselect(self):
        """Programmatically deselect the label."""
        if self.is_selected:
            self.is_selected = False
            self.display_widget.update()

    def update_color(self):
        """Trigger a repaint to reflect color changes."""
        try:
            self.color_swatch.setStyleSheet(f"background-color: {self.color.name()}; border-radius: {SWATCH_RADIUS}px; border: 1px solid {BORDER.name()};")
        except Exception:
            pass
        if self.emphasis == EMPHASIS_ACTIVE:
            # The glow is the label colour
            self._apply_emphasis()
        self.display_widget.update()

    def update_selection(self):
        """Trigger a repaint to reflect selection changes."""
        self.display_widget.update()

    def set_count_bar(self, count, fraction=0.0):
        """Paint this row as a count bar, or as the plain label when count is None."""
        count_bar = None if count is None else (count, fraction)
        if count_bar != self.count_bar:
            self.count_bar = count_bar
            self.display_widget.update()

    def update_label_color(self, new_color: QColor):
        """Update the label's color and emit the colorChanged signal."""
        if self.color != new_color:
            self.color = new_color
            # Update the small swatch immediately if present
            try:
                self.color_swatch.setStyleSheet(f"background-color: {self.color.name()}; border-radius: {SWATCH_RADIUS}px; border: 1px solid {BORDER.name()};")
            except Exception:
                pass
            self.update_color()
            self.colorChanged.emit(new_color)

    def update_transparency(self, transparency):
        """Update the label's transparency value."""
        self.transparency = max(0, min(255, transparency))

    def update_pen_width(self, pen_width):
        """Update the label's pen width value."""
        self.pen_width = pen_width
        self.update_color()
        
    def delete_label(self):
        """Emit the label_deleted signal and schedule the widget for deletion."""
        self.label_deleted.emit(self)
        self.deleteLater()

    def to_dict(self):
        """Convert the label's properties to a dictionary."""
        return {
            'id': self.id,
            'short_label_code': self.short_label_code,
            'long_label_code': self.long_label_code,
            'color': self.color.getRgb(),
        }

    @classmethod
    def from_dict(cls, data):
        """Create a Label instance from a dictionary."""
        return cls(data['short_label_code'],
                   data['long_label_code'],
                   QColor(*data['color']),
                   data['id'])

    def __eq__(self, other):
        """Two labels are considered equal if their IDs are the same."""
        if not isinstance(other, Label):
            return NotImplemented
        return self.id == other.id

    def __hash__(self):
        """The hash is based on the label's unique ID."""
        return hash(self.id)

    def __repr__(self):
        """Return a string representation of the Label object."""
        return (f"Label(id={self.id}, "
                f"short_label_code='{self.short_label_code}')")


class LabelFieldGuide(QFrame):
    """The field guide: example crops of a label, shown beside its row while Ctrl is held over it.

    Built from the Confidence Window's own parts -- its framed, captioned crops
    and its rounded bars -- so a label looks the same here as it does there.
    """

    def __init__(self, parent=None):
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        # Imported here, not at the top: QtConfidenceWindow's imports reach
        # Annotations, which imports this module
        from coralnet_toolbox.QtConfidenceWindow import ConfidenceBar, CropPreview
        self._bar_class = ConfidenceBar
        self._crop_class = CropPreview

        # The panel is painted in paintEvent; the window around it is transparent,
        # or the rounded corners would show the window's square ones
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet("QLabel { background: transparent; }")

        margin = app_theme.scale_int(8)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(app_theme.scale_int(6))

        # 1. Header: the label's colour and its names, as the Confidence Window titles an annotation
        header = QHBoxLayout()
        header.setSpacing(app_theme.scale_int(6))
        self.swatch = QLabel()
        self.swatch.setFixedSize(app_theme.scale_int(SWATCH_SIZE), app_theme.scale_int(SWATCH_SIZE))
        self.title_label = QLabel()
        self.title_label.setTextFormat(Qt.RichText)
        self.title_label.setWordWrap(True)
        header.addWidget(self.swatch)
        header.addWidget(self.title_label, 1)
        layout.addLayout(header)

        # 2. The example crops
        self.crop_grid = QGridLayout()
        self.crop_grid.setContentsMargins(0, 0, 0, 0)
        self.crop_grid.setSpacing(app_theme.scale_int(6))
        layout.addLayout(self.crop_grid)

        # 3. How many annotations carry the label, and its share of the project, as a confidence bar
        self.share_row = QHBoxLayout()
        self.share_row.setSpacing(app_theme.scale_int(8))
        self.count_label = QLabel()
        self.count_label.setStyleSheet(f"color: {TEXT_SECONDARY.name()};")
        self.share_label = QLabel()
        self.share_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.share_label.setStyleSheet(f"color: {TEXT_PRIMARY.name()};")
        self.share_label.setToolTip("Share of all annotations in the project")
        self.share_bar = None
        self.share_row.addWidget(self.count_label)
        self.share_row.addWidget(self.share_label)
        layout.addLayout(self.share_row)

        # 4. Which of the crops nobody has confirmed, in the colour their frames are drawn in
        self.note_label = QLabel()
        self.note_label.setStyleSheet(f"color: {app_theme.ATTENTION_COLOR.name()};")
        layout.addWidget(self.note_label)

        self.hide()

    def paintEvent(self, event):
        """Paint the panel: a rounded card with the dock outline's colour for an edge."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(app_theme.DOCK_BORDER_COLOR))
        painter.setBrush(app_theme.BACKGROUND_ALT_COLOR)
        radius = app_theme.scale_int(8)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)

    def set_label(self, label, examples, count, share):
        """Fill the guide for `label`.

        Args:
            label (Label): The label hovered.
            examples (list): (annotation, crop graphic) pairs to show.
            count (int): Annotations in the project carrying the label.
            share (float): Their percentage of all annotations in the project.
        """
        self.swatch.setStyleSheet(
            app_theme.scale_qss(
                f"background-color: {label.color.name()}; border-radius: {SWATCH_RADIUS}px; "
                f"border: 1px solid {BORDER.name()};"
            )
        )
        title = f'<b style="color:{TEXT_PRIMARY.name()}">{html.escape(label.short_label_code)}</b>'
        if label.long_label_code and label.long_label_code != label.short_label_code:
            title += f' <span style="color:{TEXT_SECONDARY.name()}">· {html.escape(label.long_label_code)}</span>'
        self.title_label.setText(title)

        tile = app_theme.scale_int(FIELD_GUIDE_TILE)
        gap = self.crop_grid.spacing()
        width = FIELD_GUIDE_COLUMNS * tile + (FIELD_GUIDE_COLUMNS - 1) * gap
        self._fill_crops(label, examples, tile, width)

        self.count_label.setText(f"{count:,} annotation{'' if count == 1 else 's'}")
        self.share_label.setText(f"{share:.1f}%")
        if self.share_bar is not None:
            self.share_row.removeWidget(self.share_bar)
            self.share_bar.deleteLater()
        # A fresh bar each time, so it fills in as the Confidence Window's do
        self.share_bar = self._bar_class(label, share, emphasized=True)
        self.share_row.insertWidget(1, self.share_bar, 1)

        unverified = sum(1 for annotation, _ in examples if not annotation.verified)
        self.note_label.setText(f"{unverified} unverified example{'' if unverified == 1 else 's'}")
        self.note_label.setVisible(unverified > 0)

        margins = self.layout().contentsMargins()
        self.setFixedWidth(width + margins.left() + margins.right())
        self.adjustSize()

    def _fill_crops(self, label, examples, tile, width):
        """Lay the crops out in the grid: one gets the whole width, more share it in square tiles."""
        while self.crop_grid.count():
            widget = self.crop_grid.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()

        if not examples:
            preview = self._crop_tile(width, tile)
            preview.set_crop(None, placeholder="No examples yet")
            self.crop_grid.addWidget(preview, 0, 0)
            return

        for i, (annotation, graphic) in enumerate(examples):
            if len(examples) == 1:
                # As tall as the crop needs at the full width, within a tile and a square
                height = max(tile, min(width, round(width * graphic.height() / graphic.width())))
                preview = self._crop_tile(width, height)
                self.crop_grid.addWidget(preview, 0, 0)
            else:
                preview = self._crop_tile(tile, tile)
                self.crop_grid.addWidget(preview, i // FIELD_GUIDE_COLUMNS, i % FIELD_GUIDE_COLUMNS)
            # Height x width, as the Confidence Window captions its crop
            crop = annotation.cropped_image
            preview.set_crop(graphic, f"{crop.height()} × {crop.width()}", annotation=annotation)
            # Framed in the label's colour, or in the colour the app marks unverified work with
            preview.set_accent(label.color if annotation.verified else app_theme.ATTENTION_COLOR)

    def _crop_tile(self, width, height):
        """A crop preview of a fixed size, there to be looked at, not clicked."""
        preview = self._crop_class()
        preview.setFixedSize(width, height)
        preview.setAttribute(Qt.WA_TransparentForMouseEvents)
        return preview


class LabelWindow(QWidget):
    labelSelected = pyqtSignal(object)
    transparencyChanged = pyqtSignal(int)
    labelVisibilityChanged = pyqtSignal(object, bool)  # (label, is_visible)

    def __init__(self, main_window):
        """Initialize the LabelWindow widget."""
        super().__init__()
        self.main_window = main_window
        self.annotation_window = main_window.annotation_window
        

        self.label_locked = False
        self.locked_label = None

        self.label_height = app_theme.scale_int(30)
        self.label_width = app_theme.scale_int(50)

        # Per-label annotation counts, refreshed by update_tooltips. The Label
        # rows show them as bars unless turned off with the count bars button.
        self.count_bars_enabled = True
        self.count_scope = COUNT_SCOPE_PROJECT
        self._image_counts = {}
        self._project_counts = {}
        self._counts_timer = QTimer(self)
        self._counts_timer.setSingleShot(True)
        self._counts_timer.setInterval(COUNT_REFRESH_DEBOUNCE_MS)
        self._counts_timer.timeout.connect(self._refresh_label_counts)

        # Field guide: Ctrl+hover a label to see crops of annotations carrying it.
        # Examples are picked once per label and dropped whenever the counts are
        # refreshed, which is what every annotation change ends in.
        self.label_preview = LabelFieldGuide(self)
        self._preview_label = None
        self._field_guide_cache = {}  # label id -> [(annotation, crop graphic)]

        # Setup UI components
        self.setup_ui()
        
        # Connections
        self.add_label_button.clicked.connect(self.open_add_label_dialog)
        self.edit_label_button.clicked.connect(self.open_edit_label_dialog)
        self.bulk_map_button.clicked.connect(self.open_bulk_map_dialog)
        self.delete_label_button.clicked.connect(self.delete_active_label)
        # labelSelected -> AnnotationWindow.set_selected_label is wired once, in
        # MainWindow. Connecting it here as well ran every relabel twice.

        # Initialize labels
        self.labels = []
        self._short_code_map = {}  # Fast lookup: short_code.strip().lower() -> Label
        self.active_label = None

        # Add default label (unselected)
        self.add_review_label()

        self.label_lock_button.setEnabled(False)
        # Set initial enabled state for bulk_map_button: enabled when unlocked
        # (allow bulk mapping even if there are fewer than two non-review labels)
        self.bulk_map_button.setEnabled(not self.label_locked)

        self.show_confirmation_dialog = True
        self.setAcceptDrops(True)
        

    def setup_ui(self):
        """Set up the user interface. The payload is ONLY the scroll area now."""
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Instantiate the widgets so __init__ can connect signals, 
        # but DO NOT put them in the main layout.
        self._init_action_widgets()
        self._init_count_widgets()

        # Build and add the payload (the label list) to the main layout
        self.setup_labels_section()

    def _init_action_widgets(self):
        """Instantiate action buttons and filter bar."""
        self.add_label_button = QPushButton()
        self.add_label_button.setIcon(self.main_window.add_icon)
        self.add_label_button.setIconSize(app_theme.scale_size(16))
        self.add_label_button.setToolTip("Add Label")

        self.delete_label_button = QPushButton()
        self.delete_label_button.setIcon(self.main_window.remove_icon)
        self.delete_label_button.setIconSize(app_theme.scale_size(16))
        self.delete_label_button.setToolTip("Delete Label")
        self.delete_label_button.setEnabled(False)

        self.edit_label_button = QPushButton()
        self.edit_label_button.setIcon(self.main_window.edit_icon)
        self.edit_label_button.setIconSize(app_theme.scale_size(16))
        self.edit_label_button.setToolTip("Edit Label / Merge Labels")
        self.edit_label_button.setEnabled(False)

        # Bulk map (merge multiple source labels into a single target)
        self.bulk_map_button = QPushButton()
        icon = get_icon("map.svg")
        if not icon:
            icon = self.main_window.edit_icon
        self.bulk_map_button.setIcon(icon)
        self.bulk_map_button.setIconSize(app_theme.scale_size(16))
        self.bulk_map_button.setToolTip("Map Labels (bulk)")
        self.bulk_map_button.setEnabled(False)

        self.label_lock_button = QPushButton()
        self.label_lock_button.setIcon(self.main_window.unlock_icon)
        self.label_lock_button.setIconSize(app_theme.scale_size(16))
        self.label_lock_button.setToolTip("Label Unlocked")
        self.label_lock_button.setCheckable(True)
        self.label_lock_button.toggled.connect(self.toggle_label_lock)

        self.toggle_all_button = QPushButton()
        self.toggle_all_button.setIcon(get_icon("all.svg"))
        self.toggle_all_button.setIconSize(app_theme.scale_size(16))
        self.toggle_all_button.setToolTip("Toggle All Labels")
        self.toggle_all_button.clicked.connect(self.toggle_all_labels)

        # Click toggles the count bars; the arrow picks what they count
        self.count_bars_button = QToolButton()
        self.count_bars_button.setIcon(get_icon("histogram.svg"))
        self.count_bars_button.setIconSize(app_theme.scale_size(16))
        self.count_bars_button.setCheckable(True)
        self.count_bars_button.setPopupMode(QToolButton.MenuButtonPopup)
        # Preferred vertically so the row stretches it to its push-button neighbours' height
        self.count_bars_button.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        self.count_bars_button.setStyleSheet(app_theme.scale_qss(COUNT_BUTTON_STYLE))
        self.count_bars_button.setMenu(self._build_count_menu())
        # Before connecting: there are no labels to apply bars to yet
        self.count_bars_button.setChecked(self.count_bars_enabled)
        self.count_bars_button.toggled.connect(self.set_count_bars_enabled)
        self._update_count_bars_tooltip()

        self.filter_bar = QLineEdit()
        self.filter_bar.setPlaceholderText("Filter Labels")
        self.filter_bar.textChanged.connect(self.filter_labels)

    def _init_count_widgets(self):
        """Instantiate count displays."""
        self.label_count_display = QLineEdit("Labels: 1")
        self.label_count_display.setReadOnly(True)
        self.label_count_display.setStyleSheet(app_theme.scale_qss(FIELD_STYLE))

        self.annotation_count_display = QLineEdit("Annotations: 0")
        self.annotation_count_display.setReadOnly(True)
        self.annotation_count_display.setStyleSheet(app_theme.scale_qss(FIELD_STYLE))
        self.annotation_count_display.returnPressed.connect(self.update_annotation_count_index)

    def setup_labels_section(self):
        """Set up the core payload: the scrollable labels area."""
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        self.scroll_content = QWidget()
        self.labels_layout = QVBoxLayout(self.scroll_content)
        self.labels_layout.setContentsMargins(0, 0, 0, 0)
        self.labels_layout.setSpacing(0)
        
        self.scroll_area.setWidget(self.scroll_content)
        self.layout.addWidget(self.scroll_area)

        # Clicking a label hands the keyboard back to the canvas. A label has no
        # focus policy of its own, so Qt gives a click's focus to the first
        # parent that takes it -- this scroll area -- and Space (SAM, See
        # Anything, Feature Select) and Select's Ctrl+C / Ctrl+X then went to
        # the label list, where they do nothing, until the canvas was clicked.
        self.scroll_area.installEventFilter(self)

    def eventFilter(self, obj, event):
        """Pass click focus on the label list through to the canvas, and show the field guide."""
        if (obj is self.scroll_area and event.type() == QEvent.FocusIn
                and event.reason() == Qt.MouseFocusReason):
            # Deferred: moving focus from inside its own FocusIn is re-entrant
            QTimer.singleShot(0, self._return_focus_to_canvas)
        elif isinstance(obj, LabelDisplay) and self._field_guide_event(obj.label, event):
            return True
        return super().eventFilter(obj, event)

    def _field_guide_event(self, label, event):
        """Show the field guide for `label` while Ctrl is held over it, as the Image Window does for images.

        Returns True for an event the field guide consumed.
        """
        event_type = event.type()
        if event_type == QEvent.MouseMove:
            if event.modifiers() & Qt.ControlModifier:
                if self._preview_label is not label:
                    self.show_label_preview(label)
            else:
                self.hide_label_preview()
        elif event_type in (QEvent.Leave, QEvent.MouseButtonPress, QEvent.Hide):
            self.hide_label_preview()
        elif event_type == QEvent.ToolTip:
            # The guide and the label's own tooltip are both tooltip windows, and
            # whichever opened last covers the other: hold the label's back while
            # Ctrl asks for the guide
            return bool(QApplication.keyboardModifiers() & Qt.ControlModifier
                        or self.label_preview.isVisible())
        return False

    def show_label_preview(self, label):
        """Show example crops of `label` beside its row."""
        if label.id not in self._field_guide_cache:
            self._field_guide_cache[label.id] = self._field_guide_examples(label)
        examples = self._field_guide_cache[label.id]

        count = max(len(examples), self._project_counts.get(label.short_label_code, 0))
        total = sum(self._project_counts.values())
        share = 100.0 * count / total if total else 0.0

        self._preview_label = label
        # The label's tooltip, if already open, would cover the guide
        QToolTip.hideText()
        self.label_preview.set_label(label, examples, count, share)
        self._place_label_preview(label)

    def _place_label_preview(self, label):
        """Show the field guide next to `label`'s row, on whichever side has room, so it covers no other label."""
        size = self.label_preview.sizeHint()
        top_left = label.mapToGlobal(QPoint(0, 0))
        gap = app_theme.scale_int(8)

        screen = QApplication.screenAt(top_left) or QApplication.primaryScreen()
        bounds = screen.availableGeometry()

        # Left of the Label Window first, which is over the canvas; right if that is off screen
        x = top_left.x() - size.width() - gap
        if x < bounds.left():
            x = top_left.x() + label.width() + gap
        x = max(bounds.left(), min(x, bounds.right() - size.width()))
        y = max(bounds.top(), min(top_left.y(), bounds.bottom() - size.height()))

        self.label_preview.move(x, y)
        self.label_preview.show()

    def hide_label_preview(self):
        """Hide the field guide."""
        self._preview_label = None
        self.label_preview.hide()

    def _field_guide_examples(self, label):
        """Pick up to FIELD_GUIDE_EXAMPLES annotations of `label`, as (annotation, crop graphic) pairs.

        Verified annotations come before machine predictions, since a guide
        should show what a person confirmed. Within each, larger annotations
        come first: a crop shrunk into a tile shows more of the class than one
        blown up to fill it. Equal sizes (patches are all one size) go to crops
        that already exist, then ones on the open image, and only then ones
        that need another image opened.
        """
        current_path = self.annotation_window.current_image_path
        ranked = []
        for annotation in self.annotation_window.annotations_dict.values():
            if getattr(annotation.label, 'id', None) != label.id:
                continue
            # The bounding box every annotation type keeps, not get_area(),
            # which builds a shapely polygon for each one
            min_x, min_y, max_x, max_y = getattr(annotation, 'cropped_bbox', (0, 0, 0, 0))
            rank = (not getattr(annotation, 'verified', False),
                    -abs((max_x - min_x) * (max_y - min_y)),
                    annotation.cropped_image is None,
                    annotation.image_path != current_path)
            ranked.append((rank, annotation))
        ranked.sort(key=lambda item: item[0])

        examples = []
        reads = 0
        for _, annotation in ranked:
            if annotation.cropped_image is None:
                if reads >= FIELD_GUIDE_MAX_READS:
                    continue
                reads += 1
            graphic = self._field_guide_crop(annotation)
            if graphic is None:
                continue
            examples.append((annotation, graphic))
            if len(examples) >= FIELD_GUIDE_EXAMPLES:
                break
        return examples

    def _field_guide_crop(self, annotation):
        """The annotation's cropped graphic, reading the crop from its image first if it has none."""
        try:
            if annotation.cropped_image is None:
                source = self._field_guide_source(annotation.image_path)
                if source is None:
                    return None
                annotation.create_cropped_image(source)
            graphic = annotation.get_cropped_image_graphic()
        except Exception:
            return None
        if graphic is None or graphic.isNull():
            return None
        return graphic

    def _field_guide_source(self, image_path):
        """The rasterio source to crop an annotation on `image_path` from, or None."""
        if image_path == self.annotation_window.current_image_path:
            return self.annotation_window.rasterio_image
        if '::frame_' in image_path:
            # A video's source reads whichever frame is on screen, not this one
            return None
        raster = self.main_window.image_window.raster_manager.get_raster(image_path)
        if raster is None or getattr(raster, 'raster_type', None) == "VideoRaster":
            return None
        if raster.rasterio_src is None:
            raster.load_rasterio()
        return raster.rasterio_src

    def _return_focus_to_canvas(self):
        try:
            if self.annotation_window.isVisible():
                self.annotation_window.setFocus(Qt.OtherFocusReason)
        except RuntimeError:
            pass  # window teardown

    # --- DOCK WRAPPER HOOKS ---

    def create_action_toolbar(self) -> QToolBar:
        """Create the first row top toolbar containing action buttons."""
        toolbar = QToolBar("Label Actions")
        toolbar.setMovable(False)

        # Create a container widget and a horizontal layout
        button_container = QWidget()
        container_layout = QHBoxLayout(button_container)
        
        # Strip margins so it looks native inside the toolbar
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(2)  # Add a tiny gap between buttons

        # Add the buttons to the layout (they will expand equally here)
        container_layout.addWidget(self.add_label_button)
        container_layout.addWidget(self.delete_label_button)
        container_layout.addWidget(self.edit_label_button)
        container_layout.addWidget(self.bulk_map_button)
        container_layout.addWidget(self.label_lock_button)
        container_layout.addWidget(self.toggle_all_button)
        container_layout.addWidget(self.count_bars_button)

        # Force the container itself to expand across the toolbar
        button_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # Add the single container widget to the toolbar
        toolbar.addWidget(button_container)

        return toolbar

    def create_filter_toolbar(self) -> QToolBar:
        """Create the second row top toolbar containing the filter search bar."""
        toolbar = QToolBar("Label Filter")
        toolbar.setMovable(False)

        # Force the search bar to span the entire width of the toolbar
        self.filter_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        toolbar.addWidget(self.filter_bar)

        return toolbar

    def create_bottom_toolbar(self) -> QToolBar:
        """Create the bottom toolbar containing the counts side-by-side."""
        toolbar = QToolBar("Label Counts")
        toolbar.setMovable(False)

        # Force the text boxes to expand horizontally to fill the toolbar
        self.label_count_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.annotation_count_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        
        toolbar.addWidget(self.label_count_display)
        toolbar.addWidget(self.annotation_count_display)

        return toolbar
        
    def showEvent(self, event):
        """Handle the show event to force a layout update, using a timer for startup."""
        super().showEvent(event)
        # Using QTimer.singleShot with a 0ms delay schedules this call to run
        # as soon as the current event processing is finished. This is crucial
        # on initial startup to ensure the parent window has fully resized
        # before we calculate the label widths.
        QTimer.singleShot(0, lambda: self.resizeEvent(None))
        
    def resizeEvent(self, event):
        """
        Handle resize events to explicitly set the width of the scrollable content.
        This is the definitive fix for the resizing issue upon re-parenting.
        """
        # Set the minimum width of the content widget to match the viewport's width.
        # This forces the vertical layout and its children (the labels) to expand.
        self.scroll_content.setMinimumWidth(self.scroll_area.viewport().width())
        
        # Call the parent class's implementation to handle the rest of the event.
        super().resizeEvent(event)

    def dragEnterEvent(self, event):
        """Accept drag events if they contain text."""
        if event.mimeData().hasText():
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Handle drop events to reorder labels."""
        label_id = event.mimeData().text()
        label = self.get_label_by_id(label_id)
        if label:
            with busy_cursor():
                self.labels.remove(label)
                self.labels.insert(self.calculate_new_index(event.pos()), label)
                self.reorganize_labels()

    def calculate_new_index(self, pos):
        """Calculate the new index for vertical drop based on y position."""
        return max(0, min(len(self.labels) - 1, pos.y() // self.label_height))

    def update_annotation_count_state(self):
        """Update the annotation count display based on the current selection."""
        if self.annotation_window.selected_tool == "select":
            self.annotation_count_display.setReadOnly(False)  # Make it editable
            self.annotation_count_display.setStyleSheet(app_theme.scale_qss(FIELD_STYLE_EDITABLE))
        else:
            self.annotation_count_display.setReadOnly(True)  # Make it uneditable
            self.annotation_count_display.setStyleSheet(app_theme.scale_qss(FIELD_STYLE))

        # Update the annotation count display after a tool is switched
        self.update_annotation_count()

    def refresh_scaling(self):
        """Refresh the label dock after a global UI scale change."""
        self.label_height = app_theme.scale_int(30)
        self.label_width = app_theme.scale_int(50)
        self.add_label_button.setIconSize(app_theme.scale_size(16))
        self.delete_label_button.setIconSize(app_theme.scale_size(16))
        self.edit_label_button.setIconSize(app_theme.scale_size(16))
        self.bulk_map_button.setIconSize(app_theme.scale_size(16))
        self.label_lock_button.setIconSize(app_theme.scale_size(16))
        self.toggle_all_button.setIconSize(app_theme.scale_size(16))
        self.count_bars_button.setIconSize(app_theme.scale_size(16))
        self.count_bars_button.setStyleSheet(app_theme.scale_qss(COUNT_BUTTON_STYLE))
        self.label_count_display.setStyleSheet(app_theme.scale_qss(FIELD_STYLE))
        self.annotation_count_display.setStyleSheet(
            app_theme.scale_qss(FIELD_STYLE_EDITABLE if not self.annotation_count_display.isReadOnly() else FIELD_STYLE)
        )

        for label in self.labels:
            refresh = getattr(label, "refresh_scaling", None)
            if callable(refresh):
                refresh()

        self.update_labels_per_row()
        self.reorganize_labels()

    def update_annotation_count(self):
        """Update the annotation count display with current selection and total count."""
        annotations = self.annotation_window.get_image_annotations()
        # Check if we're using the dock-based annotation gallery viewer
        annotation_viewer = getattr(self.main_window, 'annotation_viewer_window', None) if self.main_window else None
        if annotation_viewer:

            # Priority 1: Always check for a selection in Gallery first.
            # Use fast count method to avoid building the full ID list for large selections.
            try:
                if hasattr(annotation_viewer, 'get_selected_annotation_count'):
                    gallery_selected_count = annotation_viewer.get_selected_annotation_count()
                else:
                    sel_ids = annotation_viewer.get_selected_annotation_ids()
                    gallery_selected_count = len(sel_ids) if sel_ids is not None else 0
            except Exception:
                gallery_selected_count = 0

            if gallery_selected_count > 0:
                if gallery_selected_count == 1:
                    text = "Annotation: 1"
                else:
                    text = f"Annotations: {gallery_selected_count}"
                self.annotation_count_display.setText(text)
                return  # Exit early, selection count is most important.

            # Priority 2: If no selection, THEN check for isolation mode.
            try:
                if getattr(annotation_viewer, 'isolated_mode', False):
                    isolated_ids = getattr(annotation_viewer, 'isolated_ids', None)
                    count = len(isolated_ids) if isolated_ids else 0
                    text = f"Annotations: {count}"
                    self.annotation_count_display.setText(text)
                    return
            except Exception:
                pass
            
        # --- ORIGINAL FALLBACK LOGIC ---
        annotation_window_selected_count = len(self.annotation_window.selected_annotations)
        if annotation_window_selected_count == 0:
            text = f"Annotations: {len(annotations)}"
        elif annotation_window_selected_count > 1:
            text = f"Annotations: {annotation_window_selected_count}"
        else:
            try:
                selected_annotation = self.annotation_window.selected_annotations[0]
                current_idx = annotations.index(selected_annotation) + 1
                text = f"Annotation: {current_idx}/{len(annotations)}"
            except ValueError:
                text = "Annotations: ???"
        self.annotation_count_display.setText(text)

    def update_annotation_count_index(self):
        """Allow the user to manually update the annotation count index
        by directly editing the annotation_count_display field."""
        user_input = self.annotation_count_display.text().strip()

        # Try to extract a number from the user input
        number_match = re.search(r"(\d+)", user_input)
        if number_match:
            try:
                new_index = int(number_match.group(1))

                # Get all annotations to check range
                annotations = self.annotation_window.get_image_annotations()
                total_count = len(annotations)

                # Validate the index is within range
                if 1 <= new_index <= total_count:
                    # Convert to zero-based index
                    zero_based_index = new_index - 1

                    # First unselect any currently selected annotations
                    self.annotation_window.unselect_annotations()

                    # Select the annotation at the specified index
                    self.annotation_window.select_annotation(annotations[zero_based_index])

                    # Center on the selected annotation
                    self.annotation_window.center_on_annotation(annotations[zero_based_index])
                    
                    # Sync selection back to dock-based viewers if available
                    selected_annotation = annotations[zero_based_index]
                    annotation_viewer = getattr(self.main_window, 'annotation_viewer_window', None) if self.main_window else None
                    embedding_viewer = getattr(self.main_window, 'embedding_viewer_window', None) if self.main_window else None
                    
                    # Update gallery viewer to reflect the selection
                    if annotation_viewer and hasattr(annotation_viewer, 'render_selection_from_ids'):
                        annotation_viewer.render_selection_from_ids({selected_annotation.id})
                    
                    # Update embedding viewer to reflect the selection
                    if embedding_viewer and hasattr(embedding_viewer, 'render_selection_from_ids'):
                        embedding_viewer.render_selection_from_ids({selected_annotation.id})
            except (ValueError, IndexError):
                # In case of parsing error or index out of range
                pass

        # Update the display to show the current state (after changes)
        self.update_annotation_count()
        self.annotation_count_display.clearFocus()

    def update_label_count(self):
        """Update the label count display."""
        count = len(self.labels)
        self.label_count_display.setText(f"Labels: {count}")
        # Enable bulk map button when unlocked (do not require >=2 non-review labels)
        try:
            if hasattr(self, 'bulk_map_button'):
                self.bulk_map_button.setEnabled(not self.label_locked)
        except Exception:
            pass

    def update_labels_per_row(self):
        """Calculate and update the number of labels per row based on width."""
        available_width = self.scroll_area.width() - self.scroll_area.verticalScrollBar().width()
        self.labels_per_row = max(1, available_width // self.label_width)
        self.scroll_content.setFixedWidth(self.labels_per_row * self.label_width)

    def reorganize_labels(self):
        """
        Rearrange labels in the vertical layout and ensure the container is correctly sized.
        """
        # Force the container to match the viewport width before rearranging.
        self.scroll_content.setMinimumWidth(self.scroll_area.viewport().width())

        # Clear the existing layout
        while self.labels_layout.count():
            item = self.labels_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.setParent(None)
        
        # Add labels vertically
        for label in self.labels:
            self.labels_layout.addWidget(label)

        # Add a stretch to push all labels to the top
        self.labels_layout.addStretch()

        self._refresh_label_emphasis()

    def _refresh_label_emphasis(self):
        """Glow the active label and fade the rest; every label is plain when none is active.

        Label.set_emphasis is a no-op when nothing changes, so switching from
        one active label to another only rebuilds those two rows.
        """
        active = self.active_label
        for label in self.labels:
            if active is None:
                label.set_emphasis(EMPHASIS_NORMAL)
            elif label is active:
                label.set_emphasis(EMPHASIS_ACTIVE)
            else:
                label.set_emphasis(EMPHASIS_DIMMED)

    def refresh_after_batch_add(self):
        """Refresh the label dock ONCE after a batch of labels was added with refresh_ui=False.

        Callers that add many labels in a loop should pass refresh_ui=False to
        add_label / add_label_if_not_exists to avoid a full layout teardown and
        forced repaint per label (the flashing), then call this once when done.
        """
        with busy_cursor():
            self.update_labels_per_row()
            self.reorganize_labels()
            self.update_label_count()
            self.main_window.image_window.update_search_bars()
            self.sync_all_masks_with_labels()
            self.update_tooltips()

    def open_add_label_dialog(self):
        """Open the dialog to add a new label."""
        dialog = AddLabelDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            short_label_code, long_label_code, color = dialog.get_label_details()
            if self.label_exists(short_label_code, long_label_code):
                QMessageBox.warning(self,
                                    "Label Exists",
                                    "A label with the same short and long name already exists.")
            else:
                with busy_cursor():
                    new_label = self.add_label(short_label_code, long_label_code, color)
                    self.set_active_label(new_label)

    def open_edit_label_dialog(self):
        """Open the dialog to edit the active label."""
        if self.active_label:
            dialog = EditLabelDialog(self, self.active_label)
            if dialog.exec_() == QDialog.Accepted:
                with busy_cursor():
                    # Update the tooltip with the new long label code
                    self.active_label.setToolTip(self.active_label.long_label_code)
                    self.update_labels_per_row()
                    self.reorganize_labels()
                    self.main_window.image_window.update_search_bars()

    def add_review_label(self):
        """Add a review label to the window and place it at the front of the label list."""
        # Create the label
        label = Label("Review", "Review", QColor(255, 255, 255), label_id="-1")
        # Animate
        label.refresh_scaling()
        # Connect
        label.selected.connect(self.set_active_label)
        label.label_deleted.connect(self.delete_label)
        label.visibilityChanged.connect(self._on_label_visibility_changed)
        label.display_widget.installEventFilter(self)
        self._start_count_bar(label)
        self.labels.insert(0, label)
        self._short_code_map[label.short_label_code.strip().lower()] = label
        # Do not set active by default
        # Update in LabelWindow
        self.update_labels_per_row()
        self.reorganize_labels()
        self.update_label_count()
        self.main_window.image_window.update_search_bars()
        self.update_tooltips()

    def add_label(self, short_label_code, long_label_code, color, label_id=None, refresh_ui=True):
        """Add a new label to the window."""
        # Create the label
        label = Label(short_label_code, long_label_code, color, label_id)
        if self.active_label is not None:
            # Join the faded rows; bulk imports (refresh_ui=False) skip the refresh below
            label.emphasis = EMPHASIS_DIMMED
        # Animate
        label.refresh_scaling()
        # Connect
        label.selected.connect(self.set_active_label)
        label.label_deleted.connect(self.delete_label)
        label.visibilityChanged.connect(self._on_label_visibility_changed)
        label.display_widget.installEventFilter(self)
        self._start_count_bar(label)
        self.labels.append(label)
        self._short_code_map[label.short_label_code.strip().lower()] = label
        if refresh_ui:
            with busy_cursor():
                self.set_active_label(label)
                # Update in LabelWindow
                self.update_labels_per_row()
                self.reorganize_labels()
                self.update_label_count()
                self.main_window.image_window.update_search_bars()
                self.sync_all_masks_with_labels()
                QApplication.processEvents()
                self.update_tooltips()

        return label
    
    def _on_label_visibility_changed(self, is_visible):
        """Handle label visibility checkbox changes to show/hide related annotations."""
        # Get the label that emitted the signal
        sender = self.sender()
        if not sender or not isinstance(sender, Label):
            return
        
        label = sender
        current_image_path = self.annotation_window.current_image_path
        
        # Make cursor busy for batch update
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.annotation_window.blockSignals(True)
        
        try:
            if is_visible:
                # Label is becoming visible
                if current_image_path:
                    # Get all annotations with this label for the current image
                    all_label_annotations = [
                        ann for ann in self.annotation_window.annotations_dict.values()
                        if ann.image_path == current_image_path and ann.label.id == label.id
                    ]
                    
                    # Find annotations that don't have graphics items loaded (truly unloaded)
                    unloaded_annotations = [
                        ann for ann in all_label_annotations
                        if ann.graphics_item is None or ann.graphics_item.scene() is None
                    ]
                    
                    # If there are unloaded annotations, use load_annotations to handle them
                    if unloaded_annotations:
                        # Temporarily restore cursor and unblock signals for load_annotations
                        QApplication.restoreOverrideCursor()
                        self.annotation_window.blockSignals(False)
                        
                        # Reuse the existing load_annotations method which handles cropping 
                        # and loading with progress bars
                        self.annotation_window.load_annotations(
                            image_path=current_image_path,
                            annotations=unloaded_annotations
                        )
                        
                        # Restore busy cursor and block signals again for the rest of the operation
                        QApplication.setOverrideCursor(Qt.WaitCursor)
                        self.annotation_window.blockSignals(True)
                    else:
                        # Just show already-loaded annotations
                        for annotation in all_label_annotations:
                            self.annotation_window.set_annotation_visibility(annotation, force_visibility=True)
            else:
                # Label is being hidden - hide all annotations with this label (across all images)
                for annotation in self.annotation_window.annotations_dict.values():
                    if annotation.label.id == label.id:
                        self.annotation_window.set_annotation_visibility(annotation, force_visibility=False)
            
            # Update mask annotation visibility if it exists
            mask = self.annotation_window.current_mask_annotation
            if mask:
                # Get current visible label IDs from the mask
                current_visible_ids = mask.visible_label_ids.copy()

                if is_visible:
                    # Add this label to visible set
                    current_visible_ids.add(label.id)
                else:
                    # Remove this label from visible set
                    current_visible_ids.discard(label.id)

                # Update the mask
                mask.update_visible_labels(current_visible_ids)

        finally:
            # Restore cursor and unblock signals
            QApplication.restoreOverrideCursor()
            self.annotation_window.blockSignals(False)

        # Use update_scene() which includes QApplication.processEvents()
        # This ensures the scene is properly refreshed with all changes
        self.annotation_window.refresh_phantom_annotations()
        self.annotation_window.update_scene()
        # Force an immediate repaint of the viewport and return focus to the
        # annotation view so visibility changes appear without an extra click.
        try:
            self.annotation_window.viewport().repaint()
            self.annotation_window.setFocus(Qt.OtherFocusReason)
        except Exception:
            pass
        
        # Update annotation count in case visibility changes affect displayed count
        self.update_annotation_count()

        # Notify 3D viewer of per-label visibility change
        self.labelVisibilityChanged.emit(label, is_visible)

    def get_visible_labels(self):
        """Get a list of all labels whose visibility checkbox is checked."""
        return [label for label in self.labels if label.is_visible]

    def set_active_label(self, selected_label, emit_selection_signal=True, update_annotations=True):
        """
        Set the currently active label, updating UI and emitting signals.
        
        Args:
            selected_label: Can be either a Label widget or an object with an 'id' property.
                           If it has an id property but isn't a Label widget, we look it up by ID.
        """
        # Handle None case - deselect active label
        if selected_label is None:
            self.deselect_active_label()
            return
        
        # Handle the case where we receive a label object instead of a Label widget
        # (e.g., from AnnotationDataItem.effective_label)
        if selected_label and not isinstance(selected_label, Label):
            # Try to get the actual Label widget by ID
            label_widget = self.get_label_by_id(selected_label.id, return_review=True)
            if label_widget:
                selected_label = label_widget
            else:
                # If we can't find it, deselect
                self.deselect_active_label()
                return
        
        # Handle deselection when clicking the same label again
        if self.active_label == selected_label:
            # If the label is no longer selected (user clicked to deselect), handle deselection
            if not selected_label.is_selected:
                self.deselect_active_label()
            return
            
        if self.active_label and self.active_label != selected_label:
            # Deselect the active label
            self.deselect_active_label()

        # Make the selected label active
        self.active_label = selected_label
        
        # Safety check in case selected_label became None
        if not self.active_label:
            return
            
        self.active_label.select()
        self._refresh_label_emphasis()

        if emit_selection_signal:
            self.labelSelected.emit(selected_label)

        # Transparency changes are now instant - emit freely!
        if self.active_label:
            self.transparencyChanged.emit(self.active_label.transparency)
        
        # Skip expensive annotation updates in mask editing mode
        # Vector annotations don't need updates when switching labels in mask mode
        if update_annotations and not self.annotation_window._is_in_mask_editing_mode():
            self.update_annotations_with_label(selected_label)

        # Only enable edit/delete buttons if not locked
        if not self.label_locked:
            self.delete_label_button.setEnabled(self.active_label is not None)
            self.edit_label_button.setEnabled(self.active_label is not None)

        self.label_lock_button.setEnabled(self.active_label is not None)

        self.scroll_area.ensureWidgetVisible(self.active_label)

    def sync_all_masks_with_labels(self):
        """Sync all existing mask annotations with the current project labels."""
        for raster in self.main_window.image_window.raster_manager.rasters.values():
            if raster.mask_annotation:
                raster.mask_annotation.sync_label_map(self.labels)

    def set_mask_transparency(self, transparency):
        """Update the mask annotation's transparency for all labels (visible or not)."""
        transparency = max(0, min(255, transparency))  # Clamp to valid range
        mask = self.annotation_window.current_mask_annotation
        if mask:
            # ULTRA-FAST: New render-time transparency approach - no caching needed!
            # Update transparency for all visible labels (regardless of visibility)
            visible_labels = self.get_visible_labels()
            if visible_labels:
                for label in visible_labels:
                    # Update transparency for ALL labels in the mask, not just visible ones
                    # This ensures transparency is correct when labels are toggled on later
                    label.update_transparency(transparency)
                # Single call to update the mask - transparency applied at render time
                mask.update_transparency(transparency)
            else:
                # Fallback to original behavior for edge cases
                mask.update_transparency(transparency)

    def deselect_active_label(self):
        """Deselect the currently active label."""
        if self.active_label:
            self.active_label.deselect()
            # Clear the active label reference
            self.active_label = None
            self._refresh_label_emphasis()
            # Emit signal to clear the selected label in annotation window
            self.labelSelected.emit(None)
            self.label_lock_button.setEnabled(False)

    def delete_active_label(self):
        """Delete the currently active label."""
        if self.active_label:
            self.delete_label(self.active_label)

    def update_annotations_with_label(self, label):
        """Update selected annotations based on the properties of the given label."""
        # Skip this expensive operation in mask editing mode
        if self.annotation_window._is_in_mask_editing_mode():
            return
            
        # Make cursor busy
        with busy_cursor():
            for annotation in self.annotation_window.selected_annotations:
                if annotation.label.id == label.id:
                    # Get the transparency of the label
                    transparency = self.get_label_transparency(label.id)
                    # Update the annotation transparency
                    annotation.update_transparency(transparency)

    def get_label_color(self, label_id):
        """Get the color of a label by its ID."""
        for label in self.labels:
            if label.id == label_id:
                return label.color
        return None

    def get_label_transparency(self, label_id):
        """Get the transparency of a label by its ID."""
        for label in self.labels:
            if label.id == label_id:
                return label.transparency
        return None

    def get_review_label(self):
        """Get the review label."""
        return self.labels[0]

    def get_label_by_id(self, label_id, return_review=True):
        """Find and return a label by its ID."""
        for label in self.labels:
            if label.id == label_id:
                return label
        print(f"Warning: Label with ID '{label_id}' not found.")
        if return_review:
            for label in self.labels:
                if label.short_label_code == "Review" and label.long_label_code == "Review":
                    return label
        return None  # Return None if not found and not returning review label

    def get_label_by_codes(self, short_label_code, long_label_code, return_review=True):
        """Find and return a label by its short and long codes (case-insensitive)."""
        s_code = short_label_code.strip().lower()
        l_code = long_label_code.strip().lower()
        for label in self.labels:
            if s_code == label.short_label_code.strip().lower() and l_code == label.long_label_code.strip().lower():
                return label
        print(f"Warning: Label with codes '{short_label_code}'/'{long_label_code}' not found.")
        if return_review:
            for label in self.labels:
                if label.short_label_code == "Review" and label.long_label_code == "Review":
                    return label
        return None  # Return None if not found and not returning review label
    
    def get_label_by_short_code(self, short_label_code, return_review=True):
        """Find and return a label by its short code (case-insensitive)."""
        s_code = short_label_code.strip().lower()
        label = self._short_code_map.get(s_code)
        if label:
            return label
        print(f"Warning: Label with short code '{short_label_code}' not found.")
        if return_review:
            return self._short_code_map.get('review')
        return None

    def get_label_by_long_code(self, long_label_code, return_review=True):
        """Find and return a label by its long code (case-insensitive)."""
        l_code = long_label_code.strip().lower()
        for label in self.labels:
            if l_code == label.long_label_code.strip().lower():
                return label
        print(f"Warning: Label with long code '{long_label_code}' not found.")

        if return_review:
            for label in self.labels:
                if label.short_label_code == "Review" and label.long_label_code == "Review":
                    return label
        return None  # Return None if not found and not returning review label
    
    def get_label_map(self):
        """Return a dictionary mapping class IDs (integers starting from 1) to Label objects."""
        return {i + 1: label for i, label in enumerate(self.labels)}

    def label_exists(self, short_label_code, long_label_code, label_id=None):
        """Check if a label with the given codes or ID already exists (case-insensitive for codes)."""
        s_code = short_label_code.strip().lower()
        l_code = long_label_code.strip().lower()
        for label in self.labels:
            if s_code == label.short_label_code.strip().lower() and l_code == label.long_label_code.strip().lower():
                return True
        return False

    def add_label_if_not_exists(self, short_label_code, long_label_code=None, color=None, label_id=None, refresh_ui=True):
        """Add a label if it doesn't exist and return it, or return existing matching label.

        Args:
            short_label_code: Short code for the label
            long_label_code: Long description for the label (defaults to short_label_code if None)
            color: QColor object for the label (will be randomly generated if None)
            label_id: Unique ID for the label (will be generated if None)
            refresh_ui: If False, defer layout and tooltip refreshes for batch imports.

        Returns:
            Label: Either an existing matching label or a newly created one
        """
        # If long_label_code is None, use the short_label_code
        if long_label_code is None:
            long_label_code = short_label_code

        s_code = short_label_code.strip().lower()
        l_code = long_label_code.strip().lower()

        # First check if a label with the ID exists
        if label_id is not None:
            for label in self.labels:
                if label.id == label_id:
                    if refresh_ui:
                        try:
                            self.update_label_count()
                        except Exception:
                            pass
                    return label

        # Check if a label with matching short and long codes exists (case-insensitive)
        for label in self.labels:
            if (s_code == label.short_label_code.strip().lower() and
                l_code == label.long_label_code.strip().lower()):
                if refresh_ui:
                    try:
                        self.update_label_count()
                    except Exception:
                        pass
                return label

        # Create default values if not provided
        if color is None:
            color = QColor(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        if label_id is None:
            label_id = str(uuid.uuid4())

        # Create a new label and return it
        new_label = self.add_label(short_label_code, long_label_code, color, label_id, refresh_ui=refresh_ui)
        return new_label

    def set_selected_label(self, label_id):
        """Set the active label based on the provided label ID."""
        for lbl in self.labels:
            if lbl.id == label_id:
                # Canvas selection should only sync the highlighted label, not reapply it.
                self.set_active_label(lbl, emit_selection_signal=False, update_annotations=False)
                break

    def update_label_properties(self, label_to_update, new_short, new_long, new_color):
        """
        Updates the properties of a specific label and refreshes associated annotations.
        This is for a simple edit, not a merge.
        """
        # Make cursor busy
        with busy_cursor():
            # Update the label object's properties
            self._short_code_map.pop(label_to_update.short_label_code.strip().lower(), None)
            label_to_update.short_label_code = new_short
            self._short_code_map[new_short.strip().lower()] = label_to_update
            label_to_update.long_label_code = new_long
            label_to_update.update_label_color(new_color)  # This already updates color and emits signal

            # Update all annotations that use this label to reflect the new color/properties
            for annotation in self.annotation_window.annotations_dict.values():
                if annotation.label.id == label_to_update.id:
                    # Re-apply the label to trigger a style update if needed (e.g., color change)
                    annotation.update_label(label_to_update)

            # Also, force the mask annotation to re-render to show the new color (only in mask editing mode).
            if self.annotation_window.current_mask_annotation:
                self.annotation_window.current_mask_annotation.update_graphics_item()

            # Repaint any live tool previews drawn with this label (cursor
            # annotation, prompt rectangles, unconfirmed predictions).
            if self.active_label is label_to_update:
                self.annotation_window.refresh_tool_label_preview()

            # Force a repaint of the label widget itself and reorganize the grid
            label_to_update.update()
            self.reorganize_labels()
            self.sync_all_masks_with_labels()

            # Update tooltip immediately to reflect the new properties
            rgb = label_to_update.color.getRgb()
            rgb_text = f"RGB({rgb[0]}, {rgb[1]}, {rgb[2]})"
            tooltip = f"{label_to_update.long_label_code}\n" \
                      f"Current image: 0 annotations\n" \
                      f"Total project: 0 annotations\n" \
                      f"Color: {rgb_text}\n" \
                      f"ID: {label_to_update.id}"
            label_to_update.setToolTip(tooltip)

            # Then update all tooltips for complete counts
            self.update_tooltips()

        print(f"Note: Label '{label_to_update.id}' updated successfully.")

    def merge_labels(self, source_label, target_label):
        """
        Merges a source label into a target label. This is a global operation.
        1. Re-assigns all annotations from source to target.
        2. Scrubs the source_label from ALL machine_confidence dictionaries in the project.
        3. Deletes the source label.
        """
        # Make cursor busy
        with busy_cursor():
            print(f"Merging label '{source_label.short_label_code}' into '{target_label.short_label_code}'.")

            # Iterate through ALL rasters to update every existing mask.
            for raster in self.main_window.image_window.raster_manager.rasters.values():
                if raster.mask_annotation is not None:
                    mask_anno = raster.mask_annotation

                    source_cid = mask_anno.label_id_to_class_id_map.get(source_label.id)
                    target_cid = mask_anno.label_id_to_class_id_map.get(target_label.id)

                    if source_cid and target_cid:
                        # Find all pixels belonging to the source class
                        pixels_to_reassign = (mask_anno.mask_data % mask_anno.LOCK_BIT) == source_cid
                        # Re-assign them to the target class, preserving their locked status
                        mask_anno.mask_data[pixels_to_reassign] = target_cid + mask_anno.LOCK_BIT

                        # Clean up the old source label from the mask's maps
                        mask_anno.class_id_to_label_map.pop(source_cid, None)
                        mask_anno.label_id_to_class_id_map.pop(source_label.id, None)

            # --- GLOBAL CLEANUP OPERATION ---
            all_annotations = self.annotation_window.annotations_dict.values()

            for annotation in all_annotations:
                if annotation.label == source_label:
                    annotation.update_label(target_label)

                if annotation.machine_confidence:
                    annotation.machine_confidence.pop(source_label, None)

            # --- FINALIZING THE MERGE ---
            if self.active_label == source_label:
                self.set_active_label(target_label)

            if source_label in self.labels:
                self.labels.remove(source_label)
                self._short_code_map.pop(source_label.short_label_code.strip().lower(), None)
                source_label.deleteLater()

            self.update_label_count()
            self.reorganize_labels()

            current_image_path = self.annotation_window.current_image_path
            if current_image_path:
                self.annotation_window.set_image(current_image_path)
                self.update_annotation_count()

            self.sync_all_masks_with_labels()
            self.main_window.image_window.update_search_bars()
            self.update_tooltips()

            # After the merge, refresh the view of the currently displayed mask (only in mask editing mode).
            current_mask = self.annotation_window.current_mask_annotation
            if current_mask:
                current_mask.update_graphics_item()

    def open_bulk_map_dialog(self):
        """Open the BulkMapDialog and perform bulk mapping if accepted."""
        dialog = BulkMapDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            source_labels, target_label = dialog.get_selection()
            if source_labels and target_label:
                self.bulk_merge_labels(source_labels, target_label)

    def bulk_merge_labels(self, source_labels, target_label):
        """Merge multiple source labels into a single target label in batch."""
        # Validate inputs
        if not source_labels:
            QMessageBox.warning(self, "Invalid Selection", "No source labels selected.")
            return
        if target_label in source_labels:
            QMessageBox.warning(self, "Invalid Selection", "Target label cannot be one of the sources.")
            return

        # Make cursor busy
        with busy_cursor():
            self.main_window.status_bar.showMessage(
                f"Bulk merging {len(source_labels)} labels into '{target_label.short_label_code}'...", 5000
            )

            # Update all rasters once
            for raster in self.main_window.image_window.raster_manager.rasters.values():
                if raster.mask_annotation is not None:
                    mask_anno = raster.mask_annotation
                    for source_label in source_labels:
                        source_cid = mask_anno.label_id_to_class_id_map.get(source_label.id)
                        target_cid = mask_anno.label_id_to_class_id_map.get(target_label.id)

                        if source_cid and target_cid:
                            pixels_to_reassign = (mask_anno.mask_data % mask_anno.LOCK_BIT) == source_cid
                            mask_anno.mask_data[pixels_to_reassign] = target_cid + mask_anno.LOCK_BIT
                            mask_anno.class_id_to_label_map.pop(source_cid, None)
                            mask_anno.label_id_to_class_id_map.pop(source_label.id, None)

            # Update annotations and machine_confidence
            for annotation in list(self.annotation_window.annotations_dict.values()):
                if annotation.label in source_labels:
                    annotation.update_label(target_label)

                if getattr(annotation, 'machine_confidence', None):
                    for source_label in source_labels:
                        annotation.machine_confidence.pop(source_label, None)

            # Remove source labels from UI and internal list
            for source_label in list(source_labels):
                if source_label in self.labels:
                    try:
                        self.labels.remove(source_label)
                        self._short_code_map.pop(source_label.short_label_code.strip().lower(), None)
                    except ValueError:
                        pass
                    source_label.deleteLater()

            # Update active label
            if self.active_label in source_labels:
                self.set_active_label(target_label)

            # Final UI updates
            self.update_label_count()
            self.reorganize_labels()

            current_image_path = self.annotation_window.current_image_path
            if current_image_path:
                self.annotation_window.set_image(current_image_path)
                self.update_annotation_count()

            self.sync_all_masks_with_labels()
            self.main_window.image_window.update_search_bars()
            self.update_tooltips()

            current_mask = self.annotation_window.current_mask_annotation
            if current_mask:
                current_mask.update_graphics_item()

    def delete_label(self, label):
        """Delete the specified label and its associated annotations after confirmation."""
        if (label.short_label_code == "Review" and
                label.long_label_code == "Review" and
                label.color == QColor(255, 255, 255)):
            QMessageBox.warning(self,
                                "Cannot Delete Label",
                                "The 'Review' label cannot be deleted.")
            return

        if self.show_confirmation_dialog:
            msg_box = QMessageBox(self)
            msg_box.setIcon(QMessageBox.Question)
            msg_box.setWindowTitle("Confirm Delete")
            # Plain text: label codes are user input and may contain "<" etc.
            msg_box.setTextFormat(Qt.PlainText)
            msg_box.setText("Are you sure you want to delete this label?\n\n"
                            f"Short code: {label.short_label_code}\n"
                            f"Long code: {label.long_label_code}\n"
                            f"ID: {label.id}\n\n"
                            "This will delete all associated annotations.\n"
                            "This cannot be undone.")
            msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)

            checkbox = QCheckBox("Do not show this message again")
            msg_box.setCheckBox(checkbox)

            result = msg_box.exec_()

            if checkbox.isChecked():
                self.show_confirmation_dialog = False

            if result == QMessageBox.No:
                return

        # Make cursor busy
        with busy_cursor():
            # Get a list of all VECTOR annotations that will be deleted
            vector_annotations_to_delete = [
                anno for anno in self.annotation_window.annotations_dict.values()
                if anno.label.id == label.id and hasattr(anno, 'get_polygon')
            ]

            # Iterate through ALL rasters in the project to update every existing mask.
            for raster in self.main_window.image_window.raster_manager.rasters.values():
                # Only act on masks that have already been created (lazy-loading).
                if raster.mask_annotation is not None:
                    mask_anno = raster.mask_annotation

                    # 1. Clear pixels from VECTOR annotations being deleted
                    #    This finds all pixels under these polygons (locked or not)
                    #    and sets them to 0, removing the lock.
                    raster_vector_annos = [
                        anno for anno in vector_annotations_to_delete
                        if anno.image_path == raster.image_path
                    ]
                    if raster_vector_annos:
                        mask_anno.clear_pixels_for_annotations(raster_vector_annos)

                    # 2. Clear pixels from SEMANTIC mask for this class
                    #    This finds all remaining semantic pixels (locked or not)
                    #    and sets them to 0.
                    class_id_to_clear = mask_anno.label_id_to_class_id_map.get(label.id)
                    if class_id_to_clear:
                        mask_anno.clear_pixels_for_class(class_id_to_clear)
                        # Remove the label from the mask's internal maps to keep them clean
                        mask_anno.class_id_to_label_map.pop(class_id_to_clear, None)
                        mask_anno.label_id_to_class_id_map.pop(label.id, None)

            # If the currently visible mask was affected, refresh its view.
            current_mask = self.annotation_window.current_mask_annotation
            if current_mask:
                current_mask.update_graphics_item()

            # Store affected image paths before deletion to update them later
            affected_images = set()
            for annotation in self.annotation_window.annotations_dict.values():
                if annotation.label.id == label.id:
                    affected_images.add(annotation.image_path)

            # Remove from the LabelWindow
            self.labels.remove(label)
            self._short_code_map.pop(label.short_label_code.strip().lower(), None)
            label.deleteLater()

            # Delete annotations associated with the label
            self.annotation_window.delete_label_annotations(label)

            # Deleting a label cannot be undone, and older history can't be
            # kept either: entries hold annotations pointing at this Label
            # widget, which is now deleted. Undoing one would bring back
            # annotations carrying a dead label, and Qt raises RuntimeError on
            # its first use. Label merges get the same reset from set_image.
            self.annotation_window.action_stack.undo_stack.clear()
            self.annotation_window.action_stack.redo_stack.clear()

            # Reset active label if it was deleted
            if self.active_label == label:
                self.active_label = None
                if self.labels:
                    self.set_active_label(self.labels[0])
                else:
                    self.label_lock_button.setEnabled(False)

            # Update the LabelWindow
            self.update_labels_per_row()
            self.reorganize_labels()
            self.update_label_count()

            # Explicitly update affected images in the image window
            for image_path in affected_images:
                self.main_window.image_window.update_image_annotations(image_path)

            # Update the label map in the annotation window
            self.sync_all_masks_with_labels()

            # Update the search bars to remove the deleted label
            self.main_window.image_window.update_search_bars()
            self.update_tooltips()

    def cycle_labels(self, direction):
        """Cycle through VISIBLE labels in the specified direction (1 for down/next, -1 for up/previous)."""
        # 1. Get a list of currently visible labels from the master list.
        visible_labels = [label for label in self.labels if label.isVisible()]

        # 2. If no labels are visible (e.g., filter matches nothing), do nothing.
        if not visible_labels:
            return

        try:
            # 3. Find the index of the current active label within the VISIBLE list.
            # This will raise a ValueError if the active label is not visible or doesn't exist.
            current_idx = visible_labels.index(self.active_label)
            
            # 4. Calculate the new index, wrapping around the visible list.
            new_idx = (current_idx + direction) % len(visible_labels)
            
            # 5. Set the new active label from the visible list.
            self.set_active_label(visible_labels[new_idx])
        except ValueError:
            # This block runs if the active label was not found in the visible list.
            # In this case, simply select the first available visible label.
            self.set_active_label(visible_labels[0])

    def toggle_label_lock(self, checked):
        """Toggle between lock and unlock states"""
        # Check if select tool is active, if not, revert the button state and return
        if self.main_window.annotation_window.selected_tool != "select":
            self.label_lock_button.setChecked(False)  # Revert the toggle
            return

        # Prevent locking if no label is selected
        if checked and self.active_label is None:
            self.label_lock_button.setChecked(False)
            return

        if checked:
            self.label_lock_button.setIcon(self.main_window.lock_icon)
            self.label_lock_button.setToolTip("Label Locked")  # Changed
            # Set add, edit, and delete label to disabled
            self.add_label_button.setEnabled(False)
            self.delete_label_button.setEnabled(False)
            self.edit_label_button.setEnabled(False)
            if hasattr(self, 'bulk_map_button'):
                self.bulk_map_button.setEnabled(False)
            # Set the active label to locked
            self.locked_label = self.active_label
        else:
            self.label_lock_button.setIcon(self.main_window.unlock_icon)
            self.label_lock_button.setToolTip("Label Unlocked")  # Changed
            # Set add, edit, and delete label to enabled
            self.add_label_button.setEnabled(True)
            self.delete_label_button.setEnabled(True)
            self.edit_label_button.setEnabled(True)
            # Recompute bulk map enable state: enable when unlocked regardless of label count
            if hasattr(self, 'bulk_map_button'):
                self.bulk_map_button.setEnabled(True)
            # Reset the locked label
            self.locked_label = None

        # Set the label_locked attribute
        self.label_locked = checked

    def unlock_label_lock(self):
        """Unlock the label lock by unchecking the lock button."""
        # Triggers the signal to toggle_label_lock method
        self.label_lock_button.setChecked(False)

    def toggle_all_labels(self):
        """Toggle all label visibility checkboxes: check all if not all checked, uncheck all if all checked."""
        if not self.labels:
            return
        
        # Check if all labels are currently visible
        all_visible = all(label.is_visible for label in self.labels)
        
        # Toggle: if all visible, hide all; otherwise show all
        new_state = not all_visible
        
        # Make cursor busy
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        
        try:
            # Temporarily disconnect signals to prevent individual label processing
            for label in self.labels:
                label.visibility_checkbox.blockSignals(True)
            
            # Update all checkboxes without triggering signals
            # The icon sync rides on toggled too, so refresh it by hand
            for label in self.labels:
                label.visibility_checkbox.setChecked(new_state)
                label.sync_visibility_icon(new_state)

            # Reconnect signals
            for label in self.labels:
                label.visibility_checkbox.blockSignals(False)
            
            # Now perform a single batch update
            current_image_path = self.annotation_window.current_image_path
            
            if new_state:
                # Showing all labels - load all annotations at once
                if current_image_path:
                    # Get ALL annotations for current image that need loading
                    all_annotations_for_image = [
                        ann for ann in self.annotation_window.annotations_dict.values()
                        if ann.image_path == current_image_path
                    ]
                    
                    # Find unloaded annotations
                    unloaded_annotations = [
                        ann for ann in all_annotations_for_image
                        if ann.graphics_item is None or ann.graphics_item.scene() is None
                    ]
                    
                    # Load them all at once with progress bar
                    if unloaded_annotations:
                        QApplication.restoreOverrideCursor()
                        self.annotation_window.load_annotations(
                            image_path=current_image_path,
                            annotations=unloaded_annotations
                        )
                        QApplication.setOverrideCursor(Qt.WaitCursor)
                    else:
                        # Just show already-loaded annotations
                        for annotation in all_annotations_for_image:
                            self.annotation_window.set_annotation_visibility(annotation, force_visibility=True)
                
                # Update mask to show all labels
                mask = self.annotation_window.current_mask_annotation
                if mask:
                    all_label_ids = {label.id for label in self.labels}
                    mask.update_visible_labels(all_label_ids)
            else:
                # Hiding all labels - hide all annotations
                for annotation in self.annotation_window.annotations_dict.values():
                    self.annotation_window.set_annotation_visibility(annotation, force_visibility=False)

                # Update mask to hide all labels
                mask = self.annotation_window.current_mask_annotation
                if mask:
                    mask.update_visible_labels(set())

            # Update the scene once
            self.annotation_window.update_scene()

            # Match per-label behavior: refresh phantom annotations, repaint viewport,
            # and restore focus so visibility changes appear immediately.
            try:
                self.annotation_window.refresh_phantom_annotations()
            except Exception:
                pass

            try:
                vp = self.annotation_window.viewport()
                if vp is not None:
                    vp.repaint()
            except Exception:
                pass

            try:
                self.annotation_window.setFocus(Qt.OtherFocusReason)
            except Exception:
                pass

            # Update annotation counts to reflect visibility changes
            try:
                self.update_annotation_count()
            except Exception:
                pass

            # Notify 3D viewer of bulk visibility change
            for label in self.labels:
                self.labelVisibilityChanged.emit(label, new_state)

        finally:
            # Restore cursor
            QApplication.restoreOverrideCursor()

    def filter_labels(self):
        """Filter labels based on the text in the filter bar."""
        filter_text = self.filter_bar.text().strip().lower()
        
        for label in self.labels:
            # Show label if filter text is empty or if it matches short or long code
            should_show = (not filter_text or
                           filter_text in label.short_label_code.lower() or
                           filter_text in label.long_label_code.lower())
            label.setVisible(should_show)
        
        # Update the layout after filtering
        self.reorganize_labels()

    def update_tooltips(self):
        """Refresh the per-label counts: the row tooltips and, when shown, the count bars.

        Debounced by COUNT_REFRESH_DEBOUNCE_MS: every call restarts the wait,
        so a burst of calls costs one refresh, after it ends. This is called for
        every raster whose counts change (see ImageWindow.update_image_annotations)
        and each refresh walks every raster. Some callers also fire before the
        raster's label_counts have caught up with the change, which a tooltip
        hides but a count bar shows as an off-by-one.
        """
        self._counts_timer.start()

    def _refresh_label_counts(self):
        """Recount annotations per label, for the current image and the whole project."""
        image_window = getattr(self.main_window, 'image_window', None)
        if image_window is None:
            return

        # Get current raster for cached counts
        current_raster = image_window.current_raster
        image_counts = dict(getattr(current_raster, 'label_counts', None) or {})

        # PRE-COMPUTE total counts across all rasters in one pass
        total_counts = {}
        for raster in image_window.raster_manager.rasters.values():
            if hasattr(raster, 'label_counts'):
                for label_code, count in raster.label_counts.items():
                    total_counts[label_code] = total_counts.get(label_code, 0) + count

        self._image_counts = image_counts
        self._project_counts = total_counts
        # Annotations changed, so the field guide's examples may have too
        self._field_guide_cache.clear()

        # Now update tooltips using pre-computed data
        for label in self.labels:
            current_count = image_counts.get(label.short_label_code, 0)
            total_count = total_counts.get(label.short_label_code, 0)

            # Get RGB color values
            rgb = label.color.getRgb()
            rgb_text = f"RGB({rgb[0]}, {rgb[1]}, {rgb[2]})"

            tooltip = f"{label.long_label_code}\n" \
                      f"Current image: {current_count} annotations\n" \
                      f"Total project: {total_count} annotations\n" \
                      f"Color: {rgb_text}\n" \
                      f"ID: {label.id}"
            label.setToolTip(tooltip)

        self._apply_count_bars()

    # --- Count bars ---

    def _build_count_menu(self):
        """Build the count bars button's menu: what to count."""
        menu = QMenu(self)

        scope_group = QActionGroup(menu)
        scope_group.setExclusive(True)
        self.count_scope_actions = {}
        for scope in (COUNT_SCOPE_IMAGE, COUNT_SCOPE_PROJECT):
            action = menu.addAction(COUNT_SCOPE_NAMES[scope])
            action.setCheckable(True)
            action.setChecked(scope == self.count_scope)
            action.setActionGroup(scope_group)
            action.triggered.connect(lambda checked, s=scope: self.set_count_scope(s))
            self.count_scope_actions[scope] = action
        return menu

    def _update_count_bars_tooltip(self):
        """Describe the count bars button's current state."""
        state = COUNT_SCOPE_NAMES[self.count_scope] if self.count_bars_enabled else "Off"
        self.count_bars_button.setToolTip(f"Annotations Per Label: {state}\n"
                                          "Click to toggle, use the arrow to choose what is counted")

    def set_count_bars_enabled(self, enabled):
        """Show or hide the count bars on the Label rows."""
        self.count_bars_enabled = bool(enabled)
        if self.count_bars_button.isChecked() != self.count_bars_enabled:
            self.count_bars_button.setChecked(self.count_bars_enabled)
        self._update_count_bars_tooltip()
        self._apply_count_bars()

    def set_count_scope(self, scope):
        """Count annotations on the current image or across the whole project.

        Choosing a scope while the bars are off turns them on; picking what to
        count is as clear a request to see the counts as clicking the button.
        """
        self.count_scope = scope
        self.count_scope_actions[scope].setChecked(True)
        if not self.count_bars_enabled:
            self.set_count_bars_enabled(True)
            return
        self._update_count_bars_tooltip()
        self._apply_count_bars()

    def _start_count_bar(self, label):
        """Start a new row as an empty bar, not as a full-width plain label that shrinks on the next refresh."""
        if self.count_bars_enabled:
            label.set_count_bar(0, 0.0)

    def _apply_count_bars(self):
        """Push the latest counts onto the Label rows, or return them to plain labels.

        Bars are scaled by the square root of the count. Benthic label sets are
        long-tailed -- a substrate class in the thousands, rare taxa in the
        tens -- and on a linear scale the tail is a column of slivers. The
        numbers on the rows are always the true counts.
        """
        if not self.count_bars_enabled:
            for label in self.labels:
                label.set_count_bar(None)
            return

        counts = self._image_counts if self.count_scope == COUNT_SCOPE_IMAGE else self._project_counts
        values = [counts.get(label.short_label_code, 0) for label in self.labels]
        # Every label, filtered out or not, so the scale holds still while filtering
        peak = max(values, default=0)

        for label, count in zip(self.labels, values):
            fraction = math.sqrt(count) / math.sqrt(peak) if peak > 0 else 0.0
            label.set_count_bar(count, fraction)


def color_button_style(color):
    """Fill a button with a label's color, with text that can be read on it."""
    text_color = "#000000" if qGray(color.rgb()) > 128 else "#ffffff"
    return f"background-color: {color.name()}; color: {text_color};"


class AddLabelDialog(QDialog):
    def __init__(self, label_window, parent=None):
        """Initialize the AddLabelDialog."""
        super().__init__(parent)
        self.label_window = label_window

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Add Label")
        self.setMinimumWidth(app_theme.scale_int(320))
        self.setObjectName("AddLabelDialog")

        self.layout = QVBoxLayout(self)

        self.short_label_input = QLineEdit(self)
        self.short_label_input.setPlaceholderText("Short Label (max 10 characters)")
        self.short_label_input.setMaxLength(10)
        self.short_label_input.setToolTip("Short code for the label, used in displays and exports.\nMaximum 10 characters.")
        self.layout.addWidget(self.short_label_input)

        self.long_label_input = QLineEdit(self)
        self.long_label_input.setPlaceholderText("Long Label")
        self.long_label_input.setToolTip("Descriptive long name for the label.\nUsed in reports and documentation.")
        self.layout.addWidget(self.long_label_input)

        self.color_button = QPushButton("Select Color", self)
        self.color_button.clicked.connect(self.select_color)
        self.color_button.setToolTip("Choose a color for visualizing this label in the image viewport.")
        self.layout.addWidget(self.color_button)

        self.button_box = QHBoxLayout()
        self.button_box.addStretch()
        self.ok_button = mark_primary(QPushButton("OK", self))
        self.ok_button.clicked.connect(self.validate_and_accept)
        self.ok_button.setToolTip("Create the new label with the specified properties.")
        self.button_box.addWidget(self.ok_button)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close without creating a label.")
        self.button_box.addWidget(self.cancel_button)

        self.layout.addLayout(self.button_box)

        self.color = self.generate_random_color()
        self.update_color_button()
        
    def showEvent(self, event):
        """Handle the show event for the dialog."""
        super().showEvent(event)
        self.label_window.annotation_window.unselect_annotations()  # Unselect any annotations when dialog opens

    def generate_random_color(self):
        """Generate a random QColor."""
        return QColor(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

    def update_color_button(self):
        """Update the color button's background color."""
        self.color_button.setStyleSheet(color_button_style(self.color))

    def select_color(self):
        """Open a color dialog to select the label color."""
        color = QColorDialog.getColor(self.color, self, "Select Label Color")
        if color.isValid():
            self.color = color
            self.update_color_button()

    def get_label_details(self):
        """Return the entered short label, long label, and selected color."""
        return self.short_label_input.text(), self.long_label_input.text(), self.color

    def validate_and_accept(self):
        """Validate the input fields and accept the dialog if valid."""
        short_label_code = self.short_label_input.text().strip()
        long_label_code = self.long_label_input.text().strip()

        # Check if the label already exists
        label_exists = self.label_window.label_exists(short_label_code, long_label_code)

        if not short_label_code or not long_label_code:
            QMessageBox.warning(self, "Input Error", "Both short and long label codes are required.")
        elif label_exists:
            QMessageBox.warning(self, "Label Exists", "A label with the same short and long name already exists.")
        else:
            self.accept()


class EditLabelDialog(QDialog):
    def __init__(self, label_window, label, parent=None):
        """Initialize the EditLabelDialog."""
        super().__init__(parent)
        self.label_window = label_window
        self.label = label

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Edit Label")
        self.setMinimumWidth(app_theme.scale_int(320))
        self.setObjectName("EditLabelDialog")

        self.layout = QVBoxLayout(self)

        self.short_label_input = QLineEdit(self.label.short_label_code, self)
        self.short_label_input.setPlaceholderText("Short Label (max 10 characters)")
        self.short_label_input.setToolTip("Short code for the label, used in displays and exports.\nMaximum 10 characters.")
        # Allow existing longer short codes
        if len(self.label.short_label_code) <= 10:
            self.short_label_input.setMaxLength(10)
        self.layout.addWidget(self.short_label_input)

        self.long_label_input = QLineEdit(self.label.long_label_code, self)
        self.long_label_input.setPlaceholderText("Long Label")
        self.long_label_input.setToolTip("Descriptive long name for the label.\nUsed in reports and documentation.")
        self.layout.addWidget(self.long_label_input)

        self.color_button = QPushButton("Select Color", self)
        self.color_button.clicked.connect(self.select_color)
        self.color_button.setToolTip("Choose a color for visualizing this label in the image viewport.")
        self.layout.addWidget(self.color_button)

        self.button_box = QHBoxLayout()
        self.button_box.addStretch()
        self.ok_button = mark_primary(QPushButton("OK", self))
        self.ok_button.clicked.connect(self.validate_and_accept)
        self.ok_button.setToolTip("Apply changes to the label.")
        self.button_box.addWidget(self.ok_button)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close without saving changes.")
        self.button_box.addWidget(self.cancel_button)

        self.layout.addLayout(self.button_box)

        self.color = self.label.color
        self.update_color_button()
        
    def showEvent(self, event):
        """Handle the show event for the dialog."""
        super().showEvent(event)
        self.label_window.annotation_window.unselect_annotations()  # Unselect any annotations when dialog opens

    def update_color_button(self):
        """Update the color button's background color."""
        self.color_button.setStyleSheet(color_button_style(self.color))

    def select_color(self):
        """Open a color dialog to select the label color."""
        color = QColorDialog.getColor(self.color, self, "Select Label Color")
        if color.isValid():
            self.color = color
            self.update_color_button()

    def get_edited_details(self):
        """Return the new details entered by the user."""
        return (
            self.short_label_input.text().strip(),
            self.long_label_input.text().strip(),
            self.color
        )

    def validate_and_accept(self):
        """Validate input and signal the LabelWindow to perform the update or merge."""
        if self.label.short_label_code == 'Review' and self.label.long_label_code == 'Review':  # Simplified check
            QMessageBox.warning(self, "Cannot Edit Label", "The 'Review' label cannot be edited.")
            return

        new_short, new_long, new_color = self.get_edited_details()

        if not new_short or not new_long:
            QMessageBox.warning(self, "Input Error", "Both short and long label codes are required.")
            return

        # Use the improved, case-insensitive search and ask for None on failure
        existing_label = self.label_window.get_label_by_codes(new_short, new_long, return_review=False)

        if existing_label and existing_label.id != self.label.id:
            # --- MERGE PATH ---
            
            # Construct a more informative message for the user.
            title = "Merge Labels?"
            text = (f"A label with these codes ('{existing_label.short_label_code}') already exists.\n\n"
                    f"Do you want to merge all annotations from '{self.label.short_label_code}' "
                    f"into '{existing_label.short_label_code}'?")
            
            informative_text = (
                "<b>This action has the following consequences:</b><br>"
                "<ul>"
                "<li>All annotations will be reassigned.</li>"
                "<li>The original label ('{s_code}') will be deleted.</li>"
                "<li>For annotations with machine predictions, the confidence score for '{s_code}' "
                "will be <b>removed</b>, and the score for '{e_code}' will be kept if it exists."
                "</ul>"
            ).format(s_code=self.label.short_label_code, e_code=existing_label.short_label_code)

            msg_box = QMessageBox(self)
            msg_box.setIcon(QMessageBox.Question)
            msg_box.setWindowTitle(title)
            msg_box.setText(text)
            msg_box.setInformativeText(informative_text)
            msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            msg_box.setDefaultButton(QMessageBox.No)
            
            reply = msg_box.exec_()

            if reply == QMessageBox.Yes:
                # Tell LabelWindow to perform the merge.
                self.label_window.merge_labels(source_label=self.label, target_label=existing_label)
                self.accept()
            else:
                return  # User cancelled the merge.
        else:
            # --- EDIT PATH ---
            self.label_window.update_label_properties(
                label_to_update=self.label,
                new_short=new_short,
                new_long=new_long,
                new_color=new_color
            )
            self.accept()


class BulkMapDialog(QDialog):
    """Dialog to select multiple source labels and a single target label for bulk mapping."""
    def __init__(self, label_window, parent=None):
        super().__init__(parent)
        self.label_window = label_window

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Map Labels (bulk)")
        self.setObjectName("BulkMapDialog")

        self.layout = QVBoxLayout(self)

        self.info_label = QLabel("Select source labels and choose a target label:", self)
        self.layout.addWidget(self.info_label)

        # Quick-select buttons
        select_btn_row = QHBoxLayout()
        self.select_all_button = QPushButton("Select All", self)
        self.select_all_button.clicked.connect(self.select_all)
        self.select_all_button.setToolTip("Select all labels as source for mapping.")
        select_btn_row.addWidget(self.select_all_button)

        self.unselect_all_button = QPushButton("Unselect All", self)
        self.unselect_all_button.clicked.connect(self.unselect_all)
        self.unselect_all_button.setToolTip("Deselect all labels.")
        select_btn_row.addWidget(self.unselect_all_button)

        self.layout.addLayout(select_btn_row)

        self.list_widget = QListWidget(self)
        self.list_widget.itemChanged.connect(self._on_item_changed)
        self.list_widget.setToolTip("Check the labels you want to map (source labels).\nSelected labels cannot be the target.")
        self.layout.addWidget(self.list_widget)

        self.target_combo = QComboBox(self)
        self.target_combo.setToolTip("Choose the target label to map all selected source labels into.")
        self.layout.addWidget(self.target_combo)

        # Buttons
        self.button_box = QHBoxLayout()
        self.button_box.addStretch()
        self.ok_button = mark_primary(QPushButton("OK", self))
        self.ok_button.clicked.connect(self._on_ok)
        self.ok_button.setEnabled(False)
        self.ok_button.setToolTip("Apply the mapping: merge all selected source labels into the target label.")
        self.button_box.addWidget(self.ok_button)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close without mapping.")
        self.button_box.addWidget(self.cancel_button)

        self.layout.addLayout(self.button_box)

        self._populate_lists()

    def showEvent(self, event):
        super().showEvent(event)
        # Unselect annotations like other dialogs
        self.label_window.annotation_window.unselect_annotations()

    def _populate_lists(self):
        """Populate the source list and target combo excluding the Review label."""
        self.list_widget.clear()
        self.target_combo.clear()

        # Add all non-Review labels to the source (checkable) list
        for label in self.label_window.labels:
            if label.short_label_code == "Review" and label.long_label_code == "Review":
                continue
            item = QListWidgetItem(label.short_label_code)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            item.setData(Qt.UserRole, label)
            self.list_widget.addItem(item)

        # Add all labels (including Review) to the target combo
        for label in self.label_window.labels:
            self.target_combo.addItem(label.short_label_code, label)

        self._update_ok_state()

    def _on_item_changed(self, item):
        # When sources change, ensure target combo doesn't allow selecting a source
        checked_labels = self._checked_labels()
        # Rebuild combo while preserving previously selected non-source if possible
        current_data = self.target_combo.currentData()
        self._rebuild_target_combo(checked_labels, current_data)
        self._update_ok_state()

    def _rebuild_target_combo(self, checked_labels, current_data=None):
        """Helper to rebuild the target combo excluding checked source labels."""
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        for label in self.label_window.labels:
            # Allow Review as a target but skip any labels chosen as sources
            if label in checked_labels:
                continue
            self.target_combo.addItem(label.short_label_code, label)
        # Try to restore selection if still valid
        if current_data and current_data not in checked_labels:
            idx = self.target_combo.findData(current_data)
            if idx >= 0:
                self.target_combo.setCurrentIndex(idx)
        self.target_combo.blockSignals(False)

    def _checked_labels(self):
        labels = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.Checked:
                labels.append(item.data(Qt.UserRole))
        return labels

    def _update_ok_state(self):
        sources = self._checked_labels()
        target = self.target_combo.currentData()
        ok_enabled = bool(sources) and (target is not None)
        # Ensure target not in sources (shouldn't happen due to combo rebuild)
        if target and target in sources:
            ok_enabled = False
        self.ok_button.setEnabled(ok_enabled)

    def select_all(self):
        """Select all source labels (check all checkable items)."""
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setCheckState(Qt.Checked)
        # After changing checks, rebuild target combo and update state
        checked = self._checked_labels()
        current_data = self.target_combo.currentData()
        self._rebuild_target_combo(checked, current_data)
        self._update_ok_state()

    def unselect_all(self):
        """Unselect all source labels (uncheck all checkable items)."""
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setCheckState(Qt.Unchecked)
        # After changing checks, rebuild target combo and update state
        checked = self._checked_labels()
        current_data = self.target_combo.currentData()
        self._rebuild_target_combo(checked, current_data)
        self._update_ok_state()

    def _on_ok(self):
        self.accept()

    def get_selection(self):
        """Return (source_labels, target_label)."""
        sources = self._checked_labels()
        target = self.target_combo.currentData()
        return sources, target
