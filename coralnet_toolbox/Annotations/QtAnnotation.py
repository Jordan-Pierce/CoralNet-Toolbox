import os
import uuid

import cv2
import math
import numpy as np

from enum import Enum, auto

from PyQt5.QtGui import QColor, QPen, QBrush, QPainterPath, QFont, QPainter, QPolygonF
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QPointF, QRectF
from PyQt5.QtWidgets import (QGraphicsRectItem, QGraphicsItem,
                             QGraphicsScene, QGraphicsItemGroup, QGraphicsSimpleTextItem,
                             QGraphicsPathItem)

from coralnet_toolbox.QtLabelWindow import Label

from coralnet_toolbox.utilities import convert_scale_units
from coralnet_toolbox.utilities import get_view_scale


# ----------------------------------------------------------------------------------------------------------------------
# Enums and module-level helpers
# ----------------------------------------------------------------------------------------------------------------------


class RenderMode(Enum):
    """Explicit render mode for each Annotation.

    PHANTOM — Unselected; no Qt items. Rendered via the merged read-only path
              in BaseCanvas.
    FULL    — Selected; owns a complete QGraphicsItemGroup with shape,
              crosshair, bounding-box, and tag.
    """
    PHANTOM = auto()
    FULL = auto()


# Bumped whenever any annotation's geometry changes. Caches keyed on shape --
# currently the canvas's click index -- compare against this instead of trying
# to observe every mutation site individually. Conservative by design: one
# annotation moving invalidates every such cache, which is the right trade when
# geometry edits are user-paced and the readers run per click.
_GEOMETRY_EPOCH = 0


def bump_geometry_epoch():
    """Record that some annotation's shape changed."""
    global _GEOMETRY_EPOCH
    _GEOMETRY_EPOCH += 1


def geometry_epoch():
    """Current geometry generation; compare for cache validity."""
    return _GEOMETRY_EPOCH


# Bumped whenever the *set* of annotations changes -- an add or a delete.
# Geometry epoch cannot cover this: a cache holding annotations that no longer
# exist, or missing ones that now do, is stale without any shape having moved.
# The canvas's click index needs both, and used to get membership implicitly by
# being rebuilt from whatever the phantom layer last drew. That coupling is
# what made a deselected annotation unclickable: the incremental single-group
# rebuild redraws the layer without ever revisiting the index's source list.
_MEMBERSHIP_EPOCH = 0


def bump_membership_epoch():
    """Record that an annotation was added or removed."""
    global _MEMBERSHIP_EPOCH
    _MEMBERSHIP_EPOCH += 1


def membership_epoch():
    """Current membership generation; compare for cache validity."""
    return _MEMBERSHIP_EPOCH


def create_pen(color: QColor, is_selected: bool, verified: bool = True) -> QPen:
    """Return a QPen styled for the given annotation state.

    Extracted from ``Annotation._create_pen`` so that ``BaseCanvas`` and any
    other renderer can call it without access to an Annotation instance,
    eliminating the copy-paste duplication that previously existed in
    ``_render_annotations_readonly``.

    Args:
        color:        The annotation's label colour (QColor).
        is_selected:  Whether the annotation is in a selected state.
        verified:     If False, unverified annotations use a black pen.

    Returns:
        A fully configured QPen.
    """
    if is_selected:
        pen_color = QColor(color) if verified else QColor(0, 0, 0)
        pen_color.setAlpha(255)
        pen = QPen(pen_color.lighter(130), 2.5)
        pen.setDashPattern([4, 4])
        pen.setCapStyle(Qt.FlatCap)
        pen.setJoinStyle(Qt.MiterJoin)
        pen.setCosmetic(True)
        return pen
    else:
        pen_color = QColor(color)
        pen_color.setAlpha(255)
        pen = QPen(pen_color, 2, Qt.SolidLine)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        pen.setCosmetic(True)
        return pen


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class OptimizedPathItem(QGraphicsPathItem):
    """A path item that dynamically switches between high-res and low-res geometry based on zoom level."""
    def __init__(self, high_res_path, low_res_path):
        super().__init__()
        self.high_res_path = high_res_path
        self.low_res_path = low_res_path
        
        # Set the item's path to the low-res one by default for faster shape() calculations
        self.setPath(self.low_res_path)

    def set_cached_bounding_rect(self, rect: QRectF):
        """Cache the bounding rect to avoid expensive recalculation."""
        self._cached_rect = rect

    def boundingRect(self):
        """Return the pre-calculated bounding rect instantly."""
        if hasattr(self, '_cached_rect'):
            return self._cached_rect
        return super().boundingRect()

    def paint(self, painter, option, widget=None):
        # Calculate the Level of Detail (Zoom factor)
        lod = option.levelOfDetailFromTransform(painter.worldTransform())

        # Grab the current pen
        pen = self.pen()

        # If zoomed out significantly (e.g., < 0.4x scale), use simplified geometry
        # and turn off cosmetic pens, using a fixed physical width.
        if lod < 0.4:
            pen.setCosmetic(False)
            pen.setWidthF(2.0 / lod)  # Approximate visual thickness
            painter.setPen(pen)
            painter.setBrush(self.brush())
            # Paint the fast, simplified polygon
            painter.drawPath(self.low_res_path)
        else:
            # Normal viewing: Keep the beautiful cosmetic pens and exact geometry
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(self.brush())
            # Paint the exact, pixel-perfect polygon
            painter.drawPath(self.high_res_path)


class FloatingTagItem(QGraphicsSimpleTextItem):
    # Minimum annotation width/height in screen pixels before the tag is suppressed.
    # The badge itself is ~50-70px wide, so hiding below 80px keeps the tag from
    # being larger than the annotation it describes.
    LOD_MIN_SCREEN_PX = 80

    def __init__(self, text, bg_color, annotation_scene_size=None, parent=None):
        super().__init__(text, parent)
        self.bg_color = QColor(bg_color)

        # annotation_scene_size: (width, height) of the parent annotation in scene
        # coordinates.  When supplied, the tag is hidden when the annotation's
        # on-screen footprint shrinks below LOD_MIN_SCREEN_PX in either dimension.
        self._ann_scene_size = annotation_scene_size

        # Ensure the background is fully opaque for readability
        self.bg_color.setAlpha(255)

        # --- SMART TEXT CONTRAST ---
        # Calculate how bright the label color is (0.0 to 1.0)
        luminance = (0.299 * bg_color.red() + 0.587 * bg_color.green() + 0.114 * bg_color.blue()) / 255

        # If the background is bright, use black text. If it's dark, use white text!
        text_color = QColor(self.bg_color)
        text_color = text_color.darker(200) if luminance > 0.5 else text_color.lighter(200)

        # Make the text darker than the background color for contrast
        text_color.setAlpha(255)
        self.setBrush(QBrush(text_color))

        # Set a crisp, modern font
        font = QFont("Arial", 6, QFont.Bold)
        self.setFont(font)

        # THE MAGIC FLAG: Keeps the tag readable at any zoom level
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)

        # Sorts the tag above its siblings inside the annotation's group.
        # The group as a whole is placed by create_graphics_item.
        self.setZValue(20)

    def _should_suppress(self):
        """Return True when the annotation is too small on-screen to warrant a tag.

        Uses the view's current scene→screen scale (get_view_scale(), rotation-safe)
        combined with the annotation's scene-space bounding size so that large
        annotations show their tags sooner than small ones.
        """
        if self._ann_scene_size is None:
            return False
        try:
            scene = self.scene()
            if not scene:
                return False
            views = scene.views()
            if not views:
                return False
            scale = get_view_scale(views[0].transform())  # scene px → screen px
            ann_w, ann_h = self._ann_scene_size
            return (ann_w * scale < self.LOD_MIN_SCREEN_PX or
                    ann_h * scale < self.LOD_MIN_SCREEN_PX)
        except Exception:
            return False

    def paint(self, painter, option, widget):
        """Override paint to draw a custom rounded background behind the text."""
        # LOD: skip entirely when the annotation is too small on screen
        if self._should_suppress():
            return

        painter.setRenderHint(QPainter.Antialiasing)

        # Get the bounding box of the text itself
        text_rect = self.boundingRect()

        # Add a few pixels of padding around the text
        pad_x, pad_y = 3, 1
        bg_rect = QRectF(text_rect.x() - pad_x,
                         text_rect.y() - pad_y,
                         text_rect.width() + pad_x * 2,
                         text_rect.height() + pad_y * 2)

        # Draw the rounded pill/badge background
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(self.bg_color))
        painter.drawRoundedRect(bg_rect, 4, 4)  # 4px corner radius

        # Draw the actual text on top
        super().paint(painter, option, widget)
        
        
class Annotation(QObject):
    selected = pyqtSignal(object)
    colorChanged = pyqtSignal(QColor)
    annotationDeleted = pyqtSignal(object)
    annotationUpdated = pyqtSignal(object)
    verifiedChanged = pyqtSignal(object)
    is_mask_annotation = False

    def __init__(self,
                 label: 'Label',
                 image_path: str,
                 transparency: int = 128,
                 show_confidence: bool = True):
        """Initialize an annotation object with a shared label reference."""
        super().__init__()
        self.id = str(uuid.uuid4())

        self.label = label

        self.image_path = image_path
        self.is_selected = False
        self.graphics_item = None
        self.transparency = transparency
        self.user_confidence = {self.label: 1.0}
        self.machine_confidence = {}
        self.verified = True
        self.data = {}
        # Schema-governed metadata (see coralnet_toolbox/MetaData). Sparse by
        # design: only values that differ from their field default are stored,
        # so an untouched annotation costs nothing to serialize.
        self.metadata = {}
        self.rasterio_src = None
        self.cropped_image = None
        self._cached_cropped_image_graphic = None

        self.show_confidence = show_confidence

        self.center_xy = None
        self.annotation_size = None
        self.tolerance = 0.1
        
        self.scale_x: float | None = None
        self.scale_y: float | None = None
        self.scale_units: str | None = None

        self.center_graphics_item = None
        self.bounding_box_graphics_item = None
        self.dimension_tag_item = None

        self.graphics_item_group = None
        self.tag_item = None

        # Explicit render mode — eliminates the need to infer state from the
        # combination of is_selected + graphics_item_group is None.
        self.render_mode = RenderMode.PHANTOM
        self._signals_connected = False
        # Cached QPainterPath for the phantom renderer. Invalidated whenever the
        # graphics item is rebuilt (every geometry mutation funnels through
        # update_graphics_item in all subclasses).
        self._cached_painter_path = None

    def contains_point(self, point: QPointF) -> bool:
        """Check if the annotation contains a given point."""
        raise NotImplementedError("Subclasses must implement this method.")

    def create_cropped_image(self, rasterio_src):
        """Create a cropped image from the annotation area."""
        # Clear cached graphic when creating new cropped image
        self._cached_cropped_image_graphic = None
        raise NotImplementedError("Subclasses must implement this method.")

    def get_area(self):
        """Calculate the area of the annotation."""
        raise NotImplementedError("Subclasses must implement this method.")

    def get_perimeter(self):
        """Calculate the perimeter of the annotation."""
        raise NotImplementedError("Subclasses must implement this method.")
    
    def get_scaled_area(self) -> tuple[float, str] | None:
        """
        Calculates the real-world area if scale is available.

        Returns:
            tuple (float, str): The scaled area and its units (e.g., 'm'),
                                or None if scale is not set.
        """
        if self.scale_x and self.scale_y and self.scale_units:
            try:
                pixel_area = self.get_area()
                scaled_area = pixel_area * (self.scale_x * self.scale_y)
                # Returned at full precision: the value is in square metres and
                # callers convert it to the display unit before rounding. Rounding
                # here would zero out anything under 0.005 m2 in every unit.
                return scaled_area, self.scale_units
            except (NotImplementedError, TypeError):
                return None
        return None

    def get_scaled_perimeter(self) -> tuple[float, str] | None:
        """
        Calculates the real-world perimeter if scale is available.
        Assumes scale_x is the representative scale factor.

        Returns:
            tuple (float, str): The scaled perimeter and its units (e.g., 'm'),
                                or None if scale is not set.
        """
        if self.scale_x and self.scale_units:
            try:
                pixel_perimeter = self.get_perimeter()
                # Use scale_x as the primary factor.
                # Our ScaleTool sets x and y to be the same.
                scaled_perimeter = pixel_perimeter * self.scale_x
                # Full precision; the caller rounds after converting units
                return scaled_perimeter, self.scale_units
            except (NotImplementedError, TypeError):
                return None
        return None

    def get_morphology(self) -> dict | None:
        """
        Calculate advanced morphology metrics for the annotation.
        
        This base implementation returns None. Subclasses that support
        morphology calculations (e.g., PolygonAnnotation) should override
        this method to return a dictionary of metrics.
        
        Returns:
            dict | None: A dictionary containing morphology metrics, or None
                        if morphology is not supported for this annotation type.
        """
        return None

    def _apply_scale_to_morphology(self, raw_metrics: dict) -> dict:
        """
        Helper method to compute unitless ratios and optionally add scaled values.
        
        Args:
            raw_metrics: Dictionary containing raw pixel values:
                - major_axis: Length of major axis in pixels
                - minor_axis: Length of minor axis in pixels  
                - hull_area: Area of convex hull in pixels²
                - hull_perimeter: Perimeter of convex hull in pixels
                - area: Area of annotation in pixels²
                - perimeter: Perimeter of annotation in pixels
                - orientation: Rotation angle in degrees (optional)
                - bbox_width: Bounding box width in pixels (optional)
                - bbox_height: Bounding box height in pixels (optional)
        
        Returns:
            dict: A flat dictionary containing all calculated metrics including:
                - Unitless ratios (aspect_ratio, roundness, circularity, solidity, convexity,
                  elongation, eccentricity, rectangularity, compactness)
                - Raw pixel values
                - Scaled values with units (if scale is available)
        """
        result = {}
        
        # Extract raw values
        major_axis = raw_metrics.get('major_axis', 0)
        minor_axis = raw_metrics.get('minor_axis', 0)
        hull_area = raw_metrics.get('hull_area', 0)
        hull_perimeter = raw_metrics.get('hull_perimeter', 0)
        area = raw_metrics.get('area', 0)
        perimeter = raw_metrics.get('perimeter', 0)
        orientation = raw_metrics.get('orientation', None)
        bbox_width = raw_metrics.get('bbox_width', None)
        bbox_height = raw_metrics.get('bbox_height', None)
        
        # Store raw pixel values
        result['major_axis'] = major_axis
        result['minor_axis'] = minor_axis
        result['hull_area'] = hull_area
        result['hull_perimeter'] = hull_perimeter
        
        # Store orientation if available
        if orientation is not None:
            result['orientation'] = orientation
        
        # Calculate unitless ratios (these are scale-invariant)
        # Aspect Ratio: major / minor (elongation measure)
        if minor_axis > 0:
            result['aspect_ratio'] = major_axis / minor_axis
        else:
            result['aspect_ratio'] = None
        
        # Roundness: 4 * area / (π * major_axis²)
        # Measures how close to a circle based on major axis
        if major_axis > 0:
            result['roundness'] = (4 * area) / (math.pi * major_axis * major_axis)
        else:
            result['roundness'] = None
        
        # Circularity: 4π * area / perimeter²
        # Perfect circle = 1.0, more complex shapes < 1.0
        if perimeter > 0:
            result['circularity'] = (4 * math.pi * area) / (perimeter * perimeter)
        else:
            result['circularity'] = None
        
        # Compactness: perimeter² / area
        # Inverse of circularity, perfect circle = 4π
        if area > 0:
            result['compactness'] = (perimeter * perimeter) / area
        else:
            result['compactness'] = None
        
        # Solidity: area / hull_area
        # Measures convexity of shape (1.0 = fully convex)
        if hull_area > 0:
            result['solidity'] = area / hull_area
        else:
            result['solidity'] = None
        
        # Convexity: hull_perimeter / perimeter
        # Measures boundary smoothness (1.0 = perfectly smooth convex boundary)
        if perimeter > 0:
            result['convexity'] = hull_perimeter / perimeter
        else:
            result['convexity'] = None
        
        # Elongation: 1 - (minor_axis / major_axis)
        # Measures how stretched the shape is (0 = circle, 1 = line)
        if major_axis > 0:
            result['elongation'] = 1 - (minor_axis / major_axis)
        else:
            result['elongation'] = None
        
        # Rectangularity: area / (bbox_width * bbox_height)
        # Measures how well the shape fills its bounding box (1.0 = rectangle)
        if bbox_width is not None and bbox_height is not None and bbox_width * bbox_height > 0:
            result['rectangularity'] = area / (bbox_width * bbox_height)
        else:
            result['rectangularity'] = None
        
        # Eccentricity: sqrt(1 - (minor/major)²)
        # Measures how much the shape deviates from being circular (0 = circle, 1 = line)
        if major_axis > 0:
            ratio = minor_axis / major_axis
            if ratio <= 1:
                result['eccentricity'] = math.sqrt(1 - ratio * ratio)
            else:
                result['eccentricity'] = 0
        else:
            result['eccentricity'] = None
        
        # Add scaled values if scale is available
        if self.scale_x and self.scale_y and self.scale_units:
            result['units'] = self.scale_units
            
            # Scale lengths (linear scaling)
            result['major_axis_scaled'] = major_axis * self.scale_x
            result['minor_axis_scaled'] = minor_axis * self.scale_x
            result['hull_perimeter_scaled'] = hull_perimeter * self.scale_x
            
            # Scale areas (quadratic scaling)
            area_scale = self.scale_x * self.scale_y
            result['hull_area_scaled'] = hull_area * area_scale
            
        # Values are returned at full precision. Scaled lengths and areas are in
        # metres and get converted to the display unit before being rounded, and
        # the unitless ratios are shown to 3 decimals - rounding to 2 here would
        # damage both.
        return result
    
    def _get_raster_slice_and_mask(self, full_raster_data: np.ndarray):
        """
        A helper method to extract a small slice of raster data (e.g., z-channel)
        and a corresponding boolean mask for the annotation's exact shape.

        Args:
            full_raster_data (np.ndarray): The full 2D raster data (e.g., z_channel).

        Returns:
            tuple (np.ndarray, np.ndarray):
                - data_slice: A 2D numpy array slice from the input data.
                - mask: A 2D boolean numpy array of the same shape as data_slice,
                        with True values inside the annotation's polygon.
        """
        # 1. Check for valid input
        if full_raster_data is None or full_raster_data.ndim != 2:
            dtype = full_raster_data.dtype if full_raster_data is not None else np.float32
            return np.array([[]], dtype=dtype), np.array([[]], dtype=bool)

        # 2. Get bounding box (as QPointF)
        top_left = self.get_bounding_box_top_left()
        bottom_right = self.get_bounding_box_bottom_right()

        if top_left is None or bottom_right is None:
            return np.array([[]], dtype=full_raster_data.dtype), np.array([[]], dtype=bool)

        # 3. Convert to integer pixel indices, ensuring we stay within raster bounds
        h, w = full_raster_data.shape
        x1 = max(0, int(math.floor(top_left.x())))
        y1 = max(0, int(math.floor(top_left.y())))
        x2 = min(w, int(math.ceil(bottom_right.x())))
        y2 = min(h, int(math.ceil(bottom_right.y())))

        # Check for invalid or zero-area slice
        if x1 >= x2 or y1 >= y2:
            return np.array([[]], dtype=full_raster_data.dtype), np.array([[]], dtype=bool)

        # 4. Slice the data
        data_slice = full_raster_data[y1:y2, x1:x2]

        # 5. Create the empty mask
        slice_h, slice_w = data_slice.shape
        mask = np.zeros((slice_h, slice_w), dtype=np.uint8)  # Use uint8 for cv2

        # 6. Get the polygon
        polygon = self.get_polygon()  # This is a QPolygonF
        if polygon is None or polygon.isEmpty():
            return data_slice, np.zeros_like(data_slice, dtype=bool)  # Return slice, but empty mask

        # 7. Translate polygon points
        # Convert QPolygonF to numpy array
        points = []
        for i in range(polygon.count()):
            p = polygon.at(i)
            points.append([p.x(), p.y()])
        np_points = np.array(points)

        # Translate points to be relative to the slice's origin (x1, y1)
        translated_points = np_points - np.array([x1, y1])

        # 8. Draw the polygon mask
        # cv2.fillPoly needs points in int32 format
        cv2.fillPoly(mask, [translated_points.astype(np.int32)], color=1)

        # 9. Return slice and boolean mask
        return data_slice, mask.astype(bool)

    def _get_valid_z_slice_and_mask(self, z_channel: np.ndarray, z_nodata: float = None,
                                    z_data_type: str = None):
        """
        Slice the z-channel to this annotation and identify which pixels hold
        real measurements.

        Nodata pixels must be excluded before any summation: a NaN propagates
        through np.sum and erases the whole result, while a sentinel such as
        -9999 silently produces a wildly wrong one. The validity rules mirror
        Raster.get_z_value_at_point so the status bar and the derived metrics
        agree on what counts as data.

        Args:
            z_channel (np.ndarray): The full 2D z_channel data from the Raster.
            z_nodata (float, optional): Sentinel marking missing measurements.
            z_data_type (str, optional): 'depth' or 'elevation'. Depth data uses
                                         0.0 as an additional nodata convention.

        Returns:
            tuple (np.ndarray, np.ndarray, np.ndarray):
                - z_slice: 2D slice of the z-channel covering the annotation.
                - polygon_mask: True inside the annotation shape.
                - valid_mask: True where the pixel holds a real measurement.
                  Sample with ``polygon_mask & valid_mask``; use ``valid_mask``
                  alone when filling holes before a gradient, since invalid
                  pixels outside the polygon still corrupt gradients inside it.
        """
        z_slice, polygon_mask = self._get_raster_slice_and_mask(z_channel)

        if z_slice.size == 0 or polygon_mask.size == 0:
            return z_slice, polygon_mask, np.zeros_like(polygon_mask, dtype=bool)

        # NaN/inf is never a measurement, regardless of the declared nodata
        valid_mask = np.isfinite(z_slice)

        if z_nodata is not None:
            try:
                if np.isfinite(z_nodata):
                    valid_mask &= (z_slice != z_nodata)
            except (TypeError, ValueError):
                pass

        # Depth maps conventionally use 0 for "no measurement"
        if z_data_type == 'depth':
            try:
                valid_mask &= (z_slice != 0.0)
            except (TypeError, ValueError):
                pass

        return z_slice, polygon_mask, valid_mask

    def get_z_coverage(self, z_channel: np.ndarray, z_nodata: float = None,
                       z_data_type: str = None) -> float | None:
        """
        Fraction of this annotation's pixels that hold a real z measurement.

        Metrics derived from a partly-empty z-channel are computed over the
        valid subset only, so they under-report silently. Reporting coverage
        alongside them keeps that visible without blocking the calculation.

        Returns:
            float | None: Coverage in [0.0, 1.0], or None if the annotation
                          covers no pixels.
        """
        if z_channel is None:
            return None

        try:
            _, polygon_mask, valid_mask = self._get_valid_z_slice_and_mask(
                z_channel, z_nodata=z_nodata, z_data_type=z_data_type
            )
        except Exception:
            return None

        total = int(np.count_nonzero(polygon_mask))
        if total == 0:
            return None

        return float(np.count_nonzero(polygon_mask & valid_mask)) / total

    def get_scaled_volume(self, z_channel: np.ndarray, scale_x: float, scale_y: float,
                          z_unit: str = None, z_nodata: float = None,
                          z_data_type: str = None) -> float | None:
        """
        Calculates the 'volume' under the annotation relative to a Z=0 plane.
        Requires the full z_channel (depth/elevation) data and scale factors.

        Args:
            z_channel (np.ndarray): The full 2D z_channel data from the Raster.
            scale_x (float): The horizontal scale (e.g., meters per pixel).
            scale_y (float): The vertical scale (e.g., meters per pixel).
            z_unit (str, optional): The unit of the z_channel data (e.g., 'mm', 'cm', 'ft'). 
                                   If provided, z-values will be converted to meters.

        Returns:
            float | None: The calculated volume in cubic meters, 0.0 for zero area, or None on input error.
        """
        # 1. Check for valid inputs
        if z_channel is None or scale_x is None or scale_y is None:
            return None

        try:
            # 2. Get the sliced data, keeping only pixels with real measurements
            z_slice, polygon_mask, valid_mask = self._get_valid_z_slice_and_mask(
                z_channel, z_nodata=z_nodata, z_data_type=z_data_type
            )
            mask = polygon_mask & valid_mask

            # 3. Check for valid data
            if z_slice.size == 0 or mask.size == 0 or not np.any(mask):
                return 0.0  # No area, so volume is 0

            # 4. Convert z_slice to meters if necessary
            # This ensures all dimensions are in the same unit (meters)
            if z_unit:
                z_to_meters_factor = convert_scale_units(1.0, z_unit, 'metre')
                z_slice_meters = z_slice * z_to_meters_factor
            else:
                z_slice_meters = z_slice  # Assume already in meters if no unit provided

            # 5. Select Z-values inside the mask (now in meters)
            z_values_inside = z_slice_meters[mask]

            # 6. Calculate 2D pixel area (in square meters)
            pixel_area_2d = scale_x * scale_y

            # 7. Calculate total volume (in cubic meters)
            # This is the sum of (pixel_area * pixel_height)
            total_volume = np.sum(z_values_inside) * pixel_area_2d

            return total_volume
        except Exception as e:
            print(f"Error calculating scaled volume for annotation {self.id}: {e}")
            return None

    def get_scaled_surface_area(self, z_channel: np.ndarray, scale_x: float, 
                                scale_y: float, z_unit: str = None,
                                z_nodata: float = None,
                                z_data_type: str = None) -> float | None:
        """
        Calculates the 3D surface area of the annotation using gradients.
        Requires the full z_channel (depth/elevation) data and scale factors.
        If z_channel is not provided, falls back to 2D scaled area.

        Args:
            z_channel (np.ndarray): The full 2D z_channel data from the Raster.
            scale_x (float): The horizontal scale (e.g., meters per pixel).
            scale_y (float): The vertical scale (e.g., meters per pixel).
            z_unit (str, optional): The unit of the z_channel data (e.g., 'mm', 'cm', 'ft'). 
                                   If provided, z-values will be converted to meters.

        Returns:
            float | None: The calculated 3D surface area in square meters, 2D area as fallback, 
                         or None on error.
        """
        # 1. Check for scale. If no scale, we can't do anything.
        if scale_x is None or scale_y is None:
            return None

        # 2. Fallback to 2D area if Z-channel is missing
        if z_channel is None:
            scaled_area_data = self.get_scaled_area()
            if scaled_area_data:
                return scaled_area_data[0]  # Return just the value
            else:
                return None  # No scale, no 2D area, no 3D area

        try:
            # 3. Get the sliced data, keeping only pixels with real measurements
            z_slice, polygon_mask, valid_mask = self._get_valid_z_slice_and_mask(
                z_channel, z_nodata=z_nodata, z_data_type=z_data_type
            )
            mask = polygon_mask & valid_mask

            # 4. Check for valid data
            if z_slice.size == 0 or mask.size == 0 or not np.any(mask):
                return 0.0  # No area, so surface area is 0

            # 4b. Fill invalid pixels before differentiating. np.gradient reads
            # neighbours, so a NaN or a -9999 sentinel anywhere in the slice
            # corrupts the slope of valid pixels next to it - and because the
            # surface-area multiplier grows with slope, that inflates the
            # result. Filling with the local mean keeps holes in range; the
            # affected pixels remain visible through get_z_coverage.
            if not np.all(valid_mask):
                if not np.any(valid_mask):
                    return 0.0
                z_slice = z_slice.astype(np.float32, copy=True)
                z_slice[~valid_mask] = float(np.mean(z_slice[valid_mask]))

            # 5. Convert z_slice to meters if necessary
            # This ensures all dimensions are in the same unit (meters)
            if z_unit:
                from coralnet_toolbox.utilities import convert_scale_units
                z_to_meters_factor = convert_scale_units(1.0, z_unit, 'metre')
                z_slice_meters = z_slice * z_to_meters_factor
            else:
                z_slice_meters = z_slice  # Assume already in meters if no unit provided

            # 6. Calculate 2D pixel area (in square meters)
            pixel_area_2d = scale_x * scale_y

            # 7. Calculate gradients (slope) of the slice with proper spacing
            # All dimensions now in meters for dimensional consistency
            dz_dy, dz_dx = np.gradient(z_slice_meters, scale_y, scale_x)

            # 8. Calculate the 3D area multiplier for each pixel
            # This is the surface area of a 3D plane, derived from vector cross product
            # Area = sqrt(1 + (dz/dx)^2 + (dz/dy)^2) * dx * dy
            multiplier = np.sqrt(1.0 + dz_dx**2 + dz_dy**2)

            # 9. Calculate the 3D surface area for *all* pixels in the slice
            pixel_areas_3d = pixel_area_2d * multiplier

            # 10. Select only the 3D areas *inside* the polygon and sum them
            total_surface_area = np.sum(pixel_areas_3d[mask])

            return total_surface_area
        except Exception as e:
            print(f"Error calculating scaled surface area for annotation {self.id}: {e}")
            # Fallback to 2D area on error
            scaled_area_data = self.get_scaled_area()
            return scaled_area_data[0] if scaled_area_data else None

    def get_min_z(self, z_channel: np.ndarray, scale_x: float = None, 
                  z_unit: str = None, z_nodata: float = None,
                  z_data_type: str = None) -> dict | None:
        """
        Get the minimum z-value within the annotation.
        
        Args:
            z_channel (np.ndarray): The full 2D z_channel data from the Raster.
            scale_x (float, optional): Scale factor for converting z-values to real-world units.
            z_unit (str, optional): The unit of the z_channel data (e.g., 'mm', 'cm', 'ft').
                                   If provided, z-values will be converted to meters.
        
        Returns:
            dict | None: Dictionary with 'pixels' and 'meters' keys containing min z-value,
                        or None if z_channel is not available or annotation is empty.
        """
        if z_channel is None:
            return None
        
        try:
            # Get the sliced data, keeping only pixels with real measurements
            z_slice, polygon_mask, valid_mask = self._get_valid_z_slice_and_mask(
                z_channel, z_nodata=z_nodata, z_data_type=z_data_type
            )
            mask = polygon_mask & valid_mask
            
            # Check for valid data
            if z_slice.size == 0 or mask.size == 0 or not np.any(mask):
                return None
            
            # Get masked z-values
            masked_z_values = z_slice[mask]
            
            if len(masked_z_values) == 0:
                return None
            
            # Calculate min in pixels
            min_z_pixels = float(np.min(masked_z_values))
            
            # Calculate min in meters if scale is available
            min_z_meters = None
            if scale_x is not None:
                # Scale the z-value
                min_z_scaled = min_z_pixels * scale_x
                
                # Convert to meters if z_unit is provided
                if z_unit:
                    try:
                        min_z_meters = convert_scale_units(min_z_scaled, z_unit, 'metre')
                    except Exception:
                        min_z_meters = min_z_scaled
                else:
                    min_z_meters = min_z_scaled
            
            return {
                'pixels': min_z_pixels,
                'meters': min_z_meters
            }
            
        except Exception as e:
            print(f"Error calculating min z for annotation {self.id}: {e}")
            return None

    def get_max_z(self, z_channel: np.ndarray, scale_x: float = None, 
                  z_unit: str = None, z_nodata: float = None,
                  z_data_type: str = None) -> dict | None:
        """
        Get the maximum z-value within the annotation.
        
        Args:
            z_channel (np.ndarray): The full 2D z_channel data from the Raster.
            scale_x (float, optional): Scale factor for converting z-values to real-world units.
            z_unit (str, optional): The unit of the z_channel data (e.g., 'mm', 'cm', 'ft').
                                   If provided, z-values will be converted to meters.
        
        Returns:
            dict | None: Dictionary with 'pixels' and 'meters' keys containing max z-value,
                        or None if z_channel is not available or annotation is empty.
        """
        if z_channel is None:
            return None
        
        try:
            # Get the sliced data, keeping only pixels with real measurements
            z_slice, polygon_mask, valid_mask = self._get_valid_z_slice_and_mask(
                z_channel, z_nodata=z_nodata, z_data_type=z_data_type
            )
            mask = polygon_mask & valid_mask
            
            # Check for valid data
            if z_slice.size == 0 or mask.size == 0 or not np.any(mask):
                return None
            
            # Get masked z-values
            masked_z_values = z_slice[mask]
            
            if len(masked_z_values) == 0:
                return None
            
            # Calculate max in pixels
            max_z_pixels = float(np.max(masked_z_values))
            
            # Calculate max in meters if scale is available
            max_z_meters = None
            if scale_x is not None:
                # Scale the z-value
                max_z_scaled = max_z_pixels * scale_x
                
                # Convert to meters if z_unit is provided
                if z_unit:
                    try:
                        max_z_meters = convert_scale_units(max_z_scaled, z_unit, 'metre')
                    except Exception:
                        max_z_meters = max_z_scaled
                else:
                    max_z_meters = max_z_scaled
            
            return {
                'pixels': max_z_pixels,
                'meters': max_z_meters
            }
            
        except Exception as e:
            print(f"Error calculating max z for annotation {self.id}: {e}")
            return None

    def get_polygon(self):
        """Get the polygon representation of this annotation."""
        raise NotImplementedError("Subclasses must implement this method.")
    
    @staticmethod
    def _ring_is_positive(points) -> bool:
        """True when a ring winds in the positive-signed-area direction.

        Screen space has Y pointing down, so "positive" is a bookkeeping label
        rather than a visual direction. All that matters is that every outer
        ring in the scene agrees, and that a hole disagrees with its own outer
        ring.
        """
        total = 0.0
        previous = points[-1]
        for point in points:
            total += previous.x() * point.y() - point.x() * previous.y()
            previous = point
        return total > 0.0

    @classmethod
    def _add_ring(cls, path: QPainterPath, points, positive: bool = True):
        """Append one explicitly closed ring, reversed if its winding is wrong.

        Every annotation type must build its path through this so the phantom
        layer can merge them all into a single QPainterPath under
        Qt.WindingFill: consistent outer winding is what makes overlapping
        annotations union instead of cancelling into "cutout" artifacts, and it
        is what removed the need for QPainterPath.toFillPolygon() — whose
        rewinding inserted connector segments that the layer then stroked as
        stray chords.
        """
        ring = list(points)
        if len(ring) < 3:
            return
        if cls._ring_is_positive(ring) != positive:
            ring.reverse()
        path.addPolygon(QPolygonF(ring))
        # addPolygon leaves the ring open, and closeSubpath only ever acts on
        # the most recent subpath, so it has to run once per ring.
        path.closeSubpath()

    def get_painter_path(self):
        """Get the QPainterPath representation of this annotation."""
        raise NotImplementedError("Subclasses must implement this method.")

    def get_cached_painter_path(self):
        """Return a cached QPainterPath, building it on first request.

        Consumers that only *read* the shape (the phantom layer) should use this
        instead of get_painter_path() to avoid rebuilding the path from points on
        every layer refresh.
        """
        if self._cached_painter_path is None:
            self._cached_painter_path = self.get_painter_path()
        return self._cached_painter_path

    def invalidate_painter_path(self):
        self._cached_painter_path = None
        # Any geometry change must pass through here -- the phantom layer draws
        # from the cached path, so failing to invalidate would render the old
        # shape. That makes this the one reliable place to announce that
        # anything geometric moved, which the canvas's click index relies on.
        bump_geometry_epoch()

    def get_rasterization_geometry(self):
        """Get a shapely geometry suitable for rasterizing the annotation.

        Subclasses that can be burned into a mask should override this and
        return a shapely geometry in image pixel coordinates. The default
        implementation returns None so non-vector annotations can opt out.
        """
        return None

    def get_bounding_box_top_left(self):
        """Get the top-left corner of the annotation's bounding box."""
        raise NotImplementedError("Subclasses must implement this method.")

    def get_bounding_box_bottom_right(self):
        """Get the bottom-right corner of the annotation's bounding box."""
        raise NotImplementedError("Subclasses must implement this method.")

    def get_cropped_image_graphic(self):
        """Get graphical representation of the cropped image area."""
        # Return cached version if available
        if self._cached_cropped_image_graphic is not None:
            return self._cached_cropped_image_graphic
            
        # Create and cache the graphic
        graphic = self._create_cropped_image_graphic()
        self._cached_cropped_image_graphic = graphic
        return graphic
    
    def paint_crop_center(self, painter, rect, cover=False):
        """Mark this annotation's center point on a crop drawn into `rect`.

        A no-op here: only annotations that are *defined* by a center point --
        patches -- have one worth marking. `cover` says the crop was scaled to
        cover `rect` and center-cropped to it, rather than fitted inside it.
        """
        return

    def _create_cropped_image_graphic(self):
        """Create the graphical representation - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement this method.")

    def update_polygon(self, delta):
        """Update the polygon representation of the annotation."""
        raise NotImplementedError("Subclasses must implement this method.")
    
    def update_location(self, new_center_xy: QPointF):
        """Update the location of the annotation to a new center point."""
        raise NotImplementedError("Subclasses must implement this method.")

    def update_annotation_size(self, size_or_scale_factor):
        """Update the size of the annotation using a size or scale factor."""
        raise NotImplementedError("Subclasses must implement this method.")

    def resize(self, handle: str, new_pos: QPointF):
        """Resize the annotation based on handle position."""
        raise NotImplementedError("Subclasses must implement this method.")

    @classmethod
    def combine(cls, annotations: list):
        """Combine multiple annotations into one."""
        raise NotImplementedError("Subclasses must implement this method.")

    @classmethod
    def cut(cls, annotations: list, cutting_points: list):
        """Cut multiple annotations using specified cutting points."""
        raise NotImplementedError("Subclasses must implement this method.")
    
    @classmethod
    def subtract(cls, base_annotation, cutter_annotations: list):
        """Subtract cutter annotations from a base annotation."""
        raise NotImplementedError("Subclasses must implement this method.")

    def select(self):
        """Mark the annotation as selected and update its visual appearance."""
        self.is_selected = True
        self.render_mode = RenderMode.FULL
        # Hydrate the UI if the group exists
        if self.graphics_item_group and self.graphics_item_group.scene():
            self._hydrate_ui_elements(self.graphics_item_group.scene())

        self._update_pen_styles()

    def select_phantom(self):
        """Mark selected without leaving the phantom layer.

        For bulk selections far larger than the viewport, where building a
        QGraphicsItemGroup per annotation costs more than it can possibly show.
        The phantom renderer already draws a selected-state group -- the
        is_selected slot in the group key is there for this -- so the
        annotation still looks selected; it simply owns no interactive Qt items
        until it scrolls into view and gets promoted.

        Callers are responsible for that promotion. Anything a user can
        actually interact with is on screen, so the invariant to hold is
        "visible and selected implies hydrated", not "selected implies
        hydrated".
        """
        self.is_selected = True
        self.render_mode = RenderMode.PHANTOM
        self._update_pen_styles()

    def deselect(self):
        """Mark the annotation as not selected and update its visual appearance."""
        self.is_selected = False
        self.render_mode = RenderMode.PHANTOM
        # Dehydrate the UI
        self._dehydrate_ui_elements()

        self._update_pen_styles()

    def delete(self):
        """Remove the annotation and all associated graphics items from the scene."""
        # Emit the deletion signal first
        self.annotationDeleted.emit(self)

        # Remove the graphics item group if it exists
        if self.graphics_item_group and self.graphics_item_group.scene():
            self.graphics_item_group.scene().removeItem(self.graphics_item_group)
            self.graphics_item_group = None

        # Clean up resources
        if self.cropped_image:
            del self.cropped_image
            self.cropped_image = None

        # Remove references to individual items
        self.graphics_item = None
        self.center_graphics_item = None
        self.bounding_box_graphics_item = None

    def create_graphics_item(self, scene: QGraphicsScene, force_hydrate: bool = False):
        """Create Qt graphics items for this annotation and add them to the scene.

        Skips creation for PHANTOM-mode annotations unless ``force_hydrate`` is True,
        keeping unselected annotations as lightweight math-only objects.
        Crosshair, bounding-box, and tag are only built when ``is_selected`` or
        ``force_hydrate`` is set (lazy hydration).
        """
        # Skip Qt item creation for unselected (PHANTOM) annotations unless forced
        if not self.is_selected and not force_hydrate:
            return

        if self.graphics_item_group and self.graphics_item_group.scene():
            self.graphics_item_group.scene().removeItem(self.graphics_item_group)
            self.center_graphics_item = None
            self.bounding_box_graphics_item = None
            
        self.graphics_item_group = QGraphicsItemGroup()
        # 20, against the phantom layer's 10. Without this the group sat at
        # the default Z of 0, i.e. *below* the layer that draws every
        # unselected annotation -- so a selection could vanish behind whatever
        # overlapped it, and the resize handles (also 0) kept their place above
        # the outline only by winning an insertion-order tie.
        self.graphics_item_group.setZValue(20)

        if self.graphics_item:
            color = QColor(self.label.color)
            color.setAlpha(self.transparency)
            
            self.graphics_item.setBrush(QBrush(color))
            self.graphics_item.setPen(self._create_pen(color))
            
            self.graphics_item.setData(0, self.id)
            self.graphics_item_group.addToGroup(self.graphics_item)

        # Build crosshair, bbox, tag only for selected or force-hydrated annotations
        if self.is_selected or force_hydrate:
            self._hydrate_ui_elements(scene)
            
        scene.addItem(self.graphics_item_group)
        
    def _hydrate_ui_elements(self, scene):
        """Creates the heavy interactive visual elements."""
        self.create_center_graphics_item(self.center_xy, scene, add_to_group=True)
        self.create_bounding_box_graphics_item(
            self.get_bounding_box_top_left(),
            self.get_bounding_box_bottom_right(),
            scene, add_to_group=True
        )
        
        # Add the floating tag
        tag_text = self.get_display_tag_text()
        top_left = self.get_bounding_box_top_left()
        bottom_right = self.get_bounding_box_bottom_right()
        ann_scene_size = (
            abs(bottom_right.x() - top_left.x()),
            abs(bottom_right.y() - top_left.y()),
        )
        self.tag_item = FloatingTagItem(tag_text, self.label.color,
                                        annotation_scene_size=ann_scene_size)

        # Position it at the top-left corner of the bounding box
        self.tag_item.setPos(top_left.x(), top_left.y())
        
        self.graphics_item_group.addToGroup(self.tag_item)

    def _remove_from_group(self, attr: str):
        """Remove a child graphics item from the group and scene, then null it."""
        item = getattr(self, attr, None)
        if not item:
            return
        try:
            self.graphics_item_group.removeFromGroup(item)
            if item.scene():
                item.scene().removeItem(item)
        except RuntimeError:
            pass
        setattr(self, attr, None)

    def _dehydrate_ui_elements(self):
        """Destroy crosshair, bounding-box, and tag items to free Qt resources."""
        if not self.graphics_item_group:
            return
        self._remove_from_group('center_graphics_item')
        self._remove_from_group('bounding_box_graphics_item')
        self._remove_from_group('tag_item')

    def is_graphics_item_valid(self):
        """
        Checks if the graphics item group is still valid and added to a scene.
        
        Returns:
            bool: True if the item exists and has a scene, False otherwise.
        """
        try:
            # Check the group, as it's the parent of all other items
            return self.graphics_item_group and self.graphics_item_group.scene()
        except RuntimeError:
            # This can happen if the C++ part of the item is deleted
            return False
        
    def set_visibility(self, visible):
        """Set the visibility of this annotation's graphics item."""
        if self.graphics_item_group:
            self.graphics_item_group.setVisible(visible)
            




    def _create_pen(self, base_color: QColor) -> QPen:
        """Create a pen with appropriate style based on selection state.

        Delegates to the module-level :func:`create_pen` so both this method
        and the phantom renderer share a single source of truth.
        """
        return create_pen(
            base_color,
            is_selected=self.is_selected,
            verified=self.verified,
        )
    
    def _update_pen_styles(self):
        """Reapply the correct pen to every owned graphics item."""
        pen = self._create_pen(QColor(self.label.color))
        for attr in ('graphics_item', 'center_graphics_item', 'bounding_box_graphics_item'):
            item = getattr(self, attr)
            if item is None:
                continue
            try:
                if item.scene():
                    item.setPen(pen)
            except RuntimeError:
                setattr(self, attr, None)

    @staticmethod
    def build_center_crosshair_path(center_xy, gap=1, length=3):
        """The open-center crosshair marking a center point, in scene coordinates.

        Shared so anything drawing the same mark -- the selected annotation's own
        item, the SelectTool's hover preview -- draws exactly the same shape.
        """
        path = QPainterPath()

        # Horizontal left arm
        path.moveTo(center_xy.x() - gap - length, center_xy.y())
        path.lineTo(center_xy.x() - gap, center_xy.y())
        # Horizontal right arm
        path.moveTo(center_xy.x() + gap, center_xy.y())
        path.lineTo(center_xy.x() + gap + length, center_xy.y())

        # Vertical top arm
        path.moveTo(center_xy.x(), center_xy.y() - gap - length)
        path.lineTo(center_xy.x(), center_xy.y() - gap)
        # Vertical bottom arm
        path.moveTo(center_xy.x(), center_xy.y() + gap)
        path.lineTo(center_xy.x(), center_xy.y() + gap + length)

        return path

    @staticmethod
    def center_crosshair_pen():
        """A crisp white pen for maximum visibility without obscuring data."""
        pen = QPen(Qt.white, 1.5, Qt.SolidLine)
        pen.setCosmetic(True)
        return pen

    def create_center_graphics_item(self, center_xy, scene, add_to_group=False):
        """Create a graphical item representing the annotation's center point."""
        try:
            has_scene = self.center_graphics_item and self.center_graphics_item.scene()
        except RuntimeError:
            self.center_graphics_item = None
            has_scene = False
    
        if has_scene:
            self.center_graphics_item.scene().removeItem(self.center_graphics_item)

        self.center_graphics_item = QGraphicsPathItem(self.build_center_crosshair_path(center_xy))
        self.center_graphics_item.setPen(self.center_crosshair_pen())

        if add_to_group and self.graphics_item_group:
            self.graphics_item_group.addToGroup(self.center_graphics_item)
        else:
            scene.addItem(self.center_graphics_item)
    
    def create_bounding_box_graphics_item(self, top_left, bottom_right, scene, add_to_group=False):
        try:
            has_scene = self.bounding_box_graphics_item and self.bounding_box_graphics_item.scene()
        except RuntimeError:
            self.bounding_box_graphics_item = None
            has_scene = False
    
        if has_scene:
            self.bounding_box_graphics_item.scene().removeItem(self.bounding_box_graphics_item)
    
        self.bounding_box_graphics_item = QGraphicsRectItem(
            top_left.x(), top_left.y(),
            bottom_right.x() - top_left.x(),
            bottom_right.y() - top_left.y()
        )
    
        # Make the BBox fill totally transparent
        self.bounding_box_graphics_item.setBrush(QBrush(Qt.transparent))
        
        # Use a very subtle, faint white dashed line
        subtle_pen = QPen(QColor(255, 255, 255, 150), 1, Qt.DashLine)
        subtle_pen.setCosmetic(True)
        self.bounding_box_graphics_item.setPen(subtle_pen)
        
        # Only make it visible if the item is actively selected
        self.bounding_box_graphics_item.setVisible(self.is_selected)
    
        if add_to_group and self.graphics_item_group:
            self.graphics_item_group.addToGroup(self.bounding_box_graphics_item)
        else:
            scene.addItem(self.bounding_box_graphics_item)

    def get_center_xy(self):
        """Get the center coordinates of the annotation."""
        return self.center_xy
    
    def get_class_statistics(self) -> dict:
        """
        Returns a dictionary with pixel counts and percentages for each class
        contained within this single annotation.
        
        For vector types (Patch, Rectangle, Polygon), this will simply be
        a dictionary with one entry for its own label. For mask types, this
        will return statistics for all classes found within the mask.
        """
        # Default implementation for simple, single-label vector annotations.
        # Subclasses like MaskAnnotation will provide a more complex override.
        pixel_count = self.get_area()
        return {
            self.label.short_label_code: {
                "pixel_count": int(pixel_count),
                "percentage": 100.0
            }
        }

    def get_cropped_image(self, max_size=None):
        """Retrieve the cropped image, optionally scaled to maximum size."""
        if self.cropped_image is None:
            return None

        if max_size is not None:
            current_width = self.cropped_image.width()
            current_height = self.cropped_image.height()

            # Calculate scaling factor while maintaining aspect ratio
            width_ratio = max_size / current_width
            height_ratio = max_size / current_height
            scale_factor = min(width_ratio, height_ratio)

            # Only scale if image is larger than max_size
            if scale_factor < 1.0:
                new_width = int(current_width * scale_factor)
                new_height = int(current_height * scale_factor)
                return self.cropped_image.scaled(new_width, new_height)

        return self.cropped_image

    def update_graphics_item(self):
        """Update the graphical representation of the annotation."""
        self.invalidate_painter_path()
        # Try to get the scene from the current group, else do nothing
        scene = None
        try:
            if self.graphics_item_group and self.graphics_item_group.scene():
                scene = self.graphics_item_group.scene()
                
        except RuntimeError:
            self.graphics_item_group = None
            scene = None
            
        if scene is not None:
            # Remove the old group from the scene
            scene.removeItem(self.graphics_item_group)
            self.graphics_item_group = None
            # Re-create all graphics using the existing scene
            self.create_graphics_item(scene)

    def update_center_graphics_item(self, center_xy):
        """Update the position and appearance of the center graphics item."""
        if self.center_graphics_item and isinstance(self.center_graphics_item, QGraphicsPathItem):
            path = QPainterPath()
            gap = 1
            length = 3
            
            # Re-draw paths at the new coordinates
            path.moveTo(center_xy.x() - gap - length, center_xy.y())
            path.lineTo(center_xy.x() - gap, center_xy.y())
            path.moveTo(center_xy.x() + gap, center_xy.y())
            path.lineTo(center_xy.x() + gap + length, center_xy.y())
            
            path.moveTo(center_xy.x(), center_xy.y() - gap - length)
            path.lineTo(center_xy.x(), center_xy.y() - gap)
            path.moveTo(center_xy.x(), center_xy.y() + gap)
            path.lineTo(center_xy.x(), center_xy.y() + gap + length)
            
            self.center_graphics_item.setPath(path)

    def get_display_confidence(self) -> float:
        """Return the confidence value that should appear in the on-canvas tag."""
        if self.verified:
            return 100.0

        if self.machine_confidence:
            return float(max(self.machine_confidence.values()) * 100.0)

        if self.user_confidence:
            return float(max(self.user_confidence.values()) * 100.0)

        return 0.0

    def get_display_tag_text(self) -> str:
        """Return the class label text shown in the tag, including confidence."""
        label_text = self.label.short_label_code if self.label else ""
        if not self.show_confidence:
            return label_text

        confidence_text = "100%" if self.verified else f"{self.get_display_confidence():.1f}%"
        if label_text:
            return f"{label_text} {confidence_text}"
        return confidence_text
    
    def update_bounding_box_graphics_item(self, top_left, bottom_right):
        """Update the position and appearance of the bounding box graphics item."""
        if self.bounding_box_graphics_item:
            color = QColor(self.label.color)
            color.setAlpha(self.transparency)
    
            self.bounding_box_graphics_item.setRect(top_left.x(), top_left.y(),
                                                    bottom_right.x() - top_left.x(),
                                                    bottom_right.y() - top_left.y())
    
            # Use the consolidated pen creation method
            self.bounding_box_graphics_item.setPen(self._create_pen(color))
    
    def update_transparency(self, transparency: int):
        """Update the transparency value of the annotation's graphical representation."""
        if self.transparency != transparency:
            # Update the transparency value
            self.transparency = transparency
            # If the annotation is visible, update the graphics item
            if self.graphics_item_group is not None and self.graphics_item_group.isVisible():
                self.update_graphics_item()

    def update_label(self, new_label: 'Label'):
        """
        Updates the annotation's label. This method correctly handles:
        1.  Label re-assignment (merges): Re-assigns the annotation and cleans up confidence scores.
        2.  Label property edits: Updates confidence dictionary keys if label codes change.
        3.  Simple property changes (e.g., color): Efficiently updates graphics.
        """
        if self.label is None:
            self.label = new_label
            self.update_graphics_item()
            return

        # Check if the label's semantic identity has changed (based on __eq__ in Label class)
        if self.label != new_label:
            
            old_label = self.label
            
            # --- Handle User Confidence ---
            # The user's choice is now `new_label`. We transfer the confidence value.
            if self.user_confidence:
                old_confidence_value = self.user_confidence.pop(old_label, None)
                if old_confidence_value is not None:
                    self.user_confidence = {new_label: old_confidence_value}
            
            # --- Handle Machine Confidence ---
            # The prediction for `old_label` is now irrelevant after the merge/edit.
            # We remove it, preserving any other machine predictions.
            if self.machine_confidence:
                # The .pop() method safely removes the key if it exists, and does nothing otherwise.
                self.machine_confidence.pop(old_label, None)

            # Finally, update the annotation's primary label reference
            self.label = new_label

        # If only the color or other non-identifying properties changed, the `if` block is skipped.
        # We still need to make sure the label object reflects the latest color.
        self.label.color = new_label.color

        # Always update the graphics to reflect any change.
        self.update_graphics_item()

    def update_user_confidence(self, new_label: 'Label'):
        """Update annotation with user-defined label and confidence."""
        # Mark as verified, keep machine confidence
        self.verified = True
        # Update user confidence
        self.user_confidence = {new_label: 1.0}
        # Pass the label with the largest confidence as the label
        self.label = new_label

        # Create the graphic
        self.update_graphics_item()
        try:
            self.annotationUpdated.emit(self)
        except Exception:
            pass
        try:
            self.verifiedChanged.emit(self)
        except Exception:
            pass
        
    def predicted_code(self) -> str | None:
        """Short code of the label a model was most confident in, or None without a prediction."""
        if not self.machine_confidence:
            return None
        return max(self.machine_confidence, key=self.machine_confidence.get).short_label_code

    def update_machine_confidence(self, prediction: dict, from_import: bool = False):
        """Update annotation with machine-generated confidence scores."""
        if not prediction:
            return

        # Convert any numpy numeric types to regular Python float for JSON compatibility
        prediction = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in prediction.items()}
        # Sort the prediction by confidence (descending order)
        prediction = {k: v for k, v in sorted(prediction.items(), key=lambda item: item[1], reverse=True)}
        # Update machine confidence
        self.machine_confidence = prediction
        # Ensure confidence is visible on the on-canvas tag when
        # machine predictions are applied.
        self.show_confidence = True

        if not from_import:
            # Set user confidence to None
            self.user_confidence = {}
            # Pass the label with the largest confidence as the label
            self.label = max(prediction, key=prediction.get)
            # Mark as not verified
            self.verified = False

            # Create the graphic
            self.update_graphics_item()
            try:
                self.annotationUpdated.emit(self)
            except Exception:
                pass
            try:
                self.verifiedChanged.emit(self)
            except Exception:
                pass

    def set_verified(self, verified: bool):
        """Set the verified status of the annotation.
        This method is called on importing annotations to set the verified status."""
        # Update the verified status
        if self.verified != verified:
            self.verified = verified
            try:
                self.annotationUpdated.emit(self)
            except Exception:
                pass
            try:
                self.verifiedChanged.emit(self)
            except Exception:
                pass

    def update_verified(self, verified: bool):
        """Update the verified status of the annotation, and update user confidence if necessary.
        This method is called when the user verifies or un-verifies an annotation."""
        # If the verified status is the same as the current one, do nothing
        if verified == self.verified:
            return

        if verified:
            # If the annotation is being verified and there are machine confidence scores,
            # update the user confidence to the maximum machine confidence
            if self.machine_confidence:
                self.update_user_confidence(max(self.machine_confidence, key=self.machine_confidence.get))
            else:
                # If there are no machine confidence scores, just mark it as verified
                # and keep the current label
                self.verified = True
                self.user_confidence = {self.label: 1.0}
                self.update_graphics_item()
        else:
            # If the annotation is being unverified, set verified to false and clear user confidence
            self.verified = False
            self.user_confidence = {}
            # Keep machine confidence as the source of truth when unverified
            if self.machine_confidence:
                self.label = max(self.machine_confidence, key=self.machine_confidence.get)
            self.update_graphics_item()

        try:
            self.annotationUpdated.emit(self)
        except Exception:
            pass
        try:
            self.verifiedChanged.emit(self)
        except Exception:
            pass
            
    def to_nms_detection(self):
        """Convert annotation to NMS-compatible detection format.
        
        Returns a dictionary with bounding box coordinates, confidence score,
        class information, and reference to the original annotation.
        """
        # Get bounding box directly from existing methods - much more efficient!
        top_left = self.get_bounding_box_top_left()
        bottom_right = self.get_bounding_box_bottom_right()
        
        # Get confidence score (prefer machine confidence if available, otherwise use 1.0)
        confidence = 1.0  # Default for existing annotations
        if self.machine_confidence:
            # Use the highest machine confidence score
            confidence = max(self.machine_confidence.values())
        elif self.user_confidence:
            # Use user confidence if no machine confidence
            confidence = max(self.user_confidence.values())
        
        return {
            'bbox': [top_left.x(), top_left.y(), bottom_right.x(), bottom_right.y()],  # xyxy format
            'confidence': float(confidence),
            'class_name': self.label.short_label_code,
            'class_id': self.label.id,
            'annotation': self,  # Keep reference to original
            'is_existing': True,
            'area': self.get_area()
        }

    def to_coralnet(self):
        """Convert annotation to CoralNet format for export."""
        # Extract machine confidence values and suggestions
        confidences = [f"{confidence:.3f}" for confidence in self.machine_confidence.values()]
        suggestions = [suggestion.short_label_code for suggestion in self.machine_confidence.keys()]

        # Pad with NaN if there are fewer than 5 values
        while len(confidences) < 5:
            confidences.append(np.nan)
        while len(suggestions) < 5:
            suggestions.append(np.nan)

        return {
            'Name': os.path.basename(self.image_path),
            'Path': self.image_path,
            'Row': int(self.center_xy.y()),
            'Column': int(self.center_xy.x()),
            'Patch Size': self.annotation_size,
            'Annotation Type': type(self).__name__.replace('Annotation', ''),
            'Label': self.label.short_label_code,
            'Long Label': self.label.long_label_code,
            'Verified': self.verified,
            'Machine confidence 1': confidences[0],
            'Machine suggestion 1': suggestions[0],
            'Machine confidence 2': confidences[1],
            'Machine suggestion 2': suggestions[1],
            'Machine confidence 3': confidences[2],
            'Machine suggestion 3': suggestions[2],
            'Machine confidence 4': confidences[3],
            'Machine suggestion 4': suggestions[3],
            'Machine confidence 5': confidences[4],
            'Machine suggestion 5': suggestions[4],
        }

    def to_dict(self):
        """Convert annotation to dictionary format for serialization."""
        # Convert machine_confidence keys to short_label_code
        machine_confidence = {label.short_label_code: confidence for label, confidence in
                              self.machine_confidence.items()}

        # Add common attributes
        result = {
            'id': self.id,
            'label_short_code': self.label.short_label_code,
            'label_long_code': self.label.long_label_code,
            'annotation_color': self.label.color.getRgb(),
            'image_path': self.image_path,
            'label_id': self.label.id,
            'data': self.data,
            'machine_confidence': machine_confidence,
            'verified': self.verified,
        }

        # Omitted entirely when empty so projects without custom metadata gain
        # zero bytes on save.
        if self.metadata:
            result['metadata'] = self.metadata

        return result

    def to_yolo_detection(self, image_width, image_height):
        """Convert annotation to YOLO detection format.

        YOLO detection format is: class_id x_center y_center width height
        where all values are normalized to [0, 1].
        """
        # Get the bounding box
        top_left = self.get_bounding_box_top_left()
        bottom_right = self.get_bounding_box_bottom_right()

        # Calculate normalized center, width, and height
        x_center = (top_left.x() + bottom_right.x()) / 2 / image_width
        y_center = (top_left.y() + bottom_right.y()) / 2 / image_height
        width = (bottom_right.x() - top_left.x()) / image_width
        height = (bottom_right.y() - top_left.y()) / image_height

        return self.label.short_label_code, f"{x_center} {y_center} {width} {height}"

    def to_yolo_segmentation(self, image_width, image_height):
        """Convert annotation to YOLO segmentation format.

        YOLO segmentation format is: class_id x1 y1 x2 y2 ... xn yn
        where all coordinates are normalized to [0, 1].
        """
        # Get the polygon
        polygon = self.get_polygon()

        # Normalize the points to [0,1] range
        normalized_points = []
        for i in range(polygon.count()):
            point = polygon.at(i)
            normalized_points.append((point.x() / image_width, point.y() / image_height))

        # Format as a string with alternating x y coordinates
        points_str = " ".join([f"{x} {y}" for x, y in normalized_points])

        return self.label.short_label_code, points_str

    def __repr__(self):
        """Return a string representation of the annotation."""
        return (f"Annotation(id={self.id}, "
                f"annotation_color={self.label.color.name()}, "
                f"image_path={self.image_path}, "
                f"label={self.label.short_label_code}, "
                f"data={self.data}, "
                f"machine_confidence={self.machine_confidence})")
