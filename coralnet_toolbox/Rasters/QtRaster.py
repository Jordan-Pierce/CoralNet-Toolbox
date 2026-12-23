import warnings

import os
import gc
from collections import defaultdict
from typing import Optional, Set, List

import cv2
import numpy as np

import rasterio
from rasterio.crs import CRS
from rasterio.warp import calculate_default_transform

from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QObject, QThread, pyqtSignal

from coralnet_toolbox.Annotations import MaskAnnotation
from coralnet_toolbox.Features.FeatureMapCodec import load_feature_map, FEATURE_MAP_LRU

from coralnet_toolbox.WorkArea import WorkArea

from coralnet_toolbox.utilities import convert_scale_units
from coralnet_toolbox.utilities import is_length_unit
from coralnet_toolbox.utilities import rasterio_open
from coralnet_toolbox.utilities import rasterio_to_qimage
from coralnet_toolbox.utilities import work_area_to_numpy
from coralnet_toolbox.utilities import pixmap_to_numpy_bgr
from coralnet_toolbox.utilities import load_z_channel_from_file
from coralnet_toolbox.utilities import normalize_z_unit

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

# What Active Learning can say about a whole image (Raster.task_marks)
MARK_COMPLETE = 'complete'
MARK_NEGATIVE = 'negative'


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class FullResDecodeWorker(QThread):
    """Decode one raster at full resolution off the GUI thread.

    Exists so opening a large image does not freeze the UI for the length of a
    full decode (~2 s on a 24k ortho, even with GDAL threading). The window
    shows a low-resolution image immediately and swaps in the result of this
    worker when it arrives, so the wait costs responsiveness rather than
    quality.

    The worker opens its **own** rasterio dataset. GDAL datasets are not
    thread-safe, and the GUI thread keeps using `raster.rasterio_src` for
    annotation crops throughout the decode; sharing one handle across both
    would be a data race.
    """

    # image_path, QImage or None on failure
    decoded = pyqtSignal(str, object)

    def __init__(self, image_path: str, parent=None):
        super().__init__(parent)
        self._image_path = image_path
        self._cancelled = False

    def cancel(self):
        """Ask for the result to be discarded. The decode itself cannot be
        interrupted mid-read, so this only suppresses the emit."""
        self._cancelled = True

    def run(self):
        q_image = None
        try:
            # rasterio.open directly, not the rasterio_open helper: that one
            # pops a QMessageBox on failure, which must never happen off the
            # GUI thread.
            src = rasterio.open(self._image_path)
            try:
                q_image = rasterio_to_qimage(src)
            finally:
                src.close()
            if q_image is not None and q_image.isNull():
                q_image = None
        except Exception as e:
            print(f"Background full-resolution decode failed for {self._image_path}: {e}")
            q_image = None

        if not self._cancelled:
            self.decoded.emit(self._image_path, q_image)


class Raster(QObject):
    """
    Base class for handling raster image data and associated metadata.
    Encapsulates both the rasterio representation and QImage representation
    along with UI state and annotation information.
    """
    
    # Signal emitted when z-channel data is added, updated, or removed
    zChannelChanged = pyqtSignal()

    # Signal emitted when scale information is set or removed
    scaleChanged = pyqtSignal()
    
    def __init__(self, image_path: str):
        """
        Initialize a Raster object from an image path.
        
        Args:
            image_path (str): Path to the image file
        """
        super().__init__()
        
        # Basic file information
        self.image_path = image_path
        self.basename = os.path.basename(image_path)
        self.extension = os.path.splitext(image_path)[1].lower()
        
        # Initialize properties
        self._rasterio_src = None
        # Why load_rasterio() last failed, kept so whoever constructed this can
        # tell the user. Without it the reason dies in a print and the import
        # reports nothing beyond "failed".
        self.load_error = None
        self._q_image = None
        self._thumbnail = None  # Single thumbnail cache
        self._thumbnail_edge = None  # Longest edge the cached thumbnail was built for
        
        # Train / validation / test split, for training directly from the
        # project. None means "derive it from the image path", which is the
        # normal case: a derived split survives images being deleted and
        # re-imported, and never migrates between rounds. Only a split the user
        # pinned by hand is stored here.
        self.split_override = None

        # What a person said about the whole image, per Active Learning task:
        # {'detect': 'complete'} once everything on it is boxed, 'negative' when
        # there is nothing to find. Written by RasterTableModel.set_task_mark.
        self.task_marks = {}

        # Predictions a person deleted here because they were wrong:
        # {annotation id: [label code, x1, y1, x2, y2]}, in pixels. Active
        # Learning does not propose them again, and PU Dataset counts them as
        # background. Written by AnnotationWindow.remember_rejected.
        self.rejected_predictions = {}

        # UI state and table information
        self.checkbox_state = False
        self.row_in_table = -1
        self.is_selected = False
        self.is_highlighted = False  # Track if the row is highlighted
        self.is_filtered = True
        self.is_visible = True
        self.display_name = self.basename  # Can be truncated for display
        
        # Annotation state
        self.has_annotations = False
        self.has_predictions = False
        # Distinct from has_predictions: an annotation keeps its machine
        # confidence after a person confirms it, so that flag cannot answer
        # "is there still something here to review?".
        self.has_unverified = False
        self.unverified_count = 0
        # Cached mirror of `has_mask_content`, refreshed by update_annotation_info.
        # Filtering reads this rather than the property because the property costs
        # a full np.count_nonzero over the mask on every call.
        self.has_mask = False
        self.labels: Set = set()
        self.annotation_count = 0
        self.annotations: List = []  # Store the actual annotations
        self.label_counts = {}  # Store counts of annotations per label
        
        self.label_set: Set[str] = set()  # Add sets for efficient lookups
        self.label_to_types_map = {}  # This replaces annotation_types and annotation_type_set
        
        # Add a new attribute to hold the MaskAnnotation, initialized to None.
        self.mask_annotation: Optional[MaskAnnotation] = None
        
        # Work Area state
        self.work_areas: List = []  # Store work area information

        # Extract Work Areas (see Rasters/extracted_images.py). On an image made
        # from a work area: where it came from. On a parent: its set of images.
        self.tile_of: Optional[dict] = None
        self.tile_sets: List[dict] = []

        # Image dimensions and properties (populated when rasterio_src is loaded)
        self.width = 0
        self.height = 0
        self.channels = 0
        self.shape = (0, 0, 0)  # Shape of the image (height, width, channels)
        
        # Scale information (if available)
        self.scale_x: Optional[float] = None
        self.scale_y: Optional[float] = None
        self.scale_units: Optional[str] = None
        # How the scale was established, e.g. 'crs', 'world-file', 'manual'.
        # Surfaced in the annotation tooltip so an inferred unit is visible.
        self.scale_source: Optional[str] = None
        
        # Depth/elevation channel information
        self.z_channel: Optional[np.ndarray] = None  # Depth/elevation channel data (float32 or uint8)
        self.z_channel_path: Optional[str] = None  # Path to z_channel file if saved separately
        self.z_unit: Optional[str] = None  # Units for z_channel data (e.g., 'meters', 'feet')
        self.z_nodata: Optional[float] = None  # Nodata value for z_channel (NULL/missing data indicator)
        self.z_data_type: Optional[str] = None  # Type of z-channel data: 'depth', or 'elevation'
        
        # Feature map information (dense per-image feature vectors)
        self._feature_map: Optional[np.ndarray] = None  # [h, w, C] float16 at patch-grid resolution
        self.feature_map_path: Optional[str] = None  # Path to feature map file if saved separately
        self.feature_map_model_id: Optional[str] = None  # Model identifier used for extraction
        self.feature_map_stride: Optional[int] = None  # Patch grid stride (16 for ViT/16)
        self.feature_map_dim: Optional[int] = None  # Number of feature channels C
        self.feature_map_normalized: bool = False  # Whether features are L2-normalized
        self.feature_vector: Optional[np.ndarray] = None  # [C] pooled vector (optional, for Explorer)
        # False when the map holds only part of the image (the 2D tool pastes its
        # work-area features into an otherwise empty map).
        self.feature_map_complete: bool = True

        # Metadata
        self.metadata = {}  # Can store any additional metadata
        
        # Raster type: canonical class-name string. One of:
        #   - "ImageRaster" (default)
        #   - "VideoRaster"
        #   - "OrthoRaster"
        # Do not overwrite a subclass-provided value (some subclasses set
        # `self.raster_type` before calling `super().__init__`). Only set the
        # default if it wasn't already provided by the subclass.
        if not hasattr(self, 'raster_type') or self.raster_type is None:
            self.raster_type = "ImageRaster"

        # Load rasterio source
        self.load_rasterio()
        
    def set_selected(self, is_selected: bool):
        """Mark this raster as selected in the UI"""
        self.is_selected = is_selected
        
    def set_highlighted(self, is_highlighted: bool):
        """Mark this raster as highlighted in the UI"""
        self.is_highlighted = is_highlighted
    
    def set_display_name(self, max_length=25):
        """
        Set a display name (truncated if necessary) for showing in table

        Args:
            max_length (int): Maximum length for display name before truncation
        """
        if len(self.basename) > max_length:
            self.display_name = self.basename[:max_length - 3] + "..."
        else:
            self.display_name = self.basename

    @property
    def feature_map(self) -> Optional[np.ndarray]:
        """Lazy-load feature_map from disk cache on first access via LRU.

        If _feature_map is in memory, return it. Otherwise, if feature_map_path is set,
        load from disk via the bounded LRU cache. Avoids keeping all maps resident.
        """
        if self._feature_map is not None:
            return self._feature_map
        if self.feature_map_path:
            return FEATURE_MAP_LRU.get(self.feature_map_path)
        return None

    @feature_map.setter
    def feature_map(self, value: Optional[np.ndarray]) -> None:
        """Set feature_map, routing to LRU cache if disk-backed, else retaining in memory."""
        if value is None:
            self._feature_map = None
            if self.feature_map_path:
                FEATURE_MAP_LRU.discard(self.feature_map_path)
            return

        if self.feature_map_path:
            FEATURE_MAP_LRU.put(self.feature_map_path, value)
            self._feature_map = None
        else:
            self._feature_map = value

    def load_rasterio(self) -> bool:
        """
        Load the image using rasterio and extract basic properties.
        
        Returns:
            bool: True if loading successful, False otherwise
        """
        try:
            self._rasterio_src = rasterio_open(self.image_path)
            
            if self._rasterio_src is None:
                return False
                
            # Extract image properties
            self.width = self._rasterio_src.width
            self.height = self._rasterio_src.height
            self.channels = self._rasterio_src.count
            self.shape = (self.height, self.width, self.channels)
            
            # Update metadata
            self.metadata['dimensions'] = f"{self.width}x{self.height}"
            self.metadata['bands'] = self.channels

            crs = self._rasterio_src.crs
            transform = self._rasterio_src.transform

            if crs is not None:
                if not getattr(crs, "is_geographic", False):
                    # Case 1: Already projected. Read the scale and convert to meters.
                    scale_x = abs(transform.a)
                    scale_y = abs(transform.e)
                    source_units = (crs.linear_units or '').lower()

                    if is_length_unit(source_units):
                        # Convert scale to meters per pixel
                        scale_x_meters = convert_scale_units(scale_x, source_units, 'm')
                        scale_y_meters = convert_scale_units(scale_y, source_units, 'm')
                        self.update_scale(scale_x_meters, scale_y_meters, 'm', source='crs')
                    else:
                        # Projected, but rasterio cannot name the linear unit.
                        # Converting would be a no-op that still got labelled
                        # metres, so record the assumption explicitly instead.
                        self.update_scale(
                            scale_x, scale_y, 'm',
                            source=f'crs (unit "{source_units or "unnamed"}", assumed metres)'
                        )

                elif getattr(crs, "is_geographic", False):
                    # Case 2: Geographic. Project to Web Mercator (EPSG:3857) to get meter-based scale.
                    try:
                        # Define the destination CRS (Web Mercator)
                        dst_crs = CRS.from_epsg(3857)

                        # Calculate the transform, new width, and new height for the reprojected image
                        proj_transform, width, height = calculate_default_transform(
                            crs,                        # Source CRS
                            dst_crs,                    # Destination CRS
                            self._rasterio_src.width,   # Source width
                            self._rasterio_src.height,  # Source height
                            *self._rasterio_src.bounds  # Source bounds
                        )

                        # Now, the transform's components are in meters
                        scale_x = abs(proj_transform.a)
                        scale_y = abs(proj_transform.e)
                        scale_units = 'm'  # EPSG:3857 units are meters

                        self.update_scale(scale_x, scale_y, scale_units, source='crs (reprojected)')

                        # Update metadata to show the *derived* scale
                        self.metadata['scale_x'] = f"~{self.scale_x:.4f} {self.scale_units} (from EPSG:3857)"
                        self.metadata['scale_y'] = f"~{self.scale_y:.4f} {self.scale_units} (from EPSG:3857)"
                        self.metadata['original_crs'] = str(crs)

                    except Exception as e:
                        # Fallback if reprojection calculation fails
                        print(f"Could not calculate default transform for {self.image_path}: {e}")
                        self.metadata['units'] = "degrees (reprojection failed)"
                        
            else:
                # Case 3: No CRS. Check if there is a valid transform (e.g., from a .jgw sidecar file)
                if transform is not None and not transform.is_identity:
                    scale_x = abs(transform.a)
                    scale_y = abs(transform.e)

                    # A world file carries a transform but never names its units.
                    # Marking them 'unknown' left every downstream measurement
                    # unconvertible, so infer the family from the origin instead:
                    # longitude/latitude fit within +/-180 and +/-90, and anything
                    # larger is a projected grid - whose linear unit is, in
                    # practice, almost always metres (a UTM easting/northing being
                    # the common case).
                    origin_x = transform.c
                    origin_y = transform.f
                    looks_geographic = abs(origin_x) <= 180.0 and abs(origin_y) <= 90.0

                    if looks_geographic:
                        # Degrees: a real unit name, but not a length, so metrics
                        # stay unconverted rather than silently wrong.
                        self.scale_x = scale_x
                        self.scale_y = scale_y
                        self.scale_units = 'degree'
                        self.scale_source = 'world file (degrees, no CRS)'
                        self.metadata['scale_x'] = f"{self.scale_x:.8f} degree (from world file)"
                        self.metadata['scale_y'] = f"{self.scale_y:.8f} degree (from world file)"
                    else:
                        self.update_scale(scale_x, scale_y, 'm',
                                          source='world file (units assumed metres)')
                        self.metadata['scale_x'] = f"{self.scale_x:.6f} m (assumed, from world file)"
                        self.metadata['scale_y'] = f"{self.scale_y:.6f} m (assumed, from world file)"

                    self.metadata['original_crs'] = "None (Loaded from world file)"

            return True
            
        except Exception as e:
            self.load_error = str(e)
            print(f"Error loading rasterio image {self.image_path}: {str(e)}")
            return False
            
    def update_scale(self, scale_x: float, scale_y: float, units: str, source: str = None):
        """
        Update the scale information for this raster.
        
        All scales are stored internally in meters for consistency.
        If units are provided in other units, they will be converted to meters.
        
        Args:
            scale_x (float): The horizontal scale (e.g., meters per pixel)
            scale_y (float): The vertical scale (e.g., meters per pixel)
            units (str): The name of the units (e.g., 'm', 'cm', 'ft')
            source (str, optional): How the scale was established, recorded for display.
        """
        # Convert to meters if not already in meters. convert_scale_units
        # returns its input unchanged for a unit it does not recognise, so
        # without this check an unconvertible unit would be stored verbatim
        # and then labelled 'm' - wrong numbers that look right. Keep the
        # declared unit instead and let the display layer flag it.
        stored_units = units
        if is_length_unit(units):
            if units.lower() != 'm':
                scale_x = convert_scale_units(scale_x, units, 'm')
                scale_y = convert_scale_units(scale_y, units, 'm')
            stored_units = 'm'

        self.scale_x = scale_x
        self.scale_y = scale_y
        self.scale_units = stored_units
        if source is not None:
            self.scale_source = source
        
        # Update metadata to match
        self.metadata['scale_x'] = f"{self.scale_x:.6f} {self.scale_units}"
        self.metadata['scale_y'] = f"{self.scale_y:.6f} {self.scale_units}"

        # Notify listeners so cached copies of the scale (e.g. on annotations)
        # can be re-synced without waiting for an image reload
        self.scaleChanged.emit()

    def remove_scale(self):
        """
        Remove all scale information from this raster.
        """
        self.scale_x = None
        self.scale_y = None
        self.scale_units = None
        self.scale_source = None
        
        # Remove from metadata if keys exist
        self.metadata.pop('scale_x', None)
        self.metadata.pop('scale_y', None)
        self.metadata.pop('original_crs', None)  # Also remove derived crs

        self.scaleChanged.emit()
    
    # ------------------------------------------------------------------
    # Feature Map management
    # ------------------------------------------------------------------

    def add_feature_map(
        self,
        feature_map: np.ndarray,
        *,
        model_id: str,
        stride: int,
        dim: int,
        path: Optional[str] = None,
        normalized: bool = True,
        feature_vector: Optional[np.ndarray] = None,
        complete: bool = True,
    ) -> None:
        """
        Add or update a feature map for this raster.

        When feature_map is None but path is provided, registers a lazy disk-backed
        map (data is loaded on first access via LRU). This avoids eager loading and
        keeps dense maps out of memory until needed.

        Args:
            feature_map: Dense [h, w, C] array as float16, or None for lazy loading.
            model_id: Model identifier used for extraction.
            stride: Patch grid stride (16 for ViT/16).
            dim: Number of feature channels C.
            path: Path to the .npy file if saved separately (enables disk-backing).
            normalized: Whether features are L2-normalized.
            feature_vector: Optional pooled vector [C] for Explorer use.
            complete: False when the map covers only part of the image (the 2D
                tool's work-area persistence).
        """
        if feature_map is not None:
            if not isinstance(feature_map, np.ndarray):
                raise ValueError("Feature map must be a numpy array")
            if feature_map.ndim != 3:
                raise ValueError("Feature map must be a 3D array [h, w, C]")
            if feature_map.dtype != np.float16:
                raise ValueError("Feature map must be float16 dtype")

        # Set path BEFORE feature_map so the property setter can route correctly to LRU
        self.feature_map_path = path
        self.feature_map = feature_map
        self.feature_map_model_id = model_id
        self.feature_map_stride = stride
        self.feature_map_dim = dim
        self.feature_map_normalized = normalized
        self.feature_vector = feature_vector
        self.feature_map_complete = bool(complete)

    def clear_feature_map(self) -> None:
        """Remove the feature map from this raster."""
        if self.feature_map_path:
            FEATURE_MAP_LRU.discard(self.feature_map_path)
        self.feature_map = None
        self.feature_map_path = None
        self.feature_map_model_id = None
        self.feature_map_stride = None
        self.feature_map_dim = None
        self.feature_map_normalized = False
        self.feature_vector = None
        self.feature_map_complete = True

    def has_feature_map(self) -> bool:
        """Check if this raster has a feature map."""
        return self.feature_map is not None

    def get_feature_at_pixel(self, x: int, y: int) -> Optional[np.ndarray]:
        """
        Get the feature vector at a specific pixel location.

        Maps pixel coordinates to the patch-grid cell and returns the feature vector.

        Args:
            x: Pixel x-coordinate (column).
            y: Pixel y-coordinate (row).

        Returns:
            Feature vector [C] as float16, or None if out of bounds or no feature map.
        """
        feature_map = self.feature_map
        if feature_map is None or self.feature_map_stride is None:
            return None

        stride = self.feature_map_stride
        grid_y = y // stride
        grid_x = x // stride

        if grid_y < 0 or grid_x < 0 or grid_y >= feature_map.shape[0] or grid_x >= feature_map.shape[1]:
            return None

        return feature_map[grid_y, grid_x].copy()

    def add_z_channel(self, z_data: np.ndarray, z_path: Optional[str] = None, z_unit: Optional[str] = None, 
                      z_data_type: Optional[str] = None, z_nodata: Optional[float] = None):
        """
        Add or update depth/elevation channel data.
        
        Args:
            z_data (np.ndarray): 2D numpy array containing depth or elevation data (float32 or uint8)
            z_path (str, optional): Path to the z_channel file if saved separately
            z_unit (str, optional): Unit of measurement for z-channel data (e.g., 'm', 'ft', 'meters')
            z_data_type (str, optional): Type of z-channel data: 'depth' or 'elevation'
            z_nodata (float, optional): NoData value for z-channel (NULL/missing data indicator)
        """
        if not isinstance(z_data, np.ndarray):
            raise ValueError("Z channel data must be a numpy array")
        if z_data.ndim != 2:
            raise ValueError("Z channel data must be a 2D array")
        if z_data.dtype not in [np.float32, np.uint8]:
            raise ValueError("Z channel data must be float32 or uint8 dtype")
        
        # Resize z_data if dimensions don't match
        if z_data.shape != (self.height, self.width):
            # Convert to float32 for safe NaN manipulation if not already
            temp_z = z_data.astype(np.float32) if z_data.dtype == np.uint8 else z_data.copy()
            
            # Protect NoData edges from blending into the real data during interpolation
            if z_nodata is not None:
                temp_z[temp_z == z_nodata] = np.nan
            
            # Use smooth linear interpolation instead of nearest-neighbor staircase
            temp_z = cv2.resize(
                temp_z,
                (self.width, self.height),
                interpolation=cv2.INTER_NEAREST
            )
            
            # Restore the NoData values safely to the newly interpolated pixels
            if z_nodata is not None:
                temp_z[np.isnan(temp_z)] = z_nodata
                
            # Cast back to uint8 if that was the original format, else keep float32
            z_data = temp_z.astype(np.uint8) if z_data.dtype == np.uint8 else temp_z
        
        if z_data_type is not None and z_data_type not in ['depth', 'elevation']:
            raise ValueError(f"z_data_type must be 'depth' or 'elevation', got '{z_data_type}'")
            
        self.z_channel = z_data.copy()
        self.z_channel_path = z_path
        
        # Set z_unit if provided, normalizing to standard format
        if z_unit is not None:
            self.z_unit = normalize_z_unit(z_unit)
            
        # Set z_data_type if provided
        if z_data_type is not None:
            self.z_data_type = z_data_type
        
        # Set z_nodata if provided
        if z_nodata is not None:
            self.z_nodata = z_nodata
        
        # Emit signal that z-channel was updated
        self.zChannelChanged.emit()
        
    def update_z_channel(self, z_data: np.ndarray, z_path: Optional[str] = None, z_unit: Optional[str] = None,
                         z_data_type: Optional[str] = None, z_nodata: Optional[float] = None):
        """
        Update the depth/elevation channel data.
        
        Args:
            z_data (np.ndarray): 2D numpy array containing depth or elevation data (float32 or uint8)
            z_path (str, optional): Path to the z_channel file if saved separately
            z_unit (str, optional): Unit of measurement for z-channel data (e.g., 'm', 'ft', 'meters')
            z_data_type (str, optional): Type of z-channel data: 'depth' or 'elevation'
            z_nodata (float, optional): NoData value for z-channel (NULL/missing data indicator)
        """
        # Same validation as add
        self.add_z_channel(z_data, z_path, z_unit, z_data_type, z_nodata)  

    def merge_or_set_depth_map(self, new_depth_map: np.ndarray, z_data_type: str = 'depth', 
                               z_nodata: float = np.nan) -> bool:
        """
        Merges a newly calculated depth map into the existing Z-channel, 
        or initializes it if one does not exist.
        
        Args:
            new_depth_map (np.ndarray): 2D array of new depth values (float32).
            z_data_type (str): Type of z-channel data, defaults to 'depth'.
            z_nodata (float): The NoData value used in new_depth_map, defaults to np.nan.
            
        Returns:
            bool: True if the Z-channel was updated or created, False if no changes were needed.
        """
        # Validation
        if not isinstance(new_depth_map, np.ndarray) or new_depth_map.ndim != 2:
            raise ValueError("New depth map must be a 2D numpy array")

        # Resize if necessary
        if new_depth_map.shape != (self.height, self.width):
            # Convert to float32 for safe NaN manipulation if not already
            temp_z = new_depth_map.astype(np.float32) if new_depth_map.dtype == np.uint8 else new_depth_map.copy()
            
            # Protect NoData edges from blending into the real data during interpolation
            if z_nodata is not None and not np.isnan(z_nodata):
                temp_z[temp_z == z_nodata] = np.nan
                
            # Use smooth linear interpolation instead of nearest-neighbor staircase
            temp_z = cv2.resize(
                temp_z,
                (self.width, self.height),
                interpolation=cv2.INTER_NEAREST
            )
            
            # Restore the NoData values safely to the newly interpolated pixels
            if z_nodata is not None and not np.isnan(z_nodata):
                temp_z[np.isnan(temp_z)] = z_nodata
                
            # Cast back to uint8 if that was the original format, else keep float32
            new_depth_map = temp_z.astype(np.uint8) if new_depth_map.dtype == np.uint8 else temp_z

        # Case A: No existing Z-channel
        if not self.has_z_channel():
            self.add_z_channel(new_depth_map.astype(np.float32), z_data_type=z_data_type, z_nodata=z_nodata)
            return True

        # Case B: Merge with existing Z-channel
        existing_z = self.z_channel_lazy
        if existing_z is None:
            # Safety fallback: has_z_channel was true but lazy load failed
            self.add_z_channel(new_depth_map.astype(np.float32), z_data_type=z_data_type, z_nodata=z_nodata)
            return True

        # Create mask of where existing data is missing
        needs_fill_mask = np.isnan(existing_z)
        if self.z_nodata is not None:
            try:
                needs_fill_mask |= (existing_z == self.z_nodata)
            except Exception:
                pass

        if self.z_data_type == 'depth':
            try:
                needs_fill_mask |= (existing_z == 0.0)
            except Exception:
                pass

        # New valid mask
        new_valid_mask = ~np.isnan(new_depth_map)
        if z_nodata is not None and not (isinstance(z_nodata, float) and np.isnan(z_nodata)):
            try:
                new_valid_mask &= (new_depth_map != z_nodata)
            except Exception:
                pass

        if z_data_type == 'depth':
            new_valid_mask &= (new_depth_map != 0.0)

        # Intersection: pixels we can update
        update_mask = needs_fill_mask & new_valid_mask

        if not np.any(update_mask):
            return False

        merged_z = existing_z.copy()

        # Promote dtype if necessary
        if merged_z.dtype == np.uint8 and new_depth_map.dtype == np.float32:
            merged_z = merged_z.astype(np.float32)

        merged_z[update_mask] = new_depth_map[update_mask]

        # Update channel, preserve metadata
        self.update_z_channel(
            merged_z,
            z_path=self.z_channel_path,
            z_unit=self.z_unit,
            z_data_type=self.z_data_type,
            z_nodata=self.z_nodata
        )

        return True
        
    def set_z_channel_path(self, z_path: str, auto_load: bool = True):
        """
        Set the path to the z_channel file and optionally auto-load it.
        
        Args:
            z_path (str): Path to the z_channel file
            auto_load (bool): Whether to automatically attempt loading the z-channel data
        """
        self.z_channel_path = z_path
        
        # Automatically attempt to load z-channel data if requested and file exists
        if auto_load and z_path and os.path.exists(z_path):
            try:
                self.load_z_channel_from_file(z_path)
            except Exception as e:
                print(f"Warning: Could not auto-load z-channel from {z_path}: {str(e)}")
                
    def has_z_channel(self) -> bool:
        """Check if the raster currently has a z-channel loaded."""
        return self.z_channel is not None

    def has_z_channel_metadata(self) -> bool:
        """Check if the raster has any z-channel metadata attached or cached."""
        return self.z_channel is not None or self.z_channel_path is not None

    def remove_z_channel(self):
        """Remove the depth/elevation channel data and path."""
        self.z_channel = None
        self.z_channel_path = None
        self.z_unit = None
        self.z_nodata = None
        self.z_data_type = None
        
        # Emit signal that z-channel was removed
        self.zChannelChanged.emit()
    
    def get_z_value(self, x: int, y: int) -> Optional[float]:
        """
        Get the raw z-channel value at a specific pixel coordinate.
        
        Args:
            x (int): X coordinate (column)
            y (int): Y coordinate (row)
            
        Returns:
            Optional[float]: Raw z-value, or None if out of bounds or no z-channel
        """
        # Use lazy loading property
        z_data = self.z_channel_lazy
        if z_data is None:
            return None
            
        # Check bounds
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
            
        try:
            # Get raw pixel value
            raw_value = float(z_data[int(y), int(x)])
            
            # Check for NaN or nodata
            # For depth data, also treat 0 as nodata (common convention: 0 = invalid/no measurement)
            is_nodata = (np.isnan(raw_value) or 
                        (self.z_nodata is not None and raw_value == self.z_nodata) or
                        (self.z_data_type == 'depth' and raw_value == 0.0))
            
            if is_nodata:
                return None
            
            return raw_value
            
        except (IndexError, ValueError, TypeError):
            return None
        
    def load_z_channel_from_file(self, z_channel_path: str, z_unit: str = None, z_data_type: str = None):
        """
        Load z_channel data from a file path using rasterio.
        
        The z_channel data will be either:
        - float32: Actual depth/height values (e.g., meters, feet, etc.)
        - uint8: Relative depth/height values (0-255 range)
        
        Args:
            z_channel_path (str): Path to the depth/height file
            z_unit (str, optional): Unit of measurement for z-channel data
                                   If not provided, will attempt to detect from file
            z_data_type (str, optional): Type of z-channel data ('depth' or 'elevation')
                                        If provided, sets the initial direction accordingly
            
        Returns:
            bool: True if loading was successful, False otherwise
        """
        from coralnet_toolbox.utilities import (
            detect_z_channel_units_from_file,
            normalize_z_unit
        )
        
        z_data, z_path, z_nodata = load_z_channel_from_file(
            z_channel_path, 
            target_width=self.width, 
            target_height=self.height,
            z_data_type=z_data_type,
        )
        
        if z_data is not None:
            # Determine units for the z-channel
            if z_unit is None:
                # Try to detect from file
                detected_unit, _ = detect_z_channel_units_from_file(z_channel_path)
                z_unit = normalize_z_unit(detected_unit) if detected_unit else None
            else:
                # Normalize provided unit
                z_unit = normalize_z_unit(z_unit)
            
            # Preserve existing z_nodata if already set, otherwise use value from file
            if self.z_nodata is not None:
                final_z_nodata = self.z_nodata
            else:
                final_z_nodata = z_nodata
            
            # Add z_channel with the nodata value and data type
            self.z_unit = z_unit
            self.add_z_channel(z_data, z_path, z_data_type=z_data_type, z_nodata=final_z_nodata)
            return True
        else:
            print(f"Failed to load z-channel from: {z_channel_path}")
            return False
    
    @property
    def rasterio_src(self):
        """Get the rasterio dataset"""
        return self._rasterio_src
    
    @property
    def z_channel_lazy(self):
        """
        Get the z_channel with lazy loading.
        If z_channel is None but z_channel_path exists, attempt to load it.
        
        Returns:
            numpy.ndarray or None: The z-channel data, or None if not available
        """
        # If z_channel is already loaded, return it
        if self.z_channel is not None:
            return self.z_channel
            
        # If we have a path but no loaded data, try to load it
        if self.z_channel_path and os.path.exists(self.z_channel_path):
            try:
                print(f"Lazy loading z-channel from: {self.z_channel_path}")
                if self.load_z_channel_from_file(self.z_channel_path):
                    return self.z_channel
                else:
                    print(f"Failed to lazy load z-channel from: {self.z_channel_path}")
            except Exception as e:
                print(f"Error during lazy loading of z-channel: {str(e)}")
        
        # Return None if no z-channel is available
        return None
        
    def _decode_full_qimage(self) -> Optional[QImage]:
        """Decode the image at full resolution, preferring rasterio.

        rasterio already has the file open, and with GDAL_NUM_THREADS set it
        decompresses across every core, which Qt's single-threaded TIFF plugin
        cannot: on a 24k ortho that is ~2 s against ~7 s. Qt is kept as the
        fallback for formats rasterio cannot open at all.
        """
        if self._rasterio_src is not None:
            try:
                q_image = rasterio_to_qimage(self._rasterio_src)
                if q_image is not None and not q_image.isNull():
                    return q_image
            except Exception as e:
                print(f"Error loading QImage with rasterio for {self.image_path}: {str(e)}")

        try:
            q_image = QImage(self.image_path)
            if not q_image.isNull():
                return q_image
        except Exception as e:
            print(f"Error loading QImage {self.image_path}: {str(e)}")

        return None

    def set_full_qimage(self, q_image: QImage) -> None:
        """Adopt a full-resolution QImage decoded elsewhere (e.g. by
        FullResDecodeWorker), so a revisit to this raster is a cache hit."""
        if q_image is not None and not q_image.isNull():
            self._q_image = q_image

    def get_qimage(self) -> Optional[QImage]:
        """
        Get or create the full-resolution QImage representation.

        Returns:
            QImage or None: The image as QImage, or None if loading fails
        """
        if self._q_image is None:
            self._q_image = self._decode_full_qimage()

        return self._q_image
    
    def get_thumbnail(self, longest_edge: int = 256) -> Optional[QImage]:
        """
        Get or create a thumbnail of the specified size.

        The cache is a single slot keyed by the requested edge. It used to be
        keyed on nothing at all, so the first caller's size won permanently and
        a later request for a larger thumbnail silently got the smaller one
        back.

        Args:
            longest_edge (int): The length of the longest edge of the thumbnail

        Returns:
            QImage or None: The thumbnail as QImage, or None if creation fails
        """
        if self._thumbnail is not None and self._thumbnail_edge == longest_edge:
            return self._thumbnail

        if self._rasterio_src is None:
            return None

        try:
            thumbnail = rasterio_to_qimage(self._rasterio_src, longest_edge=longest_edge)
            if thumbnail is None or thumbnail.isNull():
                return None
        except Exception as e:
            print(f"Error creating thumbnail for {self.image_path}: {str(e)}")
            return None

        self._thumbnail = thumbnail
        self._thumbnail_edge = longest_edge
        return self._thumbnail
    
    def get_pixmap(self, longest_edge: Optional[int] = None) -> Optional[QPixmap]:
        """
        Get a QPixmap representation, either at full resolution or as a thumbnail.
        
        Args:
            longest_edge (int, optional): If provided, creates a thumbnail of this size
            
        Returns:
            QPixmap or None: The image as QPixmap, or None if creation fails
        """
        if longest_edge is None:
            # Return full resolution pixmap
            qimage = self.get_qimage()
        else:
            # Return thumbnail pixmap
            qimage = self.get_thumbnail(longest_edge)
            
        if qimage and not qimage.isNull():
            return QPixmap.fromImage(qimage)
        return None
    
    def get_numpy(self) -> Optional[np.ndarray]:
        """
        Get the image data as a numpy array.
        
        Returns:
            np.ndarray or None: The image data as a numpy array, or None if loading fails
        """
        if self._rasterio_src is not None:
            try:
                # Read the image data into a numpy array
                # BGR: the only consumers are the ultralytics detect/segment
                # predictors, which document cv2 channel order.
                return pixmap_to_numpy_bgr(self.get_pixmap())
            except Exception as e:
                print(f"Error reading numpy data from {self.image_path}: {str(e)}")
                return None
        return None
        
    def update_annotation_info(self, annotations: list):
        """
        Update annotation-related information for this raster.
        This now builds a more powerful cache mapping labels to their annotation types.
        
        Args:
            annotations (list): List of annotation objects
        """
        vector_annotations = [annotation for annotation in annotations if not getattr(annotation, 'is_mask_annotation', False)]
        has_mask_annotation = self.has_mask_content

        self.annotations = vector_annotations
        self.annotation_count = len(vector_annotations) + (1 if has_mask_annotation else 0)
        self.has_annotations = bool(vector_annotations) or has_mask_annotation
        self.has_mask = has_mask_annotation
        
        predictions = [a.machine_confidence for a in vector_annotations if a.machine_confidence]
        self.has_predictions = len(predictions) > 0

        self.unverified_count = sum(1 for a in vector_annotations
                                    if not getattr(a, 'verified', True))
        self.has_unverified = self.unverified_count > 0
        
        # Clear previous data
        self.label_counts.clear()
        self.label_set.clear()
        self.label_to_types_map.clear()  # Clear the new map

        # Use a defaultdict to simplify the aggregation logic
        temp_map = defaultdict(set)

        for annotation in vector_annotations:
            # Process label information
            if annotation.label:
                if hasattr(annotation.label, 'short_label_code'):
                    label_name = annotation.label.short_label_code
                else:
                    label_name = str(annotation.label)
                
                # Update label counts and the set of all labels
                self.label_counts[label_name] = self.label_counts.get(label_name, 0) + 1
                self.label_set.add(label_name)

                # Process annotation type information and link it to the label
                anno_type = annotation.__class__.__name__
                temp_map[label_name].add(anno_type)

        # Convert defaultdict back to a regular dict for the final attribute
        self.label_to_types_map = dict(temp_map)
        
    @property
    def annotation_types(self) -> dict:
        """
        Computes a simple count of each annotation type on-the-fly.
        This property provides backward compatibility for features like the tooltip
        without needing to store this data permanently.
        
        Returns:
            dict: A dictionary mapping annotation type names to their counts.
                e.g., {'PolygonAnnotation': 5, 'PointAnnotation': 2}
        """
        type_counts = defaultdict(int)
        # The self.label_to_types_map structure is {'label': {'type1', 'type2'}}
        # This is not ideal for counting total types. We need the original annotations list.
        if not self.annotations:
            return {}
            
        for annotation in self.annotations:
            anno_type = annotation.__class__.__name__
            type_counts[anno_type] += 1
            
        return dict(type_counts)
    
    def matches_filter(self, 
                       search_text="", 
                       search_label="", 
                       top_k=1,
                       require_annotations=False,
                       require_no_annotations=False,
                       require_predictions=False,
                       require_mask=False,
                       allowed_raster_types: Optional[Set[str]] = None,
                       require_z_channel: bool = False,
                       require_checked: bool = False,
                       require_unverified: bool = False) -> bool:
        """
        Check if this raster matches the given filter criteria

        Args:
            search_text (str | Collection[str]): A str matches any filename
                containing it; a collection matches filenames in it exactly.
            search_label (str | Collection[str]): A str matches any label code
                containing it; a collection matches label codes in it exactly.
            top_k (int): Number of top predictions to consider for label search
            require_annotations (bool): If True, must have annotations
            require_no_annotations (bool): If True, must have no annotations
            require_predictions (bool): If True, must have predictions
            require_mask (bool): If True, must have a mask annotation with labeled pixels
            allowed_raster_types (Set[str], optional): Allowed canonical raster types.
            require_z_channel (bool): If True, require z-channel metadata.
            require_checked (bool): If True, must have its checkbox ticked.
            require_unverified (bool): If True, must carry at least one annotation
                still awaiting review.

        Returns:
            bool: True if this raster matches all filter criteria
        """
        # A str is typed search text (substring); a collection is the names
        # checked in the Image Window dropdown (exact, any of them)
        def _matches(search, value):
            if isinstance(search, str):
                return search in value
            return value in search

        # Check filename search
        if search_text and not _matches(search_text, self.basename):
            return False

        # Check raster type filter
        if allowed_raster_types is not None:
            raster_type = getattr(self, 'raster_type', 'ImageRaster')
            if raster_type not in allowed_raster_types:
                return False
            
        # Check label search
        if search_label:
            label_match = False
            
            # Check actual annotation labels (always consider these)
            # Look for the search label in the label_set instead of self.labels
            for label_code in self.label_set:
                if _matches(search_label, label_code):
                    label_match = True
                    break
            
            # If no match in annotation labels, check machine learning predictions
            if not label_match:
                for annotation in self.annotations:
                    if hasattr(annotation, 'machine_confidence') and annotation.machine_confidence:
                        # Get the sorted machine confidence dictionary (already sorted by confidence)
                        # Take only the top-k predictions
                        top_predictions = list(annotation.machine_confidence.items())[:top_k]
                        
                        # Check each label in the top-k predictions
                        for pred_label, confidence in top_predictions:
                            if hasattr(pred_label, 'short_label_code') and _matches(search_label, pred_label.short_label_code):
                                label_match = True
                                break
                        if label_match:
                            break
            
            if not label_match:
                return False
        
        # Check checkbox filter
        if require_checked and not self.checkbox_state:
            return False

        # Check annotation filters
        if require_annotations and not self.has_annotations:
            return False
        if require_no_annotations and self.has_annotations:
            return False

        # Check mask filter. Reads the cached flag, but falls back to the live
        # property when a mask object exists and the flag has not been refreshed
        # yet (e.g. a mask attached without a following update_annotation_info).
        if require_mask:
            if not self.has_mask:
                if self.mask_annotation is None or not self.has_mask_content:
                    return False
                self.has_mask = True

        # Check prediction filter
        if require_predictions and not self.has_predictions:
            return False

        # Check unreviewed filter
        if require_unverified and not self.has_unverified:
            return False

        if require_z_channel and not self.has_z_channel_metadata():
            return False

        return True
    
    def get_mask_annotation(self, project_labels: list) -> MaskAnnotation:
        """
        Gets the mask annotation for this raster, creating it if it doesn't exist.
        This is the "lazy loading" mechanism.

        Args:
            project_labels (list): The current list of all Label objects from the LabelWindow.

        Returns:
            MaskAnnotation: The mask annotation object for this raster.
        """
        if self.mask_annotation is None:
            # Create the mask on its first request
            mask_data = np.zeros((self.height, self.width), dtype=np.uint8)
            self.mask_annotation = MaskAnnotation(
                image_path=self.image_path,
                mask_data=mask_data,
                initial_labels=project_labels,
                rasterio_src=self.rasterio_src
            )
        else:
            # Ensure the mask is synced with the current project labels
            self.mask_annotation.sync_label_map(project_labels)
        return self.mask_annotation
    
    def get_mask_class_statistics(self, project_labels: list) -> dict:
        """
        Gets class statistics from the mask annotation itself, which handles caching.

        Args:
            project_labels (list): The current project labels, needed by 
                                   get_mask_annotation if the mask needs
                                   to be created.

        Returns:
            dict: The class statistics for the mask.
        """
        # Ensure mask_annotation exists
        mask = self.get_mask_annotation(project_labels) 
        
        if mask:
            # The mask now manages its own cache
            return mask.get_class_statistics() 
        else:
            return {}  # Default to empty
        
    @property
    def mask_statistics(self) -> dict | None:
        """
        Returns mask class statistics, using the cached value when available.
        Falls back to a one-time recalculation so callers can reliably display
        the mask breakdown even before the cache has been populated.
        """
        if self.mask_annotation:
            cached_statistics = self.mask_annotation.cached_statistics
            if cached_statistics is not None:
                return cached_statistics
            try:
                return self.mask_annotation.get_class_statistics()
            except Exception:
                return None
        return None

    @property
    def has_mask_content(self) -> bool:
        """Return True when the attached mask annotation contains any labeled pixels."""
        if self.mask_annotation is None:
            return False

        try:
            return self.mask_annotation.get_area() > 0
        except Exception:
            try:
                return bool(np.any(self.mask_annotation.mask_data % self.mask_annotation.LOCK_BIT))
            except Exception:
                return True

    def add_work_area(self, work_area):
        """Add a work area to the raster.

        Args:
            work_area: Work area object to add
        """
        if work_area not in self.work_areas:
            # Add the new work area
            self.work_areas.append(work_area)
            
    def get_work_areas(self):
        """
        Get all work areas for this raster.
        
        Returns:
        """
        return self.work_areas
        
    def has_work_areas(self):
        """
        Check if this raster has any work areas.
        
        Returns:
            bool: True if the raster has work areas, False otherwise
        """
        return len(self.work_areas) > 0
    
    def count_work_items(self):
        """
        Count the number of work items for this raster.
        If work areas are defined, each work area counts as a work item.
        Otherwise, the entire image counts as a single work item.
        
        Returns:
            int: Number of work items
        """
        if self.has_work_areas():
            return len(self.work_areas)
        else:
            return 1  # The entire image counts as one work item
    
    def get_work_area_data(self, work_area, as_format='RGB'):
        """
        Extract image data from a work area as a numpy array.
        
        Args:
            work_area: WorkArea object or QRectF defining the area to extract
            as_type (str): Format to return the data in, 'cv2' converts to BGR color format
                
        Returns:
            numpy.ndarray: Image data from the work area, in BGR format if as_format='cv2',
                           otherwise in RGB format
        """
        # Convert work area to numpy array
        work_area_data = work_area_to_numpy(self._rasterio_src, work_area) 
        
        if as_format == 'BGR':
            # Convert to RGB to BGR format for OpenCV
            work_area_data = cv2.cvtColor(work_area_data, cv2.COLOR_RGB2BGR)
            
        return work_area_data
    
    def get_work_areas_data(self, as_format='RGB'):
        """
        Get image data from all work areas as a list of numpy arrays.
        
         Args:
            as_type (str): Format to return the data in, 'cv2' converts to BGR color format
        
        Returns:
            list: List of numpy arrays representing image data from each work area
        """
        work_area_data = []
        
        for work_area in self.work_areas:
            data = self.get_work_area_data(work_area, as_format=as_format)
            if data is not None:
                work_area_data.append(data)
                
        if len(work_area_data) == 0:
            work_area_data = [self.image_path]  # Fallback to the full image path
            
        return work_area_data
        
    def remove_work_area(self, work_area):
        """
        Remove a work area from the raster.
        
        Args:
            work_area: Work area object to remove
        """
        if work_area in self.work_areas:
            self.work_areas.remove(work_area)
                
    def clear_work_areas(self):
        """Clear all work areas."""
        self.work_areas.clear()
        
    def delete_mask_annotation(self):
        """Removes the mask annotation and its graphics item, then resets the attribute."""
        if self.mask_annotation:
            self.mask_annotation.remove_from_scene()
            self.mask_annotation = None
        self.has_mask = False
    
    def to_dict(self):
        """
        Convert the raster to a dictionary for project saving.
        
        Returns:
            dict: Dictionary representation compatible with project format
        """
        # Get work areas as dictionaries
        work_areas_list = [wa.to_dict() for wa in self.get_work_areas()]
        
        raster_data = {
            'path': self.image_path,
            'state': {
                'checkbox_state': self.checkbox_state
            },
            'work_areas': work_areas_list,
        }

        # Only a hand-pinned split is worth persisting; a derived one is
        # recomputed from the path and would just be noise in the project file.
        if self.split_override is not None:
            raster_data['state']['split_override'] = self.split_override
        if self.task_marks:
            raster_data['state']['task_marks'] = dict(self.task_marks)
        if self.rejected_predictions:
            raster_data['state']['rejected_predictions'] = dict(self.rejected_predictions)
        # Canonical raster type for project files (backwards-compatible with legacy 'type')
        raster_data['raster_type'] = self.raster_type
        
        # Include scale information if available
        if self.scale_x is not None and self.scale_y is not None and self.scale_units is not None:
            raster_data['scale'] = {
                'scale_x': self.scale_x,
                'scale_y': self.scale_y,
                'scale_units': self.scale_units,
                'scale_source': self.scale_source
            }
        
        # Include z_channel path if available
        if self.z_channel_path is not None:
            raster_data['z_channel_path'] = self.z_channel_path

        # Include z_unit if available
        if self.z_unit is not None:
            raster_data['z_unit'] = self.z_unit

        # Include z_data_type if available
        if self.z_data_type is not None:
            raster_data['z_data_type'] = self.z_data_type

        if self.z_channel is not None:
            raster_data['has_z_channel'] = True
            # Optionally store basic info about the z_channel
            raster_data['z_channel_info'] = {
                'shape': self.z_channel.shape,
                'dtype': str(self.z_channel.dtype),
                'min': float(np.min(self.z_channel)),
                'max': float(np.max(self.z_channel)),
                'mean': float(np.mean(self.z_channel))
            }

        # Include feature map path and metadata if available
        if self.feature_map_path is not None:
            raster_data['feature_map_path'] = self.feature_map_path
            raster_data['feature_map_model_id'] = self.feature_map_model_id
            raster_data['feature_map_stride'] = self.feature_map_stride
            raster_data['feature_map_dim'] = self.feature_map_dim
            raster_data['feature_map_normalized'] = self.feature_map_normalized
            raster_data['feature_map_complete'] = self.feature_map_complete

        # Extract Work Areas links, only when present
        if self.tile_of:
            raster_data['tile_of'] = dict(self.tile_of)
        if self.tile_sets:
            raster_data['tile_sets'] = [{**record, 'tile_paths': list(record.get('tile_paths', []))}
                                        for record in self.tile_sets]

        return raster_data
    
    def update_from_dict(self, raster_dict: dict):
        """
        Restore raster state from a dictionary (in-place).
        Called by from_dict and by project-loading code that already holds a
        Raster instance and just needs to update its fields.

        Args:
            raster_dict (dict): Dictionary previously produced by to_dict()
        """
        # Restore canonical raster_type without overwriting a subclass value
        try:
            incoming_type = raster_dict.get('raster_type', None)
            if incoming_type and (not hasattr(self, 'raster_type') or self.raster_type in (None, 'ImageRaster')):
                self.raster_type = incoming_type
        except Exception:
            pass

        # State
        state = raster_dict.get('state', {})
        self.checkbox_state = state.get('checkbox_state', False)
        self.split_override = state.get('split_override', None)
        self.task_marks = dict(state.get('task_marks') or {})
        self.rejected_predictions = dict(state.get('rejected_predictions') or {})

        # Work areas
        work_areas_list = raster_dict.get('work_areas', [])
        for work_area_data in work_areas_list:
            try:
                from coralnet_toolbox.WorkArea import WorkArea
                work_area = WorkArea.from_dict(work_area_data, self.image_path)
                self.add_work_area(work_area)
            except Exception as e:
                print(f"Error loading work area for {self.image_path}: {str(e)}")

        # Scale
        scale_data = raster_dict.get('scale')
        if scale_data:
            try:
                self.update_scale(
                    scale_data['scale_x'],
                    scale_data['scale_y'],
                    scale_data['scale_units'],
                    source=scale_data.get('scale_source')
                )
            except Exception as e:
                print(f"Error loading scale information for {self.image_path}: {str(e)}")

        # Z-channel path (lazy — do not load data yet)
        z_channel_path = raster_dict.get('z_channel_path')
        if z_channel_path:
            self.set_z_channel_path(z_channel_path, auto_load=False)

        # Z-channel metadata
        z_unit = raster_dict.get('z_unit')
        if z_unit:
            self.z_unit = z_unit

        z_data_type = raster_dict.get('z_data_type')
        if z_data_type:
            self.z_data_type = z_data_type

        # Feature map path and metadata (lazy — do not load data yet)
        feature_map_path = raster_dict.get('feature_map_path')
        if feature_map_path:
            try:
                model_id = raster_dict.get('feature_map_model_id')
                stride = raster_dict.get('feature_map_stride', 16)
                dim = raster_dict.get('feature_map_dim', 768)
                normalized = raster_dict.get('feature_map_normalized', True)
                complete = raster_dict.get('feature_map_complete', True)

                self.add_feature_map(
                    None,  # Lazy load from path
                    model_id=model_id,
                    stride=stride,
                    dim=dim,
                    path=feature_map_path,
                    normalized=normalized,
                    complete=complete,
                )
            except Exception as e:
                print(f"Error loading feature map for {self.image_path}: {str(e)}")

        # Extract Work Areas links
        tile_of = raster_dict.get('tile_of')
        self.tile_of = dict(tile_of) if tile_of else None
        self.tile_sets = [{**record, 'tile_paths': list(record.get('tile_paths', []))}
                          for record in raster_dict.get('tile_sets') or []]

    @classmethod
    def from_dict(cls, raster_dict):
        """
        Create a Raster instance from a dictionary (from project loading).

        Args:
            raster_dict (dict): Dictionary containing raster data

        Returns:
            Raster: A new Raster instance with loaded properties
        """
        image_path = raster_dict['path']
        raster = cls(image_path)
        raster.update_from_dict(raster_dict)
        return raster

    def cleanup(self, collect_garbage: bool = True):
        """Release all resources associated with this raster."""
        # Close and clean up rasterio resources
        if self._rasterio_src is not None:
            try:
                self._rasterio_src.close()
            except Exception:
                pass
            self._rasterio_src = None
            
        # Clean up QImage resources
        self._q_image = None
        self._thumbnail = None
        self._thumbnail_edge = None
        
        # Clear annotations and work areas
        self.annotations = []
        self.work_areas = []
        # Clear mask annotation if it exists
        self.delete_mask_annotation()
        
        # Clear z channel data
        self.z_channel = None
        self.z_channel_path = None
        self.z_unit = None
        self.z_data_type = None

        # Force garbage collection when requested. Batch callers can defer this
        # to avoid paying the cost once per raster.
        if collect_garbage:
            gc.collect()
        
    def __del__(self):
        """Destructor to ensure resources are cleaned up.

        Never collects garbage: this object is already being freed, and a full
        gc.collect() per destroyed raster doubled the cost of deleting an image
        and made RasterManager.clear() pay once per raster instead of once.
        """
        self.cleanup(collect_garbage=False)