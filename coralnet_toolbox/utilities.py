import os
import math
import errno
import sys
import threading
import traceback
from functools import lru_cache

import cv2
import torch
import numpy as np

import rasterio
from rasterio.windows import Window

from shapely.geometry import Polygon

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QMessageBox, QApplication, QPushButton


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def configure_gdal():
    """Apply GDAL configuration, once, before any dataset is opened.

    `GDAL_NUM_THREADS` is the one that matters. GDAL decompresses tiled DEFLATE
    single-threaded by default, and a full-resolution read of a 24k orthomosaic
    on 24 cores drops from ~8.6 s to ~2.1 s with it set — which is what makes
    reading through rasterio faster than Qt's TIFF plugin (~7 s) rather than
    slower.

    Set through the environment because that is where GDAL reads its config
    from, and doing it before the first `rasterio.open` avoids having to wrap
    every call site in a `rasterio.Env`. `setdefault` throughout, so an operator
    who has already tuned these for their machine wins over our guess.
    """
    os.environ.setdefault("GDAL_NUM_THREADS", "ALL_CPUS")
    os.environ.setdefault("GDAL_CACHEMAX", "1024")
    os.environ.setdefault("GDAL_TIFF_INTERNAL_MASK", "YES")


def configure_file_limit(target: int = 65536):
    """Raise this process's open-file soft limit, once, before any raster is opened.

    Every `Raster` holds its rasterio dataset open for as long as it lives, so
    importing N images costs at least N file descriptors. The POSIX default soft
    limit is 1024, which a routine import passes long before memory becomes the
    constraint; GDAL then fails with EMFILE and every file after that is dropped.

    A process may raise its own soft limit up to the hard limit without
    privileges, and hard limits are commonly around a million, so this needs no
    administrator involvement. It only moves the ceiling -- the descriptors are
    still held for the whole session, so this is a stopgap for imports large
    enough to reach 1024, not a fix for holding them in the first place.

    Returns the soft limit in effect afterwards, or None on platforms with no
    RLIMIT_NOFILE (Windows, where descriptors are not the constraint).
    """
    try:
        import resource
    except ImportError:
        return None

    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ValueError, OSError) as e:
        print(f"Could not read the open-file limit: {e}")
        return None

    if soft == resource.RLIM_INFINITY or soft >= target:
        return soft

    # macOS reports an unlimited hard limit but refuses any value above
    # kern.maxfilesperproc, so step down rather than give up on the first
    # EINVAL.
    ceiling = target if hard == resource.RLIM_INFINITY else min(hard, target)
    for candidate in (ceiling, 24576, 10240, 4096):
        if candidate <= soft:
            break
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (candidate, hard))
            return candidate
        except (ValueError, OSError):
            continue

    print(f"Could not raise the open-file soft limit above {soft}. Importing more "
          f"than roughly that many images will fail with 'Too many open files'.")
    return soft


TOO_MANY_FILES_HINT = (
    "The process ran out of file descriptors. This is a limit on how many images "
    "can be held open at once, not a problem with this particular file.\n"
    "On Linux/macOS, check the limit with `ulimit -Sn` and raise it with "
    "`ulimit -Sn 65536` before launching."
)


def describe_raster_open_failure(image_path, exc):
    """Explain why `rasterio.open` failed, without guessing at a cause.

    This used to end in an `else` branch that blamed file corruption for every
    error that was not a missing or unreadable file. Descriptor exhaustion
    (EMFILE) landed there, which sent a user hunting for a corrupt image that
    opened fine in every other viewer, so nothing here claims a cause it has not
    established.

    GDAL does not populate `errno` on `RasterioIOError` -- it subclasses
    `OSError` but leaves `errno` as None -- so the descriptor case has to be
    recognised from the message text as well.
    """
    reason = f"{type(exc).__name__}: {exc}"
    header = f"Could not open {image_path}\n{reason}"

    if (getattr(exc, 'errno', None) in (errno.EMFILE, errno.ENFILE)
            or "too many open files" in str(exc).lower()):
        return f"{header}\n\n{TOO_MANY_FILES_HINT}"

    # Checked only after the descriptor case: with no descriptors left, these
    # are answering about a file that is perfectly fine, and would mislead.
    if not os.path.exists(image_path):
        return f"{header}\n\nNo file exists at that path."
    if not os.path.isfile(image_path):
        return f"{header}\n\nThat path is not a file."
    if not os.access(image_path, os.R_OK):
        return f"{header}\n\nThe file exists but is not readable; check its permissions."

    return (f"{header}\n\nThe file exists and is readable, so this is most likely an "
            f"unsupported format or a damaged file -- but the message above is what "
            f"GDAL actually reported.")


@lru_cache(maxsize=32)
def rasterio_open(image_path):
    """
    Open an image with rasterio and handle potential errors.

    Args:
        image_path (str): Path to the image file

    Returns:
        rasterio.DatasetReader: Opened rasterio dataset

    Raises:
        RuntimeError: carrying an explanation of what actually went wrong.

    Reports by raising rather than by showing a dialog. This is library code: it
    is called in a loop during an import, where one modal per file made a failed
    import unusable, and it is called off the GUI thread, where putting a widget
    on screen is not safe in the first place.
    """
    try:
        # Use a local variable rather than instance attribute to avoid thread issues
        src = rasterio.open(image_path)

        # Test read a small sample to catch corruption early
        try:
            test_window = rasterio.windows.Window(0, 0, min(10, src.width), min(10, src.height))
            src.read(1, window=test_window)
        except Exception as read_error:
            src.close()
            raise read_error

        return src
    except Exception as e:
        error_msg = describe_raster_open_failure(image_path, e)
        print(error_msg)
        raise RuntimeError(error_msg) from e


_CV2_RGB_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def read_rgb_array(rasterio_src, image_path=None):
    """Full-resolution RGB uint8 [H, W, 3] of an image, for model input.

    For an 8-bit, three-or-more-band JPEG/PNG/BMP, cv2 decodes the file
    directly: pixel-identical to the rasterio -> QImage -> QPixmap path (checked
    on every mir and Shoe JPEG) and ~2.5x faster (0.16-0.23 s vs 0.36-0.56 s on a
    24 MP JPEG). EXIF orientation is ignored, as rasterio ignores it — the pixels
    must line up with the annotations. Everything else (single band, colour
    map, >8-bit, TIFF, a file cv2 cannot read, or a size that disagrees with
    rasterio) goes through rasterio_to_qimage exactly as before.

    Returns None when the image cannot be read.
    """
    path = image_path or getattr(rasterio_src, "name", None)
    try:
        if (path and rasterio_src is not None and rasterio_src.count >= 3
                and str(rasterio_src.dtypes[0]) == "uint8"
                and os.path.splitext(path)[1].lower() in _CV2_RGB_EXTENSIONS):
            bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is not None and bgr.shape[:2] == (rasterio_src.height, rasterio_src.width):
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        pass
    from PyQt5.QtGui import QPixmap
    qimage = rasterio_to_qimage(rasterio_src)
    if qimage is None or qimage.isNull():
        return None
    return pixmap_to_numpy(QPixmap.fromImage(qimage))


def rasterio_to_qimage(rasterio_src, longest_edge=None):
    """
    Load a scaled version of an image with colormap support

    Args:
        rasterio_src (rasterio.DatasetReader): Rasterio dataset reader object
        longest_edge (int, optional): If provided, scales to longest_edge while maintaining aspect ratio.

    Returns:
        QImage: Scaled image
    """
    try:
        # Check if the dataset is closed
        if not rasterio_src or getattr(rasterio_src, 'closed', True):
            # Attempt to reopen the dataset if we can get the path
            if hasattr(rasterio_src, 'name'):
                try:
                    rasterio_src = rasterio.open(rasterio_src.name)
                except Exception as reopen_error:
                    print(f"Error reopening dataset: {str(reopen_error)}")
                    return QImage()
            else:
                print("Cannot read from closed dataset without path information")
                return QImage()
                
        # Get the original size of the image
        original_width = rasterio_src.width
        original_height = rasterio_src.height

        # Calculate the scaled size based on input parameters
        if longest_edge is not None:
            # Scale to fit within max_size (for thumbnails)
            scale = min(longest_edge / original_width, longest_edge / original_height)
            scaled_width = int(original_width * scale)
            scaled_height = int(original_height * scale)
        else:
            # FIX: Use original size when full resolution is requested!
            scaled_width = original_width
            scaled_height = original_height

        # Read a downsampled version of the image
        window = Window(0, 0, original_width, original_height)

        # Check for single-band image with colormap
        has_colormap = False
        if rasterio_src.count == 1:
            try:
                has_colormap = rasterio_src.colormap(1) is not None
            except ValueError:
                has_colormap = False

        if rasterio_src.count == 1 and has_colormap:
            # Read the single band
            image = rasterio_src.read(1,
                                      window=window,
                                      out_shape=(scaled_height, scaled_width),
                                      resampling=rasterio.enums.Resampling.bilinear)

            # Get the colormap
            colormap = rasterio_src.colormap(1)

            # Create a lookup table for the colormap
            max_idx = max(colormap.keys()) + 1
            lut = np.zeros((max_idx, 3), dtype=np.uint8)

            # Fill the lookup table with RGB values
            for idx, color in colormap.items():
                if idx < max_idx:  # Safety check
                    lut[idx] = [color[0], color[1], color[2]]  # Ignore alpha

            # Clip image indices to valid range for the LUT
            image_indices = np.clip(image, 0, max_idx - 1).astype(np.uint8)

            # Use the image as indices into the lookup table
            # This is a vectorized operation that maps each pixel to its RGB value
            rgb_image = lut[image_indices]

            # Use RGB format for colormap images
            qimage_format = QImage.Format_RGB888
            image = rgb_image
            num_bands = 3

        elif rasterio_src.count < 3:
            # Grayscale image without colormap
            num_bands = 1
            qimage_format = QImage.Format_Grayscale8

            # Read a single band
            image = rasterio_src.read(1,
                                      window=window,
                                      out_shape=(scaled_height, scaled_width),
                                      resampling=rasterio.enums.Resampling.bilinear)

        else:
            # Read RGB bands
            num_bands = 3
            qimage_format = QImage.Format_RGB888

            image = rasterio_src.read([1, 2, 3],
                                      window=window,
                                      out_shape=(3, scaled_height, scaled_width),
                                      resampling=rasterio.enums.Resampling.bilinear)

            # Transpose to height, width, channels format
            image = np.transpose(image, (1, 2, 0))

        # Convert to uint8 if image is not already
        if image.dtype != np.uint8:
            if image.max() > 0:  # Avoid division by zero
                image = image.astype(float) * (255.0 / image.max())
            image = image.astype(np.uint8)

        # --- PHASE 1: ZERO-COPY QIMAGE ---
        # Ensure the array is contiguous in memory
        image_contiguous = np.ascontiguousarray(image)
        
        # Pass the memory pointer (.data) directly instead of .tobytes()
        qimage = QImage(image_contiguous.data,
                        scaled_width,
                        scaled_height,
                        scaled_width * num_bands,  # bytes per line for Greyscale or RGB
                        qimage_format)
        
        # CRITICAL: Prevent Python's garbage collector from destroying the array
        # while Qt is using it for rendering.
        qimage.ndarray_reference = image_contiguous
        # ---------------------------------

        return qimage

    except Exception as e:
        print(f"Error loading scaled image: {str(e)}")
        traceback.print_exc()
        return QImage()  # Return an empty QImage if there's an error


def decode_video_frame(image_path, raster):
    """
    Decode the frame a virtual video-frame path refers to, as a BGR array.

    Interactive inference must hold on to this array rather than re-reading
    ``raster.rasterio_src`` later: the VideoRaster shim is shared mutable state,
    and any preview / thumbnail decode that runs while an inference loop yields
    to the event loop (the progress bar calls processEvents) repoints it at a
    different frame.

    Args:
        image_path (str): Path to check; only 'video.mp4::frame_N' forms decode.
        raster (Raster): Raster the path belongs to.

    Returns:
        numpy.ndarray or None: BGR frame, or None if the path is not a virtual
            video frame or the decode failed.
    """
    if not isinstance(image_path, str) or '::frame_' not in image_path:
        return None

    try:
        from coralnet_toolbox.Rasters.VideoRaster import VideoRaster
        _, frame_idx = VideoRaster.parse_frame_path(image_path)
        if frame_idx is None or not hasattr(raster, 'get_bgr_frame'):
            return None
        return raster.get_bgr_frame(int(frame_idx))
    except Exception:
        return None


def bgr_to_qimage(bgr):
    """
    Convert a BGR numpy array to a deep-copied RGB888 QImage.

    Args:
        bgr (numpy.ndarray): (H, W, 3) BGR image data

    Returns:
        QImage or None: The converted image, or None on failure.
    """
    try:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        # .copy() so the QImage owns its bytes and does not alias the array
        return QImage(rgb.data, w, h, channels * w, QImage.Format_RGB888).copy()
    except Exception:
        return None


def rasterio_to_cropped_image(rasterio_src, window):
    """
    Convert a rasterio window to a QImage, supporting colormaps.

    Args:
        rasterio_src (rasterio.DatasetReader): Rasterio dataset reader object
        window (rasterio.windows.Window): Window to read from
    Returns:
        QImage: Cropped image as a QImage
    """
    try:
        # Check if the dataset is closed
        if not rasterio_src or getattr(rasterio_src, 'closed', True):
            # Attempt to reopen the dataset if we can get the path
            if hasattr(rasterio_src, 'name'):
                try:
                    rasterio_src = rasterio.open(rasterio_src.name)
                except Exception as reopen_error:
                    print(f"Error reopening dataset: {str(reopen_error)}")
                    return QImage()
            else:
                print("Cannot read from closed dataset without path information")
                return QImage()

        # Check for single-band image with colormap
        has_colormap = False
        if rasterio_src.count == 1:
            try:
                has_colormap = rasterio_src.colormap(1) is not None
            except ValueError:
                has_colormap = False

        if rasterio_src.count == 1 and has_colormap:
            # Read only the first band
            image = rasterio_src.read(1, window=window)

            # Get the colormap
            colormap = rasterio_src.colormap(1)

            # Create a lookup table for the colormap
            max_idx = max(colormap.keys()) + 1
            lut = np.zeros((max_idx, 3), dtype=np.uint8)

            # Fill the lookup table with RGB values
            for idx, color in colormap.items():
                if idx < max_idx:  # Safety check
                    lut[idx] = [color[0], color[1], color[2]]  # Ignore alpha

            # Clip image indices to valid range for the LUT
            image_indices = np.clip(image, 0, max_idx - 1).astype(np.uint8)

            # Use the image as indices into the lookup table
            rgb_image = lut[image_indices]

            # Use RGB format for colormap images
            qimage_format = QImage.Format_RGB888
            image = rgb_image
            num_bands = 3

        elif rasterio_src.count < 3:
            # Grayscale image without colormap
            num_bands = 1
            qimage_format = QImage.Format_Grayscale8
            # Read the single band
            image = rasterio_src.read(1, window=window)

        else:
            # Read RGB bands
            num_bands = 3
            qimage_format = QImage.Format_RGB888
            # Read the three bands and transpose to (height, width, channels)
            image = rasterio_src.read([1, 2, 3], window=window)
            image = np.transpose(image, (1, 2, 0))

        # Convert to uint8 if not already
        if image.dtype != np.uint8:
            if image.max() > 0:  # Avoid division by zero
                image = image.astype(float) * (255.0 / image.max())
            image = image.astype(np.uint8)

        # --- PHASE 1: ZERO-COPY QIMAGE ---
        # Ensure the array is contiguous in memory
        image_contiguous = np.ascontiguousarray(image)

        # Pass the memory pointer (.data) directly instead of .tobytes()
        qimage = QImage(image_contiguous.data,
                        int(window.width),
                        int(window.height),
                        int(window.width * num_bands),  # bytes per line
                        qimage_format)

        # CRITICAL: Prevent Python's garbage collector from destroying the array
        qimage.ndarray_reference = image_contiguous
        # ---------------------------------

        return qimage

    except Exception as e:
        print(f"Error loading cropped image: {str(e)}")
        traceback.print_exc()
        return QImage()  # Return an empty QImage if there's an error


def rasterio_to_numpy(rasterio_src, longest_edge=None):
    """
    Convert a rasterio dataset to a numpy array, with colormap support.

    Args:
        rasterio_src (rasterio.DatasetReader): Rasterio dataset reader object
        longest_edge (int, optional): If provided, scales to longest_edge while maintaining aspect ratio.

    Returns:
        numpy.ndarray: Image as a numpy array in format (h, w, c) for RGB or (h, w) for grayscale
    """
    try:
        # Check if the dataset is closed
        if not rasterio_src or getattr(rasterio_src, 'closed', True):
            # Attempt to reopen the dataset if we can get the path
            if hasattr(rasterio_src, 'name'):
                try:
                    rasterio_src = rasterio.open(rasterio_src.name)
                except Exception as reopen_error:
                    print(f"Error reopening dataset: {str(reopen_error)}")
                    return np.zeros((100, 100, 3), dtype=np.uint8)
            else:
                print("Cannot read from closed dataset without path information")
                return np.zeros((100, 100, 3), dtype=np.uint8)
                
        # Get the original size of the image
        original_width = rasterio_src.width
        original_height = rasterio_src.height

        # Calculate the scaled size based on input parameters
        if longest_edge is not None:
            # Scale to fit within max_size
            scale = min(longest_edge / original_width, longest_edge / original_height)
            scaled_width = int(original_width * scale)
            scaled_height = int(original_height * scale)
        else:
            # Use original size
            scaled_width = original_width
            scaled_height = original_height

        # Read a downsampled version of the image
        window = Window(0, 0, original_width, original_height)

        # Check for single-band image with colormap
        has_colormap = False
        if rasterio_src.count == 1:
            try:
                has_colormap = rasterio_src.colormap(1) is not None
            except ValueError:
                has_colormap = False

        if rasterio_src.count == 1 and has_colormap:
            # Read the single band
            image = rasterio_src.read(1,
                                      window=window,
                                      out_shape=(scaled_height, scaled_width),
                                      resampling=rasterio.enums.Resampling.bilinear)

            # Get the colormap
            colormap = rasterio_src.colormap(1)

            # Create a lookup table for the colormap
            max_idx = max(colormap.keys()) + 1
            lut = np.zeros((max_idx, 3), dtype=np.uint8)

            # Fill the lookup table with RGB values
            for idx, color in colormap.items():
                if idx < max_idx:  # Safety check
                    lut[idx] = [color[0], color[1], color[2]]  # Ignore alpha

            # Clip image indices to valid range for the LUT
            image_indices = np.clip(image, 0, max_idx - 1).astype(np.uint8)

            # Use the image as indices into the lookup table
            # This is a vectorized operation that maps each pixel to its RGB value
            rgb_image = lut[image_indices]

            # Use the colorized RGB version of the image
            image = rgb_image

        elif rasterio_src.count == 1:
            # Single-band image without colormap (grayscale)
            image = rasterio_src.read(1,
                                      window=window,
                                      out_shape=(scaled_height, scaled_width),
                                      resampling=rasterio.enums.Resampling.bilinear)

            # Convert to 3-channel grayscale image
            image = np.stack([image] * 3, axis=-1)  # Stack the single band to create 3 channels

        elif rasterio_src.count >= 3:
            # Multi-band image (RGB)
            image = rasterio_src.read([1, 2, 3],
                                      window=window,
                                      out_shape=(3, scaled_height, scaled_width),
                                      resampling=rasterio.enums.Resampling.bilinear)

            # Transpose to height, width, channels format
            image = np.transpose(image, (1, 2, 0))

        else:
            raise ValueError(f"Unsupported number of bands: {rasterio_src.count}")

        # Convert to uint8 if not already
        if image.dtype != np.uint8:
            if image.max() > 0:  # Avoid division by zero
                image = image.astype(float) * (255.0 / image.max())
            image = image.astype(np.uint8)

        return image

    except Exception as e:
        print(f"Error converting rasterio image to numpy: {str(e)}")
        traceback.print_exc()
        # Return a small empty array
        return np.zeros((100, 100, 3), dtype=np.uint8)


def work_area_to_numpy_bgr(rasterio_src, work_area):
    """
    Work-area pixels in BGR, for models that follow the cv2 convention.

    Ultralytics documents its numpy input as "an image read by cv2 (BGR channel
    order)", so the SAM and SeeAnything predictors want BGR, not RGB. Feeding
    them the RGB that `work_area_to_numpy` returns would swap red and blue in
    everything they see.

    Historically these tools got their pixels by slicing a full-image array
    from `pixmap_to_numpy`, which returns BGR despite a docstring promising RGB
    (its channel-swap branch compares the *builtin* `format` against
    `QImage.Format_ARGB32` and never fires). That happened to be correct for
    these consumers; this helper makes it deliberate rather than accidental.

    Not for feature extractors: `Extractor.extract_dense` takes `image_rgb` and
    means it. Use `work_area_to_numpy` there.

    Args:
        rasterio_src: rasterio DatasetReader object
        work_area: WorkArea object or QRectF

    Returns:
        numpy.ndarray: (h, w, 3) BGR image data, or None.
    """
    rgb = work_area_to_numpy(rasterio_src, work_area)
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return rgb
    return np.ascontiguousarray(rgb[:, :, ::-1])


def work_area_to_numpy(rasterio_src, work_area):
    """
    Extract image data from a work area as a numpy array.
    Properly handles colormaps and different band types.

    Args:
        rasterio_src: rasterio DatasetReader object
        work_area: WorkArea object or QRectF

    Returns:
        numpy.ndarray: Image data from the work area as numpy array (h, w, 3) for RGB, (h, w) for grayscale
    """
    if not rasterio_src:
        return None
        
    # Check if the dataset is closed
    if getattr(rasterio_src, 'closed', True):
        # Attempt to reopen the dataset if we can get the path
        if hasattr(rasterio_src, 'name'):
            try:
                rasterio_src = rasterio.open(rasterio_src.name)
            except Exception as reopen_error:
                print(f"Error reopening dataset: {str(reopen_error)}")
                return None
        else:
            print("Cannot read from closed dataset without path information")
            return None

    # If we got a WorkArea object, use its rect
    if hasattr(work_area, 'rect'):
        rect = work_area.rect
    else:
        rect = work_area

    # Create a rasterio window from the rect
    window = Window(
        col_off=int(rect.x()),
        row_off=int(rect.y()),
        width=int(rect.width()),
        height=int(rect.height())
    )

    try:
        return read_window_rgb(rasterio_src, window)

    except Exception as e:
        traceback.print_exc()
        return None


def _has_colormap(rasterio_src):
    """True for a single-band raster carrying a colormap."""
    if rasterio_src.count != 1:
        return False
    try:
        return rasterio_src.colormap(1) is not None
    except ValueError:
        return False


def read_window_rgb(rasterio_src, window, max_value=None):
    """
    Read one window of a raster as an (h, w, 3) uint8 RGB array.

    Colormaps are applied, and grayscale is repeated into three channels, the
    same way the image display converts pixels.

    Data that is not uint8 is scaled into 0-255 by dividing by `max_value`.
    Without one, each window is divided by its own maximum, which is what
    work_area_to_numpy has always done. That gives every window of a 16-bit
    raster a different brightness stretch, so callers cutting one raster into
    many images should pass raster_display_max(src) to scale them all alike.

    Args:
        rasterio_src: open rasterio dataset.
        window: rasterio Window to read.
        max_value (float, optional): value that maps to 255 for non-uint8 data.

    Returns:
        numpy.ndarray: (h, w, 3) uint8 RGB.
    """
    if _has_colormap(rasterio_src):
        image = rasterio_src.read(1, window=window)
        colormap = rasterio_src.colormap(1)

        # Lookup table from colormap index to RGB
        max_idx = max(colormap.keys()) + 1
        lut = np.zeros((max_idx, 3), dtype=np.uint8)
        for idx, color in colormap.items():
            if idx < max_idx:  # Safety check
                lut[idx] = [color[0], color[1], color[2]]  # Ignore alpha

        # Clip image indices to valid range for the LUT, then colorize
        image_indices = np.clip(image, 0, max_idx - 1).astype(np.uint8)
        image = lut[image_indices]

    elif rasterio_src.count < 3:
        # Grayscale image without colormap, as 3 channels
        image = rasterio_src.read(1, window=window)
        image = np.stack([image] * 3, axis=-1)

    else:
        # RGB bands, as height, width, channels
        image = rasterio_src.read([1, 2, 3], window=window)
        image = np.transpose(image, (1, 2, 0))

    # Convert to uint8 if not already
    if image.dtype != np.uint8:
        if max_value:
            image = np.clip(image.astype(float) * (255.0 / max_value), 0, 255)
        elif image.max() > 0:  # Avoid division by zero
            image = image.astype(float) * (255.0 / image.max())
        image = image.astype(np.uint8)

    return image


def raster_display_max(rasterio_src):
    """
    Largest pixel value over the bands read_window_rgb uses, for scaling a whole raster alike.

    The full-resolution display divides by the whole image's maximum, so
    passing this to read_window_rgb gives windows the brightness the image
    shows on screen. Read block by block, so memory stays bounded on large
    orthomosaics.

    Returns:
        float or None: None when no scaling applies (uint8 data, or a colormap).
    """
    if _has_colormap(rasterio_src):
        return None

    bands = [1] if rasterio_src.count < 3 else [1, 2, 3]
    if all(rasterio_src.dtypes[band - 1] == 'uint8' for band in bands):
        return None

    max_value = 0
    for _, block in rasterio_src.block_windows(1):
        max_value = max(max_value, float(rasterio_src.read(bands, window=block).max()))
    return max_value or None


def get_view_scale(transform):
    """
    Get the true uniform scale factor of a QGraphicsView transform.

    transform.m11()/.m22() alone only equal the uniform zoom when the view is
    unrotated. AnnotationWindow's rotate gesture mixes rotation into those
    cells (m11 = m22 = zoom * cos(angle)), which passes through 0 at 90/270
    degrees and goes negative beyond that - breaking anything that sizes
    itself as screen_px / m11. hypot(m11, m12) is the magnitude of the
    transformed x-axis basis vector, which recovers the true scale at any
    rotation angle since these view transforms are always rotate +
    uniform-scale (no shear, no independent x/y scale).

    :param transform: QTransform, e.g. view.transform()
    :return: float, the uniform scale factor (always >= 0)
    """
    return math.hypot(transform.m11(), transform.m12())


def pixmap_to_numpy(pixmap):
    """
    Convert a QPixmap to an RGB NumPy array.

    Returns RGB, as the name and this docstring have always claimed. Until now
    it returned **BGR**: it read the raw bytes of the 32-bit image that
    `QPixmap.toImage()` produces -- which are B, G, R, X on a little-endian
    machine -- and its swap branch tested the *builtin* `format` against
    `QImage.Format_ARGB32`, an expression that is never true, so the swap never
    happened. Verified across RGB888, RGB32, ARGB32 and ARGB32_Premultiplied:
    all four came back BGR.

    Use `pixmap_to_numpy_bgr` for ultralytics, which documents its numpy input
    as cv2-order and whose `preprocess` does `im[..., ::-1]` on the way in.

    :param pixmap: QPixmap to convert
    :return: numpy.ndarray in format (h, w, 3) with RGB values
    """
    return _pixmap_to_numpy_bgr_or_rgb(pixmap, want_bgr=False)


def pixmap_to_numpy_bgr(pixmap):
    """
    Convert a QPixmap to a BGR NumPy array, for cv2-convention consumers.

    Ultralytics documents its numpy input as "an image read by cv2 (BGR channel
    order)" and converts with `im[..., ::-1]` internally, so every predictor,
    classifier and `model.embed` call wants this rather than RGB.

    :param pixmap: QPixmap to convert
    :return: numpy.ndarray in format (h, w, 3) with BGR values
    """
    return _pixmap_to_numpy_bgr_or_rgb(pixmap, want_bgr=True)


def _pixmap_to_numpy_bgr_or_rgb(pixmap, want_bgr):
    """Shared implementation for the two channel orders."""
    try:
        image = pixmap.toImage()

        # Normalise the format so the byte layout is known rather than assumed.
        # toImage() can hand back RGB32, ARGB32 or ARGB32_Premultiplied
        # depending on the pixmap, and they do not share a byte order.
        if image.format() != QImage.Format_RGBA8888:
            image = image.convertToFormat(QImage.Format_RGBA8888)

        width = image.width()
        height = image.height()

        # RGBA8888 is R, G, B, A in memory order on every platform, so no
        # endian-dependent shuffling is needed here. Honour bytesPerLine rather
        # than assuming width * 4: Qt pads scanlines, and an odd width would
        # otherwise shear the image.
        stride = image.bytesPerLine()
        buffer = image.bits().asstring(stride * height)
        numpy_array = np.frombuffer(buffer, dtype=np.uint8).reshape((height, stride // 4, 4))
        numpy_array = numpy_array[:, :width, :3]

        if want_bgr:
            numpy_array = numpy_array[:, :, ::-1]

        # The buffer belongs to a QImage that goes out of scope here, so the
        # result must own its memory.
        return np.ascontiguousarray(numpy_array)

    except Exception as e:
        print(f"Error converting QImage to numpy: {e}")
        # Return a small empty array if conversion fails
        return np.zeros((256, 256, 3), dtype=np.uint8)


def pixmap_to_pil(pixmap):
    """
    Convert a QPixmap to a PIL Image.
    
    :param pixmap: QPixmap to convert
    :return: PIL Image in RGB format
    """
    from PIL import Image
    
    # Convert pixmap to numpy array first
    image_np = pixmap_to_numpy(pixmap)
    
    # Convert numpy array to PIL Image
    if len(image_np.shape) == 2:  # Grayscale
        pil_image = Image.fromarray(image_np, mode='L').convert('RGB')
    else:  # RGB
        pil_image = Image.fromarray(image_np, mode='RGB')
    
    return pil_image


def scale_pixmap(pixmap, max_size):
    """Scale pixmap and graphic if they exceed max dimension while preserving aspect ratio"""
    width = pixmap.width()
    height = pixmap.height()
    
    # Check if scaling is needed
    if width <= max_size and height <= max_size:
        return pixmap
        
    # Calculate scale factor based on largest dimension
    scale = max_size / max(width, height)
    
    # Scale pixmap
    scaled_pixmap = pixmap.scaled(
        int(width * scale), 
        int(height * scale),
        Qt.KeepAspectRatio,
        Qt.SmoothTransformation
    )
    
    return scaled_pixmap


@lru_cache(maxsize=1)
def _bundled_colormap_names():
    """
    Map lowercased pyqtgraph colormap names to the names on disk.

    Returns:
        dict: {lowercase name: real name}, empty if the list cannot be read.
    """
    import pyqtgraph as pg

    try:
        return {name.lower(): name for name in pg.colormap.listMaps()}
    except Exception as e:
        print(f"Warning: could not list pyqtgraph colormaps: {e}")
        return {}


def get_colormap(name):
    """
    Look up a pyqtgraph ColorMap by display name, tolerating capitalisation.

    pyqtgraph resolves an unqualified name by opening a file under its
    ``colors/maps`` directory, and those files are lowercase ('plasma.csv').
    The UI labels them capitalised ('Plasma'), which only resolves on a
    case-insensitive filesystem - so a name that works on Windows and macOS
    raises FileNotFoundError on Linux (the Docker image), taking the overlay
    and its dropdown swatches down with it. Match case-insensitively against
    the bundled maps first, then fall back to matplotlib's larger set for
    names an older pyqtgraph does not ship.

    Args:
        name (str): Colormap name in any capitalisation, e.g. 'Plasma'.

    Returns:
        pyqtgraph.ColorMap or None: The colormap, or None for an empty name,
            'None', or a name nothing recognises.
    """
    import pyqtgraph as pg

    if not name:
        return None
    key = str(name).strip()
    if not key or key.lower() == 'none':
        return None

    canonical = _bundled_colormap_names().get(key.lower())
    if canonical is not None:
        try:
            return pg.colormap.get(canonical)
        except Exception as e:
            print(f"Warning: could not load bundled colormap '{canonical}': {e}")

    # Not shipped by this pyqtgraph build; matplotlib carries the same names
    try:
        return pg.colormap.get(key.lower(), source='matplotlib')
    except Exception:
        return None


# Length units understood by convert_scale_units. Kept in sync with the
# conversion tables inside that function; used to tell a real length unit from a
# placeholder such as 'px' (relative depth), which convert_scale_units passes
# through unchanged.
LENGTH_UNITS = frozenset([
    'metre', 'meter', 'm',
    'millimetre', 'millimeter', 'mm',
    'centimetre', 'centimeter', 'cm',
    'kilometre', 'kilometer', 'km',
    'inch', 'in',
    'foot', 'ft',
    'yard', 'yd',
    'mile', 'mi',
    'us survey foot',
])


def convert_measurement(value, base_unit, target_unit, squared=False, power=None):
    """
    Convert a measurement, reporting the unit the result is actually in.

    convert_scale_units returns its input unchanged when it does not recognise a
    unit, which makes an impossible conversion look like a successful one: the
    caller relabels the number as the target unit even though nothing was
    converted. This wrapper refuses to relabel in that case, so a value whose
    unit cannot be converted keeps its own unit and stays visibly unconverted.

    Args:
        value (float): The measurement to convert.
        base_unit (str): The unit `value` is currently in.
        target_unit (str): The desired unit.
        squared (bool): True for areas, where the linear factor is squared.
        power (int): Exponent applied to the linear factor, for measurements
            that are not lengths or areas -- 3 for a volume. Overrides
            `squared` when given.

    Returns:
        tuple (float, str, bool): The value, the unit it is really in, and
            whether the conversion actually happened.
    """
    if power is None:
        power = 2 if squared else 1

    if not is_length_unit(base_unit) or not is_length_unit(target_unit):
        # Nothing sensible to convert to or from - leave the value alone
        return value, base_unit, False

    factor = convert_scale_units(1.0, base_unit, target_unit) ** power
    return value * factor, target_unit, True


def format_measurement(value, decimals=2):
    """
    Format a measurement for display without collapsing small values to zero.

    Measurements are held in metres, so a fixed 2-decimal format erases anything
    below a centimetre - and an area below 0.005 m2 reads as '0.00' in every
    unit, which makes a unit change look like it did nothing. Values too small
    for the requested precision fall back to significant figures instead.

    Args:
        value (float): The value to format.
        decimals (int): Decimal places used for values large enough to warrant them.

    Returns:
        str: Formatted value, e.g. '12.34', '0.02' or '2.5e-05'.
    """
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)

    if v == 0:
        return "0"
    if abs(v) >= 10 ** (-decimals):
        return f"{v:.{decimals}f}"
    # Too small for fixed notation at this precision - keep it readable
    return f"{v:.3g}"


def is_length_unit(unit):
    """
    Check whether a unit string names a real length that can be converted.

    Relative z-channels carry 'px' (or another placeholder), which
    convert_scale_units returns unchanged. Metrics derived from such data are
    not in real-world units, so callers use this to label them honestly rather
    than to block the calculation.

    Args:
        unit (str): Unit string to test.

    Returns:
        bool: True if the unit is a convertible length unit.
    """
    if not unit:
        return False
    return unit.lower().strip() in LENGTH_UNITS


def compose_volume_unit(xy_unit, z_unit):
    """
    Build the unit label for a volume derived from an XY scale and a z-channel.

    Volume is an area times a height, so its unit is the XY unit squared times
    the z unit. When z is a real length in the same terms as XY the label
    collapses to a cube (e.g. 'm3'); when z is relative (e.g. 'px') the
    mismatch stays visible in the label instead of being silently reported as a
    real-world volume.

    Args:
        xy_unit (str): Unit of the XY scale (e.g. 'm').
        z_unit (str): Unit of the z-channel, or None if it matches the XY unit.

    Returns:
        str: A unit label such as 'm3' or 'm2 - px'.
    """
    xy = xy_unit if xy_unit else '?'
    # No z unit means the caller treats z as already being in the XY unit
    if z_unit is None or not str(z_unit).strip():
        return f"{xy}³"
    if is_length_unit(z_unit):
        return f"{xy}³"
    return f"{xy}² · {z_unit}"


def compose_surface_area_unit(xy_unit, z_unit):
    """
    Build the unit label for a 3D surface area.

    The slope term inside the surface-area integral is only dimensionless when
    the z-channel shares units with the XY scale. If it does not, the result is
    not a real-world area and the label says so rather than claiming one.

    Args:
        xy_unit (str): Unit of the XY scale (e.g. 'm').
        z_unit (str): Unit of the z-channel, or None if it matches the XY unit.

    Returns:
        str: A unit label such as 'm2' or 'm2 (z in px)'.
    """
    xy = xy_unit if xy_unit else '?'
    if z_unit is None or not str(z_unit).strip() or is_length_unit(z_unit):
        return f"{xy}²"
    return f"{xy}² (z in {z_unit})"


def convert_scale_units(value, from_unit, to_unit):
    """
    Convert a value from one unit to another. Supports common metric and imperial units.

    Args:
        value (float): The value to convert.
        from_unit (str): The unit to convert from (e.g., 'metre', 'm', 'cm', 'foot', 'us survey foot').
        to_unit (str): The unit to convert to (e.g., 'mm', 'cm', 'm', 'km').

    Returns:
        float: The converted value.
    """
    from_unit = from_unit.lower()
    to_unit = to_unit.lower()

    # Conversion factors to meters
    to_meters = {
        'metre': 1.0,
        'meter': 1.0,
        'm': 1.0,
        'millimetre': 0.001,
        'millimeter': 0.001,
        'mm': 0.001,
        'centimetre': 0.01,
        'centimeter': 0.01,
        'cm': 0.01,
        'kilometre': 1000.0,
        'kilometer': 1000.0,
        'km': 1000.0,
        'inch': 0.0254,
        'in': 0.0254,
        'foot': 0.3048,
        'ft': 0.3048,
        'yard': 0.9144,
        'yd': 0.9144,
        'mile': 1609.344,
        'mi': 1609.344,
        'us survey foot': 1200 / 3937,
    }

    # Conversion factors from meters
    from_meters = {
        'millimetre': 1000.0,
        'millimeter': 1000.0,
        'mm': 1000.0,
        'centimetre': 100.0,
        'centimeter': 100.0,
        'cm': 100.0,
        'metre': 1.0,
        'meter': 1.0,
        'm': 1.0,
        'kilometre': 0.001,
        'kilometer': 0.001,
        'km': 0.001,
        'inch': 1 / 0.0254,
        'in': 1 / 0.0254,
        'foot': 1 / 0.3048,
        'ft': 1 / 0.3048,
        'yard': 1 / 0.9144,
        'yd': 1 / 0.9144,
        'mile': 1 / 1609.344,
        'mi': 1 / 1609.344,
        'us survey foot': 3937 / 1200,
    }

    if from_unit not in to_meters:
        # If from_unit is unknown, return original value as a fallback
        return value

    # Convert from_unit to meters
    value_in_meters = value * to_meters[from_unit]

    if to_unit not in from_meters:
        # If to_unit is unknown, return value in meters as a fallback
        return value_in_meters

    # Convert from meters to to_unit
    return value_in_meters * from_meters[to_unit]


def load_z_channel_from_file(z_channel_path, target_width=None, target_height=None, z_data_type=None):
    """
    Load a depth map / elevation map from file using rasterio.
    """
    import os
    import rasterio
    import numpy as np
    
    try:
        if not os.path.exists(z_channel_path):
            print(f"Z-channel file does not exist: {z_channel_path}")
            return None, None, None
            
        with rasterio.open(z_channel_path) as src:
            if src.count != 1:
                return None, None, None
            
            z_nodata = src.nodata
            z_data = src.read(1).astype(np.float32)
            
            # Protect NoData edges from blending into real data during warp
            if z_nodata is not None:
                z_data[z_data == z_nodata] = np.nan
            elif z_data_type == 'depth':
                z_data[z_data == 0] = np.nan
            
            # Restore the nodata value safely to the newly interpolated pixels
            if z_nodata is not None:
                z_data[np.isnan(z_data)] = z_nodata
            elif z_data_type == 'depth':
                z_data[np.isnan(z_data)] = 0

            return z_data, z_channel_path, z_nodata
            
    except Exception as e:
        print(f"Error loading z-channel from {z_channel_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None
    

def detect_z_channel_units_from_file(z_channel_path):
    """
    Attempt to detect z-channel units from GeoTIFF metadata (CRS).
    
    Args:
        z_channel_path (str): Path to the z-channel file
        
    Returns:
        tuple: (units_str, confidence) where confidence is 'high', 'medium', or None
               Examples: ('metres', 'high'), ('feet', 'high'), (None, None)
    """
    try:
        if not os.path.exists(z_channel_path):
            return None, None
            
        with rasterio.open(z_channel_path) as src:
            # Try to get CRS information
            if src.crs is not None:
                try:
                    # Get the linear units from the CRS
                    linear_units = src.crs.linear_units
                    if linear_units:
                        # rasterio returns units as lowercase string (e.g., 'metre', 'foot')
                        return linear_units.lower(), 'high'
                except Exception as e:
                    print(f"Warning: Could not extract linear units from CRS: {e}")
                    return None, None
            
            # If no CRS, return None
            return None, None
            
    except Exception as e:
        print(f"Error detecting z-channel units from {z_channel_path}: {e}")
        return None, None


def normalize_z_unit(unit_str):
    """
    Normalize a z-unit string to a standard short-form format.
    This ensures consistency with scale unit conventions.
    
    Args:
        unit_str (str): Unit string to normalize (e.g., 'metre', 'm', 'foot', 'ft')
        
    Returns:
        str: Normalized unit string in short form (e.g., 'm', 'ft', 'cm', 'px')
    """
    if unit_str is None:
        return None
        
    unit_str = unit_str.lower().strip()
    
    # Map various spellings to normalized short forms
    unit_map = {
        # Metric - to short form
        'metre': 'm',
        'meter': 'm',
        'meters': 'm',
        'metres': 'm',
        'mm': 'mm',
        'millimeter': 'mm',
        'millimeters': 'mm',
        'millimetres': 'mm',
        'cm': 'cm',
        'centimeter': 'cm',
        'centimeters': 'cm',
        'centimetres': 'cm',
        'km': 'km',
        'kilometer': 'km',
        'kilometers': 'km',
        'kilometres': 'km',
        
        # Imperial - to short form
        'ft': 'ft',
        'foot': 'ft',
        'feet': 'ft',
        'in': 'in',
        'inch': 'in',
        'inches': 'in',
        'yd': 'yd',
        'yard': 'yd',
        'yards': 'yd',
        'mi': 'mi',
        'mile': 'mi',
        'miles': 'mi',
        'us survey foot': 'ft',
        'us survey feet': 'ft',
        
        # Special - to short form
        'pixel': 'px',
        'pixels': 'px',
        'px': 'px',
        'pix': 'px',
    }
    
    return unit_map.get(unit_str, unit_str)


def get_standard_z_units():
    """
    Get a list of standard z-channel units for UI selection.
    Returns short-form units matching scale unit conventions.
    
    Returns:
        list: List of unit abbreviations ('mm', 'cm', 'm', etc.)
    """
    return ['mm', 'cm', 'm', 'km', 'in', 'ft', 'yd', 'mi', 'px']


def calculate_linear_transform_from_percentiles(source_data, target_min, target_max, min_percentile=5, 
                                                max_percentile=95):
    """
    Calculate linear transform (scale and offset) to map source data to target range.
    Uses percentiles for robust range estimation (avoids outliers).
    
    This computes: z_transformed = scale * z_source + offset
    
    Args:
        source_data (numpy.ndarray): Source data array
        target_min (float): Target minimum value
        target_max (float): Target maximum value
        min_percentile (float): Lower percentile for range calculation (default 5)
        max_percentile (float): Upper percentile for range calculation (default 95)
        
    Returns:
        tuple: (scale, offset, source_p_min, source_p_max)
            - scale (float): Multiplicative scaling factor
            - offset (float): Additive offset
            - source_p_min (float): Source data value at min percentile
            - source_p_max (float): Source data value at max percentile
            
    Raises:
        ValueError: If source data range is too small or invalid
    """
    import numpy as np
    
    # Remove NaN values for percentile calculation
    valid_data = source_data[~np.isnan(source_data)]
    
    if len(valid_data) == 0:
        raise ValueError("No valid (non-NaN) data to compute transform")
    
    # Calculate percentiles
    source_p_min = np.percentile(valid_data, min_percentile)
    source_p_max = np.percentile(valid_data, max_percentile)
    
    source_range = source_p_max - source_p_min
    target_range = target_max - target_min
    
    if source_range < 1e-6:
        raise ValueError("Source data range is too small (nearly constant values)")
    
    if target_range < 1e-6:
        raise ValueError("Target range is too small")
    
    # Calculate linear transform
    scale = target_range / source_range
    offset = target_min - (scale * source_p_min)
    
    return scale, offset, source_p_min, source_p_max
    

def simplify_polygon(xy_points, simplify_tolerance=0.1):
    """
    Filter a list of points to keep only the largest polygon and simplify it.

    :param xy_points: List of (x, y) coordinates that might form multiple polygons
    :param simplify_tolerance: Tolerance parameter for polygon simplification (higher values = more simplification)
    :return: List of (x, y) coordinates for the largest, simplified polygon
    """
    # Convert input points to a numpy array if not already
    if not isinstance(xy_points, np.ndarray):
        xy_points = np.array(xy_points)

    try:
        # Create a polygon from the points
        polygon = Polygon(xy_points)

        # If we have an invalid polygon, handle it
        if not polygon.is_valid:
            # Buffer(0) is a common trick to fix invalid polygons
            polygon = polygon.buffer(0)

        # Get all polygons (in case we have a MultiPolygon)
        if polygon.geom_type == 'MultiPolygon':
            # Find the polygon with the largest area
            polygons = list(polygon.geoms)
            largest_polygon = max(polygons, key=lambda p: p.area)
        else:
            largest_polygon = polygon

        # Simplify the largest polygon to reduce the number of vertices
        # preserve_topology=True ensures the simplified polygon doesn't self-intersect
        simplified_polygon = largest_polygon.simplify(tolerance=simplify_tolerance, preserve_topology=True)

        # In rare cases, simplification could create a MultiPolygon
        # If that happens, take only the largest part
        if simplified_polygon.geom_type == 'MultiPolygon':
            simplified_polygon = max(list(simplified_polygon.geoms), key=lambda p: p.area)

        # Extract the exterior coordinates from the simplified polygon
        simplified_coords = list(simplified_polygon.exterior.coords)

        # Return all points except the last one (Shapely adds a duplicate point at the end)
        return simplified_coords[:-1]

    except Exception as e:
        print(f"Warning: Error filtering/simplifying polygon: {e}")
        # Return original points if something went wrong
        return xy_points.tolist() if isinstance(xy_points, np.ndarray) else xy_points


def densify_polygon(xy_points):
    """
    Densify a polygon by adding one vertex between each pair of consecutive vertices.
    :param xy_points: List of (x, y) coordinates
    :return: List of (x, y) coordinates with more points
    """
    if not isinstance(xy_points, np.ndarray):
        xy_points = np.array(xy_points)

    try:
        # Remove duplicate last point if present (Shapely convention)
        if np.allclose(xy_points[0], xy_points[-1]):
            xy_points = xy_points[:-1]

        densified = []
        n = len(xy_points)
        for i in range(n):
            p1 = xy_points[i]
            p2 = xy_points[(i + 1) % n]  # wrap around for closed polygon
            densified.append(tuple(p1))
            # Insert midpoint
            midpoint = (p1 + p2) / 2
            densified.append(tuple(midpoint))
        return densified

    except Exception as e:
        print(f"Warning: Error densifying polygon: {e}")
        return xy_points.tolist() if isinstance(xy_points, np.ndarray) else xy_points


def polygonize_mask_with_holes(mask_tensor, epsilon=1.0):
    """
    Convert a mask tensor into an exterior ring plus the holes inside it.

    Contours are traced on the FILLED mask. An earlier version ran a Laplacian
    edge filter first and traced the resulting 1-2 px outline, which handed
    RETR_CCOMP the wrong topology: the ring's inner boundary came back as a
    child contour -- a hole that does not exist in the mask -- and the exterior
    was inflated by the width of the edge band. Every blob therefore acquired a
    phantom hole, roughly doubling the vertex count the annotation layer has to
    draw. Tracing the filled region yields the true exterior and only genuine
    holes.

    Args:
        mask_tensor (torch.Tensor): A boolean or uint8 prediction tensor.
        epsilon (float): Douglas-Peucker simplification tolerance.

    Returns:
        tuple: ``(exterior, holes)`` where ``exterior`` is a list of ``[x, y]``
        points for the largest filled region and ``holes`` is a list of such
        rings, each lying inside that region. Both are empty when nothing was
        found.
    """
    # Reduce to a single 2D plane; a batched or channelled tensor contributes
    # only its first plane, matching the previous squeeze() behaviour.
    working = mask_tensor
    if working.dim() > 2:
        working = working.reshape(-1, *working.shape[-2:])[0]

    mask_np = np.ascontiguousarray((working > 0).to(torch.uint8).cpu().numpy())

    # TC89_KCOS rather than SIMPLE: it pre-filters to dominant points, leaving
    # approxPolyDP less to chew on.
    contours, hierarchy = cv2.findContours(mask_np, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS)

    if not contours or hierarchy is None:
        return [], []

    # Pick the largest top-level contour as the exterior. Area is measured on
    # the raw contour, before simplification, so the choice does not depend on
    # how much epsilon happened to remove.
    best_index = -1
    max_area = -1.0
    for i in range(len(contours)):
        if hierarchy[0][i][3] != -1:
            continue
        area = cv2.contourArea(contours[i])
        if area > max_area:
            max_area = area
            best_index = i

    if best_index < 0:
        return [], []

    simplified = cv2.approxPolyDP(contours[best_index], epsilon, closed=True)
    if len(simplified) < 3:
        return [], []
    exterior = simplified.squeeze(axis=1).tolist()

    # Keep only the holes belonging to the exterior that was chosen. The
    # previous version collected every child contour in the image, so a second
    # blob's holes were attached to the first blob's ring.
    holes = []
    for i in range(len(contours)):
        if hierarchy[0][i][3] != best_index:
            continue
        simplified_hole = cv2.approxPolyDP(contours[i], epsilon, closed=True)
        if len(simplified_hole) < 3:
            continue
        holes.append(simplified_hole.squeeze(axis=1).tolist())

    return exterior, holes


# How long a message that reports how an operation ended stays in the status bar
STATUS_SUMMARY_MS = 10000


def show_status(main_window, message, timeout=0):
    """Say in the main window's status bar what is happening, painted at once.

    The work it describes runs on the GUI thread, so without the repaint it
    would only appear once that work is over. A timeout of 0 keeps it up
    until the next message replaces it, so every operation that posts one
    must post a closing message (STATUS_SUMMARY_MS) on each way out.
    """
    try:
        status_bar = main_window.status_bar
        status_bar.showMessage(message, timeout)
        status_bar.repaint()
    except Exception:
        pass  # A status message must never be the reason an operation fails


def plural(count, singular, plural_form=None):
    """'1 image', '3 images'."""
    word = singular if count == 1 else (plural_form or singular + "s")
    return f"{count} {word}"


def _same_file(path, other, sample=16384):
    """Whether two files hold the same bytes, judged by size and three samples."""
    try:
        size = os.path.getsize(path)
        if size != os.path.getsize(other):
            return False
        with open(path, 'rb') as a, open(other, 'rb') as b:
            for start in (0, size // 2, max(0, size - sample)):
                a.seek(start)
                b.seek(start)
                if a.read(sample) != b.read(sample):
                    return False
        return True
    except OSError:
        return False


def find_copies(paths, known_paths):
    """Which of `paths` are files already among `known_paths`, as {path: known path}.

    Finds copies in other folders too, by name, size and contents. Name and size
    are not enough on their own: uncompressed frames of two videos share both.
    """
    by_name = {}
    for known in known_paths:
        by_name.setdefault(os.path.basename(known).lower(), []).append(known)

    copies = {}
    for path in paths:
        namesakes = by_name.get(os.path.basename(path).lower(), ())
        if path in namesakes:
            copies[path] = path
            continue
        known = next((known for known in namesakes if _same_file(path, known)), None)
        if known is not None:
            copies[path] = known
    return copies


def console_user(error_msg, parent=None):
    """
    Display an error message to the user via both terminal and GUI dialog.

    :param error_msg: The error message to display
    :param parent: Parent widget for the QMessageBox (optional)
    :return: None
    """
    url = "https://github.com/Jordan-Pierce/CoralNet-Toolbox/issues"

    # Show error in terminal
    print("\n\n\nUh oh! It looks like something went wrong!")
    print(f"{'∨' * 60}")
    print(f"\n{error_msg}\n")
    print(f"{'^' * 60}")
    print("Please create a ticket and copy this error so we can get this fixed:")
    print(f"{url}")


# Uncaught-exception reporting state; only ever touched on the GUI thread
_exception_dialog_open = False
_reported_exceptions = set()


def except_hook(cls, exception, traceback_obj, main_window=None):
    """Report an uncaught exception and keep the application running.

    Installed as sys.excepthook. PyQt hands an exception raised in a slot or an
    event handler to this hook and then carries on with the event loop, so one
    failed action no longer ends the session and takes unsaved annotations with
    it. Whatever that action was doing may be left incomplete, which is why the
    dialog offers to save.

    An exception raised on a worker thread goes to the console only: Qt widgets
    cannot be created off the GUI thread.

    An exception that keeps recurring (one raised from a paint or mouse-move
    handler fires on every event) gets a dialog the first time only. Repeats,
    and anything raised while the dialog is open, go to the console and the
    status bar, so the dialog cannot reopen in a loop.

    The dialog is posted to the event loop rather than opened here; see
    _show_exception_dialog for why. Nothing in this hook may raise: an
    excepthook that raises costs the report, and the console with it.
    """
    global _exception_dialog_open

    # Full traceback, chained causes included, to the console. Guarded because
    # sys.stderr is not always writable: during a training run it is a RunLog
    # proxy whose sink goes away when the run ends, and a hook that raises here
    # loses the report entirely ("Error in sys.excepthook", then "lost
    # sys.stderr", and the exception it was reporting is never shown).
    try:
        sys.__excepthook__(cls, exception, traceback_obj)
    except Exception:
        pass

    app = QApplication.instance()
    if app is None:
        return

    # Ctrl+C in the terminal, or sys.exit() inside a slot, still means quit
    if issubclass(cls, (KeyboardInterrupt, SystemExit)):
        app.quit()
        return

    if threading.current_thread() is not threading.main_thread():
        return

    frames = traceback.extract_tb(traceback_obj)
    origin = (frames[-1].filename, frames[-1].lineno) if frames else None
    key = (cls.__name__, origin)
    if _exception_dialog_open or key in _reported_exceptions:
        status_bar = getattr(main_window, 'status_bar', None)
        if status_bar is not None:
            try:
                status_bar.showMessage(f"Error repeated: {cls.__name__}: {exception} (details in the console)", 10000)
            except RuntimeError:
                pass  # already destroyed, which is normal during shutdown
        return
    _reported_exceptions.add(key)

    error_msg = f"{cls.__name__}: {exception}\n\n"
    error_msg += ''.join(traceback.format_tb(traceback_obj))

    # Claim the dialog slot before posting rather than when the dialog opens:
    # control returns to the handler that raised, and whatever it raises in the
    # meantime has to take the console/status-bar path above instead of queuing
    # a second dialog.
    _exception_dialog_open = True
    QTimer.singleShot(0, lambda: _show_exception_dialog(error_msg, main_window))


def _show_exception_dialog(error_msg, main_window):
    """Open the uncaught-exception dialog from the event loop.

    Posted by except_hook instead of being opened on the stack that raised,
    because that stack may be a paint handler. A modal exec_() there pumps the
    event loop from inside paintEvent: the widget repaints ("QWidget::repaint:
    Recursive repaint detected"), the same exception fires again, and exec_()
    returns with Python's error indicator still set, which CPython reports as a
    SystemError raised *inside* sys.excepthook. The original report is lost and
    stderr with it. One event-loop turn later the handler that failed is off
    the stack and a modal dialog is safe again.

    Nothing here may raise either: this runs as a timer callback, so an
    exception would go straight back into except_hook.
    """
    global _exception_dialog_open
    try:
        app = QApplication.instance()
        if app is None:
            _exception_dialog_open = False
            return

        msg_box = QMessageBox()
        msg_box.setWindowTitle("CoralNet-Toolbox Error")
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setText(
            "An unexpected error occurred. The toolbox is still running, but the action that failed "
            "may have been left incomplete.\n\n"
            "Save your project (to a new file if you are unsure of its state), and please create a "
            "ticket with the error below so we can solve this problem:\n"
            "https://github.com/Jordan-Pierce/CoralNet-Toolbox/issues"
        )
        msg_box.setDetailedText(error_msg)

        # Add Save Project option if main_window exists
        save_button = None
        if main_window is not None and hasattr(main_window, 'open_save_project_dialog'):
            save_button = QPushButton("Save Project")
            msg_box.addButton(save_button, QMessageBox.AcceptRole)

        quit_button = msg_box.addButton("Quit", QMessageBox.DestructiveRole)
        continue_button = msg_box.addButton("Continue", QMessageBox.RejectRole)
        msg_box.setDefaultButton(continue_button)

        try:
            msg_box.exec_()
        finally:
            _exception_dialog_open = False

        clicked = msg_box.clickedButton()
        if save_button is not None and clicked is save_button:
            try:
                main_window.open_save_project_dialog()
            except Exception as save_error:
                QMessageBox.warning(None,
                                    "Save Error",
                                    f"Could not save project: {save_error}")
        elif clicked is quit_button:
            app.quit()
    except Exception:
        # A failure in the reporter must not re-enter the reporter.
        _exception_dialog_open = False
        try:
            sys.__excepthook__(*sys.exc_info())
        except Exception:
            pass


