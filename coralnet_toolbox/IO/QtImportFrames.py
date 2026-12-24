import os
import math
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTime, pyqtSignal
from PyQt5.QtWidgets import (QFileDialog, QVBoxLayout, QPushButton, QLabel, QLineEdit,
                             QDialog, QApplication, QMessageBox, QGroupBox, QGridLayout,
                             QHBoxLayout, QFormLayout, QComboBox, QSpinBox, QSlider,
                             QDoubleSpinBox, QTimeEdit, QTabWidget, QWidget)
from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.QtProgressBar import ProgressBar
from coralnet_toolbox.Icons import get_window_icon
from coralnet_toolbox.utilities import STATUS_SUMMARY_MS, plural, show_status

from coralnet_toolbox.Rasters.VideoRaster import VideoRaster
from coralnet_toolbox.Annotations.QtPatchAnnotation import PatchAnnotation
from coralnet_toolbox.Annotations.QtRectangleAnnotation import RectangleAnnotation
from coralnet_toolbox.Annotations.QtPolygonAnnotation import PolygonAnnotation
from coralnet_toolbox.Annotations.QtMultiPolygonAnnotation import MultiPolygonAnnotation
from coralnet_toolbox.Annotations.QtMaskAnnotation import MaskAnnotation


VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.mpg', '.mpeg')

# Characters that cannot appear in a filename on Windows (and '/' anywhere).
INVALID_FILENAME_CHARS = '<>:"/\\|?*'

# Forward gaps up to this many frames are skipped with grab() instead of a
# seek. A seek re-decodes from the previous keyframe, so for gaps shorter than
# a typical GOP, grabbing is both faster and frame-accurate. Mirrors
# VideoRaster._read_bgr_at.
SEEK_GAP_THRESHOLD = 60

# Above this many frames the confirmation prompt warns about time and disk use.
LARGE_SELECTION = 5000


# ----------------------------------------------------------------------------------------------------------------------
# Time helpers
# ----------------------------------------------------------------------------------------------------------------------


def format_timestamp(seconds, with_hours=False):
    """Format seconds as ``MM:SS.mmm`` (or ``H:MM:SS.mmm`` past an hour)."""
    ms_total = int(round(max(0.0, float(seconds)) * 1000))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    if h or with_hours:
        return f"{h}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


def parse_timestamp(text):
    """Parse a timestamp token into seconds, or return None if it is not one.

    Accepts ``1:05``, ``1:05.5``, ``0:01:05.500`` and ``65s`` / ``65.5s``.
    A bare number is NOT a timestamp (it is a frame number).
    """
    token = text.strip().lower()
    if not token:
        return None
    if token.endswith('s'):
        try:
            value = float(token[:-1])
        except ValueError:
            return None
        return value if value >= 0 else None
    if ':' not in token:
        return None
    parts = token.split(':')
    if len(parts) > 3:
        return None
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return None
    if any(v < 0 for v in values):
        return None
    seconds = 0.0
    for v in values:
        seconds = seconds * 60 + v
    return seconds


# ----------------------------------------------------------------------------------------------------------------------
# Frame Extraction Worker
# ----------------------------------------------------------------------------------------------------------------------


def _extract_chunk(video_file, frame_indices, output_dir, frame_prefix, ext,
                   stop_event=None, on_frame=None):
    """
    Worker function for parallel extraction of a sorted chunk of frame indices.
    Opens its own VideoCapture and reads forward, skipping short gaps with
    grab() rather than seeking. Returns list of successfully written paths.

    ``on_frame`` is called once per requested index (written or not) so
    progress always reaches the total; ``stop_event`` ends the chunk early.
    """
    if not frame_indices:
        return []

    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    write_params = _get_write_params(ext)
    extracted = []
    next_pos = 0  # index the next read() returns; a fresh capture starts at 0

    try:
        for frame_idx in frame_indices:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                if frame_idx < 0 or (total_frames > 0 and frame_idx >= total_frames):
                    continue

                gap = None if next_pos is None else frame_idx - next_pos
                if gap is None or gap < 0 or gap > SEEK_GAP_THRESHOLD:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                else:
                    for _ in range(gap):
                        if not cap.grab():
                            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                            break

                ret, frame = cap.read()
                if not ret or frame is None:
                    next_pos = None  # position unknown: seek next time
                    continue
                next_pos = frame_idx + 1

                output_path = os.path.join(output_dir, f"{frame_prefix}_{frame_idx}.{ext}").replace("\\", "/")
                if cv2.imwrite(output_path, frame, write_params):
                    extracted.append(output_path)
            finally:
                if on_frame is not None:
                    on_frame()
    finally:
        cap.release()

    return extracted


def _get_write_params(ext):
    """Return cv2.imwrite params for a given extension."""
    ext_lower = ext.lower()
    if ext_lower in ('jpg', 'jpeg'):
        return [cv2.IMWRITE_JPEG_QUALITY, 95]
    if ext_lower == 'png':
        return [cv2.IMWRITE_PNG_COMPRESSION, 3]  # 9 is max but very slow; 3 is a good balance
    return []


class FrameExtractorThread(QThread):
    """Thread for parallel frame extraction without blocking the UI."""
    progress_updated = pyqtSignal(int)
    extraction_completed = pyqtSignal(list)
    extraction_canceled = pyqtSignal(list)
    extraction_error = pyqtSignal(str)

    # Number of parallel workers. Each opens its own VideoCapture.
    NUM_WORKERS = 4

    def __init__(self, video_file, output_dir, frame_prefix, ext, frame_indices):
        super().__init__()
        self.video_file = video_file
        self.output_dir = output_dir
        self.frame_prefix = frame_prefix
        self.ext = ext
        # Always sort so each chunk is a contiguous sequential run
        self.frame_indices = sorted(set(frame_indices))

        self._stop_event = threading.Event()
        self._count_lock = threading.Lock()
        self._done = 0
        # Emit on a ~0.5% cadence so a long extraction does not flood the UI.
        self._emit_every = max(1, len(self.frame_indices) // 200)

    def request_stop(self):
        """Ask the workers to stop after the frame they are on."""
        self._stop_event.set()

    def _on_frame(self):
        """Called from pool threads after each frame; emits throttled progress."""
        with self._count_lock:
            self._done += 1
            done = self._done
        if done == len(self.frame_indices) or done % self._emit_every == 0:
            self.progress_updated.emit(done)

    def run(self):
        try:
            os.makedirs(self.output_dir, exist_ok=True)

            if not self.frame_indices:
                self.extraction_completed.emit([])
                return

            # Split into N sorted chunks — each worker reads its own sequential segment
            chunks = self._split_chunks(self.frame_indices, self.NUM_WORKERS)
            extracted_paths = []

            with ThreadPoolExecutor(max_workers=self.NUM_WORKERS) as executor:
                futures = [
                    executor.submit(
                        _extract_chunk,
                        self.video_file,
                        chunk,
                        self.output_dir,
                        self.frame_prefix,
                        self.ext,
                        self._stop_event,
                        self._on_frame,
                    )
                    for chunk in chunks if chunk
                ]

                for future in as_completed(futures):
                    try:
                        extracted_paths.extend(future.result())
                    except Exception as e:
                        # Log but continue with other chunks
                        print(f"[FrameExtractor] Chunk error: {e}")

            # Re-sort output paths by frame index for deterministic ordering
            extracted_paths.sort(key=self._frame_idx_from_path)

            if self._stop_event.is_set():
                self.extraction_canceled.emit(extracted_paths)
            else:
                self.extraction_completed.emit(extracted_paths)

        except Exception as e:
            self.extraction_error.emit(str(e))

    @staticmethod
    def _split_chunks(indices, n):
        """Split a sorted list into n roughly equal sorted chunks."""
        size = math.ceil(len(indices) / n) if n > 0 else len(indices)
        return [indices[i:i + size] for i in range(0, len(indices), size)]

    @staticmethod
    def _frame_idx_from_path(path):
        """Extract numeric frame index from output filename for sorting."""
        try:
            stem = os.path.splitext(os.path.basename(path))[0]
            return int(stem.rsplit('_', 1)[-1])
        except (ValueError, IndexError):
            return 0


# ----------------------------------------------------------------------------------------------------------------------
# Main Extract Frames Dialog
# ----------------------------------------------------------------------------------------------------------------------


class ImportFrames(QDialog):
    def __init__(self, main_window, parent=None, video_raster=None):
        super().__init__(parent)
        self.main_window = main_window

        # When launched from a VideoRaster row, the dialog operates in
        # "video-raster mode": the video file is pre-filled and locked, the
        # Keyframes tab and Include-annotations option become available, and
        # extracted frames can inherit the raster's per-frame annotations.
        self.video_raster = video_raster

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Extract Frames from Video")
        self.resize(650, 640)

        self.video_file = ""
        self.output_dir = ""
        self.total_frames = 0
        self.fps = 30.0
        self.frame_width = 0
        self.frame_height = 0

        # Current Frame Range selection, in frames (inclusive).
        self._range_start = 0
        self._range_end = 0

        # Values this dialog filled in itself, so loading another video can
        # replace them without clobbering anything the user typed.
        self._auto_prefix = ""
        self._auto_output_dir = ""

        self.frame_paths = []

        # Captured during import_frames so extraction_completed can rebuild the
        # per-frame output paths for annotation cloning.
        self.frame_prefix = ""
        self.frame_ext = "jpg"
        self.last_frame_indices = []
        self.all_target_paths = []

        # Build UI (controls only)
        main_layout = QVBoxLayout()
        controls_layout = QVBoxLayout()
        controls_layout.addWidget(self.create_info_group())
        controls_layout.addWidget(self.create_import_group())
        controls_layout.addWidget(self.create_output_group())
        controls_layout.addWidget(self.create_sample_group())
        controls_layout.addWidget(self.create_annotations_group())
        controls_layout.addLayout(self.create_buttons_layout())

        main_layout.addLayout(controls_layout)
        self.setLayout(main_layout)

        # Enter commits a spin box or time edit; it must never start an
        # extraction, so no button may act as the dialog's default.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)

        # A video file can be dropped onto the dialog (not when it is locked).
        self.setAcceptDrops(self.video_raster is None)

        # If a VideoRaster was supplied, pre-load it now that the UI exists.
        if self.video_raster is not None:
            self._load_video_raster()

        self.update_output_preview()

    # ------------------------------------------------------------------
    # UI Group Builders
    # ------------------------------------------------------------------

    def create_info_group(self):
        group_box = QGroupBox("Information")
        layout = QVBoxLayout()
        self.video_info_label = QLabel(
            "Choose a video file to extract frames from, or drop one onto this dialog."
        )
        self.video_info_label.setWordWrap(True)
        layout.addWidget(self.video_info_label)
        group_box.setLayout(layout)
        return group_box

    def create_import_group(self):
        group_box = QGroupBox("Import")
        layout = QFormLayout()

        self.video_file_edit = QLineEdit()
        self.video_file_edit.editingFinished.connect(self._on_video_path_edited)
        self.video_file_button = QPushButton("Browse...")
        self.video_file_button.clicked.connect(self.browse_video_file)
        self.video_file_edit.setToolTip("Path to the video file to extract frames from.\n"
                                        "Supported formats: MP4, AVI, MOV, MKV, WMV.\n"
                                        "Type or paste a path and press Enter to load it.")
        self.video_file_button.setToolTip("Browse for a video file.")
        video_layout = QHBoxLayout()
        video_layout.addWidget(self.video_file_edit)
        video_layout.addWidget(self.video_file_button)
        layout.addRow("Video File:", video_layout)

        group_box.setLayout(layout)
        return group_box

    def create_output_group(self):
        group_box = QGroupBox("Output")
        layout = QFormLayout()

        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.textChanged.connect(self.update_output_preview)
        self.output_dir_button = QPushButton("Browse...")
        self.output_dir_button.clicked.connect(self.browse_output_dir)
        self.output_dir_edit.setToolTip("Folder where extracted frames will be saved.\n"
                                        "Frames go into a subfolder named after the video.")
        self.output_dir_button.setToolTip("Browse for an output directory.")
        output_dir_layout = QHBoxLayout()
        output_dir_layout.addWidget(self.output_dir_edit)
        output_dir_layout.addWidget(self.output_dir_button)
        layout.addRow("Output Directory:", output_dir_layout)

        self.frame_prefix_edit = QLineEdit()
        self.frame_prefix_edit.setPlaceholderText("Defaults to the video name")
        self.frame_prefix_edit.setToolTip("Prefix for output filenames.\n"
                                          "Example: 'my_video' gives 'my_video_0.jpg', 'my_video_24.jpg', etc.")
        self.frame_prefix_edit.textChanged.connect(self.update_output_preview)
        layout.addRow("Frame Prefix:", self.frame_prefix_edit)

        self.frame_ext_combo = QComboBox()
        self.frame_ext_combo.addItems(['jpg', 'jpeg', 'png', 'bmp', 'tiff'])
        self.frame_ext_combo.setToolTip("File format for extracted frames.\n"
                                        "JPG: smaller files, lossy compression.\n"
                                        "PNG: larger files, lossless compression.\n"
                                        "TIFF: lossless, largest files.")
        self.frame_ext_combo.currentTextChanged.connect(self.update_output_preview)
        layout.addRow("Frame Format:", self.frame_ext_combo)

        self.output_preview_label = QLabel()
        self.output_preview_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.output_preview_label.setStyleSheet("color: gray;")
        layout.addRow("Saved As:", self.output_preview_label)

        group_box.setLayout(layout)
        return group_box

    def _make_frame_spinbox(self, tooltip):
        spinbox = QSpinBox()
        spinbox.setMinimumWidth(90)
        spinbox.setAlignment(Qt.AlignCenter)
        spinbox.setEnabled(False)
        # Only act on a committed value (Enter, focus out, arrow step), so
        # typing "1500" does not pass through 1 and 15 on the way.
        spinbox.setKeyboardTracking(False)
        spinbox.setToolTip(tooltip)
        return spinbox

    def _make_time_edit(self, tooltip):
        time_edit = QTimeEdit()
        time_edit.setDisplayFormat("mm:ss.zzz")
        time_edit.setTimeRange(QTime(0, 0), QTime(0, 0))
        time_edit.setMinimumWidth(110)
        time_edit.setAlignment(Qt.AlignCenter)
        time_edit.setEnabled(False)
        time_edit.setKeyboardTracking(False)
        time_edit.setToolTip(tooltip)
        return time_edit

    def create_sample_group(self):
        group_box = QGroupBox("Sample Frames")
        layout = QVBoxLayout()

        self.tab_widget = QTabWidget()
        self.current_tab = "range"

        # --- Range Tab ---
        range_tab = QWidget()
        range_layout = QVBoxLayout(range_tab)

        interval_layout = QHBoxLayout()
        interval_layout.addWidget(QLabel("Sample Every:"))
        self.sample_interval_spinbox = QDoubleSpinBox()
        self.sample_interval_spinbox.setDecimals(0)
        self.sample_interval_spinbox.setRange(1, 10_000_000)
        self.sample_interval_spinbox.setValue(24)
        self.sample_interval_spinbox.setMinimumWidth(90)
        self.sample_interval_spinbox.setKeyboardTracking(False)
        self.sample_interval_spinbox.valueChanged.connect(self._on_sample_interval_changed)
        self.sample_interval_spinbox.setToolTip("How far apart the extracted frames are.\n"
                                                "1 frame extracts every frame.")
        self.sample_unit_combo = QComboBox()
        self.sample_unit_combo.addItems(["Frames", "Seconds"])
        self.sample_unit_combo.currentIndexChanged.connect(self.on_sample_unit_changed)
        self.sample_unit_combo.setToolTip("Measure the sampling interval in frames or in seconds.\n"
                                          "Seconds stays accurate for fractional frame rates such as 29.97.")
        self.sample_hint_label = QLabel("")
        self.sample_hint_label.setStyleSheet("color: gray;")
        interval_layout.addWidget(self.sample_interval_spinbox)
        interval_layout.addWidget(self.sample_unit_combo)
        interval_layout.addWidget(self.sample_hint_label)
        interval_layout.addStretch()
        range_layout.addLayout(interval_layout)

        self.range_start_slider = QSlider(Qt.Horizontal)
        self.range_start_slider.setEnabled(False)
        self.range_start_slider.valueChanged.connect(
            lambda v: self._set_range(v, self._range_end, moved='start'))
        self.range_start_slider.setToolTip("Drag to set the first frame to extract.")

        self.range_end_slider = QSlider(Qt.Horizontal)
        self.range_end_slider.setEnabled(False)
        self.range_end_slider.valueChanged.connect(
            lambda v: self._set_range(self._range_start, v, moved='end'))
        self.range_end_slider.setToolTip("Drag to set the last frame to extract.")

        self.range_start_spinbox = self._make_frame_spinbox("First frame to extract (frames start at 0).")
        self.range_start_spinbox.valueChanged.connect(
            lambda v: self._set_range(v, self._range_end, moved='start'))
        self.range_end_spinbox = self._make_frame_spinbox("Last frame to extract (inclusive).")
        self.range_end_spinbox.valueChanged.connect(
            lambda v: self._set_range(self._range_start, v, moved='end'))

        self.range_start_time = self._make_time_edit("Start time (minutes:seconds.milliseconds).\n"
                                                     "Snaps to the nearest frame.")
        self.range_start_time.timeChanged.connect(
            lambda t: self._set_range(self._qtime_to_frame(t), self._range_end, moved='start'))
        self.range_end_time = self._make_time_edit("End time (minutes:seconds.milliseconds), inclusive.\n"
                                                   "Snaps to the nearest frame.")
        self.range_end_time.timeChanged.connect(
            lambda t: self._set_range(self._range_start, self._qtime_to_frame(t), moved='end'))

        grid = QGridLayout()
        frame_header = QLabel("Frame")
        time_header = QLabel("Time")
        for header in (frame_header, time_header):
            header.setAlignment(Qt.AlignCenter)
            header.setStyleSheet("color: gray;")
        grid.addWidget(frame_header, 0, 2)
        grid.addWidget(time_header, 0, 3)
        grid.addWidget(QLabel("Start:"), 1, 0)
        grid.addWidget(self.range_start_slider, 1, 1)
        grid.addWidget(self.range_start_spinbox, 1, 2)
        grid.addWidget(self.range_start_time, 1, 3)
        grid.addWidget(QLabel("End:"), 2, 0)
        grid.addWidget(self.range_end_slider, 2, 1)
        grid.addWidget(self.range_end_spinbox, 2, 2)
        grid.addWidget(self.range_end_time, 2, 3)
        grid.setColumnStretch(1, 1)

        # "Current" buttons copy the video player's frame into the range; only
        # meaningful when launched for a specific VideoRaster.
        self.range_start_current_button = None
        self.range_end_current_button = None
        if self.video_raster is not None:
            self.range_start_current_button = QPushButton("Current")
            self.range_start_current_button.clicked.connect(lambda: self._use_current_frame('start'))
            self.range_end_current_button = QPushButton("Current")
            self.range_end_current_button.clicked.connect(lambda: self._use_current_frame('end'))
            grid.addWidget(self.range_start_current_button, 1, 4)
            grid.addWidget(self.range_end_current_button, 2, 4)
        range_layout.addLayout(grid)

        self.time_range_label = QLabel("No video loaded")
        self.time_range_label.setStyleSheet("color: gray;")
        range_layout.addWidget(self.time_range_label)
        range_layout.addStretch()

        # --- Specific Frames Tab ---
        specific_tab = QWidget()
        specific_layout = QVBoxLayout(specific_tab)

        self.specific_frames_edit = QLineEdit()
        self.specific_frames_edit.setPlaceholderText("e.g. 0, 5-10, 1:05, 0:08-0:30, 42.5s")
        self.specific_frames_edit.setToolTip(
            "Comma separated frame numbers or times.\n"
            "Frame numbers: 0, 15, 120\n"
            "Times: 1:05, 0:01:05.5, or 65.5s (snaps to the nearest frame)\n"
            "Ranges use a hyphen and include every frame between: 5-10, 0:08-0:30"
        )
        self.specific_frames_edit.textChanged.connect(self.update_calculated_frames)
        specific_hint = QLabel("Frame numbers or times (m:ss or 12.5s). Ranges like 5-10 or 0:08-0:30 "
                               "include every frame between.")
        specific_hint.setWordWrap(True)
        specific_hint.setStyleSheet("color: gray;")
        specific_layout.addWidget(self.specific_frames_edit)
        specific_layout.addWidget(specific_hint)
        specific_layout.addStretch()

        self.tab_widget.addTab(range_tab, "Frame Range")
        self.tab_widget.addTab(specific_tab, "Specific Frames")

        # Keyframes / Annotated-Frames tabs only make sense when a VideoRaster was
        # supplied (i.e. launched from the ImageWindow context menu). When launched
        # from the MainWindow menu there is no source raster, so they are omitted
        # entirely rather than shown disabled (Qt's disabled-tab styling is too
        # subtle to read as unavailable). Indices default to -1 so the
        # current_tab dispatch never matches a missing tab.
        self.keyframes_tab_index = -1
        self.annotated_tab_index = -1
        if self.video_raster is not None:
            # --- Keyframes Tab ---
            keyframes_tab = QWidget()
            keyframes_layout = QFormLayout()
            self.keyframes_label = QLabel("No keyframes available.")
            self.keyframes_label.setWordWrap(True)
            keyframes_layout.addRow("Starred Keyframes:", self.keyframes_label)
            keyframes_tab.setLayout(keyframes_layout)
            self.keyframes_tab_index = self.tab_widget.addTab(keyframes_tab, "Keyframes")

            # --- Annotated Frames Tab ---
            annotated_tab = QWidget()
            annotated_layout = QFormLayout()
            self.annotated_label = QLabel("No annotated frames available.")
            self.annotated_label.setWordWrap(True)
            annotated_layout.addRow("Frames with Annotations:", self.annotated_label)
            annotated_tab.setLayout(annotated_layout)
            self.annotated_tab_index = self.tab_widget.addTab(annotated_tab, "Annotated Frames")

        self.tab_widget.currentChanged.connect(self.on_tab_changed)

        layout.addWidget(self.tab_widget)

        self.selection_summary_label = QLabel("Load a video to calculate frames.")
        self.selection_summary_label.setWordWrap(True)
        self.selection_summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.selection_summary_label)

        group_box.setLayout(layout)
        return group_box

    def create_annotations_group(self):
        group_box = QGroupBox("Annotations")
        layout = QFormLayout()

        # Include-annotations option. When True, annotations on the source
        # video frames are re-created on the newly imported still images during
        # "Extract and Import". Only available in video-raster mode (launched from
        # the ImageWindow context menu); without a source raster there is
        # nothing to copy, so the whole group is hidden, as the tabs are.
        self.include_annotations_combo = QComboBox()
        self.include_annotations_combo.addItems(["True", "False"])
        in_video_mode = self.video_raster is not None
        self.include_annotations_combo.setCurrentText("True" if in_video_mode else "False")
        self.include_annotations_combo.setEnabled(in_video_mode)
        self.include_annotations_combo.setToolTip(
            "If True, annotations on the video frames are copied onto the extracted images.\n"
            "Applies to Extract and Import only; Extract alone just writes image files."
        )
        layout.addRow("Include Annotations:", self.include_annotations_combo)

        group_box.setLayout(layout)
        group_box.setVisible(in_video_mode)
        return group_box

    def on_tab_changed(self, index):
        if index == 0:
            self.current_tab = "range"
        elif index == 1:
            self.current_tab = "specific"
        elif index == self.keyframes_tab_index:
            self.current_tab = "keyframes"
        elif index == self.annotated_tab_index:
            self.current_tab = "annotated"
        else:
            self.current_tab = "range"
        self.update_calculated_frames()

    def create_buttons_layout(self):
        buttons_layout = QVBoxLayout()

        action_buttons_layout = QHBoxLayout()

        self.extract_button = QPushButton("Extract")
        self.extract_import_button = mark_primary(QPushButton("Extract and Import"))
        self.cancel_button = QPushButton("Cancel")

        self.extract_button.clicked.connect(lambda: self.import_frames(import_after=False))
        self.extract_button.setToolTip("Extract frames to the output directory.\n"
                                       "Frames will be saved as image files but not imported into the project.")

        self.extract_import_button.clicked.connect(lambda: self.import_frames(import_after=True))
        self.extract_import_button.setToolTip("Extract frames and add them to the current project.")

        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close this dialog without extracting any frames.")

        action_buttons_layout.addStretch()
        action_buttons_layout.addWidget(self.extract_button)
        action_buttons_layout.addWidget(self.extract_import_button)
        action_buttons_layout.addWidget(self.cancel_button)

        buttons_layout.addLayout(action_buttons_layout)

        return buttons_layout

    # ------------------------------------------------------------------
    # Video loading
    # ------------------------------------------------------------------

    def browse_video_file(self):
        start_dir = os.path.dirname(self.video_file) if self.video_file else ""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", start_dir,
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.mpg *.mpeg);;All Files (*)"
        )
        if file_name:
            self._load_video_file(file_name)

    def _on_video_path_edited(self):
        """Load a typed or pasted path once the user commits it."""
        path = self.video_file_edit.text().strip().strip('"').replace("\\", "/")
        if path and path != self.video_file and os.path.isfile(path):
            self._load_video_file(path)

    def dragEnterEvent(self, event):
        if self._dropped_video_path(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        path = self._dropped_video_path(event)
        if path is not None:
            event.acceptProposedAction()
            self._load_video_file(path)

    def _dropped_video_path(self, event):
        if self.video_raster is not None or not event.mimeData().hasUrls():
            return None
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path and path.lower().endswith(VIDEO_EXTENSIONS):
                return path
        return None

    def _load_video_file(self, file_name):
        """Read a video's metadata and reset the dialog around it.

        Returns True when the video loaded.
        """
        file_name = file_name.replace("\\", "/")
        if not os.path.isfile(file_name):
            QMessageBox.warning(self, "Invalid Video File", "Please select a valid video file.")
            return False

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            cap = cv2.VideoCapture(file_name)
            try:
                if not cap.isOpened():
                    QMessageBox.warning(self, "Error Loading Video", "Could not open video file.")
                    return False
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()
        except Exception as e:
            QMessageBox.warning(self, "Error Loading Video", f"Error: {e}")
            return False
        finally:
            QApplication.restoreOverrideCursor()

        if total_frames <= 0:
            QMessageBox.warning(self, "Error Loading Video",
                                "Could not read the number of frames in this video.")
            return False

        self.video_file = file_name
        self.video_file_edit.setText(file_name)
        self.total_frames = total_frames
        self.fps = fps
        self.frame_width, self.frame_height = width, height
        self._fill_defaults_for_video(file_name)
        self._on_video_loaded()
        return True

    def _load_video_raster(self):
        """Pre-fill the dialog from a supplied VideoRaster (video-raster mode).

        The video file field is populated and locked, frame/fps metadata is read
        directly from the raster (no extra cv2 open), and the Keyframes summary
        is filled in.
        """
        raster = self.video_raster
        self.video_file = raster.image_path
        self.video_file_edit.setText(raster.image_path)
        self.video_file_edit.setEnabled(False)
        self.video_file_button.setEnabled(False)

        self.total_frames = int(raster.frame_count)
        self.fps = raster.fps or 30.0
        self.frame_width = int(getattr(raster, 'width', 0) or 0)
        self.frame_height = int(getattr(raster, 'height', 0) or 0)

        self._fill_defaults_for_video(raster.image_path)
        self._update_keyframes_label()
        self._update_annotated_label()
        self._update_current_buttons()
        self._on_video_loaded()

    def _fill_defaults_for_video(self, video_path):
        """Default the prefix and output folder from the video.

        Only replaces values this dialog filled in itself (or empty ones), so a
        prefix or folder the user typed survives loading another video.
        """
        stem = os.path.splitext(os.path.basename(video_path))[0]
        current_prefix = self.frame_prefix_edit.text().strip()
        if not current_prefix or current_prefix == self._auto_prefix:
            self.frame_prefix_edit.setText(stem)
            self._auto_prefix = stem

        video_dir = os.path.dirname(video_path).replace("\\", "/")
        current_dir = self.output_dir_edit.text().strip()
        if video_dir and (not current_dir or current_dir == self._auto_output_dir):
            self.output_dir_edit.setText(video_dir)
            self._auto_output_dir = video_dir

    def _on_video_loaded(self):
        """Refresh every control that depends on the loaded video."""
        self._update_video_info()
        self.update_range_slider()
        # Re-express a seconds interval against the new frame rate.
        self._update_sample_hint()
        self.update_calculated_frames()
        self.update_output_preview()

    def _update_video_info(self):
        name = os.path.basename(self.video_file)
        parts = []
        if self.frame_width and self.frame_height:
            parts.append(f"{self.frame_width} x {self.frame_height}")
        parts.append(f"{self.fps:.2f} fps")
        parts.append(f"{self._format_duration()} ({self.total_frames:,} frames)")
        self.video_info_label.setText(f"{name}\n" + ", ".join(parts))

    # ------------------------------------------------------------------
    # Annotated / keyframe summaries (video-raster mode)
    # ------------------------------------------------------------------

    def _frame_idx_from_key(self, key):
        """Extract the integer frame index from a ``...::frame_N`` virtual path."""
        try:
            return int(key.split('::frame_', 1)[1])
        except (ValueError, IndexError):
            return None

    def _get_annotated_frame_indices(self):
        """Return a sorted list of frame indices that have annotations on the video.

        Covers vector annotations (keyed under ``<video_path>::frame_<idx>`` in
        image_annotations_dict) and per-frame semantic masks. Masks are owned by
        the VideoRaster (``get_frame_mask_indices``); the annotation window's
        batch_results_cache is only a display cache and is empty for frames of
        a reopened project that have not been shown yet, so it is consulted as
        a fallback only.
        """
        if self.video_raster is None:
            return []

        annotation_window = self.main_window.annotation_window
        prefix = self.video_raster.image_path + '::frame_'
        indices = set()

        # Vector annotations
        for key, annotations in annotation_window.image_annotations_dict.items():
            if key.startswith(prefix) and annotations:
                idx = self._frame_idx_from_key(key)
                if idx is not None:
                    indices.add(idx)

        # Per-frame masks owned by the raster (authoritative)
        try:
            indices |= set(self.video_raster.get_frame_mask_indices())
        except AttributeError:
            pass

        # Display-cache entries not yet mirrored into the raster's store
        cache = getattr(annotation_window, 'batch_results_cache', None) or {}
        for key, cached in cache.items():
            if not (isinstance(key, str) and key.startswith(prefix) and cached):
                continue
            mask_arr = cached.get('mask_arr') if isinstance(cached, dict) else None
            if mask_arr is not None and np.any(mask_arr):
                idx = self._frame_idx_from_key(key)
                if idx is not None:
                    indices.add(idx)

        return sorted(indices)

    def _get_frame_mask_arr(self, idx, src_path, cache):
        """Return the class-id array for a video frame's mask, or None."""
        mask_arr = None
        try:
            mask_arr = self.video_raster.get_frame_mask(idx)
        except AttributeError:
            pass
        if mask_arr is None:
            cached = cache.get(src_path)
            mask_arr = cached.get('mask_arr') if isinstance(cached, dict) else None
        if mask_arr is not None and np.any(mask_arr):
            return mask_arr
        return None

    def _preview_indices(self, indices, limit=12):
        """Comma separated preview of indices, abbreviated past ``limit``."""
        n = len(indices)
        if n <= limit:
            return ", ".join(str(i) for i in indices)
        half = limit // 2
        first = ", ".join(str(i) for i in indices[:half])
        last = ", ".join(str(i) for i in indices[-half:])
        return f"{first} ... ({n - limit:,} more) ... {last}"

    def _update_annotated_label(self):
        """Refresh the Annotated Frames tab summary."""
        if self.video_raster is None:
            return
        annotated = self._get_annotated_frame_indices()
        if not annotated:
            self.annotated_label.setText("No annotated frames for this video.")
            return
        self.annotated_label.setText(f"{len(annotated):,} annotated frames: {self._preview_indices(annotated)}")

    def _update_keyframes_label(self):
        """Refresh the Keyframes tab summary from the raster's starred frames."""
        if self.video_raster is None:
            return
        keyframes = sorted(self.video_raster.get_keyframes())
        if not keyframes:
            self.keyframes_label.setText("No keyframes starred for this video.")
            return
        self.keyframes_label.setText(f"{len(keyframes):,} keyframes: {self._preview_indices(keyframes)}")

    def _current_player_frame(self):
        """Frame shown in the video player, when it is showing this video."""
        if self.video_raster is None:
            return None
        annotation_window = self.main_window.annotation_window
        if getattr(annotation_window, '_active_video_raster', None) is not self.video_raster:
            return None
        return int(getattr(annotation_window, '_current_frame_idx', 0))

    def _update_current_buttons(self):
        if self.range_start_current_button is None:
            return
        current = self._current_player_frame()
        for button, which in ((self.range_start_current_button, "start"),
                              (self.range_end_current_button, "end")):
            button.setEnabled(current is not None)
            if current is None:
                button.setToolTip("Open this video in the annotation window to use its current frame.")
            else:
                button.setToolTip(
                    f"Set the {which} to the frame shown in the video player (frame {current},\n"
                    f"{self._format_frame_time(current)}).")

    def _use_current_frame(self, which):
        current = self._current_player_frame()
        if current is None:
            return
        if which == 'start':
            self._set_range(current, self._range_end, moved='start')
        else:
            self._set_range(self._range_start, current, moved='end')

    def browse_output_dir(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Output Directory",
                                                     self.output_dir_edit.text().strip())
        if directory:
            self.output_dir_edit.setText(directory)

    # ------------------------------------------------------------------
    # Frame / time conversion
    # ------------------------------------------------------------------

    def _video_duration(self):
        return self.total_frames / self.fps if self.fps else 0.0

    def _show_hours(self):
        return self._video_duration() >= 3600

    def _frame_time(self, idx):
        return idx / self.fps if self.fps else 0.0

    def _format_frame_time(self, idx):
        return format_timestamp(self._frame_time(idx), with_hours=self._show_hours())

    def _format_duration(self):
        return format_timestamp(self._video_duration(), with_hours=self._show_hours())

    def _seconds_to_frame(self, seconds):
        """Nearest frame to a time, clamped to the video."""
        idx = int(round(seconds * self.fps))
        return max(0, min(idx, max(0, self.total_frames - 1)))

    def _frame_to_qtime(self, idx):
        ms = int(round(self._frame_time(idx) * 1000))
        return QTime.fromMSecsSinceStartOfDay(min(ms, 86_399_999))

    def _qtime_to_frame(self, qtime):
        return self._seconds_to_frame(qtime.msecsSinceStartOfDay() / 1000.0)

    # ------------------------------------------------------------------
    # Range / Frame Selection
    # ------------------------------------------------------------------

    def update_range_slider(self):
        """Reset the Frame Range controls to span the loaded video."""
        if not self.total_frames:
            return

        max_frame = self.total_frames - 1
        time_format = "H:mm:ss.zzz" if self._show_hours() else "mm:ss.zzz"

        widgets = (self.range_start_slider, self.range_end_slider,
                   self.range_start_spinbox, self.range_end_spinbox,
                   self.range_start_time, self.range_end_time)
        for widget in widgets:
            widget.blockSignals(True)
        try:
            for slider in (self.range_start_slider, self.range_end_slider):
                slider.setRange(0, max_frame)
                slider.setPageStep(max(1, int(round(self.fps))))  # page = about 1 s
                slider.setEnabled(True)
            for spinbox in (self.range_start_spinbox, self.range_end_spinbox):
                spinbox.setRange(0, max_frame)
                spinbox.setEnabled(True)
            for time_edit in (self.range_start_time, self.range_end_time):
                time_edit.setDisplayFormat(time_format)
                time_edit.setTimeRange(QTime(0, 0), self._frame_to_qtime(max_frame))
                time_edit.setEnabled(True)
        finally:
            for widget in widgets:
                widget.blockSignals(False)

        self._set_range(0, max_frame, moved='start')

    def _set_range(self, start, end, moved='start'):
        """Single entry point for Frame Range edits from any control.

        Clamps to the video, keeps start <= end by moving the side the user did
        not touch, then pushes the result to every slider, spin box and time
        edit (time edits snap to the chosen frame's exact time).
        """
        max_frame = max(0, self.total_frames - 1)
        start = max(0, min(int(start), max_frame))
        end = max(0, min(int(end), max_frame))
        if end < start:
            if moved == 'end':
                start = end
            else:
                end = start
        self._range_start, self._range_end = start, end

        pairs = ((self.range_start_slider, start), (self.range_end_slider, end),
                 (self.range_start_spinbox, start), (self.range_end_spinbox, end))
        times = ((self.range_start_time, start), (self.range_end_time, end))
        widgets = [w for w, _ in pairs] + [w for w, _ in times]
        for widget in widgets:
            widget.blockSignals(True)
        try:
            for widget, value in pairs:
                widget.setValue(value)
            for time_edit, value in times:
                time_edit.setTime(self._frame_to_qtime(value))
        finally:
            for widget in widgets:
                widget.blockSignals(False)

        self._update_range_label()
        self.update_calculated_frames()

    def _update_range_label(self):
        if not self.total_frames:
            self.time_range_label.setText("No video loaded")
            return
        start, end = self._range_start, self._range_end
        count = end - start + 1
        span = count / self.fps if self.fps else 0.0
        self.time_range_label.setText(
            f"Range: {self._format_frame_time(start)} to {self._format_frame_time(end)} "
            f"({span:.3f} s, {count:,} frame{'s' if count != 1 else ''}) of {self._format_duration()}"
        )

    def _sample_in_seconds(self):
        return self.sample_unit_combo.currentText() == "Seconds"

    def on_sample_unit_changed(self, _index=None):
        """Convert the interval to the newly chosen unit."""
        spinbox = self.sample_interval_spinbox
        value = spinbox.value()
        fps = self.fps or 30.0
        spinbox.blockSignals(True)
        try:
            if self._sample_in_seconds():
                # value was in frames
                spinbox.setDecimals(3)
                spinbox.setRange(0.001, 1_000_000)
                spinbox.setSingleStep(0.5)
                spinbox.setValue(value / fps)
            else:
                # value was in seconds
                spinbox.setDecimals(0)
                spinbox.setRange(1, 10_000_000)
                spinbox.setSingleStep(1)
                spinbox.setValue(max(1, round(value * fps)))
        finally:
            spinbox.blockSignals(False)
        self._on_sample_interval_changed()

    def _on_sample_interval_changed(self, _value=None):
        self._update_sample_hint()
        self.update_calculated_frames()

    def _update_sample_hint(self):
        if not self.total_frames or not self.fps:
            self.sample_hint_label.setText("")
            return
        value = self.sample_interval_spinbox.value()
        if self._sample_in_seconds():
            frames = value * self.fps
            if frames <= 1:
                self.sample_hint_label.setText("(every frame)")
            else:
                self.sample_hint_label.setText(f"(about {frames:,.1f} frames)")
        else:
            self.sample_hint_label.setText(f"({value / self.fps:.3f} s)")

    def _token_to_frame(self, token):
        """Frame index for a frame-number or timestamp token, or None if unreadable.

        Not clamped: callers report out-of-range values.
        """
        token = token.strip()
        if not token:
            return None
        seconds = parse_timestamp(token)
        if seconds is not None:
            return int(round(seconds * self.fps))
        try:
            return int(token)
        except ValueError:
            return None

    def _parse_specific_frames(self, text):
        """Parse the Specific Frames text.

        Returns (indices, unreadable_tokens, out_of_range). Ranges are clamped
        to the video before expansion so a typo like 0-99999999 cannot build a
        huge list.
        """
        indices = []
        unreadable = []
        out_of_range = False
        max_frame = self.total_frames - 1

        for raw in text.replace(';', ',').split(','):
            part = raw.strip()
            if not part:
                continue
            if '-' in part:
                lo_text, hi_text = part.split('-', 1)
                lo, hi = self._token_to_frame(lo_text), self._token_to_frame(hi_text)
                if lo is None or hi is None:
                    unreadable.append(part)
                    continue
                if hi < lo:
                    lo, hi = hi, lo
                if lo < 0 or hi > max_frame:
                    out_of_range = True
                lo, hi = max(lo, 0), min(hi, max_frame)
                if lo <= hi:
                    indices.extend(range(lo, hi + 1))
            else:
                idx = self._token_to_frame(part)
                if idx is None:
                    unreadable.append(part)
                elif 0 <= idx <= max_frame:
                    indices.append(idx)
                else:
                    out_of_range = True

        return indices, unreadable, out_of_range

    def _compute_selection(self):
        """Return (sorted unique in-range frame indices, note for the user)."""
        if not self.total_frames:
            return [], ""

        if self.current_tab == "range":
            start, end = self._range_start, self._range_end
            if self._sample_in_seconds():
                step = max(self.sample_interval_spinbox.value() * self.fps, 1.0)
            else:
                step = max(1.0, float(round(self.sample_interval_spinbox.value())))
            # Offsets accumulate as floats and round per sample, so a seconds
            # interval at 29.97 fps does not drift the way an integer step would.
            offsets = np.arange(0.0, (end - start) + 1e-6, step)
            idx = np.unique(start + np.round(offsets).astype(np.int64))
            return idx[idx <= end].tolist(), ""

        notes = []
        if self.current_tab == "keyframes":
            indices = list(self.video_raster.get_keyframes()) if self.video_raster is not None else []
        elif self.current_tab == "annotated":
            indices = self._get_annotated_frame_indices()
        else:  # specific
            indices, unreadable, out_of_range = self._parse_specific_frames(
                self.specific_frames_edit.text())
            if unreadable:
                notes.append("Could not read: " + ", ".join(unreadable[:5]) +
                             (" ..." if len(unreadable) > 5 else ""))
            if out_of_range:
                notes.append(f"Values past the last frame ({self.total_frames - 1}, "
                             f"{self._format_frame_time(self.total_frames - 1)}) were left out.")

        selected = sorted({idx for idx in indices if 0 <= idx < self.total_frames})
        return selected, "\n".join(notes)

    def _parse_frame_indices(self):
        """
        Derive the list of frame indices from the current UI state.
        Returns a sorted, deduplicated, in-range list.
        """
        return self._compute_selection()[0]

    def update_calculated_frames(self):
        if not self.total_frames:
            self.selection_summary_label.setText("Load a video to calculate frames.")
            return

        try:
            indices, note = self._compute_selection()
        except Exception as e:
            self.selection_summary_label.setText(f"Error: {e}")
            return

        n = len(indices)
        if n == 0:
            text = "No frames selected."
        else:
            first, last = indices[0], indices[-1]
            if n == 1:
                text = f"1 frame at {self._format_frame_time(first)}: frame {first}"
            else:
                text = (f"{n:,} frames from {self._format_frame_time(first)} to "
                        f"{self._format_frame_time(last)}\nFrames: {self._preview_indices(indices, 10)}")
        if note:
            text += f"\n{note}"
        self.selection_summary_label.setText(text)

    # ------------------------------------------------------------------
    # Output paths
    # ------------------------------------------------------------------

    def _resolved_output_dir(self, base_dir, video_file):
        """Frames go into ``<base_dir>/<video stem>``, with forward slashes.

        Raster keys are forward-slash paths throughout the app; an
        os.path.join backslash here would register a second key for the file.
        """
        video_stem = os.path.splitext(os.path.basename(video_file))[0]
        return os.path.join(base_dir, video_stem).replace("\\", "/")

    def _frame_output_path(self, idx):
        return os.path.join(self.output_dir, f"{self.frame_prefix}_{idx}.{self.frame_ext}").replace("\\", "/")

    def update_output_preview(self, *_):
        video = self.video_file_edit.text().strip() if hasattr(self, 'video_file_edit') else ""
        base_dir = self.output_dir_edit.text().strip()
        if not video or not base_dir:
            self.output_preview_label.setText("Choose a video and an output directory.")
            self.output_preview_label.setToolTip("")
            return
        stem = os.path.splitext(os.path.basename(video))[0]
        prefix = self.frame_prefix_edit.text().strip() or stem
        ext = self.frame_ext_combo.currentText().strip().lstrip('.')
        full = f"{self._resolved_output_dir(base_dir, video)}/{prefix}_<frame>.{ext}"
        metrics = self.output_preview_label.fontMetrics()
        self.output_preview_label.setText(metrics.elidedText(full, Qt.ElideMiddle, 400))
        self.output_preview_label.setToolTip(full)

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def import_frames(self, import_after=False):
        """Validate inputs, confirm, then kick off background extraction."""

        # --- Validate inputs BEFORE touching the filesystem ---
        video_file = self.video_file_edit.text().strip().strip('"').replace("\\", "/")
        if not video_file or not os.path.isfile(video_file):
            QMessageBox.warning(self, "Invalid Input", "Please select a valid video file.")
            return

        # A typed path that was never committed has not been read yet.
        if self.video_raster is None and (video_file != self.video_file or not self.total_frames):
            if not self._load_video_file(video_file):
                return

        output_dir = self.output_dir_edit.text().strip().replace("\\", "/")
        if not output_dir:
            QMessageBox.warning(self, "Invalid Input", "Please select an output directory.")
            return

        frame_prefix = self.frame_prefix_edit.text().strip()
        if not frame_prefix:
            frame_prefix = os.path.splitext(os.path.basename(video_file))[0]
            self.frame_prefix_edit.setText(frame_prefix)
        if any(ch in frame_prefix for ch in INVALID_FILENAME_CHARS):
            QMessageBox.warning(self, "Invalid Input",
                                f"The frame prefix cannot contain any of: {INVALID_FILENAME_CHARS}")
            return

        frame_ext = self.frame_ext_combo.currentText().strip().lstrip('.')
        frame_indices = self._parse_frame_indices()

        if not frame_indices:
            QMessageBox.warning(self, "No Frames", "No valid frames selected for extraction.")
            return

        # Build output subdirectory (after validation)
        output_dir = self._resolved_output_dir(output_dir, video_file)

        # Capture extraction parameters so extraction_completed can rebuild the
        # per-frame output paths (needed for annotation cloning).
        self.output_dir = output_dir
        self.frame_prefix = frame_prefix
        self.frame_ext = frame_ext
        self.last_frame_indices = frame_indices

        # Skip frames whose output file already exists on disk — re-extracting
        # them is wasted work. They are still imported/cloned below (those steps
        # are idempotent and keyed on the full target path set).
        all_target_paths = [self._frame_output_path(idx) for idx in frame_indices]
        self.all_target_paths = all_target_paths
        indices_to_extract = [
            idx for idx, path in zip(frame_indices, all_target_paths)
            if not os.path.exists(path)
        ]
        skipped_existing = len(frame_indices) - len(indices_to_extract)

        # Confirm
        span = (f"{self._format_frame_time(frame_indices[0])} to "
                f"{self._format_frame_time(frame_indices[-1])}")
        if indices_to_extract:
            confirm_msg = f"Extract {len(indices_to_extract):,} frames ({span}) from the video?\n\n"
            if skipped_existing:
                confirm_msg += f"{skipped_existing:,} already exist on disk and will be reused.\n\n"
        else:
            confirm_msg = (f"All {len(frame_indices):,} frames ({span}) already exist on disk "
                           f"and will be reused. Continue?\n\n")
        confirm_msg += f"Save to: {output_dir}\nFiles will be named: {frame_prefix}_<frame>.{frame_ext}"
        if len(indices_to_extract) > LARGE_SELECTION:
            confirm_msg += ("\n\nThis is a large selection; it may take a while and use a lot of "
                            "disk space. Consider a larger sampling interval.")
        reply = QMessageBox.question(
            self, "Confirm Extraction",
            confirm_msg,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        # All frames already exist — skip extraction entirely and go straight to
        # import / annotation cloning. Pass an empty "newly extracted" list so the
        # summary reflects that everything was reused from disk.
        if not indices_to_extract:
            self.extraction_completed([], import_after)
            return

        show_status(self.main_window,
                    f"Extracting {plural(len(indices_to_extract), 'frame')} from {os.path.basename(video_file)}...")

        # Show progress and start worker thread
        self.progress = ProgressBar(self.main_window.annotation_window, "Extracting Frames")
        self.progress.show()
        self.progress.start_progress(len(indices_to_extract))

        QApplication.setOverrideCursor(Qt.WaitCursor)

        self.extractor_thread = FrameExtractorThread(
            video_file, output_dir, frame_prefix, frame_ext, indices_to_extract
        )
        self.extractor_thread.progress_updated.connect(self.progress.set_value)
        self.extractor_thread.extraction_completed.connect(
            lambda paths: self.extraction_completed(paths, import_after)
        )
        self.extractor_thread.extraction_canceled.connect(self.on_extraction_canceled)
        self.extractor_thread.extraction_error.connect(self.on_extraction_error)

        # The worker checks a stop flag between frames, so Cancel is safe.
        self.progress.cancel_button.setEnabled(True)
        self.progress.cancel_button.clicked.connect(self.extractor_thread.request_stop)

        self.extractor_thread.start()

    def extraction_completed(self, newly_extracted_paths, import_after):
        self._close_progress()
        QApplication.restoreOverrideCursor()

        # Import the full target set (newly extracted + pre-existing on disk);
        # _process_image_files is idempotent and skips paths already imported.
        # Only paths that exist on disk: a frame the decoder could not read
        # was never written.
        import_paths = [p for p in (self.all_target_paths or newly_extracted_paths) if os.path.exists(p)]
        self.frame_paths = import_paths

        cloned_count = 0
        if import_after and import_paths:
            self.accept()
            self.main_window.import_images._process_image_files(import_paths)

            # In video-raster mode, optionally re-create the source video-frame
            # annotations on the newly imported still images.
            if (self.video_raster is not None and
                    self.include_annotations_combo.currentText() == "True"):
                show_status(self.main_window,
                            f"Cloning annotations onto {plural(len(self.last_frame_indices), 'frame')}...")
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    cloned_count = self._clone_annotations_to_frames(self.last_frame_indices)
                finally:
                    QApplication.restoreOverrideCursor()

        # Single summary dialog covering both extraction and annotation cloning.
        reused = max(0, len(import_paths) - len(newly_extracted_paths))
        failed = max(0, len(self.all_target_paths) - len(import_paths))
        message = f"Extracted {len(newly_extracted_paths):,} frames"
        if reused > 0:
            message += f" ({reused:,} reused from disk)"
        message += "."
        if failed:
            message += f"\n{failed:,} frames could not be read from the video."
        if cloned_count:
            message += f"\nRe-created {cloned_count:,} annotation(s) on the imported frames."
        message += f"\nSaved to: {self.output_dir}"
        show_status(self.main_window, " ".join(message.splitlines()), STATUS_SUMMARY_MS)
        QMessageBox.information(self, "Extraction Complete", message)

    def on_extraction_canceled(self, extracted_paths):
        # ProgressBar.cancel() already restored the override cursor pushed in
        # import_frames; restoring again here would pop someone else's.
        self._close_progress()
        message = (f"Extraction canceled. {len(extracted_paths):,} frames were saved to "
                   f"{self.output_dir} before stopping; nothing was imported.")
        show_status(self.main_window, message, STATUS_SUMMARY_MS)
        QMessageBox.information(self, "Extraction Canceled", message)

    def _clone_annotations_to_frames(self, frame_indices):
        """Re-create source video-frame annotations on the imported still frames.

        Handles both vector annotations (keyed as ``video.mp4::frame_N`` in
        image_annotations_dict) and per-frame semantic masks (owned by the
        VideoRaster, with the display cache as a fallback). Each is cloned onto
        the corresponding extracted image (``<output_dir>/<prefix>_<idx>.<ext>``).
        """
        annotation_window = self.main_window.annotation_window
        label_window = self.main_window.label_window
        raster_manager = self.main_window.image_window.raster_manager
        video_path = self.video_raster.image_path
        cache = getattr(annotation_window, 'batch_results_cache', None) or {}

        type_map = {
            'PatchAnnotation': PatchAnnotation,
            'RectangleAnnotation': RectangleAnnotation,
            'PolygonAnnotation': PolygonAnnotation,
            'MultiPolygonAnnotation': MultiPolygonAnnotation,
        }

        # Per-image progress feedback.
        progress = ProgressBar(self.main_window.annotation_window, "Cloning Annotations")
        progress.show()
        progress.start_progress(len(frame_indices))

        cloned_count = 0
        try:
            for idx in frame_indices:
                src_path = VideoRaster.make_frame_path(video_path, idx)
                target_path = self._frame_output_path(idx)

                # Skip if the target image was not actually imported.
                if not raster_manager.has_image_path(target_path):
                    progress.update_progress()
                    continue

                # --- Vector annotations ---
                for annotation in annotation_window.image_annotations_dict.get(src_path, []):
                    try:
                        # Dispatch on the live object's class: to_dict() does not emit
                        # a 'type' field, so the class name is the reliable key.
                        cls = type_map.get(type(annotation).__name__)
                        if cls is None:
                            continue
                        data = annotation.to_dict()
                        data['image_path'] = target_path
                        data['id'] = str(uuid.uuid4())  # fresh id; do not collide with source
                        new_annotation = cls.from_dict(data, label_window)
                        annotation_window.add_annotation(new_annotation, record_action=False)
                        cloned_count += 1
                    except Exception as e:
                        print(f"[ExtractFrames] Failed to clone annotation on frame {idx}: {e}")

                # --- Per-frame semantic mask ---
                # Masks are NOT registered via add_annotation (that would put them
                # in image_annotations_dict and make them selectable like vector
                # annotations, which crashes create_cropped_image). Instead attach
                # to the raster the same way project-load does, then refresh counts.
                mask_arr = self._get_frame_mask_arr(idx, src_path, cache)
                if mask_arr is not None:
                    try:
                        new_mask = self._build_mask_annotation(mask_arr, target_path, label_window)
                        if new_mask is not None:
                            target_raster = raster_manager.get_raster(target_path)
                            if target_raster is not None:
                                target_raster.mask_annotation = new_mask
                            annotation_window.annotation_manager.register_mask_annotation(new_mask)
                            self.main_window.image_window.update_image_annotations(
                                target_path, update_counts=False
                            )
                            cloned_count += 1
                    except Exception as e:
                        print(f"[ExtractFrames] Failed to clone mask on frame {idx}: {e}")

                progress.update_progress()
        finally:
            progress.finish_progress()
            progress.stop_progress()
            progress.close()

        return cloned_count

    def _build_mask_annotation(self, mask_arr, target_path, label_window):
        """Build a MaskAnnotation for ``target_path`` from a cached class-id array.

        The cached video-frame mask stores raw class ids but not the class->label
        mapping. That mapping is canonical on the source video raster's live
        MaskAnnotation (shared across all frames), so it is copied here to
        translate class ids back to project labels.
        """
        all_labels = list(label_window.labels)
        if not all_labels:
            return None

        new_mask = MaskAnnotation(
            image_path=target_path,
            mask_data=np.ascontiguousarray(mask_arr.astype(np.uint8)),
            initial_labels=all_labels,
        )

        # Copy the canonical class-id -> label map from the source raster's mask.
        src_mask = getattr(self.video_raster, 'mask_annotation', None)
        if src_mask is not None and getattr(src_mask, 'class_id_to_label_map', None):
            new_mask.class_id_to_label_map.clear()
            new_mask.label_id_to_class_id_map.clear()
            max_id = 0
            for class_id, label in src_mask.class_id_to_label_map.items():
                new_mask.class_id_to_label_map[class_id] = label
                new_mask.label_id_to_class_id_map[label.id] = class_id
                max_id = max(max_id, class_id)
            new_mask.next_class_id = max_id + 1
            new_mask.visible_label_ids = set(new_mask.label_id_to_class_id_map.keys())
            new_mask.invalidate_color_map()

        return new_mask

    def on_extraction_error(self, error_msg):
        self._close_progress()
        QApplication.restoreOverrideCursor()
        show_status(self.main_window, f"Frame extraction failed: {error_msg}", STATUS_SUMMARY_MS)
        QMessageBox.critical(
            self, "Extraction Error",
            f"An error occurred during frame extraction:\n{error_msg}"
        )

    def _close_progress(self):
        if hasattr(self, 'progress') and self.progress:
            self.progress.finish_progress()
            self.progress.stop_progress()
            self.progress.close()
            self.progress = None

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def showEvent(self, event):
        """Refresh state that may have changed since the dialog was built."""
        super().showEvent(event)
        if self.video_raster is not None:
            self._update_current_buttons()
            self._update_keyframes_label()
            self._update_annotated_label()

    def closeEvent(self, event):
        """Ensure background threads are stopped before the dialog closes."""
        if hasattr(self, 'extractor_thread') and self.extractor_thread and self.extractor_thread.isRunning():
            self.extractor_thread.request_stop()
            self.extractor_thread.wait(5000)
        super().closeEvent(event)
