import os
import shutil

from yolo_tiler import YoloTiler, TileConfig, TileProgress

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QApplication, QMessageBox, QVBoxLayout, QLabel, QDialog,
                             QDialogButtonBox, QGroupBox, QFormLayout, QLineEdit,
                             QDoubleSpinBox, QComboBox, QPushButton, QFileDialog, QSpinBox,
                             QHBoxLayout)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.Common.QtTileSizeInput import TileSizeInput
from coralnet_toolbox.Common.QtOverlapInput import OverlapInput
from coralnet_toolbox.Common.QtMarginInput import MarginInput

from coralnet_toolbox.MachineLearning.TrainModel.QtBase import (
    get_task_for_annotation_type,
    open_train_model_dialog_later,
    prompt_train_model,
)

from coralnet_toolbox.QtProgressBar import ProgressBar

from coralnet_toolbox.Icons import get_icon, get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class TilingCanceled(Exception):
    """Raised out of the progress callback when the user cancels the run.

    Its own type so the cancel is not reported back as a tiling failure.
    """


class Base(QDialog):
    """
    Base class for tiling object detection, and instance segmentation datasets using yolo-tiling.

    :param main_window: MainWindow object
    :param parent: Parent widget
    """
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window

        # Dataset directory to hand off to the Train Model dialog, set on user request
        self.pending_train_dataset = None

        # True while the destination dataset name is still the suggestion this
        # dialog filled in; a name the user typed is never overwritten.
        self._dst_name_is_auto = True

        self.setWindowIcon(get_window_icon("tile.svg"))
        self.setWindowTitle("Tile Dataset")
        self.resize(600, 550)

        # Main vertical layout
        main_layout = QVBoxLayout(self)

        # Create group boxes
        self.info_group = QGroupBox()
        self.input_dataset_group = QGroupBox()
        self.output_dataset_group = QGroupBox()
        self.tile_config_group = QGroupBox()
        self.dataset_config_group = QGroupBox()

        # Setup layouts
        self.setup_info_layout()
        self.setup_input_dataset_layout()
        self.setup_output_dataset_layout()
        self.setup_tile_config_layout()
        self.setup_dataset_config_layout()

        # Add info group at the top
        main_layout.addWidget(self.info_group)

        # Add input and output dataset groups below info
        main_layout.addWidget(self.input_dataset_group)
        main_layout.addWidget(self.output_dataset_group)

        # Create bottom row with tile config and dataset config side by side
        bottom_row_layout = QHBoxLayout()
        bottom_row_layout.addWidget(self.tile_config_group)
        bottom_row_layout.addWidget(self.dataset_config_group)
        main_layout.addLayout(bottom_row_layout)

        # Add buttons
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        mark_primary(button_box.button(QDialogButtonBox.Ok))
        button_box.accepted.connect(self.apply)
        button_box.rejected.connect(self.reject)
        main_layout.addWidget(button_box)

    def setup_info_layout(self):
        """Set up the info layout."""
        self.info_group.setTitle("Information")
        layout = QVBoxLayout()

        info_label = QLabel("Tile an existing YOLO dataset into smaller overlapping or non-overlapping images.\nUseful for handling large images or splitting datasets.")
        info_label.setOpenExternalLinks(True)
        info_label.setWordWrap(True)
        info_label.setToolTip("Dataset tiling splits large images into smaller tiles with annotations.\nHelpful for training on high-resolution images or creating augmented datasets.")
        layout.addWidget(info_label)

        self.info_group.setLayout(layout)

    def setup_tile_config_layout(self):
        """Set up tile config layout."""
        self.tile_config_group.setTitle("Tile Configuration Parameters")
        layout = QFormLayout()

        self.tile_size_input = TileSizeInput()
        layout.addRow(self.tile_size_input)

        self.overlap_input = OverlapInput()
        layout.addRow(self.overlap_input)

        self.margins_input = MarginInput()
        layout.addRow(self.margins_input)

        self.tile_config_group.setLayout(layout)

    def setup_input_dataset_layout(self):
        """Set up input dataset layout (source directory)."""
        self.input_dataset_group.setTitle("Input Dataset Parameters")
        layout = QFormLayout()

        # Source Directory
        self.src_edit = QLineEdit()
        self.src_button = QPushButton("Browse...")
        self.src_button.clicked.connect(self.browse_src_dir)
        self.src_edit.editingFinished.connect(self._autofill_dst_name)
        self.src_edit.setToolTip("Path to the YOLO dataset to tile.\nMust contain a 'train' subdirectory with images and labels.")
        self.src_button.setToolTip("Browse for a source dataset directory.")
        src_layout = QHBoxLayout()
        src_layout.addWidget(self.src_edit)
        src_layout.addWidget(self.src_button)
        layout.addRow("Source Directory:", src_layout)

        self.input_dataset_group.setLayout(layout)

    def setup_output_dataset_layout(self):
        """Set up output dataset layout (destination directory and name)."""
        self.output_dataset_group.setTitle("Output Dataset Parameters")
        layout = QFormLayout()

        # Destination Directory
        self.dst_edit = QLineEdit()
        self.dst_button = QPushButton("Browse...")
        self.dst_button.clicked.connect(self.browse_dst_dir)
        self.dst_edit.editingFinished.connect(self._autofill_dst_name)
        self.dst_edit.setToolTip("Directory where the tiled dataset will be saved.\nA new subdirectory will be created with the dataset name.")
        self.dst_button.setToolTip("Browse for a destination directory.")
        dst_layout = QHBoxLayout()
        dst_layout.addWidget(self.dst_edit)
        dst_layout.addWidget(self.dst_button)
        layout.addRow("Destination Directory:", dst_layout)

        # Name of Destination Dataset
        self.dst_name_edit = QLineEdit()
        self.dst_name_edit.setToolTip("Name for the new tiled dataset directory.\nFinal location: Destination / Dataset Name /")
        self.dst_name_edit.textEdited.connect(self._on_dst_name_edited)
        layout.addRow("Destination Dataset Name:", self.dst_name_edit)

        self.output_dataset_group.setLayout(layout)

    def setup_dataset_config_layout(self):
        """Set up dataset config layout."""
        self.dataset_config_group.setTitle("Dataset Configuration Parameters")
        layout = QFormLayout()

        # Output Parameters
        output_group = QGroupBox("Output Parameters")
        ext_form = QFormLayout(output_group)
        
        self.output_ext_combo = QComboBox()
        self.output_ext_combo.addItems(["None", ".png", ".tif", ".jpeg", ".jpg"])
        self.output_ext_combo.setEditable(True)
        self.output_ext_combo.setCurrentText("None")
        self.output_ext_combo.setToolTip("File format for tiled images.\nNone: keep original format. PNG: lossless, larger. JPG: lossy, smaller.")

        # Add compression spinbox
        self.compression_spinbox = QSpinBox()
        self.compression_spinbox.setRange(0, 100)
        self.compression_spinbox.setValue(90)
        self.compression_spinbox.setSingleStep(5)
        self.compression_spinbox.setToolTip("Compression level for output images (0-100).\n0 = no compression (larger files), 100 = maximum compression (smaller files).")

        ext_form.addRow("Output Extension:", self.output_ext_combo)
        ext_form.addRow("Compression (0-100):", self.compression_spinbox)
        
        layout.addRow(output_group)

        # Train, Validation, and Test Ratios 
        ratios_group = QGroupBox("Dataset Split Ratios")
        ratios_form = QFormLayout(ratios_group)

        self.train_ratio_spinbox = QDoubleSpinBox()
        self.train_ratio_spinbox.setRange(0.0, 1.0)
        self.train_ratio_spinbox.setSingleStep(0.1)
        self.train_ratio_spinbox.setValue(0.7)
        self.train_ratio_spinbox.setToolTip("Fraction of tiles for training (0.0 to 1.0).\nStandard: 0.7 (70%). Ratios should sum to 1.0")

        self.valid_ratio_spinbox = QDoubleSpinBox()
        self.valid_ratio_spinbox.setRange(0.0, 1.0)
        self.valid_ratio_spinbox.setSingleStep(0.1)
        self.valid_ratio_spinbox.setValue(0.2)
        self.valid_ratio_spinbox.setToolTip("Fraction of tiles for validation (0.0 to 1.0).\nStandard: 0.2 (20%).")

        self.test_ratio_spinbox = QDoubleSpinBox()
        self.test_ratio_spinbox.setRange(0.0, 1.0)
        self.test_ratio_spinbox.setSingleStep(0.1)
        self.test_ratio_spinbox.setValue(0.1)
        self.test_ratio_spinbox.setToolTip("Fraction of tiles for testing (0.0 to 1.0).\nStandard: 0.1 (10%).")

        ratios_form.addRow("Train Ratio:", self.train_ratio_spinbox)
        ratios_form.addRow("Validation Ratio:", self.valid_ratio_spinbox)
        ratios_form.addRow("Test Ratio:", self.test_ratio_spinbox)

        layout.addRow(ratios_group)

        # Advanced options 
        advanced_group = QGroupBox("Advanced Parameters")
        advanced_form = QFormLayout(advanced_group)
        
        self.densify_factor_spinbox = QDoubleSpinBox()
        self.densify_factor_spinbox.setRange(0.0, 1.0)
        self.densify_factor_spinbox.setSingleStep(0.1)
        self.densify_factor_spinbox.setValue(0.5)
        self.densify_factor_spinbox.setToolTip("Densify polygon boundaries for finer tiling (0.0 to 1.0).\nHigher values = more detailed polygon sampling = more precise tiles.")

        self.smoothing_tolerance_spinbox = QDoubleSpinBox()
        self.smoothing_tolerance_spinbox.setRange(0.0, 1.0)
        self.smoothing_tolerance_spinbox.setSingleStep(0.1)
        self.smoothing_tolerance_spinbox.setValue(0.1)
        self.smoothing_tolerance_spinbox.setToolTip("Polygon smoothing tolerance (0.0 to 1.0).\nHigher values = more smoothing = simpler polygons = faster processing.")

        advanced_form.addRow("Densify Factor:", self.densify_factor_spinbox)
        advanced_form.addRow("Smoothing Tolerance:", self.smoothing_tolerance_spinbox)
        
        layout.addRow(advanced_group)
        
        # Misc. options
        misc_group = QGroupBox("Misc.")
        misc_form = QFormLayout(misc_group)
        
        # Include negative samples
        self.include_negatives_combo = QComboBox()
        self.include_negatives_combo.addItems(["True", "False"])
        self.include_negatives_combo.setEditable(False)
        self.include_negatives_combo.setCurrentIndex(0)
        self.include_negatives_combo.setToolTip("Include tiles with no annotations.\nUseful for training models to recognize negative examples.")
        misc_form.addRow("Include Negative Samples:", self.include_negatives_combo)

        # Copy source data
        self.copy_source_data_combo = QComboBox()
        self.copy_source_data_combo.addItems(["True", "False"])
        self.copy_source_data_combo.setEditable(False)
        self.copy_source_data_combo.setCurrentIndex(1)
        self.copy_source_data_combo.setToolTip("Copy original source images alongside tiled versions.\nTrue = create both. False = tiles only (saves space).")
        misc_form.addRow("Copy Source Data:", self.copy_source_data_combo)

        # Number of Visualization Samples
        self.num_viz_sample_spinbox = QSpinBox()
        self.num_viz_sample_spinbox.setRange(0, 10)
        self.num_viz_sample_spinbox.setValue(1)
        self.num_viz_sample_spinbox.setToolTip("Number of example visualizations to generate showing tile boundaries.\nHelps verify tiling configuration (0-10, 0 disables).")
        misc_form.addRow("# Visualization Samples:", self.num_viz_sample_spinbox)
        
        layout.addRow(misc_group)

        self.dataset_config_group.setLayout(layout)

    def setup_buttons_layout(self, layout):
        """Set up buttons layout."""
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.apply)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def browse_src_dir(self):
        """
        Browse and select a source directory.
        """
        dir_path = QFileDialog.getExistingDirectory(self, "Select Source Directory")
        if dir_path:
            self.src_edit.setText(dir_path)
            self._autofill_dst_name()

    def browse_dst_dir(self):
        """
        Browse and select a destination directory.
        """
        dir_path = QFileDialog.getExistingDirectory(self, "Select Destination Directory")
        if dir_path:
            self.dst_edit.setText(dir_path)
            self._autofill_dst_name()

    def _on_dst_name_edited(self, text):
        """A name the user types is theirs to keep; clearing it hands it back.

        textEdited, not textChanged: textChanged also fires for the setText in
        _autofill_dst_name, which would mark the suggestion as hand-written the
        moment it was made.
        """
        self._dst_name_is_auto = not text.strip()

    def _autofill_dst_name(self):
        """Suggest "<source folder>_tiled" as the output dataset name.

        Run whenever either directory is set, by Browse or by a typed path, so
        the field is filled whichever order the two are chosen in. It only
        writes while the field still holds a suggestion, and it does not care
        whether that directory already exists.
        """
        if not self._dst_name_is_auto:
            return

        # basename of the source folder, whichever separator the path came
        # in with. Only the name is taken; no path is rebuilt from it.
        source = self.src_edit.text().strip()
        name = os.path.basename(os.path.normpath(source)) if source else ''
        if not name or name.endswith(':'):
            return  # no source chosen yet, or a bare drive root

        self.dst_name_edit.setText(f"{name}_tiled")

    def validate_source_directory(self, src):
        """
        Validate the source directory to ensure it contains a 'train' sub-folder.

        :param src: Source directory path
        :return: True if valid, False otherwise
        """
        if not os.path.isdir(os.path.join(src, 'train')):
            QMessageBox.warning(self,
                                "Invalid Source Directory",
                                "The source directory must contain a 'train' sub-folder.")
            return False
        return True

    def validate_ext(self, ext):
        """
        Validate the ext parameter to ensure it is a string and starts with a dot.

        :param ext: Image file extension
        :return: True if valid, False otherwise
        """
        if not isinstance(ext, str) or ext == "" or not ext.startswith('.'):
            QMessageBox.warning(self,
                                "Invalid Image Extension",
                                "The image extension must be a non-empty string starting with a dot; please update.")
            return False
        return True

    def validate_densify_factor(self, densify_factor):
        """
        Validate the densify_factor parameter to ensure it is a float between 0 and 1.

        :param densify_factor: Densify factor
        :return: True if valid, False otherwise
        """
        if not isinstance(densify_factor, float) or not (0.0 <= densify_factor <= 1.0):
            QMessageBox.warning(self,
                                "Invalid Densify Factor",
                                "The densify factor must be a float between 0 and 1.")
            return False
        return True

    def validate_smoothing_tolerance(self, smoothing_tolerance):
        """
        Validate the smoothing_tolerance parameter to ensure it is a float between 0 and 1.

        :param smoothing_tolerance: Smoothing tolerance
        :return: True if valid, False otherwise
        """
        if not isinstance(smoothing_tolerance, float) or not (0.0 <= smoothing_tolerance <= 1.0):
            QMessageBox.warning(self,
                                "Invalid Smoothing Tolerance",
                                "The smoothing tolerance must be a float between 0 and 1.")
            return False
        return True

    def validate_ratios(self, train_ratio, valid_ratio, test_ratio):
        """
        Validate the train_ratio, valid_ratio, and test_ratio parameters to ensure they are
        floats between 0 and 1 and sum to 1.

        :param train_ratio: Train ratio
        :param valid_ratio: Validation ratio
        :param test_ratio: Test ratio
        :return: True if valid, False otherwise
        """
        ratios = [train_ratio, valid_ratio, test_ratio]
        if not all(isinstance(ratio, float) and 0.0 <= ratio <= 1.0 for ratio in ratios):
            QMessageBox.warning(self,
                                "Invalid Ratios",
                                "The train, validation, and test ratios must be floats between 0 and 1.")
            return False
        if not abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-9:
            QMessageBox.warning(self,
                                "Invalid Ratios",
                                "The train, validation, and test ratios must sum to 1.")
            return False
        return True

    def validate_destination(self, src, dst):
        """Check the output location is set and is not inside the input dataset.

        yolo-tiler reads the source while it writes the target, so a target
        inside the source feeds tiles back in as input and the run fails
        partway through. Refusing it here beats failing mid-run.

        :param src: Source dataset directory
        :param dst: Full output directory (destination / dataset name)
        :return: True if valid, False otherwise
        """
        if not self.dst_edit.text().strip() or not self.dst_name_edit.text().strip():
            QMessageBox.warning(self,
                                "Missing Output Location",
                                "Choose a destination directory and a destination dataset name.")
            return False

        src_path = os.path.normcase(os.path.abspath(src))
        dst_path = os.path.normcase(os.path.abspath(dst))
        if dst_path == src_path or dst_path.startswith(src_path + os.sep):
            QMessageBox.warning(self,
                                "Invalid Destination Directory",
                                "The destination is the source dataset, or sits inside it.\n"
                                "Tiling reads the source while it writes, so choose a "
                                "destination outside it.")
            return False
        return True

    def confirm_merge_into_existing(self, dst):
        """Ask before tiling into a dataset folder that is already there.

        Tiling writes its split folders into the target without clearing it
        first, so an existing dataset is merged with rather than replaced.
        The destination name is filled in from the source name (see
        _autofill_dst_name), which makes tiling the same dataset twice land on
        the same folder by default, so this is a normal thing to be doing
        rather than a mistake to refuse.

        :param dst: Full output directory (destination / dataset name)
        :return: True to go ahead, False if the user backed out
        """
        if not os.path.exists(dst):
            return True

        reply = QMessageBox.question(self,
                                     "Directory Exists",
                                     f"This dataset folder already exists:\n{dst}\n\n"
                                     "Proceeding will merge the new tiles into it. "
                                     "Do you want to continue?",
                                     QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
        return reply == QMessageBox.Yes

    def copy_class_mapping(self):
        """Copy the source dataset's class_mapping.json next to the tiled one, if there is one.

        The destination folder is created here: yolo-tiler builds the split
        folders inside run(), which has not happened yet, so copying into a
        destination that does not exist raised FileNotFoundError.
        """
        src = self.src_edit.text()
        dst = os.path.join(self.dst_edit.text(), self.dst_name_edit.text())

        src_class_mapping = os.path.join(src, 'class_mapping.json')
        dst_class_mapping = os.path.join(dst, 'class_mapping.json')

        if not os.path.exists(src_class_mapping):
            return

        if (os.path.normcase(os.path.abspath(src_class_mapping))
                == os.path.normcase(os.path.abspath(dst_class_mapping))):
            # Nothing to do, and shutil.copy would raise SameFileError
            return

        os.makedirs(dst, exist_ok=True)
        shutil.copy(src_class_mapping, dst_class_mapping)

    def apply(self):
        """
        Apply the tile dataset options.
        """
        self.pending_train_dataset = None

        # No wait cursor pushed here: tile_dataset() pushes its own, and two
        # pushes against one pop left the whole application on the hourglass.
        if not self.tile_dataset():
            # It has already said what was wrong. Staying open leaves the
            # settings on screen to correct, instead of closing as if it worked.
            return

        self.accept()

        # Hand off to the Train Model dialog once this dialog has closed
        if self.pending_train_dataset:
            task = get_task_for_annotation_type(self.annotation_type)
            open_train_model_dialog_later(self.main_window, task, self.pending_train_dataset)
            self.pending_train_dataset = None

    def tile_dataset(self):
        """
        Use yolo-tiling to tile the dataset.

        :return: True if the dataset was tiled, False if it was not
        """
        src = self.src_edit.text()
        dst = os.path.join(self.dst_edit.text(), self.dst_name_edit.text())

        # Extract values
        margins = self.margins_input.get_margins(validate=False)
        slice_wh = self.tile_size_input.get_sizes(validate=False)
        overlap_wh = self.overlap_input.get_overlap(validate=False)

        output_ext = self.output_ext_combo.currentText()
        output_ext = None if output_ext == "None" else output_ext
        compression = self.compression_spinbox.value()
        densify_factor = self.densify_factor_spinbox.value()
        smoothing_tolerance = self.smoothing_tolerance_spinbox.value()
        train_ratio = self.train_ratio_spinbox.value()
        valid_ratio = self.valid_ratio_spinbox.value()
        test_ratio = self.test_ratio_spinbox.value()
        include_negatives = self.include_negatives_combo.currentText()
        include_negatives = True if include_negatives == "True" else False
        copy_source_data = self.copy_source_data_combo.currentText()
        copy_source_data = True if copy_source_data == "True" else False
        num_viz_samples = self.num_viz_sample_spinbox.value()

        # Perform all validation checks
        validation_checks = [
            (self.validate_source_directory(src), "Source directory validation failed"),
            (self.validate_destination(src, dst), "Destination directory validation failed"),
            (True if output_ext is None else self.validate_ext(output_ext), "Output extension validation failed"),
            (self.validate_densify_factor(densify_factor), "Densify factor validation failed"),
            (self.validate_smoothing_tolerance(smoothing_tolerance), "Smoothing tolerance validation failed"),
            (self.validate_ratios(train_ratio, valid_ratio, test_ratio), "Dataset split ratios validation failed"),
        ]

        # Check if any validation failed
        for is_valid, error_msg in validation_checks:
            if not is_valid:
                return False

        # Asked after the checks and before the busy cursor goes up: not for
        # settings that are about to be rejected anyway, and not from under an
        # hourglass or the modal progress bar.
        if not self.confirm_merge_into_existing(dst):
            return False

        def progress_callback(progress: TileProgress):
            title = f"Processing {progress.current_set_name.capitalize()} Set"

            if progress.total_tiles:
                progress_percentage = int((progress.current_tile_idx / progress.total_tiles) * 100)
                if progress.total_images:
                    title += f": {int(progress.current_image_idx / progress.total_images * 100)}%"
            elif progress.total_images:
                progress_percentage = int((progress.current_image_idx / progress.total_images) * 100)
            else:
                progress_percentage = 0

            self.progress_bar.setWindowTitle(title)
            self.progress_bar.set_value(progress_percentage)
            self.progress_bar.update_progress()

            if self.progress_bar.wasCanceled():
                raise TilingCanceled()

        # The progress bar is application modal, so everything from here on has
        # to close it on the way out. One left open by a raised exception blocks
        # input to the whole application, and apply() then closed its parent
        # dialog out from under it - a hang with nothing left to click.
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.progress_bar = ProgressBar(self, title="Tiling Progress")
        self.progress_bar.show()

        error = None
        canceled = False
        try:
            config = TileConfig(
                slice_wh=slice_wh,
                overlap_wh=overlap_wh,
                output_ext=output_ext,
                annotation_type=self.annotation_type,
                densify_factor=densify_factor,
                smoothing_tolerance=smoothing_tolerance,
                train_ratio=train_ratio,
                valid_ratio=valid_ratio,
                test_ratio=test_ratio,
                margins=margins,
                include_negative_samples=include_negatives,
                copy_source_data=copy_source_data,
                compression=compression,
            )

            tiler = YoloTiler(
                source=src,
                target=dst,
                config=config,
                progress_callback=progress_callback,
                num_viz_samples=num_viz_samples,        # Number of samples to visualize
            )

            # Copy the class_mapping.json file if it exists
            self.copy_class_mapping()

            tiler.run()

        except TilingCanceled:
            canceled = True
        except Exception as e:
            error = e
        finally:
            # Closed before any dialog goes up, not after: a modal message box
            # shown underneath the modal progress bar cannot be reached either.
            self.progress_bar.stop_progress()
            self.progress_bar.close()
            self.progress_bar = None
            QApplication.restoreOverrideCursor()

        if canceled:
            print("Note: Tiling was canceled.")
            return False

        if error is not None:
            QMessageBox.critical(self,
                                 "Error",
                                 f"Failed to complete tiling: {error}")
            return False

        if prompt_train_model(self,
                              "Tiling Complete",
                              "The dataset has been tiled successfully."):
            self.pending_train_dataset = dst

        return True
