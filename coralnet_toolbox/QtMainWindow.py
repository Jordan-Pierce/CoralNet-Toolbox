import os
import re
import requests

from packaging import version

import torch

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.Layout.QtAdsCompat import ads

from PyQt5.QtGui import QMouseEvent, QIcon
from PyQt5.QtCore import Qt, pyqtSignal, QEvent, QSize, QTimer
from PyQt5.QtWidgets import (QMainWindow, QApplication, QToolBar, QAction, QActionGroup, QSizePolicy,
                             QMessageBox, QWidget, QVBoxLayout, QLabel, QHBoxLayout,
                             QSpinBox, QComboBox, QSlider, QDialog, QPushButton, QListWidget,
                             QSplitter)

from coralnet_toolbox import theme as app_theme

# Utilities
from coralnet_toolbox.QtEventFilter import GlobalEventFilter
from coralnet_toolbox.QtAnnotationManager import AnnotationManager
from coralnet_toolbox.QtPerformanceWindow import PerformanceWindow
from coralnet_toolbox.QtTimerWindow import TimerWindow
from coralnet_toolbox.Layout import QtLayoutManager

# Main Windows
from coralnet_toolbox.QtAnnotationWindow import AnnotationWindow
from coralnet_toolbox.QtConfidenceWindow import ConfidenceWindow
from coralnet_toolbox.QtImageWindow import ImageWindow
from coralnet_toolbox.QtLabelWindow import LabelWindow
from coralnet_toolbox.QtMetaDataWindow import MetaDataWindow

# Explorer Windows
from coralnet_toolbox.Explorer import AnnotationViewerWindow
from coralnet_toolbox.Explorer import EmbeddingViewerWindow
from coralnet_toolbox.Explorer import SelectionManager
from coralnet_toolbox.Features.ModelRegistry import LIVE_YOLO_MODEL_PREFIX

# Other Dialogs
from coralnet_toolbox.WorkArea import WorkAreaManager as WorkAreaManagerDialog

# Import Dialogs
# TODO update IO classes to have dialogs
from coralnet_toolbox.IO import (
    ImportImages,
    ImportFrames,
    ImportVideos,
    ImportLabels,
    ImportCPCeLabels,
    ImportCoralNetLabels,
    ImportTagLabLabels,
    ImportAnnotations,
    ImportCPCeAnnotations,
    ImportCoralNetAnnotations,
    ImportViscoreAnnotations,
    ImportTagLabAnnotations,
    ImportSquidleAnnotations,
    ImportMaskAnnotations,
    ImportMetadataSchema,
    ExportLabels,
    ExportTagLabLabels,
    ExportAnnotations,
    ExportMaskAnnotations,
    ExportGeoJSONAnnotations,
    ExportCoralNetAnnotations,
    ExportViscoreAnnotations,
    ExportTagLabAnnotations,
    ExportMetadataSchema,
    ExportMetadataTable,
    CaptureView,
    OpenProject,
    SaveProject
)

# Features dialogs
from coralnet_toolbox.Features.QtDeployModel import FeaturesDeployModelDialog

# Machine learning dialogs
from coralnet_toolbox.MachineLearning import (
    PreTrainModel as PreTrainModelDialog,
    TrainClassify as ClassifyTrainModelDialog,
    TrainDetect as DetectTrainModelDialog,
    TrainSegment as SegmentTrainModelDialog,
    TrainSemantic as SemanticTrainModelDialog,
    DeployClassify as ClassifyDeployModelDialog,
    DeployDetect as DetectDeployModelDialog,
    DeploySegment as SegmentDeployModelDialog,
    DeploySemantic as SemanticDeployModelDialog,
    BatchInference as BatchInferenceDialog,
    ImportDetect as DetectImportDatasetDialog,
    ImportSegment as SegmentImportDatasetDialog,
    ImportSemantic as SemanticImportDatasetDialog,
    ExportClassify as ClassifyExportDatasetDialog,
    ExportDetect as DetectExportDatasetDialog,
    ExportSegment as SegmentExportDatasetDialog,
    ExportSemantic as SemanticExportDatasetDialog,
    EvalClassify as ClassifyEvaluateModelDialog,
    EvalDetect as DetectEvaluateModelDialog,
    EvalSegment as SegmentEvaluateModelDialog,
    EvalSemantic as SemanticEvaluateModelDialog,
    MergeClassify as ClassifyMergeDatasetsDialog,
    MergeDetect as DetectMergeDatasetsDialog,
    MergeSegment as SegmentMergeDatasetsDialog,
    MergeSemantic as SemanticMergeDatasetsDialog,
    ActiveLearningDetect as ActiveLearningDetectDialog,
    ActiveLearningSegment as ActiveLearningSegmentDialog,
    OptimizeModel as OptimizeModelDialog,
    TileClassifyDataset as ClassifyTileDatasetDialog,
    TileDetectDataset as DetectTileDatasetDialog,
    TileSegmentDataset as SegmentTileDatasetDialog,
    TileSemanticDataset as SemanticTileDatasetDialog,
)

# SAM dialogs
from coralnet_toolbox.SAM import (
    DeployPredictorDialog as SAMDeployPredictorDialog,
    DeployGeneratorDialog as SAMDeployGeneratorDialog,
)

# See Anything dialogs
from coralnet_toolbox.SeeAnything import (
    DeployPredictorDialog as SeeAnythingDeployPredictorDialog,
    DeployGeneratorDialog as SeeAnythingDeployGeneratorDialog,
)
from coralnet_toolbox.SeeAnything.QtPromptSession import SharedPrompt as SeeAnythingSharedPrompt

# CoralNet dialogs
from coralnet_toolbox.CoralNet import (
    AuthenticateDialog as CoralNetAuthenticateDialog,
    DownloadDialog as CoralNetDownloadDialog
)

from coralnet_toolbox.Layout import DockWrapper

from coralnet_toolbox.Common import (
    CollapsibleSection,
    AREA_MODE_FRACTION,
    AREA_MODE_METRIC,
    AREA_SLIDER_STEPS,
    area_slider_tick,
    area_slider_to_value,
    area_value_to_slider,
    convert_area_bounds,
    count_area_ticks_outside,
    current_area_unit,
    current_raster_metrics,
    format_area_label,
    format_area_status,
    set_area_mode_availability,
    area_ticks_for_annotations,
    AreaTickSlider,
    AREA_STATUS_TIMEOUT_MS,
    AREA_TICK_DEBOUNCE_MS,
)

# Game dialogs
from coralnet_toolbox.BreakTime import (
    SnakeGame,
    BreakoutGame,
    LightCycleGame
)

from coralnet_toolbox.Icons import get_icon, get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class MainWindow(QMainWindow):
    toolChanged = pyqtSignal(str)  # Signal to emit the current tool state
    maxDetectionsChanged = pyqtSignal(int)  # Signal to emit the current max detections value
    uncertaintyChanged = pyqtSignal(float)  # Signal to emit the current uncertainty threshold
    iouChanged = pyqtSignal(float)  # Signal to emit the current IoU threshold
    areaChanged = pyqtSignal(float, float)  # Signal to emit the current area threshold
    areaModeChanged = pyqtSignal(str)  # Signal to emit the area threshold's unit
    boundaryToleranceChanged = pyqtSignal(bool)  # Signal to emit whether to keep detections on boundaries

    # Status bar hint bookkeeping (see show_tool_hint). Class level because a
    # tool can report its state while __init__ is still wiring the window up,
    # which is before the instance attributes would otherwise exist.
    _restoring_tool_hint = False
    _tool_hint_text = ""

    # Annotation types each drawing tool can make; Ctrl+Alt from Select returns
    # to one of these (see switch_back_to_tool)
    TOOL_OUTPUT_TYPES = {
        "patch": ("PatchAnnotation",),
        "rectangle": ("RectangleAnnotation",),
        "polygon": ("PolygonAnnotation", "MultiPolygonAnnotation"),
        "sam": ("PolygonAnnotation", "RectangleAnnotation"),
        "see_anything": ("PolygonAnnotation", "RectangleAnnotation"),
    }

    def __init__(self, __version__):
        super().__init__()
        
        # Create the animation manager
        
        # Get the process ID
        self.pid = os.getpid()

        # Define icons
        self.coralnet_icon = get_window_icon("coralnet.svg")
        self.select_icon = get_icon("select.svg")
        self.patch_icon = get_icon("patch.svg")
        self.rectangle_icon = get_icon("rectangle.svg")
        self.polygon_icon = get_icon("polygon.svg")
        self.brush_icon = get_icon("brush.svg")
        self.erase_icon = get_icon("erase.svg")
        self.dropper_icon = get_icon("dropper.svg")
        self.fill_icon = get_icon("fill.svg")
        self.sam_icon = get_icon("wizard.svg")
        self.see_anything_icon = get_icon("eye.svg")
        self.dino_icon = get_icon("dino.svg")
        self.tile_icon = get_icon("tile.svg")
        self.workarea_icon = get_icon("workarea.svg")
        self.scale_icon = get_icon("scale.svg")
        self.turtle_icon = get_icon("turtle.svg")
        self.rabbit_icon = get_icon("rabbit.svg")
        self.rocket_icon = get_icon("rocket.svg")
        self.apple_icon = get_icon("apple.svg")
        self.transparent_icon = get_icon("transparent.svg")
        self.opaque_icon = get_icon("opaque.svg")
        self.z_icon = get_icon("z.svg")
        self.dynamic_icon = get_icon("dynamic.svg")
        self.parameters_icon = get_icon("parameters.svg")
        self.add_icon = get_icon("add.svg")
        self.remove_icon = get_icon("remove.svg")
        self.edit_icon = get_icon("edit.svg")
        self.lock_icon = get_icon("lock.svg")
        self.unlock_icon = get_icon("unlock.svg")
        self.home_icon = get_icon("home.svg")

        # Set the version and window icon used across dialogs and update prompts
        self.version = __version__
        self.current_project_path = ""
        # Images an opened project lists but that could not be loaded (file
        # missing or unreadable), and the annotations saved against them. Kept
        # as their raw project dicts, keyed by the saved path, so SaveProject
        # writes them back unchanged instead of dropping them from the file.
        self.missing_project_images = {}
        self.missing_project_annotations = {}
        self.setWindowIcon(self.coralnet_icon)
        self.update_project_label()

        # Set window flags for resizing, minimize, maximize, and customizing
        self.setWindowFlags(Qt.Window |
                            Qt.WindowCloseButtonHint |
                            Qt.WindowMinimizeButtonHint |
                            Qt.WindowMaximizeButtonHint |
                            Qt.WindowTitleHint)
        
        # Set the default uncertainty threshold and IoU threshold
        self.max_detections = 500
        self.iou_thresh = 0.50
        self.uncertainty_thresh = 0.20
        self.area_thresh_mode = AREA_MODE_FRACTION
        self.area_thresh_min = 0.00
        self.area_thresh_max = 0.70
        self.boundary_tolerance = False

        # Create the central annotation data store (before AnnotationWindow)
        self.annotation_manager = AnnotationManager(self)

        # Create main windows
        self.annotation_window = AnnotationWindow(self)
        self.image_window = ImageWindow(self)
        self.label_window = LabelWindow(self)
        self.confidence_window = ConfidenceWindow(self)     
        self.metadata_window = MetaDataWindow(self)
        self.timer_window = TimerWindow(self)   
        self.performance_window = PerformanceWindow(self)

        # Create dock-based explorer windows
        self.annotation_viewer_window = AnnotationViewerWindow(self)
        self.embedding_viewer_window = EmbeddingViewerWindow(self)
        self.annotation_viewer_window.cleared.connect(self.embedding_viewer_window.clear_view)

        # Create the centralized selection manager for explorer windows
        self.selection_manager = SelectionManager(self)
        self.selection_manager.register_annotation_viewer(self.annotation_viewer_window)
        self.selection_manager.register_embedding_viewer(self.embedding_viewer_window)
        self.selection_manager.register_annotation_window(self.annotation_window)
        self.selection_manager.register_label_window(self.label_window)
        self.selection_manager.register_confidence_window(self.confidence_window)
        
        # Initialize after other windows are created
        self.annotation_window.initialize_tools()

        # TODO update IO classes to have dialogs
        # Create dialogs (I/O)
        self.import_images = ImportImages(self)
        self.import_labels = ImportLabels(self)
        self.import_cpce_labels = ImportCPCeLabels(self)
        self.import_coralnet_labels = ImportCoralNetLabels(self)
        self.import_taglab_labels = ImportTagLabLabels(self)
        self.import_annotations = ImportAnnotations(self)
        self.import_cpce_annotations_dialog = ImportCPCeAnnotations(self)
        self.import_coralnet_annotations = ImportCoralNetAnnotations(self)
        self.import_viscore_annotations_dialog = ImportViscoreAnnotations(self)
        self.import_taglab_annotations = ImportTagLabAnnotations(self)
        self.import_squidle_annotations = ImportSquidleAnnotations(self)
        self.import_mask_annotations_dialog = ImportMaskAnnotations(self)
        self.import_metadata_schema_dialog = ImportMetadataSchema(self)
        self.export_labels = ExportLabels(self)
        self.export_taglab_labels = ExportTagLabLabels(self)
        self.export_annotations = ExportAnnotations(self)
        self.export_coralnet_annotations = ExportCoralNetAnnotations(self)
        self.export_viscore_annotations_dialog = ExportViscoreAnnotations(self)
        self.export_taglab_annotations = ExportTagLabAnnotations(self)
        self.export_mask_annotations_dialog = ExportMaskAnnotations(self)
        self.export_geojson_annotations_dialog = ExportGeoJSONAnnotations(self)
        self.export_metadata_schema_dialog = ExportMetadataSchema(self)
        self.export_metadata_table_dialog = ExportMetadataTable(self)
        self.capture_view_dialog = CaptureView(self)
        self.import_frames_dialog = ImportFrames(self)
        self.import_videos = ImportVideos(self)
        self.open_project_dialog = OpenProject(self)
        self.save_project_dialog = SaveProject(self)

        # Create dialogs (CoralNet)
        self.coralnet_authenticate_dialog = CoralNetAuthenticateDialog(self)
        self.coralnet_download_dialog = CoralNetDownloadDialog(self)

        # Create dialogs (Machine Learning)
        self.detect_import_dataset_dialog = DetectImportDatasetDialog(self)
        self.segment_import_dataset_dialog = SegmentImportDatasetDialog(self)
        self.semantic_import_dataset_dialog = SemanticImportDatasetDialog(self)
        self.classify_export_dataset_dialog = ClassifyExportDatasetDialog(self)
        self.detect_export_dataset_dialog = DetectExportDatasetDialog(self)
        self.segment_export_dataset_dialog = SegmentExportDatasetDialog(self)
        self.semantic_export_dataset_dialog = SemanticExportDatasetDialog(self)
        self.classify_merge_datasets_dialog = ClassifyMergeDatasetsDialog(self)
        self.detect_merge_datasets_dialog = DetectMergeDatasetsDialog(self)
        self.segment_merge_datasets_dialog = SegmentMergeDatasetsDialog(self)
        self.semantic_merge_datasets_dialog = SemanticMergeDatasetsDialog(self)
        self.detect_active_learning_dialog = ActiveLearningDetectDialog(self)
        self.segment_active_learning_dialog = ActiveLearningSegmentDialog(self)
        self.pretrain_model_dialog = PreTrainModelDialog(self)
        self.classify_train_model_dialog = ClassifyTrainModelDialog(self)
        self.detect_train_model_dialog = DetectTrainModelDialog(self)
        self.segment_train_model_dialog = SegmentTrainModelDialog(self)
        self.semantic_train_model_dialog = SemanticTrainModelDialog(self)
        self.classify_evaluate_model_dialog = ClassifyEvaluateModelDialog(self)
        self.detect_evaluate_model_dialog = DetectEvaluateModelDialog(self)
        self.segment_evaluate_model_dialog = SegmentEvaluateModelDialog(self)
        self.semantic_evaluate_model_dialog = SemanticEvaluateModelDialog(self)
        self.optimize_model_dialog = OptimizeModelDialog(self)
        self.classify_deploy_model_dialog = ClassifyDeployModelDialog(self)
        self.detect_deploy_model_dialog = DetectDeployModelDialog(self)
        self.segment_deploy_model_dialog = SegmentDeployModelDialog(self)
        self.semantic_deploy_model_dialog = SemanticDeployModelDialog(self)
        self.batch_inference_dialog = BatchInferenceDialog(self)

        # Create dialogs (Features)
        self.feature_deploy_model_dialog = FeaturesDeployModelDialog(self)

        # Create dialogs (SAM)
        self.sam_deploy_predictor_dialog = SAMDeployPredictorDialog(self)
        self.sam_deploy_generator_dialog = SAMDeployGeneratorDialog(self)

        # Create dialogs (See Anything). Both use the one prompt made here: what
        # the tool adds, the Generator runs, and what Calibrate finds, the tool uses.
        self.see_anything_prompt = SeeAnythingSharedPrompt(self)
        self.see_anything_deploy_predictor_dialog = SeeAnythingDeployPredictorDialog(self)
        self.see_anything_deploy_generator_dialog = SeeAnythingDeployGeneratorDialog(self)

        # Create dialogs (Work Areas)
        self.tile_manager_dialog = WorkAreaManagerDialog(self)
        self.classify_tile_dataset_dialog = ClassifyTileDatasetDialog(self)
        self.detect_tile_dataset_dialog = DetectTileDatasetDialog(self)
        self.segment_tile_dataset_dialog = SegmentTileDatasetDialog(self)
        self.semantic_tile_dataset_dialog = SemanticTileDatasetDialog(self)

        # Create dialogs (Break Time)
        self.snake_game_dialog = SnakeGame(self)
        self.breakout_game_dialog = BreakoutGame(self)
        self.lightcycle_game_dialog = LightCycleGame(self)

        # ----------------------------------------
        # Create the menu bar
        # ----------------------------------------
        self.menu_bar = self.menuBar()

        # ========== FILE MENU ==========
        # File menu
        self.file_menu = self.menu_bar.addMenu("File")

        # Import menu
        self.import_menu = self.file_menu.addMenu("Import")

        # Raster submenu
        self.import_rasters_menu = self.import_menu.addMenu("Rasters")
        # Import Images
        self.import_images_action = QAction("Images", self)
        self.import_images_action.setToolTip("Import images (PNG, JPG, etc.) to the project")
        self.import_images_action.triggered.connect(self.import_images.import_images)
        self.import_rasters_menu.addAction(self.import_images_action)
        self.import_rasters_menu.addSeparator()
        # Import Orthomosaics
        self.import_orthomosaics_action = QAction("Orthomosaics", self)
        self.import_orthomosaics_action.setToolTip("Import orthomosaic GeoTIFF files with geospatial metadata")
        self.import_orthomosaics_action.triggered.connect(self.import_images.import_orthomosaics)
        self.import_rasters_menu.addAction(self.import_orthomosaics_action)
        self.import_rasters_menu.addSeparator()
        # Import Videos
        self.import_videos_action = QAction("Videos", self)
        self.import_videos_action.setToolTip("Import video files to the project")
        self.import_videos_action.triggered.connect(self.import_videos.import_videos)
        self.import_rasters_menu.addAction(self.import_videos_action)
        # Import Frames
        self.import_frames_action = QAction("Frames from Video", self)
        self.import_frames_action.setToolTip("Extract and import frames from a video file")
        self.import_frames_action.triggered.connect(self.open_import_frames_dialog)
        self.import_rasters_menu.addAction(self.import_frames_action)
        
        # Labels submenu
        self.import_labels_menu = self.import_menu.addMenu("Labels")
        # Import Labels
        self.import_labels_action = QAction("Labels (JSON)", self)
        self.import_labels_action.setToolTip("Import label definitions from a JSON file")
        self.import_labels_action.triggered.connect(self.import_labels.import_labels)
        self.import_labels_menu.addAction(self.import_labels_action)
        # Import CPCe Labels
        self.import_cpce_labels_action = QAction("CPCe (TXT)", self)
        self.import_cpce_labels_action.setToolTip("Import labels from a CPCe code file")
        self.import_cpce_labels_action.triggered.connect(lambda: self.import_cpce_labels.import_cpce_labels())
        self.import_labels_menu.addAction(self.import_cpce_labels_action)
        # Import CoralNet Labels
        self.import_coralnet_labels_action = QAction("CoralNet (CSV)", self)
        self.import_coralnet_labels_action.setToolTip("Import labels from a CoralNet CSV export")
        # Lambda so triggered(bool) is not passed in as file_path
        self.import_coralnet_labels_action.triggered.connect(lambda: self.import_coralnet_labels.import_coralnet_labels())
        self.import_labels_menu.addAction(self.import_coralnet_labels_action)
        # Import TagLab Labels
        self.import_taglab_labels_action = QAction("TagLab (JSON)", self)
        self.import_taglab_labels_action.setToolTip("Import labels from a TagLab JSON file")
        self.import_taglab_labels_action.triggered.connect(self.import_taglab_labels.import_taglab_labels)
        self.import_labels_menu.addAction(self.import_taglab_labels_action)

        # Annotations submenu
        self.import_annotations_menu = self.import_menu.addMenu("Annotations")
        # Import Annotations
        self.import_annotations_action = QAction("Annotations (JSON)", self)
        self.import_annotations_action.setToolTip("Import annotations from a JSON file")
        self.import_annotations_action.triggered.connect(self.import_annotations.import_annotations)
        self.import_annotations_menu.addAction(self.import_annotations_action)
        # Import CPCe Annotations
        self.import_cpce_annotations_action = QAction("CPCe (CPC)", self)
        self.import_cpce_annotations_action.setToolTip("Import annotations from CPCe .cpc files")
        self.import_cpce_annotations_action.triggered.connect(self.open_import_cpce_annotations_dialog)
        self.import_annotations_menu.addAction(self.import_cpce_annotations_action)
        # Import CoralNet Annotations
        self.import_coralnet_annotations_action = QAction("CoralNet (CSV)", self)
        self.import_coralnet_annotations_action.setToolTip("Import annotations from CoralNet CSV export")
        self.import_coralnet_annotations_action.triggered.connect(lambda: self.import_coralnet_annotations.import_annotations())
        self.import_annotations_menu.addAction(self.import_coralnet_annotations_action)
        # Import Viscore Annotations
        self.import_viscore_annotations_action = QAction("Viscore (CSV)", self)
        self.import_viscore_annotations_action.setToolTip("Import annotations from Viscore CSV format")
        self.import_viscore_annotations_action.triggered.connect(self.open_import_viscore_annotations_dialog)
        self.import_annotations_menu.addAction(self.import_viscore_annotations_action)
        # Import TagLab Annotations
        self.import_taglab_annotations_action = QAction("TagLab (JSON)", self)
        self.import_taglab_annotations_action.setToolTip("Import annotations from TagLab JSON format")
        self.import_taglab_annotations_action.triggered.connect(self.import_taglab_annotations.import_annotations)
        self.import_annotations_menu.addAction(self.import_taglab_annotations_action)
        # Import Squidle Annotations
        self.import_squidle_annotations_action = QAction("Squidle (JSON)", self)
        self.import_squidle_annotations_action.setToolTip("Import annotations from Squidle JSON format")
        self.import_squidle_annotations_action.triggered.connect(self.import_squidle_annotations.import_annotations)
        self.import_annotations_menu.addAction(self.import_squidle_annotations_action)
        # Import Mask Annotations
        self.import_mask_annotations_action = QAction("Masks (PNG)", self)
        self.import_mask_annotations_action.setToolTip("Import mask annotations from PNG images")
        self.import_mask_annotations_action.triggered.connect(self.open_import_mask_annotations_dialog)
        self.import_annotations_menu.addAction(self.import_mask_annotations_action)

        # Import Metadata Schema
        self.import_metadata_schema_action = QAction("Metadata", self)
        self.import_metadata_schema_action.setToolTip(
            "Import metadata field definitions from a YAML file")
        self.import_metadata_schema_action.triggered.connect(
            self.import_metadata_schema_dialog.import_metadata_schema)
        self.import_menu.addAction(self.import_metadata_schema_action)

        # Add a separator
        self.import_menu.addSeparator()

        # AI-Ready Datasets submenu
        self.import_dataset_menu = self.import_menu.addMenu("AI-Ready Datasets")
        # Import Detection Dataset submenu
        self.import_detect_dataset_action = QAction("Detect", self)
        self.import_detect_dataset_action.setToolTip("Import object detection dataset (YOLO format)")
        self.import_detect_dataset_action.triggered.connect(self.detect_import_dataset_dialog.exec_)
        self.import_dataset_menu.addAction(self.import_detect_dataset_action)
        # Import Segmentation Dataset submenu
        self.import_segment_dataset_action = QAction("Segment", self)
        self.import_segment_dataset_action.setToolTip("Import instance segmentation dataset (YOLO format)")
        self.import_segment_dataset_action.triggered.connect(self.segment_import_dataset_dialog.exec_)
        self.import_dataset_menu.addAction(self.import_segment_dataset_action)
        # Import Semantic Segmentation Dataset submenu
        self.import_semantic_dataset_action = QAction("Semantic", self)
        self.import_semantic_dataset_action.setToolTip("Import semantic segmentation dataset (YOLO format, PNG masks)")
        self.import_semantic_dataset_action.triggered.connect(self.semantic_import_dataset_dialog.exec_)
        self.import_dataset_menu.addAction(self.import_semantic_dataset_action)

        # Export menu
        self.export_menu = self.file_menu.addMenu("Export")

        # Labels submenu
        self.export_labels_menu = self.export_menu.addMenu("Labels")
        # Export Labels
        self.export_labels_action = QAction("Labels (JSON)", self)
        self.export_labels_action.setToolTip("Export labels to a JSON file")
        self.export_labels_action.triggered.connect(self.export_labels.export_labels)
        self.export_labels_menu.addAction(self.export_labels_action)
        # Export TagLab Labels
        self.export_taglab_labels_action = QAction("TagLab (JSON)", self)
        self.export_taglab_labels_action.setToolTip("Export labels in TagLab JSON format")
        self.export_taglab_labels_action.triggered.connect(self.export_taglab_labels.export_taglab_labels)
        self.export_labels_menu.addAction(self.export_taglab_labels_action)

        # Annotations submenu
        self.export_annotations_menu = self.export_menu.addMenu("Annotations")
        # Export Annotations
        self.export_annotations_action = QAction("Annotations (JSON)", self)
        self.export_annotations_action.setToolTip("Export annotations to a JSON file")
        self.export_annotations_action.triggered.connect(self.export_annotations.export_annotations)
        self.export_annotations_menu.addAction(self.export_annotations_action)
        # Export CoralNet Annotations
        self.export_coralnet_annotations_action = QAction("CoralNet (CSV)", self)
        self.export_coralnet_annotations_action.setToolTip("Export annotations in CoralNet CSV format")
        self.export_coralnet_annotations_action.triggered.connect(self.export_coralnet_annotations.export_annotations)
        self.export_annotations_menu.addAction(self.export_coralnet_annotations_action)
        # Export Viscore Annotations
        self.export_viscore_annotations_action = QAction("Viscore (CSV, JSON)", self)
        self.export_viscore_annotations_action.setToolTip("Export annotations in Viscore format (CSV or JSON)")
        self.export_viscore_annotations_action.triggered.connect(self.open_export_viscore_annotations_dialog)
        self.export_annotations_menu.addAction(self.export_viscore_annotations_action)
        # Export TagLab Annotations
        self.export_taglab_annotations_action = QAction("TagLab (JSON)", self)
        self.export_taglab_annotations_action.setToolTip("Export annotations in TagLab JSON format")
        self.export_taglab_annotations_action.triggered.connect(self.export_taglab_annotations.export_annotations)
        self.export_annotations_menu.addAction(self.export_taglab_annotations_action)
        # Export GeoJSON Annotations
        self.export_geojson_annotations_action = QAction("GeoJSON (JSON)", self)
        self.export_geojson_annotations_action.setToolTip("Export annotations as GeoJSON for mapping software")
        self.export_geojson_annotations_action.triggered.connect(self.export_geojson_annotations_dialog.exec_)
        self.export_annotations_menu.addAction(self.export_geojson_annotations_action)
        # Export Mask Annotations
        self.export_mask_annotations_action = QAction("Masks (PNG)", self)
        self.export_mask_annotations_action.setToolTip("Export mask annotations as PNG images")
        self.export_mask_annotations_action.triggered.connect(self.open_export_mask_annotations_dialog)
        self.export_annotations_menu.addAction(self.export_mask_annotations_action)

        # Metadata submenu
        self.export_metadata_menu = self.export_menu.addMenu("Metadata")
        # Export Metadata Schema
        self.export_metadata_schema_action = QAction("Schema (YAML)", self)
        self.export_metadata_schema_action.setToolTip(
            "Export metadata field definitions to a YAML file for reuse in another project")
        self.export_metadata_schema_action.triggered.connect(
            self.export_metadata_schema_dialog.export_metadata_schema)
        self.export_metadata_menu.addAction(self.export_metadata_schema_action)
        # Export Metadata Data Table
        self.export_metadata_table_action = QAction("Data Table (CSV)", self)
        self.export_metadata_table_action.setToolTip(
            "Export a table of metadata values, one row per annotation")
        self.export_metadata_table_action.triggered.connect(
            self.open_export_metadata_table_dialog)
        self.export_metadata_menu.addAction(self.export_metadata_table_action)

        # Add a separator
        self.export_menu.addSeparator()

        # AI-Ready Datasets submenu
        self.export_dataset_menu = self.export_menu.addMenu("AI-Ready Datasets")
        # Export Classification Dataset
        self.export_classify_dataset_action = QAction("Classify", self)
        self.export_classify_dataset_action.setToolTip("Export classification dataset (YOLO format)")
        self.export_classify_dataset_action.triggered.connect(self.open_classify_export_dataset_dialog)
        self.export_dataset_menu.addAction(self.export_classify_dataset_action)
        # Export Detection Dataset
        self.export_detect_dataset_action = QAction("Detect", self)
        self.export_detect_dataset_action.setToolTip("Export object detection dataset (YOLO format)")
        self.export_detect_dataset_action.triggered.connect(self.open_detect_export_dataset_dialog)
        self.export_dataset_menu.addAction(self.export_detect_dataset_action)
        # Export Segmentation Dataset
        self.export_segment_dataset_action = QAction("Segment", self)
        self.export_segment_dataset_action.setToolTip("Export instance segmentation dataset (YOLO format)")
        self.export_segment_dataset_action.triggered.connect(self.open_segment_export_dataset_dialog)
        self.export_dataset_menu.addAction(self.export_segment_dataset_action)
        # Export Semantic Segmentation Dataset
        self.export_semantic_dataset_action = QAction("Semantic", self)
        self.export_semantic_dataset_action.setToolTip("Export semantic segmentation dataset")
        self.export_semantic_dataset_action.triggered.connect(self.open_semantic_export_dataset_dialog)
        self.export_dataset_menu.addAction(self.export_semantic_dataset_action)

        
        # Add a separator
        self.file_menu.addSeparator()

        # New Project
        self.new_project_action = QAction("New Project", self)
        self.new_project_action.setToolTip("Create a new project")
        self.new_project_action.triggered.connect(self.open_new_project)
        self.file_menu.addAction(self.new_project_action)
        # Open Project
        self.open_project_action = QAction("Open Project", self)
        self.open_project_action.setToolTip("Open an existing project file")
        self.open_project_action.triggered.connect(self.open_open_project_dialog)
        self.file_menu.addAction(self.open_project_action)
        # Save Project
        self.save_project_action = QAction("Save Project", self)
        self.save_project_action.setToolTip("Save the current project (Ctrl + S)")
        self.save_project_action.triggered.connect(self.open_save_project_dialog)
        self.file_menu.addAction(self.save_project_action)
        
        # ========== VIEW MENU ==========
        # View menu groups Windows, Layout, and Scale submenus.
        self.view_menu = self.menu_bar.addMenu("View")
        self.dock_toggle_actions = {}
        self.scale_actions = {}

        self.windows_menu = self.view_menu.addMenu("Windows")
        self.layout_menu = self.view_menu.addMenu("Layout")
        self.scale_menu = self.view_menu.addMenu("Scale")

        # Separator for the view menu
        self.view_menu.addSeparator()

        # Capture View
        self.capture_view_action = QAction("Capture View", self)
        self.capture_view_action.setToolTip("Capture the application or annotation view to the clipboard or disk")
        self.capture_view_action.triggered.connect(self.open_capture_view_dialog)
        self.view_menu.addAction(self.capture_view_action)

        self.view_menu.addSeparator()

        # ========== UTILITIES MENU ==========
        # Utilities menu
        self.utilities_menu = self.menu_bar.addMenu("Utilities")

        # Sampling Annotations
        self.annotation_sampling_action = QAction("Sample Patches", self)
        self.annotation_sampling_action.setToolTip("Randomly sample patches from annotations")
        self.annotation_sampling_action.triggered.connect(self.open_patch_sampling_dialog_dialog)
        self.utilities_menu.addAction(self.annotation_sampling_action)

        # Work Area Manager
        self.tile_manager_action = QAction("Work Areas", self)
        self.tile_manager_action.setToolTip("Manage work areas for batch processing")
        self.tile_manager_action.triggered.connect(self.open_tile_manager_dialog)
        self.utilities_menu.addAction(self.tile_manager_action)

        # Separator
        self.utilities_menu.addSeparator()

        # Morphological Operations
        self.morphological_action = QAction("Morphological", self)
        self.morphological_action.setToolTip("Bake and unbake annotations, or resolve overlapping polygons")
        self.morphological_action.triggered.connect(self.open_morphological_dialog)
        self.utilities_menu.addAction(self.morphological_action)

        # Separator
        self.utilities_menu.addSeparator()

        # Scale
        self.scale_action = QAction("Set Image Scale", self)
        self.scale_action.setToolTip("Calibrate pixel-to-distance conversion by drawing a reference line")
        self.scale_action.triggered.connect(self.open_scale_dialog)
        self.utilities_menu.addAction(self.scale_action)

        # ========== AI-ASSIST MENU ==========
        # AI-Assist menu
        self.ai_assist_menu = self.menu_bar.addMenu("AI-Assist")
        
        # SAM submenu
        self.sam_menu = self.ai_assist_menu.addMenu("Segment Anything (SAM)")
        # Deploy Predictor
        self.sam_deploy_model_action = QAction("Deploy Predictor", self)
        self.sam_deploy_model_action.setToolTip("Deploy SAM predictor for interactive segmentation")
        self.sam_deploy_model_action.triggered.connect(self.open_sam_deploy_predictor_dialog)
        self.sam_menu.addAction(self.sam_deploy_model_action)
        # Deploy Generator
        self.sam_deploy_generator_action = QAction("Deploy Generator", self)
        self.sam_deploy_generator_action.setToolTip("Deploy SAM generator for automatic segmentation")
        self.sam_deploy_generator_action.triggered.connect(self.open_sam_deploy_generator_dialog)
        self.sam_menu.addAction(self.sam_deploy_generator_action)

        # See Anything submenu
        self.see_anything_menu = self.ai_assist_menu.addMenu("See Anything (YOLOE)")
        # Deploy Predictor
        self.see_anything_deploy_predictor_action = QAction("Deploy Predictor", self)
        self.see_anything_deploy_predictor_action.setToolTip("Deploy See Anything (YOLOE) predictor")
        self.see_anything_deploy_predictor_action.triggered.connect(self.open_see_anything_deploy_predictor_dialog)
        self.see_anything_menu.addAction(self.see_anything_deploy_predictor_action)
        # Deploy Generator
        self.see_anything_deploy_generator_action = QAction("Deploy Generator", self)
        self.see_anything_deploy_generator_action.setToolTip("Deploy See Anything (YOLOE) generator")
        self.see_anything_deploy_generator_action.triggered.connect(self.open_see_anything_deploy_generator_dialog)
        self.see_anything_menu.addAction(self.see_anything_deploy_generator_action)

        # Features submenu: Deploy Model
        self.feature_selector_menu = self.ai_assist_menu.addMenu("Feature Selector")
        self.feature_selector_menu.setToolTipsVisible(True)
        # Deploy Model — configure / load the dense feature extractor (used in 2D).
        self.feature_selector_deploy_action = QAction("Deploy Model", self)
        self.feature_selector_deploy_action.setToolTip("Deploy feature selector model for dense feature extraction")
        self.feature_selector_deploy_action.triggered.connect(self.open_feature_deploy_model_dialog)
        self.feature_selector_menu.addAction(self.feature_selector_deploy_action)

        # Add a separator: what follows runs training rounds against the
        # project, rather than deploying a model to use by hand.
        self.ai_assist_menu.addSeparator()

        # Active Learning submenu
        self.active_learning_menu = self.ai_assist_menu.addMenu("Active Learning")
        self.active_learning_menu.setToolTipsVisible(True)
        # Active Learning for Detection
        self.detect_active_learning_action = QAction("Detect", self)
        self.detect_active_learning_action.setToolTip(
            "Train a detector on confirmed annotations, then let it propose more to review")
        self.detect_active_learning_action.triggered.connect(self.open_detect_active_learning_dialog)
        self.active_learning_menu.addAction(self.detect_active_learning_action)
        # Active Learning for Instance Segmentation
        self.segment_active_learning_action = QAction("Segment", self)
        self.segment_active_learning_action.setToolTip(
            "Train an instance segmentor on confirmed annotations, then let it\n"
            "propose more to review")
        self.segment_active_learning_action.triggered.connect(self.open_segment_active_learning_dialog)
        self.active_learning_menu.addAction(self.segment_active_learning_action)

        # ========== MACHINE LEARNING MENU ==========
        # Machine Learning menu
        self.ml_menu = self.menu_bar.addMenu("Machine Learning")

        # Merge Datasets submenu
        self.ml_merge_datasets_menu = self.ml_menu.addMenu("Merge Datasets")
        # Merge Classification Datasets
        self.ml_classify_merge_datasets_action = QAction("Classify", self)
        self.ml_classify_merge_datasets_action.setToolTip("Merge multiple classification datasets together")
        self.ml_classify_merge_datasets_action.triggered.connect(self.open_classify_merge_datasets_dialog)
        self.ml_merge_datasets_menu.addAction(self.ml_classify_merge_datasets_action)
        # Merge Detection Datasets
        self.ml_detect_merge_datasets_action = QAction("Detect", self)
        self.ml_detect_merge_datasets_action.setToolTip("Merge multiple detection datasets together")
        self.ml_detect_merge_datasets_action.triggered.connect(self.open_detect_merge_datasets_dialog)
        self.ml_merge_datasets_menu.addAction(self.ml_detect_merge_datasets_action)
        # Merge Instance Segmentation Datasets
        self.ml_segment_merge_datasets_action = QAction("Segment", self)
        self.ml_segment_merge_datasets_action.setToolTip("Merge multiple instance segmentation datasets together")
        self.ml_segment_merge_datasets_action.triggered.connect(self.open_segment_merge_datasets_dialog)
        self.ml_merge_datasets_menu.addAction(self.ml_segment_merge_datasets_action)
        # Merge Semantic Segmentation Datasets
        self.ml_semantic_merge_datasets_action = QAction("Semantic", self)
        self.ml_semantic_merge_datasets_action.setToolTip("Merge multiple semantic segmentation datasets together")
        self.ml_semantic_merge_datasets_action.triggered.connect(self.open_semantic_merge_datasets_dialog)
        self.ml_merge_datasets_menu.addAction(self.ml_semantic_merge_datasets_action)

        # Tile Dataset submenu
        self.tile_dataset_menu = self.ml_menu.addMenu("Tile Dataset")
        # Tile Classify Dataset
        self.classify_tile_dataset_action = QAction("Classify", self)
        self.classify_tile_dataset_action.setToolTip("Split classification dataset into tiles")
        self.classify_tile_dataset_action.triggered.connect(self.open_classify_tile_dataset_dialog)
        self.tile_dataset_menu.addAction(self.classify_tile_dataset_action)
        # Tile Detect Dataset
        self.detect_tile_dataset_action = QAction("Detect", self)
        self.detect_tile_dataset_action.setToolTip("Split detection dataset into tiles")
        self.detect_tile_dataset_action.triggered.connect(self.open_detect_tile_dataset_dialog)
        self.tile_dataset_menu.addAction(self.detect_tile_dataset_action)
        # Tile Segment Dataset
        self.segment_tile_dataset_action = QAction("Segment", self)
        self.segment_tile_dataset_action.setToolTip("Split segmentation dataset into tiles")
        self.segment_tile_dataset_action.triggered.connect(self.open_segment_tile_dataset_dialog)
        self.tile_dataset_menu.addAction(self.segment_tile_dataset_action)
        # Tile Semantic Dataset
        self.semantic_tile_dataset_action = QAction("Semantic", self)
        self.semantic_tile_dataset_action.setToolTip("Split semantic segmentation dataset into tiles")
        self.semantic_tile_dataset_action.triggered.connect(self.open_semantic_tile_dataset_dialog)
        self.tile_dataset_menu.addAction(self.semantic_tile_dataset_action)
        
        # Pre-Train Model
        self.ml_pretrain_model_action = QAction("Pre-Train Model", self)
        self.ml_pretrain_model_action.setToolTip("Pre-train model encoder using self-supervised learning")
        self.ml_pretrain_model_action.triggered.connect(self.open_pretrain_model_dialog)
        self.ml_menu.addAction(self.ml_pretrain_model_action)
        
        # Add a separator
        self.ml_menu.addSeparator()

        # Train Model submenu
        self.ml_train_model_menu = self.ml_menu.addMenu("Train Model")
        # Train Classification Model
        self.ml_classify_train_model_action = QAction("Classify", self)
        self.ml_classify_train_model_action.setToolTip("Train classification model")
        self.ml_classify_train_model_action.triggered.connect(self.open_classify_train_model_dialog)
        self.ml_train_model_menu.addAction(self.ml_classify_train_model_action)
        # Train Detection Model
        self.ml_detect_train_model_action = QAction("Detect", self)
        self.ml_detect_train_model_action.setToolTip("Train object detection model")
        self.ml_detect_train_model_action.triggered.connect(self.open_detect_train_model_dialog)
        self.ml_train_model_menu.addAction(self.ml_detect_train_model_action)
        # Train Segmentation Model
        self.ml_segment_train_model_action = QAction("Segment", self)
        self.ml_segment_train_model_action.setToolTip("Train instance segmentation model")
        self.ml_segment_train_model_action.triggered.connect(self.open_segment_train_model_dialog)
        self.ml_train_model_menu.addAction(self.ml_segment_train_model_action)
        # Train Semantic Segmentation Model
        self.ml_semantic_train_model_action = QAction("Semantic", self)
        self.ml_semantic_train_model_action.setToolTip("Train semantic segmentation model")
        self.ml_semantic_train_model_action.triggered.connect(self.open_semantic_train_model_dialog)
        self.ml_train_model_menu.addAction(self.ml_semantic_train_model_action)

        # Evaluate Model submenu
        self.ml_evaluate_model_menu = self.ml_menu.addMenu("Evaluate Model")
        # Evaluate Classification Model
        self.ml_classify_evaluate_model_action = QAction("Classify", self)
        self.ml_classify_evaluate_model_action.setToolTip("Evaluate classification model performance")
        self.ml_classify_evaluate_model_action.triggered.connect(self.open_classify_evaluate_model_dialog)
        self.ml_evaluate_model_menu.addAction(self.ml_classify_evaluate_model_action)
        # Evaluate Detection Model
        self.ml_detect_evaluate_model_action = QAction("Detect", self)
        self.ml_detect_evaluate_model_action.setToolTip("Evaluate object detection model performance")
        self.ml_detect_evaluate_model_action.triggered.connect(self.open_detect_evaluate_model_dialog)
        self.ml_evaluate_model_menu.addAction(self.ml_detect_evaluate_model_action)
        # Evaluate Segmentation Model
        self.ml_segment_evaluate_model_action = QAction("Segment", self)
        self.ml_segment_evaluate_model_action.setToolTip("Evaluate segmentation model performance")
        self.ml_segment_evaluate_model_action.triggered.connect(self.open_segment_evaluate_model_dialog)
        self.ml_evaluate_model_menu.addAction(self.ml_segment_evaluate_model_action)
        # Evaluate Semantic Segmentation Model
        self.ml_semantic_evaluate_model_action = QAction("Semantic", self)
        self.ml_semantic_evaluate_model_action.setToolTip("Evaluate semantic segmentation model performance")
        self.ml_semantic_evaluate_model_action.triggered.connect(self.open_semantic_evaluate_model_dialog)
        self.ml_evaluate_model_menu.addAction(self.ml_semantic_evaluate_model_action)

        # Optimize Model
        self.ml_optimize_model_action = QAction("Optimize Model", self)
        self.ml_optimize_model_action.setToolTip("Export and optimize model for deployment (TensorRT, ONNX, etc.)")
        self.ml_optimize_model_action.triggered.connect(self.open_optimize_model_dialog)
        self.ml_menu.addAction(self.ml_optimize_model_action)

        # Add a separator
        self.ml_menu.addSeparator()
        
        # Deploy Model submenu
        self.ml_deploy_model_menu = self.ml_menu.addMenu("Deploy Model")
        # Deploy Classification Model
        self.ml_classify_deploy_model_action = QAction("Classify", self)
        self.ml_classify_deploy_model_action.setToolTip("Deploy classification model for inference")
        self.ml_classify_deploy_model_action.triggered.connect(self.open_classify_deploy_model_dialog)
        self.ml_deploy_model_menu.addAction(self.ml_classify_deploy_model_action)
        # Deploy Detection Model
        self.ml_detect_deploy_model_action = QAction("Detect", self)
        self.ml_detect_deploy_model_action.setToolTip("Deploy object detection model for inference")
        self.ml_detect_deploy_model_action.triggered.connect(self.open_detect_deploy_model_dialog)
        self.ml_deploy_model_menu.addAction(self.ml_detect_deploy_model_action)
        # Deploy Segmentation Model
        self.ml_segment_deploy_model_action = QAction("Segment", self)
        self.ml_segment_deploy_model_action.setToolTip("Deploy segmentation model for inference")
        self.ml_segment_deploy_model_action.triggered.connect(self.open_segment_deploy_model_dialog)
        self.ml_deploy_model_menu.addAction(self.ml_segment_deploy_model_action)

        # Deploy Semantic Segmentation Model
        self.ml_semantic_deploy_model_action = QAction("Semantic", self)
        self.ml_semantic_deploy_model_action.setToolTip("Deploy semantic segmentation model for inference")
        self.ml_semantic_deploy_model_action.triggered.connect(self.open_semantic_deploy_model_dialog)
        self.ml_deploy_model_menu.addAction(self.ml_semantic_deploy_model_action)

        # Batch Inference action
        self.ml_batch_inference_action = QAction("Batch Inference", self)
        self.ml_batch_inference_action.setToolTip("Run inference on multiple selected images")
        self.ml_batch_inference_action.triggered.connect(self.open_batch_inference_dialog)
        self.ml_menu.addAction(self.ml_batch_inference_action)

        # ========== CORALNET MENU ==========
        # CoralNet menu
        self.coralnet_menu = self.menu_bar.addMenu("CoralNet")

        # CoralNet Authenticate
        self.coralnet_authenticate_action = QAction("Authenticate", self)
        self.coralnet_authenticate_action.setToolTip("Authenticate with CoralNet API")
        self.coralnet_authenticate_action.triggered.connect(self.open_coralnet_authenticate_dialog)
        self.coralnet_menu.addAction(self.coralnet_authenticate_action)
        # CoralNet Download
        self.coralnet_download_action = QAction("Download", self)
        self.coralnet_download_action.setToolTip("Download images and annotations from CoralNet sources")
        self.coralnet_download_action.triggered.connect(self.open_coralnet_download_dialog)
        self.coralnet_menu.addAction(self.coralnet_download_action)

        # ========== HELP MENU ==========
        # Help menu
        self.help_menu = self.menu_bar.addMenu("Help")

        # Check for updates
        self.check_for_updates_action = QAction("Check for Updates", self)
        self.check_for_updates_action.setToolTip("Check for new versions available")
        self.check_for_updates_action.triggered.connect(self.open_check_for_updates_dialog)
        self.help_menu.addAction(self.check_for_updates_action)
        # Usage
        self.usage_action = QAction("Usage / Hotkeys", self)
        self.usage_action.setToolTip("View usage guides and keyboard shortcuts")
        self.usage_action.triggered.connect(self.open_usage_dialog)
        self.help_menu.addAction(self.usage_action)
        # Issues / Feature Requests
        self.create_issue_action = QAction("Issues / Feature Requests", self)
        self.create_issue_action.setToolTip("Report bugs or request new features")
        self.create_issue_action.triggered.connect(self.open_create_new_issue_dialog)
        self.help_menu.addAction(self.create_issue_action)
        # Separator
        self.help_menu.addSeparator()
        # Create Break Time submenu
        break_time_menu = self.help_menu.addMenu("Take a Break")
        # Snake Game
        snake_game_action = QAction("Snake Game", self)
        snake_game_action.triggered.connect(self.open_snake_game_dialog)
        break_time_menu.addAction(snake_game_action)
        # Break Out Game
        break_out_game_action = QAction("Breakout Game", self)
        break_out_game_action.triggered.connect(self.open_breakout_game_dialog)
        break_time_menu.addAction(break_out_game_action)
        # Light Cycle Game
        light_cycle_game_action = QAction("Light Cycle Game", self)
        light_cycle_game_action.triggered.connect(self.open_light_cycle_game_dialog)
        break_time_menu.addAction(light_cycle_game_action)

        # ----------------------------------------
        # Create and add the toolbar
        # ----------------------------------------
        
        # Define verbose tool descriptions
        self.tool_descriptions = {
            "select": (
                "Select Tool\n"
                "\n"
                "Select, modify, and manage annotations.\n"
                "• Left-click to select annotations; hold Ctrl+left-click to select multiple.\n"
                "• Left-click and drag to move selected annotations.\n"
                "• Ctrl+click and drag to create a selection rectangle.\n"
                "• Ctrl+Shift to show resize handles for a selected Rectangle and Polygon\n"
                "  annotations.\n"
                "• Ctrl+X to cut a selected annotation along a drawn line.\n"
                "• Ctrl+C to combine overlapping clusters of selected annotations\n"
                "  (Ctrl+Shift+C to combine the whole selection into one).\n"
                "• Ctrl+Space to confirm selected annotations with top predictions.\n"
                "• Ctrl+Shift+mouse wheel to adjust polygon complexity.\n"
                "• Ctrl+Delete to remove selected annotations."),
            
            "patch": (
                "Patch Tool\n"
                "\n"
                "Create point (patch) annotations centered at the cursor.\n"
                "• Left-click to place a patch at the mouse location.\n"
                "• Hold Ctrl and use the mouse wheel or use the Patch Size box to adjust\n"
                "  patch size.\n"
                "• A semi-transparent preview shows the patch before placing it.\n"
                "• Press Ctrl+1 to toggle Live Classification mode (requires a loaded\n"
                "  classification model).\n"
                "  In Live Classification mode, hover to see real-time predicted labels\n"
                "  and confidence scores.\n"
                "  This is useful for identifying areas where the current model is\n"
                "  uncertain (edge cases)."),
            
            "rectangle": ("Rectangle Tool\n\n"
                          "Create rectangular annotations by clicking and dragging.\n"
                          "• Left-click to set the first corner, then move the mouse to size the rectangle.\n"
                          "• Left-click again to place the rectangle.\n"
                          "• Press Backspace or Esc to cancel drawing the current rectangle.\n"
                          "• A semi-transparent preview shows the rectangle while drawing."),
            
            "polygon": ("Polygon Tool\n\n"
                        "Create polygon annotations with multiple vertices.\n"
                        "• Left-click to set the first vertex, then move the mouse to draw the polygon\n"
                        "• Hold Ctrl while left-clicking to draw straight-line segments.\n"
                        "• Left-click again to complete the polygon.\n"
                        "• Press Backspace or Esc to cancel the current polygon.\n"
                        "• A semi-transparent preview shows the polygon while drawing."),
            
            "brush": (
                "Brush Tool\n"
                "\n"
                "Create freehand brush annotations by clicking and dragging.\n"
                "• Left-click to start; drag to paint brush strokes on the canvas;\n"
                "  left-click again to finish.\n"
                "• Hold Ctrl and use the mouse wheel to adjust brush size.\n"
                "• Press Ctrl + Shift to switch between a circle and square brush shape.\n"
                "• A semi-transparent preview shows the brush stroke while drawing."),

            "erase": (
                "Erase Tool\n"
                "\n"
                "Erase pixels from mask annotations.\n"
                "• Left-click to start; drag to erase pixels; left-click again to finish.\n"
                "• Hold Ctrl and use the mouse wheel to adjust eraser size.\n"
                "• Press Ctrl + Shift to switch between a circle and square eraser shape.\n"
                "• Press Ctrl + (Backspace or Delete) to clear the mask annotation on the\n"
                "  current image.\n"
                "• A semi-transparent preview shows the eraser while drawing."),

            "fill": ("Fill Tool\n\n"
                     "Fill contiguous regions in mask annotations.\n"
                     "• Left-click to fill the region under the cursor with the selected label."),

            "dropper": ("Dropper Tool\n\n"
                        "Select a label from the current mask annotation.\n"
                        "• Left-click on a pixel in the mask to select its label in the label window."),

            "sam": ("Segment Anything (SAM) Tool\n\n"
                    "Generates AI-powered segmentations.\n"
                    "• Left-click to create a working area, then left-click again to confirm.\n"
                    "\t• Or, press Spacebar to create a working area for the current view.\n"
                    "• Ctrl+Left-click to add positive points (foreground).\n"
                    "• Ctrl+Right-click to add negative points (background).\n"
                    "• Left-click, move, then left-click again to draw a bounding box for prompting.\n"
                    "• Press Spacebar to generate and confirm the segmentation.\n"
                    "• Press Backspace or Esc to cancel the current operation.\n"
                    "• Uncertainty can be adjusted in Parameters section.\n"
                    "• A SAM predictor must be deployed first."),
            
            "see_anything": (
                "See Anything (YOLOE) Tool\n"
                "\n"
                "Uses YOLOE to detect / segment objects of interest based on visual or\n"
                "text prompts.\n"
                "• Left-click to create a working area, then click again to confirm.\n"
                "\t• Or, press Spacebar to create a working area for the current view.\n"
                "• Draw rectangles inside the working area to guide detection, or Ctrl+T\n"
                "  for a text prompt.\n"
                "• Press Spacebar to generate detections from drawn rectangles or the\n"
                "  prompt session.\n"
                "• Ctrl+Left-click a detection to add it as a positive example (more like this).\n"
                "• Ctrl+Right-click a detection to remove it and add it as a negative\n"
                "  example (fewer like this).\n"
                "• Ctrl+Shift+Right-click a detection to drop / restore it (hold\n"
                "  Ctrl+Shift to reveal dropped ones).\n"
                "• Ctrl+Mouse Wheel adjusts the confidence threshold (add Shift for finer steps).\n"
                "• Press Spacebar again to confirm annotations or apply SAM refinement.\n"
                "• Press Backspace or Esc to cancel current operation or clear annotations.\n"
                "• Ctrl+Shift+Backspace clears the whole prompt session.\n"
                "• A See Anything (YOLOE) predictor must be deployed first."),

            "feature_select": ("Feature Select Tool\n\n"
                                "Click-to-query dense-feature semantic similarity (heatmap overlay).\n"
                                "• Space (or Left-click, Left-click) to define a work area first.\n"
                                "• Ctrl+Alt toggles between Binary and Multi-class mode.\n"
                                "\n"
                                "Binary mode (one object):\n"
                                "• Ctrl+Left-click adds a positive prototype, Ctrl+Right-click a negative.\n"
                                "• Ctrl+wheel adjusts the similarity threshold; the toolbar colormap\n"
                                "  dropdown / opacity slider control the heatmap (defaults to Plasma).\n"
                                "\n"
                                "Multi-class mode (one blob per label):\n"
                                "• Ctrl+Left-click assigns the patch to the selected label; switch labels\n"
                                "  to add more classes. Ctrl+Right-click undoes that label's last point.\n"
                                "• Ctrl+wheel adjusts the reject threshold; the preview is colored per\n"
                                "  label and tracks the annotation transparency slider.\n"
                                "\n"
                                "• A yellow crosshair suggests the most informative next point to\n"
                                "  label; it updates after each click (or press N to refresh).\n"
                                "• Space finalizes: creates a Polygon/Mask annotation; Backspace or Esc clears.\n"
                                "• Shift+Space finalizes to the Mask and deletes the patches it agrees\n"
                                "  with (same label at the patch center), so the mask fills them in.\n"
                                "• A Feature model must be deployed first.\n"),
            
            "work_area": (
                "Work Area Tool\n"
                "\n"
                "Defines regions for detection and segmentation models to run predictions on.\n"
                "• Left-click to create a working area, then left-click again to confirm.\n"
                "\t• Or, press Spacebar to create a work area from the current view.\n"
                "• Hold Ctrl+Shift to show delete buttons for existing work areas.\n"
                "• Press Ctrl+Shift+Backspace to clear all work areas.\n"
                "• Work areas can be used with Tile Batch Inference and other batch operations.\n"
                "• All work areas are automatically saved with the image in a Project\n"
                "  (JSON) file."),

        }
    
        self.toolbar = QToolBar("Tools", self)
        self.toolbar.setOrientation(Qt.Vertical)
        self.toolbar.setFixedWidth(app_theme.scale_int(48))
        self.toolbar.setIconSize(app_theme.scale_size(24))
        self.toolbar.setMovable(False)  # Lock the toolbar in place
        self.addToolBar(Qt.LeftToolBarArea, self.toolbar)

        # Define spacer
        self.toolbar_spacer = QWidget()
        self.toolbar_spacer.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.toolbar_spacer.setFixedHeight(app_theme.scale_int(12))  # Set a fixed height for the spacer

        # Define line separator. The object name hooks the QWidget#toolbarSeparator
        # rule in theme.py; WA_StyledBackground guarantees a plain QWidget actually
        # paints that background rather than inheriting the toolbar's own color.
        self.toolbar_separator = QWidget()
        self.toolbar_separator.setObjectName("toolbarSeparator")
        self.toolbar_separator.setAttribute(Qt.WA_StyledBackground, True)
        self.toolbar_separator.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.toolbar_separator.setFixedHeight(app_theme.scale_int(1))  # Set a fixed height for the line separator

        # Add a spacer before the first tool with a fixed height
        self.toolbar.addWidget(self.toolbar_spacer)
        self.toolbar.addWidget(self.toolbar_separator)

        # Add tools here with icons
        self.select_tool_action = QAction(self.select_icon, "Select", self)
        self.select_tool_action.setCheckable(True)
        self.select_tool_action.setToolTip(self.tool_descriptions["select"])
        self.select_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.select_tool_action)

        self.toolbar.addSeparator()
        
        self.patch_tool_action = QAction(self.patch_icon, "Patch", self)
        self.patch_tool_action.setCheckable(True)
        self.patch_tool_action.setToolTip(self.tool_descriptions["patch"])
        self.patch_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.patch_tool_action)

        self.rectangle_tool_action = QAction(self.rectangle_icon, "Rectangle", self)
        self.rectangle_tool_action.setCheckable(True)
        self.rectangle_tool_action.setToolTip(self.tool_descriptions["rectangle"])
        self.rectangle_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.rectangle_tool_action)

        self.polygon_tool_action = QAction(self.polygon_icon, "Polygon", self)
        self.polygon_tool_action.setCheckable(True)
        self.polygon_tool_action.setToolTip(self.tool_descriptions["polygon"])
        self.polygon_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.polygon_tool_action)

        self.toolbar.addSeparator()

        self.brush_tool_action = QAction(self.brush_icon, "Brush", self)
        self.brush_tool_action.setCheckable(True)
        self.brush_tool_action.setToolTip(self.tool_descriptions["brush"])
        self.brush_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.brush_tool_action)

        self.erase_tool_action = QAction(self.erase_icon, "Erase", self)
        self.erase_tool_action.setCheckable(True)
        self.erase_tool_action.setToolTip(self.tool_descriptions["erase"])
        self.erase_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.erase_tool_action)

        self.dropper_tool_action = QAction(self.dropper_icon, "Dropper", self)
        self.dropper_tool_action.setCheckable(True)
        self.dropper_tool_action.setToolTip(self.tool_descriptions["dropper"])
        self.dropper_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.dropper_tool_action)

        self.fill_tool_action = QAction(self.fill_icon, "Fill", self)
        self.fill_tool_action.setCheckable(True)
        self.fill_tool_action.setToolTip(self.tool_descriptions["fill"])
        self.fill_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.fill_tool_action)

        self.toolbar.addSeparator()

        self.sam_tool_action = QAction(self.sam_icon, "SAM", self)
        self.sam_tool_action.setCheckable(True)
        self.sam_tool_action.setToolTip(self.tool_descriptions["sam"])
        self.sam_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.sam_tool_action)

        self.see_anything_tool_action = QAction(self.see_anything_icon, "See Anything (YOLOE)", self)
        self.see_anything_tool_action.setCheckable(True)
        self.see_anything_tool_action.setToolTip(self.tool_descriptions["see_anything"])
        self.see_anything_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.see_anything_tool_action)

        self.feature_tool_action = QAction(self.dino_icon, "Feature Select", self)
        self.feature_tool_action.setCheckable(True)
        self.feature_tool_action.setToolTip(self.tool_descriptions["feature_select"])
        self.feature_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.feature_tool_action)

        self.toolbar.addSeparator()

        self.work_area_tool_action = QAction(self.workarea_icon, "Work Area", self)
        self.work_area_tool_action.setCheckable(True)
        self.work_area_tool_action.setToolTip(self.tool_descriptions["work_area"])
        self.work_area_tool_action.triggered.connect(self.toggle_tool)
        self.toolbar.addAction(self.work_area_tool_action)
        
        self.toolbar.addSeparator()

        # Add a spacer to push the device label to the bottom
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.toolbar.addWidget(spacer)

        self.toolbar.addSeparator()
        
        # --------------------------------------------------
        # Create collapsible Parameters section
        # --------------------------------------------------        
        self.parameters_section = CollapsibleSection("Parameters", "parameters.svg", position='topright')

        # Max detections spinbox
        self.max_detections_spinbox = QSpinBox()
        self.max_detections_spinbox.setRange(1, 10000)
        self.max_detections_spinbox.setValue(self.max_detections)
        self.max_detections_spinbox.valueChanged.connect(self.update_max_detections)
        self.max_detections_spinbox.setToolTip(
            "Maximum number of detections kept after Ultralytics non-max suppression.\n"
            "Lower values reduce clutter and processing time; higher values allow\n"
            "more candidates to survive into annotation creation.")
        # No trailing stretch, for the same reason as the combos below: it pinned
        # the field at its sizeHint while the area row widened the whole popup.
        self.max_detections_spinbox.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        max_detections_layout = QHBoxLayout()
        max_detections_label = QLabel("")
        max_detections_layout.addWidget(max_detections_label)
        max_detections_layout.addWidget(self.max_detections_spinbox)
        max_detections_widget = QWidget()
        max_detections_widget.setLayout(max_detections_layout)
        self.parameters_section.add_widget(max_detections_widget, "Max Detections")

        # Boundary detections (keep/remove)
        self.boundary_tolerance_combo = QComboBox()
        self.boundary_tolerance_combo.addItems([
            "Keep",
            "Ignore",
        ])
        self.boundary_tolerance_combo.setCurrentIndex(0 if self.boundary_tolerance else 1)
        self.boundary_tolerance_combo.currentIndexChanged.connect(self.update_boundary_tolerance)
        self.boundary_tolerance_combo.setToolTip(
            "Choose whether detections that touch a work-area edge should be preserved.\n"
            "Keep retains cut-off objects, while Ignore removes them to reduce seam\n"
            "duplicates across tiles.")
        # No trailing stretch: it pinned the combo at its sizeHint, which now
        # reads as a stub because the area row has widened the whole popup.
        self.boundary_tolerance_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        boundary_tolerance_layout = QHBoxLayout()
        boundary_tolerance_label = QLabel("")
        boundary_tolerance_layout.addWidget(boundary_tolerance_label)
        boundary_tolerance_layout.addWidget(self.boundary_tolerance_combo)
        boundary_tolerance_widget = QWidget()
        boundary_tolerance_widget.setLayout(boundary_tolerance_layout)
        self.parameters_section.add_widget(boundary_tolerance_widget, "Boundary Detections")

        # Uncertainty threshold
        self.uncertainty_thresh_slider = QSlider(Qt.Horizontal)
        self.uncertainty_thresh_slider.setRange(0, 100)
        self.uncertainty_thresh_slider.setValue(int(round(self.uncertainty_thresh * 100)))
        self.uncertainty_thresh_slider.setTickPosition(QSlider.TicksBelow)
        self.uncertainty_thresh_slider.setTickInterval(10)
        self.uncertainty_value_label = QLabel(f"{self.uncertainty_thresh:.2f}")
        self.uncertainty_thresh_slider.valueChanged.connect(self.update_uncertainty_label)
        self.uncertainty_thresh_slider.setToolTip(
            "Minimum confidence required before a prediction is accepted as a normal\n"
            "annotation.\n"
            "Predictions below this value are treated as Review and can be surfaced\n"
            "for manual inspection.")
        self.uncertainty_value_label.setToolTip(
            "Current uncertainty threshold value, shown as a 0.00 to 1.00 confidence cutoff.")
        uncertainty_layout = QHBoxLayout()
        uncertainty_layout.addWidget(self.uncertainty_thresh_slider)
        uncertainty_layout.addWidget(self.uncertainty_value_label)
        uncertainty_widget = QWidget()
        uncertainty_widget.setLayout(uncertainty_layout)
        self.parameters_section.add_widget(uncertainty_widget, "Uncertainty Threshold")

        # IoU threshold
        self.iou_thresh_slider = QSlider(Qt.Horizontal)
        self.iou_thresh_slider.setRange(0, 100)
        self.iou_thresh_slider.setValue(int(self.iou_thresh * 100))
        self.iou_thresh_slider.setTickPosition(QSlider.TicksBelow)
        self.iou_thresh_slider.setTickInterval(10)
        self.iou_value_label = QLabel(f"{self.iou_thresh:.2f}")
        self.iou_thresh_slider.valueChanged.connect(self.update_iou_label)
        self.iou_thresh_slider.setToolTip(
            "Intersection-over-Union threshold used by non-max suppression.\n"
            "Higher values keep more overlapping detections; lower values remove\n"
            "duplicates more aggressively.")
        self.iou_value_label.setToolTip(
            "Current IoU threshold value used for non-max suppression.")
        iou_layout = QHBoxLayout()
        iou_layout.addWidget(self.iou_thresh_slider)
        iou_layout.addWidget(self.iou_value_label)
        iou_widget = QWidget()
        iou_widget.setLayout(iou_layout)
        self.parameters_section.add_widget(iou_widget, "IoU Threshold")

        # Area threshold controls
        min_val = self.area_thresh_min
        max_val = self.area_thresh_max
        # Logarithmic: a linear 0-100 slider stepped by 1% of the image area,
        # which on a large orthomosaic is bigger than anything being detected.
        area_tick = area_slider_tick(self.area_thresh_mode)
        self.area_mode_combo = QComboBox()
        self.area_mode_combo.addItem("Image %", AREA_MODE_FRACTION)
        self.area_mode_combo.addItem("Real-world", AREA_MODE_METRIC)
        self.area_mode_combo.setCurrentIndex(
            max(0, self.area_mode_combo.findData(self.area_thresh_mode)))
        self.area_mode_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.area_mode_combo.currentIndexChanged.connect(
            lambda index: self.update_area_thresh_mode(self.area_mode_combo.itemData(index)))
        self.area_mode_combo.setToolTip(
            "Image %: the bounds are a share of each image's area, so the same\n"
            "setting picks out a different physical size on every raster.\n"
            "\n"
            "Real-world: the bounds are an absolute area, so one setting means the\n"
            "same size across a whole dataset. Requires the raster to carry a scale -\n"
            "on an unscaled image the area filter is skipped rather than applied\n"
            "wrongly.")
        self.area_threshold_min_slider = AreaTickSlider(Qt.Horizontal)
        self.area_threshold_min_slider.setMinimum(0)
        self.area_threshold_min_slider.setMaximum(AREA_SLIDER_STEPS)
        self.area_threshold_min_slider.setTickPosition(QSlider.TicksBelow)
        self.area_threshold_min_slider.setTickInterval(area_tick)
        self.area_threshold_min_slider.setValue(area_value_to_slider(min_val, self.area_thresh_mode))
        self.area_threshold_min_slider.valueChanged.connect(self.update_area_label)
        self.area_threshold_min_slider.setToolTip(
            "Lower bound of the annotation area filter, as a fraction of the whole\n"
            "image area. Objects smaller than this are removed after confidence and\n"
            "IoU filtering.\n"
            "\n"
            "The slider is logarithmic: each tick is one decade, spanning 0.0001% up\n"
            "to 100% of the image.\n"
            "\n"
            "Select annotations on the canvas and their sizes are marked in red above\n"
            "the groove, showing where to put the handle to include or exclude them.\n"
            "Dragging snaps clear of a mark so nothing sits on the boundary; arrow\n"
            "keys move freely, and Alt inverts both - Alt with an arrow jumps mark to\n"
            "mark, Alt while dragging skips the snap.")
        self.area_threshold_max_slider = AreaTickSlider(Qt.Horizontal)
        self.area_threshold_max_slider.setMinimum(0)
        self.area_threshold_max_slider.setMaximum(AREA_SLIDER_STEPS)
        self.area_threshold_max_slider.setTickPosition(QSlider.TicksBelow)
        self.area_threshold_max_slider.setTickInterval(area_tick)
        self.area_threshold_max_slider.setValue(area_value_to_slider(max_val, self.area_thresh_mode))
        self.area_threshold_max_slider.valueChanged.connect(self.update_area_label)
        self.area_threshold_max_slider.setToolTip(
            "Upper bound of the annotation area filter, as a fraction of the whole\n"
            "image area. Objects larger than this are removed after confidence and\n"
            "IoU filtering.\n"
            "\n"
            "The slider is logarithmic: each tick is one decade, spanning 0.0001% up\n"
            "to 100% of the image.")
        self.area_threshold_label = QLabel(format_area_label(min_val, max_val))
        self.area_threshold_label.setToolTip(
            "Current area filter range.\n"
            "The equivalent bounds for the open image - in real-world units if that\n"
            "raster is scaled, otherwise in pixels - are reported in the status bar\n"
            "whenever the range changes.")
        # Selection churn is coalesced: a rubber-band drag emits a selection
        # change continuously, and each refresh measures polygon areas.
        self.area_tick_timer = QTimer(self)
        self.area_tick_timer.setSingleShot(True)
        self.area_tick_timer.setInterval(AREA_TICK_DEBOUNCE_MS)
        self.area_tick_timer.timeout.connect(self.refresh_area_ticks)

        area_thresh_layout = QVBoxLayout()
        area_thresh_layout.addWidget(self.area_threshold_min_slider)
        area_thresh_layout.addWidget(self.area_threshold_max_slider)
        # Units below the pair, matching ThresholdsWidget: it is what the two
        # handles are read in rather than a setting of its own.
        area_thresh_layout.addWidget(self.area_mode_combo)
        area_thresh_layout.addWidget(self.area_threshold_label)
        area_thresh_widget = QWidget()
        area_thresh_widget.setLayout(area_thresh_layout)
        self.parameters_section.add_widget(area_thresh_widget, "Area Threshold")
        
        # Add the parameters section to the toolbar
        self.toolbar.addWidget(self.parameters_section)
        
        self.toolbar.addSeparator()

        # Add the device label widget as an action in the toolbar
        self.devices = self.get_available_devices()
        # Get the 'best' device available
        self.device = self.devices[-1]

        if self.device.startswith('cuda'):
            if len([d for d in self.devices if d.endswith('cuda')]) > 1:
                device_icon = self.rocket_icon
            else:
                device_icon = self.rabbit_icon
            device_tooltip = self.device
        elif self.device == 'mps':
            device_icon = self.apple_icon
            device_tooltip = 'mps'
        else:
            device_icon = self.turtle_icon
            device_tooltip = 'cpu'

        # Create the device action with the appropriate icon
        device_action = ClickableAction(device_icon, "", self)  # Empty string for the text
        self.device_tool_action = device_action
        self.device_tool_action.setCheckable(False)
        # Set the tooltip to show the value of self.device and explain functionality
        self.device_tool_action.setToolTip(f"Current device: {device_tooltip}\nClick to change compute device (CPU, GPU, or Metal)")
        self.device_tool_action.triggered.connect(self.toggle_device)
        self.toolbar.addAction(self.device_tool_action)

        # --------------------------------------------------
        # 1. Initialize the Advanced Dock Manager
        # --------------------------------------------------
        
        # ADS config flags are static and must be set BEFORE the dock manager
        # is constructed: FocusHighlighting in particular only takes effect if
        # it is on when CDockManager builds its focus controller.
        #   - drop the "List all tabs", "detach group" and "close group"
        #     buttons from the dock title bars (tabs keep their own X, and a
        #     tab or title bar can still be dragged out to float)
        #   - highlight the focused panel (styled in build_dock_stylesheet)
        dock_flags = ads.CDockManager.configFlags()
        dock_flags &= ~ads.CDockManager.DockAreaHasTabsMenuButton
        dock_flags &= ~ads.CDockManager.DockAreaHasUndockButton
        dock_flags &= ~ads.CDockManager.DockAreaHasCloseButton
        dock_flags |= ads.CDockManager.FocusHighlighting
        ads.CDockManager.setConfigFlags(dock_flags)

        # Instantiate the ADS dock manager.
        self.dock_manager = ads.CDockManager(self)

        # Apply the shared dock tab theme
        self.dock_manager.setStyleSheet(app_theme.build_dock_stylesheet())

        # Splitters are created lazily whenever the user docks a panel into a
        # new position, long after startup. Re-apply the handle width each
        # time the dock areas change. Deferred so ADS has finished inserting
        # the new area (and its splitter) before we walk the tree.
        self.dock_manager.dockAreaCreated.connect(self._schedule_dock_splitter_width)
        self.dock_manager.dockAreasAdded.connect(self._schedule_dock_splitter_width)

        # ADS ships title-bar button glyphs that are almost invisible against
        # the dark theme. The dock stylesheet above re-skins them via QSS,
        # but some PyQtAds builds construct those buttons from C++ style
        # hints that bypass QSS. Register explicit QIcons through the dock
        # manager's icon provider as a defensive fallback so the buttons
        # render the new icons regardless of which path ADS uses.
        self._apply_dock_icon_provider()

        # --------------------------------------------------
        # 2. Create the Docks & Containers
        # --------------------------------------------------
        
        # Setup the Annotation Dock using DockWrapper
        self.annotation_dock = DockWrapper("Annotation", "AnnotationDock", self.annotation_window, self)
        
        if hasattr(self.annotation_window, 'create_top_toolbar'):
            self.annotation_dock.add_toolbar(self.annotation_window.create_top_toolbar())
        if hasattr(self.annotation_window, 'create_bottom_toolbar'):
            self.annotation_dock.add_toolbar(self.annotation_window.create_bottom_toolbar(), Qt.BottomToolBarArea)
        if hasattr(self.annotation_window, 'create_video_toolbar'):
            self.annotation_dock.add_toolbar(self.annotation_window.create_video_toolbar(), Qt.BottomToolBarArea)

        # Setup Image Dock using DockWrapper
        self.rasters_dock = DockWrapper("Rasters", "RastersDock", self.image_window, self)
        
        if hasattr(self.image_window, 'create_filter_toolbar'):
            self.rasters_dock.add_toolbar(self.image_window.create_filter_toolbar())
        self.rasters_dock.add_toolbar_break()
        if hasattr(self.image_window, 'create_info_toolbar'):
            self.rasters_dock.add_toolbar(self.image_window.create_info_toolbar())
        if hasattr(self.image_window, 'create_action_toolbar'):
            self.rasters_dock.add_toolbar(self.image_window.create_action_toolbar(), Qt.BottomToolBarArea)

        # Setup Label Dock using DockWrapper
        self.labels_dock = DockWrapper("Labels", "LabelsDock",  self.label_window, self)
        
        if hasattr(self.label_window, 'create_action_toolbar'):
            self.labels_dock.add_toolbar(self.label_window.create_action_toolbar())
        self.labels_dock.add_toolbar_break()
        if hasattr(self.label_window, 'create_filter_toolbar'):
            self.labels_dock.add_toolbar(self.label_window.create_filter_toolbar())
        if hasattr(self.label_window, 'create_bottom_toolbar'):
            self.labels_dock.add_toolbar(self.label_window.create_bottom_toolbar(), Qt.BottomToolBarArea)
            
        # Setup Confidence Dock (Right) using DockWrapper
        self.confidence_dock = DockWrapper("Confidence", "ConfidenceDock", self.confidence_window, self)
        
        # Setup Metadata Dock (Right, tabbed with Confidence) using DockWrapper
        self.metadata_dock = DockWrapper("Metadata", "MetaDataDock", self.metadata_window, self)

        if hasattr(self.metadata_window, 'create_action_toolbar'):
            self.metadata_dock.add_toolbar(self.metadata_window.create_action_toolbar())
        self.metadata_dock.add_toolbar_break()
        if hasattr(self.metadata_window, 'create_filter_toolbar'):
            self.metadata_dock.add_toolbar(self.metadata_window.create_filter_toolbar())
        if hasattr(self.metadata_window, 'create_bottom_toolbar'):
            self.metadata_dock.add_toolbar(self.metadata_window.create_bottom_toolbar(), Qt.BottomToolBarArea)

        # Setup Performance Dock (Right) using DockWrapper
        self.performance_dock = DockWrapper("Performance", "PerformanceDock", self.performance_window, self)

        # Setup Timer Dock (Left, below Labels) using DockWrapper
        self.timer_dock = DockWrapper("Timer", "TimerDock", self.timer_window, self)
                
        # Setup Annotation Gallery Dock (Bottom) using DockWrapper
        self.gallery_dock = DockWrapper("Gallery", "GalleryDock", self.annotation_viewer_window, self)
        
        if hasattr(self.annotation_viewer_window, 'create_top_toolbar'):
            self.gallery_dock.add_toolbar(self.annotation_viewer_window.create_top_toolbar())
        if hasattr(self.annotation_viewer_window, 'create_bottom_toolbar'):
            self.gallery_dock.add_toolbar(
                self.annotation_viewer_window.create_bottom_toolbar(),
                Qt.BottomToolBarArea)

        # Setup Embedding Viewer Dock (Bottom) using DockWrapper
        self.embeddings_dock = DockWrapper("Embeddings", "EmbeddingsDock", self.embedding_viewer_window, self)
        
        if hasattr(self.embedding_viewer_window, 'create_top_toolbar'):
            self.embeddings_dock.add_toolbar(self.embedding_viewer_window.create_top_toolbar())
        if hasattr(self.embedding_viewer_window, 'create_bottom_toolbar'):
            self.embeddings_dock.add_toolbar(self.embedding_viewer_window.create_bottom_toolbar(), Qt.BottomToolBarArea)

        # --------------------------------------------------
        # 3. Explicitly arrange the docks using PyQtADS
        # --------------------------------------------------

        # This mirrors Layout/factory_default.json, the layout restored on a
        # normal launch. It is what users see when that file is missing or
        # rejected, so the two are kept in step: three full-height columns --
        # Labels, the workspace, and the inspector stack.

        # 1. Workspace dock first: it anchors the middle column.
        annotation_area = self.dock_manager.addDockWidget(ads.TopDockWidgetArea, self.annotation_dock)

        # 2. Labels as the left column. Passing no target area adds it to the
        # container rather than splitting a neighbour, so it runs full height.
        label_area = self.dock_manager.addDockWidget(ads.LeftDockWidgetArea, self.labels_dock)

        # 3. Rasters opens the right column, also container-level, also full height.
        raster_area = self.dock_manager.addDockWidget(ads.RightDockWidgetArea, self.rasters_dock)

        # 4. Metadata below Rasters, with Confidence TABBED into it -- both
        # answer "what is this annotation?", so they share one tab group
        # rather than stacking. Metadata is the tab that opens.
        meta_area = self.dock_manager.addDockWidget(ads.BottomDockWidgetArea, self.metadata_dock, raster_area)
        conf_area = self.dock_manager.addDockWidget(ads.CenterDockWidgetArea, self.confidence_dock, meta_area)
        meta_area.setCurrentDockWidget(self.metadata_dock)

        # 5. Performance below that, with Timer tabbed alongside it.
        perf_area = self.dock_manager.addDockWidget(ads.BottomDockWidgetArea, self.performance_dock, meta_area)
        self.dock_manager.addDockWidget(ads.CenterDockWidgetArea, self.timer_dock, perf_area)

        # 6. Gallery below the workspace, with Embeddings to its LEFT so the
        # scatter plot sits beside the thumbnails it indexes, not past them.
        gallery_area = self.dock_manager.addDockWidget(ads.BottomDockWidgetArea, self.gallery_dock, annotation_area)
        embed_area = self.dock_manager.addDockWidget(ads.LeftDockWidgetArea, self.embeddings_dock, gallery_area)

        # 7. Proportions, taken from the same saved layout. setSplitterSizes
        # scales these against each splitter's real width, so they act as
        # ratios and survive a different screen size.
        try:
            self.dock_manager.setSplitterSizes(label_area, [316, 1722, 464])
            self.dock_manager.setSplitterSizes(annotation_area, [652, 651])
            self.dock_manager.setSplitterSizes(embed_area, [859, 858])
            self.dock_manager.setSplitterSizes(raster_area, [652, 651, 0])
        except Exception as e:
            # Cosmetic only, and the two supported ADS builds differ; equal
            # splits are a fine outcome next to failing to start.
            print(f"Could not apply default dock proportions: {e}")

        # 8. Performance and Timer are diagnostics: present in the Windows
        # menu, closed until asked for.
        self.performance_dock.toggleView(False)
        self.timer_dock.toggleView(False)

        # Populate the Windows menu with dock toggle actions
        dock_windows = [
            ("Annotation", self.annotation_dock, False),
            ("Rasters", self.rasters_dock, False),
            ("Labels", self.labels_dock, False),
            ("Confidence", self.confidence_dock, False),
            ("Metadata", self.metadata_dock, True),
            ("Gallery", self.gallery_dock, False),
            ("Embeddings", self.embeddings_dock, True),
            ("Performance", self.performance_dock, False),
            ("Timer", self.timer_dock, False),
        ]

        for dock_name, dock_widget, add_separator in dock_windows:
            action = QAction(dock_name, self, checkable=True)
            action.setChecked(dock_widget.isVisible())
            # Connect the action to toggle the dock visibility and sync the checkmark
            action.triggered.connect(lambda checked, dw=dock_widget, act=action: self._toggle_dock_and_sync_action(dw, act, checked))
            # Also update the action when the dock visibility changes (for external visibility changes)
            dock_widget.visibilityChanged.connect(lambda visible, act=action: act.setChecked(visible))
            self.windows_menu.addAction(action)
            self.dock_toggle_actions[dock_name] = action

            if add_separator:
                self.windows_menu.addSeparator()

        # Save action
        self.save_layout_action = QAction("Save", self)
        self.save_layout_action.triggered.connect(self.on_save_layout)
        self.layout_menu.addAction(self.save_layout_action)

        # Load submenu
        self.load_layout_menu = self.layout_menu.addMenu("Load")
        self.populate_load_layout_menu()

        # Reset action
        self.reset_layout_action = QAction("Reset", self)
        self.reset_layout_action.setToolTip("Restore the dock arrangement shipped with the application.")
        self.reset_layout_action.triggered.connect(self.reset_layout_to_factory)
        self.layout_menu.addAction(self.reset_layout_action)

        self.populate_scale_menu()
        
        # --------------------------------------------------
        # Restore layout from cache
        # --------------------------------------------------
        QtLayoutManager.restore_or_default(
            self.dock_manager,
            layout_name='default'
        )

        # A layout cached by an older version has no entry for a dock added
        # since, and ADS drops those rather than defaulting them.
        self._reattach_orphaned_docks()

        # Update menu checkmarks to match restored dock visibility
        for dock_name, dock_widget, _ in dock_windows:
            if dock_name in self.dock_toggle_actions:
                self.dock_toggle_actions[dock_name].setChecked(dock_widget.isVisible())

        # Thicken splitter handles now that the restored layout created them
        self._apply_dock_splitter_width()

        # --------------------------------------------------
        # Enable drag and drop
        # --------------------------------------------------
        self.setAcceptDrops(True)
        
        # --------------------------------------------------
        # Setup connections
        # --------------------------------------------------

        # ---------------------------------------------------------------------
        # Tool & toolbar synchronization
        # - Emit the chosen tool name (str) to the annotation window so it
        #   can activate the corresponding tool implementation.
        # - Keep the label window's internal "annotation count state" in sync
        #   with the active tool (some tools affect label counts UI).
        # - Ensure toolbar UI updates when the AnnotationWindow requests a
        #   tool change (two-way synchronization).
        # ---------------------------------------------------------------------
        self.toolChanged.connect(self.annotation_window.set_selected_tool)
        self.toolChanged.connect(self.label_window.update_annotation_count_state)
        self.annotation_window.toolChanged.connect(self.handle_tool_changed)

        # ---------------------------------------------------------------------
        # Label and annotation selection flows
        # - When AnnotationWindow reports a label was selected, forward that
        #   selection to the LabelWindow so its UI reflects the selection.
        # - Keep the label-window annotation counts updated when annotations
        #   are selected in the annotation canvas.
        # ---------------------------------------------------------------------
        self.annotation_window.labelSelected.connect(self.label_window.set_selected_label)
        self.annotation_window.annotationSelected.connect(self.label_window.update_annotation_count)

        # ---------------------------------------------------------------------
        # Annotation lifecycle -> Label/Viewer updates
        # - Update label tooltips whenever annotations are created/deleted.
        # - Notify gallery/embedding viewers about annotation creation,
        #   deletion, and modification so they can maintain their datasets.
        # ---------------------------------------------------------------------
        self.annotation_window.annotationCreated.connect(self.label_window.update_tooltips)
        self.annotation_window.annotationDeleted.connect(self.label_window.update_tooltips)
        # Also refresh label tooltips when an annotation's label changes.
        # Both signals use singleShot(0) so the tooltip rebuild (which iterates
        # all rasters × all labels) is deferred to the next event-loop iteration.
        # This means N rapid annotationLabelChanged emissions (e.g. from
        # classification inference) coalesce into at most one update_tooltips()
        # call per event-loop tick rather than running synchronously N times.
        self.annotation_window.annotationLabelChanged.connect(
            lambda *args: QTimer.singleShot(0, self.label_window.update_tooltips)
        )
        self.annotation_window.annotationsLabelsChanged.connect(
            lambda *args: QTimer.singleShot(0, self.label_window.update_tooltips)
        )

        self.annotation_window.annotationCreated.connect(self.annotation_viewer_window.on_annotation_created)
        self.annotation_window.annotationsCreated.connect(self.annotation_viewer_window.on_annotations_created)
        self.annotation_window.annotationDeleted.connect(self.annotation_viewer_window.on_annotation_deleted)
        self.annotation_window.annotationsDeleted.connect(self.annotation_viewer_window.on_annotations_deleted)
        self.annotation_window.annotationModified.connect(self.annotation_viewer_window.on_annotation_modified)

        self.annotation_window.annotationCreated.connect(self.embedding_viewer_window.on_annotation_created)
        self.annotation_window.annotationsCreated.connect(self.embedding_viewer_window.on_annotations_created)
        self.annotation_window.annotationDeleted.connect(self.embedding_viewer_window.on_annotation_deleted)
        self.annotation_window.annotationsDeleted.connect(self.embedding_viewer_window.on_annotations_deleted)
        self.annotation_window.annotationModified.connect(self.embedding_viewer_window.on_annotation_modified)
        
        # ---------------------------------------------------------------------
        # Annotation label changes -> update viewers
        # - When an annotation's label is changed, both gallery and embedding
        #   viewers need to update any cached label/display state.
        # ---------------------------------------------------------------------
        self.annotation_window.annotationLabelChanged.connect(
            self.annotation_viewer_window.on_annotation_label_changed)
        self.annotation_window.annotationLabelChanged.connect(
            self.embedding_viewer_window.on_annotation_label_changed)
        
        # Batch label changes
        self.annotation_window.annotationsLabelsChanged.connect(
            self.annotation_viewer_window.on_annotations_labels_changed)
        self.annotation_window.annotationsLabelsChanged.connect(
            self.embedding_viewer_window.on_annotations_labels_changed)
        
        # ---------------------------------------------------------------------
        # Annotation geometry changes -> update viewers
        # - When annotations are moved, resized, cut, merged, split, or have
        #   their geometry edited, viewers need to update accordingly.
        # ---------------------------------------------------------------------
        self.annotation_window.annotationMoved.connect(
            self.annotation_viewer_window.on_annotation_moved)
        self.annotation_window.annotationMoved.connect(
            self.embedding_viewer_window.on_annotation_moved)
        
        self.annotation_window.annotationGeometryEdited.connect(
            self.annotation_viewer_window.on_annotation_geometry_edited)
        self.annotation_window.annotationGeometryEdited.connect(
            self.embedding_viewer_window.on_annotation_geometry_edited)
        
        self.annotation_window.annotationCut.connect(
            self.annotation_viewer_window.on_annotation_cut)
        self.annotation_window.annotationCut.connect(
            self.embedding_viewer_window.on_annotation_cut)
        
        self.annotation_window.annotationsMerged.connect(
            self.annotation_viewer_window.on_annotations_merged)
        self.annotation_window.annotationsMerged.connect(
            self.embedding_viewer_window.on_annotations_merged)
        
        self.annotation_window.annotationSplit.connect(
            self.annotation_viewer_window.on_annotation_split)
        self.annotation_window.annotationSplit.connect(
            self.embedding_viewer_window.on_annotation_split)
        
        # ---------------------------------------------------------------------
        # NOTE: Selection synchronization across AnnotationWindow, Viewer
        # Windows and Embedding viewer is handled centrally by
        # SelectionManager (registered earlier). Do not duplicate selection
        # syncing here to avoid inconsistent state.
        # ---------------------------------------------------------------------

        # ---------------------------------------------------------------------
        # Filter -> embedding working set
        # - When the annotation gallery emits a filtered set of annotations,
        #   update the embedding viewer's working set so embeddings reflect
        #   the current gallery filter.
        # ---------------------------------------------------------------------

        try:
            for dialog in (
                self.classify_deploy_model_dialog,
                self.detect_deploy_model_dialog,
                self.segment_deploy_model_dialog,
                self.semantic_deploy_model_dialog,
            ):
                if hasattr(dialog, 'model_state_changed'):
                    dialog.model_state_changed.connect(self.embedding_viewer_window.refresh_model_options)
        except Exception:
            pass

        # Keep the BatchInferenceDialog updated when image highlights change
        try:
            # Connect the table-model highlight change signal to update the dialog's highlighted list
            self.image_window.table_model.rowsChanged.connect(
                lambda: self.batch_inference_dialog.update_highlighted_images(
                    self.image_window.table_model.get_highlighted_paths()
                )
            )
        except Exception:
            # If connection fails for some reason, continue without breaking startup
            pass


        self.annotation_viewer_window.annotations_filtered.connect(
            self.embedding_viewer_window.set_working_set)

        # ---------------------------------------------------------------------
        # LabelWindow -> AnnotationWindow flows
        # - Selecting a label in the LabelWindow should change the selected
        #   label in the AnnotationWindow (affects subsequent annotations).
        # - Changing label transparency in the LabelWindow should update
        #   the annotation visualization in the AnnotationWindow.
        # ---------------------------------------------------------------------
        self.label_window.labelSelected.connect(self.annotation_window.set_selected_label)
        self.label_window.transparencyChanged.connect(self.annotation_window.update_label_transparency)

        # ---------------------------------------------------------------------
        # Image-related signals
        # - When the active image selection changes, tell the AnnotationWindow
        #   to update its current image path & state.
        # - When images change, perform higher-level cleanup (e.g. cancel SAM
        #   or YOLOE working areas) via handle_image_changed().
        # ---------------------------------------------------------------------
        self.image_window.imageSelected.connect(self.annotation_window.update_current_image_path)
        self.image_window.imageChanged.connect(self.handle_image_changed)

        # ---------------------------------------------------------------------
        # Z-channel handling
        # - If a Z channel is removed from an image, let the AnnotationWindow
        #   update its status and clear any Z visualizations it was showing.
        # ---------------------------------------------------------------------
        self.image_window.zChannelRemoved.connect(self.annotation_window.on_z_channel_removed)
        self.image_window.zChannelRemoved.connect(self.annotation_window.clear_z_channel_visualization)

        # ---------------------------------------------------------------------
        # Image loaded handlers
        # - When a new image is loaded, several viewers need to refresh or
        #   re-check state (z-channel, gallery filters, embedding context).
        # - Also close any image-specific dialogs/tools that shouldn't persist
        #   across images (patch sampling, scale dialogs, etc.).
        # ---------------------------------------------------------------------
        self.image_window.imageLoaded.connect(self.annotation_window.on_image_loaded_check_z_channel)
        self.image_window.imageLoaded.connect(self.update_area_threshold_label)
        self.image_window.imageLoaded.connect(self.schedule_area_ticks)
        try:
            self.annotation_window.scale_unit_dropdown.currentTextChanged.connect(
                self.update_area_threshold_label)
        except Exception:
            pass
        self.annotation_window.annotationSelectionChanged.connect(self.schedule_area_ticks)
        self.image_window.imageLoaded.connect(self.annotation_viewer_window.on_image_loaded)
        self.image_window.imageLoaded.connect(self.embedding_viewer_window.on_image_loaded)
        self.annotation_window.imageLoaded.connect(self.close_image_specific_dialogs)
        
        # --------------------------------------------------
        # Setup global event filter for shortcuts
        # --------------------------------------------------
        self.global_event_filter = GlobalEventFilter(self)
        QApplication.instance().installEventFilter(self.global_event_filter)

        # --------------------------------------------------
        # Version label, pinned to the far right of the status bar
        # --------------------------------------------------
        # A permanent widget, so it stays put while temporary status messages come and go
        self.version_label = QLabel(f"v{self.version}")
        self.version_label.setToolTip(f"CoralNet-Toolbox version {self.version}")
        self.version_label.setStyleSheet("color: #8892b0; margin-right: 4px;")

        # --------------------------------------------------
        # Selection readout, pinned left of the version label
        # --------------------------------------------------
        # Selecting more than one annotation clears the Label Window highlight
        # and the ConfidenceWindow display, and put nothing in their place --
        # so the only way to know how much was caught by a rubber band was to
        # count it on screen. A permanent widget rather than showMessage(), so
        # transient tool messages can come and go without erasing it.
        self.selection_label = QLabel("")
        self.selection_label.setStyleSheet("color: #c9d1e8; margin-right: 12px;")
        self.status_bar.addPermanentWidget(self.selection_label)
        self.status_bar.addPermanentWidget(self.version_label)
        self.annotation_window.annotationSelectionChanged.connect(self.update_selection_status)

        # --------------------------------------------------
        # Tool instructions, as the status bar's resting state
        # --------------------------------------------------
        # The active tool posts its hint with no timeout, so it is what the bar
        # says whenever nothing more pressing is being said. Everything else --
        # an outcome message, an operation's progress line -- is timed, and Qt
        # emits messageChanged("") the moment one expires, which is where the
        # hint goes back up. The flag keeps our own posts out of that handler.
        self._restoring_tool_hint = False
        self._tool_hint_text = ""
        self.status_bar.messageChanged.connect(self.on_status_message_changed)

        # --------------------------------------------------
        # Check for updates on opening
        # --------------------------------------------------
        self.open_check_for_updates_dialog(on_open=True)

        # Flash a success message for 3 seconds
        self.status_bar.showMessage("Ready!", 3000)
        
        # Process events
        QApplication.processEvents()
        
    def update_selection_status(self, annotation_ids):
        """Summarise the current selection in the status bar."""
        try:
            ids = list(annotation_ids or [])
            if not ids:
                self.selection_label.setText("")
                self.selection_label.setToolTip("")
                return

            annotations_dict = self.annotation_window.annotations_dict
            annotations = [annotations_dict[i] for i in ids if i in annotations_dict]
            labels = {a.label.short_label_code for a in annotations if a.label}

            if len(ids) == 1 and annotations:
                annotation = annotations[0]
                shape = type(annotation).__name__.replace("Annotation", "")
                text = f"1 selected · {annotation.label.short_label_code} · {shape}"
            else:
                plural = "label" if len(labels) == 1 else "labels"
                text = f"{len(ids)} selected · {len(labels)} {plural}"

            self.selection_label.setText(text)
            self.selection_label.setToolTip(", ".join(sorted(labels)) if labels else "")
        except Exception:
            # A status readout must never be the reason a selection fails.
            pass

    def active_tool_hint(self):
        """What the active tool wants the status bar to say, or None.

        Asked for again rather than remembered, because a hint describes the
        tool's current state -- how many prompts are placed, whether a work area
        is open -- and that changes without the status bar being touched.
        """
        try:
            name = self.annotation_window.selected_tool
            tool = self.annotation_window.tools.get(name) if name else None
            if tool is None or not getattr(tool, 'active', False):
                return None
            return tool.status_hint()
        except Exception:
            return None

    def show_tool_hint(self, message=None):
        """Put a tool hint up with no timeout, as the bar's resting state.

        Called by Tool.report_state with the hint it just built, and by the
        messageChanged handler with nothing, which asks the active tool afresh.
        """
        if message is None:
            message = self.active_tool_hint()
        if not message:
            return
        self._restoring_tool_hint = True
        try:
            self.status_bar.showMessage(message, 0)
            self._tool_hint_text = message
        except Exception:
            pass
        finally:
            self._restoring_tool_hint = False

    def clear_tool_hint(self):
        """Take a hint down, because the tool that posted it is deactivating.

        Without this an untimed hint would outlive its tool -- the next tool
        posts its own on activation, but switching to no tool at all would leave
        the old instructions sitting there.

        Only the hint itself is cleared. A tool can be switched while something
        else is on the bar -- an operation's summary, an error -- and that
        message is not this method's to take away.
        """
        try:
            if self.status_bar.currentMessage() != self._tool_hint_text:
                self._tool_hint_text = ""
                return
        except Exception:
            return

        self._tool_hint_text = ""
        self._restoring_tool_hint = True
        try:
            self.status_bar.clearMessage()
        except Exception:
            pass
        finally:
            self._restoring_tool_hint = False

    def on_status_message_changed(self, message):
        """Bring the tool hint back as soon as a timed message clears."""
        if message or self._restoring_tool_hint:
            return
        self.show_tool_hint()

    @property
    def status_bar(self):
        """
        Alias for the native QMainWindow status bar. 
        Creates it automatically on the first call if it doesn't exist.
        """
        return self.statusBar()
    
    # --- Backwards Compatibility Aliases for Tools ---
    
    @property
    def current_unit_scale(self):
        if not hasattr(self, 'annotation_window') or self.annotation_window is None:
            return None
        return self.annotation_window.current_unit_scale
        
    @property
    def current_unit_z(self):
        if not hasattr(self, 'annotation_window') or self.annotation_window is None:
            return None
        return self.annotation_window.current_unit_z
        
    def get_transparency_value(self):
        if not hasattr(self, 'annotation_window') or self.annotation_window is None:
            return None
        return self.annotation_window.transparency_slider.value()

    def _toggle_dock_and_sync_action(self, dock_widget, action, checked):
        """Toggle dock visibility and immediately sync the action's checkmark."""
        dock_widget.toggleView(checked)
        # Update action checkmark to match the dock's actual visibility
        action.setChecked(dock_widget.isVisible())

    def get_loaded_yolo_models(self):
        """Return the currently loaded YOLO deploy models."""
        loaded_models = []
        dialog_specs = (
            ('classify', 'Classify', 'classify_deploy_model_dialog'),
            ('detect', 'Detect', 'detect_deploy_model_dialog'),
            ('segment', 'Segment', 'segment_deploy_model_dialog'),
            ('semantic', 'Semantic', 'semantic_deploy_model_dialog'),
        )

        for dialog_key, label, dialog_attr in dialog_specs:
            dialog = getattr(self, dialog_attr, None)
            if dialog is None:
                continue

            model = getattr(dialog, 'loaded_model', None)
            model_path = getattr(dialog, 'model_path', None)
            if model is None or not model_path:
                continue

            normalized_model_path = os.path.normcase(os.path.abspath(model_path))
            loaded_models.append({
                'dialog_key': dialog_key,
                'dialog_label': label,
                'display_name': label,
                'task': getattr(dialog, 'task', ''),
                'model_path': model_path,
                'normalized_model_path': normalized_model_path,
                'model': model,
                'dialog': dialog,
                'source_key': f'{LIVE_YOLO_MODEL_PREFIX}{dialog_key}::{getattr(dialog, "task", "")}::{normalized_model_path}',
            })

        return loaded_models

    # Redirect widget references for ScaleTool, ZImportDialog, etc.
    @property
    def scale_unit_dropdown(self):
        if not hasattr(self, 'annotation_window') or self.annotation_window is None:
            return None
        return self.annotation_window.scale_unit_dropdown

    @property
    def colormap_dropdown(self):
        if not hasattr(self, 'annotation_window') or self.annotation_window is None:
            return None
        return self.annotation_window.colormap_dropdown

    @property
    def colormap_opacity_slider(self):
        if not hasattr(self, 'annotation_window') or self.annotation_window is None:
            return None
        return self.annotation_window.colormap_opacity_slider
            
    def update_project_label(self):
        """Update the project label in the status bar"""

        text = f"CoralNet-Toolbox v{self.version} "
        if self.current_project_path:
            text += f"[Project: {self.current_project_path}]"

        # Update the window title
        self.setWindowTitle(text)
    
    def get_max_detections(self):
        """Get the current max detections value"""
        return self.max_detections
    
    def update_max_detections(self, value):
        """Update the max detections value"""
        if self.max_detections != value:
            self.max_detections = value
            self.max_detections_spinbox.setValue(self.max_detections)
            self.maxDetectionsChanged.emit(value)
        
    def get_uncertainty_thresh(self):
        """Get the current uncertainty threshold value"""
        return self.uncertainty_thresh

    def update_uncertainty_thresh(self, value):
        """Update the uncertainty threshold value"""
        if self.uncertainty_thresh != value:
            self.uncertainty_thresh = value
            self.uncertainty_thresh_slider.setValue(int(round(value * 100)))  # round, not truncate: int(0.29 * 100) is 28
            self.uncertaintyChanged.emit(value)

    def update_uncertainty_label(self, value):
        """Update uncertainty threshold label when slider value changes"""
        self.uncertainty_thresh = value / 100.0  # Convert from 0-100 to 0-1
        self.uncertainty_value_label.setText(f"{self.uncertainty_thresh:.2f}")
        self.update_uncertainty_thresh(self.uncertainty_thresh)

    def get_iou_thresh(self):
        """Get the current IoU threshold value"""
        return self.iou_thresh

    def update_iou_thresh(self, value):
        """Update the IoU threshold value"""
        if self.iou_thresh != value:
            self.iou_thresh = value
            self.iou_thresh_slider.setValue(int(value * 100))  # Convert to slider range (0-100)
            self.iouChanged.emit(value)

    def update_iou_label(self, value):
        """Update IoU threshold label when slider value changes"""
        self.iou_thresh = value / 100.0  # Convert from 0-100 to 0-1
        self.iou_value_label.setText(f"{self.iou_thresh:.2f}")
        self.update_iou_thresh(self.iou_thresh)

    def get_area_thresh(self):
        """Get the current area threshold values"""
        return self.area_thresh_min, self.area_thresh_max

    def get_area_thresh_min(self):
        """Get the current minimum area threshold value"""
        return self.area_thresh_min

    def get_area_thresh_max(self):
        """Get the current maximum area threshold value"""
        return self.area_thresh_max

    def get_area_thresh_mode(self):
        """Get the unit the area threshold is expressed in"""
        return self.area_thresh_mode

    def update_area_thresh_mode(self, mode):
        """Switch the area threshold between an image share and a real-world area.

        The bounds are carried across so the physical size the user had chosen
        survives the switch, using the open raster's scale to bridge the two.
        """
        if not mode or mode == self.area_thresh_mode:
            return

        image_area, m2_per_px = current_raster_metrics(self)
        self.area_thresh_min, self.area_thresh_max = convert_area_bounds(
            self.area_thresh_min, self.area_thresh_max,
            self.area_thresh_mode, mode, image_area, m2_per_px)
        self.area_thresh_mode = mode

        self.area_mode_combo.blockSignals(True)
        self.area_mode_combo.setCurrentIndex(max(0, self.area_mode_combo.findData(mode)))
        self.area_mode_combo.blockSignals(False)

        self._sync_area_sliders()
        self.push_area_threshold_status()
        # Tick positions are relative to the unit, so they all move on a switch.
        self.schedule_area_ticks()
        self.areaModeChanged.emit(mode)
        self.areaChanged.emit(self.area_thresh_min, self.area_thresh_max)

    def _sync_area_sliders(self):
        """Re-seed the area sliders and label from the active mode and values."""
        tick = area_slider_tick(self.area_thresh_mode)
        for slider, value in ((self.area_threshold_min_slider, self.area_thresh_min),
                              (self.area_threshold_max_slider, self.area_thresh_max)):
            slider.blockSignals(True)
            slider.setTickInterval(tick)
            slider.setValue(area_value_to_slider(value, self.area_thresh_mode))
            slider.blockSignals(False)
        self.update_area_threshold_label()

    def update_area_thresh(self, min_val, max_val):
        """Update the area threshold values"""
        if self.area_thresh_min != min_val or self.area_thresh_max != max_val:
            self.area_thresh_min = min_val
            self.area_thresh_max = max_val
            # _sync_area_sliders blocks signals while writing them: the log
            # mapping does not round-trip exactly, so an echoed valueChanged
            # would re-enter with a slightly different value and emit
            # areaChanged a second time.
            self._sync_area_sliders()
            self.areaChanged.emit(min_val, max_val)

    def update_area_label(self):
        """Handle changes to area threshold range slider"""
        min_val = self.area_threshold_min_slider.value()
        max_val = self.area_threshold_max_slider.value()
        if min_val > max_val:
            min_val = max_val
            self.area_threshold_min_slider.setValue(min_val)
        # Hand the new pair to update_area_thresh rather than storing it here
        # first: that method's guard compares the incoming values against the
        # stored ones, so pre-assigning made it a no-op and areaChanged never
        # reached the dialogs - their sliders kept filtering on the old bounds
        # until some other change (a unit switch) emitted the signal for real.
        self.update_area_thresh(area_slider_to_value(min_val, self.area_thresh_mode),
                                area_slider_to_value(max_val, self.area_thresh_mode))
        self.update_area_threshold_label()
        self.push_area_threshold_status()

    def update_area_threshold_label(self, *args):
        """Redraw the area range label for the raster currently on display.

        Also connected to imageLoaded: the pixel bounds scale with the image and
        the real-world bounds exist only for a scaled raster, so the label goes
        stale on navigation unless it is recomputed there too.
        """
        image_area, m2_per_px = current_raster_metrics(self)
        self.area_threshold_label.setText(
            format_area_label(self.area_thresh_min, self.area_thresh_max,
                              image_area, m2_per_px, self.area_thresh_mode,
                              current_area_unit(self)))
        set_area_mode_availability(getattr(self, 'area_mode_combo', None), m2_per_px)

    def schedule_area_ticks(self, *args):
        """Queue a tick refresh, coalescing a burst of selection changes."""
        timer = getattr(self, 'area_tick_timer', None)
        if timer is not None:
            timer.start()

    def refresh_area_ticks(self):
        """Mark where the selected annotations' areas fall on the area sliders.

        Both sliders get the same marks: the pair brackets one range, so seeing
        the whole population against each handle is what makes the bracket
        legible.
        """
        if not hasattr(self, 'area_threshold_min_slider'):
            return

        try:
            annotations = list(self.annotation_window.selected_annotations)
        except Exception:
            annotations = []

        image_area, m2_per_px = current_raster_metrics(self)
        ticks = area_ticks_for_annotations(annotations, self.area_thresh_mode,
                                           image_area, m2_per_px)

        self.area_threshold_min_slider.set_area_ticks(ticks)
        self.area_threshold_max_slider.set_area_ticks(ticks)

        # Kept so push_area_threshold_status can say how many the handles cut,
        # along with the selection size the marks were sampled from.
        self._area_ticks = ticks
        self._area_ticks_total = len(annotations)

    def push_area_threshold_status(self):
        """Report the full area reading in the status bar.

        The panel beside the sliders only has room for the bounds themselves, so
        the equivalent in pixels or real-world units is delivered here instead.
        Fired by deliberate changes only - a slider move or a unit switch - so
        that navigating between images does not spam the status bar.
        """
        try:
            image_area, m2_per_px = current_raster_metrics(self)
            try:
                selected_count = len(self.annotation_window.selected_annotations)
            except Exception:
                selected_count = 0

            # Which of them the handles exclude, read off the marks already
            # drawn. None when the areas could not be placed at all.
            ticks = getattr(self, '_area_ticks', None)
            if ticks:
                filtered_count = count_area_ticks_outside(
                    ticks,
                    self.area_threshold_min_slider.value(),
                    self.area_threshold_max_slider.value(),
                    getattr(self, '_area_ticks_total', selected_count))
            else:
                filtered_count = None

            self.status_bar.showMessage(
                format_area_status(self.area_thresh_min, self.area_thresh_max,
                                   image_area, m2_per_px, self.area_thresh_mode,
                                   current_area_unit(self), selected_count,
                                   filtered_count),
                AREA_STATUS_TIMEOUT_MS)
        except Exception:
            pass

    def get_boundary_tolerance(self):
        """Get whether detections on boundaries should be kept"""
        return self.boundary_tolerance

    def update_boundary_tolerance(self, value):
        """Update the boundary detection handling mode"""
        if isinstance(value, bool):
            keep_boundary_detections = value
        else:
            keep_boundary_detections = int(value) == 0

        if self.boundary_tolerance != keep_boundary_detections:
            self.boundary_tolerance = keep_boundary_detections
            if hasattr(self, 'boundary_tolerance_combo'):
                self.boundary_tolerance_combo.blockSignals(True)
                self.boundary_tolerance_combo.setCurrentIndex(0 if keep_boundary_detections else 1)
                self.boundary_tolerance_combo.blockSignals(False)
            self.boundaryToleranceChanged.emit(keep_boundary_detections)

    def showEvent(self, event):
        """Show the main window maximized."""
        super().showEvent(event)
        self.showMaximized()

    def closeEvent(self, event):
        """Ensure special windows (explorer) and Performance Window are closed when the main window closes."""
        
        # Save layout configuration before closing
        if hasattr(self, 'dock_manager'):
            QtLayoutManager.save_and_close(self.dock_manager, layout_name='default')


        # Stop the performance monitor worker explicitly; it may be embedded in a dock,
        # so its own closeEvent is not guaranteed to run during application shutdown.
        if hasattr(self, 'performance_window') and self.performance_window:
            try:
                if hasattr(self.performance_window, 'worker') and self.performance_window.worker:
                    self.performance_window.worker.stop(wait=True)
            except Exception:
                pass

        # Stop timer threads properly
        if hasattr(self, 'timer_window') and self.timer_window:
            self.timer_window.stop_threads()
            
        super().closeEvent(event)

    def changeEvent(self, event):
        """Handle window state changes (minimize, maximize, restore)."""
        super().changeEvent(event)
        if (event.type() == QEvent.WindowStateChange):
            if self.windowState() & Qt.WindowMinimized:
                # Allow minimizing
                pass
            elif self.windowState() & Qt.WindowMaximized:
                # Window is maximized, do nothing
                pass
            else:
                # Restore to normal state
                pass  # Do nothing, let the OS handle the restore

    def dragEnterEvent(self, event):
        """Handle drag enter event for drag-and-drop."""
        self.untoggle_all_tools()

        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            file_names = [url.toLocalFile() for url in urls if url.isLocalFile()]

            # Accept if any of the files is a project file (.json or .bin)
            lower_names = [fn.lower() for fn in file_names]
            if any(fn.endswith(('.json', '.bin')) for fn in lower_names):
                event.acceptProposedAction()
            else:
                # Route video files to the video importer if present
                video_exts = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
                if any(fn.endswith(video_exts) for fn in lower_names):
                    if hasattr(self, 'import_videos') and self.import_videos:
                        self.import_videos.dragEnterEvent(event)
                    else:
                        event.ignore()
                else:
                    self.import_images.dragEnterEvent(event)

    def dropEvent(self, event):
        """Handle drop event for drag-and-drop."""
        self.untoggle_all_tools()

        urls = event.mimeData().urls()
        file_names = [url.toLocalFile() for url in urls if url.isLocalFile()]

        if file_names:
            # Check if a single project file (.json or .bin) was dropped
            lower_names = [fn.lower() for fn in file_names]

            if len(file_names) == 1 and lower_names[0].endswith(('.json', '.bin')):
                # Open as a project file
                path = file_names[0]
                self.open_project_dialog.file_path_edit.setText(path)
                self.open_project_dialog.load_selected_project()
                self.current_project_path = self.open_project_dialog.current_project_path
                self.update_project_label()
            else:
                # If any dropped file is a video, route to ImportVideos
                video_exts = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
                if any(fn.endswith(video_exts) for fn in lower_names):
                    if hasattr(self, 'import_videos') and self.import_videos:
                        self.import_videos.dropEvent(event)
                    else:
                        event.ignore()
                else:
                    # Handle as image imports
                    self.import_images.dropEvent(event)

    def dragMoveEvent(self, event):
        """Handle drag move event for drag-and-drop."""
        self.untoggle_all_tools()

        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            file_names = [url.toLocalFile() for url in urls if url.isLocalFile()]

            # Accept if any of the files is a project file (.json or .bin)
            lower_names = [fn.lower() for fn in file_names]

            if any(fn.endswith(('.json', '.bin')) for fn in lower_names):
                event.acceptProposedAction()
            else:
                # Route video drags to ImportVideos when applicable
                video_exts = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
                if any(fn.endswith(video_exts) for fn in lower_names):
                    if hasattr(self, 'import_videos') and self.import_videos:
                        self.import_videos.dragMoveEvent(event)
                    else:
                        event.ignore()
                else:
                    self.import_images.dragMoveEvent(event)
                
    def switch_back_to_tool(self):
        """Ctrl+Alt: switch to Select, or from Select back to an annotation tool.

        From Select this returns to the tool that was left for it, unless that
        tool could not have made the selected annotation; then it picks the tool
        for the annotation's type.
        """
        # Get the currently selected tool from AnnotationWindow
        selected_tool = self.annotation_window.get_selected_tool()
        
        # Semantic-specific annotation tools toggle
        if selected_tool == 'brush':
            self.choose_specific_tool('erase')
            return
        elif selected_tool == 'erase':
            self.choose_specific_tool('brush')
            return
        elif selected_tool == 'fill':
            self.choose_specific_tool('brush')
            return
        elif selected_tool == 'dropper':
            self.choose_specific_tool('brush')
            return
                
        if selected_tool != "select":
            self.choose_specific_tool("select")
            return

        # Get the currently selected annotation type
        annotation_type = self.annotation_window.get_selected_annotation_type()
        annotation_type = annotation_type.__name__ if annotation_type is not None else None

        # Go back to the tool that was given up for Select when it could have
        # made the selected annotation, or when there is no single annotation to
        # go by. Choosing by type alone sent a SAM user to the Polygon tool,
        # whose crosshair looks the same but which has no work area, so Space
        # appeared to do nothing.
        previous_tool = self.annotation_window.tool_before_select
        previous_outputs = self.TOOL_OUTPUT_TYPES.get(previous_tool)
        # Video mode disables some of them; the toolbar button says which
        previous_action = getattr(self, f"{previous_tool}_tool_action", None)
        if previous_outputs and previous_action is not None and previous_action.isEnabled() and \
                (annotation_type is None or annotation_type in previous_outputs):
            self.choose_specific_tool(previous_tool)
            return

        if annotation_type is None:
            return

        if annotation_type == "PatchAnnotation":
            self.choose_specific_tool("patch")
        elif annotation_type == "RectangleAnnotation":
            self.choose_specific_tool("rectangle")
        elif annotation_type == "PolygonAnnotation":
            self.choose_specific_tool("polygon")
        elif annotation_type == "MultiPolygonAnnotation":
            self.choose_specific_tool("polygon")
        else:
            # Multiple annotations selected
            pass
        
    def choose_specific_tool(self, tool, preserve_selection=False):
        """Choose a specific tool based on the provided tool name.
        
        Args:
            tool: The tool name to activate.
            preserve_selection: If True, existing selections will be preserved during tool switch.
        """
        # Update button states to reflect the new tool
        self.handle_tool_changed(tool)
        
        # Set the tool in the annotation window
        self.annotation_window.set_selected_tool(tool, preserve_selection=preserve_selection)

    def toggle_tool(self, state):
        """Toggle the selected tool and emit the toolChanged signal."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Image Not Loaded",
                                "Please load an image before using the tools.")
            self.untoggle_all_tools()
            return

        # Unlock the label lock
        self.label_window.unlock_label_lock()

        action = self.sender()
        if action == self.select_tool_action:
            if state:
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("select")
            else:
                self.toolChanged.emit(None)

        elif action == self.patch_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("patch")
            else:
                self.toolChanged.emit(None)

        elif action == self.rectangle_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("rectangle")
            else:
                self.toolChanged.emit(None)

        elif action == self.polygon_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("polygon")
            else:
                self.toolChanged.emit(None)
                
        elif action == self.brush_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("brush")
            else:
                self.toolChanged.emit(None)

        elif action == self.erase_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("erase")
            else:
                self.toolChanged.emit(None)

        elif action == self.dropper_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("dropper")
            else:
                self.toolChanged.emit(None)

        elif action == self.fill_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("fill")
            else:
                self.toolChanged.emit(None)

        elif action == self.sam_tool_action:
            if not self.sam_deploy_predictor_dialog.loaded_model:
                self.sam_tool_action.setChecked(False)
                QMessageBox.warning(self,
                                    "SAM Deploy Predictor",
                                    "You must deploy a Predictor before using the SAM tool.")
                return
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("sam")
            else:
                self.toolChanged.emit(None)

        elif action == self.see_anything_tool_action:
            if not self.see_anything_deploy_predictor_dialog.loaded_model:
                self.see_anything_tool_action.setChecked(False)
                QMessageBox.warning(self,
                                    "See Anything (YOLOE)",
                                    "You must deploy a Predictor before using See Anything tool.")
                return
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("see_anything")
            else:
                self.toolChanged.emit(None)

        elif action == self.work_area_tool_action:
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.feature_tool_action.setChecked(False)

                self.toolChanged.emit("work_area")
            else:
                self.toolChanged.emit(None)

        elif action == self.feature_tool_action:
            if not getattr(self.feature_deploy_model_dialog, 'loaded_model', None):
                self.feature_tool_action.setChecked(False)
                QMessageBox.warning(self,
                                    "Feature Extractor",
                                    "You must deploy a model before using the Feature Selector tool.")
                return
            if state:
                self.select_tool_action.setChecked(False)
                self.patch_tool_action.setChecked(False)
                self.rectangle_tool_action.setChecked(False)
                self.polygon_tool_action.setChecked(False)
                self.brush_tool_action.setChecked(False)
                self.erase_tool_action.setChecked(False)
                self.dropper_tool_action.setChecked(False)
                self.fill_tool_action.setChecked(False)
                self.sam_tool_action.setChecked(False)
                self.see_anything_tool_action.setChecked(False)
                self.work_area_tool_action.setChecked(False)

                # 2D: activate the FeatureSelectTool in the annotation window.
                self.toolChanged.emit("feature_select")
            else:
                self.toolChanged.emit(None)

    def untoggle_all_tools(self):
        """Untoggle all tool actions and unlock the label lock."""
        # Unlock the label lock
        self.label_window.unlock_label_lock()

        # Untoggle all tools
        self.select_tool_action.setChecked(False)
        self.patch_tool_action.setChecked(False)
        self.rectangle_tool_action.setChecked(False)
        self.polygon_tool_action.setChecked(False)
        self.brush_tool_action.setChecked(False)
        self.erase_tool_action.setChecked(False)
        self.dropper_tool_action.setChecked(False)
        self.fill_tool_action.setChecked(False)
        self.sam_tool_action.setChecked(False)
        self.see_anything_tool_action.setChecked(False)
        self.work_area_tool_action.setChecked(False)
        self.feature_tool_action.setChecked(False)

        # Emit to reset the tool
        self.toolChanged.emit(None)

    def set_video_playback_tools_enabled(self, enabled: bool):
        """Enable or disable tools that are incompatible with live video playback."""
        # Disable all, for now
        video_locked_actions = [
            self.select_tool_action,
            self.patch_tool_action,
            self.rectangle_tool_action,
            self.polygon_tool_action,
            self.brush_tool_action,
            self.fill_tool_action,
            self.dropper_tool_action,
            self.erase_tool_action,
            self.sam_tool_action,
            self.see_anything_tool_action,
            self.work_area_tool_action,
        ]
        for action in video_locked_actions:
            action.setEnabled(enabled)
        if not enabled:
            # Untoggle any of these tools that are currently active
            needs_reset = any(a.isChecked() for a in video_locked_actions) or self.feature_tool_action.isChecked()
            for action in video_locked_actions:
                action.setChecked(False)
            self.feature_tool_action.setChecked(False)
            if needs_reset:
                self.toolChanged.emit(None)

    def handle_tool_changed(self, tool):
        """Update the toolbar UI to reflect the currently selected tool."""
        # Unlock the label lock
        self.label_window.unlock_label_lock()

        if tool == "select":
            self.select_tool_action.setChecked(True)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "patch":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(True)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "rectangle":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(True)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "polygon":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(True)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "brush":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(True)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "erase":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(True)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "dropper":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(True)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "fill":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(True)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "sam":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(True)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "see_anything":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(True)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

        elif tool == "work_area":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(True)
            self.feature_tool_action.setChecked(False)
            
        elif tool == "scale":
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)
                    
        elif tool == "patch_sampling":
            # Patch Sampling has no toolbar button - uncheck all toolbar buttons
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)
            
        else:
            self.select_tool_action.setChecked(False)
            self.patch_tool_action.setChecked(False)
            self.rectangle_tool_action.setChecked(False)
            self.polygon_tool_action.setChecked(False)
            self.brush_tool_action.setChecked(False)
            self.erase_tool_action.setChecked(False)
            self.dropper_tool_action.setChecked(False)
            self.fill_tool_action.setChecked(False)
            self.sam_tool_action.setChecked(False)
            self.see_anything_tool_action.setChecked(False)
            self.work_area_tool_action.setChecked(False)
            self.feature_tool_action.setChecked(False)

    def get_available_devices(self):
        """Get a list of available devices for PyTorch."""
        devices = ['cpu',]
        if torch.backends.mps.is_available():
            devices.append('mps')
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                devices.append(f'cuda:{i}')
        return devices

    def toggle_device(self):
        """Open a dialog to select the device and update the icon and tooltip accordingly."""
        dialog = DeviceSelectionDialog(self.devices, self)
        if dialog.exec_() == QDialog.Accepted:
            self.selected_devices = dialog.selected_devices

            if not self.selected_devices:
                return

            # Convert the string to multi-CUDA format: "cuda:0,1,2"
            if len(self.selected_devices) == 1:
                self.device = self.selected_devices[0]
            else:
                # Get only the numerical values for cuda
                cuda_devices = [re.search(r'\d+', device).group() for device in self.selected_devices]
                self.device = f"{','.join(cuda_devices)} "

            # Update the icon and tooltip
            if self.device.startswith('cuda'):
                if len(self.selected_devices) == 1:
                    if self.device == 'cuda:0':
                        device_icon = self.rabbit_icon
                    else:
                        # Use a different icon for other CUDA devices
                        device_icon = self.rabbit_icon
                    device_tooltip = self.device
                else:
                    # Use a different icon for multiple devices
                    device_icon = self.rocket_icon
                    device_tooltip = f"Multiple CUDA Devices: {self.selected_devices}"

            elif self.device == 'mps':
                device_icon = self.apple_icon
                device_tooltip = 'mps'
            else:
                device_icon = self.turtle_icon
                device_tooltip = 'cpu'

            self.device_tool_action.setIcon(device_icon)
            self.device_tool_action.setToolTip(device_tooltip)
            
    def open_new_project(self):
        """Confirm user wants to create a new project before closing window."""
        reply = QMessageBox.question(self, "New Project",
                                     "Are you sure you want to create a new project?\n\n"
                                     "All unsaved data will be deleted.",
                                     QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)

        if reply == QMessageBox.Yes:
            
            app = QApplication.instance()
            app.setQuitOnLastWindowClosed(False)
            
            self.close()  # This cleans up the current window
            new_window = MainWindow(self.version)
            new_window.show()

            app.setQuitOnLastWindowClosed(True)

    def open_open_project_dialog(self):
        """Open the Open Project dialog to select a project directory"""
        try:
            self.untoggle_all_tools()
            self.open_project_dialog.exec_()

            # Update the current project path
            path = self.open_project_dialog.get_project_path()
            if path:
                self.current_project_path = path
                self.update_project_label()

        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_save_project_dialog(self):
        """Open the Save Project dialog to select a project directory"""
        try:
            self.untoggle_all_tools()
            self.save_project_dialog.exec_()

            # Update the current project path
            path = self.save_project_dialog.get_project_path()
            if path:
                self.current_project_path = path
                self.update_project_label()

        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def save_project_as(self):
        """Save the project data to a new directory"""
        if self.current_project_path == "":
            self.open_save_project_dialog()
        else:
            self.save_project_dialog.save_project_data(self.current_project_path)

    # TODO update IO classes to have dialogs
    def open_import_frames_dialog(self):
        """Open the Extract Frames dialog to extract frames into the project"""
        try:
            self.untoggle_all_tools()
            self.import_frames_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_import_cpce_annotations_dialog(self):
        """Open the Import CPCe Annotations dialog to import annotations"""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before importing annotations.")
            return

        try:
            self.untoggle_all_tools()
            self.import_cpce_annotations_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_import_viscore_annotations_dialog(self):
        """Open the Import Viscore Annotations dialog to import annotations"""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before sampling annotations.")
            return

        try:
            self.untoggle_all_tools()
            self.import_viscore_annotations_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_export_viscore_annotations_dialog(self):
        """Open the Export Viscore Annotations dialog to export annotations"""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before sampling annotations.")
            return

        # Check if there are annotations
        if not self.annotation_window.annotations_dict:
            QMessageBox.warning(self,
                                "Export Annotations",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.export_viscore_annotations_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_export_geojson_annotations_dialog(self):
        """Open the Export GeoJSON dialog to export annotations as GeoJSON files"""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before sampling annotations.")
            return

        # Check if there are annotations
        if not self.annotation_window.annotations_dict:
            QMessageBox.warning(self,
                                "Export Annotations",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.export_geojson_annotations_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_export_mask_annotations_dialog(self):
        """Open the Export Mask Annotations dialog to export segmentation masks"""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before sampling annotations.")
            return

        # Allow export when a mask layer exists even if no vector annotations are present.
        has_vector_annotations = bool(self.annotation_window.annotations_dict)
        has_mask_annotations = self.annotation_window.annotation_manager.has_mask_annotations()
        if not has_mask_annotations:
            has_mask_annotations = any(
                raster.mask_annotation is not None
                for raster in self.image_window.raster_manager.rasters.values()
            )
        if not has_vector_annotations and not has_mask_annotations:
            QMessageBox.warning(self,
                                "Export Segmentation Masks",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.export_mask_annotations_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_capture_view_dialog(self):
        """Open the Capture View dialog to screenshot the application or annotation view"""
        try:
            # Deliberately no untoggle_all_tools() here: capturing is read-only, and
            # untoggling drops the current selection and any in-progress drawing,
            # which would alter the very view the user is trying to capture.
            self.capture_view_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_import_mask_annotations_dialog(self):
        """Open the Import Mask Annotations dialog to import segmentation masks"""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before importing mask annotations.")
            return

        # Check if there are any labels
        if not self.label_window.labels:
            QMessageBox.warning(self,
                                "No Labels",
                                "Please create labels before importing mask annotations.")
            return

        try:
            self.untoggle_all_tools()
            self.import_mask_annotations_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_patch_sampling_dialog_dialog(self):
        """Open the Patch Sampling tool to sample annotations from images"""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before sampling annotations.")
            return

        try:
            # Deactivate other tools
            self.untoggle_all_tools()
            # Activate the patch sampling tool
            self.annotation_window.set_selected_tool("patch_sampling")
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_scale_dialog(self):
        """Open the Scale tool to set spatial scale on images"""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before setting scale.")
            return

        try:
            # Deactivate other tools
            self.untoggle_all_tools()
            # Activate the scale tool
            self.annotation_window.set_selected_tool("scale")
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_morphological_dialog(self):
        """Open the Morphological Operations dialog to bake, unbake or resolve overlaps."""
        # Check if there are any images in the project
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "No Images Loaded",
                                "Please load images into the project before running these operations.")
            return

        try:
            # The dialog previews by selecting annotations, which is the Select tool's job
            self.untoggle_all_tools()
            self.select_tool_action.setChecked(True)
            self.toolChanged.emit("select")
            self.annotation_window.prompt_bake_or_unbake_annotations()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_coralnet_authenticate_dialog(self):
        """Open the CoralNet Authenticate dialog to authenticate with CoralNet"""
        try:
            self.untoggle_all_tools()
            self.coralnet_authenticate_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_coralnet_download_dialog(self):
        """Open the CoralNet Download dialog to download datasets from CoralNet"""
        if not self.coralnet_authenticate_dialog.authenticated:
            QMessageBox.warning(self,
                                "CoralNet Download",
                                "You must authenticate with CoralNet before downloading datasets.")
            return
        try:
            self.untoggle_all_tools()
            self.coralnet_download_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def on_save_layout(self):
        """Show save layout dialog and save the current layout."""
        QtLayoutManager.show_save_dialog_and_save(self.dock_manager, parent=self)
        # Refresh the load menu to include the newly saved layout
        self.populate_load_layout_menu()

    def populate_load_layout_menu(self):
        """Discover and populate the Load Layout submenu with available layouts."""
        # Clear existing actions
        self.load_layout_menu.clear()
        
        # Get list of available layouts
        layouts = QtLayoutManager.list_available_layouts()
        
        if not layouts:
            no_layouts_action = QAction("(No saved layouts)", self)
            no_layouts_action.setEnabled(False)
            self.load_layout_menu.addAction(no_layouts_action)
            return
        
        # Add all custom saved layouts
        for layout_name in layouts:
            action = QAction(layout_name, self)
            action.triggered.connect(
                lambda checked, name=layout_name: self.load_specific_layout(name)
            )
            self.load_layout_menu.addAction(action)

    def load_specific_layout(self, layout_name: str):
        """Load a specific layout configuration."""
        success = QtLayoutManager.load_layout(self.dock_manager, layout_name)
        if success:
            self._post_layout_restore()
        else:
            QMessageBox.warning(
                self,
                "Load Failed",
                f"Failed to load layout '{layout_name}'."
            )

    def reset_layout_to_factory(self):
        """Restore the factory layout shipped with the package."""
        if QtLayoutManager.load_factory_default(self.dock_manager):
            self._post_layout_restore()
        else:
            QMessageBox.warning(
                self,
                "Reset Failed",
                "Failed to restore the default layout."
            )

    def _post_layout_restore(self):
        """Fix up docks a restored layout could not place, and restyle splitters.

        Dock menu checkmarks need no work here: each action tracks its dock's
        visibilityChanged signal.
        """
        self._reattach_orphaned_docks()
        self._apply_dock_splitter_width()

    def populate_scale_menu(self):
        """Populate the Scale submenu with auto and fixed percentage options."""
        self.scale_menu.clear()
        self.scale_action_group = QActionGroup(self)
        self.scale_action_group.setExclusive(True)
        self.scale_actions = {}

        scale_options = [
            ("25%", app_theme.SCALE_MODE_MANUAL, 0.25),
            ("50%", app_theme.SCALE_MODE_MANUAL, 0.50),
            ("75%", app_theme.SCALE_MODE_MANUAL, 0.75),
            ("100%", app_theme.SCALE_MODE_MANUAL, 1.0),
            ("125%", app_theme.SCALE_MODE_MANUAL, 1.25),
            ("150%", app_theme.SCALE_MODE_MANUAL, 1.5),
            ("175%", app_theme.SCALE_MODE_MANUAL, 1.75),
            ("200%", app_theme.SCALE_MODE_MANUAL, 2.0),
        ]

        for label, scale_mode, scale_factor in scale_options:
            action = QAction(label, self, checkable=True)
            action.triggered.connect(
                lambda checked=False, selected_mode=scale_mode, selected_factor=scale_factor: self.apply_scale_selection(selected_mode, selected_factor)
            )
            self.scale_action_group.addAction(action)
            self.scale_menu.addAction(action)
            self.scale_actions[label] = action

        self.sync_scale_menu_selection()

    def apply_scale_selection(self, scale_mode: str, scale_factor: float | None = None):
        """Apply a manual or automatic scale selection."""
        app = QApplication.instance()
        cursor_set = False

        try:
            if app is not None:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                QApplication.processEvents()
                cursor_set = True

            if scale_mode == app_theme.SCALE_MODE_AUTO:
                app_theme.set_scale_mode(app_theme.SCALE_MODE_AUTO)
            else:
                app_theme.set_scale_factor(1.0 if scale_factor is None else scale_factor)

            if app is not None:
                app_theme.apply_theme(app)

            self.refresh_scale_sensitive_ui()
            self.sync_scale_menu_selection()
        finally:
            if cursor_set:
                QApplication.restoreOverrideCursor()

    def _apply_dock_icon_provider(self):
        """Register clear, high-contrast icons for every ADS title-bar button.

        ADS exposes a programmatic icon provider in addition to QSS so a
        host application can swap individual icons without theming the
        whole library. We register each known button id defensively — only
        the ids that exist in this PyQtAds build are actually applied. The
        QSS in build_dock_stylesheet() also reskins these buttons; this
        method is a belt-and-braces fallback for ADS builds where the
        QToolButtons bypass QSS and read their pixmap from the provider.
        """
        try:
            provider = self.dock_manager.iconProvider()
        except Exception:
            return

        if provider is None:
            return

        def _icon(path):
            return QIcon(path)

        # Map ADS eIcon ids → our asset paths. Each entry is only
        # registered if the corresponding eIcon member exists in this
        # build (PyQtAds versions differ slightly on which ids are exposed).
        mapping = [
            ('DockAreaCloseIcon',         _icon(app_theme.DOCK_CLOSE_ICON)),
            ('DockAreaUndockIcon',        _icon(app_theme.DOCK_DETACH_ICON)),
            ('DockAreaMinimizeIcon',      _icon(app_theme.DOCK_DETACH_ICON)),
            ('AutoHideIcon',              _icon(app_theme.DOCK_DETACH_ICON)),
            ('TabCloseIcon',              _icon(app_theme.DOCK_CLOSE_ICON)),
            ('FloatingWidgetCloseIcon',   _icon(app_theme.DOCK_CLOSE_ICON)),
            ('FloatingWidgetMaximizeIcon', _icon(app_theme.DOCK_MAXIMIZE_ICON)),
            ('FloatingWidgetNormalIcon',  _icon(app_theme.DOCK_RESTORE_ICON)),
        ]

        e_icon = getattr(ads, 'eIcon', None)
        for attr_name, icon in mapping:
            icon_id = None
            if e_icon is not None and hasattr(e_icon, attr_name):
                icon_id = getattr(e_icon, attr_name)
            elif hasattr(ads, attr_name):
                icon_id = getattr(ads, attr_name)
            if icon_id is None:
                continue
            try:
                provider.registerCustomIcon(icon_id, icon)
            except Exception:
                # Older PyQtAds versions name the method differently or
                # require an int — swallow rather than fail-loud, the QSS
                # fallback in build_dock_stylesheet() still applies.
                pass

    def _apply_dock_splitter_width(self):
        """Thicken every ADS splitter handle so dock boundaries read clearly.

        The splitter colour is set via QSS in build_dock_stylesheet(), but its
        thickness is a QSplitter property ADS reads from C++ and ignores from
        QSS. Walk the dock container and set the handle width on each
        CDockSplitter. Splitters are created lazily (on restore / on drag), so
        this is called after layout restore, on every dock-area change and on
        every scale refresh; it is cheap and idempotent.

        Splitters are matched by Qt class name, not by findChildren(
        ads.CDockSplitter): ADS creates them in C++, so PyQt wraps them as
        plain QSplitter and a type-based lookup returns nothing.
        """
        width = app_theme.scale_int(app_theme.DOCK_SPLITTER_WIDTH)
        try:
            for splitter in self.dock_manager.findChildren(QSplitter):
                if splitter.metaObject().className() == 'ads::CDockSplitter':
                    splitter.setHandleWidth(width)
        except Exception:
            # The QSS colour still applies, so fail quietly.
            pass

    def _schedule_dock_splitter_width(self, *args):
        """Re-apply splitter handle width once ADS finishes a layout change."""
        QTimer.singleShot(0, self._apply_dock_splitter_width)

    def _reattach_orphaned_docks(self):
        """Put docks back where a restored layout could not.

        Two cases, both the result of a layout saved before a dock existed
        rather than anything the user chose:

        - The layout has no entry for the dock at all. ADS drops it instead of
          defaulting it, leaving it with no dock area and unreachable even from
          the Windows menu.
        - An earlier run of this method placed it in an area of its own instead
          of tabbing it where it belongs.

        Anything the user could plausibly have arranged is left alone: a dock
        sharing an area with others, a floating dock, or one already grouped
        with its anchor.
        """
        # (dock, area to use, dock to place it against)
        fallbacks = [
            (self.metadata_dock, ads.CenterDockWidgetArea, self.confidence_dock),
        ]

        for dock, area, anchor in fallbacks:
            try:
                dock_area = dock.dockAreaWidget()
                anchor_area = anchor.dockAreaWidget() if anchor is not None else None

                if dock_area is not None:
                    if anchor_area is None or dock_area is anchor_area:
                        continue  # Nothing to fix, or nowhere to move it to.
                    if dock_area.dockWidgetsCount() > 1:
                        continue  # Grouped with other panels: a real arrangement.
                    if dock.isFloating():
                        continue  # Floating is an explicit choice.

                    # addDockWidget will not relocate a dock that already holds
                    # an area -- it silently does nothing. Unregister it first,
                    # which is safe because DockWrapper disables
                    # DockWidgetDeleteOnClose.
                    self.dock_manager.removeDockWidget(dock)
                    # Re-fetch: emptying an area makes ADS reflow the container,
                    # which can retire the area widget captured above.
                    anchor_area = anchor.dockAreaWidget()

                if anchor_area is not None:
                    self.dock_manager.addDockWidget(area, dock, anchor_area)
                else:
                    # The anchor is gone too; fall back to a bare right dock.
                    self.dock_manager.addDockWidget(ads.RightDockWidgetArea, dock)

                dock.toggleView(True)

                # Raise the anchor last: adding and showing the dock both bring
                # it to the front, and the anchor is the one to land on.
                anchor_area = anchor.dockAreaWidget() if anchor is not None else None
                if anchor_area is not None and anchor_area is dock.dockAreaWidget():
                    anchor_area.setCurrentDockWidget(anchor)

            except Exception as e:
                print(f"Could not re-attach the '{dock.windowTitle()}' dock: {e}")

    def refresh_scale_sensitive_ui(self):
        """Refresh widget sizes and styles that depend on the selected UI scale."""
        self.dock_manager.setStyleSheet(app_theme.build_dock_stylesheet())
        self._apply_dock_splitter_width()

        self.toolbar.setFixedWidth(app_theme.scale_int(48))
        self.toolbar.setIconSize(app_theme.scale_size(24))
        self.toolbar_spacer.setFixedHeight(app_theme.scale_int(12))
        self.toolbar_separator.setFixedHeight(app_theme.scale_int(1))

        dock_wrappers = [
            self.annotation_dock,
            self.rasters_dock,
            self.labels_dock,
            self.confidence_dock,
            self.metadata_dock,
            self.performance_dock,
            self.timer_dock,
            self.gallery_dock,
            self.embeddings_dock,
        ]

        for dock_wrapper in dock_wrappers:
            refresh = getattr(dock_wrapper, "refresh_scaling", None)
            if callable(refresh):
                refresh()

        refresh_targets = [
            self.annotation_window,
            self.image_window,
            self.label_window,
            self.confidence_window,
            self.metadata_window,
            self.performance_window,
            self.timer_window,
            self.annotation_viewer_window,
            self.embedding_viewer_window,
        ]

        for target in refresh_targets:
            refresh = getattr(target, "refresh_scaling", None)
            if callable(refresh):
                refresh()

    def sync_scale_menu_selection(self):
        """Check the current scale entry in the Scale submenu."""
        current_factor = app_theme.get_scale_factor()

        for action in self.scale_actions.values():
            action.setChecked(False)

        for label, scale_factor in (("75%", 0.75), ("100%", 1.0), ("125%", 1.25), ("150%", 1.5), ("175%", 1.75), ("200%", 2.0)):
            if abs(current_factor - scale_factor) < 0.001:
                action = self.scale_actions.get(label)
                if action is not None:
                    action.setChecked(True)
                break

    def open_export_metadata_table_dialog(self):
        """Open the metadata data table export dialog."""
        # Check if there are loaded images
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Export Metadata",
                                "No images are present in the project.")
            return

        # Check if there are annotations
        if not len(self.annotation_window.annotations_dict):
            QMessageBox.warning(self,
                                "Export Metadata",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.export_metadata_table_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_import_dataset_dialog(self):
        """Open the Import Dataset dialog to import datasets into the project."""
        try:
            self.untoggle_all_tools()
            self.import_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_classify_export_dataset_dialog(self):
        """Open the Classify Export Dataset dialog to export classification datasets."""
        # Check if there are loaded images
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No images are present in the project.")
            return

        # Check if there are annotations
        if not len(self.annotation_window.annotations_dict):
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.classify_export_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_detect_export_dataset_dialog(self):
        """Open the Detect Export Dataset dialog to export detection datasets."""
        # Check if there are loaded images
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No images are present in the project.")
            return

        # Check if there are annotations
        if not len(self.annotation_window.annotations_dict):
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.detect_export_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_segment_export_dataset_dialog(self):
        """Open the Segment Export Dataset dialog to export segmentation datasets."""
        # Check if there are loaded images
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No images are present in the project.")
            return

        # Check if there are annotations
        if not len(self.annotation_window.annotations_dict):
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.segment_export_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_semantic_export_dataset_dialog(self):
        """Open the Semantic Export Dataset dialog to export semantic segmentation datasets."""
        # Check if there are loaded images
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No images are present in the project.")
            return

        # Allow export when a mask layer exists even if no vector annotations are present.
        has_vector_annotations = bool(self.annotation_window.annotations_dict)
        has_mask_annotations = self.annotation_window.annotation_manager.has_mask_annotations()
        if not has_mask_annotations:
            has_mask_annotations = any(
                raster.mask_annotation is not None
                for raster in self.image_window.raster_manager.rasters.values()
            )

        if not has_vector_annotations and not has_mask_annotations:
            QMessageBox.warning(self,
                                "Export Dataset",
                                "No annotations are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.semantic_export_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_sam_deploy_predictor_dialog(self):
        """Open the SAM Deploy Predictor dialog to deploy a SAM predictor."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "SAM Deploy Predictor",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.sam_deploy_predictor_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_sam_deploy_generator_dialog(self):
        """Open the SAM Deploy Generator dialog to deploy a SAM generator."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "SAM Deploy Generator",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.sam_deploy_generator_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_see_anything_deploy_predictor_dialog(self):
        """Open the See Anything Deploy Predictor dialog to deploy a See Anything predictor."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "See Anything (YOLOE)",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.see_anything_deploy_predictor_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_see_anything_deploy_generator_dialog(self):
        """Open the See Anything Deploy Generator dialog to deploy a See Anything generator."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "See Anything (YOLOE)",
                                "No images are present in the project.")
            return
        
        if len(self.label_window.labels) <= 1:
            QMessageBox.warning(self,
                                "See Anything (YOLOE)",
                                "At least one reference label is required for reference.")
            return

        try:
            self.untoggle_all_tools()
            self.see_anything_deploy_generator_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"An error occurred: {e}")

    def open_detect_active_learning_dialog(self):
        """Open the detection Active Learning session."""
        self.open_active_learning_dialog(self.detect_active_learning_dialog)

    def open_segment_active_learning_dialog(self):
        """Open the instance segmentation Active Learning session."""
        self.open_active_learning_dialog(self.segment_active_learning_dialog)

    def open_active_learning_dialog(self, dialog):
        """Open one Active Learning session to run train / predict / review rounds.

        Each task has its own dialog, and so its own round history: a detection
        session and a segmentation session are separate experiments and should
        not share a scoreboard.

        Modeless, unlike almost every other dialog here, and that is the whole
        design rather than a preference. The loop is annotate -> train ->
        predict -> review -> annotate: Review Predictions opens an image on the
        canvas, the disagreement queue selects annotations on it, and the review
        controls act on what is in front of the user. Behind a modal dialog none
        of that is reachable, so the session would have to be closed and
        reopened between every step.
        """
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Active Learning",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            dialog.setModal(False)
            # A session the user minimized to get it out of the way is reopened
            # by this menu item, and show() alone leaves a minimized window
            # minimized: it is already visible as far as Qt is concerned.
            dialog.setWindowState((dialog.windowState() & ~Qt.WindowMinimized)
                                  | Qt.WindowActive)
            dialog.show()
            # Bring an already-open session forward rather than opening a second.
            dialog.raise_()
            dialog.activateWindow()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"An error occurred: {e}")

    def open_feature_deploy_model_dialog(self):
        """Open the Feature Extractor configuration dialog."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Feature Extractor",
                                "No images are present in the project.")
            return
    
        try:
            self.untoggle_all_tools()
            self.feature_deploy_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
    
    def open_classify_merge_datasets_dialog(self):
        """Open the Classify Merge Datasets dialog to merge datasets."""
        try:
            self.untoggle_all_tools()
            self.classify_merge_datasets_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_detect_merge_datasets_dialog(self):
        """Open the Detect Merge Datasets dialog to merge datasets."""
        try:
            self.untoggle_all_tools()
            self.detect_merge_datasets_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_segment_merge_datasets_dialog(self):
        """Open the Segment Merge Datasets dialog to merge datasets."""
        try:
            self.untoggle_all_tools()
            self.segment_merge_datasets_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_semantic_merge_datasets_dialog(self):
        """Open the Semantic Merge Datasets dialog to merge datasets."""
        try:
            self.untoggle_all_tools()
            self.semantic_merge_datasets_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_classify_tile_dataset_dialog(self):
        """Open the Classify Tile Dataset dialog to classify tiled images."""
        try:
            self.untoggle_all_tools()
            self.classify_tile_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_detect_tile_dataset_dialog(self):
        """Open the Detect Tile Dataset dialog to detect tiled images."""
        try:
            self.untoggle_all_tools()
            self.detect_tile_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_segment_tile_dataset_dialog(self):
        """Open the Segment Tile Dataset dialog to segment tiled images."""
        try:
            self.untoggle_all_tools()
            self.segment_tile_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_semantic_tile_dataset_dialog(self):
        """Open the Semantic Tile Dataset dialog to perform semantic segmentation on tiled images."""
        try:
            self.untoggle_all_tools()
            self.semantic_tile_dataset_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_tile_manager_dialog(self):
        """Open the Tile Manager dialog to create work areas on images."""
        # Check if there are loaded images
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Tile Inference",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.tile_manager_dialog.show()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_pretrain_model_dialog(self):
        """Open the Pre-Train Model dialog to prepare datasets for training."""
        try:
            self.untoggle_all_tools()
            self.pretrain_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_classify_train_model_dialog(self):
        """Open the Classify Train Model dialog to train a classification model."""
        try:
            self.untoggle_all_tools()
            self.classify_train_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_detect_train_model_dialog(self):
        """Open the Detect Train Model dialog to train a detection model."""
        try:
            self.untoggle_all_tools()
            self.detect_train_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_segment_train_model_dialog(self):
        """Open the Segment Train Model dialog to train a segmentation model."""
        try:
            self.untoggle_all_tools()
            self.segment_train_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_semantic_train_model_dialog(self):
        """Open the Semantic Train Model dialog to train a semantic segmentation model."""
        try:
            self.untoggle_all_tools()
            self.semantic_train_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_classify_evaluate_model_dialog(self):
        """Open the Classify Evaluate Model dialog to evaluate a classification model."""
        try:
            self.untoggle_all_tools()
            self.classify_evaluate_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_detect_evaluate_model_dialog(self):
        """Open the Detect Evaluate Model dialog to evaluate a detection model."""
        try:
            self.untoggle_all_tools()
            self.detect_evaluate_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_segment_evaluate_model_dialog(self):
        """Open the Segment Evaluate Model dialog to evaluate a segmentation model."""
        try:
            self.untoggle_all_tools()
            self.segment_evaluate_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_semantic_evaluate_model_dialog(self):
        """Open the Semantic Evaluate Model dialog to evaluate a semantic segmentation model."""
        try:
            self.untoggle_all_tools()
            self.semantic_evaluate_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_optimize_model_dialog(self):
        """Open the Optimize Model dialog to optimize a model."""
        # Check if TensorRT is available
        try:
            import tensorrt  # noqa: F401
        except ImportError:
            QMessageBox.warning(self,
                                "TensorRT Not Installed",
                                "TensorRT is not installed. Some optimization features may not be available. "
                                "Please install TensorRT for full functionality (not available on MacOS).")
        
        # Check if the user has a GPU available using torch
        if not torch.cuda.is_available():
            QMessageBox.warning(self,
                                "Optimize Model",
                                "A GPU is required to optimize models. No GPU was detected.")
            return
        
        try:
            self.untoggle_all_tools()
            self.optimize_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_classify_deploy_model_dialog(self):
        """Open the Classify Deploy Model dialog to deploy a classification model."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Classify Deploy Model",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.classify_deploy_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_detect_deploy_model_dialog(self):
        """Open the Detect Deploy Model dialog to deploy a detection model."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Detect Deploy Model",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.detect_deploy_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_segment_deploy_model_dialog(self):
        """Open the Segment Deploy Model dialog to deploy a segmentation model."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Segment Deploy Model",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.segment_deploy_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_semantic_deploy_model_dialog(self):
        """Open the Semantic Deploy Model dialog to deploy a semantic segmentation model."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Semantic Deploy Model",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            self.semantic_deploy_model_dialog.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_batch_inference_dialog(self):
        """Open the Batch Inference dialog to perform batch inference on images."""
        if not self.image_window.raster_manager.image_paths:
            QMessageBox.warning(self,
                                "Batch Inference",
                                "No images are present in the project.")
            return

        try:
            self.untoggle_all_tools()
            # Ensure the dialog knows about current model availability
            batch_dialog = self.batch_inference_dialog
            batch_dialog.update_model_availability()

            # Check if any models are available
            if not batch_dialog.model_dialogs:
                QMessageBox.warning(
                    self,
                    "No Models Available",
                    "Please load a model before opening batch inference."
                )
                return

            # Initialize with currently highlighted image paths so the dialog
            # can reflect selection state even when opened from the Main menu
            try:
                highlighted = self.image_window.table_model.get_highlighted_paths()
            except Exception:
                highlighted = []

            batch_dialog.update_highlighted_images(highlighted)

            # Make dialog modeless so users can adjust highlights while it is open
            try:
                batch_dialog.setModal(False)
            except Exception:
                pass
            batch_dialog.show()
            batch_dialog.raise_()
            batch_dialog.activateWindow()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_usage_dialog(self):
        """Display QMessageBox with link to create new issue on GitHub."""
        try:
            self.untoggle_all_tools()
            # URL to create a new issue
            here = '<a href="https://jordan-pierce.github.io/CoralNet-Toolbox/usage">here</a>'
            msg = QMessageBox()
            msg.setWindowIcon(self.coralnet_icon)
            msg.setWindowTitle("Usage Information")
            msg.setText(f'For information on how to use the toolbox, see {here}.')
            msg.setTextFormat(Qt.RichText)
            msg.setStandardButtons(QMessageBox.Ok)
            msg.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_check_for_updates_dialog(self, on_open=False):
        """
        Checks if package version is up to date with PyPI.
        """
        try:
            # Get package info from PyPI
            response = requests.get("https://pypi.org/pypi/coralnet-toolbox/json", timeout=5)
            response.raise_for_status()

            # Extract latest version
            package_info = response.json()
            latest_version = package_info["info"]["version"]

            # Compare versions
            needs_update = version.parse(latest_version) > version.parse(self.version)

            if needs_update:
                pip_command = "\npip install coralnet-toolbox=={}".format(latest_version)
                # Create a QMessageBox instance
                msg_box = QMessageBox(self)
                msg_box.setIcon(QMessageBox.Information)
                msg_box.setWindowTitle("Hey, there's an update available!")
                # Set the main message text with hyperlink to usage page
                usage_link = '<a href="https://jordan-pierce.github.io/CoralNet-Toolbox/usage">usage page</a>'
                msg_box.setText(
                    f"A new version ({latest_version}) is available.<br><br>"
                    f"To update, run the following command in your terminal:<br>"
                    f"<b>{pip_command}</b><br><br>"
                    f'Be sure to check out the {usage_link} for any changes!'
                )
                msg_box.setTextFormat(Qt.RichText)
                msg_box.setTextInteractionFlags(Qt.TextSelectableByMouse |
                                                Qt.TextSelectableByKeyboard |
                                                Qt.LinksAccessibleByMouse)

                msg_box.setStandardButtons(QMessageBox.Ok)
                # Execute the dialog
                msg_box.exec_()
            else:
                if not on_open:
                    QMessageBox.information(self,
                                            "Nope, you're good!",
                                            f"You are using the most current version ({self.version}).")

        except (requests.RequestException, KeyError, ValueError) as e:
            if not on_open:
                QMessageBox.warning(self,
                                    "Update Check Failed",
                                    f"Could not check for updates.\nError: {e}")

    def open_create_new_issue_dialog(self):
        """Display QMessageBox with link to create new issue on GitHub."""
        try:
            self.untoggle_all_tools()
            # URL to create a new issue
            here = '<a href="https://github.com/Jordan-Pierce/CoralNet-Toolbox/issues/new/choose">here</a>'
            msg = QMessageBox()
            msg.setWindowIcon(self.coralnet_icon)
            msg.setWindowTitle("Issues / Feature Requests")
            msg.setText(f'Click {here} to create a new issue or feature request.')
            msg.setTextFormat(Qt.RichText)
            msg.setStandardButtons(QMessageBox.Ok)
            msg.exec_()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_snake_game_dialog(self):
        """
        Open the QtSnakeGame in a new window.
        """
        try:
            self.untoggle_all_tools()
            self.snake_game_dialog.start_game()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
            
    def open_breakout_game_dialog(self):
        """
        Open the QtBreakoutGame in a new window.
        """
        try:
            self.untoggle_all_tools()
            self.breakout_game_dialog.start_game()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")

    def open_light_cycle_game_dialog(self):
        """
        Open the QtLightCycleGame in a new window.
        """
        try:
            self.untoggle_all_tools()
            self.lightcycle_game_dialog.start_game()
        except Exception as e:
            QMessageBox.critical(self, "Critical Error", f"{e}")
    
    # Special Windows
    
    def close_image_specific_dialogs(self):
        """Close image-specific dialogs (e.g., patch sampling, scale) when a new image is loaded."""
        # Check if there is a dialog tool selected, if so, get the tool
        if self.annotation_window.selected_tool:
            selected_tool = self.annotation_window.selected_tool
            
            # Deactivate scale tool if active
            if selected_tool == "scale":
                self.annotation_window.tools[selected_tool].dialog.cleanup()
                self.annotation_window.set_selected_tool(None)
            
            # Deactivate patch sampling tool if active
            if selected_tool == "patch_sampling":
                self.annotation_window.tools[selected_tool].dialog.cleanup()
                self.annotation_window.set_selected_tool(None)
            
    
    def handle_image_changed(self):
        """Handle actions needed when the image is changed."""
        if self.annotation_window.selected_tool == 'sam':
            self.annotation_window.tools['sam'].cancel_working_area()
        if self.annotation_window.selected_tool == 'see_anything':
            self.annotation_window.tools['see_anything'].cancel_working_area()
        
        # Update label tooltips with current counts
        self.label_window.update_tooltips()


class DeviceSelectionDialog(QDialog):
    def __init__(self, devices, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Device")
        self.devices = devices
        self.selected_devices = []

        layout = QVBoxLayout()

        self.device_list = QListWidget()
        self.device_list.addItems(self.devices)
        self.device_list.setSelectionMode(QListWidget.SingleSelection)  # Allow only single selection
        self.device_list.setToolTip(
            "Select the compute device for ML operations.\n"
            "CPU: Slower but works everywhere. GPU: Fast with NVIDIA CUDA. MPS: Apple\n"
            "Metal for M-series Macs.")
        layout.addWidget(self.device_list)

        self.ok_button = mark_primary(QPushButton("OK"))
        self.ok_button.setToolTip("Confirm device selection and close this dialog")
        self.ok_button.clicked.connect(self.accept)
        layout.addWidget(self.ok_button, 0, Qt.AlignRight)

        self.setLayout(layout)

    def accept(self):
        self.selected_devices = [item.text() for item in self.device_list.selectedItems()]
        if self.validate_selection():
            super().accept()
        else:
            QMessageBox.warning(self, "Invalid Selection", "Cannot mix CUDA devices with CPU or MPS.")

    def validate_selection(self):
        cuda_selected = any(device.startswith('cuda') for device in self.selected_devices)
        cpu_selected = 'cpu' in self.selected_devices
        mps_selected = 'mps' in self.selected_devices

        if cuda_selected and (cpu_selected or mps_selected):
            return False
        return True


class ClickableAction(QAction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            self.trigger()
        super().mousePressEvent(event)