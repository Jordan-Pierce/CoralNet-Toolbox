import gc
import os
import datetime
import tempfile
import traceback
from pathlib import Path

import yaml

from torch.cuda import empty_cache

from ultralytics import YOLO
import ultralytics.engine.validator as validator
from ultralytics.data.utils import check_det_dataset

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QFileDialog, QMessageBox, QVBoxLayout,
                             QLineEdit, QDialog, QHBoxLayout, QPushButton,
                             QSpinBox, QFormLayout, QComboBox, QGroupBox, 
                             QDoubleSpinBox)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.MachineLearning.Callbacks import EvaluationSignalEmitter
from coralnet_toolbox.MachineLearning.ConfusionMatrix import ConfusionMatrixMetrics
from coralnet_toolbox.MachineLearning.RunLog import capture_run_log

from coralnet_toolbox.Icons import get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class EvaluateModelWorker(QThread):
    """
    Worker thread for evaluating a model.

    Signals:
        evaluation_started: Emitted when the evaluation starts.
        evaluation_completed: Emitted when the evaluation completes.
        evaluation_error: Emitted when an error occurs during evaluation.
        eval_status: Emitted with status message updates.
        eval_metrics: Emitted with metrics dict when evaluation ends.
    """
    evaluation_started = pyqtSignal()
    evaluation_completed = pyqtSignal()
    evaluation_error = pyqtSignal(str)
    eval_status = pyqtSignal(str)
    eval_metrics = pyqtSignal(dict)

    def __init__(self, model, params):
        """
        Initialize the EvaluateModelWorker.

        Args:
            model: The model to be evaluated.
            params: A dictionary of parameters for evaluation.
        """
        super().__init__()
        self.model = model
        # Pulled out of params so it is never forwarded to model.val()
        self.temp_data_yaml = params.pop('_temp_data_yaml', None)
        self.params = params

    def run(self):
        """
        Run the evaluation process in a separate thread, saving its console output
        to the save directory.
        """
        with capture_run_log(Path(self.params['save_dir']) / 'eval_log.txt'):
            self._evaluate()

    def _evaluate(self):
        """
        Run the evaluation process.
        """
        try:
            # Emit signal to indicate evaluation has started
            self.evaluation_started.emit()
            
            print("Starting model evaluation...")

            # Modify the save directory
            save_dir = self.params['save_dir']
            validator.get_save_dir = lambda x: save_dir

            # Register evaluation callbacks to emit signals
            signal_emitter = EvaluationSignalEmitter()
            signal_emitter.eval_status.connect(self.eval_status.emit)
            signal_emitter.eval_completed.connect(self.eval_metrics.emit)
            # Note: For standalone validation, callbacks will be handled via signal emission below
            
            # For now, we'll just emit status messages manually
            self.eval_status.emit("Starting evaluation...")

            # Evaluate the model
            results = self.model.val(**self.params)

            try:
                # Output confusion matrix metrics as json
                metrics = ConfusionMatrixMetrics(results, self.model.names)
                metrics.save_results(save_dir)
            except Exception as e:
                print(f"Error saving confusion matrix metrics: {e}")
            
            # Emit final metrics
            metrics_dict = {}
            if hasattr(results, 'results_dict'):
                metrics_dict = results.results_dict
            if metrics_dict:
                print(f"Evaluation Metrics: {metrics_dict}")
            self.eval_metrics.emit(metrics_dict)

            # Emit signal to indicate evaluation has completed
            self.evaluation_completed.emit()

        except Exception as e:
            print(f"Error during evaluation: {e}\n\nTraceback:\n{traceback.format_exc()}")
            self.evaluation_error.emit(str(e))

        finally:
            # Discard the merged-split YAML; the user's data.yaml was never touched
            if self.temp_data_yaml:
                try:
                    Path(self.temp_data_yaml).unlink()
                except OSError:
                    pass

            
class Base(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        
        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Evaluate Model")
        self.resize(900, 440)
        
        self.setWindowFlags(Qt.Window |
                            Qt.WindowCloseButtonHint |
                            Qt.WindowMinimizeButtonHint |
                            Qt.WindowMaximizeButtonHint |
                            Qt.WindowTitleHint)
        
        self.imgsz = 640
        self.task = None
        self.params = {}
        self.class_mapping = {}
        
        # Two columns, as the Train Model dialog is laid out: what is being
        # evaluated on the left, the parameter list on the right. Stacked in one
        # column this dialog wanted far more height than width.
        main_layout = QVBoxLayout(self)
        columns_layout = QHBoxLayout()

        left_column = QVBoxLayout()
        right_column = QVBoxLayout()
        columns_layout.addLayout(left_column, 1)
        columns_layout.addLayout(right_column, 1)
        main_layout.addLayout(columns_layout, 1)

        # Subclasses add their info and dataset groups to self.layout, so it has
        # to stay the left column for them to keep working unchanged.
        self.layout = left_column
        self.left_layout = left_column
        self.right_layout = right_column
        self.main_layout = main_layout

        # Setup the info layout
        self.setup_info_layout()
        # Setup the dataset layout
        self.setup_dataset_layout()
        # Setup the output layout
        self.setup_output_layout()
        # Push the left column's groups to the top; the right column carries the
        # height, so the left one should not stretch to match it.
        self.layout.addStretch(1)
        # Setup the parameters layout
        self.setup_parameters_layout()
        # Setup the buttons layout
        self.setup_buttons_layout()
        
    def setup_info_layout(self):
        """Setup the info layout"""
        raise NotImplementedError("Subclasses must implement this method.")
        
    def setup_dataset_layout(self):
        """Setup the dataset layout."""
        raise NotImplementedError("Subclasses must implement this method.")
        
    def setup_output_layout(self):
        """Setup the output layout."""
        group_box = QGroupBox("Output Parameters")
        layout = QFormLayout()
        
        self.save_dir_edit = QLineEdit()
        self.save_dir_button = QPushButton("Browse...")
        self.save_dir_button.clicked.connect(self.browse_save_dir)
        self.save_dir_edit.setToolTip("Directory where evaluation results and metrics will be saved.\nResults are organized in subdirectories by evaluation name.")
        self.save_dir_button.setToolTip("Browse for a save directory.")
        save_dir_layout = QHBoxLayout()
        save_dir_layout.addWidget(self.save_dir_edit)
        save_dir_layout.addWidget(self.save_dir_button)
        layout.addRow("Save Directory:", save_dir_layout)

        self.name_edit = QLineEdit()
        self.name_edit.setToolTip("Name for this evaluation run (creates subdirectory in Save Directory).\nDefault: Timestamp (YYYY-MM-DD_HH-MM-SS).")
        layout.addRow("Name:", self.name_edit)

        self.split_combo = QComboBox()
        self.split_combo.addItems(["train", "val", "test"])
        self.split_combo.setCurrentText("test")
        split_tooltip = ("Which dataset split to evaluate on.\n"
                         "test: separate test set (most reliable).\n"
                         "val: validation set.\n"
                         "train: training set (may overfit).")

        # Classification evaluates a split directory rather than a data YAML, so there is
        # nothing to merge. Note self.task is still None here for the YAML-based subclasses
        # (they set it after super().__init__), which is why this tests against 'classify'.
        if self.task != 'classify':
            self.split_combo.insertSeparator(self.split_combo.count())
            self.split_combo.addItem("All")
            split_tooltip += "\nAll: train + val + test merged in memory (data.yaml is not modified)."

        self.split_combo.setToolTip(split_tooltip)
        layout.addRow("Split:", self.split_combo)
        
        group_box.setLayout(layout)
        self.layout.addWidget(group_box)
        
    def setup_parameters_layout(self):
        """Setup the parameters layout."""
        group_box = QGroupBox("Parameters")
        layout = QFormLayout()
        
        # Image size
        self.imgsz_spinbox = QSpinBox()
        self.imgsz_spinbox.setMinimum(16)
        self.imgsz_spinbox.setMaximum(4096)
        self.imgsz_spinbox.setValue(self.imgsz)
        self.imgsz_spinbox.setToolTip("Input image size for evaluation (in pixels).\nMust match the size used during training for accurate results.\nDefault: 640 pixels.")
        layout.addRow("Image Size:", self.imgsz_spinbox)

        # Batch size
        self.batch_spinbox = QSpinBox()
        self.batch_spinbox.setMinimum(1)
        self.batch_spinbox.setMaximum(1024)
        self.batch_spinbox.setValue(16)
        self.batch_spinbox.setToolTip("Number of images to process in each batch during evaluation.\nLarger batches are faster but require more GPU memory.")
        layout.addRow("Batch:", self.batch_spinbox)

        # Confidence threshold
        self.conf_spinbox = QDoubleSpinBox()
        self.conf_spinbox.setMinimum(0.0)
        self.conf_spinbox.setMaximum(1.0)
        self.conf_spinbox.setSingleStep(0.001)
        self.conf_spinbox.setDecimals(3)
        self.conf_spinbox.setValue(0.001)
        self.conf_spinbox.setToolTip("Minimum confidence score for a detection to be kept (0.0 to 1.0).\nLower values include more detections but may increase false positives.\nHigher values are stricter, catching only confident predictions.")
        layout.addRow("Confidence:", self.conf_spinbox)

        # IoU threshold
        self.iou_spinbox = QDoubleSpinBox()
        self.iou_spinbox.setMinimum(0.0)
        self.iou_spinbox.setMaximum(1.0)
        self.iou_spinbox.setSingleStep(0.01)
        self.iou_spinbox.setDecimals(2)
        self.iou_spinbox.setValue(0.7)
        self.iou_spinbox.setToolTip(
            "Intersection over Union (IoU) threshold for matching predictions to\n"
            "ground truth (0.0 to 1.0).\n"
            "Used to determine if a prediction is correct. Standard value: 0.5-0.7.\n"
            "Higher values are stricter (predictions must overlap more).")
        layout.addRow("IoU:", self.iou_spinbox)

        # Max detections
        self.max_det_spinbox = QSpinBox()
        self.max_det_spinbox.setMinimum(1)
        self.max_det_spinbox.setMaximum(10000)
        self.max_det_spinbox.setValue(300)
        self.max_det_spinbox.setToolTip("Maximum number of detections to keep per image.\nDetections above this limit are discarded (by confidence score).\nHigher values keep more detections.")
        layout.addRow("Max Det:", self.max_det_spinbox)

        # Augment
        self.augment_combo = QComboBox()
        self.augment_combo.addItems(["True", "False"])
        self.augment_combo.setCurrentText("False")
        self.augment_combo.setToolTip("Apply test-time augmentation (TTA) during evaluation.\nTrue: uses multiple augmented views, slower but often more accurate.\nFalse: standard evaluation, faster.")
        layout.addRow("Augment:", self.augment_combo)

        # Agnostic NMS
        self.agnostic_nms_combo = QComboBox()
        self.agnostic_nms_combo.addItems(["True", "False"])
        self.agnostic_nms_combo.setCurrentText("False")
        self.agnostic_nms_combo.setToolTip("Class-agnostic NMS (Non-Maximum Suppression).\nTrue: suppress overlapping boxes regardless of class.\nFalse: only suppress boxes within the same class.")
        layout.addRow("Agnostic NMS:", self.agnostic_nms_combo)

        # Single class
        self.single_cls_combo = QComboBox()
        self.single_cls_combo.addItems(["True", "False"])
        self.single_cls_combo.setCurrentText("False")
        self.single_cls_combo.setToolTip("Treat all objects as a single class during evaluation.\nTrue: evaluates presence/absence only.\nFalse: evaluates per-class predictions.")
        layout.addRow("Single Cls:", self.single_cls_combo)

        # Workers
        self.workers_spinbox = QSpinBox()
        self.workers_spinbox.setMinimum(0)
        self.workers_spinbox.setMaximum(64)
        self.workers_spinbox.setValue(0)
        self.workers_spinbox.setToolTip("Number of worker threads for parallel data loading.\n0 = load data in the main thread. Higher values speed up data loading.")
        layout.addRow("Workers:", self.workers_spinbox)        
        
        group_box.setLayout(layout)
        self.right_layout.addWidget(group_box)
        
    def setup_buttons_layout(self):
        """Setup the buttons layout.

        Below both columns rather than at the foot of one, so the action does
        not read as belonging to whichever column it sits under.
        """
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.buttons = mark_primary(QPushButton("OK"))
        self.buttons.clicked.connect(self.accept)
        self.buttons.setToolTip("Start model evaluation with the configured parameters.\nEvaluation will run in the background.")
        button_layout.addWidget(self.buttons)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close this dialog without starting evaluation.")
        button_layout.addWidget(self.cancel_button)

        self.main_layout.addLayout(button_layout)

    def browse_model_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Model File")
        if file_path:
            self.model_edit.setText(file_path)

    def browse_dataset_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Dataset Directory")
        if dir_path:
            self.dataset_edit.setText(dir_path)

    def browse_dataset_yaml(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select YAML File", "", "YAML Files (*.yaml)")
        if file_path:
            self.dataset_edit.setText(file_path)

    def browse_save_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Save Directory")
        if dir_path:
            self.save_dir_edit.setText(dir_path)

    def accept(self):
        self.evaluate_model()
        super().accept()

    def build_combined_split_yaml(self, data_yaml):
        """
        Write a throwaway data YAML whose splits are the union of the original
        train/val/test image sources. The original YAML is never modified.

        Args:
            data_yaml (str): Path to the original dataset YAML.

        Returns:
            str: Path to the temporary YAML file (the caller owns deleting it).
        """
        # Let ultralytics resolve 'path', the split entries, names and masks_dir exactly as
        # it would on a normal run, so the union below is already absolute and consistent.
        data = check_det_dataset(data_yaml)

        combined = []
        for key in ("train", "val", "test"):
            entry = data.get(key)
            if not entry:
                continue
            for item in (entry if isinstance(entry, list) else [entry]):
                # Forward slashes throughout, matching how Rasters store paths
                item = Path(item).as_posix()
                # Splits may share a source (or be listed twice); count each image once
                if item not in combined:
                    combined.append(item)

        if not combined:
            raise ValueError(f"No train, val, or test splits found in {data_yaml}")

        # Every split key gets the union, so whichever one the validator reads it sees
        # all the images. Labels are re-scanned because the combined label cache hash
        # will not match the per-split one.
        merged = {
            'path': Path(data.get('path') or Path(data_yaml).parent).as_posix(),
            'train': list(combined),
            'val': list(combined),
            'test': list(combined),
            'names': data['names'],
            'nc': len(data['names']),
        }
        if data.get('masks_dir'):
            merged['masks_dir'] = data['masks_dir']

        fd, temp_path = tempfile.mkstemp(prefix='data_all_', suffix='.yaml')
        with os.fdopen(fd, 'w') as f:
            yaml.safe_dump(merged, f, default_flow_style=False)

        print(f"Evaluating on merged splits ({len(combined)} sources): {temp_path}")
        return temp_path

    def get_evaluation_parameters(self):
        params = {
            'exist_ok': True,
        }
        params['task'] = self.task
        params['model'] = self.model_edit.text()
        params['data'] = self.dataset_edit.text()
        params['save_dir'] = self.save_dir_edit.text()
        params['name'] = self.name_edit.text()
        params['split'] = self.split_combo.currentText()
        params['imgsz'] = int(self.imgsz_spinbox.value())
        params['batch'] = int(self.batch_spinbox.value())
        params['conf'] = float(self.conf_spinbox.value())
        
        if self.task != 'classify':
            params['iou'] = float(self.iou_spinbox.value())
            params['max_det'] = int(self.max_det_spinbox.value())
            params['agnostic_nms'] = self.agnostic_nms_combo.currentText() == "True"
            params['single_cls'] = self.single_cls_combo.currentText() == "True"
            
        params['augment'] = self.augment_combo.currentText() == "True"
        params['workers'] = int(self.workers_spinbox.value())
        
        now = datetime.datetime.now()
        now = now.strftime("%Y-%m-%d_%H-%M-%S")
        params['name'] = params['name'] if params['name'] else now
        save_dir = params['save_dir']
        save_dir = Path(save_dir) / params['name']
        params['save_dir'] = save_dir
        return params

    def evaluate_model(self):
        self.params = self.get_evaluation_parameters()
        try:
            if self.params['split'] == "All":
                # Merge the splits into a temp YAML and evaluate that as 'val'
                temp_yaml = self.build_combined_split_yaml(self.params['data'])
                self.params['data'] = temp_yaml
                self.params['split'] = 'val'
                self.params['_temp_data_yaml'] = temp_yaml

            self.model = YOLO(self.params['model'], task=self.params['task'])
            self.worker = EvaluateModelWorker(self.model, self.params)
            self.worker.evaluation_started.connect(self.on_evaluation_started)
            self.worker.evaluation_completed.connect(self.on_evaluation_completed)
            self.worker.evaluation_error.connect(self.on_evaluation_error)
            self.worker.eval_status.connect(self.on_eval_status)
            self.worker.eval_metrics.connect(self.on_eval_metrics)
            self.worker.start()
            
            del self.model
            gc.collect()
            empty_cache()
            
        except Exception as e:
            error_message = f"An error occurred when evaluating model: {e}"
            QMessageBox.critical(self, "Error", error_message)
            print(error_message)

    def on_evaluation_started(self):
        message = "Model evaluation has commenced.\nMonitor the console for real-time progress."
        QMessageBox.information(self, "Model Evaluation Status", message)

    def on_evaluation_completed(self):
        message = "Model evaluation has successfully been completed."
        QMessageBox.information(self, "Model Evaluation Status", message)

    def on_evaluation_error(self, error_message):
        QMessageBox.critical(self, "Error", error_message)
    
    def on_eval_status(self, message):
        """
        Handle evaluation status updates.

        Args:
            message (str): The status message.
        """
        # Update MainWindow status bar if available
        if hasattr(self, 'main_window') and hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage(message, 5000)
    
    def on_eval_metrics(self, metrics_dict):
        """
        Handle evaluation metrics when complete.

        Args:
            metrics_dict (dict): Dictionary of evaluation metrics.
        """
        # Update MainWindow status bar with completion message
        if hasattr(self, 'main_window') and hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage("Evaluation completed successfully", 5000)
