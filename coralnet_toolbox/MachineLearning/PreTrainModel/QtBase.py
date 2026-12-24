import os
import datetime
import traceback
from pathlib import Path

import lightly_train

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
                             QGroupBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QFileDialog, QLabel, QAbstractItemView,
                             QFormLayout, QComboBox, QSpinBox, QDoubleSpinBox, 
                             QLineEdit, QWidget, QScrollArea, QFrame, QMessageBox, QTabWidget, QSizePolicy)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.MachineLearning.RunLog import capture_run_log

from coralnet_toolbox.Icons import get_icon, get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class PretrainModelWorker(QThread):
    """
    Worker thread for pre-training a YOLO encoder using the lightly_train API.

    Signals:
        training_started: Emitted when the training starts.
        training_completed: Emitted when the training completes.
        training_error: Emitted when an error occurs during training.
        training_status: Emitted with status message updates.
    """
    training_started = pyqtSignal()
    training_completed = pyqtSignal()
    training_error = pyqtSignal(str)
    training_status = pyqtSignal(str)

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.output_dir = Path(self.params['project']) / self.params['name']

    def run(self):
        """Execute the LightlyTrain pretrain pipeline, saving its console output to the run folder."""
        with capture_run_log(self.output_dir / 'pretrain_log.txt'):
            self._pretrain()

    def _pretrain(self):
        """Execute the LightlyTrain pretrain pipeline."""
        try:
            self.training_started.emit()
            self.training_status.emit("Parsing directories for images...")
            
            # Extract list of image strings
            dataset = UnlabeledMultiDirDataset(self.params['data_dirs'])
            image_list = dataset.get_image_paths()
            
            if not image_list:
                raise ValueError("No valid images found in the provided directories.")
            
            # Ensure the model string has the 'ultralytics/' prefix required by LightlyTrain
            model_name = self.params['model']
            if not model_name.startswith("ultralytics/"):
                model_name = f"ultralytics/{model_name}"

            # Map device string to LightlyTrain accelerator ('gpu', 'cpu', 'mps')
            accelerator = "auto"

            self.training_status.emit("Initializing LightlyTrain pre-training...")

            # Core arguments for lightly_train.pretrain
            pretrain_kwargs = {
                'out': str(self.output_dir),
                'model': model_name,
                'data': image_list,
                'method': self.params.get('ssl_method', 'dinov2').lower(),
                'epochs': self.params.get('epochs', 300),
                'batch_size': self.params.get('batch', 32),
                'accelerator': accelerator,
                'precision': self.params.get('precision', '16-mixed'),
                'num_workers': self.params.get('workers', 4),
                'overwrite': True,
            }
            
            # Add teacher model for distillation method
            teacher_model = self.params.get('teacher_model')
            if teacher_model:
                pretrain_kwargs['method_args'] = {'teacher': teacher_model}
            
            # Handle resume/checkpoint logic
            resume_path = self.params.get('resume')
            if resume_path:
                if resume_path.endswith('.ckpt'):
                    # Resumes full training state (must be same 'out' directory)
                    pretrain_kwargs['resume_interrupted'] = True 
                else:
                    # Loads weights for a fresh training run
                    pretrain_kwargs['checkpoint'] = resume_path
            
            # Inject any custom UI parameters directly into kwargs
            for k, v in self.params.get('custom_kwargs', {}).items():
                pretrain_kwargs[k] = v

            # Start pre-training
            self.training_status.emit(
                f"Pre-training {model_name} for {pretrain_kwargs['epochs']} epochs. Check console for progress..."
            )
            
            # The highly abstracted API call
            lightly_train.pretrain(**pretrain_kwargs)
            
            self.training_status.emit("Pre-training completed successfully!")
            self.training_completed.emit()
            
        except Exception as e:
            err_msg = f"Error during pre-training: {e}\n\nTraceback:\n{traceback.format_exc()}"
            print(err_msg)
            self.training_error.emit(f"Error during pre-training: {e} (see console log)")


class UnlabeledMultiDirDataset:
    """
    Helper class that recursively loads unlabeled image paths from a list of directories.
    Provides a list of string paths to each image, which is passed directly to the 
    lightly_train.pretrain `data` argument.
    """
    def __init__(self, data_dirs):
        self.image_paths = []
        valid_exts = {'.jpg', '.jpeg', '.jfif', '.png', '.bmp', '.webp', '.tif', '.tiff'}
        
        for directory in data_dirs:
            for root, _, files in os.walk(directory):
                for file in files:
                    if Path(file).suffix.lower() in valid_exts:
                        self.image_paths.append(os.path.join(root, file))

    def get_image_paths(self):
        """Returns the list of absolute image paths."""
        return self.image_paths
    

class Base(QDialog):
    """
    Dialog for pre-training machine learning models using self-supervised learning (SSL).
    This targets the encoder backbone using unlabeled image datasets via LightlyTrain.
    
    :param main_window: MainWindow object
    :param parent: Parent widget
    """
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Pre-train Encoder (Self-Supervised Learning)")
        self.resize(1000, 600)

        # Set window settings
        self.setWindowFlags(Qt.Window |
                            Qt.WindowCloseButtonHint |
                            Qt.WindowMinimizeButtonHint |
                            Qt.WindowMaximizeButtonHint |
                            Qt.WindowTitleHint)

        # For holding parameters and UI elements
        self.params = {}
        self.custom_params = []
        self.data_dirs = []  # List to track selected directory paths
        self.custom_model_path = None  # Track custom model file path

        # Create the main layout
        self.layout = QVBoxLayout(self)

        # Build the UI sections
        self.setup_info_layout()
        
        # Create horizontal layout for data table (left) and parameters (right)
        content_layout = QHBoxLayout()
        
        # Left side: Data table
        self.data_group = self.create_data_layout()
        content_layout.addWidget(self.data_group, 1)  # stretch factor 1
        
        # Right side: Parameters in new order (Output, Architecture, Training)
        right_layout = QVBoxLayout()
        
        # Add Output Parameters first
        output_group = self.create_output_layout()
        right_layout.addWidget(output_group)
        
        # Add Encoder section
        encoder_group = self.create_encoder_layout()
        right_layout.addWidget(encoder_group)
        
        # Add Strategy Parameters
        strategy_group = self.create_strategy_layout()
        right_layout.addWidget(strategy_group)
        
        # Add Training Parameters
        params_group = self.create_parameters_layout()
        right_layout.addWidget(params_group, 1)

        # On a short screen the parameter list scrolls, rather than these being squashed
        for group in (output_group, encoder_group, strategy_group):
            group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        content_layout.addLayout(right_layout, 1)  # stretch factor 1
        
        self.layout.addLayout(content_layout)
        self.setup_buttons_layout()

    def setup_info_layout(self):
        group_box = QGroupBox("Information")
        layout = QVBoxLayout()
        info_label = QLabel(
            "Pre-train an Ultralytics encoder using self-supervised learning (SSL) on unlabeled data. "
            "Add one or more directories containing raw images to build your dataset. "
            "\n\nFor Distillation: Applies MSE loss between student and teacher networks on the same image. "
            "By default uses ViT-B/14 backbone from DINOv2 as teacher. Strong, identical augmentations are applied to both networks "
            "to ensure consistency. Inspired by 'Knowledge Distillation: A Good Teacher is Patient and Consistent'."
        )
        info_label.setWordWrap(True)
        info_label.setToolTip("Learn powerful image representations from unlabeled data.\nUse pre-trained models as starting points for detection/segmentation tasks.")
        layout.addWidget(info_label)
        group_box.setLayout(layout)
        self.layout.addWidget(group_box)

    def create_data_layout(self):
        """Create and return the data section as a group box (not added to main layout)."""
        group_box = QGroupBox("Pre-training Data (Unlabeled Images)")
        layout = QVBoxLayout()

        # Buttons Layout
        buttons_layout = QHBoxLayout()
        self.add_folder_btn = QPushButton("Add Folder...")
        self.add_folder_btn.clicked.connect(self.add_data_folder)
        self.add_folder_btn.setToolTip("Add a directory containing unlabeled images for pre-training.\nSupports: JPG, JPEG, JFIF, PNG, BMP, WebP, TIF, TIFF")

        self.remove_folder_btn = QPushButton("Remove Selected")
        self.remove_folder_btn.clicked.connect(self.remove_data_folder)
        self.remove_folder_btn.setEnabled(False)
        self.remove_folder_btn.setToolTip("Remove the selected folder from the pre-training dataset.")  

        buttons_layout.addWidget(self.add_folder_btn)
        buttons_layout.addWidget(self.remove_folder_btn)
        buttons_layout.addStretch() 

        # Table Widget setup
        self.data_table = QTableWidget(0, 2)
        self.data_table.setHorizontalHeaderLabels(["Directory Path", "Image Count"])
        
        header = self.data_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        
        self.data_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.data_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.data_table.itemSelectionChanged.connect(self.on_table_selection_changed)

        self.total_images_label = QLabel("<b>Total Images for Pre-training: 0</b>")
        self.total_images_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        layout.addLayout(buttons_layout)
        layout.addWidget(self.data_table)
        layout.addWidget(self.total_images_label)

        group_box.setLayout(layout)
        return group_box

    def setup_data_layout(self):
        """Deprecated: kept for backward compatibility. Use create_data_layout() instead."""
        pass

    def create_encoder_layout(self):
        """Create Encoder group box with tabified Standard and Custom Model options."""
        group_box = QGroupBox("Encoder")
        layout = QVBoxLayout()
        
        # Create tab widget
        tab_widget = QTabWidget()
        
        # Tab 1: Standard Models
        standard_tab = QWidget()
        standard_layout = QFormLayout(standard_tab)
        
        # Model Selection
        self.model_combo = QComboBox()
        standard_models = [
            'yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x',
            'yolo11n', 'yolo11s', 'yolo11m', 'yolo11l', 'yolo11x',
            'yolo26n', 'yolo26s', 'yolo26m', 'yolo26l', 'yolo26x',
            'rtdetr-l', 'rtdetr-x'
        ]
        self.model_combo.addItems(standard_models)
        self.model_combo.setCurrentText('yolo11n')
        self.model_combo.setToolTip("Student model architecture for pre-training.\nSmaller models (n/s) train faster; larger models (l/x) learn richer features.")
        standard_layout.addRow("Base Architecture:", self.model_combo)

        # Initialization
        self.weights_combo = QComboBox()
        self.weights_combo.addItems(["Use Pre-trained Weights (.pt)", "Initialize from Scratch (.yaml)"])
        self.weights_combo.setToolTip(
            "Start from pre-trained weights for faster convergence, or from scratch\n"
            "for full learning.")
        standard_layout.addRow("Initialization:", self.weights_combo)
        
        tab_widget.addTab(standard_tab, "Standard")
        
        # Tab 2: Custom Model
        custom_tab = QWidget()
        custom_layout = QFormLayout(custom_tab)
        
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("Optional .pt file")
        self.custom_model_edit.setReadOnly(True)
        self.custom_model_edit.setToolTip("Path to a custom .pt model file to use instead of standard models.\nWill override the 'Base Architecture' selection above.")
        self.custom_model_button = QPushButton("Browse...")
        self.custom_model_button.clicked.connect(self.browse_custom_model)
        self.custom_model_button.setToolTip("Browse for a custom model file.")
        
        custom_model_file_layout = QHBoxLayout()
        custom_model_file_layout.addWidget(self.custom_model_edit)
        custom_model_file_layout.addWidget(self.custom_model_button)
        
        custom_layout.addRow("Custom Model (.pt):", custom_model_file_layout)
        
        info_label = QLabel("When a custom model is selected, it will be used instead of the standard models above.")
        info_label.setWordWrap(True)
        info_label.setObjectName("noteLabel")
        custom_layout.addRow("", info_label)
        
        tab_widget.addTab(custom_tab, "Custom Model")
        
        layout.addWidget(tab_widget)
        group_box.setLayout(layout)
        return group_box
    
    def browse_custom_model(self):
        """Browse for a custom .pt model file."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Custom Model", "", "Model Files (*.pt)")
        if file_path:
            self.custom_model_path = file_path
            self.custom_model_edit.setText(file_path)

    def create_strategy_layout(self):
        """Create Strategy group box with SSL Method and Teacher Model."""
        group_box = QGroupBox("Strategy")
        layout = QFormLayout()

        # SSL Method
        self.ssl_method_combo = QComboBox()
        self.ssl_method_combo.addItems(["Distillation", "SimCLR", "MAE", "DINO", "DINOv2", "BYOL", "MoCo"])
        self.ssl_method_combo.setCurrentText("Distillation")
        self.ssl_method_combo.currentTextChanged.connect(self.on_ssl_method_changed)
        self.ssl_method_combo.setToolTip(
            "Self-supervised learning method:\n"
            "Distillation: knowledge transfer from teacher. Others: contrastive or\n"
            "reconstruction-based learning.")
        layout.addRow("SSL Method:", self.ssl_method_combo)

        # Teacher Model (only for Distillation)
        self.teacher_model_combo = QComboBox()
        dinov3_models = [
            'dinov3/vits16', 'dinov3/vits16plus', 'dinov3/vitb16', 'dinov3/vitl16',
            'dinov3/vitl16-sat493m', 'dinov3/vitl16plus', 'dinov3/vith16plus',
            'dinov3/vit7b16', 'dinov3/vit7b16-sat493m'
        ]
        dinov2_models = [
            'dinov2/vits14', 'dinov2/vitb14', 'dinov2/vitl14', 'dinov2/vitg14'
        ]
        teacher_models = ['dinov2/vitb14'] + dinov2_models + dinov3_models 
        self.teacher_model_combo.addItems(teacher_models)
        self.teacher_model_combo.setCurrentText('dinov2/vitb14')
        self.teacher_model_label = QLabel("Teacher Model:")
        layout.addRow(self.teacher_model_label, self.teacher_model_combo)
        
        # Set tooltip for teacher model
        teacher_tooltip = (
            "Teacher model for knowledge distillation. We use a ViT-B/14 backbone\n"
            "from DINOv2 by default.\n"
            "Supported models: DINOv3 variants and DINOv2 variants."
        )
        self.teacher_model_combo.setToolTip(teacher_tooltip)
        self.teacher_model_label.setToolTip(teacher_tooltip)

        group_box.setLayout(layout)
        return group_box
    
    def setup_model_ssl_layout(self):
        """Deprecated: kept for backward compatibility. Use create_encoder_layout() and create_strategy_layout() instead."""
        pass

    def create_model_ssl_layout(self):
        """Deprecated: Use create_encoder_layout() and create_strategy_layout() instead."""
        # This method is kept for backward compatibility but is no longer used
        pass

    def create_output_layout(self):
        group_box = QGroupBox("Output Parameters")
        form_layout = QFormLayout()

        self.project_edit = QLineEdit()
        self.project_button = QPushButton("Browse...")
        self.project_button.clicked.connect(self.browse_project_dir)
        self.project_edit.setToolTip("Directory where pre-trained model results will be saved.\nResults organized in subdirectories by training name.")
        self.project_button.setToolTip("Browse for a project directory.")
        project_layout = QHBoxLayout()
        project_layout.addWidget(self.project_edit)
        project_layout.addWidget(self.project_button)
        form_layout.addRow("Project:", project_layout)

        self.name_edit = QLineEdit()
        self.name_edit.setToolTip("Name for this pre-training run (creates subdirectory in Project).\nDefault: timestamp if left empty.")
        form_layout.addRow("Name:", self.name_edit)

        group_box.setLayout(form_layout)
        return group_box
    
    def setup_output_layout(self):
        """Deprecated: kept for backward compatibility. Use create_output_layout() instead."""
        pass

    def create_parameters_layout(self):
        group_box = QGroupBox("Training Parameters")
        group_layout = QVBoxLayout(group_box)

        form_widget = QWidget()
        form_layout = QFormLayout(form_widget)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(form_widget)
        group_layout.addWidget(scroll_area)

        # Epochs with recommendation tooltip
        self.epochs_spinbox = QSpinBox()
        self.epochs_spinbox.setMinimum(1)
        self.epochs_spinbox.setMaximum(10000)
        self.epochs_spinbox.setValue(500)
        epochs_tooltip = (
            "Number of training epochs. Recommended: 100-3000 for standard datasets.\n"
            "Distillation benefits from longer schedules; can extend to 10000 epochs\n"
            "for small datasets (<100k images)."
        )
        self.epochs_spinbox.setToolTip(epochs_tooltip)
        form_layout.addRow("Epochs:", self.epochs_spinbox)

        # Batch Size with recommendation tooltip
        self.batch_spinbox = QSpinBox()
        self.batch_spinbox.setMinimum(1)
        self.batch_spinbox.setMaximum(2048)
        self.batch_spinbox.setValue(256)
        batch_tooltip = (
            "Batch size for training. Recommended: 128-2048 for knowledge distillation.\n"
            "Knowledge distillation is agnostic to the choice of student backbone networks."
        )
        self.batch_spinbox.setToolTip(batch_tooltip)
        form_layout.addRow("Batch Size:", self.batch_spinbox)

        # Precision with updated default and tooltip
        self.precision_combo = QComboBox()
        self.precision_combo.addItems(["bf16-mixed", "16-mixed", "32-true", "bf16-true"])
        self.precision_combo.setCurrentText("bf16-mixed")
        precision_tooltip = (
            "Numeric precision mode for training. bf16-mixed offers a good balance\n"
            "between speed and accuracy.")
        self.precision_combo.setToolTip(precision_tooltip)
        form_layout.addRow("Precision:", self.precision_combo)

        # Workers
        self.workers_spinbox = QSpinBox()
        self.workers_spinbox.setMinimum(0)
        self.workers_spinbox.setMaximum(64)
        self.workers_spinbox.setValue(4)
        self.workers_spinbox.setToolTip(
            "Number of parallel workers for data loading.\n"
            "0 = main thread. Higher = faster loading (if CPU-bound). Adjust based on\n"
            "CPU availability.")
        form_layout.addRow("Dataloader Workers:", self.workers_spinbox)

        # Resume Checkpoint
        self.resume_edit = QLineEdit()
        self.resume_edit.setPlaceholderText("Optional .ckpt or .pt")
        self.resume_button = QPushButton("Browse...")
        self.resume_button.clicked.connect(self.browse_resume_checkpoint)
        self.resume_edit.setToolTip(
            "Resume from a checkpoint (.ckpt) or load model weights (.pt).\n"
            ".ckpt: continues training with saved optimizer state. .pt: fresh\n"
            "training from saved weights.")
        self.resume_button.setToolTip("Browse for a checkpoint or model file.")
        resume_layout = QHBoxLayout()
        resume_layout.addWidget(self.resume_edit)
        resume_layout.addWidget(self.resume_button)
        form_layout.addRow("Resume/Checkpoint:", resume_layout)

        # Custom Parameters
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        form_layout.addRow("", separator)
        
        self.add_param_button = QPushButton("Add Custom Parameter")
        self.add_param_button.clicked.connect(self.add_parameter_pair)
        self.add_param_button.setToolTip("Add a custom LightlyTrain parameter not available in standard controls.\nAllows fine-tuning of advanced training options.")
        form_layout.addRow("", self.add_param_button)

        self.custom_params_layout = QVBoxLayout()
        form_layout.addRow("", self.custom_params_layout)

        self.remove_param_button = QPushButton("Remove Parameter")
        self.remove_param_button.clicked.connect(self.remove_parameter_pair)
        self.remove_param_button.setEnabled(False)
        self.remove_param_button.setToolTip("Remove the most recently added custom parameter.")
        form_layout.addRow("", self.remove_param_button)

        return group_box
    
    def setup_parameters_layout(self):
        """Deprecated: kept for backward compatibility. Use create_parameters_layout() instead."""
        pass

    def setup_buttons_layout(self):
        buttons_layout = QHBoxLayout()
        self.ok_button = mark_primary(QPushButton("Start Pre-training"))
        self.ok_button.clicked.connect(self.accept)
        self.ok_button.setToolTip("Start self-supervised pre-training with the configured parameters.\nTraining will run in the background.")

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close this dialog without starting pre-training.")

        buttons_layout.addStretch()
        buttons_layout.addWidget(self.ok_button)
        buttons_layout.addWidget(self.cancel_button)
        self.layout.addLayout(buttons_layout)

    # --- Data Folder Logic ---
    def add_data_folder(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if not dir_path or dir_path in self.data_dirs:
            return  

        image_extensions = {'.jpg', '.jpeg', '.jfif', '.png', '.bmp', '.webp', '.tif', '.tiff'}
        image_count = 0
        
        if hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage(
                f"Scanning {os.path.basename(dir_path)} for images...", 5000)
            
        for root, _, files in os.walk(dir_path):
            for file in files:
                if Path(file).suffix.lower() in image_extensions:
                    image_count += 1
                    
        if hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().clearMessage()
                    
        if image_count == 0:
            QMessageBox.warning(self, "No Images Found", f"No supported images found in {dir_path}")
            return

        self.data_dirs.append(dir_path)
        row_idx = self.data_table.rowCount()
        self.data_table.insertRow(row_idx)
        
        self.data_table.setItem(row_idx, 0, QTableWidgetItem(dir_path))
        
        count_item = QTableWidgetItem(f"{image_count:,}")
        count_item.setTextAlignment(Qt.AlignCenter)
        self.data_table.setItem(row_idx, 1, count_item)
        
        self.update_total_image_count()

    def remove_data_folder(self):
        selected_rows = sorted(set(item.row() for item in self.data_table.selectedItems()), reverse=True)
        for row in selected_rows:
            dir_path = self.data_table.item(row, 0).text()
            if dir_path in self.data_dirs:
                self.data_dirs.remove(dir_path)
            self.data_table.removeRow(row)
        self.update_total_image_count()

    def on_table_selection_changed(self):
        self.remove_folder_btn.setEnabled(len(self.data_table.selectedItems()) > 0)

    def on_ssl_method_changed(self, method):
        """Show/hide teacher model based on SSL method selection."""
        is_distillation = method == "Distillation"
        self.teacher_model_label.setVisible(is_distillation)
        self.teacher_model_combo.setVisible(is_distillation)

    def update_total_image_count(self):
        total = sum(int(self.data_table.item(r, 1).text().replace(',', '')) for r in range(self.data_table.rowCount()))
        self.total_images_label.setText(f"<b>Total Images for Pre-training: {total:,}</b>")

    # --- File/Directory Browsers ---
    def browse_project_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Project Directory")
        if dir_path:
            self.project_edit.setText(dir_path)

    def browse_resume_checkpoint(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Checkpoint", "", "Checkpoints (*.ckpt *.pt)")
        if file_path:
            self.resume_edit.setText(file_path)

    # --- Custom Parameters ---
    def add_parameter_pair(self):
        param_layout = QHBoxLayout()
        param_name = QLineEdit()
        param_name.setPlaceholderText("Kwarg name")
        param_value = QLineEdit()
        param_value.setPlaceholderText("Value")
        param_type = QComboBox()
        param_type.addItems(["string", "int", "float", "bool"])

        param_layout.addWidget(param_name)
        param_layout.addWidget(param_value)
        param_layout.addWidget(param_type)

        self.custom_params.append((param_name, param_value, param_type))
        self.custom_params_layout.addLayout(param_layout)
        self.remove_param_button.setEnabled(True)

    def remove_parameter_pair(self):
        if not self.custom_params:
            return
        self.custom_params.pop()
        layout_to_remove = self.custom_params_layout.itemAt(self.custom_params_layout.count() - 1)
        if layout_to_remove:
            while layout_to_remove.count():
                widget = layout_to_remove.takeAt(0).widget()
                if widget:
                    widget.deleteLater()
            self.custom_params_layout.removeItem(layout_to_remove)
        if not self.custom_params:
            self.remove_param_button.setEnabled(False)

    # --- Execution Logic ---
    def get_parameters(self):
        # Determine the model to use: custom model if provided, otherwise standard model
        if self.custom_model_path:
            model_name = self.custom_model_path
        else:
            use_pretrained = "Pre-trained" in self.weights_combo.currentText()
            base_ext = ".pt" if use_pretrained else ".yaml"
            model_name = f"{self.model_combo.currentText()}{base_ext}"

        params = {
            'data_dirs': self.data_dirs,
            'model': model_name,
            'ssl_method': self.ssl_method_combo.currentText(),
            'teacher_model': self.teacher_model_combo.currentText() if self.ssl_method_combo.currentText() == "Distillation" else None,
            'project': self.project_edit.text() or 'Data/Pretraining',
            'name': self.name_edit.text() or datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            'epochs': self.epochs_spinbox.value(),
            'batch': self.batch_spinbox.value(),
            'precision': self.precision_combo.currentText(),
            'workers': self.workers_spinbox.value(),
            'resume': self.resume_edit.text() if self.resume_edit.text() else None,
            'custom_kwargs': {}
        }

        for param_name_widget, param_value_widget, param_type_widget in self.custom_params:
            name = param_name_widget.text().strip()
            value = param_value_widget.text().strip()
            type_name = param_type_widget.currentText()
            
            if name:
                if type_name == "bool":
                    params['custom_kwargs'][name] = value.lower() == "true"
                elif type_name == "int":
                    try: params['custom_kwargs'][name] = int(value)
                    except ValueError: params['custom_kwargs'][name] = value
                elif type_name == "float":
                    try: params['custom_kwargs'][name] = float(value)
                    except ValueError: params['custom_kwargs'][name] = value
                else:
                    params['custom_kwargs'][name] = value

        return params

    def accept(self):
        if not self.data_dirs:
            QMessageBox.warning(self, "Missing Data", "Please add at least one folder of images for pre-training.")
            return
        self.pretrain_model()
        super().accept()

    def pretrain_model(self):
        self.params = self.get_parameters()
        
        self.worker = PretrainModelWorker(self.params)
        
        self.worker.training_started.connect(self.on_training_started)
        self.worker.training_completed.connect(self.on_training_completed)
        self.worker.training_error.connect(self.on_training_error)
        self.worker.training_status.connect(self.on_training_status)
        
        self.worker.start()

    def on_training_started(self):
        QMessageBox.information(self, "Pre-training Initialized", 
                                "Lightly pre-training has commenced.\nMonitor the console for real-time progress.")
        
    def on_training_error(self, error_message):
        QMessageBox.critical(self, "Error", error_message)
    
    def on_training_status(self, message):
        if hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage(message, 5000)
            
    def on_training_completed(self):
        output_dir = Path(self.params['project']) / self.params['name']
        QMessageBox.information(
            self, 
            "Pre-training Completed", 
            f"Pre-training completed successfully."
        )