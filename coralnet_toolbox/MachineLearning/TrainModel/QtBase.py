import os
import gc
import yaml
import uuid
import datetime
import functools
import traceback
import ujson as json
from pathlib import Path

from torch.cuda import empty_cache

from ultralytics import YOLO
import ultralytics.data.build as detection_build
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.dataset import SemanticDataset
from ultralytics.data.dataset import PolygonSemanticDataset
import ultralytics.models.yolo.classify.train as train_build
from ultralytics.data.dataset import ClassificationDataset

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QFileDialog, QScrollArea, QMessageBox, QWidget, QVBoxLayout,
                             QLabel, QLineEdit, QDialog, QHBoxLayout, QPushButton, QComboBox,
                             QFormLayout, QTabWidget, QDoubleSpinBox, QGroupBox, QFrame, QSpinBox)


from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.MachineLearning.Callbacks import TrainingSignalEmitter
from coralnet_toolbox.MachineLearning.Callbacks import create_training_callbacks
from coralnet_toolbox.MachineLearning.Community.cfg import get_available_configs
from coralnet_toolbox.MachineLearning.TrainModel.ModelCatalog import ModelPicker, default_model, model_families
from coralnet_toolbox.MachineLearning.WeightedDataset import WeightedInstanceDataset
from coralnet_toolbox.MachineLearning.WeightedDataset import WeightedSemanticDataset
from coralnet_toolbox.MachineLearning.WeightedDataset import WeightedClassificationDataset
from coralnet_toolbox.MachineLearning.WeightedDataset import WeightedPolygonSemanticDataset
from coralnet_toolbox.MachineLearning.EvaluateModel.QtBase import EvaluateModelWorker
from coralnet_toolbox.MachineLearning.RoundAverage import (AVERAGE_WEIGHTS, average_weights,
                                                           round_scores, write_scores)
from coralnet_toolbox.MachineLearning.RunLog import capture_run_log
from coralnet_toolbox.paths import resolve_weights

from coralnet_toolbox.dino import dino_freeze_list
from coralnet_toolbox.pyspacer import (CORALNET_WEIGHTS_NAME, convert_coralnet_weights,
                                       is_coralnet_weights, restore_pyspacer_architecture)

from coralnet_toolbox.MachineLearning.PUDetection import (
    IGNORE_CONF, IGNORE_CONF_MAX, IGNORE_CONF_MIN, PU_MODELS_NOTE, PU_THRESHOLD_NOTE,
    PU_TRAINERS, install_union_stopping, pu_can_start_from,
    pu_trainer_for, pu_unavailable_tooltip, supports_pu, _has_rtdetr_head)

from coralnet_toolbox.Icons import get_window_icon


# Maps a task to the persistent Train Model dialog held by the MainWindow
TASK_TO_TRAIN_DIALOG = {
    'classify': 'classify_train_model_dialog',
    'detect': 'detect_train_model_dialog',
    'segment': 'segment_train_model_dialog',
    'semantic': 'semantic_train_model_dialog',
}

# Maps the yolo-tiler annotation type used by the Tile Dataset dialogs to a task
ANNOTATION_TYPE_TO_TASK = {
    'image_classification': 'classify',
    'object_detection': 'detect',
    'instance_segmentation': 'segment',
    'semantic_segmentation': 'semantic',
}


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def prompt_train_model(parent, title, text):
    """
    Show a dataset completion message with an additional "Train Model" button.

    Args:
        parent: The dialog showing the message.
        title (str): Window title of the message box.
        text (str): Message body.

    Returns:
        bool: True if the user chose to continue on to training.
    """
    msg_box = QMessageBox(parent)
    msg_box.setIcon(QMessageBox.Information)
    msg_box.setWindowTitle(title)
    msg_box.setText(text)
    ok_button = msg_box.addButton(QMessageBox.Ok)
    train_button = msg_box.addButton("Train Model", QMessageBox.AcceptRole)
    train_button.setToolTip("Close this dialog and open the Train Model dialog for this dataset.")
    msg_box.setDefaultButton(ok_button)
    msg_box.exec_()

    return msg_box.clickedButton() is train_button


def get_task_for_annotation_type(annotation_type):
    """
    Get the training task matching a yolo-tiler annotation type.

    Args:
        annotation_type (str): The yolo-tiler annotation type.

    Returns:
        str or None: The task name, or None when unknown.
    """
    return ANNOTATION_TYPE_TO_TASK.get(annotation_type)


def resolve_data_path(task, dataset_dir):
    """
    Get the path the Train Model dialog expects for a dataset directory.

    Classification trains from the dataset directory itself; the other tasks
    train from the data.yaml file within it.

    Args:
        task (str): The task name.
        dataset_dir (str): Path to the exported or tiled dataset directory.

    Returns:
        str: Path to the dataset directory or its data.yaml file.
    """
    if task == 'classify':
        return dataset_dir

    return os.path.join(dataset_dir, 'data.yaml')


def open_train_model_dialog(main_window, task, dataset_dir):
    """
    Prefill and open the Train Model dialog for a freshly created dataset.

    Injects the dataset path and class mapping, and points the training output at
    a timestamped run inside the dataset's own "results" folder.

    Args:
        main_window: The MainWindow object holding the Train Model dialogs.
        task (str): One of 'classify', 'detect', 'segment', 'semantic'.
        dataset_dir (str): Path to the exported or tiled dataset directory.
    """
    dialog_attr = TASK_TO_TRAIN_DIALOG.get(task)
    dialog = getattr(main_window, dialog_attr, None) if dialog_attr else None

    if dialog is None:
        QMessageBox.warning(main_window, "Train Model", f"Unknown task type for training: {task}")
        return

    data_path = resolve_data_path(task, dataset_dir)
    if not os.path.exists(data_path):
        QMessageBox.warning(main_window, "Train Model", f"Could not find the dataset at:\n{data_path}")
        return

    # Inject the dataset path
    dialog.dataset_edit.setText(data_path)

    # Inject the class mapping written alongside the dataset, if present
    class_mapping_path = os.path.join(dataset_dir, 'class_mapping.json')
    if os.path.exists(class_mapping_path):
        try:
            with open(class_mapping_path, 'r') as json_file:
                dialog.class_mapping = json.load(json_file)
            dialog.mapping_edit.setText(class_mapping_path)
        except Exception as e:
            print(f"Warning: Failed to load class mapping from {class_mapping_path}: {e}")

    # Training results land in <dataset_dir>/results/<timestamp>
    project_dir = os.path.join(dataset_dir, 'results')
    run_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    try:
        os.makedirs(os.path.join(project_dir, run_name), exist_ok=True)
    except Exception as e:
        QMessageBox.warning(main_window, "Train Model", f"Failed to create the results directory: {e}")
        return

    dialog.project_edit.setText(project_dir)
    dialog.name_edit.setText(run_name)

    if hasattr(main_window, 'untoggle_all_tools'):
        main_window.untoggle_all_tools()

    dialog.exec_()


def open_train_model_dialog_later(main_window, task, dataset_dir):
    """
    Open the Train Model dialog once the currently closing dialog has gone away.

    Args:
        main_window: The MainWindow object holding the Train Model dialogs.
        task (str): One of 'classify', 'detect', 'segment', 'semantic'.
        dataset_dir (str): Path to the exported or tiled dataset directory.
    """
    QTimer.singleShot(0, lambda: open_train_model_dialog(main_window, task, dataset_dir))


def encoder_freeze_list(model, fraction):
    """
    Get Ultralytics' `freeze` entries for the bottom `fraction` of a model's encoder.

    The encoder is every top-level layer but the head, and the fraction is taken
    of its layers, bottom first. Ultralytics freezes a parameter when its name
    contains 'model.<entry>.', so an entry can name a top-level layer ('3') or a
    module inside one ('0.m.5').

    A Community classification model wraps its whole backbone in one TorchVision
    layer, so at the top level there is nothing to take a fraction of:
    int(1 * 0.75) is 0, and any fraction under 1.0 froze nothing. When the encoder
    is a single layer, the fraction is taken of the modules inside it instead. For
    EfficientNet-B0, CoralNet's weights included, those are the stem, the seven
    stages and the head convolution.

    Args:
        model (nn.Module): The Ultralytics model, e.g. YOLO(...).model.
        fraction (float): Fraction of encoder layers to freeze, 0 to 1.

    Returns:
        tuple: (list of str entries for Ultralytics' `freeze`, number of layers the
            fraction was taken of, share of encoder parameters frozen).
    """
    encoder = model.model[:-1]
    units = [str(i) for i in range(len(encoder))]
    if len(encoder) == 1:
        # Step through single-child wrappers: TorchVision keeps the network in .m
        prefix, children = '0', list(encoder[0].named_children())
        while len(children) == 1:
            name, module = children[0]
            prefix, children = f'{prefix}.{name}', list(module.named_children())
        inner = [f'{prefix}.{name}' for name, child in children if any(True for _ in child.parameters())]
        if len(inner) > 1:
            units = inner

    entries = units[:int(len(units) * fraction)]
    total = frozen = 0
    for name, p in encoder.named_parameters():
        total += p.numel()
        if any(name.startswith(f'{e}.') for e in entries):
            frozen += p.numel()
    return entries, len(units), frozen / max(total, 1)


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


# Starting learning rates. Ultralytics advises 1e-2 for SGD and 1e-3 for Adam and
# AdamW, but its default is SGD's whichever optimizer is picked.
ADAPTIVE_LR0 = 0.001
TRAINED_RTDETR_LR0 = 0.0001


def starting_rates(optimizer, trained_rtdetr=False):
    """The learning rates to train with, as defaults: anything the user set wins.

    With an optimizer chosen by hand, Ultralytics keeps SGD's rate for all of
    them and starts every bias at a rate of 0.1 during warmup. Either one can
    wreck a pretrained model within the first epoch. 'auto' picks its own rates
    and is left alone, with one exception: an RT-DETR already trained on these
    labels, which a first run's rate undoes.

    Measured with one run each, mAP50. Trained models, 202 images, 3 epochs.
    RT-DETR-L, 0.120 before training: auto 0.024, AdamW as Ultralytics has it
    0.001, with only the bias rate fixed 0.003, with only lr0 at 1e-4 0.001, with
    both 0.104. YOLO11n, 0.095 before: auto 0.131, AdamW as Ultralytics has it
    0.023, as set here 0.088. A stock RT-DETR-L is the opposite case, and is why
    trained_rtdetr is asked: on 200 images for 12 epochs auto reached 0.39, and
    1e-4 only 0.11.
    """
    optimizer = str(optimizer or 'auto').lower()
    if optimizer == 'auto':
        if trained_rtdetr:
            return {'optimizer': 'AdamW', 'lr0': TRAINED_RTDETR_LR0, 'warmup_bias_lr': 0.0}
        return {}
    if optimizer in ('sgd', 'musgd'):
        return {'warmup_bias_lr': 0.0}
    return {'lr0': TRAINED_RTDETR_LR0 if trained_rtdetr else ADAPTIVE_LR0, 'warmup_bias_lr': 0.0}


class TrainModelWorker(QThread):
    """
    Worker thread for training a model.

    Signals:
        training_started: Emitted when the training starts.
        training_completed: Emitted when the training completes.
        training_error: Emitted when an error occurs during training.
        training_status: Emitted with status message updates.
        epoch_completed: Emitted at end of each epoch with (epoch, total_epochs, losses_dict, lr).
    """
    training_started = pyqtSignal()
    training_completed = pyqtSignal()
    training_error = pyqtSignal(str)
    training_status = pyqtSignal(str)
    epoch_completed = pyqtSignal(int, int, dict, float)

    def __init__(self, params, device):
        """
        Initialize the TrainModelWorker.

        Args:
            params: A dictionary of parameters for training.
            device: The device to use for training (e.g., 'cpu' or 'cuda').
        """
        super().__init__()
        self.params = params
        self.device = device
        self.model = None
        self.model_path = None
        self.weighted = False
        # The dataset is positive-unlabeled: train with the PU trainer for this
        # task. Ours, not Ultralytics' -- popped in pre_run like `weighted`,
        # because model.train() rejects keys it does not know.
        self.pu_dataset = False
        # Which PU trainer, resolved from the task in setup_pu_training. Held
        # rather than looked up at the call site so the task check and the
        # choice of trainer cannot disagree: a segmentation run put through the
        # detection trainer builds a DetectionModel and never trains a mask.
        self.pu_trainer = None
        # The ignore band's threshold (PU Threshold), or None for the default.
        # Ours too, popped in pre_run and handed to the PU trainer in _train.
        self.pu_ignore_conf = None
        # Images the band leaves alone because nothing on them is unlabeled
        # (Active Learning's Mark Complete and Mark Negative). Ours too.
        self.pu_complete_images = ()
        # Stop on the union of fitness and recall rather than fitness alone
        # (PUDetection.UnionEarlyStopping). Ours too, popped in pre_run. A PU
        # run installs that stopper itself, so this matters for the others.
        self.union_stopping = False
        # Checkpoints of earlier rounds to average this run's last epoch with
        # (Active Learning's Round Average). Ours too, popped in pre_run.
        self.average_with = ()
        self.temp_data_yaml = None
        # Set when training reads straight from the project instead of a
        # dataset on disk; owns the patched dataset class and its scaffolding.
        self.in_place_dataset = None
        # Set by request_stop(); read after every batch. A round is minutes
        # long, and abandoning one has to be possible without killing the
        # application.
        self._stop_requested = False

    def request_stop(self):
        """Ask training to end cleanly, without killing the thread.

        Ultralytics' own early stopping sets ``trainer.stop``. The trainer reads
        it between batches as well as between epochs, and whichever one breaks
        the loop, it still validates and saves on the way out -- so a stopped
        round produces best.pt and a results.csv row. Killing the thread instead
        would leave the patched dataset class installed.

        What follows training is skipped as well: a run the user abandoned
        should not then pay for a full test-set evaluation.
        """
        self._stop_requested = True

    def _stop_if_requested(self, trainer):
        """Callback: end the run if request_stop() was called."""
        if self._stop_requested:
            try:
                trainer.stop = True
            except Exception:
                pass

    def pre_run(self):
        """
        Set up the model and prepare parameters for training.
        """
        try:
            # Extract model path
            self.model_path = self.params.pop('model', None)
            # Private marker; must not reach model.train()
            self.in_place_dataset = self.params.pop('in_place_dataset', None)
            # Private flags; must not reach model.train() either
            self.pu_dataset = bool(self.params.pop('pu_dataset', False))
            self.pu_ignore_conf = self.params.pop('pu_ignore_conf', None)
            self.pu_complete_images = tuple(self.params.pop('pu_complete_images', None) or ())
            self.union_stopping = bool(self.params.pop('union_stopping', False))
            self.average_with = tuple(self.params.pop('average_with', None) or ())
            # The dropdown names a community model by its yaml's file name, which
            # ultralytics cannot find on its own; hand it the full path.
            community_configs = get_available_configs(task=self.params['task'])
            if self.model_path in community_configs:
                self.model_path = community_configs[self.model_path]
            self.weighted = self.set_weighted_dataset()
            if self.in_place_dataset is not None:
                # Swaps in the dataset class that reads from the project. Done
                # after set_weighted_dataset so it wins the shared patch slot,
                # which its own class folds weighted sampling into.
                self.in_place_dataset.install(weighted=bool(self.weighted))
            if is_coralnet_weights(self.model_path):
                if self.params['task'] != 'classify':
                    raise ValueError(f"{os.path.basename(self.model_path)} is CoralNet's EfficientNet-B0, "
                                     f"a classification backbone. Train it from Train Classification Model.")
                # PySpacer's checkpoint is not an Ultralytics model. The converted one
                # is written into the run folder, so args.yaml names a file that exists.
                # The dropdown names it bare; resolve_weights finds the weights folder copy.
                self.model_path = convert_coralnet_weights(
                    resolve_weights(self.model_path), os.path.join(self.params['project'], self.params['name']))
            # Load the model (8.3.141) YOLO handles RTDETR
            self.model = YOLO(resolve_weights(self.model_path))
            # Set the task in the model itself
            self.model.task = self.params['task']
            self.set_starting_rates()
            # Positive-unlabeled training, once the model exists to be asked.
            self.setup_pu_training()
            # Freeze layers, freeze encoder
            freeze_layers = self.params.pop('freeze_layers', None)
            dino_layers = dino_freeze_list(self.model.model)

            if dino_layers:
                # A DINO backbone is never trained, whatever Freeze Layers says: only
                # the layers after it learn. It has to go through `freeze`, since the
                # trainer re-enables gradients on every parameter `freeze` does not name.
                if freeze_layers:
                    print("Freeze Layers is ignored for a DINO backbone, which is always frozen.")
                freeze_layers = dino_layers
                print("DINO backbone frozen; training the layers after it.")
            elif freeze_layers:
                freeze_layers, num_layers, share = encoder_freeze_list(self.model.model, freeze_layers)
                print(f"Encoder layers frozen ({len(freeze_layers)} of {num_layers}, "
                      f"{share:.0%} of encoder weights)")
            else:
                freeze_layers = []

            # Set the freeze parameter for ultralytics
            self.params['freeze'] = freeze_layers

            # Dataset YAMLs exported by this toolbox (or produced by yolo-tiler) can have
            # train/val/test baked in as absolute paths from wherever they were created;
            # moving or sharing the dataset folder then leaves them pointing nowhere.
            # Rerooting exists to repair exported yamls carrying absolute paths
            # from another machine. An in-place yaml was written moments ago
            # against paths that resolve here, so it is left alone.
            data_path = self.params.get('data')
            if (self.in_place_dataset is None
                    and isinstance(data_path, str)
                    and data_path.lower().endswith(('.yaml', '.yml'))):
                self.params['data'] = self._reroot_dataset_yaml(data_path)

        except Exception as e:
            print(f"Error during setup: {e}\n\nTraceback:\n{traceback.format_exc()}")
            # Not emitted here: _train() catches the re-raise and emits once.
            # Emitting in both places put up two critical dialogs per failure.
            raise

    def _reroot_dataset_yaml(self, data_yaml_path):
        """
        Rewrite a dataset YAML's train/val/test paths relative to its own current folder
        if the paths stored inside it no longer exist (e.g. the dataset was moved, copied,
        or shared to a different machine after being created with absolute paths).

        Args:
            data_yaml_path (str): Path to the dataset YAML file selected for training.

        Returns:
            str: The original path if nothing needed fixing, otherwise the path to a
                 corrected temporary copy of the YAML.
        """
        try:
            with open(data_yaml_path, 'r') as f:
                data = yaml.safe_load(f)
        except Exception:
            return data_yaml_path

        if not isinstance(data, dict):
            return data_yaml_path

        split_keys = ('train', 'val', 'test')
        if all(not data.get(key) or os.path.exists(str(data[key])) for key in split_keys):
            return data_yaml_path

        yaml_dir = os.path.dirname(os.path.abspath(data_yaml_path))
        old_root = data.get('path')

        fixed = dict(data)
        changed = False
        for key in split_keys:
            value = data.get(key)
            if not value or os.path.exists(str(value)):
                continue

            # Recover the split's path relative to the dataset's original root (recorded
            # in the YAML's own 'path' key), then check it actually exists under the
            # YAML's current folder before adopting it.
            if old_root:
                try:
                    rel = os.path.relpath(str(value), str(old_root))
                except ValueError:
                    rel = os.path.basename(str(value))
            else:
                rel = os.path.basename(str(value))
            rel = rel.replace(os.sep, '/')

            if os.path.exists(os.path.join(yaml_dir, rel)):
                # Store as a relative path (like a freshly exported dataset), not
                # absolute, so this copy stays portable if moved again.
                fixed[key] = rel
                changed = True

        if not changed:
            return data_yaml_path

        # No 'path' key: Ultralytics then resolves the relative split paths above
        # against wherever this YAML file itself currently lives.
        fixed.pop('path', None)

        # Written alongside the original (not the OS temp dir) so downstream logic that
        # derives the dataset root from os.path.dirname(params['data']) — e.g. locating
        # the 'test' folder for post-training evaluation — still finds it correctly.
        stem = os.path.splitext(os.path.basename(data_yaml_path))[0]
        temp_path = os.path.join(yaml_dir, f"{stem}_relative_path.yaml")
        with open(temp_path, 'w') as f:
            yaml.dump(fixed, f, default_flow_style=False)

        print(f"Note: Dataset YAML paths pointed to a missing location; using a corrected copy for this run: {temp_path}")
        self.temp_data_yaml = temp_path
        return temp_path

    def setup_pu_training(self):
        """Pick the PU trainer and check the model can run PU.

        Raising rather than quietly training without PU: the flag says the
        dataset is only partly labeled, and a run that silently trained it as
        fully labeled is worse than one that says why it will not start. Both
        dialogs already surface a setup error.

        The task has to be one PU has a trainer for -- detection or instance
        segmentation. ``supports_pu`` below answers a different question, about
        the head, and a Segment head passes it, so the task check is not
        redundant with it.
        """
        if not self.pu_dataset:
            return

        task = self.params.get('task')
        self.pu_trainer = pu_trainer_for(task, self.model)
        if self.pu_trainer is None:
            raise ValueError("PU Dataset training covers detection and instance "
                             f"segmentation only (task is '{task}').")

        supported, reason = supports_pu(self.model)
        if not supported:
            raise ValueError(f"PU Dataset training cannot run on "
                             f"{os.path.basename(str(self.model_path))}: {reason}")

    def _pu_progress(self, done, total):
        """Say how far the search for unlabeled objects is; False once stopped."""
        self.training_status.emit(f"PU: looking for unlabeled objects, {done} of {total} images...")
        return not self._stop_requested

    def set_starting_rates(self):
        """Fill in the learning rates nobody set; see starting_rates."""
        rates = starting_rates(self.params.get('optimizer'), self.is_trained_rtdetr())
        if not rates:
            return

        # 'auto' is replaced rather than filled in: it ignores any lr0 it is given.
        optimizer = rates.pop('optimizer', None)
        if optimizer:
            self.params['optimizer'] = optimizer
        for name, value in rates.items():
            self.params.setdefault(name, value)
        if 'lr0' in self.params:
            print(f"Training with {self.params['optimizer']} at a learning rate of {self.params['lr0']}.")

    def is_trained_rtdetr(self):
        """Whether this is an RT-DETR that already knows every label in the dataset.

        One class to one class counts whatever the two are called, because
        Ultralytics copies that head across as it is.
        """
        if not _has_rtdetr_head(self.model):
            return False
        try:
            with open(self.params['data'], encoding='utf-8') as f:
                names = (yaml.safe_load(f) or {}).get('names') or []
        except Exception:
            return False  # a dataset that cannot be read fails with its own message

        labels = set(names.values() if isinstance(names, dict) else names)
        if self.params.get('single_cls'):
            labels = {'item'}  # what Ultralytics renames them all to
        known = set((self.model.names or {}).values())
        return bool(labels) and (labels <= known or len(labels) == len(known) == 1)

    def set_weighted_dataset(self):
        """
        Determine whether to use a weighted dataset based on the UI parameters.

        Returns:
            bool: True if weighted sampling should be used, False otherwise.
        """
        weighted = self.params.pop('weighted', False)

        if not weighted:
            return False

        # Use the custom dataset class for weighted sampling
        if self.params['task'] == 'classify':
            train_build.ClassificationDataset = WeightedClassificationDataset
        elif self.params['task'] in ['detect', 'segment']:
            detection_build.YOLODataset = WeightedInstanceDataset
        elif self.params['task'] == 'semantic':
            # build_yolo_dataset picks between these two by the yaml's masks_dir and
            # never reads YOLODataset for this task
            detection_build.SemanticDataset = WeightedSemanticDataset
            detection_build.PolygonSemanticDataset = WeightedPolygonSemanticDataset
        else:
            return False

        # post_run() restores the original classes only when this is True
        return True

    def run(self):
        """
        Run the training process in a separate thread, saving its console output
        to the run folder.
        """
        log_path = Path(self.params['project']) / self.params['name'] / 'train_log.txt'
        with capture_run_log(log_path):
            self._train()

    def _train(self):
        """
        Run the training process.
        """
        try:
            # Emit signal to indicate training has started
            self.training_started.emit()

            # Set up the model and parameters
            self.pre_run()

            # Register training callbacks to emit signals
            signal_emitter = TrainingSignalEmitter()
            signal_emitter.training_status.connect(self.training_status.emit)
            signal_emitter.epoch_completed.connect(self.epoch_completed.emit)
            callbacks = create_training_callbacks(signal_emitter)
            for event, callback in callbacks.items():
                self.model.add_callback(event, callback)

            # Both hooks, because the trainer reads `stop` in both places:
            # after every batch (so Stop lands in seconds rather than waiting
            # out an epoch that can run for minutes) and again at epoch end.
            # Either way the break leaves `stop` set, so the trainer still
            # validates and still saves -- a stopped round keeps best.pt and
            # gets a results.csv row, it just carries a partial train loss.
            self.model.add_callback('on_train_batch_end', self._stop_if_requested)
            self.model.add_callback('on_train_epoch_end', self._stop_if_requested)

            # Model.train rebuilds the model from its yaml, which drops the PySpacer
            # padding and eps a CoralNet backbone needs. Puts them back on the model
            # and its EMA before the first batch; any other model is left alone.
            self.model.add_callback('on_pretrain_routine_end', restore_pyspacer_architecture)

            # Fired once the trainer has made its stock stopper, so this
            # replaces it before the first epoch.
            if self.union_stopping and not self.pu_dataset:
                self.model.add_callback('on_pretrain_routine_end', install_union_stopping)

            # Train the model. `trainer` is Ultralytics' own hook for a custom
            # trainer, so a PU run differs from a normal one by this argument and
            # nothing else -- same dataset class, callbacks, saving and validation.
            trainer = self.pu_trainer if self.pu_dataset else None
            if trainer is not None:
                # Ultralytics builds the trainer itself, so PU's settings travel
                # as constructor arguments rather than training parameters,
                # which it would refuse as unknown.
                trainer = functools.partial(trainer,
                                            pu_ignore_conf=self.pu_ignore_conf,
                                            pu_complete_images=self.pu_complete_images,
                                            pu_progress=self._pu_progress)
            self.model.train(**self.params, device=self.device, trainer=trainer)

            # Before the cleanup: scoring it reads the validation images the same
            # way training did.
            if self.average_with and not self._stop_requested:
                self.average_rounds()

            # Post-run cleanup
            self.post_run()

            # Evaluate the model after training. Not after a stop: evaluation is
            # a full pass over the test set, and running it is most of why Stop
            # looked like it had done nothing.
            if self._stop_requested:
                message = "Training stopped early; skipping the test-set evaluation."
                print(f"Note: {message}")
                self.training_status.emit(message)
            else:
                self.evaluate_model()

            # Emit signal to indicate training has completed
            self.training_completed.emit()

        except Exception as e:
            print(f"Error during training: {e}\n\nTraceback:\n{traceback.format_exc()}")
            # Put the dataset classes back on failure too. pre_run patches them
            # before the model is built and checked (PU refuses a model only once
            # it exists), and a patch left installed is what the next run's
            # install() would then save as the "original".
            try:
                self.post_run()
            except Exception:
                pass
            self.training_error.emit(f"Error during training: {e} (see console log)")
        finally:
            self._cleanup()

    def average_rounds(self):
        """Average this run's last epoch with the rounds before it, and score the result.

        Leaves average.pt and average.json in the run folder, for the dialog to
        compare with the round itself. A failure costs the average and not the
        round: what training saved is still there.
        """
        run_dir = os.path.join(self.params['project'], self.params['name'])
        weights = os.path.join(run_dir, 'weights')
        average = os.path.join(weights, AVERAGE_WEIGHTS)
        try:
            self.training_status.emit(f"Averaging with the last {len(self.average_with)} rounds...")
            average_weights([*self.average_with, os.path.join(weights, 'last.pt')], average)
            metrics = YOLO(average).val(data=self.params['data'],
                                        imgsz=self.params['imgsz'],
                                        batch=self.params['batch'],
                                        single_cls=bool(self.params.get('single_cls')),
                                        workers=self.params.get('workers', 0),
                                        device=self.device,
                                        plots=False,
                                        verbose=False,
                                        project=run_dir,
                                        name='average',
                                        exist_ok=True)
            write_scores(run_dir, round_scores(metrics.results_dict))
        except Exception as e:
            print(f"Warning: could not average this round with the ones before it: {e}")

    def post_run(self):
        """
        Clean up resources after training.
        """
        # Undo the in-place patch first: it replaced whatever the weighted
        # branch installed, so restoring in the other order would leave the
        # in-place class in place for the next run.
        if self.in_place_dataset is not None:
            self.in_place_dataset.remove()
            self.in_place_dataset = None

        # Revert to the original dataset class without weighted sampling
        if self.weighted and self.params['task'] == 'classify':
            train_build.ClassificationDataset = ClassificationDataset
        elif self.weighted and self.params['task'] in ['detect', 'segment']:
            detection_build.YOLODataset = YOLODataset
        elif self.weighted and self.params['task'] == 'semantic':
            detection_build.SemanticDataset = SemanticDataset
            detection_build.PolygonSemanticDataset = PolygonSemanticDataset

    def evaluate_model(self):
        """
        Evaluate the model after training.
        """
        try:           
            # Check that there is a test folder
            if self.params['task'] == 'classify':
                test_folder = f"{self.params['data']}/test"
            else:  # detect, segment
                # params['data'] is the path to the dataset YAML file
                # so we need to get the parent folder and then look for the test folder
                test_folder = os.path.join(os.path.dirname(self.params['data']), "test")
                
            print(f"Note: Looking for test folder: {test_folder}")
            if not os.path.exists(test_folder):
                print("Warning: No test folder found in that location. Skipping evaluation.")
                return
            
            # Create an instance of EvaluateModelWorker and start it
            eval_params = {
                'data': self.params['data'],
                'imgsz': self.params['imgsz'],
                'split': 'test',  # Evaluate on the test set only
                'save_dir': Path(self.params['project']) / self.params['name'] / 'test'
            }

            # Create and start the worker thread
            eval_worker = EvaluateModelWorker(model=self.model,
                                              params=eval_params)

            eval_worker.evaluation_error.connect(self.on_evaluation_error)
            eval_worker.run()  # Run the evaluation synchronously (same thread)
            
        except Exception as e:
            print(f"Error during evaluation: {e}\n\nTraceback:\n{traceback.format_exc()}")
            self.training_error.emit(f"Error during evaluation: {e} (see console log)")

    def on_evaluation_started(self):
        """
        Handle the event when the evaluation starts.
        """
        pass

    def on_evaluation_completed(self):
        """
        Handle the event when the evaluation completes.
        """
        pass

    def on_evaluation_error(self, error_message):
        """
        Handle the event when an error occurs during evaluation.

        Args:
            error_message (str): The error message.
        """
        self.training_error.emit(error_message)

    def _cleanup(self):
        """
        Clean up resources after training.
        """
        if self.temp_data_yaml and os.path.exists(self.temp_data_yaml):
            try:
                os.remove(self.temp_data_yaml)
            except OSError:
                pass

        del self.model
        gc.collect()
        empty_cache()


class Base(QDialog):
    """
    Dialog for training machine learning models for image classification, object detection,
    and instance segmentation.

    :param main_window: MainWindow object
    :param parent: Parent widget
    """
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle("Train Model")
        self.resize(1000, 500)

        # Set window settings
        self.setWindowFlags(Qt.Window |
                            Qt.WindowCloseButtonHint |
                            Qt.WindowMinimizeButtonHint |
                            Qt.WindowMaximizeButtonHint |
                            Qt.WindowTitleHint)

        # Task
        self.task = None
        # For holding parameters
        self.params = {}
        self.custom_params = []
        # Best model weights
        self.model_path = None
        # Class mapping
        self.class_mapping = {}

        self.is_optimizing = False
        self.exported_model_path = None

        # The run this dialog started, if it is still going. The dialog closes
        # as soon as training begins -- it is modal, and holding the application
        # hostage for the length of a run would be worse -- but the object lives
        # on the MainWindow, so reopening it from the menu comes back to this
        # same instance with its worker still attached. That is what makes Stop
        # reachable at all.
        self.worker = None

        # Task specific parameters
        self.imgsz = 640
        self.batch = 4

        # Two columns: the setup fields on the left, the long scrolling list of
        # training parameters on the right. Stacked in one column the dialog
        # wanted 1000 px of height against 450 of width, so the parameters were
        # reached by scrolling a scroll area inside a scrolling dialog.
        main_layout = QVBoxLayout(self)
        columns_layout = QHBoxLayout()

        left_column = QVBoxLayout()
        right_column = QVBoxLayout()
        columns_layout.addLayout(left_column, 1)
        columns_layout.addLayout(right_column, 1)
        main_layout.addLayout(columns_layout, 1)

        # Subclasses add their dataset group to self.layout, so it has to stay
        # the left column for them to keep working unchanged.
        self.layout = left_column
        self.left_layout = left_column
        self.right_layout = right_column
        self.main_layout = main_layout

        # Create the info layout
        self.setup_info_layout()
        # Create the dataset layout
        self.setup_dataset_layout()
        # Create the output layout
        self.setup_output_layout()
        # Create the model layout (new)
        self.setup_model_layout()
        # Positive-Unlabeled, below it: not an Ultralytics parameter, and it
        # watches the model widgets the line above creates.
        self.setup_pu_layout()
        # Push the left column's groups to the top; the right column carries the
        # height, so the left one should not stretch to match it.
        self.layout.addStretch(1)
        # Create and set up the parameters layout
        self.setup_parameters_layout()
        # Create the buttons layout
        self.setup_buttons_layout()

    def setup_info_layout(self):
        """
        Set up the layout and widgets for the info layout.
        """
        group_box = QGroupBox("Information")
        layout = QVBoxLayout()

        # Create a QLabel with explanatory text and hyperlink
        info_label = QLabel(
            "Train a model on a dataset that has already been exported to disk. "
            "Choose the dataset and a starting model on the left, and set how it "
            "trains on the right.<br>"
            "Training runs in the background and writes to the Project / Name "
            "folder, one run per training.<br>"
            "Details on the individual parameters can be found in the "
            "<a href='https://docs.ultralytics.com/modes/train/'>"
            "Ultralytics training documentation</a>.")

        info_label.setOpenExternalLinks(True)
        info_label.setWordWrap(True)
        info_label.setToolTip(
            "To train directly from the annotations in the open project instead of an\n"
            "exported dataset, use AI-Assist > Active Learning.")
        layout.addWidget(info_label)

        group_box.setLayout(layout)
        self.layout.addWidget(group_box)

    def setup_dataset_layout(self):
        raise NotImplementedError("Subclasses must implement this method.")

    def setup_model_layout(self):
        """
        Set up the layout and widgets for the model selection with a tabbed interface.
        """
        group_box = QGroupBox("Model Selection")
        layout = QVBoxLayout()

        # Held on the dialog because the visible tab is what decides which model
        # trains. The dialog is long-lived -- one per task on the MainWindow,
        # re-shown rather than rebuilt -- so both fields keep whatever was last
        # put in them, and "whichever field is non-empty" cannot tell the two
        # apart. See selected_model().
        tab_widget = QTabWidget()
        self.model_tabs = tab_widget

        # Tab 1: Select model from dropdown
        model_select_tab = QWidget()
        model_select_layout = QFormLayout(model_select_tab)

        # One dropdown, its models grouped under a heading per family
        self.model_picker = ModelPicker(self)
        self.model_combo = self.model_picker.model_combo
        self.load_model_combobox()
        self.model_combo.setToolTip(
            "The pretrained model to train from, grouped by family.\n"
            "Larger models (n, s, m, l, x) are more accurate but slower.\n"
            "The box is editable, so any model name Ultralytics knows can be typed in.\n"
            "Used while this tab is the one selected, whatever the other tab holds.")
        model_select_layout.addRow("Model:", self.model_combo)

        self.model_combo_tab_index = tab_widget.addTab(model_select_tab, "Select Model")

        # Tab 2: Use existing model
        model_existing_tab = QWidget()
        model_existing_layout = QFormLayout(model_existing_tab)

        # Existing Model
        self.model_edit = QLineEdit()
        self.model_button = QPushButton("Browse...")
        self.model_button.clicked.connect(self.browse_model_file)
        self.model_edit.setToolTip(
            "Path to a previously trained model file (.pt or .onnx).\n"
            "Useful for fine-tuning or continuing interrupted training.\n"
            "Used only while this tab is the one selected, and training from it\n"
            "lowers the learning rate and skips warmup.\n"
            f"A file named {CORALNET_WEIGHTS_NAME} is read as CoralNet's EfficientNet-B0\n"
            "weights and trained as a new classifier (classification only).")
        self.model_button.setToolTip("Open file browser to select a model file.")
        model_layout = QHBoxLayout()
        model_layout.addWidget(self.model_edit)
        model_layout.addWidget(self.model_button)
        model_existing_layout.addRow("Existing Model:", model_layout)

        self.model_existing_tab_index = tab_widget.addTab(model_existing_tab, "Use Existing Model")

        layout.addWidget(tab_widget)
        group_box.setLayout(layout)
        self.layout.addWidget(group_box)
        
    def setup_output_layout(self):
        """
        Set up the layout and widgets for the output directory.
        """
        group_box = QGroupBox("Output Parameters")
        form_layout = QFormLayout()

        # Project
        self.project_edit = QLineEdit()
        self.project_button = QPushButton("Browse...")
        self.project_button.clicked.connect(self.browse_project_dir)
        self.project_edit.setToolTip("Root directory where training results will be saved.\nResults are organized in subdirectories by training name.\nDefault: 'Data/Training'.")
        self.project_button.setToolTip("Open file browser to select project directory.")
        project_layout = QHBoxLayout()
        project_layout.addWidget(self.project_edit)
        project_layout.addWidget(self.project_button)
        form_layout.addRow("Project:", project_layout)

        # Name
        self.name_edit = QLineEdit()
        self.name_edit.setToolTip("Name for this training run (creates subdirectory in Project folder).\nUseful for organizing multiple training experiments.\nDefault: Timestamp (YYYY-MM-DD_HH-MM-SS).")
        form_layout.addRow("Name:", self.name_edit)

        group_box.setLayout(form_layout)
        self.layout.addWidget(group_box)

    def setup_pu_layout(self):
        """Positive-Unlabeled training, in a group of its own.

        Not an Ultralytics setting: the ignore band is ours, and the worker pops
        both of these out of the parameters before model.train() ever sees them.
        So it sits apart from Training Parameters rather than reading as one more
        knob in that list -- it is a statement about the annotations.

        Runs after setup_model_layout because the controls watch the model
        widgets: which model is chosen decides whether PU can be offered at all.
        """
        # PU Dataset. Detection and instance segmentation only -- the ignore
        # band masks anchors of the v8 detection loss, and the segmentation loss
        # is built on that same loss, which the other tasks are not. Absent
        # rather than disabled elsewhere: a row that can never be used is a
        # question the user has to answer and then discover did not matter.
        self.pu_dataset_combo = None
        self.pu_threshold_spinbox = None
        if self.task not in PU_TRAINERS:
            return

        group_box = QGroupBox("Positive-Unlabeled")
        form_layout = QFormLayout()
        form_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.pu_dataset_combo = QComboBox()
        self.pu_dataset_combo.addItems(["True", "False"])
        # Off unless asked for: it is a statement about the data, and only
        # the user knows whether their images are fully annotated.
        self.pu_dataset_combo.setCurrentText("False")
        # Kept on the dialog so update_pu_availability can put it back
        # after a disabled model has replaced it with its reason.
        drew = "boxed" if self.task == 'detect' else "drew a polygon around"
        self.pu_dataset_tooltip = (
            f"Set True if this dataset is positive-unlabeled: you {drew} what you\n"
            "came for and left other real objects in the same images unlabeled.\n\n"
            "Normal training treats every unlabeled region as background, so it\n"
            "learns to stop finding the objects nobody got to. With this on, the\n"
            "model you start from first looks through the training images. Whatever it\n"
            "is fairly sure about where you drew nothing is dropped from the loss\n"
            "instead. Nothing is ever added to your labels.\n\n"
            "So it needs a model already trained on your labels: train once without it,\n"
            "then start from that model with this on.\n\n"
            "It protects a good model on sparsely labeled images, where normal training\n"
            "makes it worse. To make the model better, add annotations. Scores can read\n"
            "low either way, because a find nobody labeled counts as a mistake. The\n"
            "epoch with the best recall is kept as weights/recall_best.pt beside best.pt.\n\n"
            + ("Measured on detection only, not on segmentation.\n\n"
               if self.task != 'detect' else "")
            + PU_MODELS_NOTE)
        self.pu_dataset_combo.setToolTip(self.pu_dataset_tooltip)
        self.pu_dataset_label = QLabel("PU Dataset:")
        form_layout.addRow(self.pu_dataset_label, self.pu_dataset_combo)

        # The band's one setting, directly under the switch it belongs to.
        self.pu_threshold_spinbox = QDoubleSpinBox()
        self.pu_threshold_spinbox.setRange(IGNORE_CONF_MIN, IGNORE_CONF_MAX)
        self.pu_threshold_spinbox.setSingleStep(0.05)
        self.pu_threshold_spinbox.setDecimals(2)
        self.pu_threshold_spinbox.setValue(IGNORE_CONF)
        self.pu_threshold_spinbox.setToolTip(PU_THRESHOLD_NOTE)
        self.pu_threshold_label = QLabel("PU Threshold:")
        form_layout.addRow(self.pu_threshold_label, self.pu_threshold_spinbox)
        self.pu_dataset_combo.currentTextChanged.connect(self.update_pu_threshold_state)

        # The chosen model decides whether this can be offered at all,
        # and it can change after this runs. Both tabs are watched, plus
        # the tab bar itself, because which tab is in front is what picks
        # the model -- see selected_model().
        self.model_combo.currentTextChanged.connect(self.update_pu_availability)
        self.model_edit.textChanged.connect(self.update_pu_availability)
        self.model_tabs.currentChanged.connect(self.update_pu_availability)
        self.update_pu_availability()

        group_box.setLayout(form_layout)
        self.layout.addWidget(group_box)

    def setup_parameters_layout(self):
        """
        Set up the layout and widgets for the generic layout.
        """
        # Create helper function for boolean dropdowns
        def create_bool_combo():
            combo = QComboBox()
            combo.addItems(["True", "False"])
            return combo

        # Create parameters group box
        group_box = QGroupBox("Training Parameters")
        group_layout = QVBoxLayout(group_box)

        # Add import/export buttons at the top
        import_export_layout = QHBoxLayout()
        
        self.import_button = QPushButton("Import YAML")
        self.import_button.clicked.connect(self.import_parameters)
        self.import_button.setToolTip(
            "Load training parameters from a previously saved YAML file.\n"
            "Useful for reproducing training runs or applying settings across\n"
            "multiple experiments.")
        import_export_layout.addWidget(self.import_button)

        self.export_button = QPushButton("Export YAML")
        self.export_button.clicked.connect(self.export_parameters)
        self.export_button.setToolTip("Save current training parameters to a YAML file.\nUse this to document your training configuration or reuse it later.")
        import_export_layout.addWidget(self.export_button)
        
        # Add stretch to push buttons to the left
        import_export_layout.addStretch()
        
        group_layout.addLayout(import_export_layout)

        # Create a widget to hold the form layout
        form_widget = QWidget()
        form_layout = QFormLayout(form_widget)
        # QSpinBox/QDoubleSpinBox/QComboBox default to a "Preferred" (not "Expanding")
        # horizontal size policy, so ExpandingFieldsGrow would leave them stuck at their
        # sizeHint() width. AllNonFixedFieldsGrow stretches any field that isn't
        # explicitly Fixed, so these fields actually fill the available row width.
        form_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        # Create the scroll area
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(form_widget)
        
        group_layout.addWidget(scroll_area, 1)

        # Create parameters
        # Epochs
        self.epochs_spinbox = QSpinBox()
        self.epochs_spinbox.setMinimum(1)
        self.epochs_spinbox.setMaximum(1000)
        self.epochs_spinbox.setValue(100)
        self.epochs_spinbox.setToolTip("Total number of training iterations over the dataset.\nHigher values typically improve accuracy but increase training time.\nDefault: 100 epochs.")
        form_layout.addRow("Epochs:", self.epochs_spinbox)

        # Patience
        self.patience_spinbox = QSpinBox()
        self.patience_spinbox.setMinimum(1)
        self.patience_spinbox.setMaximum(1000)
        self.patience_spinbox.setValue(30)
        self.patience_spinbox.setToolTip(
            "Number of epochs with no improvement after which training stops (early\n"
            "stopping).\n"
            "Prevents overfitting and reduces wasted computation.\n"
            "Default: 30 epochs.")
        form_layout.addRow("Patience:", self.patience_spinbox)

        # Imgsz
        self.imgsz_spinbox = QSpinBox()
        self.imgsz_spinbox.setMinimum(16)
        self.imgsz_spinbox.setMaximum(4096)
        self.imgsz_spinbox.setValue(self.imgsz)
        self.imgsz_spinbox.setToolTip("Input image size for the neural network (in pixels).\nMust be a multiple of 32. Larger sizes improve accuracy but use more GPU memory.\nDefault: 640 pixels.")
        form_layout.addRow("Image Size:", self.imgsz_spinbox)

        # Batch
        self.batch_spinbox = QSpinBox()
        self.batch_spinbox.setMinimum(1)
        self.batch_spinbox.setMaximum(1024)
        self.batch_spinbox.setValue(self.batch)
        self.batch_spinbox.setToolTip("Number of images to process in each batch.\nLarger batches train faster but require more GPU memory.\nRecommended: 8-32 for most systems.")
        form_layout.addRow("Batch Size:", self.batch_spinbox)

        # Single Class (cls)
        self.single_class_combo = create_bool_combo()
        self.single_class_combo.setCurrentText("False")  # Default to False
        self.single_class_combo.setToolTip(
            "If True, treat all objects as a single class (useful for\n"
            "presence/absence detection).\n"
            "If False, distinguish between different object classes.\n"
            "Default: False (multi-class).")
        form_layout.addRow("Single Class:", self.single_class_combo)

        # Mask Ratio
        self.mask_ratio_spinbox = QSpinBox()
        self.mask_ratio_spinbox.setMinimum(1)
        self.mask_ratio_spinbox.setMaximum(32)
        self.mask_ratio_spinbox.setValue(4)
        self.mask_ratio_spinbox.setToolTip(
            "Downsample ratio for segmentation masks, affecting the resolution of\n"
            "masks used during training\n"
            "(e.g., 1 is native, 4 is 1/4th the resolution).")
        form_layout.addRow("Mask Ratio:", self.mask_ratio_spinbox)

        # Weighted Dataset
        self.weighted_combo = create_bool_combo()
        self.weighted_combo.setCurrentText("False")
        self.weighted_combo.setToolTip(
            "If True, training images are drawn by how rare their classes are,\n"
            "instead of each image once per epoch.\n"
            "\n"
            "How: each class is weighted by (total count / its count), and an image\n"
            "by the mean weight of the classes in it. Images are drawn at random in\n"
            "proportion to that weight, with replacement, for the same number of\n"
            "draws per epoch: images with rare classes repeat, common ones can be\n"
            "skipped. Only the train split is resampled; val and test are not.\n"
            "Counts are annotations (detect, segment), images (classify), or masks\n"
            "the class covers at least 0.1% of (semantic). Images with no labels\n"
            "are drawn least often.\n"
            "\n"
            "Not the same as cls_pw (an Ultralytics parameter, 0 to 1, set with Add\n"
            "Parameter). cls_pw leaves which images are seen alone and instead\n"
            "scales each class's loss: inverse annotation frequency to the power\n"
            "cls_pw (detect, segment) or inverse log pixel frequency (semantic).\n"
            "It has no effect on classify.\n"
            "\n"
            "Used together, the two stack: a rare class is seen more often AND each\n"
            "mistake on it costs more, which can tip the model into overpredicting\n"
            "it. Start with one; if you combine them, keep cls_pw low (0.25 to 0.5).\n"
            "\n"
            "Off by default. Resampling repeats the few images of a rare class many\n"
            "times per epoch and shows the common ones less often. On a CoralNet\n"
            "patch dataset it lowered accuracy. Try True when rare classes matter\n"
            "more to you than overall accuracy, and compare on the test split."
        )
        form_layout.addRow("Weighted Sampling:", self.weighted_combo)

        # Freeze Layers
        self.freeze_layers_spinbox = QDoubleSpinBox()
        self.freeze_layers_spinbox.setMinimum(0.0)
        self.freeze_layers_spinbox.setMaximum(1.0)
        self.freeze_layers_spinbox.setSingleStep(0.01)
        self.freeze_layers_spinbox.setValue(0.0)
        self.freeze_layers_spinbox.setToolTip(
            "Fraction of encoder layers to freeze for transfer learning (0.0 to 1.0).\n"
            "0.0 = train all layers, 0.5 = freeze bottom 50%, 1.0 = freeze all.\n"
            "A torchvision backbone (EfficientNet-B0, CoralNet's weights) counts its\n"
            "own stages.\n"
            "A DINOv2 backbone is always frozen, so this is ignored for it.\n"
            "Useful when training on small datasets.")
        form_layout.addRow("Freeze Layers:", self.freeze_layers_spinbox)

        # Dropout
        self.dropout_spinbox = QDoubleSpinBox()
        self.dropout_spinbox.setMinimum(0.0)
        self.dropout_spinbox.setMaximum(1.0)
        self.dropout_spinbox.setValue(0.0)
        self.dropout_spinbox.setToolTip("Dropout rate for regularization (0.0 to 1.0).\nHigher values reduce overfitting but may underfit on small datasets.\nDefault: 0.0 (disabled). Try 0.2-0.5 if overfitting occurs.")
        form_layout.addRow("Dropout:", self.dropout_spinbox)

        # Optimizer
        self.optimizer_combo = QComboBox()
        self.optimizer_combo.addItems(["auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp"])
        self.optimizer_combo.setCurrentText("auto")
        self.optimizer_combo.setToolTip("Optimization algorithm for gradient descent.\n'auto' selects the best for your model type.\nAdam (adaptive learning rate) is robust; SGD is traditional.")
        form_layout.addRow("Optimizer:", self.optimizer_combo)

        # Workers
        self.workers_spinbox = QSpinBox()
        self.workers_spinbox.setMinimum(0)
        self.workers_spinbox.setMaximum(64)
        # Not 0: that decodes every image and mask one at a time while the GPU waits
        self.workers_spinbox.setValue(min(8, os.cpu_count() or 1))
        self.workers_spinbox.setToolTip(
            "Number of worker processes for parallel data loading.\n"
            "0 = load data in the main process, which is much slower, especially on\n"
            "large images.\n"
            "Lower it if training runs out of system memory. Recommended: Number of\n"
            "CPU cores or fewer.")
        form_layout.addRow("Workers:", self.workers_spinbox)

        # Cache
        self.cache_combo = self._create_cache_combo()
        form_layout.addRow("Cache:", self.cache_combo)

        # Save
        self.save_combo = create_bool_combo()
        self.save_combo.setToolTip("Save model checkpoints during training.\nTrue = save at each improvement. False = save only final model.\nEnable to preserve intermediate models for later evaluation.")
        form_layout.addRow("Save:", self.save_combo)

        # Save Period
        self.save_period_spinbox = QSpinBox()
        self.save_period_spinbox.setMinimum(-1)
        self.save_period_spinbox.setMaximum(1000)
        self.save_period_spinbox.setValue(-1)
        self.save_period_spinbox.setToolTip("Save a checkpoint every N epochs (-1 = save only best and last).\nUseful for creating snapshots of training progress.\nDefault: -1 (only save best and final model).")
        form_layout.addRow("Save Period:", self.save_period_spinbox)

        # Val
        self.val_combo = create_bool_combo()
        self.val_combo.setToolTip("Run validation on a separate validation set after each epoch.\nRecommended: True. Disabling speeds up training but loses progress monitoring.")
        form_layout.addRow("Validation:", self.val_combo)

        # Verbose
        self.verbose_combo = create_bool_combo()
        self.verbose_combo.setToolTip("Enable detailed training logs and console output.\nTrue = print detailed progress. False = minimal output.\nEnable for debugging, disable for cleaner console output.")
        form_layout.addRow("Verbose:", self.verbose_combo)

        # Add horizontal separator line
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        form_layout.addRow(separator)

        # Add parameter button at the top of custom parameters section
        self.add_param_button = QPushButton("Add Parameter")
        self.add_param_button.clicked.connect(self.add_parameter_pair)
        self.add_param_button.setToolTip("Add a custom training parameter not available in the standard controls.\nUseful for advanced hyperparameter tuning with Ultralytics options.")
        form_layout.addRow(self.add_param_button)

        # Add custom parameters section
        self.custom_params_layout = QVBoxLayout()
        form_layout.addRow(self.custom_params_layout)

        # Remove parameter button at the bottom
        self.remove_param_button = QPushButton("Remove Parameter")
        self.remove_param_button.clicked.connect(self.remove_parameter_pair)
        self.remove_param_button.setEnabled(False)  # Disabled until at least one parameter is added
        self.remove_param_button.setToolTip("Remove the most recently added custom parameter.\nDisabled when no custom parameters are present.")
        form_layout.addRow(self.remove_param_button)

        self.right_layout.addWidget(group_box, 1)

    def update_pu_availability(self, *args):
        """Grey the PU Dataset control out for a model that cannot run it.

        Off *and* disabled, not merely disabled: a stale "True" left sitting
        behind a greyed-out box would send `pu_dataset` on the next run of a
        model that had nothing to do with the choice.

        Stock weights are refused because they do not know the user's labels. A
        model already trained on those can run PU, so browsing to one turns the
        control back on.

        The dropdown's families are refused by name. A browsed .pt is refused
        only when its run's args.yaml says it was trained from one of them;
        its filename alone proves nothing, and refusing PU for an earlier run's
        best.pt on a guess would rule out the most ordinary case there is. The
        model itself is checked for real once it has been built, in
        TrainModelWorker.setup_pu_training.
        """
        if getattr(self, 'pu_dataset_combo', None) is None:
            return

        model, _ = self.selected_model()
        supported, reason, source = pu_can_start_from(model)

        self.pu_dataset_combo.setEnabled(supported)
        self.pu_dataset_label.setEnabled(supported)
        if supported:
            self.pu_dataset_combo.setToolTip(self.pu_dataset_tooltip)
        else:
            self.pu_dataset_combo.setCurrentText("False")
            self.pu_dataset_combo.setToolTip(pu_unavailable_tooltip(model, reason, source))
        self.update_pu_threshold_state()

    def update_pu_threshold_state(self, *args):
        """PU Threshold is live only while PU Dataset is: it means nothing otherwise."""
        spinbox = getattr(self, 'pu_threshold_spinbox', None)
        if spinbox is None:
            return
        active = self.pu_dataset_requested()
        spinbox.setEnabled(active)
        self.pu_threshold_label.setEnabled(active)

    def pu_dataset_requested(self):
        """Whether this run should train as positive-unlabeled."""
        combo = getattr(self, 'pu_dataset_combo', None)
        return bool(combo is not None and combo.isEnabled()
                    and combo.currentText() == "True")

    def pu_ignore_conf(self):
        """PU Threshold for this run, or None when the task has no PU control."""
        spinbox = getattr(self, 'pu_threshold_spinbox', None)
        return None if spinbox is None else round(float(spinbox.value()), 4)

    def _create_cache_combo(self):
        """Create the Ultralytics cache mode combo box."""
        combo = QComboBox()
        cache_options = [
            ("False", False,
             "cache=False: disables image caching completely. Lowest RAM usage,\n"
             "slowest training."),
            ("True / ram", True,
             "cache=True or cache='ram': caches preprocessed images in system RAM.\n"
             "Fastest training, highest RAM usage."),
            ("disk", "disk",
             "cache='disk': caches preprocessed images on disk. Minimal RAM usage,\n"
             "moderate training speed."),
        ]

        for text, value, tooltip in cache_options:
            combo.addItem(text, value)
            combo.setItemData(combo.count() - 1, tooltip, Qt.ToolTipRole)

        combo.setCurrentIndex(0)
        combo.setToolTip(
            "Ultralytics cache mode for training.\nFalse disables caching, True/ram caches to RAM, and disk caches to storage."
        )
        combo.setStatusTip(combo.toolTip())
        return combo

    def _set_cache_combo_value(self, value):
        """Select the cache combo option that matches a boolean or string value."""
        if not hasattr(self, 'cache_combo'):
            return

        if isinstance(value, bool):
            index = 1 if value else 0
        elif isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {'true', 'ram', 'true/ram', 'true (ram)'} or normalized.startswith('true'):
                index = 1
            elif normalized == 'disk':
                index = 2
            else:
                index = 0
        else:
            index = 0

        self.cache_combo.blockSignals(True)
        self.cache_combo.setCurrentIndex(index)
        self.cache_combo.blockSignals(False)

    def add_parameter_pair(self):
        """
        Add a new parameter input group with name, value, and type selector.
        """
        param_layout = QHBoxLayout()

        # Parameter name field
        param_name = QLineEdit()
        param_name.setPlaceholderText("Parameter name")

        # Parameter value field
        param_value = QLineEdit()
        param_value.setPlaceholderText("Value")

        # Parameter type selector
        param_type = QComboBox()
        param_type.addItems(["string", "int", "float", "bool"])

        # Add widgets to layout
        param_layout.addWidget(param_name)
        param_layout.addWidget(param_value)
        param_layout.addWidget(param_type)

        # Store the widgets for later retrieval
        self.custom_params.append((param_name, param_value, param_type))
        self.custom_params_layout.addLayout(param_layout)

        # Enable the remove button since we now have at least one parameter
        self.remove_param_button.setEnabled(True)

    def remove_parameter_pair(self):
        """
        Remove the most recently added parameter pair.
        """
        if not self.custom_params:
            return

        # Get the last parameter group
        param_name, param_value, param_type = self.custom_params.pop()

        # Remove the layout containing these widgets
        layout_to_remove = self.custom_params_layout.itemAt(self.custom_params_layout.count() - 1)

        if layout_to_remove:
            # Remove and delete widgets from the layout
            while layout_to_remove.count():
                widget = layout_to_remove.takeAt(0).widget()
                if widget:
                    widget.deleteLater()

            # Remove the layout itself
            self.custom_params_layout.removeItem(layout_to_remove)

        # Disable the remove button if no more parameters
        if not self.custom_params:
            self.remove_param_button.setEnabled(False)

    def setup_buttons_layout(self):
        """Set up the layout and widgets for the OK and Cancel buttons.

        Below both columns rather than at the foot of one, so the action does
        not read as belonging to whichever column it sits under.
        """
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        # Add OK and Cancel buttons
        self.buttons = mark_primary(QPushButton("OK"))
        self.buttons.clicked.connect(self.accept)
        self.buttons.setToolTip("Start training with the configured parameters.\nTraining will run in the background.")
        button_layout.addWidget(self.buttons)

        # Ultralytics checks `trainer.stop` at the end of every epoch, so a
        # stopped run still validates, saves best.pt and writes results.csv --
        # it becomes a short run rather than a lost one. Killing the thread
        # instead would leave the patched dataset class installed.
        self.stop_button = QPushButton("Stop Training")
        self.stop_button.clicked.connect(self.stop_training)
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip(
            "End the running training after the current epoch.\n"
            "What has been trained so far is still saved, so a stopped run is a short\n"
            "run rather than a lost one.\n"
            "Enabled only while a run this dialog started is still going.")
        button_layout.addWidget(self.stop_button)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close this dialog without starting training.")
        button_layout.addWidget(self.cancel_button)

        self.main_layout.addLayout(button_layout)

    def load_model_combobox(self):
        """Offer this task's model families (see ModelCatalog), starting on its default model."""
        self.model_picker.set_families(model_families(self.task), default=default_model(self.task))

    def training_is_running(self):
        """Whether a run this dialog started is still going."""
        return self.worker is not None and self.worker.isRunning()

    def sync_training_buttons(self):
        """OK starts a run; Stop ends one. Never both at once.

        Called on every transition rather than set at each call site, because
        the dialog can be reopened in the middle of a run and has to arrive in
        the right state -- which is the only way Stop is reached.
        """
        running = self.training_is_running()
        self.buttons.setEnabled(not running)
        self.buttons.setText("Training..." if running else "OK")
        stoppable = running and not getattr(self.worker, '_stop_requested', False)
        self.stop_button.setEnabled(stoppable)
        self.stop_button.setText("Stopping..." if running and not stoppable else "Stop Training")

    def stop_training(self):
        """Ask the running training to end cleanly after the current epoch."""
        if not self.training_is_running():
            self.sync_training_buttons()
            return

        self.worker.request_stop()
        self.sync_training_buttons()

        message = ("Stopping after the current epoch. The model trained so far is still "
                   "saved.")
        print(f"Note: {message}")
        if hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage(message, 10000)

    def showEvent(self, event):
        """Arrive in the right state, whether or not a run is going."""
        super().showEvent(event)
        self.sync_training_buttons()

    def selected_model(self):
        """Return (model, from_existing) for the tab the user is actually on.

        The tab is the answer, not "is the Existing Model box non-empty". This
        dialog lives for as long as the application does -- MainWindow builds one
        per task and re-shows it -- so a path browsed once stayed in the box for
        every later run. Reading the box first meant that path silently won over
        the model dropdown even with the dropdown's tab in front of the user,
        and quietly brought fine-tuning defaults (AdamW, lr0 0.0005, no warmup)
        with it. Switching back to Select Model is now enough to undo it.

        Returns:
            tuple: (model name or path, True when it came from Existing Model)
        """
        existing = self.model_edit.text().strip()
        on_existing_tab = self.model_tabs.currentIndex() == self.model_existing_tab_index

        if on_existing_tab and existing:
            return existing, True

        return self.model_picker.current(), False

    def _autofill_output_fields(self, dataset_root):
        """
        Auto-fill the Project and Name fields from the selected dataset's location,
        matching the 'results/<timestamp>' layout used when training is launched
        directly from the Tile/Export Dataset dialogs.

        Args:
            dataset_root (str): Directory containing the selected dataset.
        """
        self.project_edit.setText(os.path.join(dataset_root, 'results'))
        now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.name_edit.setText(now)

    def browse_dataset_dir(self):
        """
        Browse and select a dataset directory.
        """
        dir_path = QFileDialog.getExistingDirectory(self, "Select Dataset Directory")
        if dir_path:
            # Load the class mapping if it exists
            class_mapping_path = f"{dir_path}/class_mapping.json"
            if os.path.exists(class_mapping_path):
                try:
                    self.class_mapping = json.load(open(class_mapping_path, 'r'))
                    self.mapping_edit.setText(class_mapping_path)
                except Exception as e:
                    print(f"Warning: Failed to load class mapping from {class_mapping_path}: {e}")
                    self.class_mapping = {}

            # Set the dataset path
            self.dataset_edit.setText(dir_path)
            self._autofill_output_fields(dir_path)

    def browse_dataset_yaml(self):
        """
        Browse and select a dataset YAML file.
        """
        file_path, _ = QFileDialog.getOpenFileName(self,
                                                   "Select Dataset YAML File",
                                                   "",
                                                   "YAML Files (*.yaml *.yml)")
        if file_path:
            # Load the class mapping if it exists
            dir_path = os.path.dirname(file_path)
            class_mapping_path = f"{dir_path}/class_mapping.json"
            if os.path.exists(class_mapping_path):
                try:
                    self.class_mapping = json.load(open(class_mapping_path, 'r'))
                    self.mapping_edit.setText(class_mapping_path)
                except Exception as e:
                    print(f"Warning: Failed to load class mapping from {class_mapping_path}: {e}")
                    self.class_mapping = {}

            # Set the dataset and class mapping paths
            self.dataset_edit.setText(file_path)
            self._autofill_output_fields(dir_path)

    def browse_class_mapping_file(self):
        """
        Browse and select a class mapping file.
        """
        file_path, _ = QFileDialog.getOpenFileName(self,
                                                   "Select Class Mapping File",
                                                   "",
                                                   "JSON Files (*.json)")
        if file_path:
            # Load the class mapping
            self.class_mapping = json.load(open(file_path, 'r'))

            # Set the class mapping path
            self.mapping_edit.setText(file_path)

    def browse_project_dir(self):
        """
        Browse and select a project directory.
        """
        dir_path = QFileDialog.getExistingDirectory(self, "Select Project Directory")
        if dir_path:
            self.project_edit.setText(dir_path)

    def browse_model_file(self):
        """
        Browse and select a model file.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Model File")
        if file_path:
            self.model_edit.setText(file_path)

    def import_parameters(self):
        """
        Import parameters from a YAML file with automatic type inference.
        """
        file_path, _ = QFileDialog.getOpenFileName(self,
                                                   "Import Parameters from YAML",
                                                   "",
                                                   "YAML Files (*.yaml *.yml)")
        if not file_path:
            return

        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f)

            if not data:
                QMessageBox.warning(self, "Import Warning", "The YAML file appears to be empty or invalid.")
                return

            # For backward compatibility, check if the old nested 'parameters' key exists.
            # If not, use the whole data dictionary.
            params_to_load = data.get('parameters', data)

            # Helper function to infer type from value
            def infer_type_and_value(value):
                """
                Infer the type and convert the value based on its content.
                Returns (type_string, converted_value)
                """
                if isinstance(value, bool):
                    return "bool", value
                elif isinstance(value, int):
                    return "int", value
                elif isinstance(value, float):
                    return "float", value
                elif isinstance(value, str):
                    if value.lower() in ['true', 'false']:
                        return "bool", value.lower() == 'true'
                    try:
                        if '.' not in value:
                            return "int", int(value)
                        else:
                            return "float", float(value)
                    except ValueError:
                        return "string", value
                else:
                    return "string", str(value)

            # Clear existing custom parameters before importing
            while self.custom_params:
                self.remove_parameter_pair()

            # These are already set by dedicated dialog fields (task/model/dataset/output),
            # not the generic training-parameter controls, so importing a full Ultralytics
            # args.yaml must not add them as custom params and silently override those fields.
            excluded_keys = {'task', 'mode', 'model', 'data', 'project', 'name', 'save_dir',
                             'time', 'device', 'exist_ok', 'pretrained', 'tracker', 'freeze'}

            # Map standard parameters to their UI controls
            param_mapping = {
                'epochs': self.epochs_spinbox,
                'patience': self.patience_spinbox,
                'imgsz': self.imgsz_spinbox,
                'batch': self.batch_spinbox,
                'cache': self.cache_combo,
                'workers': self.workers_spinbox,
                'save_period': self.save_period_spinbox,
                'freeze_layers': self.freeze_layers_spinbox,
                'dropout': self.dropout_spinbox,
                'save': self.save_combo,
                'weighted': self.weighted_combo,
                'single_cls': self.single_class_combo,
                'val': self.val_combo,
                'verbose': self.verbose_combo,
                'optimizer': self.optimizer_combo,
                'mask_ratio': self.mask_ratio_spinbox
            }
            if self.pu_dataset_combo is not None:
                param_mapping['pu_dataset'] = self.pu_dataset_combo
                param_mapping['pu_ignore_conf'] = self.pu_threshold_spinbox
            else:
                # No PU control on this task. As a custom parameter it would
                # reach the worker and fail a run that never offered the choice.
                excluded_keys.update({'pu_dataset', 'pu_ignore_conf'})

            # Update UI controls with imported values
            for param_name, value in params_to_load.items():
                # Ultralytics writes a "null" for any unset option; importing that as the
                # literal string "None" would be truthy and get passed to training as-is.
                if param_name in excluded_keys or value is None:
                    continue

                param_type, converted_value = infer_type_and_value(value)

                if param_name in param_mapping:
                    widget = param_mapping[param_name]
                    
                    if isinstance(widget, QSpinBox):
                        if isinstance(converted_value, (int, float)):
                            widget.setValue(int(converted_value))
                    elif isinstance(widget, QDoubleSpinBox):
                        if isinstance(converted_value, (int, float)):
                            widget.setValue(float(converted_value))
                    elif isinstance(widget, QComboBox):
                        if param_name == 'cache':
                            self._set_cache_combo_value(converted_value)
                        elif param_name in ['save', 'weighted', 'val', 'verbose', 'pu_dataset']:
                            widget.setCurrentText("True" if converted_value else "False")
                        elif str(converted_value) in [widget.itemText(i) for i in range(widget.count())]:
                            widget.setCurrentText(str(converted_value))
                else:
                    # Add as a custom parameter
                    self.add_parameter_pair()
                    param_name_widget, param_value_widget, param_type_widget = self.custom_params[-1]
                    
                    param_name_widget.setText(param_name)
                    param_type_widget.setCurrentText(param_type)
                    
                    if param_type == "bool":
                        param_value_widget.setText("True" if converted_value else "False")
                    else:
                        param_value_widget.setText(str(converted_value))

            # An imported True must not survive on a model that cannot run it.
            self.update_pu_availability()

            QMessageBox.information(self,
                                    "Import Success",
                                    "Parameters successfully imported with automatic type inference.")

        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to import parameters: {str(e)}")

    def export_parameters(self):
        """
        Export current parameters to a flat YAML file.
        """
        file_path, _ = QFileDialog.getSaveFileName(self,
                                                   "Export Parameters to YAML",
                                                   "training_parameters.yaml",
                                                   "YAML Files (*.yaml *.yml)")
        if not file_path:
            return

        try:
            # Use a single flat dictionary for export
            export_data = {}

            # Standard parameters
            export_data['epochs'] = self.epochs_spinbox.value()
            export_data['patience'] = self.patience_spinbox.value()
            export_data['imgsz'] = self.imgsz_spinbox.value()
            export_data['batch'] = self.batch_spinbox.value()
            export_data['cache'] = self.cache_combo.currentData()
            export_data['workers'] = self.workers_spinbox.value()
            export_data['save_period'] = self.save_period_spinbox.value()
            export_data['freeze_layers'] = self.freeze_layers_spinbox.value()
            export_data['dropout'] = self.dropout_spinbox.value()
            export_data['save'] = self.save_combo.currentText() == "True"
            export_data['weighted'] = self.weighted_combo.currentText() == "True"
            export_data['single_cls'] = self.single_class_combo.currentText() == "True"
            export_data['val'] = self.val_combo.currentText() == "True"
            export_data['verbose'] = self.verbose_combo.currentText() == "True"
            export_data['optimizer'] = self.optimizer_combo.currentText()
            export_data['mask_ratio'] = self.mask_ratio_spinbox.value()
            if self.pu_dataset_combo is not None:
                export_data['pu_dataset'] = self.pu_dataset_requested()
                export_data['pu_ignore_conf'] = self.pu_ignore_conf()

            # Custom parameters
            for param_info in self.custom_params:
                param_name_widget, param_value_widget, param_type_widget = param_info
                name = param_name_widget.text().strip()
                value_str = param_value_widget.text().strip()
                type_name = param_type_widget.currentText()
                
                if name and value_str:
                    # Convert value to the correct type before exporting
                    try:
                        if type_name == "bool":
                            value = value_str.lower() == "true"
                        elif type_name == "int":
                            value = int(value_str)
                        elif type_name == "float":
                            value = float(value_str)
                        else:  # string type
                            value = value_str
                        export_data[name] = value
                    except ValueError:
                        # If conversion fails, save it as a string
                        print(f"Warning: Could not convert '{value_str}' to {type_name} for parameter '{name}'. "
                              "Saving as string.")
                        export_data[name] = value_str

            # Write the flat dictionary to the YAML file
            with open(file_path, 'w') as f:
                yaml.dump(export_data, f, default_flow_style=False, sort_keys=False, indent=2)

            QMessageBox.information(self, 
                                    "Export Success", 
                                    "Parameters successfully exported.")

        except Exception as e:
            QMessageBox.critical(self, 
                                 "Export Error", 
                                 f"Failed to export parameters: {str(e)}")

    def accept(self):
        """
        Handle the OK button click event.
        """
        # A second run started on top of the first would fight it for the GPU and
        # for the patched dataset class, and only one of them could write to the
        # output folder. The dialog is reopened mid-run to reach Stop, so this is
        # a button somebody will press.
        if self.training_is_running():
            QMessageBox.information(
                self, "Training In Progress",
                "A training run started from this dialog is still going.\n\n"
                "Wait for it to finish, or press Stop Training to end it after the "
                "current epoch.")
            return

        self.train_model()
        # Close the dialog immediately after starting training so the UI is free.
        # The training continues in a background thread and will emit completion/error signals.
        super().accept()

    def get_parameters(self):
        """
        Get the training parameters from the dialog widgets.
    
        Returns:
            dict: A dictionary of training parameters.
        """
        # Extract values from dialog widgets
        params = {
            'task': self.task,
            'project': self.project_edit.text(),
            'name': self.name_edit.text(),
            'data': self.dataset_edit.text(),
            'epochs': self.epochs_spinbox.value(),
            'patience': self.patience_spinbox.value(),
            'batch': self.batch_spinbox.value(),
            'imgsz': self.imgsz_spinbox.value(),
            'cache': self.cache_combo.currentData(),
            'save': self.save_combo.currentText() == "True",
            'save_period': self.save_period_spinbox.value(),
            'workers': self.workers_spinbox.value(),
            'optimizer': self.optimizer_combo.currentText(),
            'verbose': self.verbose_combo.currentText() == "True",
            'freeze_layers': self.freeze_layers_spinbox.value(),
            'weighted': self.weighted_combo.currentText() == "True",
            'single_cls': self.single_class_combo.currentText() == "True",
            'dropout': self.dropout_spinbox.value(),
            'val': self.val_combo.currentText() == "True",
            'mask_ratio': self.mask_ratio_spinbox.value(),
            # Ours, not Ultralytics': the worker pops these before model.train().
            'pu_dataset': self.pu_dataset_requested(),
            'pu_ignore_conf': self.pu_ignore_conf(),
            'exist_ok': True,
            'plots': True,
        }
        # Default project folder
        project = 'Data/Training'
        params['project'] = params['project'] if params['project'] else project
        # Default project name
        now = datetime.datetime.now()
        now = now.strftime("%Y-%m-%d_%H-%M-%S")
        params['name'] = params['name'] if params['name'] else now
        # Either the model path from the Existing Model tab, or the model name
        # from the dropdown -- whichever tab is in front of the user.
        params['model'], from_existing = self.selected_model()

        # Continuing from trained weights wants a gentler schedule than starting
        # from a pretrained checkpoint: no warmup, a small learning rate.
        # CoralNet's weights are a pretrained backbone with a new, untrained
        # head, so they get the pretrained schedule.
        if is_coralnet_weights(params['model']):
            print(f"Note: training from CoralNet's EfficientNet-B0 weights ({params['model']}).")
        elif from_existing:
            params['warmup_epochs'] = 0
            params['lr0'] = 0.0005
            # Only when the optimizer was left on 'auto'. Overriding an explicit
            # choice meant the dialog trained with an optimizer other than the
            # one on screen, with nothing said about it.
            if params.get('optimizer') == 'auto':
                params['optimizer'] = 'AdamW'
            print(f"Note: fine-tuning from {params['model']} "
                  f"(warmup_epochs=0, lr0={params['lr0']}, optimizer={params['optimizer']}).")
    
        # Add custom parameters (allows overriding the above parameters)
        for param_info in self.custom_params:
            param_name, param_value, param_type = param_info
            name = param_name.text().strip()
            value = param_value.text().strip()
            type_name = param_type.currentText()
            
            if name:
                if type_name == "bool":
                    params[name] = value.lower() == "true"
                elif type_name == "int":
                    try:
                        params[name] = int(value)
                    except ValueError:
                        print(f"Warning: Could not convert '{value}' to int for parameter '{name}', using as string")
                        params[name] = value
                elif type_name == "float":
                    try:
                        params[name] = float(value)
                    except ValueError:
                        print(f"Warning: Could not convert '{value}' to float for parameter '{name}', using as string")
                        params[name] = value
                else:  # string type
                    params[name] = value
    
        # Return the dictionary of parameters
        return params

    def train_model(self):
        """
        Train the model based on the provided parameters.
        """
        # Get training parameters
        self.params = self.get_parameters()

        # Create and start the worker thread. Held on the dialog so Stop can
        # reach it after the dialog has closed and been reopened.
        self.worker = TrainModelWorker(self.params, self.main_window.device)
        self.worker.training_started.connect(self.on_training_started)
        self.worker.training_completed.connect(self.on_training_completed)
        self.worker.training_error.connect(self.on_training_error)
        self.worker.training_status.connect(self.on_training_status)
        self.worker.epoch_completed.connect(self.on_epoch_completed)
        # The thread's own finished signal, not training_completed: the worker
        # emits that from inside run() with cleanup still to come, so letting go
        # of it there could collect a QThread that is still running.
        self.worker.finished.connect(self.release_worker)
        self.worker.start()
        self.sync_training_buttons()

    def on_training_started(self):
        """
        Handle the event when the training starts.
        """
        # Save the class mapping JSON file
        output_dir_path = os.path.join(self.params['project'], self.params['name'])
        os.makedirs(output_dir_path, exist_ok=True)

        # Check if single_cls is True. self.params is set in self.train_model()
        is_single_cls = self.params.get('single_cls', False)

        mapping_to_save = {}
        if is_single_cls:
            # If single_cls=True, the model will be trained with one class: 'item'.
            # We must save a class_mapping.json that reflects this,
            # regardless of what the original dataset's mapping was.
            # The model's output will be 'item', so deployment needs an 'item' label.
            print("Note: single_cls=True. Saving 'item' class mapping.")
            item_label = {
                'id': str(uuid.uuid4()),  # Generate a new unique ID
                'short_label_code': 'item',
                'long_label_code': 'item',
                'color': [255, 0, 0]  # Default to red
            }
            # The mapping file maps index (as string) to label dict.
            # For single_cls, the index will always be '0'.
            mapping_to_save = {'0': item_label}

        elif self.class_mapping:
            # Standard multi-class case: save the dataset's class mapping
            mapping_to_save = self.class_mapping
        
        # Only write if there is a mapping to save
        if mapping_to_save:
            # Write the (potentially modified) json file to the output directory
            with open(f"{output_dir_path}/class_mapping.json", 'w') as json_file:
                json.dump(mapping_to_save, json_file, indent=4)

        message = ("Model training has commenced.\n"
                   "Monitor the console for real-time progress.\n\n"
                   "To stop it early, reopen this dialog and press Stop Training: the "
                   "model trained so far is kept.")
        QMessageBox.information(self, "Model Training Status", message)
        
    def on_training_error(self, error_message):
        """
        Handle the event when an error occurs during training.

        Args:
            error_message (str): The error message.
        """
        # The worker is released on its finished signal, not here
        QMessageBox.critical(self, "Error", error_message)
        print(error_message)
    
    def on_training_status(self, message):
        """
        Handle training status updates.

        Args:
            message (str): The status message.
        """
        # Update MainWindow status bar
        if hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage(message, 5000)  # Show for 5 seconds
    
    def on_epoch_completed(self, epoch, total_epochs, losses_dict, lr):
        """
        Handle end of training epoch.

        Args:
            epoch (int): Current epoch number (1-indexed).
            total_epochs (int): Total number of epochs.
            losses_dict (dict): Dictionary of loss/metric values.
            lr (float): Current learning rate.
        """
        # Update MainWindow status bar with detailed progress
        # Show first loss value or combined summary
        if losses_dict:
            loss_str = ", ".join([f"{k}: {v}" for k, v in list(losses_dict.items())[:3]])
            if len(losses_dict) > 3:
                loss_str += f", +{len(losses_dict) - 3} more"
            message = f"Epoch {epoch}/{total_epochs} - {loss_str} - LR: {lr:.6f}"
        else:
            message = f"Epoch {epoch}/{total_epochs} - LR: {lr:.6f}"
        if hasattr(self.main_window, 'statusBar'):
            self.main_window.statusBar().showMessage(message, 5000)

    def release_worker(self):
        """Let go of a run once its thread has actually finished.

        Connected to the worker's finished signal. training_completed arrives
        earlier, from inside run(), with _cleanup() and the log capture still to
        unwind -- dropping the last reference to the QThread there is what
        "QThread: Destroyed while thread is still running" comes from.
        """
        worker = self.sender()
        if worker is not None and worker is not self.worker:
            # An older run finishing after this dialog moved on
            return
        self.worker = None
        self.sync_training_buttons()

    def on_training_completed(self):
        """
        Handle the event when the training completes.
        """
        # The worker is released on its finished signal, not here
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Model Training Status")
        msg_box.setText("Model training has successfully been completed.")
        ok_button = msg_box.addButton(QMessageBox.Ok)
        
        # TODO: Re-enable optimization option when CUDA is supported
        # has_cuda = torch.cuda.is_available()
        # if has_cuda:
        #     optimize_button = msg_box.addButton("Optimize Model", QMessageBox.AcceptRole)
        deploy_button = msg_box.addButton("Deploy Model", QMessageBox.AcceptRole)
        msg_box.exec_()

        clicked = msg_box.clickedButton()
        if clicked == ok_button:
            super().accept()
        # elif has_cuda and clicked == optimize_button:
        #     self.is_optimizing = True
        #     self.optimize_trained_model()
        elif clicked == deploy_button:
            self.deploy_trained_model()
            super().accept()
            
    def optimize_trained_model(self):
        """
        Automatically export the trained model with pre-filled parameters without showing the dialog.
        """
        output_folder = f"{self.params['project']}/{self.params['name']}"
        weights_folder = f"{output_folder}/weights"
        
        # Find the best weights file
        best_weights = None
        for fname in os.listdir(weights_folder):
            if fname.startswith("best") and fname.endswith(".pt"):
                best_weights = f"{weights_folder}/{fname}"
                break

        if not best_weights:
            QMessageBox.warning(self, "Optimize Model", "Could not find trained model weights.")
            return

        # Get the optimize dialog
        optimize_dialog = self.main_window.optimize_model_dialog

        # Pre-fill the parameters
        optimize_dialog.model_path_edit.setText(best_weights)
        optimize_dialog.imgsz_spinbox.setValue(self.params['imgsz'])
        optimize_dialog.dynamic_combo.setCurrentText("True")  # Enable dynamic shapes
        optimize_dialog.data_edit.setText(self.params['data'])  # Dataset YAML or directory
        optimize_dialog.int8_combo.setCurrentText("True")  # Enable INT8 quantization

        # Connect the export completed signal
        optimize_dialog.export_completed.connect(self.on_export_completed_signal)

        # Automatically start the export process
        optimize_dialog.export_model()

    def on_export_completed_signal(self, exported_path):
        """
        Handle the event when the export completes.
        """
        self.exported_model_path = exported_path
        if self.is_optimizing:
            self.on_optimize_completed()

    def on_optimize_completed(self):
        """
        Handle the event when the optimization completes.
        """
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Model Optimization Status")
        msg_box.setText("Model optimization has successfully been completed.")
        deploy_button = msg_box.addButton("Deploy Model", QMessageBox.AcceptRole)
        msg_box.addButton(QMessageBox.Ok)
        msg_box.exec_()

        clicked = msg_box.clickedButton()
        if clicked == deploy_button:
            self.deploy_trained_model(self.exported_model_path)
        super().accept()

    def deploy_trained_model(self, model_path=None):
        """
        Load the trained model and class mapping into the existing deployment dialog,
        update the status and labels, but do not show the dialog.
        """
        if not self.main_window.image_window.raster_manager.image_paths:
            QMessageBox.warning(self, 
                                "Deploy Model", 
                                "No images found for deployment, you must import images first.")
            return
        
        output_folder = f"{self.params['project']}/{self.params['name']}"
        weights_folder = f"{output_folder}/weights"
        
        if model_path is None:
            # best.pt by name, not by prefix scan. The old scan took the first
            # os.listdir entry starting with "best", which is arbitrary order and
            # would happily deploy any future best-something checkpoint instead.
            # A PU run also leaves recall_best.pt here; best.pt is deliberately
            # still what deploys (see PUDetection.RECALL_CHECKPOINT).
            best_weights = f"{weights_folder}/best.pt"
            if not os.path.isfile(best_weights):
                best_weights = None

            if not best_weights:
                QMessageBox.warning(self, "Deploy Model", "Could not find trained model weights.")
                return

            task = self.task
        else:
            best_weights = model_path
            if not os.path.exists(best_weights):
                QMessageBox.warning(self, "Deploy Model", "Could not find model weights.")
                return

            # Use the same task as the trained model
            task = self.task

        # Load class mapping if available
        class_mapping_path = f"{output_folder}/class_mapping.json"
        class_mapping = {}
        if os.path.exists(class_mapping_path):
            try:
                with open(class_mapping_path, "r") as f:
                    class_mapping = json.load(f)
            except Exception as e:
                QMessageBox.warning(self, "Deploy Model", f"Failed to load class mapping: {str(e)}")

        # Use the existing deployment dialog instance from main_window
        if task == "classify":
            deploy_dialog = self.main_window.classify_deploy_model_dialog
        elif task == "detect":
            deploy_dialog = self.main_window.detect_deploy_model_dialog
        elif task == "segment":
            deploy_dialog = self.main_window.segment_deploy_model_dialog
        elif task == "semantic":
            deploy_dialog = self.main_window.semantic_deploy_model_dialog
        else:
            QMessageBox.warning(self, "Deploy Model", "Unknown task type for deployment.")
            return

        # Set the model path and class mapping, then load the model
        deploy_dialog.model_path = best_weights
        deploy_dialog.class_mapping = class_mapping
        deploy_dialog.load_model()

        # Update label window and status bar
        if hasattr(deploy_dialog, "add_labels_to_label_window"):
            deploy_dialog.add_labels_to_label_window()
        if hasattr(deploy_dialog, "check_and_display_class_names"):
            deploy_dialog.check_and_display_class_names()
        if hasattr(deploy_dialog, "status_bar"):
            deploy_dialog.status_bar.setText(f"Model loaded: {os.path.basename(best_weights)}")

