import gc
import os
import time

import numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QApplication, QMessageBox, QGroupBox, QFormLayout, QCheckBox)

import torch
import torch.nn.functional as F
from torch.cuda import empty_cache

from ultralytics import YOLO
from ultralytics.models.yolo.semantic import SemanticSegmentationPredictor
from ultralytics.utils import ops

from coralnet_toolbox.MachineLearning.DeployModel.QtBase import Base

from coralnet_toolbox.QtProgressBar import ProgressBar

from coralnet_toolbox.Common import ThresholdsWidget
from coralnet_toolbox.Common import raster_metrics
from coralnet_toolbox.Common import resolve_area_bounds_px

from coralnet_toolbox.QtActions import AddAnnotationsAction, CompoundAction, MaskEditAction


# ----------------------------------------------------------------------------------------------------------------------
# Helper Function
# ----------------------------------------------------------------------------------------------------------------------


def _reconstruct_semantic_mask(results, model_class_names, label_window, mask_annotation_map, include_background=False,
                               excluded_class_names=None):
    """
    Converts an Ultralytics Results object (instance format) back into a
    single semantic mask (H, W) with internal class IDs.

    Pixels of a class in ``excluded_class_names`` are left unlabeled. They are
    not handed to the next most likely class: only the winning class per pixel
    reaches here, so there is no runner-up to give them to.
    """
    excluded_class_names = excluded_class_names or ()
    # Prefer using a dense semantic mask if the model produced one
    if hasattr(results, 'semantic_mask') and results.semantic_mask is not None:
        sem = results.semantic_mask.data
        # Convert tensors to numpy arrays if needed
        try:
            sem = sem.cpu().numpy()
        except Exception:
            sem = np.array(sem)

        # Collapse channels if one-hot or channel-first
        if sem.ndim == 3:
            # common shapes: (C, H, W) or (1, H, W)
            if sem.shape[0] == 1:
                sem = sem[0]
            else:
                sem = np.argmax(sem, axis=0)

        h, w = results.orig_shape[:2]
        semantic_mask = np.zeros((h, w), dtype=np.uint8)

        unique_vals = np.unique(sem)
        for v in unique_vals:
            model_class_index = int(v)
            if model_class_index >= len(model_class_names):
                continue
            model_class_name = model_class_names[model_class_index]

            # Optionally ignore background class
            if not include_background and model_class_name.lower() == 'background':
                continue
            if model_class_name in excluded_class_names:
                continue

            # Map model class to project label
            label_obj = label_window.get_label_by_short_code(model_class_name, return_review=False)
            if not label_obj:
                continue
            mask_class_id = mask_annotation_map.get(label_obj.id)
            if not mask_class_id:
                continue

            semantic_mask[sem == v] = mask_class_id

        return semantic_mask

    # Fallback to instance-mask reconstruction (old behavior)
    # If no masks or boxes, return an empty mask
    if results.masks is None or results.boxes is None:
        return np.zeros(results.orig_shape[:2], dtype=np.uint8)

    h, w = results.orig_shape[:2]
    semantic_mask = np.zeros((h, w), dtype=np.uint8)

    # Get masks and class indices
    masks = results.masks.data.cpu().numpy().astype(bool)  # (N, H, W)
    classes = results.boxes.cls.cpu().numpy().astype(int)  # (N,)

    # Iterate over each detected instance (from highest conf to lowest)
    for i in range(len(classes)):
        # 1. Get the class name from the model's results (e.g., index 1)
        model_class_index = classes[i]
        if model_class_index >= len(model_class_names):
            continue
        model_class_name = model_class_names[model_class_index]

        # Optionally ignore background class
        if not include_background and model_class_name.lower() == 'background':
            continue
        if model_class_name in excluded_class_names:
            continue

        label_obj = label_window.get_label_by_short_code(model_class_name, return_review=False)
        if not label_obj:
            # This label isn't in the project (e.g., it was deleted). Skip it.
            continue

        mask_class_id = mask_annotation_map.get(label_obj.id)
        if not mask_class_id:
            # This should not happen if sync_label_map was called correctly,
            # but it's a good safeguard.
            continue

        # 4. Apply this class ID to the semantic mask
        instance_mask = masks[i]  # (H, W)
        semantic_mask[instance_mask] = mask_class_id

    return semantic_mask


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class SemanticConfidencePredictor(SemanticSegmentationPredictor):
    """Ultralytics' semantic predictor, plus the confidence of each pixel's class.

    The stock postprocess takes the argmax of the logits and throws them away,
    so its class map carries no confidence and the ``conf`` predict argument
    does nothing for this task. This keeps the stock class map and adds
    ``Results.semantic_conf``: the winning class's probability per pixel
    (float16, original image size). Pixels below ``conf`` are set to 255, the
    value Ultralytics' own ``classes`` filter uses for ignored pixels, which
    _reconstruct_semantic_mask leaves unlabeled.

    Exports that bake the argmax into the graph (ONNX, OpenVINO, MNN,
    TensorRT >= 10) never emit logits; their results get ``semantic_conf`` None
    and no threshold.

    Pass it as ``predictor=`` on every predict call, warmup included: before
    8.4.183 Ultralytics keeps whatever predictor class the first call built.
    """

    _warned_no_logits = False

    def postprocess(self, preds, img, orig_imgs):
        """Stock semantic results, with ``semantic_conf`` and the ``conf`` threshold applied."""
        results = super().postprocess(preds, img, orig_imgs)
        logits = preds[0] if isinstance(preds, (tuple, list)) else preds
        conf_thresh = self.args.conf or 0.0

        for result, pred in zip(results, logits, strict=True):
            result.semantic_conf = None
            if pred.ndim == 2:  # baked [H, W] class map
                if not self._warned_no_logits:
                    print("Warning: this semantic model export outputs class IDs only, "
                          "so the uncertainty threshold has no effect.")
                    self._warned_no_logits = True
                continue

            pred = pred[None].float()
            if pred.shape[2:] != img.shape[2:]:
                pred = F.interpolate(pred, img.shape[2:], mode="bilinear", align_corners=False)
            if pred.shape[1] > 1:
                conf = pred.softmax(1).amax(1, keepdim=True)
            else:
                prob = pred.sigmoid()
                conf = torch.maximum(prob, 1 - prob)
            # Scaled to the original size as one channel, not nc: on a large
            # raster the (nc, H, W) stack is what dominates postprocess memory,
            # and the stock postprocess has already built one.
            conf = ops.scale_masks(conf, result.orig_shape)[0, 0].half()

            if conf_thresh > 0:
                result.semantic_mask.data[conf < conf_thresh] = 255
            result.semantic_conf = conf

        return results


class Semantic(Base):
    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self.setWindowTitle("Deploy Semantic Segmentation Model (Ctrl + 4)")

        # Ultralytics uses 'semantic' task for semantic segmentation
        self.task = 'semantic'

    def showEvent(self, event):
        """
        Handle the show event to update label options and sync uncertainty threshold.

        Args:
            event: The event object.
        """
        super().showEvent(event)
        self.thresholds_widget.initialize_thresholds()

    def setup_parameters_layout(self):
        """
        Setup parameter control section in a group box.
        """
        group_box = QGroupBox("Options")
        layout = QFormLayout()

        # Checkbox to include/predict 'background' class
        self.predict_background_checkbox = QCheckBox("Predict 'background' class")
        # Default: do not predict background unless user enables it
        self.predict_background_checkbox.setChecked(False)
        self.predict_background_checkbox.setToolTip("Cannot be used at the same time as auto-vectorize.")

        layout.addRow("Include background:", self.predict_background_checkbox)

        # Allow users to turn the semantic mask into vector annotations after prediction.
        self.auto_vectorize_checkbox = QCheckBox("Convert output to vector polygons")
        self.auto_vectorize_checkbox.setChecked(False)
        self.auto_vectorize_checkbox.setToolTip(
            "Cannot be used at the same time as Predict 'background' class.\n"
            "\n"
            "The area threshold applies to the polygons this produces, so it is only\n"
            "active while this is ticked.")
        layout.addRow("Auto-vectorize:", self.auto_vectorize_checkbox)

        # Splitting operates on the mask before it is traced, so it only means
        # anything while the mask is being turned into polygons.
        self.split_touching_checkbox = QCheckBox("Split touching objects into separate polygons")
        self.split_touching_checkbox.setChecked(False)
        self.split_touching_checkbox.setToolTip(
            "Separates touching objects of the same class, so a clump becomes one\n"
            "polygon per object. Only cuts where the shape narrows, so sheets and\n"
            "lobed colonies stay whole.\n"
            "\n"
            "Runs before the area threshold, which then measures the split objects."
        )
        layout.addRow("Split objects:", self.split_touching_checkbox)

        self.predict_background_checkbox.toggled.connect(
            lambda checked: self._sync_semantic_prediction_options(self.predict_background_checkbox)
        )
        self.auto_vectorize_checkbox.toggled.connect(
            lambda checked: self._sync_semantic_prediction_options(self.auto_vectorize_checkbox)
        )

        self._sync_semantic_prediction_options()

        group_box.setLayout(layout)
        self.layout.addWidget(group_box)

    def _sync_semantic_prediction_options(self, active_checkbox=None):
        """Keep background prediction and auto-vectorize mutually exclusive."""
        if not hasattr(self, 'predict_background_checkbox') or not hasattr(self, 'auto_vectorize_checkbox'):
            return

        if active_checkbox is self.predict_background_checkbox and self.predict_background_checkbox.isChecked():
            if self.auto_vectorize_checkbox.isChecked():
                self.auto_vectorize_checkbox.blockSignals(True)
                self.auto_vectorize_checkbox.setChecked(False)
                self.auto_vectorize_checkbox.blockSignals(False)
        elif active_checkbox is self.auto_vectorize_checkbox and self.auto_vectorize_checkbox.isChecked():
            if self.predict_background_checkbox.isChecked():
                self.predict_background_checkbox.blockSignals(True)
                self.predict_background_checkbox.setChecked(False)
                self.predict_background_checkbox.blockSignals(False)

        self.predict_background_checkbox.setEnabled(not self.auto_vectorize_checkbox.isChecked())
        self.auto_vectorize_checkbox.setEnabled(not self.predict_background_checkbox.isChecked())

        vectorizing = self.auto_vectorize_checkbox.isChecked()

        # Splitting and the area filter both act on the polygons, so both are
        # dead while the output stays a semantic mask. The split box is cleared
        # rather than merely greyed, so a run never carries a hidden setting.
        if hasattr(self, 'split_touching_checkbox'):
            self.split_touching_checkbox.setEnabled(vectorizing)
            if not vectorizing and self.split_touching_checkbox.isChecked():
                self.split_touching_checkbox.blockSignals(True)
                self.split_touching_checkbox.setChecked(False)
                self.split_touching_checkbox.blockSignals(False)

        # setup_parameters_layout runs before setup_thresholds_layout, so the
        # widget may not exist on the first call.
        if hasattr(self, 'thresholds_widget'):
            self.thresholds_widget.set_area_enabled(vectorizing)

        self._sync_background_row()

    def _background_class_name(self):
        """The model's background class name as the model spells it, or None."""
        return next((name for name in self.class_names if name.lower() == 'background'), None)

    def _sync_background_row(self):
        """Give the background row the Options checkbox's state, ticked and enabled.

        The ticked state is copied here as well as on toggle because
        _sync_semantic_prediction_options clears the Options checkbox with its
        signals blocked. Ticking the row while auto-vectorize is on would switch
        auto-vectorize off behind the user's back, so the row is locked
        whenever the Options checkbox is.
        """
        background = self._background_class_name()
        if background is None or not hasattr(self, 'predict_background_checkbox'):
            return
        self.set_class_included(background, self.predict_background_checkbox.isChecked())
        checkbox = self.class_checkboxes.get(background)
        if checkbox is not None:
            checkbox.setEnabled(self.predict_background_checkbox.isEnabled())

    def on_class_filter_changed(self, class_name, included):
        """Mirror the background row onto the Options background checkbox.

        The background row and that checkbox are one setting shown twice; the
        other direction goes through _sync_semantic_prediction_options.
        """
        if (class_name == self._background_class_name()
                and self.predict_background_checkbox.isChecked() != included):
            self.predict_background_checkbox.setChecked(included)

    def check_and_display_class_names(self, warn_missing=True):
        """Build the labels table with the background row matching the Options checkbox."""
        # Before the build too, so the row's checkbox is created in the right state
        self._sync_background_row()
        super().check_and_display_class_names(warn_missing=warn_missing)
        self._sync_background_row()

    def setup_sam_layout(self):
        pass

    def setup_thresholds_layout(self):
        """
        Setup threshold control section using ThresholdsWidget.
        """
        # Area is shown but only bites when the mask is vectorized; there is no
        # per-instance area to filter on while the output stays a semantic mask.
        self.thresholds_widget = ThresholdsWidget(
            self.main_window,
            show_max_detections=False,
            show_boundary=False,
            show_uncertainty=True,
            show_iou=False,
            show_area=True
        )
        self.layout.addWidget(self.thresholds_widget)
        self._sync_semantic_prediction_options()

    def load_model(self):
        """Load the semantic model using Ultralytics YOLO (sem task)."""
        if not self.model_path:
            QMessageBox.warning(self, "Warning", "Please select a model file first")
            return

        # Make cursor busy
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # Use YOLO for semantic segmentation
            # Ensure task is correct
            self.task = 'semantic'

            # Adjust batch size heuristics (keep consistent with Detect)
            if self.model_path.endswith('.engine'):
                self.BATCH_SIZE = 1
            else:
                self.BATCH_SIZE = 16

            # Load the model
            self.loaded_model = YOLO(self.model_path, task=self.task)

            try:
                imgsz = self.loaded_model.__dict__['overrides'].get('imgsz', 640)
            except Exception:
                imgsz = 640

            self.imgsz = imgsz
            # Warm up the model.  Pass the same device/quantize the predict paths
            # use: ultralytics fixes fp16 when the predictor is created and
            # silently rebuilds the whole predictor on the first call whose
            # device= differs, so the warmup must match or later quantize=16
            # calls run in fp32.  The predictor class too: older Ultralytics
            # never rebuilds for a different one, so the warmup's sticks.
            self.loaded_model(np.zeros((imgsz, imgsz, 3), dtype=np.uint8),
                              device=self.main_window.device, quantize=16,
                              predictor=SemanticConfidencePredictor)

            if self.loaded_model.task != 'semantic':
                # Force the task to semantic if the model was loaded with a different task (e.g., due to old YOLO version)
                self.loaded_model.task = 'semantic'

            # Get class names from the loaded model (preserves background if present)
            try:
                self.class_names = list(self.loaded_model.names.values())
            except Exception:
                # Fallback
                self.class_names = []

            # Check for unmapped classes
            mapped_classes, unmapped_classes, unused_mapping_keys = self._find_unmapped_classes()

            if not self.class_mapping:
                self.handle_missing_class_mapping(ask=not self.quiet_load)
            elif unmapped_classes:
                self.add_labels_to_label_window()
                self.handle_missing_class_mapping(unmapped_classes,
                                                  ask=not self.quiet_load)
            else:
                self.add_labels_to_label_window()

            # Display the class names
            self.check_and_display_class_names(warn_missing=not self.quiet_load)
            self.model_state_changed.emit()

            # Update the status bar
            self.status_bar.setText(f"Model loaded: {os.path.basename(self.model_path)}")
            if not self.quiet_load:
                QMessageBox.information(self, "Model Loaded", "Model loaded successfully.")

        except RuntimeError:
            # Model load was cancelled by user
            self.loaded_model = None
            self.class_names = []
            self.auto_created_labels = set()
            QApplication.restoreOverrideCursor()
            return
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model: {str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    def predict(self, image_paths=None, progress_bar=None):
        """
        Make predictions on the given image paths using the loaded model.
        Processes tiles one-by-one to conserve memory and update the UI in real-time.

        Args:
            image_paths: List of image paths to process. If None, uses the current image.
        """
        if not self.loaded_model:
            return

        if not image_paths:
            # Predict only the current image
            if self.annotation_window.current_image_path is None:
                QMessageBox.warning(self, "Warning", "No image is currently loaded for annotation.")
                return
            image_paths = [self.annotation_window.current_image_path]

        # Get project labels for mask annotation creation
        project_labels = self.main_window.label_window.labels
        # Get full list of model class names for _reconstruct_semantic_mask
        try:
            model_class_names = list(self.loaded_model.names.values())
        except Exception:
            model_class_names = ['background'] + self.class_names

        # Make cursor busy
        QApplication.setOverrideCursor(Qt.WaitCursor)
        
        # Track if we created the progress bar ourselves
        progress_bar_created_here = progress_bar is None
        
        try:
            # --- We process one image at a time ---
            for idx, image_path in enumerate(image_paths):
                
                # --- 1. Get Raster and Work Items ---
                raster = self.image_window.raster_manager.get_raster(image_path)
                if raster is None:
                    print(f"Warning: Could not get raster for {image_path}. Skipping.")
                    continue

                _is_video_frame = isinstance(image_path, str) and '::frame_' in image_path

                if (not _is_video_frame
                        and image_path == self.annotation_window.current_image_path):
                    # Through the annotation window, so a mask this run creates is
                    # put on the canvas like a painted one and its tiles show as
                    # they land. raster.get_mask_annotation alone leaves a new mask
                    # with no graphics item, which showed nothing until the image
                    # was reopened.
                    mask_annotation = self.annotation_window.current_mask_annotation
                else:
                    # Ensure the raster has a mask annotation; show a status message the first time
                    if raster.mask_annotation is None:
                        self.main_window.status_bar.showMessage(
                            f"Creating mask annotation for {os.path.basename(image_path)}…", 3000
                        )
                        QApplication.processEvents()
                        raster.get_mask_annotation(project_labels)
                    mask_annotation = raster.mask_annotation
                # This call ensures the mask is synced with the live labels
                mask_annotation.sync_label_map(project_labels)
                # Get the mapping from Label UUID -> internal mask class ID (once)
                mask_annotation_map = mask_annotation.label_id_to_class_id_map

                # Snapshot the mask state before any modification so the entire
                # prediction can be undone/redone as a single action.
                _before_mask_snapshot = mask_annotation.mask_data.copy()

                # Suppress per-tile video cache syncs during the tile loop; we do
                # one efficient sync after all tiles are done (see below).
                if _is_video_frame:
                    self.annotation_window._deferring_video_cache_sync = True

                # Work-area inference should only touch the predicted tiles.
                # Full-image inference still clears the old mask so the result
                # replaces the entire canvas in one pass.
                is_full_image = self.annotation_window.get_selected_tool() != "work_area"

                if is_full_image:
                    # Zero the data in-place so stale full-image predictions do not
                    # accumulate across runs. Work-area mode intentionally skips this
                    # so untouched regions remain intact.
                    try:
                        mask_annotation.mask_data[:] = 0
                        mask_annotation.update_graphics_item()  # repaint blank in-place
                        # If the image being processed is the one currently displayed,
                        # ensure the graphics_item is registered in the scene now so
                        # tile repaints are immediately visible.
                        #
                        # Skip this for video frames: their mask is drawn via the
                        # per-frame overlay, not a graphics_item, and
                        # load_mask_annotation would restore the frame's OLD cached
                        # mask back over the slate we just zeroed — corrupting the
                        # fresh full-image prediction. The displayed frame is
                        # reloaded once after the whole batch (see finally block).
                        if (not _is_video_frame
                                and image_path == self.annotation_window.current_image_path):
                            self.annotation_window.load_mask_annotation()
                    except Exception:
                        pass

                # Handle video virtual-frame paths specially (video.mp4::frame_N)
                work_items_data = None
                work_areas = None
                if isinstance(image_path, str) and '::frame_' in image_path:
                    from coralnet_toolbox.Rasters.VideoRaster import VideoRaster
                    video_path, frame_idx = VideoRaster.parse_frame_path(image_path)

                    # RasterManager.get_raster resolves virtual paths to the underlying video raster
                    # Ensure the raster is a VideoRaster before using frame APIs
                    if hasattr(raster, 'raster_type') and raster.raster_type == 'VideoRaster':
                        if is_full_image:
                            # For full-image semantic prediction on a video frame, pass the raw BGR numpy array
                            bgr = raster.get_bgr_frame(frame_idx)
                            if bgr is None:
                                print(f"Warning: Could not read frame {frame_idx} from {video_path}. Skipping.")
                                continue
                            work_items_data = [bgr]
                            work_areas = [None]
                        else:
                            # For work-area mode, update the shim to point at this frame
                            raster.update_shim_for_frame(frame_idx)
                            # A VideoRaster stores work areas for every frame in
                            # one flat list keyed by the virtual frame path;
                            # restrict to this frame so other frames' areas are
                            # not cropped from (and applied to) the current frame.
                            work_areas = [
                                wa for wa in raster.get_work_areas()
                                if wa.image_path == image_path
                            ]
                            # Request BGR arrays to match cv2.imread behavior
                            work_items_data = [
                                raster.get_work_area_data(wa, as_format='BGR')
                                for wa in work_areas
                            ]  # List of np.ndarray
                    else:
                        # Fallback to normal handling if raster isn't a VideoRaster
                        if is_full_image:
                            work_items_data = [raster.image_path]
                            work_areas = [None]
                        else:
                            work_areas = raster.get_work_areas()
                            work_items_data = raster.get_work_areas_data(as_format='BGR')
                else:
                    # Regular (non-video) path handling
                    if is_full_image:
                        work_items_data = [raster.image_path]  # List with one string
                        work_areas = [None]  # Dummy list to make loops match
                    else:
                        # Get both parallel lists: coordinate objects and data arrays
                        work_areas = raster.get_work_areas()  # List of WorkArea objects
                        # Request BGR arrays to match cv2.imread behavior
                        work_items_data = raster.get_work_areas_data(as_format='BGR')  # List of np.ndarray

                if not work_items_data or not work_areas:
                    print(f"Warning: No work items found for {image_path}. Skipping.")
                    continue
                    
                if len(work_items_data) != len(work_areas):
                    print(f"Error: Mismatch in work items. Data: {len(work_items_data)}, Areas: {len(work_areas)}")
                    continue

                # --- 2. Setup Progress Bar (New Style) ---
                title = f"Predicting: {idx + 1}/{len(image_paths)} - {os.path.basename(image_path)}"
                if progress_bar is None:
                    progress_bar = ProgressBar(self.annotation_window)
                    progress_bar.show()
                progress_bar.set_title(title)
                progress_bar.start_progress(len(work_items_data))  # Total is number of tiles
                
                # --- 3. Process Tiles in Batches (like Detect) ---
                try:
                    include_bg = (
                        getattr(self, 'predict_background_checkbox', None) is not None
                        and self.predict_background_checkbox.isChecked()
                    )
                    excluded_class_names = set(self.excluded_class_names)
                    # Iterate in chunks of BATCH_SIZE to maximise GPU utilisation
                    for batch_start in range(0, len(work_items_data), self.BATCH_SIZE):
                        batch_data  = work_items_data[batch_start:batch_start + self.BATCH_SIZE]
                        batch_areas = work_areas[batch_start:batch_start + self.BATCH_SIZE]

                        if not is_full_image:
                            for wa in batch_areas:
                                if wa is not None:
                                    wa.highlight()
                            QApplication.processEvents()

                        # --- 3b. Apply Model (batch call) ---
                        results_list = self._apply_model(batch_data)

                        for results_obj, item in zip(results_list or [], batch_areas):
                            # --- 3a. Get Offset ---
                            if is_full_image or item is None:
                                offset = (0, 0)
                            else:
                                offset = (int(item.rect.x()), int(item.rect.y()))

                            results_obj.path = image_path  # Fix path

                            # --- 3c. Reconstruct Semantic Mask ---
                            reconstructed_mask = _reconstruct_semantic_mask(
                                results_obj,
                                model_class_names,
                                self.main_window.label_window,
                                mask_annotation_map,
                                include_background=include_bg,
                                excluded_class_names=excluded_class_names,
                            )

                            # --- 3d. Update Main Annotation (streaming, per tile) ---
                            # Silent: an unsilenced write re-counts the whole mask
                            # for the image table on every tile. The repaint is
                            # below, and the table is refreshed once per image.
                            mask_annotation.update_mask_with_mask(
                                reconstructed_mask,
                                top_left=offset,
                                silent=True,
                            )
                            progress_bar.update_progress()

                        mask_annotation.refresh_graphics()

                        if not is_full_image:
                            for wa in batch_areas:
                                if wa is not None:
                                    wa.unhighlight()

                        # Full-image mode only ever has one item
                        if is_full_image:
                            break

                except Exception as e:
                    print(f"An error occurred during prediction on {image_path}: {e}")
                    # Let the outer finally block handle cleanup
                
                # --- 4. Push undo action ---
                actions_for_this_image = []
                history_description = "Semantic prediction"

                # Batch inference runs the same call, so the two paths cannot
                # drift in what vectorizing a semantic prediction means.
                if self.should_auto_vectorize():
                    history_description = "Semantic prediction & vectorize"
                vector_annotations, vectors_added = self.vectorize_mask_annotation(
                    mask_annotation, raster, image_path,
                )

                _history_action = MaskEditAction.from_snapshot(
                    mask_annotation, _before_mask_snapshot, description=history_description
                )
                if not _history_action.is_empty():
                    actions_for_this_image.append(_history_action)

                if vectors_added:
                    actions_for_this_image.append(
                        AddAnnotationsAction(self.annotation_window, vector_annotations)
                    )

                if actions_for_this_image:
                    if len(actions_for_this_image) > 1:
                        compound_action = CompoundAction(actions_for_this_image, description=history_description)
                        self.annotation_window.action_stack.push(compound_action)
                    else:
                        self.annotation_window.action_stack.push(actions_for_this_image[0])

                # --- 5. Recalculate Stats ---
                # This is called *after* all tiles for an image are done
                mask_annotation.recalculate_class_statistics()

                # The image table's count. The tile writes were silent, and nothing
                # listened to a mask this run created anyway. Video frames get
                # theirs from the cache sync below.
                if not _is_video_frame:
                    self.image_window.update_image_annotations(image_path)

                # For video frames: lift the deferral and sync THIS frame's mask
                # into the per-frame cache under its own path. The VideoRaster
                # shares one mask_annotation across all frames and the next loop
                # iteration zeroes mask_data, so the result must be captured here,
                # keyed to image_path (not the displayed current_image_path).
                if _is_video_frame:
                    try:
                        self.annotation_window._deferring_video_cache_sync = False
                        self.annotation_window._sync_video_mask_to_cache(frame_path=image_path)
                    except Exception:
                        pass

        except Exception as e:
            print(f"A fatal error occurred during the prediction workflow: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Always clear the deferral flag so brush strokes after a failed
            # predict still sync immediately.
            try:
                self.annotation_window._deferring_video_cache_sync = False
            except Exception:
                pass
            # For video: the shared mask_data now holds whichever frame was
            # processed last, which may not be the displayed frame. Reload the
            # displayed frame from its per-frame cache so the live mask_data and
            # overlay match what is on screen (and so a subsequent brush stroke
            # edits the correct frame's pixels rather than a stale prediction).
            try:
                if '::frame_' in str(self.annotation_window.current_image_path):
                    self.annotation_window.load_mask_annotation()
            except Exception:
                pass
            # --- 6. Final Cleanup ---
            # This block now runs ONCE at the end of the entire function
            if progress_bar_created_here and progress_bar is not None:
                progress_bar.finish_progress()
                progress_bar.stop_progress()
                progress_bar.close()
                
            QApplication.restoreOverrideCursor()
            gc.collect()
            empty_cache()

    def should_auto_vectorize(self):
        """Whether a finished prediction should be turned into polygons.

        Background prediction and vectorizing are mutually exclusive -- a
        background class covers the whole frame, so tracing it produces one
        polygon the size of the image -- and the dialog already refuses to tick
        both. Checked again here because the answer is read by batch inference
        too, from a snapshot taken before the run rather than from the widgets.
        """
        vectorize = (getattr(self, 'auto_vectorize_checkbox', None) is not None
                     and self.auto_vectorize_checkbox.isChecked())
        include_background = (getattr(self, 'predict_background_checkbox', None) is not None
                              and self.predict_background_checkbox.isChecked())
        return bool(vectorize and not include_background)

    def should_split_touching(self):
        """Whether touching objects of a class are separated before tracing."""
        return bool(getattr(self, 'split_touching_checkbox', None) is not None
                    and self.split_touching_checkbox.isChecked())

    def vectorize_mask_annotation(self, mask_annotation, raster, image_path,
                                  auto_vectorize=None, split_touching=None):
        """Turn a predicted mask into polygons, and clear the pixels they came from.

        The whole of what "auto-vectorize" means, in one call: trace, optionally
        separate touching objects first, apply the area threshold, file the
        survivors as annotations, and empty the mask of everything that became a
        polygon or was rejected on the way. Both the deploy dialog and batch
        inference go through here, so neither can quietly acquire a different
        idea of the operation.

        ``auto_vectorize`` and ``split_touching`` default to the dialog's own
        checkboxes. Batch inference passes the values it snapshotted before the
        run instead, so a mid-run toggle cannot apply to half a batch.

        Returns (annotations, added) -- the annotations that reached the project
        and whether they were accepted. On a failed add the mask keeps the
        pixels rather than being cleared with nothing to show for it.
        """
        if auto_vectorize is None:
            auto_vectorize = self.should_auto_vectorize()
        if not auto_vectorize:
            return [], False
        if split_touching is None:
            split_touching = self.should_split_touching()

        # Regions too small to become polygons are noise, and so are the ridge
        # pixels splitting leaves between neighbours. Collect both so they can be
        # dropped below rather than left behind as stray mask specks and seams.
        rejected_indices = []
        split_stats = {}
        vector_annotations = []
        vectors_added = False

        try:
            _vectorize_start = time.perf_counter()
            vector_annotations = mask_annotation.to_vector_annotations(
                transparency=self.main_window.get_transparency_value(),
                show_confidence=False,
                min_hole_area=500,
                rejected_indices_out=rejected_indices,
                split_touching=split_touching,
                split_stats_out=split_stats,
                # A VideoRaster's mask is shared across frames and carries the
                # video's path, so without this the new polygons are filed under
                # "clip.mp4" -- a key no frame ever displays -- while the mask
                # pixels they came from are cleared. image_path here is already
                # the virtual frame path for a video frame.
                image_path=image_path,
            )
            self._report_vectorize_timing(
                len(vector_annotations),
                time.perf_counter() - _vectorize_start,
                split_stats=split_stats,
            )
        except Exception as e:
            print(f"Warning: Failed to vectorize semantic prediction for {image_path}: {e}")
            vector_annotations = []
            rejected_indices = []

        vector_annotations, area_dropped = self._filter_annotations_by_area(
            vector_annotations, raster
        )
        if area_dropped:
            # The bounds and the sizes they were applied to, not just the count: a
            # filter that drops everything looks identical to a broken vectorizer
            # without them, and the threshold is in real-world units the polygons
            # are not.
            print(f"Area filter dropped {len(area_dropped)} of "
                  f"{len(area_dropped) + len(vector_annotations)} polygons "
                  f"for {os.path.basename(str(image_path))} "
                  f"{self._describe_area_filter(area_dropped + vector_annotations, raster)}")

        if vector_annotations:
            try:
                self.annotation_window.add_annotations(vector_annotations, record_action=False)
            except Exception as e:
                print(f"Warning: Failed to apply vector annotations for {image_path}: {e}")
                vector_annotations = []
            else:
                vectors_added = True

        # Clear the vectorized regions, the ones the area filter rejected, and the
        # sub-threshold specks in one pass. A region excluded by size is residue
        # just like a speck: leaving it would strand mask pixels with no polygon to
        # match. This still runs when nothing vectorized, so a mask made entirely of
        # specks is emptied rather than left intact.
        if vectors_added or area_dropped or rejected_indices:
            try:
                mask_annotation.clear_pixels_for_annotations(
                    (vector_annotations if vectors_added else []) + area_dropped,
                    extra_flat_indices=rejected_indices,
                )
            except Exception as e:
                print(f"Warning: Failed to clear semantic pixels for {image_path}: {e}")

        return vector_annotations, vectors_added

    def _filter_annotations_by_area(self, annotations, raster):
        """Split vectorized polygons on the area threshold.

        Returns (kept, dropped). The bound is resolved against this raster, so a
        real-world threshold picks out the same physical size on every image. A
        bound that cannot be resolved - a real-world threshold on a raster with
        no scale - keeps everything rather than silently discarding it.

        Polygon area is measured directly instead of from a bounding box, so a
        branching colony is judged on what it actually covers.
        """
        if not annotations:
            return [], []

        image_area, m2_per_px = raster_metrics(raster)
        bounds = resolve_area_bounds_px(
            self.thresholds_widget.get_area_thresh_min(),
            self.thresholds_widget.get_area_thresh_max(),
            self.thresholds_widget.get_area_thresh_mode(),
            image_area,
            m2_per_px,
        )

        if bounds is None:
            return list(annotations), []

        min_px, max_px = bounds
        kept = []
        dropped = []
        for annotation in annotations:
            try:
                area_px = annotation.get_area()
            except Exception:
                # An unmeasurable polygon is kept: the filter should never be the
                # reason a prediction disappears without explanation.
                area_px = None

            if area_px is None or min_px <= area_px <= max_px:
                kept.append(annotation)
            else:
                dropped.append(annotation)

        return kept, dropped

    def _describe_area_filter(self, annotations, raster):
        """The bounds the area filter used, and the sizes it judged, in pixels.

        Only ever reached on the drop path. Both halves are needed to read that
        line: the threshold is set in image shares or real-world units, so the
        pixel bound it resolves to on this raster is not something the user can
        work out from the slider, and neither is where the polygons fell
        relative to it.
        """
        try:
            image_area, m2_per_px = raster_metrics(raster)
            bounds = resolve_area_bounds_px(
                self.thresholds_widget.get_area_thresh_min(),
                self.thresholds_widget.get_area_thresh_max(),
                self.thresholds_widget.get_area_thresh_mode(),
                image_area,
                m2_per_px,
            )
            if bounds is None:
                return "(no bounds)"
            areas = []
            for annotation in annotations:
                try:
                    areas.append(annotation.get_area())
                except Exception:
                    continue
            if not areas:
                return f"(kept {bounds[0]:,.0f}-{bounds[1]:,.0f} px2)"
            return (f"(kept {bounds[0]:,.0f}-{bounds[1]:,.0f} px2; "
                    f"polygons {min(areas):,.0f}-{max(areas):,.0f} px2)")
        except Exception:
            return ""

    def _report_vectorize_timing(self, polygon_count, elapsed_seconds, split_stats=None):
        """Show how long the mask -> polygon conversion took.

        Written to both the status bar and stdout so runs can be compared
        without keeping the window in view.

        The splitting pass is called out separately when it ran: it is the
        expensive half of the conversion on a dense mask, and its share is the
        number to look at when deciding whether the option is worth its cost.
        """
        message = (f"Converted masks into {polygon_count} polygons - "
                   f"{elapsed_seconds:.3f} seconds")
        if split_stats:
            message += (f" ({split_stats.get('seconds', 0.0):.3f}s splitting, "
                        f"{split_stats.get('ridge_px', 0)} px cut)")
        print(message)
        try:
            self.main_window.status_bar.showMessage(message, 10000)
            # The prediction loop holds the event loop, so the status bar would
            # not repaint until the whole run finished without this. repaint(),
            # not processEvents(): batch inference calls this from a worker
            # slot, where a pump runs the next queued frame inside this one.
            self.main_window.status_bar.repaint()
        except Exception:
            pass

    def _apply_model(self, inputs):
        """
        Apply the SemanticModel to the inputs.
        (This method no longer shows its own progress bar)
        """
        # Get prediction parameters. Pixels whose class is less likely than
        # this are left unlabeled (see SemanticConfidencePredictor).
        confidence = self.thresholds_widget.get_uncertainty_thresh()

        # Run prediction on the batch of inputs using Ultralytics YOLO
        results_generator = self.loaded_model(
            inputs,
            conf=confidence,
            device=self.main_window.device,
            imgsz=self.imgsz,
            retina_masks=True,
            quantize=16,
            stream=True,
            predictor=SemanticConfidencePredictor,
        )

        # Convert stream to list and cleanup
        results = list(results_generator)
        gc.collect()
        empty_cache()
        return results
