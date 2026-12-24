import os
import json
import pickle
import time

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QFileDialog, QVBoxLayout, QPushButton,
                             QMessageBox, QApplication, QGroupBox, QHBoxLayout, 
                             QFormLayout, QLineEdit)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.QtLabelWindow import Label

from coralnet_toolbox.Annotations.QtPatchAnnotation import PatchAnnotation
from coralnet_toolbox.Annotations.QtPolygonAnnotation import PolygonAnnotation
from coralnet_toolbox.Annotations.QtRectangleAnnotation import RectangleAnnotation
from coralnet_toolbox.Annotations.QtMultiPolygonAnnotation import MultiPolygonAnnotation
from coralnet_toolbox.Annotations.QtMaskAnnotation import MaskAnnotation

from coralnet_toolbox.WorkArea import WorkArea

from coralnet_toolbox.Common.QtUpdateImagePaths import UpdateImagePaths
from coralnet_toolbox.MetaData import MetaDataSchema

from coralnet_toolbox.QtProgressBar import ProgressBar

from coralnet_toolbox.utilities import STATUS_SUMMARY_MS, plural, show_status


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class OpenProject(QDialog):
    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        self.label_window = main_window.label_window
        self.image_window = main_window.image_window
        self.annotation_window = main_window.annotation_window

        self.current_project_path = self.main_window.current_project_path
        
        self.updated_paths = {}
        self.removed_paths = set()

        self.setWindowTitle("Open Project")
        self.resize(600, 100)

        # Setup the open file layout
        self.setup_open_layout()
        # Setup the buttons layout
        self.setup_buttons_layout()
        
    def showEvent(self, event):
        """Override showEvent to set the current project path in the file path edit."""
        super().showEvent(event)
        self.file_path_edit.setText(self.current_project_path)

    def setup_open_layout(self):
        """Setup the layout for opening a project."""
        # Create main layout
        layout = QVBoxLayout()
        group_box = QGroupBox("Open Project")
        form_layout = QFormLayout()

        # Create horizontal layout for path and browse button
        path_layout = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setReadOnly(True)
        self.file_path_edit.setToolTip("Path to the project file (.bin or .json).")
        path_layout.addWidget(self.file_path_edit)

        # Add browse button
        self.browse_button = QPushButton("Browse")
        self.browse_button.clicked.connect(self.browse_file)
        self.browse_button.setToolTip("Browse for a project file to open.")
        path_layout.addWidget(self.browse_button)
        
        # Add to form layout
        form_layout.addRow("Project File:", path_layout)
        
        # Set group box layout
        group_box.setLayout(form_layout)
        
        # Add group box to main layout
        layout.addWidget(group_box)
        self.setLayout(layout)

    def setup_buttons_layout(self):
        """Setup the layout for the buttons."""
        layout = self.layout()

        # Create horizontal layout for buttons
        button_layout = QHBoxLayout()

        # Add open button
        self.open_button = mark_primary(QPushButton("Open"))
        self.open_button.clicked.connect(self.load_selected_project)
        self.open_button.setToolTip("Load the selected project file into the application.")
        button_layout.addStretch()
        button_layout.addWidget(self.open_button)

        # Add cancel button
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close this dialog without opening a project.")
        button_layout.addWidget(self.cancel_button)

        layout.addLayout(button_layout)

    def browse_file(self):
        """Open a file dialog to select a project JSON file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, 
                                                   "Open Project", 
                                                   "", 
                                                   "Binary Files (*.bin);;JSON Files (*.json);;All Files (*)", 
                                                   options=options)
        if file_path:
            self.file_path_edit.setText(file_path)
            
    def load_selected_project(self):
        """Load the selected project file."""
        file_path = self.file_path_edit.text()
        if file_path:
            self.load_project(file_path)
        else:
            QMessageBox.warning(self, 
                                "Error", 
                                "Please select a project file first.")

    def open_project(self):
        """Open a project from a JSON file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, 
                                                   "Open Project", 
                                                   "", 
                                                   "Binary Files (*.bin);;JSON Files (*.json);;All Files (*)", 
                                                   options=options)
        if file_path:
            self.load_project(file_path)

    def load_project(self, file_path):
        """Load a project from a JSON file."""
        # The steps below post their own messages without a timeout; every way
        # out of this method posts the closing one that replaces them.
        show_status(self.main_window, f"Opening {os.path.basename(file_path)}...")

        try:
            # Make the cursor busy
            QApplication.setOverrideCursor(Qt.WaitCursor)
            start_time = time.perf_counter()

            # Decide how to load based on extension. Support .bin (pickle) and .json.
            _, ext = os.path.splitext(file_path)
            if ext.lower() == '.bin':
                with open(file_path, 'rb') as file:
                    project_data = pickle.load(file)
            elif ext.lower() == '.json':
                with open(file_path, 'r') as file:
                    project_data = json.load(file)
            else:
                # Try JSON first, then pickle as fallback
                try:
                    with open(file_path, 'r') as file:
                        project_data = json.load(file)
                except Exception:
                    with open(file_path, 'rb') as file:
                        project_data = pickle.load(file)

            # Handle both new and old project formats for images and work areas
            images_data = project_data.get('images', project_data.get('image_paths'))
            legacy_workareas = project_data.get('workareas')  # For backward compatibility

            # Per-open path decisions from Update Image Paths; never carry them
            # over from a previous open, even when this project has no images.
            self.updated_paths = {}
            self.removed_paths = set()

            # Update main window with loaded project data
            self.import_images(images_data, legacy_workareas)
            self.import_labels(project_data.get('labels'))
            # Before the annotations: their sparse metadata values are only
            # meaningful against a known set of field definitions.
            self.import_metadata_schema(project_data.get('metadata_schema'))
            self.import_annotations(project_data.get('annotations'))
            # After the labels exist and any legacy raster-level masks have been
            # attached: video frame masks were saved with the class IDs of a
            # previous session's label order, so translate them into this one's.
            self.resolve_video_frame_masks()

            # Update current project path
            self.current_project_path = file_path
            elapsed = time.perf_counter() - start_time
            missing_count = len(self.main_window.missing_project_images)
            missing_note = (f" {plural(missing_count, 'image')} missing, kept in the project file."
                            if missing_count else "")
            show_status(self.main_window,
                        f"Opened {os.path.basename(file_path)}: "
                        f"{plural(len(self.image_window.raster_manager.image_paths), 'image')}, "
                        f"{plural(len(self.label_window.labels), 'label')}, "
                        f"{plural(len(self.annotation_window.annotations_dict), 'annotation')} "
                        f"({elapsed:.2f}s).{missing_note}",
                        STATUS_SUMMARY_MS)

        except Exception as e:
            show_status(self.main_window, f"Opening the project failed: {e}", STATUS_SUMMARY_MS)
            QMessageBox.warning(self.annotation_window, 
                                "Error Loading Project", 
                                f"An error occurred while loading the project: {str(e)}")

        finally:
            # Restore the cursor to the default cursor
            QApplication.restoreOverrideCursor()
        
        # Exit
        self.accept()

    def import_images(self, images_data, legacy_workareas=None):
        """Import images, states, and work areas from the given data."""
        if not images_data:
            return
        show_status(self.main_window, f"Importing {plural(len(images_data), 'image')}...")

        is_new_format = isinstance(images_data[0], dict)
        original_paths = [img['path'] for img in images_data] if is_new_format else list(images_data)
        image_paths = original_paths

        if not all(os.path.exists(path) for path in original_paths):
            # Relink what the user can find; whatever stays missing is skipped
            # below and kept in the project file rather than ending the open.
            # Images the user removed are dropped, annotations and all.
            image_paths, self.updated_paths, _still_missing, removed = UpdateImagePaths.update_paths(
                original_paths, self.main_window)
            self.removed_paths = set(removed)

        total_images = len(image_paths)
        progress_bar = ProgressBar(self.image_window, title="Importing Images")
        progress_bar.show()
        progress_bar.start_progress(total_images)

        try:
            # Keyed by the SAVED path: a relinked image must still find its state.
            image_data_map = {img['path']: img for img in images_data} if is_new_format else {}
            progress_batch = 0
            PROGRESS_BATCH_SIZE = 50  # Update UI every 50 images instead of every image

            # Add images directly to the manager without emitting signals
            for original_path, path in zip(original_paths, image_paths):
                if original_path in self.removed_paths:
                    # Also clears anything an earlier open in this session kept.
                    self.forget_missing_image(original_path)
                    progress_batch += 1
                    continue

                data = image_data_map.get(original_path)
                # Determine canonical raster type (only 'raster_type' expected)
                r_type = data.get('raster_type', None) if data else None

                if not os.path.exists(path):
                    pass  # still missing: nothing to open, kept below
                elif r_type == 'VideoRaster':
                    self.image_window.raster_manager.add_video_raster(path)
                elif r_type == 'OrthoRaster':
                    # Add an OrthoRaster instance
                    try:
                        self.image_window.raster_manager.add_ortho_raster(path)
                    except Exception:
                        # Fallback to generic add
                        self.image_window.raster_manager.add_raster(path, emit_signal=False)
                else:
                    # Call the manager directly to add the raster silently
                    self.image_window.raster_manager.add_raster(path, emit_signal=False)

                raster = self.image_window.raster_manager.get_raster(path)
                if not raster:
                    # Missing or unreadable: keep the saved entry (and any legacy
                    # work areas) so the next save writes it back unchanged.
                    self.keep_missing_image(original_path, data, legacy_workareas)
                    progress_batch += 1
                    if progress_batch >= PROGRESS_BATCH_SIZE:
                        progress_bar.advance_progress(progress_batch)
                        progress_batch = 0
                    continue

                # Loaded now, so anything kept for it from an earlier open in
                # this session would be written twice.
                self.forget_missing_image(original_path)

                if data:
                    # Use the raster's update_from_dict method
                    raster.update_from_dict(data)
                
                # Batch progress updates to reduce UI thread load
                progress_batch += 1
                if progress_batch >= PROGRESS_BATCH_SIZE:
                    progress_bar.advance_progress(progress_batch)
                    progress_batch = 0
            
            # Flush remaining progress
            progress_bar.advance_progress(progress_batch)

            if legacy_workareas:
                for image_path, work_areas_list in legacy_workareas.items():
                    current_path = self.updated_paths.get(image_path, image_path)
                    raster = self.image_window.raster_manager.get_raster(current_path)
                    if raster:
                        for work_area_data in work_areas_list:
                            work_area = WorkArea.from_dict(work_area_data, current_path)
                            raster.add_work_area(work_area)

        except Exception as e:
            QMessageBox.warning(self.annotation_window,
                                "Error Importing Image(s)",
                                f"An error occurred while importing image(s): {str(e)}")
        finally:
            # Manually perform the UI updates ONCE for all imported images
            self.image_window.update_search_bars()
            self.image_window.filter_images(use_threading=False)
            
            progress_bar.stop_progress()
            progress_bar.close()

    def keep_missing_image(self, path, data=None, legacy_workareas=None):
        """Hold a project image that could not be loaded so saving keeps it."""
        entry = dict(data) if data else {'path': path}
        if not data and legacy_workareas and legacy_workareas.get(path):
            # Older projects stored work areas beside the images; the current
            # format nests them, which is the form the next save writes.
            entry['work_areas'] = list(legacy_workareas[path])
        self.main_window.missing_project_images[path] = entry

    def forget_missing_image(self, path):
        """Drop anything kept for an image that has now been loaded."""
        self.main_window.missing_project_images.pop(path, None)
        kept_annotations = self.main_window.missing_project_annotations
        if kept_annotations:
            frame_prefix = f"{path}::frame_"
            for key in [k for k in kept_annotations if k == path or k.startswith(frame_prefix)]:
                del kept_annotations[key]

    def keep_missing_annotations(self, image_path, image_annotations):
        """Hold the saved annotations of an image that is not loaded.

        Returns:
            bool: False if the image was removed in Update Image Paths, in which
                  case its annotations are dropped instead.
        """
        base_path = image_path.rsplit('::frame_', 1)[0]
        if base_path in self.removed_paths:
            return False
        self.main_window.missing_project_annotations.setdefault(image_path, []).extend(image_annotations)
        return True

    def resolve_video_frame_masks(self):
        """Remap every video's restored per-frame masks into the live label space.

        VideoRaster.update_from_dict decodes the pixels during import_images, but
        that runs before import_labels, so the class IDs cannot be resolved to
        Label objects yet. This is the second half of that restore.
        """
        try:
            project_labels = self.label_window.labels
            for image_path in list(self.image_window.raster_manager.image_paths):
                raster = self.image_window.raster_manager.get_raster(image_path)
                if raster is None:
                    continue
                try:
                    raster.resolve_frame_mask_labels(project_labels)
                except AttributeError:
                    continue  # not a VideoRaster
                except Exception as e:
                    print(f"Error resolving frame masks for {image_path}: {e}")
                if raster.has_frame_masks:
                    try:
                        self.image_window.update_image_annotations(image_path, update_counts=False)
                    except Exception:
                        pass
        except Exception as e:
            print(f"Error resolving video frame masks: {e}")

    def import_labels(self, labels):
        """Import labels from the given list."""
        if not labels:
            return
        show_status(self.main_window, f"Importing {plural(len(labels), 'label')}...")
        
        # Create a progress bar
        total_labels = len(labels)
        progress_bar = ProgressBar(self.annotation_window, "Importing Labels")
        progress_bar.show()
        progress_bar.start_progress(total_labels)

        try:
            # Import the labels
            for label in labels:
                # Create a new label object
                label = Label.from_dict(label)
                
                # Create a new label if it doesn't already exist
                label = self.label_window.add_label_if_not_exists(label.short_label_code,
                                                                  label.long_label_code,
                                                                  label.color,
                                                                  label.id,
                                                                  refresh_ui=False)
                # Update the progress bar
                progress_bar.update_progress()
                
        except Exception as e:
            QMessageBox.warning(self.annotation_window,
                                "Error Importing Labels",
                                f"An error occurred while importing Labels: {str(e)}")

        finally:
            # Close progress bar
            progress_bar.stop_progress()
            progress_bar.close()

            try:
                self.label_window.update_labels_per_row()
                self.label_window.reorganize_labels()
                self.label_window.update_label_count()
                self.main_window.image_window.update_search_bars()
                self.label_window.update_tooltips()
            except Exception:
                pass

    def import_metadata_schema(self, schema_data):
        """Restore the project's metadata field definitions.

        A missing key means a project saved before metadata existed, which is
        not an error -- the window simply starts with an empty schema.
        """
        try:
            self.main_window.metadata_window.set_schema(
                MetaDataSchema.from_dict(schema_data)
            )
        except Exception as e:
            print(f"Error importing metadata schema: {e}")

    def import_annotations(self, annotations):
        """Import annotations from the given dictionary."""
        if not annotations:
            return

        # Start the progress bar
        total_annotations = sum(len(image_annotations) for image_annotations in annotations.values())
        show_status(self.main_window, f"Importing {plural(total_annotations, 'annotation')}...")
        progress_bar = ProgressBar(self.annotation_window, title="Importing Annotations")
        progress_bar.show()
        progress_bar.start_progress(total_annotations)

        # Required attributes of an annotation
        keys = ['label_short_code', 'label_long_code', 'annotation_color', 'image_path', 'label_id']

        skipped_count = 0
        duplicate_count = 0
        kept_count = 0  # annotations of images that are not loaded, held for saving
        removed_count = 0  # annotations of images removed in Update Image Paths

        # OPTIMIZATION: Create lists to hold objects for batch processing
        all_new_annotations = []
        images_to_update = set()
        mask_annotations_to_set = []  # collect (image_path, MaskAnnotation) to assign after loop

        try:
            # Local references for speed
            ann_window = self.annotation_window
            img_window = self.image_window
            lbl_window = self.label_window
            raster_manager = img_window.raster_manager

            # Pre-cache existing annotation IDs and label map for fast lookup
            existing_ids = set(ann_window.annotations_dict.keys())

            # Batched progress updates: reduce frequent UI calls
            progress_batch = 0
            PROGRESS_BATCH_SIZE = 64

            # Loop through the annotations to create objects
            for image_path, image_annotations in annotations.items():
                # Resolve updated path mapping quickly
                updated_path = False
                if not raster_manager.has_image_path(image_path):
                    if image_path in self.updated_paths:
                        image_path = self.updated_paths[image_path]
                        updated_path = True
                    elif '::frame_' in image_path:
                        # Virtual video frame path — valid if the base video is loaded
                        base_video = image_path.rsplit('::frame_', 1)[0]
                        # Also check updated_paths for the base video
                        resolved_video = self.updated_paths.get(base_video, base_video)
                        if not raster_manager.has_image_path(resolved_video):
                            print(f"Warning: Video not found for frame path: {image_path}")
                            if self.keep_missing_annotations(image_path, image_annotations):
                                kept_count += len(image_annotations)
                            else:
                                removed_count += len(image_annotations)
                            progress_batch += len(image_annotations)
                            if progress_batch >= PROGRESS_BATCH_SIZE:
                                progress_bar.advance_progress(progress_batch)
                                progress_batch = 0
                            continue
                        # If base video path was remapped, update the virtual path too
                        if resolved_video != base_video:
                            frame_num = image_path.rsplit('::frame_', 1)[1]
                            image_path = f"{resolved_video}::frame_{frame_num}"
                            updated_path = True
                    else:
                        if self.keep_missing_annotations(image_path, image_annotations):
                            print(f"Warning: Image not found: {image_path}")
                            kept_count += len(image_annotations)
                        else:
                            removed_count += len(image_annotations)
                        progress_batch += len(image_annotations)
                        # flush progress batch if needed
                        if progress_batch >= PROGRESS_BATCH_SIZE:
                            progress_bar.advance_progress(progress_batch)
                            progress_batch = 0
                        continue

                per_image_created = 0
                per_image_skipped = 0

                for annotation_dict in image_annotations:
                    # Quick key check
                    if not all(key in annotation_dict for key in keys):
                        skipped_count += 1
                        per_image_skipped += 1
                        progress_batch += 1
                        continue

                    # Duplicate check fast-path
                    ann_id = annotation_dict.get('id')
                    if ann_id and ann_id in existing_ids:
                        duplicate_count += 1
                        per_image_skipped += 1
                        progress_batch += 1
                        continue

                    # If the image path was updated, fix it in-place
                    if updated_path:
                        annotation_dict['image_path'] = image_path

                    annotation_type = annotation_dict.get('type')
                    annotation = None

                    # Create annotation objects without adding to the window yet
                    try:
                        if annotation_type == 'MaskAnnotation':
                            # Delay attaching mask annotations to avoid rasterio/scene ops in the hot loop
                            mask_ann = MaskAnnotation.from_dict(annotation_dict, lbl_window)
                            mask_annotations_to_set.append((image_path, mask_ann))
                        elif annotation_type == 'PatchAnnotation':
                            annotation = PatchAnnotation.from_dict(annotation_dict, lbl_window)
                        elif annotation_type == 'PolygonAnnotation':
                            annotation = PolygonAnnotation.from_dict(annotation_dict, lbl_window)
                        elif annotation_type == 'RectangleAnnotation':
                            annotation = RectangleAnnotation.from_dict(annotation_dict, lbl_window)
                        elif annotation_type == 'MultiPolygonAnnotation':
                            annotation = MultiPolygonAnnotation.from_dict(annotation_dict, lbl_window)
                        else:
                            skipped_count += 1
                            per_image_skipped += 1
                            progress_batch += 1
                            continue

                        if annotation:
                            all_new_annotations.append(annotation)
                            images_to_update.add(image_path)
                            per_image_created += 1

                        # Mark new ID in the temporary set to avoid duplicates in same import
                        if ann_id:
                            existing_ids.add(ann_id)

                    except Exception as inner_e:
                        print(f"Warning: failed creating annotation for {image_path}: {inner_e}")
                        skipped_count += 1
                        per_image_skipped += 1

                    # Batched progress increment (reduce UI overhead)
                    progress_batch += 1
                    if progress_batch >= PROGRESS_BATCH_SIZE:
                        progress_bar.advance_progress(progress_batch)
                        progress_batch = 0

                # flush per-image small remainder to progress
                if progress_batch > 0:
                    progress_bar.advance_progress(progress_batch)
                    progress_batch = 0

            # Add all vector annotations in a single batch operation. Not
            # undoable: opening a project is not an edit, and recording it put
            # every annotation in the project one Ctrl+Z away from deletion.
            if all_new_annotations:
                self.annotation_window.add_annotations(all_new_annotations, record_action=False)

            # Projects saved before the metadata schema existed carry their
            # importer keys in annotation.data; promote them so they are
            # visible and editable rather than silently inert.
            self.main_window.metadata_window.promote_imported(all_new_annotations)

            # Attach mask annotations (done after batch creation to avoid scene thrash)
            for image_path, mask_ann in mask_annotations_to_set:
                raster = raster_manager.get_raster(image_path)
                if raster:
                    raster.mask_annotation = mask_ann

            # Load the mask annotation for the current image into the scene
            self.annotation_window.load_mask_annotation()

            # Refresh every raster that received a mask so the table count reflects
            # the new mask layer immediately, including mask-only images.
            mask_images_to_refresh = {image_path for image_path, _ in mask_annotations_to_set}
            for image_path in mask_images_to_refresh:
                try:
                    self.image_window.update_image_annotations(image_path, update_counts=False)
                except Exception:
                    pass

            if mask_images_to_refresh:
                try:
                    self.main_window.label_window.update_annotation_count()
                except Exception:
                    pass

                try:
                    self.image_window.filter_images(use_threading=False)
                except Exception:
                    pass

        except Exception as e:
            QMessageBox.warning(self.annotation_window,
                                "Error Importing Annotations",
                                f"An error occurred while importing annotations: {str(e)}")

        finally:
            if skipped_count > 0:
                print(f"Warning: Skipped {skipped_count} annotations due to missing keys or other issues.")
            if duplicate_count > 0:
                print(f"Warning: Skipped {duplicate_count} duplicate annotations based on ID.")
            if kept_count > 0:
                print(f"Warning: Kept {kept_count} annotations of missing images for saving.")
            if removed_count > 0:
                print(f"Removed {removed_count} annotations of images removed from the project.")

            # Ensure progress bar completes
            progress_bar.stop_progress()
            progress_bar.close()

            # Force the ImageWindow table to repaint annotation counts.
            # dataChanged signals may be queued; an explicit viewport update ensures
            # counts are visible without requiring a resize event.
            try:
                self.image_window.tableView.viewport().update()
            except Exception:
                pass

            # Refresh video tick marks if a video is already active in the canvas.
            try:
                self.annotation_window._update_video_annotation_marks()
            except Exception:
                pass

    def get_project_path(self):
        return self.current_project_path