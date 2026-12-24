import ujson as json
import os
import pickle
import time

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QFileDialog, QVBoxLayout, QPushButton, QLabel,
                             QMessageBox, QGroupBox, QFormLayout, QHBoxLayout, QLineEdit,
                             QApplication)

from coralnet_toolbox.theme import mark_primary
from coralnet_toolbox.Annotations.QtPatchAnnotation import PatchAnnotation
from coralnet_toolbox.Annotations.QtPolygonAnnotation import PolygonAnnotation
from coralnet_toolbox.Annotations.QtRectangleAnnotation import RectangleAnnotation
from coralnet_toolbox.Annotations.QtMultiPolygonAnnotation import MultiPolygonAnnotation
from coralnet_toolbox.Annotations.QtMaskAnnotation import MaskAnnotation

from coralnet_toolbox.QtProgressBar import ProgressBar

from coralnet_toolbox.utilities import STATUS_SUMMARY_MS, plural, show_status


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def write_project_file(file_path, project_data, binary):
    """Write a project to a temporary file beside file_path, then swap it in.

    Writing straight over file_path would leave a truncated project behind if
    the dump failed partway (a value that will not serialize, a full disk) or
    the process died, and the last good copy would already be gone. os.replace
    is atomic within a volume, so file_path always holds either the previous
    project or the complete new one.

    Args:
        file_path (str): Destination project file.
        project_data (dict): Project contents.
        binary (bool): Pickle if True, otherwise JSON.
    """
    temp_path = f"{file_path}.tmp"
    try:
        if binary:
            with open(temp_path, 'wb') as file:
                pickle.dump(project_data, file, protocol=pickle.HIGHEST_PROTOCOL)
                file.flush()
                os.fsync(file.fileno())
        else:
            with open(temp_path, 'w', encoding='utf-8') as file:
                json.dump(project_data, file, indent=4)
                file.flush()
                os.fsync(file.fileno())
        os.replace(temp_path, file_path)
    except BaseException:
        # The previous project is untouched; only the partial copy goes
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class SaveProject(QDialog):
    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        self.label_window = main_window.label_window
        self.image_window = main_window.image_window
        self.annotation_window = main_window.annotation_window

        self.current_project_path = self.main_window.current_project_path

        self.setWindowTitle("Save Project (Ctrl + S)")
        self.resize(600, 100)

        # Setup the save file layout
        self.setup_save_layout()
        # Setup the buttons layout
        self.setup_buttons_layout()

    def setup_save_layout(self):
        """Setup the layout for saving the project."""
        group_box = QGroupBox("Save Project")
        layout = QFormLayout()

        self.file_path_edit = QLineEdit()
        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self.browse_file_path)
        self.file_path_edit.setToolTip("Path where the project will be saved.\nSupports .bin (binary) and .json (JSON) formats.\nDefault: .bin if no extension provided.")
        self.browse_button.setToolTip("Browse for a save location.")
        browse_layout = QHBoxLayout()
        browse_layout.addWidget(self.file_path_edit)
        browse_layout.addWidget(self.browse_button)
        layout.addRow("File Path:", browse_layout)

        group_box.setLayout(layout)
        main_layout = QVBoxLayout()
        main_layout.addWidget(group_box)
        self.setLayout(main_layout)

    def setup_buttons_layout(self):
        """Setup the layout for the save and cancel buttons."""
        layout = self.layout()
        button_layout = QHBoxLayout()
        self.save_button = mark_primary(QPushButton("Save"))
        self.save_button.clicked.connect(self.save_project)
        self.save_button.setToolTip("Save the project with all annotations to the specified file.\nWill overwrite existing files at this location.")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setToolTip("Close this dialog without saving.")
        button_layout.addStretch()
        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

    def browse_file_path(self):
        """Open a file dialog to select the save file path."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self,
                                                   "Save Project",
                                                   "",
                                                   "Binary Files (*.bin);;JSON Files (*.json);;All Files (*)",
                                                   options=options)
        if file_path:
            self.file_path_edit.setText(file_path)

    def save_project(self):
        """Save the project data to a JSON file."""
        file_path = self.file_path_edit.text()
        if file_path:
            self.save_project_data(file_path)
        else:  # Keep it as is
            self.file_path_edit.setText(self.current_project_path)

    def save_project_data(self, file_path):
        """Save the project data to a JSON file."""
        # Untoggle all tools to ensure all annotations are finalized
        self.main_window.untoggle_all_tools()
        
        # The steps below post their own messages without a timeout; every way
        # out of this method posts the closing one that replaces them.
        show_status(self.main_window, f"Saving {os.path.basename(file_path)}...")

        # Make cursor busy
        QApplication.setOverrideCursor(Qt.WaitCursor)
        start_time = time.perf_counter()

        try:
            project_data = {
                'images': self.get_images(),
                'labels': self.get_labels(),
                'annotations': self.get_annotations(),
                'metadata_schema': self.get_metadata_schema()
            }
            missing_count = self.add_missing_images(project_data)

            # If no extension provided, default to binary
            root, ext = os.path.splitext(file_path)
            if not ext:
                file_path = f"{file_path}.bin"
                ext = '.bin'

            # Write binary if .bin, otherwise write JSON
            write_project_file(file_path, project_data, binary=ext.lower() == '.bin')

            # Update current project path
            self.current_project_path = file_path

            elapsed = time.perf_counter() - start_time
            elapsed_msg = f"Project has been successfully saved ({elapsed:.2f}s)."
            missing_note = ""
            if missing_count:
                missing_note = f" {plural(missing_count, 'missing image')} kept as they were."
                elapsed_msg += (f"\n\n{plural(missing_count, 'image')} could not be found when the project "
                                f"was opened. They and their annotations were kept in the file unchanged.")

            show_status(self.main_window,
                        f"Saved {os.path.basename(file_path)}: "
                        f"{plural(len(project_data['images']), 'image')}, "
                        f"{plural(len(project_data['labels']), 'label')}, "
                        f"{plural(sum(len(a) for a in project_data['annotations'].values()), 'annotation')} "
                        f"({elapsed:.2f}s).{missing_note}",
                        STATUS_SUMMARY_MS)

            QMessageBox.information(self.annotation_window,
                                    "Project Saved",
                                    elapsed_msg)

        except Exception as e:
            show_status(self.main_window, f"Saving the project failed: {e}", STATUS_SUMMARY_MS)
            QMessageBox.warning(self.annotation_window,
                                "Error Saving Project",
                                f"An error occurred while saving the project: {str(e)}")

        finally:
            # Restore cursor to normal
            QApplication.restoreOverrideCursor()

        # Exit
        self.accept()

    def get_images(self):
        """Get the list of image objects, including paths, states, and work areas."""
        # Start the progress bar
        total_images = len(self.image_window.raster_manager.image_paths)
        show_status(self.main_window, f"Saving {plural(total_images, 'image')}...")
        progress_bar = ProgressBar(self.label_window, "Exporting Image Data")
        progress_bar.show()
        progress_bar.start_progress(total_images)

        try:
            export_images = []

            # Loop through all of the image paths
            for image_path in self.image_window.raster_manager.image_paths:
                raster = self.image_window.raster_manager.get_raster(image_path)
                if raster:
                    # Use the raster's to_dict method
                    image_data = raster.to_dict()
                    export_images.append(image_data)
                progress_bar.update_progress()

        except Exception as e:
            QMessageBox.warning(self.label_window,
                                "Error Exporting Images",
                                f"An error occurred while exporting images: {str(e)}")
        finally:
            # Stop the progress bar
            progress_bar.stop_progress()
            progress_bar.close()

        return export_images

    def get_labels(self):
        """Get the list of labels to export."""
        # Start the progress bar
        total_labels = len(self.label_window.labels)
        show_status(self.main_window, f"Saving {plural(total_labels, 'label')}...")
        progress_bar = ProgressBar(self.label_window, "Exporting Labels")
        progress_bar.show()
        progress_bar.start_progress(total_labels)

        try:
            export_labels = []

            # Loop through all the labels in label list
            for i, label in enumerate(self.label_window.labels):
                export_labels.append(label.to_dict())
                progress_bar.update_progress()

        except Exception as e:
            QMessageBox.warning(self.label_window,
                                "Error Exporting Labels",
                                f"An error occurred while exporting labels: {str(e)}")
        finally:
            # Stop the progress bar
            progress_bar.stop_progress()
            progress_bar.close()

        return export_labels

    def get_annotations(self):
        """Get the annotations to export."""
        # Combine vector annotations with any existing mask annotations
        all_annotations = list(self.annotation_window.annotations_dict.values())
        for image_path in self.image_window.raster_manager.image_paths:
            raster = self.image_window.raster_manager.get_raster(image_path)
            if not raster or not raster.mask_annotation:
                continue
            # A VideoRaster's mask_annotation is the shared *edit buffer*, not a
            # layer: it holds whichever frame was painted last and is keyed to the
            # video path, so saving it here would record one arbitrary frame's
            # pixels as a mask on the whole video. The real per-frame masks are
            # serialized by VideoRaster.to_dict (see get_images).
            if getattr(raster, 'raster_type', None) == 'VideoRaster':
                continue
            all_annotations.append(raster.mask_annotation)
        
        # Start progress bar with the count of all annotations
        total_annotations = len(all_annotations)
        show_status(self.main_window, f"Saving {plural(total_annotations, 'annotation')}...")
        progress_bar = ProgressBar(self.annotation_window, title="Exporting Annotations")
        progress_bar.show()
        progress_bar.start_progress(total_annotations)

        try:
            export_annotations = {}

            # Loop through all the annotations
            for annotation in all_annotations:
                image_path = annotation.image_path
                if image_path not in export_annotations:
                    export_annotations[image_path] = []

                # Convert annotation to dictionary based on its type
                if isinstance(annotation, PatchAnnotation):
                    annotation_type = 'PatchAnnotation'
                elif isinstance(annotation, PolygonAnnotation):
                    annotation_type = 'PolygonAnnotation'
                elif isinstance(annotation, RectangleAnnotation):
                    annotation_type = 'RectangleAnnotation'
                elif isinstance(annotation, MultiPolygonAnnotation):
                    annotation_type = 'MultiPolygonAnnotation'
                elif isinstance(annotation, MaskAnnotation): 
                    annotation_type = 'MaskAnnotation'
                else:
                    raise ValueError(f"Unknown annotation type: {type(annotation)}")

                annotation_dict = {
                    'type': annotation_type,
                    **annotation.to_dict()
                }

                export_annotations[image_path].append(annotation_dict)
                progress_bar.update_progress()

        except Exception as e:
            QMessageBox.warning(self.annotation_window,
                                "Error Exporting Annotations",
                                f"An error occurred while exporting annotations: {str(e)}")

        finally:
            # Stop the progress bar
            progress_bar.stop_progress()
            progress_bar.close()

        return export_annotations

    def add_missing_images(self, project_data):
        """Write back images the open could not load, with their annotations.

        OpenProject keeps their saved entries untouched; without this, saving
        a project opened with missing images would delete them from the file.
        An entry whose image (or video) has since been loaded is skipped.

        Returns:
            int: Number of missing images written back.
        """
        raster_manager = self.image_window.raster_manager
        kept_images = getattr(self.main_window, 'missing_project_images', {}) or {}
        kept_annotations = getattr(self.main_window, 'missing_project_annotations', {}) or {}

        count = 0
        for path, entry in kept_images.items():
            if raster_manager.has_image_path(path):
                continue
            project_data['images'].append(entry)
            count += 1

        for image_path, annotation_dicts in kept_annotations.items():
            base_path = image_path.rsplit('::frame_', 1)[0]
            if raster_manager.has_image_path(base_path):
                continue
            project_data['annotations'].setdefault(image_path, []).extend(annotation_dicts)

        return count

    def get_metadata_schema(self):
        """Get the project's metadata field definitions.

        The schema is stored once here rather than once per annotation; the
        annotations themselves carry only the values that differ from a field's
        default (see MetaDataSchema.set_value).
        """
        try:
            return self.main_window.metadata_window.schema.to_dict()
        except Exception as e:
            print(f"Error exporting metadata schema: {e}")
            return {}

    def get_project_path(self):
        """Get the current project path."""
        return self.current_project_path

    def showEvent(self, event):
        """Initialize the file path when dialog is shown"""
        super().showEvent(event)
        if self.current_project_path:
            self.file_path_edit.setText(self.current_project_path)

    def closeEvent(self, event):
        """Handle dialog closure"""
        if self.current_project_path:
            self.file_path_edit.setText(self.current_project_path)
        super().closeEvent(event)

    def reject(self):
        """Handle dialog rejection (Cancel or close)"""
        if self.current_project_path:
            self.file_path_edit.setText(self.current_project_path)
        super().reject()