import os
from collections import Counter

from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFormLayout, QGroupBox, QLabel, QMessageBox,
    QPushButton, QVBoxLayout, QWidget,
)

from coralnet_toolbox.Annotations import (
    MultiPolygonAnnotation, PolygonAnnotation, RectangleAnnotation,
)
from coralnet_toolbox.Morphological import fitting_ops
from coralnet_toolbox.Morphological.QtOverlapOperations import LabelChecklist

from coralnet_toolbox.QtProgressBar import ProgressBar


# ----------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------

REFIT = 'refit'
TO_POLYGONS = 'to_polygons'

# (key, combo text, description)
SAM_OPERATIONS = [
    (
        REFIT,
        "Refit rectangles",
        "Shrink or grow each rectangle to the object SAM finds inside it.",
    ),
    (
        TO_POLYGONS,
        "Rectangles to polygons",
        "Replace each rectangle with a polygon around the object SAM finds inside it. "
        "New polygons are unverified.",
    ),
]

# (combo text, test on annotation.verified)
VERIFIED_FILTERS = [
    ("All", lambda verified: True),
    ("Verified only", lambda verified: verified),
    ("Unverified only", lambda verified: not verified),
]

# What to do with a fit that disagrees with its rectangle (fitting_ops.REVIEW):
# (key, combo text, summary text)
KEEP_BOTH = 'keep_both'
KEEP_ORIGINAL = 'keep_original'
KEEP_NEW = 'keep_new'
REMOVE_BOTH = 'remove_both'
DISAGREEMENTS = [
    (KEEP_BOTH, "Keep both for review", "added beside the original for review"),
    (KEEP_ORIGINAL, "Keep the original", "disagreed and were left alone"),
    (KEEP_NEW, "Keep the new one", "disagreed and were replaced by the fit, unverified"),
    (REMOVE_BOTH, "Remove both", "disagreed and were removed"),
]

# Plain-language names for fitting_ops' actions, in the summary
ACTION_TEXT = {
    fitting_ops.UPDATED: "changed",
    fitting_ops.UNCHANGED: "already fit",
    fitting_ops.IGNORED: "left alone",
}


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class FittingOperationsTab(QWidget):
    """Fit annotations to the objects inside them, across the images highlighted
    in the ImageWindow.

    The SAM group refits rectangles, or replaces them with polygons, using the
    model loaded in the SAM Deploy Predictor dialog; it is disabled while none
    is loaded. Polygons to rectangles needs no model. Each run is one undo step.

    A refit SAM is unsure of (it spills outside the original box) is added
    beside the original, unverified, instead of replacing it; the two are
    linked through ``data['sam_refine']`` and skipped by later runs until one
    of them is deleted.
    """

    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.annotation_window = dialog.annotation_window
        self.main_window = dialog.main_window
        self.image_window = dialog.image_window

        self.settings = fitting_ops.FitSettings()

        self.layout = QVBoxLayout(self)

        self.setup_filter_layout()
        self.setup_sam_layout()
        self.setup_bounds_layout()
        self.layout.addStretch()

        # Nothing for the dialog's bottom row: each group has its own button.
        self.action_widget = QWidget()

        self.on_operation_changed()
        self.refresh_model_state()

    # ------------------------------------------------------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------------------------------------------------------

    def setup_filter_layout(self):
        """Which annotations every operation on this tab applies to."""
        self.label_list = LabelChecklist("Annotations to change", lambda: None)
        self.label_list.setToolTip("Only annotations with these labels are changed.")

        form = QFormLayout()
        self.verified_combo = QComboBox()
        for text, _test in VERIFIED_FILTERS:
            self.verified_combo.addItem(text)
        self.verified_combo.setToolTip("Only annotations with this verified status are changed.")
        form.addRow("Verified:", self.verified_combo)
        self.label_list.layout().addLayout(form)

        self.layout.addWidget(self.label_list)

    def setup_sam_layout(self):
        """Refit rectangles, or turn them into polygons, with the loaded SAM model."""
        self.sam_group = QGroupBox("SAM")
        layout = QVBoxLayout(self.sam_group)

        self.model_label = QLabel()
        self.model_label.setWordWrap(True)
        layout.addWidget(self.model_label)

        self.operation_combo = QComboBox()
        for key, text, _description in SAM_OPERATIONS:
            self.operation_combo.addItem(text, key)
        self.operation_combo.currentIndexChanged.connect(self.on_operation_changed)
        layout.addWidget(self.operation_combo)

        self.description_label = QLabel()
        self.description_label.setWordWrap(True)
        layout.addWidget(self.description_label)

        form = QFormLayout()
        self.disagree_combo = QComboBox()
        for key, text, _summary in DISAGREEMENTS:
            self.disagree_combo.addItem(text, key)
        self.disagree_combo.setToolTip(
            "A fit disagrees when it spills outside its rectangle, or changes it a lot.\n"
            "Keep both: add the fit beside the rectangle, unverified, to check later.\n"
            "Keep the original: leave the rectangle alone and drop the fit.\n"
            "Keep the new one: replace the rectangle with the fit, unverified.\n"
            "Remove both: delete the rectangle and drop the fit.")
        form.addRow("When they disagree:", self.disagree_combo)
        layout.addLayout(form)

        self.sam_button = QPushButton("Fit With SAM")
        self.sam_button.setToolTip("Run SAM on the matching rectangles of the highlighted images. "
                                   "Undo with Ctrl+Z.")
        self.sam_button.clicked.connect(self.run_sam)
        layout.addWidget(self.sam_button)

        self.layout.addWidget(self.sam_group)

    def setup_bounds_layout(self):
        """Polygons to their bounding rectangles; no model needed."""
        group_box = QGroupBox("Polygons to Rectangles")
        layout = QVBoxLayout(group_box)

        label = QLabel("Replace each polygon with the rectangle that bounds it.")
        label.setWordWrap(True)
        layout.addWidget(label)

        self.bounds_button = QPushButton("Convert")
        self.bounds_button.setToolTip("Convert the matching polygons of the highlighted images. "
                                      "Undo with Ctrl+Z.")
        self.bounds_button.clicked.connect(self.run_bounds)
        layout.addWidget(self.bounds_button)

        self.layout.addWidget(group_box)

    # ------------------------------------------------------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------------------------------------------------------

    def refresh_labels(self):
        """Repopulate the label list from the project, keeping checks."""
        self.label_list.populate(list(self.main_window.label_window.labels))

    def sam_dialog(self):
        return getattr(self.main_window, 'sam_deploy_predictor_dialog', None)

    def sam_model(self):
        """The loaded SAM predictor, or None."""
        dialog = self.sam_dialog()
        return getattr(dialog, 'loaded_model', None) if dialog is not None else None

    def refresh_model_state(self):
        """Enable the SAM group only while a SAM model is loaded."""
        loaded = self.sam_model() is not None
        if loaded:
            name = os.path.basename(self.sam_dialog().model_path or "")
            self.model_label.setText(f"Model: {name}")
        else:
            self.model_label.setText("Load a model in the SAM Deploy Predictor to use these.")
        for widget in (self.operation_combo, self.description_label, self.disagree_combo, self.sam_button):
            widget.setEnabled(loaded)

    def current_operation(self):
        return SAM_OPERATIONS[max(self.operation_combo.currentIndex(), 0)]

    def on_operation_changed(self):
        self.description_label.setText(self.current_operation()[2])

    def set_controls_enabled(self, enabled):
        self.bounds_button.setEnabled(enabled)
        if enabled:
            self.refresh_model_state()
        else:
            self.sam_button.setEnabled(False)

    # ------------------------------------------------------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------------------------------------------------------

    def highlighted_paths(self):
        """Highlighted image paths, or None after telling the user to highlight some."""
        image_paths = self.image_window.table_model.get_highlighted_paths()
        if not image_paths:
            QMessageBox.warning(self, "No Selection", "Please highlight at least one image row.")
            return None
        return image_paths

    def candidates(self, image_paths, types, skip_pairs=False):
        """``[(image_path, [annotations])]`` of the given types that pass the filters."""
        label_ids = self.label_list.checked_ids()
        verified_test = VERIFIED_FILTERS[self.verified_combo.currentIndex()][1]

        jobs = []
        for image_path in image_paths:
            # Video frames are not files SAM can read
            if '::' in image_path:
                continue
            annotations = self.annotation_window.get_image_annotations(image_path)
            pending = set()
            if skip_pairs:
                pending = fitting_ops.pending_pair_ids((a.id, a.data) for a in annotations)
            chosen = [a for a in annotations
                      if type(a) in types
                      and a.label.id in label_ids
                      and verified_test(a.verified)
                      and a.id not in pending]
            if chosen:
                jobs.append((image_path, chosen))
        return jobs

    def confirm(self, title, text):
        reply = QMessageBox.question(self, title, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return reply == QMessageBox.Yes

    # ------------------------------------------------------------------------------------------------------------------
    # Building annotations
    # ------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _style(template):
        return {
            "label": template.label,
            "image_path": template.image_path,
            "transparency": template.transparency,
            "show_confidence": template.show_confidence,
        }

    @staticmethod
    def _as_prediction(annotation, template, score):
        """Mark a SAM-made annotation unverified; confidence is the original's, else SAM's score."""
        annotation.verified = False
        annotation.user_confidence = {}
        annotation.machine_confidence = dict(template.machine_confidence) or {template.label: round(score, 4)}

    def _link(self, annotation, template, fit):
        """Tie a review annotation to its original; see fitting_ops.pending_pair_ids."""
        annotation.data = dict(annotation.data)
        annotation.data['sam_refine'] = {
            'original_id': template.id,
            'model': os.path.basename(self.sam_dialog().model_path or ""),
            'change_pct': round(fit.change, 2),
            'growth_pct': round(fit.growth, 2),
        }

    def rectangle_from_box(self, box, template):
        x0, y0, x1, y1 = box
        return RectangleAnnotation(QPointF(x0, y0), QPointF(x1, y1), **self._style(template))

    def polygon_from_fit(self, polygon, template):
        exterior, holes = polygon
        return PolygonAnnotation(
            points=[QPointF(x, y) for x, y in exterior],
            holes=[[QPointF(x, y) for x, y in hole] for hole in holes],
            simplify=False,
            **self._style(template),
        )

    def changes_for_fit(self, annotation, fit, operation, disagree=KEEP_BOTH):
        """``(removed, added)`` for one rectangle's fit."""
        copy_state = self.annotation_window._copy_annotation_state

        if fit.action == fitting_ops.REVIEW and disagree in (KEEP_ORIGINAL, REMOVE_BOTH):
            return ([annotation] if disagree == REMOVE_BOTH else []), []

        def build():
            if operation == REFIT:
                new = self.rectangle_from_box(fit.box, annotation)
            else:
                new = self.polygon_from_fit(fit.polygon, annotation)
            copy_state(annotation, new)
            return new

        if fit.action == fitting_ops.REVIEW:
            # Disagreeing fits are always unverified, whichever one is kept
            new = build()
            self._as_prediction(new, annotation, fit.score)
            if disagree == KEEP_NEW:
                return [annotation], [new]
            self._link(new, annotation, fit)
            return [], [new]

        if operation == REFIT:
            if fit.action == fitting_ops.UPDATED:
                return [annotation], [build()]
            return [], []

        if fit.action in (fitting_ops.UPDATED, fitting_ops.UNCHANGED):
            new = build()
            self._as_prediction(new, annotation, fit.score)
            return [annotation], [new]
        return [], []

    # ------------------------------------------------------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------------------------------------------------------

    def run_sam(self):
        """Fit the matching rectangles with SAM on every highlighted image, as one undo step."""
        self.refresh_model_state()
        dialog = self.sam_dialog()
        if self.sam_model() is None:
            return
        image_paths = self.highlighted_paths()
        if image_paths is None:
            return

        operation, text, _description = self.current_operation()
        jobs = self.candidates(image_paths, (RectangleAnnotation,), skip_pairs=True)
        jobs = [(path, rects) for path, rects in jobs if os.path.exists(path)]
        total = sum(len(rects) for _path, rects in jobs)
        if not total:
            QMessageBox.information(self, "Nothing To Do",
                                    "None of the highlighted images have rectangles matching the filters.")
            return
        disagree_index = max(self.disagree_combo.currentIndex(), 0)
        disagree, _disagree_text, disagree_summary = DISAGREEMENTS[disagree_index]
        warning = ""
        if disagree == REMOVE_BOTH:
            warning = "Rectangles whose fit disagrees with them will be deleted.\n\n"
        if not self.confirm(text, f"{text}: {total} rectangle(s) on {len(jobs)} image(s) with SAM?\n\n"
                                  f"{warning}This can be undone with Ctrl+Z."):
            return

        settings = self.settings
        counts = Counter()
        removed, added = [], []
        canceled = False

        self.set_controls_enabled(False)
        progress_bar = ProgressBar(self, title=text)
        progress_bar.show()
        progress_bar.start_progress(len(jobs))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        session = dialog.begin_batch()
        # The next image is read on a thread while SAM fits the current one
        sources = fitting_ops.read_ahead([path for path, _rects in jobs], settings.max_full_pixels)
        try:
            model = dialog.loaded_model
            imgsz = dialog._snapped_imgsz()
            for (image_path, rects), (_path, loading) in zip(jobs, sources):
                if progress_bar.wasCanceled():
                    canceled = True
                    break
                try:
                    source = loading.result()
                    boxes = [[r.top_left.x(), r.top_left.y(), r.bottom_right.x(), r.bottom_right.y()]
                             for r in rects]
                    fits = fitting_ops.fit_boxes(model, source, boxes, imgsz, settings,
                                                 polygons=operation == TO_POLYGONS)
                except Exception as e:
                    print(f"Fitting failed on {image_path}: {e}")
                    counts['failed: image or SAM error'] += len(rects)
                    progress_bar.update_progress()
                    continue

                for rect, fit in zip(rects, fits):
                    counts[fit.action] += 1
                    gone, new = self.changes_for_fit(rect, fit, operation, disagree)
                    removed.extend(gone)
                    added.extend(new)
                progress_bar.update_progress()
        finally:
            sources.close()
            dialog.end_batch(session)
            QApplication.restoreOverrideCursor()
            progress_bar.stop_progress()
            progress_bar.close()
            self.set_controls_enabled(True)

        if canceled:
            # Nothing is applied from a canceled run: half the images done is
            # harder to reason about than none.
            self.main_window.status_bar.showMessage(f"{text} canceled; nothing changed.", 5000)
            return

        if removed or added:
            self.annotation_window.replace_annotations(removed, added)
        self.show_summary(text, counts, len(removed), len(added), disagree_summary)

    def run_bounds(self):
        """Replace the matching polygons with their bounding rectangles, as one undo step."""
        image_paths = self.highlighted_paths()
        if image_paths is None:
            return
        jobs = self.candidates(image_paths, (PolygonAnnotation, MultiPolygonAnnotation))
        total = sum(len(polygons) for _path, polygons in jobs)
        if not total:
            QMessageBox.information(self, "Nothing To Do",
                                    "None of the highlighted images have polygons matching the filters.")
            return
        if not self.confirm("Polygons to Rectangles",
                            f"Replace {total} polygon(s) on {len(jobs)} image(s) with rectangles?\n\n"
                            "Polygon shapes are lost, but this can be undone with Ctrl+Z."):
            return

        removed, added = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for _image_path, polygons in jobs:
                for polygon in polygons:
                    try:
                        top_left = polygon.get_bounding_box_top_left()
                        bottom_right = polygon.get_bounding_box_bottom_right()
                    except Exception:
                        continue
                    if bottom_right.x() - top_left.x() < 1 or bottom_right.y() - top_left.y() < 1:
                        continue
                    rect = RectangleAnnotation(QPointF(top_left), QPointF(bottom_right), **self._style(polygon))
                    self.annotation_window._copy_annotation_state(polygon, rect)
                    removed.append(polygon)
                    added.append(rect)
            if removed:
                self.annotation_window.replace_annotations(removed, added)
        finally:
            QApplication.restoreOverrideCursor()

        self.main_window.status_bar.showMessage(
            f"Converted {len(added)} polygon(s) to rectangles on {len(jobs)} image(s).", 5000)

    def show_summary(self, title, counts, removed, added, review_text=DISAGREEMENTS[0][2]):
        """One short message with what happened to every rectangle."""
        names = dict(ACTION_TEXT)
        names[fitting_ops.REVIEW] = review_text
        lines = []
        for action, count in sorted(counts.items(), key=lambda item: -item[1]):
            lines.append(f"{count} {names.get(action, action)}")
        text = "\n".join(lines) or "Nothing changed."
        self.main_window.status_bar.showMessage(
            f"{title}: removed {removed}, added {added} annotation(s).", 5000)
        QMessageBox.information(self, title, text)
