"""Action classes for undo/redo operations used by AnnotationWindow.

This module houses lightweight Action implementations that operate on
an AnnotationWindow instance passed into action constructors. Keeping
these in a separate module avoids cluttering the large
`QtAnnotationWindow.py` file and prevents circular imports.
"""

import re
from typing import Any

import numpy as np
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtWidgets import QApplication


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class Action:
    """Base class for undo/redo actions."""

    #: Human-readable phrase for the undo/redo status message. Subclasses that
    #: carry a caller-supplied description set it in __init__; the rest inherit
    #: None and fall back to their class name, so a new Action reports something
    #: sensible without any extra wiring.
    description = None

    @property
    def label(self) -> str:
        """Phrase naming this action, e.g. "delete annotations".

        Derived from the class name when no explicit description was given —
        ``DeleteAnnotationsAction`` reads as "delete annotations" — so the status
        message stays accurate as actions are added.
        """
        text = self.description
        if text:
            # An explicit description keeps its internal capitals ("sync SAM
            # prototypes"); only the leading character is folded so it reads as a
            # sentence fragment.
            return text[:1].lower() + text[1:]

        text = type(self).__name__
        if text.endswith("Action"):
            text = text[:-len("Action")]
        # CamelCase is all word boundaries here, so the whole phrase folds.
        return re.sub(r"(?<!^)(?=[A-Z])", " ", text).lower() or "edit"

    def do(self) -> Any:
        raise NotImplementedError

    def undo(self) -> Any:
        raise NotImplementedError

    def merge_with(self, other: "Action") -> bool:
        """Attempt to merge another action into this one.

        Return True if merge succeeded (other absorbed into self) and False
        otherwise. Default implementation does not merge.
        """
        return False


class AddAnnotationAction(Action):
    """Add an annotation (undo by deleting it).

    The action holds a reference to the annotation and the annotation
    window instance. Methods operate via the public API on the
    annotation_window to avoid importing the AnnotationWindow class
    directly.
    """

    def __init__(self, annotation_window, annotation):
        self.annotation_window = annotation_window
        self.annotation = annotation

    def do(self):
        # Only add if the annotation's image is the current image
        if self.annotation_window.current_image_path == self.annotation.image_path:
            self.annotation_window.add_annotation_from_tool(self.annotation, record_action=False)

    def undo(self):
        # Only delete if the annotation's image is the current image
        if self.annotation_window.current_image_path == self.annotation.image_path:
            self.annotation_window.delete_annotation(self.annotation.id, record_action=False)


class DeleteAnnotationAction(Action):
    """Delete an annotation (undo by re-adding it)."""

    def __init__(self, annotation_window, annotation):
        self.annotation_window = annotation_window
        self.annotation = annotation

    def do(self):
        # Only delete if the annotation's image is the current image
        if self.annotation_window.current_image_path == self.annotation.image_path:
            self.annotation_window.delete_annotation(self.annotation.id, record_action=False)

    def undo(self):
        # Only add if the annotation's image is the current image
        if self.annotation_window.current_image_path == self.annotation.image_path:
            self.annotation_window.add_annotation_from_tool(self.annotation, record_action=False)


class AddAnnotationsAction(Action):
    """Add multiple annotations (undo by deleting them in bulk)."""

    def __init__(self, annotation_window, annotations):
        self.annotation_window = annotation_window
        self.annotations = annotations

    def do(self):
        # By calling this, the window will now automatically 
        # detect if they should be visible on the current scene.
        self.annotation_window.add_annotations(self.annotations, record_action=False)

    def undo(self):
        self.annotation_window.delete_annotations(self.annotations, record_action=False)


class DeleteAnnotationsAction(Action):
    """Delete multiple annotations (undo by re-adding them in bulk).

    With `rejected`, the predictions among them are remembered as wrong, and
    undoing the deletion takes that back.
    """

    def __init__(self, annotation_window, annotations, rejected=False):
        self.annotation_window = annotation_window
        self.annotations = annotations
        self.rejected = rejected

    def do(self):
        self.annotation_window.delete_annotations(self.annotations, record_action=False,
                                                  rejected=self.rejected)

    def undo(self):
        if self.rejected:
            self.annotation_window.forget_rejected(self.annotations)
        # FIX: Just call add_annotations; the updated logic in 
        # AnnotationWindow will handle the visual restoration.
        self.annotation_window.add_annotations(self.annotations, record_action=False)


class MoveAnnotationAction(Action):
    """Move an annotation (undo by moving back to old center)."""

    def __init__(self, annotation_window, annotation_id, old_center, new_center):
        self.annotation_window = annotation_window
        self.annotation_id = annotation_id
        self.old_center = old_center
        self.new_center = new_center

    def do(self):
        try:
            self.annotation_window.set_annotation_location(self.annotation_id, self.new_center)
        except Exception:
            pass

    def undo(self):
        try:
            self.annotation_window.set_annotation_location(self.annotation_id, self.old_center)
        except Exception:
            pass


class ResizeAnnotationAction(Action):
    """Resize an annotation (undo by restoring old size/scale)."""

    def __init__(self, annotation_window, annotation_id, old_size, new_size):
        self.annotation_window = annotation_window
        self.annotation_id = annotation_id
        self.old_size = old_size
        self.new_size = new_size

    def _apply_size(self, annotation, size_value):
        try:
            # Mirror the logic used elsewhere: temporarily disconnect heavy slots
            try:
                
                annotation.annotationUpdated.disconnect(
                    self.annotation_window.main_window.confidence_window.display_cropped_image
                )
                annotation.annotationUpdated.disconnect(self.annotation_window.on_annotation_updated)
            except Exception:
                pass

            annotation.update_annotation_size(size_value)
            # Refresh cropped image display if possible
            try:
                annotation.create_cropped_image(self.annotation_window.rasterio_image)
                self.annotation_window.main_window.confidence_window.display_cropped_image(annotation)
            except Exception:
                pass

            try:
                annotation.annotationUpdated.connect(
                    self.annotation_window.main_window.confidence_window.display_cropped_image
                )
                annotation.annotationUpdated.connect(self.annotation_window.on_annotation_updated)
            except Exception:
                pass
        except Exception:
            pass

    def do(self):
        annotation = self.annotation_window.annotations_dict.get(self.annotation_id)
        if annotation:
            self._apply_size(annotation, self.new_size)

    def undo(self):
        annotation = self.annotation_window.annotations_dict.get(self.annotation_id)
        if annotation:
            self._apply_size(annotation, self.old_size)

    def merge_with(self, other: "Action") -> bool:
        # Merge consecutive resize actions for the same annotation by keeping
        # the original old_size and updating new_size to the incoming action's
        # new_size.
        try:
            if not isinstance(other, ResizeAnnotationAction):
                return False
            if other.annotation_id != self.annotation_id:
                return False
            # Adopt the other's new_size as the merged new_size
            self.new_size = other.new_size
            return True
        except Exception:
            return False


class ChangeLabelAction(Action):
    """Change label on a single annotation (undo restores old label)."""

    def __init__(self, annotation_window, annotation_id, old_label, new_label):
        self.annotation_window = annotation_window
        self.annotation_id = annotation_id
        self.old_label = old_label
        self.new_label = new_label

    def do(self):
        annotation = self.annotation_window.annotations_dict.get(self.annotation_id)
        if annotation:
            try:
                annotation.update_user_confidence(self.new_label)
                raster_source = self._get_raster_source(annotation)
                if raster_source is not None:
                    annotation.create_cropped_image(raster_source)
                try:
                    self.annotation_window.main_window.confidence_window.display_cropped_image(annotation)
                except Exception:
                    pass
            except Exception:
                pass

    def undo(self):
        annotation = self.annotation_window.annotations_dict.get(self.annotation_id)
        if annotation:
            try:
                annotation.update_user_confidence(self.old_label)
                raster_source = self._get_raster_source(annotation)
                if raster_source is not None:
                    annotation.create_cropped_image(raster_source)
                try:
                    self.annotation_window.main_window.confidence_window.display_cropped_image(annotation)
                except Exception:
                    pass
            except Exception:
                pass

    def _get_raster_source(self, annotation):
        try:
            image_window = getattr(self.annotation_window.main_window, 'image_window', None)
            raster_manager = getattr(image_window, 'raster_manager', None) if image_window else None
            if raster_manager and hasattr(raster_manager, 'get_raster'):
                raster = raster_manager.get_raster(annotation.image_path)
                if raster:
                    if getattr(raster, '_rasterio_src', None) is None and hasattr(raster, 'load_rasterio'):
                        raster.load_rasterio()
                    return getattr(raster, '_rasterio_src', None)
        except Exception:
            pass
        return getattr(self.annotation_window, 'rasterio_image', None)


class ChangeLabelsAction(Action):
    """Apply label changes to multiple annotations (undo restores previous labels)."""

    def __init__(self, annotation_window, changes_list):
        # changes_list: list of (annotation_id, old_label, new_label)
        self.annotation_window = annotation_window
        self.changes_list = changes_list

    def do(self):
        for ann_id, old_label, new_label in self.changes_list:
            ann = self.annotation_window.annotations_dict.get(ann_id)
            if ann:
                try:
                    ann.update_user_confidence(new_label)
                    raster_source = self._get_raster_source(ann)
                    if raster_source is not None:
                        ann.create_cropped_image(raster_source)
                except Exception:
                    pass

    def undo(self):
        for ann_id, old_label, new_label in self.changes_list:
            ann = self.annotation_window.annotations_dict.get(ann_id)
            if ann:
                try:
                    ann.update_user_confidence(old_label)
                    raster_source = self._get_raster_source(ann)
                    if raster_source is not None:
                        ann.create_cropped_image(raster_source)
                except Exception:
                    pass

    def _get_raster_source(self, annotation):
        try:
            image_window = getattr(self.annotation_window.main_window, 'image_window', None)
            raster_manager = getattr(image_window, 'raster_manager', None) if image_window else None
            if raster_manager and hasattr(raster_manager, 'get_raster'):
                raster = raster_manager.get_raster(annotation.image_path)
                if raster:
                    if getattr(raster, '_rasterio_src', None) is None and hasattr(raster, 'load_rasterio'):
                        raster.load_rasterio()
                    return getattr(raster, '_rasterio_src', None)
        except Exception:
            pass
        return getattr(self.annotation_window, 'rasterio_image', None)


class CutAnnotationAction(Action):
    """Cut/split an annotation into new annotations (undo restores original)."""

    def __init__(self, annotation_window, original_annotation, new_annotations):
        self.annotation_window = annotation_window
        self.original_annotation = original_annotation
        self.new_annotations = new_annotations

    def do(self):
        try:
            # Delete original then add new ones (suppress recording)
            self.annotation_window.delete_annotation(self.original_annotation.id, record_action=False)
            self.annotation_window.add_annotations(self.new_annotations, record_action=False)
        except Exception:
            pass

    def undo(self):
        try:
            # Remove new ones then re-add original
            for ann in self.new_annotations:
                self.annotation_window.delete_annotation(ann.id, record_action=False)
            self.annotation_window.add_annotation(self.original_annotation, record_action=False)
        except Exception:
            pass


class MergeAnnotationsAction(Action):
    """Replace annotations with what merging them produced (undo restores originals).

    Both sides are lists and are swapped in bulk, so one combine that merged
    thousands of clusters is still a single delete and a single add.
    """

    def __init__(self, annotation_window, original_annotations, merged_annotations):
        self.annotation_window = annotation_window
        self.original_annotations = list(original_annotations)
        self.merged_annotations = list(merged_annotations)

    def do(self):
        self._swap(remove=self.original_annotations, add=self.merged_annotations)

    def undo(self):
        self._swap(remove=self.merged_annotations, add=self.original_annotations)

    def _swap(self, remove, add):
        try:
            # Bulk delete leaves the selection alone, so a removed annotation
            # would otherwise linger in selected_annotations.
            self.annotation_window.unselect_annotations()
            self.annotation_window.delete_annotations(remove, record_action=False)
            self.annotation_window.add_annotations(add, record_action=False)
        except Exception:
            pass


class SplitAnnotationAction(Action):
    """Split a multi-part annotation into multiple annotations (undo restores original)."""

    def __init__(self, annotation_window, original_annotation, split_annotations):
        self.annotation_window = annotation_window
        self.original_annotation = original_annotation
        self.split_annotations = split_annotations

    def do(self):
        try:
            self.annotation_window.delete_annotation(self.original_annotation.id, record_action=False)
            self.annotation_window.add_annotations(self.split_annotations, record_action=False)
        except Exception:
            pass

    def undo(self):
        try:
            for ann in self.split_annotations:
                self.annotation_window.delete_annotation(ann.id, record_action=False)
            self.annotation_window.add_annotation(self.original_annotation, record_action=False)
        except Exception:
            pass


class MoveImageAnnotationsAction(Action):
    """Move a set of annotations for an image (undo restores original centers).

    Provide movements as a list of (annotation_id, old_center, new_center).
    """

    def __init__(self, annotation_window, movements):
        self.annotation_window = annotation_window
        # movements: list of (annotation_id, old_center, new_center)
        self.movements = movements

    def do(self):
        for ann_id, old_c, new_c in self.movements:
            try:
                self.annotation_window.set_annotation_location(ann_id, new_c)
            except Exception:
                pass

    def undo(self):
        for ann_id, old_c, new_c in self.movements:
            try:
                self.annotation_window.set_annotation_location(ann_id, old_c)
            except Exception:
                pass


class AnnotationGeometryEditAction(Action):
    """Generic geometry edit (store old/new geometry and apply)."""
    def __init__(self, annotation_window, annotation_id, old_geom, new_geom):
        self.annotation_window = annotation_window
        self.annotation_id = annotation_id
        # Store geometries in a lightweight serialized form to avoid holding
        # QObject/QPointF-heavy structures on the stack.
        self.old_geom = self._serialize_geom(old_geom)
        self.new_geom = self._serialize_geom(new_geom)

    def _serialize_geom(self, geom):
        """Serialize geometry into lightweight tuples.

        Returns ('poly', outer_pts, holes) or ('rect', tl, br).
        outer_pts: list of (x,y), holes: list of lists of (x,y)
        """
        try:
            # If already serialized, return as-is
            if isinstance(geom, tuple) and geom and geom[0] in ('poly', 'rect'):
                return geom
        except Exception:
            pass

        # Polygon-like (pts, holes) or pts list
        try:
            if isinstance(geom, tuple) and len(geom) == 2:
                pts, holes = geom
                outer = []
                if pts:
                    for p in pts:
                        try:
                            outer.append((float(p.x()), float(p.y())))
                        except Exception:
                            outer.append((float(p[0]), float(p[1])))
                hs = []
                if holes:
                    for hole in holes:
                        hl = []
                        for p in hole:
                            try:
                                hl.append((float(p.x()), float(p.y())))
                            except Exception:
                                hl.append((float(p[0]), float(p[1])))
                        hs.append(hl)
                return ('poly', outer, hs)
        except Exception:
            pass

        try:
            if isinstance(geom, list):
                outer = []
                for p in geom:
                    try:
                        outer.append((float(p.x()), float(p.y())))
                    except Exception:
                        outer.append((float(p[0]), float(p[1])))
                return ('poly', outer, [])
        except Exception:
            pass

        # Rectangle-like
        try:
            if isinstance(geom, tuple) and len(geom) == 2:
                a, b = geom
                try:
                    return ('rect', (float(a.x()), float(a.y())), (float(b.x()), float(b.y())))
                except Exception:
                    return ('rect', (float(a[0]), float(a[1])), (float(b[0]), float(b[1])))
        except Exception:
            pass

        return ('poly', [], [])

    def _apply_geom(self, geom_serialized):
        ann = self.annotation_window.annotations_dict.get(self.annotation_id)
        if not ann:
            return
        try:
            kind = geom_serialized[0]
            if kind == 'poly' and hasattr(ann, 'points'):
                outer = geom_serialized[1] if len(geom_serialized) > 1 else []
                holes = geom_serialized[2] if len(geom_serialized) > 2 else []

                ann.points = [QPointF(x, y) for x, y in outer]
                if hasattr(ann, 'holes'):
                    ann.holes = [[QPointF(x, y) for x, y in hole] for hole in holes]
                try:
                    ann.set_centroid()
                    ann.set_cropped_bbox()
                except Exception:
                    pass
                ann.update_graphics_item()
                ann.annotationUpdated.emit(ann)
                try:
                    ann.create_cropped_image(self.annotation_window.rasterio_image)
                    self.annotation_window.main_window.confidence_window.display_cropped_image(ann)
                except Exception:
                    pass
                
                # Emit signals to notify viewers of geometry change
                self.annotation_window.annotationGeometryEdited.emit(
                    self.annotation_id,
                    {'old_geom': self.old_geom, 'new_geom': self.new_geom}
                )
                self.annotation_window.annotationModified.emit(self.annotation_id)
                return

            if kind == 'rect' and not hasattr(ann, 'points'):
                tl = geom_serialized[1]
                br = geom_serialized[2]
                ann.top_left = QPointF(tl[0], tl[1])
                ann.bottom_right = QPointF(br[0], br[1])
                try:
                    ann.set_centroid()
                    ann.set_cropped_bbox()
                except Exception:
                    pass
                ann.update_graphics_item()
                ann.annotationUpdated.emit(ann)
                try:
                    ann.create_cropped_image(self.annotation_window.rasterio_image)
                    self.annotation_window.main_window.confidence_window.display_cropped_image(ann)
                except Exception:
                    pass
                
                # Emit signals to notify viewers of geometry change
                self.annotation_window.annotationGeometryEdited.emit(
                    self.annotation_id,
                    {'old_geom': self.old_geom, 'new_geom': self.new_geom}
                )
                self.annotation_window.annotationModified.emit(self.annotation_id)
                return

            # Fallback: try update_polygon with original form
            try:
                ann.update_polygon(geom_serialized)
                # Even for fallback, notify viewers
                self.annotation_window.annotationGeometryEdited.emit(
                    self.annotation_id,
                    {'old_geom': self.old_geom, 'new_geom': self.new_geom}
                )
                self.annotation_window.annotationModified.emit(self.annotation_id)
            except Exception:
                pass
        except Exception:
            pass

    def do(self):
        self._apply_geom(self.new_geom)

    def undo(self):
        self._apply_geom(self.old_geom)

    def merge_with(self, other: "Action") -> bool:
        # Merge geometry edits on the same annotation by keeping the original
        # old_geom and updating new_geom to the incoming action's new_geom.
        try:
            if not isinstance(other, AnnotationGeometryEditAction):
                return False
            if other.annotation_id != self.annotation_id:
                return False
            self.new_geom = other.new_geom
            return True
        except Exception:
            return False


class SubtractAnnotationsAction(Action):
    """Subtract (cookie-cutter) operation: replace originals with result annotations."""

    def __init__(self, annotation_window, original_annotations, result_annotations):
        self.annotation_window = annotation_window
        self.original_annotations = original_annotations
        self.result_annotations = result_annotations

    def do(self):
        try:
            # Add results then delete originals
            for ann in self.result_annotations:
                self.annotation_window.add_annotation(ann, record_action=False)
            for ann in self.original_annotations:
                self.annotation_window.delete_annotation(ann.id, record_action=False)
        except Exception:
            pass

    def undo(self):
        try:
            # Remove results then re-add originals
            for ann in self.result_annotations:
                self.annotation_window.delete_annotation(ann.id, record_action=False)
            for ann in self.original_annotations:
                self.annotation_window.add_annotation(ann, record_action=False)
        except Exception:
            pass


class CompoundAction(Action):
    """Group multiple actions so they undo/redo as one logical edit."""

    def __init__(self, actions=None, description: str = "Compound action"):
        self.description = description
        self.actions = [action for action in (actions or []) if action is not None]

    def add_action(self, action: Action):
        if action is not None:
            self.actions.append(action)

    def is_empty(self):
        return len(self.actions) == 0

    def do(self):
        for action in self.actions:
            action.do()

    def undo(self):
        for action in reversed(self.actions):
            action.undo()


class SharedGroupEditAction(Action):
    """Undoable relocate/resize of shared-group sibling patches.

    Siblings live on other images, so geometry is applied directly rather than
    through set_annotation_location (which would crop against the active raster).
    Cropped images are invalidated and rebuilt lazily. `changes` is a list of
    dicts: {'annotation', 'old_center', 'new_center', 'old_size', 'new_size'}.
    """

    def __init__(self, changes, description: str = "Sync shared group"):
        self.description = description
        self.changes = [c for c in (changes or []) if c and c.get('annotation') is not None]

    def is_empty(self):
        return len(self.changes) == 0

    def _apply(self, annotation, center, size):
        try:
            annotation.annotation_size = size
            annotation.set_precision(center)
            annotation.set_cropped_bbox()
            annotation.cropped_image = None
            annotation._cached_cropped_image_graphic = None
            try:
                annotation.update_graphics_item()   # no-op when off the active scene
            except Exception:
                pass
            try:
                annotation.annotationUpdated.emit(annotation)
            except Exception:
                pass
        except Exception:
            pass

    def do(self):
        for c in self.changes:
            self._apply(c['annotation'], c['new_center'], c['new_size'])

    def undo(self):
        for c in self.changes:
            self._apply(c['annotation'], c['old_center'], c['old_size'])


class MaskEditAction(Action):
    """Undoable raw pixel edit for a single mask annotation."""

    def __init__(self, mask_annotation, description: str = "Mask edit"):
        self.mask_annotation = mask_annotation
        self.description = description
        self._flat_index_chunks = []
        self._before_value_chunks = []
        self._after_value_chunks = []
        self._update_rect = None

    @staticmethod
    def _merge_rects(existing_rect, incoming_rect):
        if existing_rect is None:
            return incoming_rect
        if incoming_rect is None:
            return existing_rect

        x1 = min(existing_rect[0], incoming_rect[0])
        y1 = min(existing_rect[1], incoming_rect[1])
        x2 = max(existing_rect[2], incoming_rect[2])
        y2 = max(existing_rect[3], incoming_rect[3])
        return (x1, y1, x2, y2)

    def add_change(self, flat_indices, before_values, after_values, update_rect=None):
        if flat_indices is None:
            return

        flat_indices = np.asarray(flat_indices, dtype=np.int64).ravel()
        if flat_indices.size == 0:
            return

        before_values = np.asarray(before_values).reshape(-1).copy()
        after_values = np.asarray(after_values).reshape(-1).copy()

        if before_values.size != flat_indices.size or after_values.size != flat_indices.size:
            raise ValueError("Mask edit changes must have matching index and value counts.")

        changed_mask = before_values != after_values
        if not np.any(changed_mask):
            return

        flat_indices = flat_indices[changed_mask]
        before_values = before_values[changed_mask]
        after_values = after_values[changed_mask]

        self._flat_index_chunks.append(flat_indices)
        self._before_value_chunks.append(before_values)
        self._after_value_chunks.append(after_values)
        self._update_rect = self._merge_rects(self._update_rect, update_rect)

    @classmethod
    def from_snapshot(cls, mask_annotation, before_snapshot, description: str = "Mask edit"):
        """Build a MaskEditAction by diffing *before_snapshot* against the
        annotation's current mask_data.  Returns the action (possibly empty)."""
        action = cls(mask_annotation, description=description)
        before_flat = before_snapshot.ravel()
        after_flat  = mask_annotation.mask_data.ravel()
        changed = np.flatnonzero(before_flat != after_flat)
        if changed.size:
            action.add_change(changed, before_flat[changed], after_flat[changed])
        return action

    def is_empty(self):
        return len(self._flat_index_chunks) == 0

    def _apply(self, value_chunks):
        if self.mask_annotation is None or self.is_empty():
            return

        flat_indices = np.concatenate(self._flat_index_chunks)
        values = np.concatenate(value_chunks)
        self.mask_annotation.apply_flat_values_at_indices(
            flat_indices,
            values,
            silent=False,
            update_rect=self._update_rect,
        )

    def do(self):
        self._apply(self._after_value_chunks)

    def undo(self):
        self._apply(self._before_value_chunks)


class ToolAction(Action):
    """Base for a step a tool took that is not yet an annotation.

    Prompts, a preview, a work area: things that exist only inside a tool's
    current session and change nothing in the data model. They belong on the
    tool's own stack rather than the annotation window's, because an edit that
    never reached the model must not sit between two that did.
    """

    #: A terminal action cannot be redone. Undoing it tears the tool's session
    #: down, so every step recorded under it describes something that is gone.
    terminal = False


class WorkAreaAction(ToolAction):
    """A tool's work area being opened. Undo closes it; there is no redo.

    One way on purpose: reopening would have to re-read the pixels and re-encode
    them, and the model's features are the one thing on this stack that cannot
    be rebuilt from what the action holds.
    """

    terminal = True

    def __init__(self, tool, description: str = "opening the work area"):
        self.tool = tool
        self.description = description

    def do(self):
        # Recorded after the fact: the work area is already open when this is
        # pushed, and `terminal` means it is never replayed.
        pass

    def undo(self):
        self.tool.cancel_working_area()


class PromptStateAction(ToolAction):
    """A change to the prompts a tool holds, as a before and after snapshot.

    Snapshots rather than one action per kind of prompt, because a tool's
    prompts are several lists that are mutated in place -- points, a box -- and
    one of them changing is not independent of the rest. The tool is handed a
    snapshot and rebuilds its graphics and its preview from it; the preview
    itself is never stored, since it is a prediction from the prompts and
    keeping one mask per undo step would hold a GPU allocation per step.
    """

    def __init__(self, tool, before, after, description: str = "adding a prompt"):
        self.tool = tool
        self.before = before
        self.after = after
        self.description = description

    def do(self):
        self.tool.restore_prompt_state(self.after)

    def undo(self):
        self.tool.restore_prompt_state(self.before)


class ToolActionStack:
    """A tool's own undo/redo stack, kept apart from the annotation window's.

    The interface to the main stack is one way: nothing recorded here is ever
    pushed onto it, and the hotkey tries this stack first, so unfinished work
    unwinds before the edits that came before it. A tool clears this the moment
    its work becomes an annotation, which is where the main stack picks the
    story up.
    """

    def __init__(self):
        self.undo_stack = []
        self.redo_stack = []

    def push(self, action: Action):
        self.undo_stack.append(action)
        self.redo_stack.clear()

    def clear(self):
        self.undo_stack.clear()
        self.redo_stack.clear()

    def can_undo(self):
        return bool(self.undo_stack)

    def can_redo(self):
        return bool(self.redo_stack)

    def undo(self):
        """Reverse the tool's most recent step. Returns it, or None."""
        if not self.undo_stack:
            return None
        action = self.undo_stack.pop()
        action.undo()
        if getattr(action, 'terminal', False):
            # The session it belonged to is gone, so nothing beneath it on
            # either stack still describes anything that exists.
            self.clear()
        else:
            self.redo_stack.append(action)
        return action

    def redo(self):
        """Re-apply the tool's most recently undone step. Returns it, or None."""
        if not self.redo_stack:
            return None
        action = self.redo_stack.pop()
        action.do()
        self.undo_stack.append(action)
        return action


class ActionStack:
    """Simple undo/redo stack for Action objects."""

    def __init__(self):
        self.undo_stack = []
        self.redo_stack = []

    def push(self, action: Action):
        # Show busy cursor while manipulating stacks to keep UI responsive
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)

            # Try to merge with the last undo action if possible
            if self.undo_stack:
                last = None
                try:
                    last = self.undo_stack[-1]
                except Exception:
                    last = None

                try:
                    if last and last.merge_with(action):
                        # Merged into last action; clear redo and do not push
                        self.redo_stack.clear()
                        return
                except Exception:
                    # If merge check fails, fall back to normal push
                    pass

            self.undo_stack.append(action)
            self.redo_stack.clear()
        finally:
            try:
                QApplication.restoreOverrideCursor()
            except Exception:
                pass

    def undo(self):
        """Reverse the most recent action. Returns it, or None if there was none.

        The return value is what lets a caller report *what* was undone rather
        than just that something was.
        """
        # Use a busy cursor while performing undo to indicate work
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            if self.undo_stack:
                action = self.undo_stack.pop()
                action.undo()
                self.redo_stack.append(action)
                return action
            return None
        finally:
            try:
                QApplication.restoreOverrideCursor()
            except Exception:
                pass

    def redo(self):
        """Re-apply the most recently undone action. Returns it, or None."""
        # Use a busy cursor while performing redo to indicate work
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            if self.redo_stack:
                action = self.redo_stack.pop()
                action.do()
                self.undo_stack.append(action)
                return action
            return None
        finally:
            try:
                QApplication.restoreOverrideCursor()
            except Exception:
                pass


__all__ = [
    "Action",
    "AddAnnotationAction",
    "DeleteAnnotationAction",
    "ActionStack",
    "CompoundAction",
    "AddAnnotationsAction",
    "DeleteAnnotationsAction",
    "MoveAnnotationAction",
    "ResizeAnnotationAction",
    "ChangeLabelAction",
    "ChangeLabelsAction",
    "CutAnnotationAction",
    "MergeAnnotationsAction",
    "SplitAnnotationAction",
    "MoveImageAnnotationsAction",
    "SubtractAnnotationsAction",
    "AnnotationGeometryEditAction",
    "MaskEditAction",
    "ToolAction",
    "ToolActionStack",
    "WorkAreaAction",
    "PromptStateAction",
]

