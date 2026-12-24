import textwrap

from PyQt5.QtCore import Qt, QObject, QEvent
from PyQt5.QtWidgets import (QApplication, QLineEdit, QAbstractSpinBox, QDialog,
                             QPlainTextEdit, QTextEdit, QComboBox, QToolTip, QWidget)


# ----------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------


# Longest tooltip line, in characters. Qt wraps rich text by itself, plain text never.
TOOLTIP_WIDTH = 80

# How much of the screen's height a dialog may grow to; the rest is its title bar
DIALOG_SCREEN_FRACTION = 0.9


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def wrap_tooltip(text: str) -> str:
    """Break the lines of a plain text tooltip that are too long to read comfortably."""
    if Qt.mightBeRichText(text):
        return text
    lines = []
    for line in text.split("\n"):
        if len(line) > TOOLTIP_WIDTH:
            line = textwrap.fill(line, TOOLTIP_WIDTH, break_long_words=False, break_on_hyphens=False)
        lines.append(line)
    return "\n".join(lines)


def fit_dialog(dialog: QDialog) -> None:
    """Grow a dialog that is about to open too short for what is in it.

    Word-wrapped labels do not report the height they need at the dialog's width,
    so a dialog given a fixed starting size cuts them off and squashes the rows
    under them. Only ever grows, and only the first time, so a size the user has
    chosen since is kept.
    """
    if dialog.property("fitted") or dialog.isMaximized():
        return
    dialog.setProperty("fitted", True)

    # Many of our dialogs store their layout as self.layout, hiding the method
    layout = QWidget.layout(dialog)
    screen = dialog.screen() or QApplication.primaryScreen()
    if layout is None or screen is None:
        return
    layout.activate()
    width = max(dialog.width(), layout.totalMinimumSize().width())
    if layout.hasHeightForWidth():
        height = layout.totalHeightForWidth(width)
    else:
        height = layout.totalSizeHint().height()
    height = min(height, int(screen.availableGeometry().height() * DIALOG_SCREEN_FRACTION))
    if height > dialog.height():
        dialog.resize(width, height)


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class GlobalEventFilter(QObject):
    # One press is one run for these: held down, they would fire again about 30
    # times a second, each a full capture or prediction.
    _ONE_SHOT_KEYS = (Qt.Key_F1, Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_5, Qt.Key_6)

    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        # Set while a guarded hotkey action runs. See _guarded.
        self._hotkey_busy = False
        self.label_window = main_window.label_window
        self.annotation_window = main_window.annotation_window
        self.image_window = main_window.image_window

        self.classify_deploy_model_dialog = main_window.classify_deploy_model_dialog
        self.detect_deploy_model_dialog = main_window.detect_deploy_model_dialog
        self.segment_deploy_model_dialog = main_window.segment_deploy_model_dialog
        self.semantic_deploy_model_dialog = main_window.semantic_deploy_model_dialog
        self.sam_deploy_generator_dialog = main_window.sam_deploy_generator_dialog
        self.see_anything_deploy_generator_dialog = main_window.see_anything_deploy_generator_dialog

    def _image_table_has_focus(self) -> bool:
        """True when keyboard focus is in the Image window's table."""
        try:
            table = getattr(self.image_window, 'tableView', None)
            focused = QApplication.focusWidget()
            if table is None or focused is None:
                return False
            return focused is table or table.isAncestorOf(focused)
        except Exception:
            return False

    @staticmethod
    def _is_typing() -> bool:
        """True when a Delete or Backspace belongs to text editing, not to a hotkey.

        A modal dialog is open (adding a metadata field, editing a label, ...),
        or an editable widget has focus. Any editable widget counts, not just
        QLineEdit -- a spin box or a multi-line note must be able to consume a
        backspace.
        """
        if QApplication.activeModalWidget() is not None:
            return True
        focus_widget = QApplication.focusWidget()
        if isinstance(focus_widget, (QLineEdit, QAbstractSpinBox, QPlainTextEdit, QTextEdit)):
            return True
        return isinstance(focus_widget, QComboBox) and focus_widget.isEditable()

    def _status(self, message: str, msecs: int = 2000):
        """Post to the status bar, tolerating a window that has none yet."""
        try:
            status_bar = getattr(self.main_window, 'status_bar', None)
            if status_bar is not None:
                status_bar.showMessage(message, msecs)
        except Exception:
            pass

    def _guarded(self, action, *args):
        """Run a hotkey action unless one is already running. Always consumes the key.

        This filter sits on the whole application, so it also sees keys sent to
        a modal progress bar. Every progress bar update pumps the event loop,
        which lets the next key press in mid-action: Ctrl+2 during a predict
        started a second predict inside the first, a held Ctrl+Z nested undos
        (and reversed the redo order), and a held Alt+Down began loading the
        next image while the last one was still adding its annotations. Keys
        that arrive mid-action are dropped instead; a held key still repeats,
        at the pace each action finishes.
        """
        if self._hotkey_busy:
            return True
        self._hotkey_busy = True
        try:
            action(*args)
        finally:
            self._hotkey_busy = False
        return True

    def _undo_redo(self, redo: bool):
        """Step the active tool's own stack if it has one, else the 2D stack.

        One way, by design: a tool's unfinished work -- prompts, a preview, a
        work area -- unwinds before the annotation edits that came before it,
        and nothing from a tool's stack is ever pushed onto the main one.
        """
        tool = None
        selected = self.annotation_window.selected_tool
        if selected:
            tool = self.annotation_window.tools.get(selected)

        if tool is not None:
            try:
                handled = tool.tool_redo() if redo else tool.tool_undo()
            except Exception:
                handled = False
            if handled:
                return

        self._undo_redo_2d(redo)

    def _undo_redo_2d(self, redo: bool):
        """Run a 2D undo/redo and say what it did.

        Undo is otherwise silent, which reads as "the key did nothing" whenever
        the change is off-screen — a mask edit on a different part of the image,
        or an empty stack. Naming the action distinguishes the two.
        """
        stack = self.annotation_window.action_stack
        action = stack.redo() if redo else stack.undo()
        if action is None:
            self._status("Nothing to redo." if redo else "Nothing to undo.")
        else:
            verb = "Redid" if redo else "Undid"
            self._status(f"{verb} {action.label}.")

    def capture_high_res_screenshot(self):
        """Capture with the Capture View dialog's current source, scale, and destination."""
        try:
            message = self.main_window.capture_view_dialog.quick_capture()
            self._status(message, 5000)
        except Exception as e:
            self._status(f"Screenshot failed: {e}", 5000)

    @staticmethod
    def _is_ctrl_alt_press(event) -> bool:
        """True when this key press completes Ctrl+Alt, in either order.

        Qt reports a modifier key's press with the modifier state from before
        that key, so Alt pressed after Ctrl arrives as Key_Alt carrying
        ControlModifier, while Ctrl pressed after Alt arrives as Key_Control
        carrying AltModifier. Only the first used to be recognised, so pressing
        the pair Alt-first silently did nothing.
        """
        key = event.key()
        if key not in (Qt.Key_Alt, Qt.Key_Control):
            return False
        modifiers = event.modifiers()
        if modifiers & Qt.ShiftModifier:
            return False
        ctrl = bool(modifiers & Qt.ControlModifier) or key == Qt.Key_Control
        alt = bool(modifiers & Qt.AltModifier) or key == Qt.Key_Alt
        return ctrl and alt

    def eventFilter(self, obj, event):
        try:
            if event.type() == QEvent.Show:
                # Ours only: message boxes and file pickers size themselves
                if isinstance(obj, QDialog) and type(obj).__module__.startswith("coralnet_toolbox"):
                    fit_dialog(obj)
                return False

            if event.type() == QEvent.ToolTip:
                text = obj.toolTip() if isinstance(obj, QWidget) else ""
                wrapped = wrap_tooltip(text)
                if wrapped == text:
                    return False
                QToolTip.showText(event.globalPos(), wrapped, obj)
                return True

            # Handle keyboard events
            if event.type() == QEvent.KeyPress:
                # Ctrl+Alt switches between Select and the annotation tool.
                if self._is_ctrl_alt_press(event):
                    # Modifier keys auto-repeat while held, and every repeat
                    # used to switch again: holding the pair a moment too long
                    # went SAM -> Select -> Polygon -> Select ..., stopping on
                    # whichever tool the repeats happened to end at.
                    if event.isAutoRepeat():
                        return True
                    # Ctrl+Alt toggles multi-class mode when the Feature Select
                    # tool is active; otherwise it falls back to tool-switching.
                    if (self.annotation_window.selected_tool == "feature_select"
                            and "feature_select" in self.annotation_window.tools):
                        self.annotation_window.tools["feature_select"]._toggle_multiclass_mode()
                        return True
                    self.main_window.switch_back_to_tool()
                    return True

                if event.modifiers() & Qt.ControlModifier and not (event.modifiers() & Qt.ShiftModifier):

                    if event.isAutoRepeat() and event.key() in self._ONE_SHOT_KEYS:
                        return True

                    # Handle hotkey for a capture using the Capture View dialog's settings
                    if event.key() == Qt.Key_F1:
                        return self._guarded(self.capture_high_res_screenshot)

                    # Handle Ctrl+Up and Ctrl+Down for cycling labels
                    if event.key() == Qt.Key_Up:
                        self.label_window.cycle_labels(-1)  # Cycle up/previous
                        return True
                    if event.key() == Qt.Key_Down:
                        self.label_window.cycle_labels(1)  # Cycle down/next
                        return True

                    # Handle hotkey for image classification prediction
                    if event.key() == Qt.Key_1:
                        # If PatchTool is active and model is loaded, toggle live classify
                        if (self.annotation_window.selected_tool == "patch" and
                                self.classify_deploy_model_dialog.loaded_model is not None):
                            self.annotation_window.tools["patch"].toggle_live_classify()
                            return True

                        if self.classify_deploy_model_dialog.loaded_model is not None:
                            self._guarded(self.classify_deploy_model_dialog.predict)
                        else:
                            self.main_window.open_classify_deploy_model_dialog()
                        return True

                    # Handle hotkey for object detection prediction
                    if event.key() == Qt.Key_2:
                        if self.detect_deploy_model_dialog.loaded_model is not None:
                            self._guarded(self.detect_deploy_model_dialog.predict)
                        else:
                            self.main_window.open_detect_deploy_model_dialog()
                        return True

                    # Handle hotkey for instance segmentation prediction
                    if event.key() == Qt.Key_3:
                        if self.segment_deploy_model_dialog.loaded_model is not None:
                            self._guarded(self.segment_deploy_model_dialog.predict)
                        else:
                            self.main_window.open_segment_deploy_model_dialog()
                        return True

                    # Handle hotkey for semantic segmentation prediction
                    if event.key() == Qt.Key_4:
                        if self.semantic_deploy_model_dialog.loaded_model is not None:
                            self._guarded(self.semantic_deploy_model_dialog.predict)
                        else:
                            self.main_window.open_semantic_deploy_model_dialog()
                        return True

                    # Handle hotkey for segment everything prediction
                    if event.key() == Qt.Key_5:
                        if self.sam_deploy_generator_dialog.loaded_model is not None:
                            self._guarded(self.sam_deploy_generator_dialog.predict)
                        else:
                            self.main_window.open_sam_deploy_generator_dialog()
                        return True

                    # Handle hotkey for see anything (YOLOE) generator
                    if event.key() == Qt.Key_6:
                        if self.see_anything_deploy_generator_dialog.loaded_model is not None:
                            self._guarded(self.see_anything_deploy_generator_dialog.predict)
                        else:
                            self.main_window.open_see_anything_deploy_generator_dialog()
                        return True

                    # Handle annotation cycling hotkeys
                    if event.key() == Qt.Key_Left:
                        self.annotation_window.cycle_annotations(-1)
                        return True
                    if event.key() == Qt.Key_Right:
                        self.annotation_window.cycle_annotations(1)
                        return True

                    if event.key() == Qt.Key_R:
                        if not self.main_window.select_tool_action.isChecked():
                            return True
                        self.annotation_window.prompt_bake_or_unbake_annotations()
                        return True

                    # Handle undo/redo hotkeys globally to avoid focus issues
                    if event.key() == Qt.Key_Z:
                        if self.annotation_window.selected_tool:
                            tool = self.annotation_window.tools.get(self.annotation_window.selected_tool)
                            if tool and (
                                getattr(tool, "painting", False)
                                or getattr(tool, "_is_finishing_stroke", False)
                                or getattr(tool, "_active_workers", 0) > 0
                                or getattr(tool, "_stroke_history_action", None) is not None
                            ):
                                tool.stop_current_drawing()
                                return True

                            return self._guarded(self._undo_redo, False)

                # Handle redo hotkey (Ctrl+Shift+Z)
                if event.key() == Qt.Key_Z and event.modifiers() == (Qt.ControlModifier | Qt.ShiftModifier):
                    if self.annotation_window.selected_tool:
                        tool = self.annotation_window.tools.get(self.annotation_window.selected_tool)
                        if tool and (
                            getattr(tool, "painting", False)
                            or getattr(tool, "_is_finishing_stroke", False)
                            or getattr(tool, "_active_workers", 0) > 0
                            or getattr(tool, "_stroke_history_action", None) is not None
                        ):
                            tool.stop_current_drawing()
                            return True

                        return self._guarded(self._undo_redo, True)

                # Delete (backspace or delete key) selected annotations when select tool is active
                if event.key() == Qt.Key_Delete or event.key() == Qt.Key_Backspace:
                    modifiers = event.modifiers()

                    # Allow Ctrl+Shift+Delete/Backspace to reach the work area tool
                    if (
                        (modifiers & Qt.ControlModifier) and
                        (modifiers & Qt.ShiftModifier) and
                        self.annotation_window.selected_tool == "work_area"
                    ):
                        # Don't consume; let the active tool handle this shortcut
                        return False

                    # Backspace in a dialog or a text field is text editing, not
                    # a request to delete the annotation still selected behind it.
                    if self._is_typing():
                        return False  # Pass the event on to the editor

                    # Image deletion: Alt+Delete for the open image, Delete in the
                    # table for the highlighted ones; Shift skips the question.
                    # Never repeated while held: each delete opens the next image,
                    # which a repeat would then delete too. With nothing highlighted
                    # (opening an image clears them) the table keeps focus, so
                    # Delete still goes to the selected annotations below.
                    deletes_open_image = bool(modifiers & Qt.AltModifier) and not modifiers & Qt.ControlModifier
                    deletes_highlighted = (self._image_table_has_focus() and
                                           not modifiers & (Qt.ControlModifier | Qt.AltModifier) and
                                           bool(self.image_window.table_model.get_highlighted_paths()))
                    if deletes_open_image or deletes_highlighted:
                        if event.isAutoRepeat():
                            return True
                        confirm = not modifiers & Qt.ShiftModifier
                        if deletes_open_image:
                            return self._guarded(self.image_window.delete_current_image, confirm)
                        return self._guarded(self.image_window.delete_highlighted_images, confirm)

                    # First check if the select tool is active
                    if self.main_window.select_tool_action.isChecked():
                        selected_tool = self.annotation_window.selected_tool
                        # Check if selected_tool is valid before accessing tools dict
                        if selected_tool and selected_tool in self.annotation_window.tools:
                            select_tool = self.annotation_window.tools[selected_tool]
                            # Get the active subtool if it exists, pass to its keyPressEvent
                            if hasattr(select_tool, 'active_subtool') and select_tool.active_subtool:
                                select_tool.active_subtool.keyPressEvent(event)
                                return True

                        # Proceed with deletion if there are selected annotations
                        # Also check SelectionManager for cross-image selections
                        _sel_mgr = getattr(self.main_window, 'selection_manager', None)
                        _has_selection = bool(self.annotation_window.selected_annotations)
                        if not _has_selection and _sel_mgr:
                            _has_selection = bool(_sel_mgr.get_selected_ids())
                        if _has_selection:
                            self.annotation_window.delete_selected_annotations()
                            return True

                        # Consume the event so it doesn't do anything else
                        return True

                # Handle image cycling hotkeys
                if event.key() == Qt.Key_Up and event.modifiers() == (Qt.AltModifier):
                    return self._guarded(self.image_window.cycle_previous_image)
                if event.key() == Qt.Key_Down and event.modifiers() == (Qt.AltModifier):
                    return self._guarded(self.image_window.cycle_next_image)

                # Handle Ctrl + S for saving project
                if event.key() == Qt.Key_S and event.modifiers() == (Qt.ControlModifier):
                    self.main_window.save_project_as()
                    return True

                # Esc reaches the Select tool's Cut subtool only (it is driven from
                # here, not by Qt). Every other tool gets Esc through Qt as usual.
                if event.key() == Qt.Key_Escape and not event.modifiers():
                    if not self._is_typing() and self.annotation_window.selected_tool == "select":
                        select_tool = self.annotation_window.tools.get("select")
                        subtool = getattr(select_tool, "active_subtool", None)
                        if subtool is not None and subtool is getattr(select_tool, "cut_subtool", None):
                            subtool.keyPressEvent(event)
                            return True

            # Return False for other events to allow them to be processed by the target object
            return False
        except Exception:
            # Ensure we always return a boolean to the Qt event system even if an error occurs here.
            import traceback
            traceback.print_exc()
            return False
