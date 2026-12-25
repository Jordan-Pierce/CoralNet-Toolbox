"""Active Learning: annotate a little, train, predict, review, repeat.

The loop this drives is the one a person actually performs when building a
detector from scratch. Label a handful of objects, train something small, let it
propose the rest, correct what it got wrong, and train again on the corrections.
Each round the model does more of the work and the person does less.

Every piece already existed -- training, inference, the confidence window, the
Explorer -- but the round trip between them ran through several dialogs and an
exported dataset on disk. This dialog is the loop itself: it trains straight
from the project (see InPlaceTraining), looks for the images most worth
predicting on, in the project or in a folder outside it (see QtImageScan), and
keeps a record of whether the model is still improving.

Three rules matter more than the rest:

  * Training uses **verified annotations only**, unless Train on Predictions is
    on. An unverified annotation is a model prediction, and training on those for
    good teaches the model its own guesses. The failure is quiet -- metrics look
    fine while the model converges on its own errors. So with the option on they
    are never for good: they stay unverified, and every round checks them again
    before it uses them (see check_predictions).
  * Predictions arrive **unverified**, however confident. That already falls
    out of update_machine_confidence, so this dialog does not have to arrange
    it -- but the loop depends on it, so it is pinned by a test rather than
    assumed.
  * An image with no annotations trains only if the user **marked it negative**
    in this dialog, and then trains as background. Unannotated does not mean
    empty: most of a project is unannotated because nobody has got to it yet,
    and training that as empty teaches the model to miss what is there --
    starting with the images the next round predicts on.

An image carries at most one mark per task: **negative**, there is nothing on it,
or **complete**, everything on it is annotated. Rounds predict on neither. What a
complete image leaves unannotated is real background, so PU's ignore band stays
off it, and once enough validation images are complete rounds are scored on those
alone, rather than on images where a correct find counts as a mistake.

The dialog is modeless. That is load-bearing rather than a preference: Previous
and Next move the canvas from one waiting annotation to the next, and the review
buttons act on whatever is in front of the user. Behind a modal dialog none of
that can be touched.

It also deliberately does not reimplement what the rest of the application
already does. The Image Window is filtered to Needs Review, the Annotation Viewer
lists what is waiting, and the canvas draws unverified annotations with a black
outline. What was missing was a way to walk that queue without hunting for the
next one, and a fair handful of it to judge when there is more than anyone will
walk, so that is all this offers.

The dialog is split across two tabs because it did not otherwise fit on a
1080p screen -- seven stacked group boxes wanted 1265 px and could not shrink
below 1047. Setup is what you decide before the first round; Session is what
changes as rounds run. Train and the ready line sit outside both, since a Train
button that disappears when you switch tabs would be worse than the height was.

A session is ephemeral. Round history and the frozen class order live for as
long as the application does and are not written into the project file: the
history describes one sitting's experiment. Marks are not the session's. They say
something about the image, so they are saved with it (Raster.task_marks), and the
Rasters Window shows and filters by them, which is what keeps a mistaken one from
training quietly in every later session. A prediction the user deletes is saved
the same way (Raster.rejected_predictions): rounds do not propose it again, and
with PU Dataset on its spot stays background.

Scope: detection and instance segmentation, plain image rasters. See
ACTIVE_LEARNING_PLAN.md.
"""


import os
import gc
import hashlib
from html import escape
import json
import random
import shutil
import datetime
import statistics
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.ops import box_iou

from PyQt5.QtCore import QPointF, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                             QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                             QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
                             QFrame, QProgressBar, QScrollArea, QSpinBox, QTabWidget,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from coralnet_toolbox import theme as app_theme

from coralnet_toolbox.Annotations.QtPolygonAnnotation import PolygonAnnotation
from coralnet_toolbox.Annotations.QtRectangleAnnotation import RectangleAnnotation

from coralnet_toolbox.Common.QtThresholdsWidget import (ThresholdsWidget, get_area_mode, raster_metrics,
                                                        resolve_area_bounds_px)

from coralnet_toolbox.MachineLearning import InPlaceTraining
from coralnet_toolbox.MachineLearning.ActiveLearning.QtImageScan import (CHANCE_SHARE, PICK_CONFIDENT,
                                                                         PICK_RANDOM, PICK_UNCERTAIN,
                                                                         SCAN_BATCH, SCAN_IMAGES,
                                                                         SCAN_PER_PICK, ImageScan,
                                                                         image_scores, pick_images,
                                                                         review_sample, right_cutoff)
from coralnet_toolbox.MachineLearning.RoundAverage import read_average
from coralnet_toolbox.MachineLearning.TrainModel.QtBase import TrainModelWorker, starting_rates
from coralnet_toolbox.MachineLearning.PUDetection import (IGNORE_CONF, IGNORE_CONF_MAX,
                                                         IGNORE_CONF_MIN, PU_MODELS_NOTE,
                                                         PU_THRESHOLD_NOTE, PU_TRAINERS,
                                                         REJECT_IOU,
                                                         pu_alternative,
                                                         pu_can_start_from,
                                                         pu_supported_model,
                                                         pu_unavailable_tooltip)
from coralnet_toolbox.MachineLearning.TrainModel.ModelCatalog import ModelPicker, default_model, model_families

from coralnet_toolbox.Morphological import fitting_ops

from coralnet_toolbox.Rasters.QtRaster import MARK_COMPLETE, MARK_NEGATIVE
from coralnet_toolbox.Rasters.extracted_images import has_active_set
from coralnet_toolbox.Results.ResultsProcessor import ResultsProcessor

from coralnet_toolbox.QtProgressBar import ProgressBar
from coralnet_toolbox.Icons import get_window_icon
from coralnet_toolbox.paths import cache_dir
from coralnet_toolbox.utilities import plural


# Status-bar updates are recounted rather than incremented, so they are
# debounced: a bulk label change would otherwise trigger one full recount per
# annotation.
STATUS_DEBOUNCE_MS = 300

TASK_LABELS = {'detect': "Detection", 'segment': "Segmentation"}

# Splits are fixed rather than exposed, and there is no test split.
#
# A held-out test set is right for a one-off training run and wrong here. Nothing
# in a round ever evaluates it -- Ultralytics trains on train and reports on val,
# and the post-training test pass needs a real folder on disk that in-place
# training does not have -- so a test split would only take annotations away from
# a budget that is small by definition and give nothing back. That is why the
# Test column always read zero: there was never anything to put in it.
TRAIN_RATIO = 0.80
VAL_RATIO = 1.0 - TRAIN_RATIO

# Once this many validation images are marked complete, rounds are scored on
# those alone. With fewer, one odd image would decide which model is kept.
MIN_COMPLETE_VAL = 10


def round_split(image_path, raster):
    """'train' or 'val' for an image rounds can use, None for one they cannot.

    The Rasters Window's Validation filter asks this, so it agrees with rounds.
    """
    if getattr(raster, 'raster_type', '') != 'ImageRaster' or has_active_set(raster):
        return None
    return InPlaceTraining.assign_split(image_path, TRAIN_RATIO, VAL_RATIO,
                                        getattr(raster, 'split_override', None))


# The parameters the Train Model dialog sends, with the same defaults, so a
# round trains the same way a manual run would. Hardcoded for now; the dialog
# may expose them later.
#
# workers=0 is not a preference. In-place training reads its labels from a class
# attribute on the dataset, and a DataLoader worker is a separate process that
# would not have it -- on Windows, where workers are spawned rather than forked,
# every worker would come up with an empty registry. So this one differs from the
# Train Model dialog.
TRAINING_DEFAULTS = {
    # Ten rather than the Train Model dialog's thirty: rounds here are short by
    # design, and a patience longer than the round is early stopping that can
    # never fire.
    'patience': 10,
    'workers': 0,
    'optimizer': 'auto',
    'cache': False,
    'save': True,
    'save_period': -1,
    'single_cls': False,
    'mask_ratio': 4,
    'dropout': 0.0,
    'freeze_layers': 0.0,
    # False to match Train Model. Turned on, the in-place dataset folds weighted
    # sampling in through WeightedInMemoryDataset (the MRO composition test).
    'weighted': False,
    # Off. An Active Learning project is positive unlabeled by construction, but PU
    # needs a model that already knows the labels, which a first round does not have.
    'pu_dataset': False,
    # Stop a round only once fitness *and* recall have both stalled
    # (PUDetection.UnionEarlyStopping), for plain rounds as well as PU ones. Ours,
    # not Ultralytics': the worker pops it. The val split here is as partly
    # labeled as the train split, so recall can still be improving while
    # fitness falls -- and a warm-started round that dipped before recovering
    # was being ended at epoch 11 of 30, set aside, and repeated identically on
    # the next press of Train.
    'union_stopping': True,
    'val': True,
    'verbose': True,
    'exist_ok': True,
    # Plots cost time on every round, but "is this still improving" is the
    # question the loop exists to answer, and the confusion matrix answers it
    # better than the mAP column alone.
    'plots': True,
}

# A warm-started round continues a model that has already converged, and it
# used to be trained as though it had not: Ultralytics' warmup ramped the
# learning rate from zero back up to the full rate of a first run within three
# epochs. A model whose last round ended at a hundredth of that rate was knocked
# off its peak (val mAP50-95 down 0.07 to 0.11 by epoch 3, scripts/PU_Testbed.py
# on african-wildlife) and needed most of the round to climb back, so its best
# epoch was routinely epoch 1, early stopping ended it at epoch 11, and it was
# set aside. So Fine Tune has no warmup and a tenth of the rate a first round
# starts at. Measured on the same round 2s, three seeds each of
# yolov8n and yolo11n: adopted 6 of 6 (was 1 of 6) and better than round 1 on
# clean test 6 of 6 (was 1 of 6). Three tenths, tried on yolo11n, also fixed
# the stall but gained less and took longer.
#
# All of that is about a model that had converged. One that had not learns less at
# a tenth of the rate: from an unfinished round 1 at mAP50 0.39, the next round
# reached 0.65 with Fine Tune, 0.75 at the full rate and 0.52 cold (a small YOLO
# on synthetic images, one seed). Full Rate is for that case: the best round's
# weights, on exactly a first round's schedule. It is the likely one for a DINO
# model, whose detection head starts untrained; that was not measured.
WARM_START_LR_SCALE = 0.1

WARM_START_OFF, WARM_START_FULL, WARM_START_FINE = "Off", "Full Rate", "Fine Tune"

WARM_START_OPTIONS = (
    (WARM_START_OFF,
     "Every round trains from the model above."),
    (WARM_START_FULL,
     "Continue from the best round, at a first round's learning rate.\n"
     "For a model that is still learning, such as a DINO model in its first rounds."),
    (WARM_START_FINE,
     "Continue from the best round, at a tenth of that rate and with no warmup.\n"
     "For a model that has settled. One that has not learns less this way."),
)

# Which epoch a round keeps. Best Epoch is the default. It is chosen by the
# validation score, though, and on few or partly labeled validation boxes the top
# score is partly luck: on 114 of them (dinov2_small, 232 training images) the
# last epoch beat the best one in 3 of 3 rounds on a separate set of 3,348 boxes,
# by 0.01 to 0.02 mAP50.
#
# Round Average is the last epoch averaged with the last epochs of the rounds it
# continues; see RoundAverage for what it gained.
WEIGHTS_BEST, WEIGHTS_LAST, WEIGHTS_AVERAGE = "Best Epoch", "Last Epoch", "Round Average"

WEIGHTS_OPTIONS = (
    (WEIGHTS_BEST,
     "The epoch that scored highest on the validation images (best.pt)."),
    (WEIGHTS_LAST,
     "The final epoch (last.pt). Safer when validation has few annotations, or many\n"
     "objects nobody has labeled: the highest score is then partly luck."),
    (WEIGHTS_AVERAGE,
     "The final epoch, averaged with those of the two rounds before it. Steadier than\n"
     "any one round. Needs Warm Start, and works from the second round on."),
)

# How many rounds Round Average averages, the new one included.
AVERAGE_ROUNDS = 3

# The average is used unless it scores below this share of the round on its own.
# Rounds that moved too far apart average into a model that finds next to nothing,
# and that is what this catches. It is not a contest between the two: on a small
# validation split one would be decided by luck.
AVERAGE_FLOOR = 0.9

# Train on Predictions: how much of a prediction the model that never trained on
# predictions has to see. How sure the model in use has to be is the user's to set,
# or read off their Review Sample answers (Auto).
#
# Confident predictions are what made a sparsely annotated project's model better
# (blind AP50 0.892 -> 0.920, RT-DETR-L on Tator). Kept for good they also made it
# worse: five rounds in, 15,800 of them against 2,300 human annotations, blind AP50
# went 0.912 -> 0.908 -> 0.896 as mistakes were kept and learned again. Checked
# again before every round, against both models, it went back to 0.913.
SECOND_OPINION_CONF = 0.15

# How many predictions Review Sample shows: enough to see how often the model is
# right at each confidence, few enough to get through between two rounds.
SAMPLE_SIZE = 100

# Auto: use predictions from the lowest confidence where this share of the answers
# was right. A fixed 0.80 did harm (Tator, RT-DETR-L, nobody reviewing): 99% right,
# but a fifth of the predictions, so the model learned what it already knew and blind
# AP50 went 0.834 -> 0.806 -> 0.778. The cutoff read off one sample was 0.30, and
# with it the score held (0.837, 0.831).
AUTO_CONF = 0.0  # The spin box's lowest value, which reads "Auto"
AUTO_SHARE = 0.90
# Answers it takes to set one, and how many of them have to be above it.
AUTO_ANSWERS = 50
AUTO_ANSWERS_ABOVE = 20
# How faint a prediction the model is asked about while the cutoff is not known yet.
AUTO_FLOOR = 0.05

# Rounds in a row without a clear gain before the panel suggests stopping, and how
# much higher a score has to be to count as one.
PLATEAU_ROUNDS = 2
CLEAR_GAIN = 0.01


def warm_start_schedule(params, class_count):
    """The parameters a Fine Tune round trains with, as overrides.

    Ultralytics' 'auto' optimizer ignores lr0, so a scaled rate needs the choice
    made here instead: AdamW at the rate auto fits to the class count, which is
    what it picks below 10,000 iterations -- far more than a round runs -- with
    auto's own momentum. Any other optimizer keeps its rate (starting_rates),
    scaled.

    Only for a round that continues the best round's model on the same label
    set. When the label set grew the head is reset, and a fresh head needs a
    first run's schedule, not a fine-tune.
    """
    optimizer = str(params.get('optimizer') or 'auto')
    overrides = {'warmup_epochs': 0}
    if optimizer.lower() == 'auto':
        lr0 = round(0.002 * 5 / (4 + int(class_count)), 6)
        overrides.update(optimizer='AdamW', momentum=0.9)
    else:
        # 0.01 is Ultralytics' default, which only SGD is left at.
        lr0 = float(params.get('lr0', starting_rates(optimizer).get('lr0', 0.01)))
    overrides['lr0'] = lr0 * WARM_START_LR_SCALE
    return overrides

# The models come from ModelCatalog, the same families and defaults the Train
# Model dialog offers, rather than a list kept here. A hand-written list here once
# drifted: it contained 'yolo8n.pt', which is not a model Ultralytics can resolve
# -- the real name is 'yolov8n.pt' -- so choosing it failed a round with a
# FileNotFoundError before training began. The defaults are nano models: rounds
# are only useful if they are cheap enough to run often.

# Appended to a dropdown entry PU refuses, so the cost of choosing it is
# visible before it is chosen rather than after. chosen_model() strips it back
# off, and nothing but the dropdown text ever carries it.
PU_SUFFIX = "  (no PU)"

# Ultralytics cache modes, as the Train Model dialog presents them.
CACHE_OPTIONS = (
    ("False", False,
     "cache=False: disables image caching completely. Lowest RAM usage,\n"
     "slowest training."),
    ("True / ram", True,
     "cache=True or cache='ram': caches preprocessed images in system RAM.\n"
     "Fastest training, highest RAM usage."),
    ("disk", "disk",
     "cache='disk': caches preprocessed images on disk. Minimal RAM usage,\n"
     "moderate training speed."),
)

OPTIMIZERS = ("auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp")

# Nothing is unloaded before a round. Taking away a SAM or See Anything model
# the user deployed for their own work is a bigger cost than the VRAM it frees:
# it is invisible until they go to use it, and they have to redeploy by hand.
# Cached blocks are released instead, which frees memory without touching
# anyone's model, and an out-of-memory failure is met with the batch-size retry.

# Substrings that mean "ran out of memory" across torch, CUDA and the allocator.
OOM_MARKERS = ('out of memory', 'cuda oom', 'cublas_status_alloc_failed',
               'not enough memory', 'defaultcpuallocator')

# Columns of the Training Data table, following ExportDataset's.
(COL_INCLUDE, COL_LABEL, COL_VERIFIED, COL_TRAIN,
 COL_VAL, COL_IMAGES, COL_AWAITING) = range(7)

TABLE_HEADERS = ["Include", "Label", "Verified", "Train", "Val", "Images", "Awaiting"]

EMPTY_SPLIT_COLOR = app_theme.CELL_BAD_COLOR
FILLED_SPLIT_COLOR = app_theme.CELL_GOOD_COLOR

# Status colours for the Next Step headline. Local rather than added to the
# theme: the rest of the application has no success/warning vocabulary, and
# claiming one here would be inventing a shared convention out of a single use.
STATE_IDLE = app_theme.TEXT_SECONDARY_COLOR
STATE_RUNNING = app_theme.ACCENT_COLOR
STATE_OK = QColor("#4fbf7b")
STATE_WARN = QColor("#d9a441")
STATE_ERROR = QColor("#e0605e")

# The four numbers a person actually wants off a finished round. Buried in a
# paragraph they were read as prose; as tiles they are read at a glance, which
# is what "should I run another round?" needs.
STAT_TILES = (
    ('map50', "mAP50",
     "Validation mAP50 from the most recent round that produced one, so a round"
     "\nthat failed or was stopped early leaves the last real score standing."),
    ('delta', "Change",
     "Change against the previous comparable round in whatever that round was"
     "\njudged by, which is what decides whether its model is adopted."
     "\nOrdinarily mAP50-95. mAP50 is not: it saturates, and a project whose"
     "\nobjects are easy to find sits at 0.99 from round two onwards while the"
     "\nmodel is still getting better at placing them."
     "\nBlank when the label set changed: that is a different measurement,"
     "\nnot a worse round."),
    ('awaiting', "Awaiting",
     "Predictions nobody has confirmed yet. These are the input to the next round."),
    ('images', "Images",
     "How many images those predictions are spread across, which is how many you"
     "\nwould have to open to review them one at a time."),
)

STAT_TILE_STYLE = (
    f"QFrame#ALStatTile {{"
    f" background-color: {app_theme.SURFACE_COLOR.name()};"
    f" border: 1px solid {app_theme.SURFACE_BORDER_COLOR.name()};"
    f" border-radius: 4px; }}"
)


def rgba(color, alpha):
    """`rgba(...)` for a stylesheet, since QSS has no colour-with-alpha literal."""
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {alpha})"


def callout_style(color):
    """The guidance panel's look, tinted by the state it is reporting on.

    A left bar and a tint rather than a group box, because it is the one thing
    on the tab that is neither a control nor a number: it is the sentence that
    says what to do next, and it was previously a line of grey text among four
    other lines of grey text.

    The tint is derived from the state colour rather than being a flat elevated
    surface: at a glance the panel reads as "running" or "failed" before a word
    of it is read, which is the whole point of giving it a surface at all.
    """
    return (
        f"QFrame#ALCallout {{"
        f" background-color: {rgba(color, 26)};"
        f" border: 1px solid {rgba(color, 90)};"
        f" border-left: 4px solid {color.name()};"
        f" border-radius: 6px; }}"
        f"QFrame#ALCallout QLabel {{ background: transparent; border: none; }}"
    )


def callout_badge_style(color):
    """The state glyph, in a tinted disc rather than floating on the panel."""
    return (
        f"QLabel#ALCalloutIcon {{"
        f" color: {color.name()};"
        f" background-color: {rgba(color, 38)};"
        f" border: 1px solid {rgba(color, 110)};"
        f" border-radius: {app_theme.scale_int(15)}px; }}"
    )


def state_pill_style(color):
    """The state word, top-right of the callout: the label for its colour.

    Colour alone says a round went badly; it does not say whether badly means
    stopped or failed, and a person who cannot separate the two hues gets
    nothing from it at all.
    """
    return (
        f"QLabel#ALStatePill {{"
        f" color: {color.name()};"
        f" background-color: {rgba(color, 34)};"
        f" border: 1px solid {rgba(color, 120)};"
        f" border-radius: {app_theme.scale_int(8)}px;"
        f" padding: 1px 8px; font-weight: bold; }}"
    )


# The Review group's header band. The queue count used to be a bare line of grey
# text sitting between the tiles and the buttons, which is where a caption goes
# to be ignored: it is the sentence that says how much work is left, so it gets
# the top of the group and a surface of its own.
REVIEW_HEADER_STYLE = (
    f"QFrame#ALReviewHeader {{"
    f" background-color: {app_theme.SURFACE_COLOR.name()};"
    f" border: 1px solid {app_theme.SURFACE_BORDER_COLOR.name()};"
    f" border-radius: 4px; }}"
    f"QFrame#ALReviewHeader QLabel {{ background: transparent; border: none; }}"
)

REVIEW_EYEBROW_STYLE = (
    f"QLabel#ALReviewEyebrow {{ color: {app_theme.TEXT_MUTED_COLOR.name()};"
    f" font-weight: bold; }}"
)


def review_position_style(active):
    """The "3 of 24" badge, greyed out when the queue is empty."""
    color = app_theme.ACCENT_COLOR if active else app_theme.DISABLED_COLOR
    return (
        f"QLabel#ALReviewPosition {{"
        f" color: {color.name()};"
        f" background-color: {rgba(color, 34)};"
        f" border: 1px solid {rgba(color, 120)};"
        f" border-radius: {app_theme.scale_int(8)}px;"
        f" padding: 1px 8px; font-weight: bold; }}"
    )


PRIMARY_BUTTON_STYLE = (
    f"QPushButton {{ background-color: {app_theme.ACCENT_COLOR.name()};"
    f" color: {app_theme.TEXT_BRIGHT_COLOR.name()};"
    f" border: 1px solid {app_theme.ACCENT_COLOR.name()};"
    f" border-radius: 4px; padding: 4px 10px; font-weight: bold; }}"
    f"QPushButton:hover {{ background-color: {app_theme.ACCENT_HOVER_COLOR.name()}; }}"
    f"QPushButton:disabled {{ background-color: {app_theme.SURFACE_COLOR.name()};"
    f" color: {app_theme.DISABLED_COLOR.name()};"
    f" border-color: {app_theme.SURFACE_BORDER_COLOR.name()}; }}"
)

BLANK_STAT = "--"

# How many newly confirmed annotations of every included label it takes before
# the next round starts on its own, when it is switched on. A hundred: enough
# new evidence per class that a round is worth the minutes it costs, rather
# than retraining on a handful of corrections that cannot move the weights far.
AUTO_TRAIN_PER_LABEL = 100

# A round is in exactly one of these, and the headline is the only thing in the
# panel that carries colour -- so the state is readable before anything is read.
STATE_COLOR = {
    'idle': STATE_IDLE,
    'running': STATE_RUNNING,
    'ok': STATE_OK,
    'warn': STATE_WARN,
    'error': STATE_ERROR,
}

STATE_ICON = {
    'idle': "\u25cb",
    'running': "\u23f3",
    'ok': "\u2705",
    'warn': "\u26a0",
    'error': "\u274c",
}

# The pill beside the headline. Colour alone cannot separate "stopped" from
# "failed", and a session that has never trained looks the same as one whose
# round is still going if the only difference between them is a hue.
STATE_WORD = {
    'idle': "IDLE",
    'running': "RUNNING",
    'ok': "DONE",
    'warn': "STOPPED",
    'error': "FAILED",
}

STATE_TOOLTIP = {
    'idle': "No round has run yet in this session.",
    'running': "A round is training or looking for images. The status bar says how far it is.",
    'ok': "The last round finished and produced a model.",
    'warn': "The last round was stopped early. What it trained was still saved.",
    'error': "The last round failed or produced no weights.",
}

# Columns of the Rounds table. The delta is the column the user actually reads:
# an absolute mAP means little on its own, and "is this still improving?" is
# the question that decides whether to run another round.
(HIST_ROUND, HIST_IMAGES, HIST_BACKGROUND, HIST_ANNOTATIONS,
 HIST_PRECISION, HIST_RECALL, HIST_MAP, HIST_FITNESS, HIST_DELTA) = range(9)

# All four, not the two mAPs alone: precision and recall are read off the same
# epoch as the mAPs, so a round that traded one for the other is visible rather
# than reading as an unexplained drop. Segmentation shows the mask figures under
# the same headings; see read_metrics.
HISTORY_HEADERS = ["Round", "Train Images", "Negatives", "Annotations",
                   "Precision", "Recall", "mAP50", "mAP50-95", "Change"]

# What counts as a plot worth keeping beside a saved model. Ultralytics writes
# its curves and confusion matrices at the top level of a run directory.
PLOT_SUFFIXES = ('.png', '.jpg', '.jpeg')

# Where a chosen model is copied to when it would otherwise sit in the path of
# this dialog's own housekeeping. Not a `round_*` directory, so neither the
# per-round pruning nor the New Session sweep can see it.
BASE_MODEL_SUBDIR = 'base'

# Round directories live under the launch directory's .cache, beside the
# Explorer's embedding cache and in-place training's scaffolding. They are
# derived data -- rebuildable, and nothing anybody opens by hand.
RUNS_SUBDIR = 'active_learning'

# Weights are kept for the most recent rounds only. Every round writes a full
# Ultralytics run directory; ten rounds of a nano model is a few hundred MB of
# checkpoints nobody will open again, and nothing pruned them. The few older ones a
# later round still needs are kept as well; see rounds_in_use.
KEEP_ROUND_WEIGHTS = 3

# The Image Budget's ceiling when images come from a folder, whose size is only
# known once a round looks.
MAX_BUDGET = 100000

# An object smaller than this after the image is resized to imgsz is not going
# to be detected. Below it the session says so up front rather than letting the
# user find out after five rounds that the loop cannot converge.
MIN_OBJECT_PIXELS = 12



class SessionResetPrompt(QDialog):
    """What starting a new session costs, and what it can clear out.

    A QMessageBox would have done for the question, but not for the two answers
    that come with it: the weights on disk are a separate decision from the
    session, and they default differently. This session's checkpoints may be the
    model currently loaded in a Deploy dialog, so removing them is opt-in;
    weights from a session that has already ended cannot be reached by anything
    in the application, so removing them is the default.
    """

    def __init__(self, rounds, mine, mine_count, stale, stale_count, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Session")
        self.setWindowIcon(get_window_icon("coralnet.svg"))

        layout = QVBoxLayout(self)

        if rounds:
            summary = (f"Discards {rounds} round{'s' if rounds != 1 else ''} of history and the "
                       f"best model this session produced.")
        else:
            summary = "No rounds have run yet, so there is nothing to discard."

        heading = QLabel(
            f"<b>Start a new session?</b><br><br>{summary}<br><br>"
            f"Your annotations are untouched, including predictions waiting for review. "
            f"Images marked negative or complete stay marked.")
        heading.setWordWrap(True)
        layout.addWidget(heading)

        self.mine_check = QCheckBox(
            f"Also delete this session's checkpoints "
            f"({mine_count} round folder{'s' if mine_count != 1 else ''}, "
            f"{Base.as_megabytes(mine)})")
        self.mine_check.setToolTip(
            "Off by default: the best of these may be the model currently loaded in\n"
            "a Deploy dialog, and it is the only copy.\n"
            "results.csv and the plots are kept either way.")
        self.mine_check.setChecked(False)
        self.mine_check.setEnabled(bool(mine_count))
        layout.addWidget(self.mine_check)

        self.stale_check = QCheckBox(
            f"Delete checkpoints left by earlier sessions "
            f"({stale_count} round folder{'s' if stale_count != 1 else ''}, "
            f"{Base.as_megabytes(stale)})")
        self.stale_check.setToolTip(
            "On by default: a session's round history dies with the session, so\n"
            "nothing in the application can warm start from or deploy these weights\n"
            "any more. They are simply taking up room.\n"
            "results.csv and the plots are kept either way.")
        self.stale_check.setChecked(bool(stale_count))
        self.stale_check.setEnabled(bool(stale_count))
        layout.addWidget(self.stale_check)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel, self)
        start_button = QPushButton("Start New Session")
        buttons.addButton(start_button, QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def delete_mine(self):
        """Whether this session's own checkpoints were opted in for deletion."""
        return self.mine_check.isChecked() and self.mine_check.isEnabled()

    def delete_stale(self):
        """Whether the earlier sessions' checkpoints should go."""
        return self.stale_check.isChecked() and self.stale_check.isEnabled()


def bool_combo(default=True, tooltip=""):
    """A True / False combo, matching how the Train Model dialog asks."""
    combo = QComboBox()
    combo.addItems(["True", "False"])
    combo.setCurrentIndex(0 if default else 1)
    if tooltip:
        combo.setToolTip(tooltip)
    return combo


class Base(QDialog):
    """Drives rounds of train-then-predict against the open project.

    ``task`` is a class attribute rather than something chosen in the dialog:
    the layout is built against it during __init__, and the menu already asks
    which task you want. Each task therefore gets its own dialog instance, and
    with it its own round history -- a detection session and a segmentation
    session are different experiments and should not share a scoreboard.
    """

    # Set by the subclasses; read during __init__, so it must be class-level.
    task = None

    def __init__(self, main_window, parent=None):
        # Owned by the main window unless a parent was named. Ownership is what
        # keeps this dialog above the application it belongs to -- and only
        # that application. See the window flags below.
        super().__init__(parent if parent is not None else main_window)
        self.main_window = main_window
        self.annotation_window = main_window.annotation_window
        self.image_window = main_window.image_window
        self.label_window = main_window.label_window

        self.setWindowIcon(get_window_icon("coralnet.svg"))
        self.setWindowTitle(f"Active Learning {TASK_LABELS.get(self.task, self.task)}")
        self.resize(1000, 700)

        # Kept above the main window, and given the buttons to get out of the
        # way with. The review pass drives the canvas -- opening an image, moving
        # the view, selecting an annotation -- and any of that activates the main
        # window, which on a single monitor would otherwise put this dialog
        # behind it after every press.
        #
        # That was done with Qt.WindowStaysOnTopHint, which is the wrong tool:
        # it pins a window above *every* application on the desktop, so a
        # browser or an editor opened on the same monitor came up underneath a
        # dialog belonging to a different program. Being owned by the main
        # window achieves what was actually wanted -- above this application,
        # and nothing else -- because an owned window is stacked against its
        # owner rather than against the desktop.
        self.setWindowFlags(Qt.Window
                            | Qt.WindowMinimizeButtonHint
                            | Qt.WindowMaximizeButtonHint
                            | Qt.WindowCloseButtonHint)

        self.worker = None
        self._pending = None
        # The search for images to predict on, and what it was started with.
        # None unless one is running; see find_images.
        self.scan = None
        self._search = None
        self.round_history = []
        # The best round's weights, and the round that produced them. Kept
        # together because predicting with one round's model while mapping class
        # indices through another round's label order mislabels everything.
        self.last_model_path = None
        self.best_round = None

        # The images the last prediction pass ran on, so it can be run again at
        # different thresholds over exactly the same set.
        self.last_predicted_images = []
        # The Look In and Pick they were found with, from image_source()
        self.last_source = None
        # What Review Sample has shown, by annotation id: where each prediction was and
        # what it claimed, because a deleted one is no longer there to ask. Answers the
        # model in use has trained on are dropped (on_training_completed).
        self.sampled = {}

        # How many images marked complete count towards each split, from the
        # last recount. Only for saying so; the plan is what a round uses.
        self.complete_counts = {'train': 0, 'val': 0}

        # Why images were passed over by the last search, so a round
        # that predicted on nothing can say what it skipped rather than leaving
        # the user to guess. The open image is the one that surprises people.
        self.last_skipped = {}

        # Per-label verified counts as of the last round, which is what the
        # automatic trigger measures against. Captured when a round starts, so
        # work done while one is training still counts towards the next.
        #
        # None until the session first reads the project. Opening a dialog onto
        # a project that already has hundreds of confirmed annotations would
        # otherwise start training before the user had finished reading the tab:
        # the trigger is about new work, and nothing is new yet.
        self.baseline_counts = None

        # Set while a finished round is deploying and predicting. The automatic
        # trigger must not fire in the middle of that: the worker is already
        # released by then, so nothing else would stop it starting a round on
        # top of a prediction pass that is still adding annotations.
        self._post_round = False
        # Set while the automatic trigger has a round on its way; see maybe_auto_train
        self._auto_queued = False
        # Set while a round is checking predictions before it trains. No worker
        # exists yet, so nothing else says a round is on its way.
        self._checking = False
        self.ready_status = False
        self.last_round_outcome = None

        # What refresh_dataset() worked out, kept so start_round() can turn it
        # into records without reading the project a second time. Building
        # records is O(annotations) and the table only needs counts, so the
        # expensive half runs once per round rather than once per checkbox.
        self.plan = None

        # Every label that has ever been included, in the order it was first
        # included. Class indices are assigned from this rather than from the
        # table's row order, which sorts by verified count and therefore
        # reshuffles as the user reviews -- silently pointing round n+1's warm
        # start at round n's weights with the classes permuted.
        self.class_memory = []

        # What the review queue looks like right now, from awaiting_summary().
        # Kept rather than recomputed because four surfaces read it on every
        # repaint, and they have to agree with each other.
        self.awaiting = {'per_label': {}, 'total': 0, 'images': 0,
                         'confidences': [], 'on_image': 0}

        # Recount is debounced; see STATUS_DEBOUNCE_MS.
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(STATUS_DEBOUNCE_MS)
        self._status_timer.timeout.connect(self.update_status_message)
        self._monitoring = False
        self._populating_table = False
        self._refreshing = False
        self._auto_shortfall = {}
        self._verified_counts = {}

        # What the round is doing right now, in the words the worker used. Held
        # rather than only posted, because the line is rebuilt on every recount
        # and would otherwise lose the epoch note to the next annotation change.
        self._activity = ""
        # Whether the session is currently reporting to the status bar, what it
        # last put there, and a re-entrancy guard for the repost.
        self._reporting = False
        self._posted = ""
        self._reposting = False
        # Filled in by update_status_message, which is the one pass that counts
        # the project's annotations.
        self._verified_total = 0

        self.layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.create_setup_tab(), "Setup")
        self.tabs.addTab(self.create_session_tab(), "Session")
        self.tabs.setTabToolTip(0, "What to train on, with what, and what a round does "
                                   "when it finishes.")
        self.tabs.setTabToolTip(1, "What each round produced, and what needs your attention.")
        self.layout.addWidget(self.tabs, 1)

        self.setup_buttons_layout()
        self.load_models()
        # After both halves exist: the panel reports on controls that live in
        # the tabs and on the Re-run button that lives outside them.
        self.update_next_step()
        self.fit_to_screen()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def fit_to_screen(self):
        """Shrink to fit a small display rather than running off the bottom."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        self.resize(min(self.width(), int(available.width() * 0.9)),
                    min(self.height(), int(available.height() * 0.9)))

    def create_setup_tab(self):
        """Everything decided before the first round, in two columns.

        "After Training" belongs here rather than on the Session tab, where it
        used to sit in the top-right corner. It is a set of switches decided
        once, before the first round -- putting it in the most prominent place
        on the tab that reports results left the queue of things actually
        needing attention below it.
        """
        widget = QWidget()
        layout = QHBoxLayout(widget)

        # Left is the model and how it trains; right is the data and what
        # happens when the round finishes. Both columns lead with the thing that
        # can give up space -- the parameter list scrolls, the table shrinks --
        # so neither sets a floor the dialog cannot get under on a laptop.
        left = QVBoxLayout()
        left.addWidget(self.create_info_group())
        left.addWidget(self.create_model_group())
        left.addWidget(self.create_parameters_group(), 1)
        # Under the training parameters, not among them: it is a statement about
        # the annotations rather than one more knob. Absent entirely for a task
        # with no PU trainer.
        pu_group = self.create_pu_group()
        if pu_group is not None:
            left.addWidget(pu_group)

        right = QVBoxLayout()
        right.addWidget(self.create_data_group(), 1)
        right.addWidget(self.create_thresholds_group())
        right.addWidget(self.create_round_group())

        layout.addLayout(left, 1)
        layout.addLayout(right, 1)
        return widget

    def create_session_tab(self):
        """What each round produced, laid out in the order the work happens.

        The panels used to be grouped by kind, which put "After Training" -- a
        set of switches decided once, before the first round -- in the top-right
        corner, the most prominent place in the tab, above the queue of things
        actually needing attention. It has moved to Setup, next to the other
        decisions made before pressing Train.

        What is left is a single column, read top to bottom: the sentence saying
        what to do next, the panel for doing it, then the question that decides
        whether to go round again. Two columns were only ever a way of fitting
        the disagreement queue onto a 1080p screen; without it the tab is shorter
        than the Setup tab beside it, and a column is a worse way to express a
        sequence than a list is.
        """
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(self.create_callout())
        layout.addWidget(self.create_review_group())
        layout.addWidget(self.create_history_group(), 1)
        return widget

    def create_info_group(self):
        """The Information box every dialog in this application opens with."""
        group_box = QGroupBox("Information")
        layout = QVBoxLayout()

        info_label = QLabel(
            "Train on the annotations you have already confirmed, then let the model propose "
            "more for you to review. Nothing is exported: training reads the project directly.\n"
            "Predictions always arrive unverified, so a later round never trains on an earlier "
            "round's guesses unless Train on Predictions is on."
        )
        info_label.setOpenExternalLinks(True)
        info_label.setWordWrap(True)
        info_label.setToolTip("Each round trains a model, predicts onto the images most worth\n"
                              "annotating next, and leaves those predictions for you to confirm.")
        layout.addWidget(info_label)

        group_box.setLayout(layout)
        return group_box

    def create_data_group(self):
        """What will be trained on, laid out like the Export Dataset table.

        The table replaces a summary line and a collapsed label list. Both hid
        the thing that decides whether a round is worth running: which labels
        actually have enough confirmed examples to land in every split.
        """
        group_box = QGroupBox("Training Data")
        layout = QVBoxLayout()

        self.label_table = QTableWidget(0, len(TABLE_HEADERS))
        self.label_table.setHorizontalHeaderLabels(TABLE_HEADERS)
        self.label_table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.label_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.label_table.verticalHeader().setVisible(False)
        header = self.label_table.horizontalHeader()
        header.setSectionResizeMode(COL_LABEL, QHeaderView.Stretch)
        for column in (COL_INCLUDE, COL_VERIFIED, COL_TRAIN,
                       COL_VAL, COL_IMAGES, COL_AWAITING):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        # The header and a few rows; the groups below would otherwise squeeze it flat
        self.label_table.setMinimumHeight(app_theme.scale_int(150))
        layout.addWidget(self.label_table, 1)

        # Stated up front rather than discovered after five rounds: if objects
        # are tiny relative to the image, full-image inference at imgsz cannot
        # see them and the loop will not converge however much is annotated.
        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: rgb(160, 80, 0);")
        self.warning_label.setVisible(False)
        layout.addWidget(self.warning_label)

        # What rounds are scored on, once anything is marked complete.
        self.complete_label = QLabel("")
        self.complete_label.setWordWrap(True)
        self.complete_label.setStyleSheet(f"color: {app_theme.TEXT_SECONDARY_COLOR.name()};")
        self.complete_label.setToolTip(
            "On an image that is not finished, finding something nobody has annotated yet\n"
            "counts as a mistake, so scores read lower than the model deserves.\n"
            "Complete images do not have that problem. Unfinished validation images sit\n"
            "out rather than train, so finishing them later stays fair.\n"
            "Filter the Rasters Window by Validation to find the images to finish.")
        self.complete_label.setVisible(False)
        layout.addWidget(self.complete_label)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setToolTip("Re-read the project and recount what would be trained on.")
        self.refresh_button.clicked.connect(lambda: self.refresh_dataset(quiet=False))
        layout.addWidget(self.refresh_button)

        group_box.setLayout(layout)
        return group_box

    def create_model_group(self):
        """The model and the few training parameters a round needs."""
        group_box = QGroupBox("Model")
        layout = QFormLayout()

        # One editable combo plus Browse, rather than the Train Model dialog's two
        # tabs. Two fields where only one is visible is what let a stale path win
        # over the dropdown there; one field cannot disagree with itself. Browse
        # adds to the same list, under Your Model.
        self.model_picker = ModelPicker(self)
        self.model_combo = self.model_picker.model_combo
        self.model_combo.setToolTip(
            "The same models the Train Model dialog offers, grouped by family.\n"
            "Families marked (no PU) cannot train with PU Dataset and are listed last.\n"
            "A nano model is the default on purpose: rounds are only useful if they\n"
            "are cheap enough to run often. Reach for a larger one once the labels\n"
            "have settled.\n"
            "The box is editable, and Browse adds a model of your own under\n"
            "Your Model. Your file is only ever read, never trained over.")

        self.browse_model_button = QPushButton("Browse...")
        self.browse_model_button.setToolTip(
            "Choose a trained model to start from: your own weights, or the best.pt\n"
            "of an earlier session.\n"
            "The file is checked for this task before it is accepted, and a round\n"
            "only ever reads it; training writes to its own round folder.")
        self.browse_model_button.clicked.connect(self.browse_base_model)

        model_row = QHBoxLayout()
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(self.browse_model_button)
        layout.addRow("Model:", model_row)

        self.warm_start_combo = QComboBox()
        for text, tooltip in WARM_START_OPTIONS:
            self.warm_start_combo.addItem(text)
            self.warm_start_combo.setItemData(self.warm_start_combo.count() - 1, tooltip,
                                              Qt.ToolTipRole)
        self.warm_start_combo.setToolTip(
            "What each round starts from.\n"
            "Off: the model above, every round. That is not from scratch, since a .pt\n"
            "file is already pretrained.\n"
            "Full Rate: the best round so far, at the normal learning rate. Use it while\n"
            "the model is still learning, which is usual for DINO models.\n"
            "Fine Tune: the best round so far, at a tenth of that rate with no warmup.\n"
            "Use it once the model has settled.\n"
            "Whichever you choose, a round that scores worse than the best one is set\n"
            "aside. The best model stays deployed and makes the next predictions.")
        layout.addRow("Warm Start:", self.warm_start_combo)

        self.weights_combo = QComboBox()
        for text, tooltip in WEIGHTS_OPTIONS:
            self.weights_combo.addItem(text)
            self.weights_combo.setItemData(self.weights_combo.count() - 1, tooltip, Qt.ToolTipRole)
        self.weights_combo.setToolTip(
            "Which epoch's weights a round keeps, predicts with and deploys.\n"
            "Best Epoch: the one that scored highest on the validation images.\n"
            "Last Epoch: the final one. Safer when validation has few annotations, or\n"
            "many objects nobody has labeled: the highest score is then partly luck.\n"
            "Round Average: the final one, averaged with those of the two rounds before\n"
            "it. Steadier than any one round. Needs Warm Start, and works from the second\n"
            "round on. If the average scores clearly lower, the round alone is kept.\n"
            "Best Epoch rounds are compared only with each other.")
        layout.addRow("Weights:", self.weights_combo)

        self.train_on_combo = bool_combo(
            False,
            "Also train on predictions you have not reviewed, when the model is sure of\n"
            "them. Worth turning on when images hold more objects than you can annotate.\n\n"
            "They stay unverified, and none is used for good. Before each round the best\n"
            "model looks again, and only what it still finds at the confidence on the\n"
            "right is used. A model that never trained on predictions has to see it too,\n"
            "while the session has one. So a mistake is dropped instead of learned again.\n\n"
            "Used only on training images where you confirmed something, never for scoring.\n"
            "Starts with the second round. With PU Dataset on, what is left out is not\n"
            "taught as background either.\n\n"
            "Better than verifying predictions in bulk: a verified one is trained on in\n"
            "every later round, right or wrong.")
        self.train_on_spinbox = QDoubleSpinBox()
        self.train_on_spinbox.setRange(AUTO_CONF, 1.0)
        self.train_on_spinbox.setSingleStep(0.05)
        self.train_on_spinbox.setDecimals(2)
        self.train_on_spinbox.setSpecialValueText("Auto")
        self.train_on_spinbox.setValue(AUTO_CONF)
        self.train_on_spinbox.setToolTip(
            "How confident the model has to be.\n\n"
            f"Auto: the lowest confidence where about {AUTO_SHARE:.0%} of your Review Sample answers\n"
            f"were right. It needs {AUTO_ANSWERS} answers about the model in use, so check a new sample\n"
            "after every round that is kept. Until then rounds use no predictions.\n\n"
            "Or set it yourself. Lower uses more predictions and more mistakes. Too high is\n"
            "no safer: the model then trains on little but what it already knows.\n"
            "The lowest setting is Auto.")
        self.train_on_spinbox.setEnabled(False)
        self.train_on_combo.currentTextChanged.connect(
            lambda text: self.train_on_spinbox.setEnabled(text == "True"))
        # The panel says how many answers Auto is still short of
        self.train_on_combo.currentTextChanged.connect(lambda _text: self.update_next_step())
        self.train_on_spinbox.valueChanged.connect(lambda _value: self.update_next_step())
        train_on_row = QHBoxLayout()
        train_on_row.addWidget(self.train_on_combo, 1)
        train_on_row.addWidget(self.train_on_spinbox)
        layout.addRow("Train on Predictions:", train_on_row)

        group_box.setLayout(layout)
        return group_box

    def create_pu_group(self):
        """Positive-Unlabeled training, in a group of its own.

        Not an Ultralytics setting: the ignore band is ours, and the worker pops
        both of these out of the parameters before model.train() ever sees them.
        It is a statement about the annotations rather than one more training
        knob, so it reads better apart from Training Parameters.

        Returns None for a task with no PU trainer, and the caller leaves the
        group out: a group that can never be used is a question with no answer.
        """
        # Detection and instance segmentation: the ignore band masks anchors of
        # the detection loss, and the segmentation loss is built on that same
        # loss. Absent rather than disabled for the tasks that have no PU
        # trainer, so it is never a question with no answer.
        self.pu_dataset_combo = None
        self.pu_threshold_spinbox = None
        if self.task not in PU_TRAINERS:
            return None

        group_box = QGroupBox("Positive-Unlabeled")
        layout = QFormLayout(group_box)
        layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        # Kept so update_pu_availability can restore it after a model
        # that cannot run PU has replaced it with the reason.
        unlabeled = "boxed" if self.task == 'detect' else "outlined"
        self.pu_dataset_tooltip = (
            "Train the project as a positive-unlabeled dataset: regions you have not\n"
            f"{unlabeled} are treated as unknown rather than as guaranteed background.\n\n"
            "This is the normal state of an Active Learning project. You confirm what\n"
            "the round put in front of you and leave the rest of the frame alone, so\n"
            "real objects sit unlabeled in images that count as fully reviewed. Before\n"
            "a round, the model it starts from looks through the training images. What it\n"
            "is fairly sure about where you drew nothing is dropped from the loss instead\n"
            "of teaching the model that nothing is there. Your labels are never added to.\n"
            "Images marked complete or negative are left out of this: on those,\n"
            f"anything not {unlabeled} really is background. So is the spot of a wrong\n"
            "prediction you deleted.\n\n"
            "The first round trains without it, because the model has to know your labels\n"
            "before it can look. With Warm Start on, it is available from the next.\n\n"
            "It protects a good model from sparse annotations, where normal training\n"
            "makes it worse. Verifying more predictions is what makes the model better.\n"
            "PU rounds are only ever compared with other PU rounds, and are marked (PU)\n"
            "in the Rounds table.\n\n"
            + ("Measured on detection only, not on segmentation.\n\n" if self.task != 'detect' else "")
            + PU_MODELS_NOTE)
        self.pu_dataset_combo = bool_combo(TRAINING_DEFAULTS['pu_dataset'],
                                           self.pu_dataset_tooltip)
        self.pu_dataset_label = QLabel("PU Dataset:")
        # Said in place rather than left in a tooltip. A model that cannot
        # run PU turns off a switch the user may have turned on, and a
        # greyed out box does not explain itself.
        self.pu_unavailable_note = QLabel()
        self.pu_unavailable_note.setWordWrap(True)
        self.pu_unavailable_note.setVisible(False)
        pu_column = QVBoxLayout()
        pu_column.setContentsMargins(0, 0, 0, 0)
        pu_column.setSpacing(2)
        pu_column.addWidget(self.pu_dataset_combo)
        pu_column.addWidget(self.pu_unavailable_note)
        layout.addRow(self.pu_dataset_label, pu_column)

        # The band's one setting, directly under the switch it belongs to.
        self.pu_threshold_spinbox = QDoubleSpinBox()
        self.pu_threshold_spinbox.setRange(IGNORE_CONF_MIN, IGNORE_CONF_MAX)
        self.pu_threshold_spinbox.setSingleStep(0.05)
        self.pu_threshold_spinbox.setDecimals(2)
        self.pu_threshold_spinbox.setValue(IGNORE_CONF)
        self.pu_threshold_spinbox.setToolTip(PU_THRESHOLD_NOTE)
        self.pu_threshold_label = QLabel("PU Threshold:")
        layout.addRow(self.pu_threshold_label, self.pu_threshold_spinbox)
        self.pu_dataset_combo.currentTextChanged.connect(self.update_pu_threshold_state)

        # create_model_group() has already run, so the combo exists to
        # watch. Browse writes into it too, so this covers both ways the
        # model can change.
        self.model_combo.currentTextChanged.connect(self.update_pu_availability)
        self.warm_start_combo.currentTextChanged.connect(self.update_pu_availability)
        self.update_pu_availability()

        return group_box

    def create_parameters_group(self):
        """Everything Ultralytics is told about how to train, in one place.

        The same set the Train Model dialog sends, with the same labels and the
        same defaults, because a round is not a differently-configured kind of
        training that happens to share a worker. Two of them are constrained by
        how in-place training works and say so on the widget rather than being
        quietly missing.

        In a scroll area for the same reason the Train Model dialog uses one:
        sixteen rows of fixed-height widgets is taller than the tab, and a
        parameter that cannot be reached is worse than a shorter list.
        """
        group_box = QGroupBox("Training Parameters")
        group_layout = QVBoxLayout(group_box)

        form_widget = QWidget()
        layout = QFormLayout(form_widget)
        layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(form_widget)
        group_layout.addWidget(scroll_area, 1)

        self.epochs_spinbox = QSpinBox()
        self.epochs_spinbox.setRange(1, 1000)
        self.epochs_spinbox.setValue(30)
        self.epochs_spinbox.setToolTip(
            "Total number of training iterations over the dataset.\n"
            "Thirty rather than the Train Model dialog's hundred: a round is meant to\n"
            "be short enough to run often, and several short rounds beat one long one\n"
            "while the labels are still moving.")
        layout.addRow("Epochs:", self.epochs_spinbox)

        self.patience_spinbox = QSpinBox()
        self.patience_spinbox.setRange(1, 1000)
        self.patience_spinbox.setValue(TRAINING_DEFAULTS['patience'])
        self.patience_spinbox.setToolTip(
            "Number of epochs with no improvement after which training stops.\n"
            "Keep it below Epochs or it can never fire.")
        layout.addRow("Patience:", self.patience_spinbox)

        self.imgsz_spinbox = QSpinBox()
        self.imgsz_spinbox.setRange(16, 4096)
        self.imgsz_spinbox.setSingleStep(32)
        self.imgsz_spinbox.setValue(640)
        self.imgsz_spinbox.setToolTip(
            "Input image size for the neural network, in pixels. Must be a multiple\n"
            "of 32. Larger sizes improve accuracy but use more GPU memory.\n"
            "Images are resized to this before the model sees them, so small objects\n"
            "in large images may be lost - the Training Data panel warns when that\n"
            "looks likely.")
        layout.addRow("Image Size:", self.imgsz_spinbox)

        self.batch_spinbox = QSpinBox()
        self.batch_spinbox.setRange(1, 1024)
        self.batch_spinbox.setValue(4)
        self.batch_spinbox.setToolTip(
            "Number of images to process in each batch.\n"
            "Lower this first if a round runs out of memory - it offers to halve it\n"
            "for you when that happens.")
        layout.addRow("Batch Size:", self.batch_spinbox)

        self.single_class_combo = bool_combo(
            TRAINING_DEFAULTS['single_cls'],
            "If True, treat all objects as a single class (presence/absence).\n"
            "If False, distinguish between the labels you included.")
        layout.addRow("Single Class:", self.single_class_combo)

        self.mask_ratio_spinbox = QSpinBox()
        self.mask_ratio_spinbox.setRange(1, 32)
        self.mask_ratio_spinbox.setValue(TRAINING_DEFAULTS['mask_ratio'])
        self.mask_ratio_spinbox.setToolTip(
            "Downsample ratio for segmentation masks during training\n"
            "(1 is native resolution, 4 is a quarter of it). Segmentation only.")
        layout.addRow("Mask Ratio:", self.mask_ratio_spinbox)

        self.weighted_combo = bool_combo(
            TRAINING_DEFAULTS['weighted'],
            "Weighted sampling, to balance an uneven label distribution.\n"
            "Off by default: it repeats the few images of a rare class many times\n"
            "per epoch, which can cost overall accuracy.")
        layout.addRow("Weighted Sampling:", self.weighted_combo)

        self.freeze_layers_spinbox = QDoubleSpinBox()
        self.freeze_layers_spinbox.setRange(0.0, 1.0)
        self.freeze_layers_spinbox.setSingleStep(0.01)
        self.freeze_layers_spinbox.setValue(TRAINING_DEFAULTS['freeze_layers'])
        self.freeze_layers_spinbox.setToolTip(
            "Fraction of encoder layers to freeze for transfer learning.\n"
            "0.0 trains everything, 0.5 freezes the bottom half, 1.0 freezes all.\n"
            "A DINOv2 backbone is always frozen, so this is ignored for it.\n"
            "Worth raising when a round has very few annotations to learn from.")
        layout.addRow("Freeze Layers:", self.freeze_layers_spinbox)

        self.dropout_spinbox = QDoubleSpinBox()
        self.dropout_spinbox.setRange(0.0, 1.0)
        self.dropout_spinbox.setSingleStep(0.05)
        self.dropout_spinbox.setValue(TRAINING_DEFAULTS['dropout'])
        self.dropout_spinbox.setToolTip(
            "Dropout rate for regularisation. Higher values reduce overfitting but\n"
            "may underfit on small datasets. Try 0.2-0.5 if rounds overfit.")
        layout.addRow("Dropout:", self.dropout_spinbox)

        self.optimizer_combo = QComboBox()
        self.optimizer_combo.addItems(OPTIMIZERS)
        self.optimizer_combo.setCurrentText(TRAINING_DEFAULTS['optimizer'])
        self.optimizer_combo.setToolTip(
            "Optimisation algorithm for gradient descent.\n"
            "'auto' picks one for the model; AdamW is a reasonable manual choice.")
        layout.addRow("Optimizer:", self.optimizer_combo)

        self.workers_spinbox = QSpinBox()
        self.workers_spinbox.setRange(0, 64)
        self.workers_spinbox.setValue(TRAINING_DEFAULTS['workers'])
        self.workers_spinbox.setEnabled(False)
        self.workers_spinbox.setToolTip(
            "Fixed at 0 for in-place training, and not a preference.\n"
            "The dataset reads its labels from a class attribute in this process. A\n"
            "DataLoader worker is a separate process - spawned, not forked, on\n"
            "Windows - so it would start with an empty registry and the round would\n"
            "train on nothing, without erroring.\n"
            "Export a dataset and use Train Model if you need parallel loading.")
        layout.addRow("Workers:", self.workers_spinbox)

        self.cache_combo = QComboBox()
        for text, value, tooltip in CACHE_OPTIONS:
            self.cache_combo.addItem(text, value)
            self.cache_combo.setItemData(self.cache_combo.count() - 1, tooltip, Qt.ToolTipRole)
        self.cache_combo.setCurrentIndex(0)
        self.cache_combo.setToolTip(
            "Ultralytics cache mode. False disables caching, True/ram caches decoded\n"
            "images to RAM, disk caches them to storage.")
        layout.addRow("Cache:", self.cache_combo)

        self.save_combo = bool_combo(
            TRAINING_DEFAULTS['save'],
            "Save checkpoints during training.\n"
            "The round needs this: the saved weights are what warm start, prediction and\n"
            "Deploy all read. Set to False and a round trains and then produces nothing.")
        layout.addRow("Save:", self.save_combo)

        self.save_period_spinbox = QSpinBox()
        self.save_period_spinbox.setRange(-1, 1000)
        self.save_period_spinbox.setValue(TRAINING_DEFAULTS['save_period'])
        self.save_period_spinbox.setToolTip(
            "Save a checkpoint every N epochs. -1 keeps only best and last, which is\n"
            "what the round reads and all it needs.")
        layout.addRow("Save Period:", self.save_period_spinbox)

        self.val_combo = bool_combo(
            TRAINING_DEFAULTS['val'],
            "Validate after each epoch.\n"
            "Turning this off leaves the Rounds table with no mAP to report, so the\n"
            "session can no longer answer whether the model is still improving.")
        layout.addRow("Validation:", self.val_combo)

        self.verbose_combo = bool_combo(
            TRAINING_DEFAULTS['verbose'],
            "Detailed training logs on the console. The per-epoch line in the Session\n"
            "tab comes from the callbacks either way.")
        layout.addRow("Verbose:", self.verbose_combo)

        return group_box

    def create_thresholds_group(self):
        """The application-wide thresholds, set here instead of elsewhere.

        Shared with the rest of the application rather than kept as a second
        copy, so the two cannot disagree. Area is shown because it silently
        filters this dialog's predictions too -- a round that adds nothing when
        the area bounds exclude every detection should not be a mystery.
        """
        self.thresholds_widget = ThresholdsWidget(
            self.main_window,
            show_uncertainty=True,
            show_iou=True,
            show_area=True,
            title="Thresholds",
            parent=self)
        return self.thresholds_widget

    def create_round_group(self):
        """What happens after training finishes."""
        group_box = QGroupBox("After Training")
        layout = QFormLayout()

        self.predict_combo = bool_combo(
            True,
            "Run the freshly trained model on un-reviewed images so the next round of\n"
            "review is waiting for you when training finishes.")
        predict_row = QHBoxLayout()
        predict_row.addWidget(self.predict_combo, 1)
        layout.addRow("Predict:", predict_row)

        # Beside Predict, since a row of its own made the dialog taller. Boxes
        # only: a segmentation model's outline is its own statement about where the
        # object ends, and SAM's in its place has not been tried.
        self.fit_combo = None
        if self.task == 'detect':
            self.fit_combo = bool_combo(
                False,
                "Let SAM redraw each new prediction's box around the object inside it,\n"
                "before you see it. Less to correct by hand, and tighter boxes for the\n"
                "next round to learn from.\n"
                "A box SAM cannot fit, or is unsure of, stays as the model drew it.\n\n"
                "Load a model in the SAM Deploy Predictor to use this. It stays on the GPU\n"
                "while rounds train.")
            self.fit_label = QLabel("Fit Boxes:")
            predict_row.addWidget(self.fit_label)
            predict_row.addWidget(self.fit_combo, 1)

        self.look_in_combo = QComboBox()
        self.look_in_combo.addItem("This Project", None)
        self.look_in_combo.setToolTip(
            "Where a round looks for images to predict on.\n"
            "This Project: every image you have not finished with. Images carrying\n"
            "predictions you have not reviewed are skipped, and so are images marked\n"
            "negative or complete and the image open on the canvas.\n"
            "A folder: the images in it and its subfolders. Only the ones picked are\n"
            "imported, and images the project already has are left out.\n"
            "Annotations stored with these images are not read. To add them, use Import\n"
            "Dataset with \"Only images already in the project\", then Re-run Predictions.")
        self.look_in_combo.currentIndexChanged.connect(self.update_budget_range)
        self.look_in_button = QPushButton("Browse...")
        self.look_in_button.setToolTip("Look in a folder of images instead of in this project.")
        self.look_in_button.clicked.connect(self.browse_look_in)
        look_in_row = QHBoxLayout()
        look_in_row.addWidget(self.look_in_combo, 1)
        look_in_row.addWidget(self.look_in_button)
        layout.addRow("Look In:", look_in_row)

        self.pick_combo = QComboBox()
        self.pick_combo.addItems([PICK_CONFIDENT, PICK_UNCERTAIN, PICK_RANDOM])
        self.pick_combo.setToolTip(
            "Which images to bring back, once the model has looked at them.\n"
            "Most Confident: the most finds the model is sure of. The quickest to review.\n"
            "Least Certain: the most finds the model is in doubt about. Correcting those\n"
            "teaches it the most.\n"
            "Random: any images, without looking first.\n"
            "The first two pass over near-copies of an image already picked, and draw one\n"
            "image in ten by chance to show you what the model cannot find yet.")
        layout.addRow("Pick:", self.pick_combo)

        self.budget_spinbox = QSpinBox()
        # The ceiling is the number of images in the project, set by
        # update_budget_range whenever the project is recounted: a budget larger
        # than the project is a number that cannot mean anything, and the point
        # of a maximum is to say what the largest useful answer is.
        self.budget_spinbox.setRange(1, MAX_BUDGET)
        self.budget_spinbox.setValue(10)
        self.budget_spinbox.setToolTip(
            "How many images to bring back for review, at most.\n"
            "Fewer come back when the model finds something new on fewer images.\n"
            f"The model looks at up to {SCAN_IMAGES} images to choose from, or {SCAN_PER_PICK} times the\n"
            "budget if that is more, drawn at random when there are more than that.\n"
            "In this project, capped at the number of images it holds.")
        layout.addRow("Image Budget:", self.budget_spinbox)

        self.auto_train_combo = bool_combo(
            False,
            "Start the next round on its own once every included label has gained\n"
            "the number of newly confirmed annotations below.\n"
            "If a round is already training when that happens, nothing is\n"
            "interrupted - the next round starts when this one finishes, and trains\n"
            "on everything confirmed by then.")
        layout.addRow("Auto Train:", self.auto_train_combo)

        self.auto_train_spinbox = QSpinBox()
        self.auto_train_spinbox.setRange(1, 100000)
        self.auto_train_spinbox.setValue(AUTO_TRAIN_PER_LABEL)
        self.auto_train_spinbox.setToolTip(
            "How many newly confirmed annotations each included label needs before\n"
            "the next round starts by itself. Counted from the last round, so\n"
            "confirming a hundred more of every label starts another one.\n"
            "A rare label can hold this up; the Training Data panel says which, and\n"
            "Train Round is always available regardless.")
        layout.addRow("New Per Label:", self.auto_train_spinbox)

        group_box.setLayout(layout)
        return group_box

    def create_callout(self):
        """The one sentence telling the user what to do, given its own surface.

        It was the last line of a five-part panel, in the same weight and colour
        as everything above it, which is a poor place for the only text on the
        tab that asks for an action.
        """
        frame = QFrame()
        frame.setObjectName("ALCallout")
        frame.setStyleSheet(callout_style(STATE_IDLE))

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(app_theme.scale_int(12), app_theme.scale_int(10),
                                  app_theme.scale_int(12), app_theme.scale_int(10))
        layout.setSpacing(app_theme.scale_int(12))

        # The glyph sits in a tinted disc of a fixed size, so the panel keeps the
        # same shape whichever state it is in: an emoji and a geometric circle
        # are different widths, and the text used to shift sideways every time a
        # round changed state.
        self.callout_icon = QLabel("")
        self.callout_icon.setObjectName("ALCalloutIcon")
        icon_font = self.callout_icon.font()
        icon_font.setPointSize(icon_font.pointSize() + 4)
        self.callout_icon.setFont(icon_font)
        self.callout_icon.setAlignment(Qt.AlignCenter)
        self.callout_icon.setFixedSize(app_theme.scale_int(30), app_theme.scale_int(30))
        layout.addWidget(self.callout_icon, 0, Qt.AlignTop)

        text_column = QVBoxLayout()
        text_column.setSpacing(app_theme.scale_int(4))

        # The heading and the state pill share a row: the pill names the colour
        # the whole panel is wearing, and it belongs beside what it qualifies.
        heading_row = QHBoxLayout()
        heading_row.setSpacing(app_theme.scale_int(8))

        self.headline_label = QLabel("")
        headline_font = self.headline_label.font()
        headline_font.setBold(True)
        headline_font.setPointSize(headline_font.pointSize() + 2)
        self.headline_label.setFont(headline_font)
        self.headline_label.setWordWrap(True)
        heading_row.addWidget(self.headline_label, 1)

        self.state_pill = QLabel("")
        self.state_pill.setObjectName("ALStatePill")
        pill_font = self.state_pill.font()
        pill_font.setPointSize(max(6, pill_font.pointSize() - 1))
        self.state_pill.setFont(pill_font)
        self.state_pill.setAlignment(Qt.AlignCenter)
        heading_row.addWidget(self.state_pill, 0, Qt.AlignTop)

        text_column.addLayout(heading_row)

        self.next_step_label = QLabel("")
        self.next_step_label.setWordWrap(True)
        self.next_step_label.setTextFormat(Qt.RichText)
        self.next_step_label.setStyleSheet(
            f"color: {app_theme.TEXT_SECONDARY_COLOR.name()};")
        text_column.addWidget(self.next_step_label)

        layout.addLayout(text_column, 1)
        self.callout_frame = frame
        return frame

    def create_review_group(self):
        """The round's numbers, and the four keys of the review pass.

        This absorbed the old Next Step panel, and most of what used to be here
        went with the bulk buttons. The reason is that the rest of the
        application already does the work: the Image Window is filtered to Needs
        Review, the Annotation Viewer lists what is waiting, and the canvas draws
        unverified annotations with a black outline. Duplicating any of that in
        a dialog was building a second, worse version of a window the user
        already has open.

        What was missing was a way to walk the queue one annotation at a time
        without hunting for the next one, and to say the two things a person
        actually says about a prediction: it is right, or it needs a decision
        later.
        """
        group_box = QGroupBox("Review")
        layout = QVBoxLayout()
        layout.setSpacing(app_theme.scale_int(8))

        # The queue count leads the group rather than sitting between the tiles
        # and the buttons. It is the sentence that says how much work is left,
        # and a caption floating in the middle of a group of controls is read as
        # belonging to whichever control it happens to be nearest.
        layout.addWidget(self.create_review_header())

        self.stat_values = {}
        tiles = QHBoxLayout()
        tiles.setSpacing(app_theme.scale_int(6))
        for key, title, tooltip in STAT_TILES:
            frame, value_label = self.stat_tile(title, tooltip)
            self.stat_values[key] = value_label
            tiles.addWidget(frame, 1)
        layout.addLayout(tiles)

        # Training is the longest part of a round and used to report nothing at
        # all: the button read "Training round 1..." for several minutes while
        # the worker was already emitting per-epoch losses that nobody had
        # connected. Silence for that long reads as a hang.
        self.epoch_bar = QProgressBar()
        self.epoch_bar.setTextVisible(False)
        self.epoch_bar.setFixedHeight(app_theme.scale_int(6))
        self.epoch_bar.setVisible(False)
        layout.addWidget(self.epoch_bar)

        self.progress_label = QLabel("")
        self.progress_label.setWordWrap(True)
        self.progress_label.setStyleSheet(
            f"color: {app_theme.TEXT_SECONDARY_COLOR.name()};")
        self.progress_label.setVisible(False)
        layout.addWidget(self.progress_label)

        # The next four keys are in the order a hand moves along them. Previous and Next
        # walk the queue; the two in the middle are the only two answers a
        # person gives to a prediction.
        button_layout = QHBoxLayout()

        # First, because it is where to start when the queue is long. It opens
        # the Gallery, so the four keys after it are not needed for it.
        self.sample_button = QPushButton("Review Sample")
        self.sample_button.setToolTip(
            f"Show about {SAMPLE_SIZE} waiting predictions in the Gallery: some of every confidence,\n"
            "from as many images as possible. Select them there, then:\n"
            "Right: Ctrl+Space\n"
            "Wrong: Delete\n"
            "Cannot tell: Mark as Review\n"
            "Press it again for more. The ones you have not answered yet stay in.\n\n"
            "Your answers also set the confidence for Train on Predictions, when that is on Auto.")
        self.sample_button.clicked.connect(self.open_review_sample)
        button_layout.addWidget(self.sample_button)

        separator = QFrame()
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        button_layout.addWidget(separator)

        self.previous_button = QPushButton("Previous")
        self.previous_button.setToolTip(
            "Go to the previous annotation still awaiting review, wherever it is.\n"
            "Opens its image if that is not the one already open.")
        self.previous_button.clicked.connect(lambda: self.step_review(-1))
        button_layout.addWidget(self.previous_button)

        self.mark_review_button = QPushButton("Mark as Review")
        self.mark_review_button.setToolTip(
            "You cannot say what this is yet. Relabels it Review, which takes it out\n"
            "of the queue without training on it - the Review label is excluded from\n"
            "every round - and moves to the next one waiting.")
        self.mark_review_button.clicked.connect(self.review_current_annotation)
        button_layout.addWidget(self.mark_review_button)

        self.verify_button = QPushButton("Mark Verified")
        self.verify_button.setToolTip(
            "The model was right. Confirms the prediction, which is what makes it\n"
            "training data for the next round, and moves to the next one waiting.")
        self.verify_button.setStyleSheet(PRIMARY_BUTTON_STYLE)
        self.verify_button.clicked.connect(self.verify_current_annotation)
        button_layout.addWidget(self.verify_button)

        self.next_button = QPushButton("Next")
        self.next_button.setToolTip(
            "Go to the next annotation still awaiting review, leaving this one alone.\n"
            "Opens its image if that is not the one already open.")
        self.next_button.clicked.connect(lambda: self.step_review(1))
        button_layout.addWidget(self.next_button)

        # Past a separator because these answer for a whole image rather than
        # for the annotation the four keys are on, and stay enabled when the
        # queue is empty. The one place an image is marked: the Rasters Window
        # only shows the marks and filters by them.
        separator = QFrame()
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        button_layout.addWidget(separator)

        self.mark_negative_button = QPushButton("Mark Negative")
        self.mark_negative_button.setToolTip(
            "Mark the images highlighted in the Rasters Window negative (or the open\n"
            "image, if none are highlighted). They train as background and rounds do\n"
            "not predict on them. Images with annotations of this task are skipped.\n"
            "Only mark images you have looked at: an image nobody has annotated yet\n"
            "is not empty, and training it as empty teaches the model to miss what is\n"
            "there.")
        self.mark_negative_button.clicked.connect(self.mark_images_negative)
        button_layout.addWidget(self.mark_negative_button)

        self.mark_complete_button = QPushButton("Mark Complete")
        self.mark_complete_button.setToolTip(
            f"Say that every object on the image is {self.drawn_word()}. Marks the images\n"
            "highlighted in the Rasters Window (or the open image, if none are highlighted).\n"
            "Whatever is left on it then counts as real background, even with PU Dataset\n"
            "on, and rounds do not predict on it.\n"
            f"Once {MIN_COMPLETE_VAL} validation images are complete, rounds are scored on those alone.\n"
            "Filter the Rasters Window by Validation to find them.")
        self.mark_complete_button.clicked.connect(self.mark_images_complete)
        button_layout.addWidget(self.mark_complete_button)

        self.unmark_button = QPushButton("Unmark")
        self.unmark_button.setToolTip(
            "Take the negative or complete mark off the highlighted images (or the\n"
            "open image, if none are highlighted). Also offers to forget the predictions\n"
            "you deleted there, so rounds can propose them again.")
        self.unmark_button.clicked.connect(self.unmark_images)
        button_layout.addWidget(self.unmark_button)

        layout.addLayout(button_layout)

        group_box.setLayout(layout)
        return group_box

    def begin_status_reporting(self):
        """Take the status bar over for as long as the session is open.

        Posted with no timeout, so it stands until something replaces it, and
        re-posted whenever the bar falls empty. A timed message from a tool
        replaces the session's line and then clears the bar rather than
        restoring what it interrupted -- so without the repost the loop went
        quiet every time the mouse touched anything.
        """
        if self._reporting:
            return
        try:
            self.main_window.status_bar.messageChanged.connect(self.on_status_cleared)
        except (AttributeError, TypeError):
            return
        self._reporting = True
        self.post_status()

    def end_status_reporting(self):
        """Give the status bar back, taking the session's line with it."""
        if not self._reporting:
            return
        self._reporting = False
        try:
            self.main_window.status_bar.messageChanged.disconnect(self.on_status_cleared)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            if self.main_window.status_bar.currentMessage() == self._posted:
                self.main_window.status_bar.clearMessage()
        except Exception:
            pass

    def on_status_cleared(self, message):
        """Put the session's line back when somebody else's expires.

        Only into an empty bar: while another message is up it stands, so this
        fills gaps rather than fighting for the space.
        """
        if message or not self._reporting or self._reposting:
            return
        self._reposting = True
        try:
            self.post_status()
        finally:
            self._reposting = False

    def post_status(self, activity=None):
        """Put everything the session has to say on the status bar, as one line.

        ``activity`` is what is happening right now in the words of whoever
        knows -- an epoch line, a prediction count, a failure. It is held rather
        than only posted, since the line is rebuilt on every recount.
        """
        if activity is not None:
            self._activity = activity.replace("Active Learning: ", "").strip()
        if not self._reporting:
            return
        self._posted = self.status_line()
        try:
            self.main_window.status_bar.showMessage(self._posted)
        except Exception:
            pass

    def status_line(self):
        """The whole session in one line: state, what is happening, what is left.

        Ordered by what a person interrupts themselves to read: which session
        this is, what state it is in, what it is doing, how much is waiting, and
        how much more confirming it takes before the next round.
        """
        # No state glyph here. The callout wears one because it has a panel to
        # colour; a status bar is a line of text, and an emoji in it renders at
        # whatever size and colour the platform feels like.
        task = TASK_LABELS.get(self.task, self.task)
        segments = ["Active Learning: %s" % task]

        headline = self.headline_label.text() if hasattr(self, 'headline_label') else ""
        if headline:
            segments.append(headline)
        if self._activity:
            segments.append(self._activity)

        total = self.awaiting.get('total', 0)
        images = self.awaiting.get('images', 0)
        plural = "image" if images == 1 else "images"
        confirmed = ("%d verified" % self._verified_total) if self._verified_total else ""
        if total:
            waiting = "%d awaiting review on %d %s" % (total, images, plural)
        else:
            waiting = "nothing awaiting review"
        segments.append(", ".join(part for part in (confirmed, waiting) if part))

        # Mid-round the trigger is about the round after this one, which is one
        # thing too many to say while epochs are going past.
        if not self.busy:
            note = self.next_round_note()
            if note:
                segments.append(note)

        return " · ".join(segments)

    @property
    def busy(self):
        """Whether a round is starting or training, or a search for images is running."""
        return self.worker is not None or self.scan is not None or self._checking

    def next_round_note(self):
        """How much more confirmed work it takes before the next round.

        The one number a person in the middle of a review pass actually wants,
        and until now it existed only inside the dialog's guidance sentence --
        which is behind whatever window they are annotating in.
        """
        shortfall = getattr(self, '_auto_shortfall', None)
        auto = (getattr(self, 'auto_train_combo', None) is not None
                and self.auto_train_combo.currentText() == "True")
        if not shortfall:
            return "auto training next round" if auto else "ready to train"

        short = sorted(shortfall.items(), key=lambda item: -item[1])[:2]
        listed = ", ".join("%d %s" % (count, code) for code, count in short)
        if len(shortfall) > len(short):
            rest = len(shortfall) - len(short)
            listed += ", +%d label%s" % (rest, "" if rest == 1 else "s")
        return ("auto train in %s" % listed) if auto else ("next round wants %s" % listed)

    def create_review_header(self):
        """The queue count, at the top of the Review group and on its own surface.

        Three parts, left to right: what the band is, how much is waiting, and
        where in the queue the open annotation sits. The position used to be a
        parenthetical at the end of the same sentence, which is the least
        readable place to put the one number that changes on every key press.
        """
        frame = QFrame()
        frame.setObjectName("ALReviewHeader")
        frame.setStyleSheet(REVIEW_HEADER_STYLE)

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(app_theme.scale_int(10), app_theme.scale_int(6),
                                  app_theme.scale_int(10), app_theme.scale_int(6))
        layout.setSpacing(app_theme.scale_int(10))

        eyebrow = QLabel("REVIEW QUEUE")
        eyebrow.setObjectName("ALReviewEyebrow")
        eyebrow_font = eyebrow.font()
        eyebrow_font.setPointSize(max(6, eyebrow_font.pointSize() - 1))
        eyebrow_font.setBold(True)
        # Tracked out, the way a small-caps label is set. QSS has no
        # letter-spacing, so it has to come off the font.
        eyebrow_font.setLetterSpacing(QFont.PercentageSpacing, 112)
        eyebrow.setFont(eyebrow_font)
        eyebrow.setStyleSheet(REVIEW_EYEBROW_STYLE)
        layout.addWidget(eyebrow, 0)

        self.queue_label = QLabel("")
        self.queue_label.setWordWrap(True)
        queue_font = self.queue_label.font()
        queue_font.setBold(True)
        self.queue_label.setFont(queue_font)
        self.queue_label.setStyleSheet(f"color: {app_theme.TEXT_PRIMARY_COLOR.name()};")
        layout.addWidget(self.queue_label, 1)

        self.position_label = QLabel("")
        self.position_label.setObjectName("ALReviewPosition")
        self.position_label.setAlignment(Qt.AlignCenter)
        self.position_label.setToolTip(
            "Where the selected annotation sits in the queue Previous and Next walk.")
        self.position_label.setStyleSheet(review_position_style(False))
        layout.addWidget(self.position_label, 0)

        return frame

    def rerun_images(self, budget):
        """The images a Re-run predicts on again, at the budget now on the Setup tab.

        The last pass's images, since re-running is mostly about seeing them again
        at a moved threshold. A lowered budget trims from the end, which is the
        least valuable end: the picks are in order, best first.

        None of them when Look In or Pick has changed since: that asks for other
        images, and these keep the predictions they have.
        """
        if self.last_source != self.image_source():
            return []
        # An image marked since the last round is not predicted on again, any
        # more than a round would pick it.
        raster_manager = self.image_window.raster_manager
        return [path for path in self.last_predicted_images
                if raster_manager.has_image_path(path) and self.image_mark(path) is None][:budget]

    def rerun_predictions(self):
        """Predict again over the last round's images at the current thresholds.

        The thresholds live on the Setup tab and are read at prediction time, so
        moving them after a round has run changes nothing that is already on
        screen. This is the button that makes them mean something without paying
        for another round of training.

        Look In, Pick and the Image Budget are read here too. Whatever the last
        images leave of the budget goes on looking for more, so a raised budget
        reaches further on the very next press, and so does a lowered threshold
        after a round that found little.
        """
        if self.busy:
            QMessageBox.information(self, "Round Running",
                                    "Wait for the round to finish first.")
            return
        if not self.last_model_path or not os.path.isfile(self.last_model_path):
            QMessageBox.information(self, "No Model Yet",
                                    "No round has produced a model to predict with.")
            return

        budget = self.budget_spinbox.value()
        keep = self.rerun_images(budget)
        more = budget - len(keep)

        jobs = []
        if keep:
            jobs.append(f"predict again on the last {plural(len(keep), 'image')}")
        if more:
            where = self.look_in_combo.currentText() if self.look_in_combo.currentData() else "this project"
            jobs.append(f"look for up to {plural(more, 'more image' if keep else 'image')} in {where}")
        question = " and ".join(jobs)
        question = (f"{question[0].upper()}{question[1:]}, at an uncertainty threshold "
                    f"of {self.main_window.get_uncertainty_thresh():.2f}?")
        if keep:
            stale = sum(len(self.unverified_annotations(path)) for path in keep)
            question += (f"\n\n{plural(stale, 'unreviewed prediction')} on the last images will be "
                         f"replaced. Anything you have confirmed is left alone.")

        reply = QMessageBox.question(self, "Re-run Predictions", question,
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if reply == QMessageBox.Yes:
            self.find_images(self.last_model_path, more, keep=keep, include_current=True)

    @staticmethod
    def stat_tile(title, tooltip):
        """One number with a caption. Returns (frame, value label)."""
        frame = QFrame()
        frame.setObjectName("ALStatTile")
        frame.setStyleSheet(STAT_TILE_STYLE)
        frame.setToolTip(tooltip)

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(app_theme.scale_int(6), app_theme.scale_int(4),
                                  app_theme.scale_int(6), app_theme.scale_int(4))
        layout.setSpacing(0)

        value_label = QLabel(BLANK_STAT)
        value_font = value_label.font()
        value_font.setBold(True)
        value_font.setPointSize(value_font.pointSize() + 2)
        value_label.setFont(value_font)
        value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(value_label)

        caption = QLabel(title)
        caption.setAlignment(Qt.AlignCenter)
        caption_font = caption.font()
        caption_font.setPointSize(max(6, caption_font.pointSize() - 1))
        caption.setFont(caption_font)
        caption.setStyleSheet(f"color: {app_theme.TEXT_MUTED_COLOR.name()};")
        layout.addWidget(caption)

        return frame, value_label

    def create_history_group(self):
        """The per-round record."""
        group_box = QGroupBox("Rounds")
        layout = QVBoxLayout()

        self.history_table = QTableWidget(0, len(HISTORY_HEADERS))
        self.history_table.setHorizontalHeaderLabels(HISTORY_HEADERS)
        self.history_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.history_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setToolTip(
            "Whether the model is still improving is the question that decides when to stop.\n"
            "A round that adds annotations but not accuracy is telling you something.\n"
            "Change is measured against the previous round, and is the column worth\n"
            "reading: an absolute mAP says little without one to compare it to.\n"
            "Rounds trained on different label sets are not comparable, and say so.\n"
            "Annotations reads 120 + 45 when a round also trained on 45 predictions.\n"
            "Rounds tagged PU, complete (scored on complete validation images alone) or\n"
            "last epoch are compared only with rounds carrying the same tags. An average\n"
            "counts as a last epoch.")
        header = self.history_table.horizontalHeader()
        for index in range(len(HISTORY_HEADERS)):
            header.setSectionResizeMode(index, QHeaderView.Stretch)
        # The longest header, cut off when it only gets an equal share
        header.setSectionResizeMode(HISTORY_HEADERS.index("Train Images"), QHeaderView.ResizeToContents)
        # Its tags are what say which rounds are comparable
        header.setSectionResizeMode(HIST_ROUND, QHeaderView.ResizeToContents)
        layout.addWidget(self.history_table)

        group_box.setLayout(layout)
        return group_box

    def setup_buttons_layout(self):
        """The ready line and the action row, outside the tabs so they never go out of reach."""
        self.ready_label = QLabel()
        self.layout.addWidget(self.ready_label)
        self.show_readiness(False)

        button_layout = QHBoxLayout()

        # On the left, away from Train: it undoes a session rather than
        # advancing one, and a destructive action next to the one the user
        # presses every few minutes is a misclick waiting to happen.
        self.new_session_button = QPushButton("New Session")
        self.new_session_button.setToolTip(
            "Forget this session's rounds and start over.\n"
            "The round history and the best model are discarded. Your annotations\n"
            "and the images you marked negative or complete are untouched.\n"
            "Also where round folders left on disk can be cleared out.")
        self.new_session_button.clicked.connect(self.new_session)
        button_layout.addWidget(self.new_session_button)

        # Beside New Session because they are the two ends of the same decision:
        # rounds are written to a cache that prunes itself and that New Session
        # offers to empty, so this is how anything leaves a session at all.
        self.save_session_button = QPushButton("Save Session")
        self.save_session_button.setToolTip(
            "Copy the best model and its round's results into a folder you choose.\n"
            "Each save gets its own timestamped subfolder, so the same destination\n"
            "can collect every session without them running together.\n"
            "Rounds are kept in a cache that prunes older weights on its own, so\n"
            "this is how a session's model becomes something you keep.")
        self.save_session_button.clicked.connect(self.save_session)
        self.save_session_button.setEnabled(False)
        button_layout.addWidget(self.save_session_button)

        button_layout.addStretch()

        # Both actions in the bottom-right corner, where a dialog's actions live.
        self.buttons = QDialogButtonBox(QDialogButtonBox.Close, self)

        # Re-run Predictions is a whole-session action, not a review control: it
        # acts on the last round's images rather than on the annotation in front
        # of you, and it belongs with Train and Stop rather than in the middle of
        # the keys the review pass walks with.
        self.rerun_button = QPushButton("Re-run Predictions")
        self.rerun_button.setToolTip(
            "Predict again over the same images with the current thresholds.\n"
            "The uncertainty, IoU and area thresholds decide what a round proposes,\n"
            "and changing them afterwards otherwise does nothing until the next\n"
            "round trains.\n"
            "Unreviewed predictions on those images are replaced, so raising the\n"
            "threshold removes what no longer qualifies rather than leaving it\n"
            "behind. Anything you have confirmed is untouched.\n"
            "Any Image Budget left over goes on looking for more images. After changing\n"
            "Look In or Pick, all of it does.")
        self.rerun_button.clicked.connect(self.rerun_predictions)
        self.rerun_button.setEnabled(False)
        self.buttons.addButton(self.rerun_button, QDialogButtonBox.ActionRole)

        # A round is minutes long. Abandoning one used to mean killing the
        # application, which also loses the round history.
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip(
            "End the running round after the current epoch. What has been trained so\n"
            "far is still saved, so a stopped round is a short round rather than a\n"
            "lost one.\n"
            "While a round looks for images, stop looking and pick from the ones seen\n"
            "so far.")
        self.stop_button.clicked.connect(self.stop_round)
        self.stop_button.setEnabled(False)
        self.buttons.addButton(self.stop_button, QDialogButtonBox.ActionRole)

        self.train_button = app_theme.mark_primary(QPushButton("Train Round"))
        self.train_button.setToolTip("Train on the verified annotations, then predict if enabled.")
        self.train_button.clicked.connect(self.start_round)
        self.train_button.setEnabled(False)
        self.buttons.addButton(self.train_button, QDialogButtonBox.ActionRole)
        self.buttons.rejected.connect(self.reject)
        button_layout.addWidget(self.buttons)

        self.layout.addLayout(button_layout)

    def load_models(self):
        """Offer the same model families the Train Model dialog does.

        Where PU is offered, the families it can run come first and the ones it
        refuses come last, marked, along with each of their models. Nothing is
        removed. PU is one setting, not a requirement of the
        dialog, and the Model box is editable while Browse adds to it, so a
        hidden family would still be reachable by typing or browsing. Ordering
        plus a label says the same thing without taking the model away, and
        without this dialog keeping its own model list to drift against the
        shared one.
        """
        families = model_families(self.task)
        mark = None

        # Only a task with a PU trainer offers PU at all, so only those get
        # reordered -- elsewhere the suffix would mark models for a control the
        # dialog never shows.
        if self.task in PU_TRAINERS:
            def refused(model):
                return not pu_supported_model(model)[0]

            def mark(model):
                return PU_SUFFIX if refused(model) else ""

            capable = {f: ms for f, ms in families.items() if not all(refused(m) for m in ms)}
            families = {**capable, **{f: ms for f, ms in families.items() if f not in capable}}

        self.model_picker.set_families(families, default=default_model(self.task), mark=mark)

    def chosen_model(self):
        """The model name or path the dialog is set to, without the PU marker.

        The dropdown shows a refused model as "name  (no PU)". That text is for
        reading, never for passing on, so every caller goes through here instead
        of model_combo.currentText(). A typed or browsed path comes back as it
        was entered.
        """
        text = self.model_picker.current()

        # Pasted or typed with the marker still attached
        if text.endswith(PU_SUFFIX):
            return text[:-len(PU_SUFFIX)].strip()
        return text

    # ------------------------------------------------------------------
    # Reading the project
    # ------------------------------------------------------------------

    def runs_root(self):
        """Where this session's Ultralytics run directories go.

        The toolbox's cache folder (see paths.py), where the rest of the
        application keeps its generated data: the Explorer's embeddings and
        in-place training's scaffolding sit beside it. A session's rounds are
        the same kind of thing -- derived, rebuildable, and nothing a user
        opens by hand -- so they go there rather than in a `Data/` folder next
        to the project file. A session is ephemeral, so no round history is
        ever restored from disk; what one fixed place buys is one place to
        look, and one place to clear, whichever folder the application was
        launched from.
        """
        return cache_dir(RUNS_SUBDIR).as_posix()

    def cache_root(self):
        """Where the generated yaml and its empty split directories go."""
        return cache_dir(InPlaceTraining.CACHE_SUBDIR).as_posix()

    def showEvent(self, event):
        """Read the project and start reporting progress when opened."""
        super().showEvent(event)
        self.thresholds_widget.initialize_thresholds()
        self.update_fit_availability()
        self.begin_status_reporting()
        self.start_monitoring()
        self.refresh_dataset(quiet=False)

    def closeEvent(self, event):
        """Stop reporting progress when the dialog goes away.

        A running round is worth one question. The worker outlives the dialog
        either way -- it is a QThread with the patched dataset class installed --
        so closing does not stop it, and somebody who closes by reflex should
        know the round is still going rather than assume they cancelled it.
        """
        if self.busy:
            running = ("A round is still training. Closing this window does not stop it, and "
                       "the results will not be recorded." if self.worker is not None else
                       "The search for images is still running. Closing this window does not stop "
                       "it, and the images it picks will still be brought in.")
            reply = QMessageBox.question(
                self, "Round Still Running",
                f"{running}\n\nClose anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                event.ignore()
                return

        self.stop_monitoring()
        # The session keeps reporting from behind a closed dialog while a round
        # is still training. Closing does not stop the worker -- the question
        # above says so -- and the status bar is then its only surface.
        if not self.busy:
            self.end_status_reporting()
        super().closeEvent(event)

    def reject(self):
        self.stop_monitoring()
        if not self.busy:
            self.end_status_reporting()
        super().reject()

    def start_monitoring(self):
        """Report review progress to the status bar as annotations change.

        Connected to the manager's aggregate signals rather than to each
        annotation's verifiedChanged: a project can hold hundreds of thousands
        of annotations, and one connection each is not a reasonable price for a
        status line.
        """
        if self._monitoring:
            return
        manager = self.main_window.annotation_manager
        for signal in (manager.annotationsAdded, manager.annotationsRemoved,
                       manager.annotationLabelChanged, manager.annotationModified):
            try:
                signal.connect(self.schedule_status_update)
            except (TypeError, AttributeError):
                pass
        # The reviewed toggle is about whichever image is open, so it has to
        # follow the canvas rather than the annotations.
        try:
            self.image_window.imageSelected.connect(self.on_image_selected)
        except (TypeError, AttributeError):
            pass
        # Loading or unloading a SAM model happens in this one
        self.main_window.sam_deploy_predictor_dialog.finished.connect(self.update_fit_availability)
        self._monitoring = True
        self.update_status_message()

    def stop_monitoring(self):
        """Disconnect the status-bar reporting."""
        if not self._monitoring:
            return
        manager = self.main_window.annotation_manager
        for signal in (manager.annotationsAdded, manager.annotationsRemoved,
                       manager.annotationLabelChanged, manager.annotationModified):
            try:
                signal.disconnect(self.schedule_status_update)
            except (TypeError, RuntimeError):
                pass
        try:
            self.image_window.imageSelected.disconnect(self.on_image_selected)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            self.main_window.sam_deploy_predictor_dialog.finished.disconnect(self.update_fit_availability)
        except (TypeError, RuntimeError, AttributeError):
            pass
        self._monitoring = False

    def on_image_selected(self, *_args):
        """Follow the canvas: the queue position is about the open image."""
        self.update_review_controls()

    def schedule_status_update(self, *_args):
        """Coalesce a burst of annotation changes into one recount."""
        self._status_timer.start()

    def update_status_message(self):
        """Say how much review is left before another round is worth running.

        Phrased around the decision rather than as a bare countdown: what a
        person wants to know is whether there is enough new material to justify
        training again.

        The table is recounted here too. The dialog now sits open beside the
        canvas rather than in front of it, so its counts are being read while
        the project changes underneath them; a Refresh button that has to be
        remembered would leave them wrong most of the time. The pass is counts
        only -- records are built once per round -- and it is debounced, so a
        bulk relabel costs one recount rather than one per annotation.
        """
        if not self.busy:
            self.refresh_dataset()

        verified = 0
        for annotation in self.annotation_counts():
            if getattr(annotation, 'verified', True):
                verified += 1
        self._verified_total = verified

        # One line, rebuilt here and posted from update_next_step. Two separate
        # messages about the same session would take turns overwriting each
        # other, and whichever landed second would be the only one ever read.
        self.update_next_step()

    def annotation_counts(self):
        """Yield annotations relevant to this dialog's task."""
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        for annotation in self.annotation_window.annotations_dict.values():
            if isinstance(annotation, allowed_types):
                yield annotation

    def project_annotations(self):
        """Verified, labelled annotations for this task, grouped by image path.

        Only plain image rasters: a video frame is a virtual path the trainer
        cannot open, and an orthomosaic is one enormous sample that needs tiling
        before it means anything.
        """
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        raster_manager = self.image_window.raster_manager

        grouped = {}
        for annotation in self.annotation_window.annotations_dict.values():
            if not isinstance(annotation, allowed_types) or not self.is_decided(annotation):
                continue

            raster = raster_manager.get_raster(annotation.image_path)
            if raster is None or getattr(raster, 'raster_type', '') != 'ImageRaster':
                continue
            # Its extracted images carry the same pixels; training both counts them twice
            if has_active_set(raster):
                continue

            grouped.setdefault(annotation.image_path, []).append(annotation)

        return grouped

    def image_rasters(self):
        """Yield (image_path, raster) for the plain image rasters in the project.

        Video frames are virtual paths the trainer cannot open, and an
        orthomosaic is one enormous sample that means nothing without tiling.
        An image whose work areas are extracted is left out too: its extracted
        images stand in for it.
        """
        raster_manager = self.image_window.raster_manager
        for image_path in raster_manager.image_paths:
            raster = raster_manager.get_raster(image_path)
            if raster is None or getattr(raster, 'raster_type', '') != 'ImageRaster':
                continue
            if has_active_set(raster):
                continue
            yield image_path, raster

    @staticmethod
    def is_decided(annotation):
        """Whether a person has settled this annotation: confirmed, and not parked as Review."""
        return (getattr(annotation, 'verified', True) and annotation.label is not None
                and annotation.label.short_label_code != 'Review')

    def drawn_word(self):
        """What an annotated object is, in this task's words."""
        return "boxed" if self.task == 'detect' else "outlined"

    def image_mark(self, image_path):
        """This task's mark on an image: MARK_COMPLETE, MARK_NEGATIVE or None."""
        raster = self.image_window.raster_manager.get_raster(image_path)
        return raster.task_marks.get(self.task) if raster is not None else None

    def complete_images(self, grouped):
        """(complete, on hold): the images marked complete, by whether it counts.

        It counts while the image has annotations of this task and a person has
        settled every one. A prediction that lands on it later puts the mark on
        hold until it is confirmed or deleted, without losing it.
        """
        complete, on_hold = set(), set()
        for image_path, raster in self.image_rasters():
            if raster.task_marks.get(self.task) != MARK_COMPLETE:
                continue
            settled = len(grouped.get(image_path, []))
            counts = settled and settled == len(self.task_annotations(image_path))
            (complete if counts else on_hold).add(image_path)
        return complete, on_hold

    def complete_validation(self, val_paths, grouped, complete, negatives):
        """(how many are complete, the images to score on or None for all of them).

        With MIN_COMPLETE_VAL complete, the unfinished ones sit out. They are not
        moved to training: finished later, they would come back to be scored by a
        model that had learned from them. Only images carrying an included label
        count, since the rest produce no record to score.
        """
        excluded = self.unchecked_labels()
        count = sum(1 for path in val_paths if path in complete
                    and any(annotation.label.short_label_code not in excluded
                            for annotation in grouped[path]))
        if count < MIN_COMPLETE_VAL:
            return count, None
        return count, [path for path in val_paths if path in complete or path in negatives]

    def update_complete_note(self, val_complete, sitting_out, on_hold):
        """Say what rounds are scored on, once any image is marked complete."""
        train, val = self.complete_counts['train'], self.complete_counts['val']
        if not (train or val or on_hold):
            self.complete_label.setVisible(False)
            return

        note = f"Complete images: {train} training, {val} validation. "
        if val_complete:
            note += "Rounds are scored on the complete validation images alone"
            note += f", and {sitting_out} unfinished sit out." if sitting_out else "."
        else:
            note += (f"With {MIN_COMPLETE_VAL} complete validation images, rounds are scored on "
                     f"those alone.")
        if on_hold:
            note += (f" {on_hold} more marked complete still {'has' if on_hold == 1 else 'have'} "
                     f"something to review.")
        self.complete_label.setText(note)
        self.complete_label.setVisible(True)

    def negative_images(self, grouped):
        """Images marked negative that still have nothing of this task on them.

        The only unannotated images that train. An image nobody marked is left
        out rather than trained as empty, however long it has sat unannotated.
        """
        negatives = []
        for image_path, raster in self.image_rasters():
            if raster.task_marks.get(self.task) != MARK_NEGATIVE or image_path in grouped:
                continue
            # Anything of this task on the image means it is not empty, not
            # only what trains: a prediction still awaiting review, or one
            # parked as Review, says "something may be here". The mark stays,
            # so deleting them makes the image a negative again.
            if self.task_annotations(image_path):
                continue
            negatives.append(image_path)
        return negatives

    def task_annotations(self, image_path):
        """Every annotation of this task's types on one image, in any state."""
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        return [annotation for annotation in self.annotation_window.get_image_annotations(image_path)
                if isinstance(annotation, allowed_types)]

    def target_images(self):
        """(paths, description) for the mark buttons to act on.

        The rows highlighted in the Rasters Window, or the open image when none
        are. The description names which, since the confirmation must say it.
        """
        paths = list(self.image_window.table_model.get_highlighted_paths())
        if len(paths) == 1:
            return paths, f"the highlighted image ({os.path.basename(paths[0])})"
        if paths:
            return paths, f"{len(paths)} highlighted images"
        current = getattr(self.annotation_window, 'current_image_path', None)
        if current:
            return [current], f"the open image ({os.path.basename(current)})"
        return [], ""

    def set_marks(self, paths, mark):
        """Mark images for this task, or clear them with None, and recount."""
        for path in paths:
            self.image_window.table_model.set_task_mark(path, self.task, mark)
        self.refresh_dataset(quiet=False)

    def mark_images_negative(self):
        """Mark the target images negative: they train as background, and no
        round predicts on them."""
        paths, described = self.target_images()
        if not paths:
            QMessageBox.information(self, "Mark Negative",
                                    "Highlight images in the Rasters Window, or open one, first.")
            return

        raster_manager = self.image_window.raster_manager
        eligible, annotated, unsupported, already = [], 0, 0, 0
        for path in paths:
            raster = raster_manager.get_raster(path)
            if raster is None or getattr(raster, 'raster_type', '') != 'ImageRaster' or has_active_set(raster):
                unsupported += 1
            elif self.task_annotations(path):
                annotated += 1
            elif self.image_mark(path) == MARK_NEGATIVE:
                already += 1
            else:
                eligible.append(path)

        skipped = []
        if annotated:
            skipped.append(f"{annotated} with {TASK_LABELS[self.task].lower()} annotations "
                           f"on them (delete those first if they are all wrong)")
        if already:
            skipped.append(f"{already} already marked negative")
        if unsupported:
            skipped.append(f"{unsupported} video or orthomosaic")
        skipped_text = ("\n\nSkipped: " + "; ".join(skipped) + ".") if skipped else ""

        if not eligible:
            QMessageBox.information(self, "Mark Negative",
                                    f"Nothing to mark among {described}.{skipped_text}")
            return

        count = len(eligible)
        noun = described if len(paths) == 1 else f"{count} image{'s' if count != 1 else ''}"
        answer = QMessageBox.question(
            self, "Mark Negative",
            f"Mark {noun} negative for {TASK_LABELS[self.task]}?\n\n"
            f"They will train as background, teaching the model there is nothing to find "
            f"on them, and rounds will not predict on them. Only mark images you have "
            f"looked at: an image nobody has annotated yet is not empty.{skipped_text}",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return

        self.set_marks(eligible, MARK_NEGATIVE)
        self.show_status(f"Active Learning: {count} image{'s' if count != 1 else ''} "
                         f"marked negative.")

    def mark_images_complete(self):
        """Mark the target images complete: nothing of this task on them is unannotated."""
        paths, described = self.target_images()
        if not paths:
            QMessageBox.information(self, "Mark Complete",
                                    "Highlight images in the Rasters Window, or open one, first.")
            return

        raster_manager = self.image_window.raster_manager
        eligible, empty, unsettled, unsupported, already = [], 0, 0, 0, 0
        for path in paths:
            annotations = self.task_annotations(path)
            if round_split(path, raster_manager.get_raster(path)) is None:
                unsupported += 1
            elif not annotations:
                empty += 1
            elif not all(self.is_decided(annotation) for annotation in annotations):
                unsettled += 1
            elif self.image_mark(path) == MARK_COMPLETE:
                already += 1
            else:
                eligible.append(path)

        skipped = []
        if unsettled:
            skipped.append(f"{unsettled} with annotations still to review (confirm or delete "
                           f"those first)")
        if empty:
            skipped.append(f"{empty} with nothing {self.drawn_word()} (use Mark Negative if there "
                           f"is nothing to find)")
        if already:
            skipped.append(f"{already} already marked complete")
        if unsupported:
            skipped.append(f"{unsupported} that rounds cannot train on")
        skipped_text = ("\n\nSkipped: " + "; ".join(skipped) + ".") if skipped else ""

        if not eligible:
            QMessageBox.information(self, "Mark Complete",
                                    f"Did not mark {described} complete.{skipped_text}")
            return

        # Asked about anything but the image on screen, which the user has just
        # been working on and will mark one after another.
        count = len(eligible)
        if paths != [getattr(self.annotation_window, 'current_image_path', None)]:
            noun = described if len(paths) == 1 else f"{count} image{'s' if count != 1 else ''}"
            answer = QMessageBox.question(
                self, "Mark Complete",
                f"Mark {noun} complete for {TASK_LABELS[self.task]}?\n\n"
                f"Only do this when every object there is {self.drawn_word()}. Anything left "
                f"trains as background.{skipped_text}",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if answer != QMessageBox.Yes:
                return

        self.set_marks(eligible, MARK_COMPLETE)
        named = (os.path.basename(eligible[0]) if count == 1 else f"{count} images")
        self.show_status(f"Active Learning: {named} marked complete. So far: "
                         f"{self.complete_counts['train']} training, "
                         f"{self.complete_counts['val']} validation.")

    def unmark_images(self):
        """Take the negative or complete mark off the target images.

        Also the one way back from a bulk delete that was only meant to clear
        predictions, once it can no longer be undone.
        """
        paths, described = self.target_images()
        if not paths:
            QMessageBox.information(self, "Unmark",
                                    "Highlight images in the Rasters Window, or open one, first.")
            return

        rasters = [self.image_window.raster_manager.get_raster(path) for path in paths]
        rejecting = [raster for raster in rasters if raster is not None and raster.rejected_predictions]
        cleared = [path for path in paths if self.image_mark(path)]
        if not cleared and not rejecting:
            self.show_status(f"Active Learning: no mark on {described}.")
            return

        done = []
        if cleared:
            self.set_marks(cleared, None)
            named = (os.path.basename(cleared[0]) if len(cleared) == 1 else f"{len(cleared)} images")
            done.append(f"{named} no longer marked")
        if rejecting:
            count = sum(len(raster.rejected_predictions) for raster in rejecting)
            noun = f"{count} deleted prediction{'s' if count != 1 else ''}"
            answer = QMessageBox.question(
                self, "Unmark",
                f"Forget the {noun} on {described}?\n\nRounds can then propose them again.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer == QMessageBox.Yes:
                for raster in rejecting:
                    raster.rejected_predictions = {}
                done.append(f"{noun} forgotten")
        if done:
            self.show_status(f"Active Learning: {', '.join(done)}.")

    def awaiting_summary(self):
        """Everything about the review queue, from one walk of the annotations.

        Four surfaces read this queue -- the Awaiting column, the two stat tiles,
        the status line, and every count in the Review group -- and each used to
        walk the project for itself. One pass, and the answers travel together
        so they cannot disagree with each other on screen.

        `confidences` is what lets the bulk buttons say how many annotations they
        are about to touch before they are pressed, rather than in the
        confirmation dialog afterwards.
        """
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        current = getattr(self.annotation_window, 'current_image_path', None)

        per_label = {}
        images = set()
        confidences = []
        on_image = []

        for annotation in self.annotation_window.annotations_dict.values():
            if not isinstance(annotation, allowed_types):
                continue
            if getattr(annotation, 'verified', True):
                continue
            if annotation.label is None:
                continue

            code = annotation.label.short_label_code
            per_label[code] = per_label.get(code, 0) + 1
            images.add(annotation.image_path)
            confidences.append(self.top_confidence(annotation) or 0.0)
            if current is not None and annotation.image_path == current:
                on_image.append(annotation)

        return {
            'per_label': per_label,
            'total': sum(per_label.values()),
            'images': len(images),
            'confidences': confidences,
            'on_image': len(on_image),
        }

    @staticmethod
    def tally(grouped, groups):
        """Per-label counts of verified annotations, overall and per split.

        Returns (verified, images, per_split) where per_split maps a split name
        to {label: count}.
        """
        verified = {}
        images = {}
        for image_path, annotations in grouped.items():
            for annotation in annotations:
                code = annotation.label.short_label_code
                verified[code] = verified.get(code, 0) + 1
                images.setdefault(code, set()).add(image_path)

        per_split = {}
        for split, image_paths in groups.items():
            counts = {}
            for image_path in image_paths:
                for annotation in grouped.get(image_path, []):
                    code = annotation.label.short_label_code
                    counts[code] = counts.get(code, 0) + 1
            per_split[split] = counts

        return verified, {code: len(paths) for code, paths in images.items()}, per_split

    def auto_train_shortfall(self, verified):
        """Labels still short of the automatic trigger, as {code: how many more}.

        Measured from the counts captured when the last round started rather
        than from zero, so the question is always "how much new work since the
        model last saw the project" -- which is the only version of it that
        means anything after round one.
        """
        target = self.auto_train_spinbox.value()
        baseline = self.baseline_counts or {}
        shortfall = {}
        for code in self.selected_labels():
            gained = verified.get(code, 0) - baseline.get(code, 0)
            if gained < target:
                shortfall[code] = target - gained
        return shortfall

    def maybe_auto_train(self):
        """Start a round if every included label has had enough new work.

        Deferred to the event loop rather than run inline: it is reached from
        refresh_dataset, and start_round re-enters that. A round starting inside
        the recount that decided to start it would read a half-built plan.
        """
        if self.auto_train_combo.currentText() != "True":
            return
        if self.busy or self._post_round or self._auto_queued:
            return
        if not self.ready_status or self.plan is None:
            return
        if self._auto_shortfall:
            return
        self._auto_queued = True
        QTimer.singleShot(0, self.start_auto_round)

    def start_auto_round(self):
        """Start the round maybe_auto_train asked for.

        start_round recounts first, which would ask for another one, so the flag
        comes off only after it.
        """
        if not self.busy:
            self.start_round()
        self._auto_queued = False

    def refresh_dataset(self, quiet=True):
        """Recount what a round would train on, without building it.

        Counting and building used to be the same pass, so every checkbox click
        and every reopen paid to convert every annotation in the project into
        normalized geometry -- work only a round actually needs. The table wants
        counts; records are built once, in start_round.

        Args:
            quiet (bool): Skip the wait cursor. Set for the automatic refresh
                that follows annotation edits, where a cursor flicking on every
                keystroke is worse than no feedback at all.
        """
        if self._refreshing:
            return
        self._refreshing = True
        if not quiet:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            grouped = self.project_annotations()
            self.awaiting = self.awaiting_summary()
            awaiting = self.awaiting['per_label']
            negatives = self.negative_images(grouped)

            # Split first, so the table can show where each label actually lands
            # rather than only how many of it there are. Negatives are split the
            # same way: a background image is a training sample like any other.
            InPlaceTraining.set_split_ratios(TRAIN_RATIO, VAL_RATIO)
            all_paths = sorted(set(grouped) | set(negatives))
            groups = InPlaceTraining.group_images_by_split(
                all_paths, TRAIN_RATIO, VAL_RATIO,
                overrides=self.split_overrides(all_paths))

            # Before the tally, so the Val column counts what is scored.
            complete, on_hold = self.complete_images(grouped)
            val_count, scored = self.complete_validation(groups['val'], grouped, complete,
                                                         set(negatives))
            self.complete_counts = {
                'train': sum(1 for path in groups['train'] if path in complete),
                'val': val_count,
            }
            sitting_out = 0 if scored is None else len(groups['val']) - len(scored)
            if scored is not None:
                groups['val'] = scored
            self.update_complete_note(scored is not None, sitting_out, len(on_hold))

            verified, images, per_split = self.tally(grouped, groups)
            self._verified_counts = dict(verified)
            if self.baseline_counts is None:
                self.baseline_counts = dict(verified)
            self.populate_label_table(verified, images, per_split, awaiting)
            # After the table, not before it. The shortfall is per included
            # label and selected_labels() reads the table's rows, so computing
            # it first asks an empty table which labels are included, gets none,
            # concludes that no label is short of anything, and starts a round
            # the moment the dialog opens.
            self._auto_shortfall = self.auto_train_shortfall(verified)
            self.update_budget_range()
            self.update_size_warning(grouped)
            self.update_review_controls()
            self.update_next_step()

            selected = self.selected_labels()
            if not selected:
                self.plan = None
                untrainable = not verified and self.has_untrainable_annotations()
                self.set_not_ready(self.nothing_yet_advice(self.awaiting['total'], self.task, untrainable))
                return

            self.plan = {
                'grouped': grouped,
                'groups': groups,
                'negatives': set(negatives),
                'complete': complete,
                # Whether the round is scored on complete images alone
                'val_complete': scored is not None,
                'classes': self.class_order(selected),
            }

            ready, reason = self.readiness(groups, grouped, negatives)
            self.ready_status = ready
            self.show_readiness(ready, reason)
            self.train_button.setEnabled(ready and not self.busy)
            self.new_session_button.setEnabled(not self.busy)
            self.save_session_button.setEnabled(self.saveable_round() is not None)
            self.maybe_auto_train()

        except Exception as e:
            self.set_not_ready(f"Could not read the project: {e}")
            print(f"Error reading project for Active Learning: {e}")
        finally:
            self._refreshing = False
            if not quiet:
                QApplication.restoreOverrideCursor()

    def class_order(self, selected):
        """Class indices for this round, in an order that survives review.

        The table sorts rows by verified count, and review is exactly what
        changes those counts -- so reading indices off the row order means class
        0 can be a different label in round 2 than it was in round 1. Nothing
        would report an error: the warm start would load the previous head onto
        permuted classes and the model would quietly relearn them.

        Indices therefore come from the order labels were first included. A new
        label lands at the end, leaving every existing index where it was.
        """
        chosen = set(selected)
        ordered = [code for code in self.class_memory if code in chosen]
        ordered += [code for code in selected if code not in self.class_memory]
        return ordered

    def remember_classes(self, ordered):
        """Fold this round's classes into the remembered order.

        Codes are never dropped from the memory, only filtered out of a round
        that excludes them: a label unticked for one round and re-ticked for the
        next gets its original index back rather than being appended at the end.
        """
        for code in ordered:
            if code not in self.class_memory:
                self.class_memory.append(code)

    def build_dataset(self, predictions=None):
        """Turn the current plan into an in-place dataset. Returns it, or None.

        The expensive half of what refresh_dataset used to do, kept apart so it
        runs once per round instead of once per checkbox.

        Args:
            predictions (dict, optional): image path -> unreviewed predictions to
                train on as well, from check_predictions. Training images only.
        """
        if not self.plan:
            return None

        grouped = self.plan['grouped']
        groups = self.plan['groups']
        negatives = self.plan['negatives']
        classes = self.plan['classes']

        self.remember_classes(classes)
        label_to_index = {code: index for index, code in enumerate(classes)}
        raster_manager = self.image_window.raster_manager

        def dimensions_for(image_path):
            raster = raster_manager.get_raster(image_path)
            return raster.height, raster.width

        # Only PU needs telling: without it everything unannotated is background.
        rejected = self.rejected_boxes(classes) if self.pu_dataset_requested() else {}

        training = dict(grouped)
        for image_path, sure in (predictions or {}).items():
            training[image_path] = grouped.get(image_path, []) + sure

        records_by_split = {
            split: InPlaceTraining.build_records(
                image_paths, training if split == 'train' else grouped,
                label_to_index, self.task, dimensions_for,
                negatives=negatives, rejected_by_image=rejected if split == 'train' else None)
            for split, image_paths in groups.items()
        }

        return InPlaceTraining.InPlaceDataset(
            self.task, records_by_split, classes, cache_root=self.cache_root())

    def waiting_predictions(self):
        """image path -> unreviewed predictions a round could train on as well.

        Only on training images where a person confirmed something of an included
        label: an image nobody has touched would train as though the predictions
        were everything on it. Not on one marked complete, where whatever is left
        unconfirmed is more likely wrong. And not where a confirmed annotation
        already covers the object.
        """
        grouped, classes = self.plan['grouped'], self.plan['classes']
        waiting = {}
        for image_path in self.plan['groups']['train']:
            confirmed = grouped.get(image_path, [])
            if (self.image_mark(image_path) == MARK_COMPLETE
                    or not any(a.label.short_label_code in classes for a in confirmed)):
                continue
            rows = [a for a in self.unverified_annotations(image_path)
                    if a.label is not None and a.label.short_label_code in classes]
            covered = self.overlaps([a.cropped_bbox for a in rows],
                                    [a.cropped_bbox for a in confirmed])
            rows = [a for a, overlap in zip(rows, covered) if overlap < 0.5]
            if rows:
                waiting[image_path] = rows
        return waiting

    def check_predictions(self):
        """The unreviewed predictions this round trains on, checked again just now.

        Never carried over from the round before. A prediction that was right to use
        once can be one the model has since learned is wrong, and keeping it would
        teach the mistake again. So the model in use has to find it at the chosen
        confidence, whatever it scored when it was made. That alone is a model
        agreeing with itself, so the latest one that never trained on predictions
        has to see it too, if only faintly.

        Returns:
            (dict, int, float or None, str) or None: image path -> annotations, how
                many were looked at, the confidence they had to have, and what Auto
                has to say about that. None when the user cancelled.
        """
        waiting = self.waiting_predictions()
        looked_at = sum(len(rows) for rows in waiting.values())
        conf, note = self.train_on_spinbox.value(), ""
        if not waiting:
            return {}, 0, None, note

        auto = conf == AUTO_CONF
        answers = self.sample_answers() if auto else []
        if auto and len(answers) < AUTO_ANSWERS:
            return {}, looked_at, None, (f"Auto needs {AUTO_ANSWERS} answers from Review Sample "
                                         f"and has {len(answers)}.")

        independent = self.independent_round()
        self._checking = True
        try:
            # The answers are looked at again too, for how sure this model is of them
            images = list(dict.fromkeys([*waiting, *(shown.image_path for shown, _right in answers)]))
            seen = self.detections(self.best_round, self.last_model_path,
                                   AUTO_FLOOR if auto else conf, images)
            if seen is None:
                return None
            if auto:
                conf, note = self.auto_cutoff(answers, waiting, seen)
                if conf is None:
                    return {}, looked_at, None, note
            waiting = self.still_found(self.best_round, seen, conf, waiting)

            if waiting and independent is not None and independent is not self.best_round:
                seen = self.detections(independent, independent['weights'], SECOND_OPINION_CONF,
                                       list(waiting))
                if seen is None:
                    return None
                waiting = self.still_found(independent, seen, SECOND_OPINION_CONF, waiting)
        finally:
            self._checking = False
        return waiting, looked_at, conf, note

    def sample_answers(self):
        """[(what Review Sample showed, whether it was right)] for the ones answered since.

        Verified as it was is right. Deleted, or given another label, is wrong. Still
        waiting, marked as Review or gone some other way says nothing.
        """
        answers = []
        review_label = self.label_window.get_review_label()
        for shown in self.sampled.values():
            annotation = self.annotation_window.annotations_dict.get(shown.id)
            if annotation is None:
                raster = self.image_window.raster_manager.get_raster(shown.image_path)
                if raster is not None and shown.id in raster.rejected_predictions:
                    answers.append((shown, False))
            elif getattr(annotation, 'verified', False) and annotation.label is not review_label:
                answers.append((shown, annotation.label.id == shown.label.id))
        return answers

    def auto_cutoff(self, answers, waiting, seen):
        """(confidence to use, note) from the Review Sample answers, or (None, note)."""
        def confidences(rows):
            return self.seen_confidences(self.best_round, seen, rows)

        scored = [(confidence, right) for (_shown, right), confidence
                  in zip(answers, confidences([shown for shown, _right in answers]))
                  if confidence is not None]
        rows = [annotation for annotations in waiting.values() for annotation in annotations]
        cutoff = right_cutoff([confidence for confidence, _right in scored],
                              [right for _confidence, right in scored],
                              [confidence for confidence in confidences(rows) if confidence is not None],
                              AUTO_SHARE, AUTO_ANSWERS_ABOVE)
        if cutoff is None:
            return None, (f"Auto found no confidence where {AUTO_SHARE:.0%} are right, going by your "
                          f"{len(answers)} Review Sample answers.")
        return max(cutoff[0], AUTO_FLOOR), (f"Auto set the confidence to {cutoff[0]:.2f}, where about "
                                            f"{cutoff[1]:.0%} are right.")

    def detections(self, entry, weights, conf, image_paths):
        """image path -> (boxes, confidences, labels) a round's model finds there at `conf`.

        The labels are None from a model trained as Single Class: it says where, but
        not what. None instead of the dictionary when the user cancelled.
        """
        model = self.load_trained_model(weights)
        if model is None:
            return {}

        labels = list(entry.get('labels') or [])
        any_label = len(model.names) != len(labels)
        seen = {}
        for image_path, results in self.predict_each(model, image_paths, "Checking Predictions",
                                                     conf=conf):
            boxes = results[0].boxes
            seen[image_path] = (boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                [None if any_label else labels[int(index)]
                                 for index in boxes.cls.tolist()])
        self.release_model(model)
        return None if self._pass_cancelled else seen

    @staticmethod
    def seen_confidences(entry, seen, rows):
        """How sure a round's model is of each row, None where it does not find it."""
        labels = set(entry.get('labels') or [])
        confidences = []
        for row in rows:
            code = row.label.short_label_code
            boxes, sure, found = seen.get(row.image_path, ((), (), ()))
            match = [index for index, other in enumerate(found) if other is None or other == code]
            if code not in labels or not match:
                confidences.append(None)
                continue
            overlap = box_iou(torch.as_tensor(np.asarray([row.cropped_bbox]), dtype=torch.float32),
                              torch.as_tensor(boxes[match], dtype=torch.float32))[0].numpy()
            on_it = sure[match][overlap >= 0.5]
            confidences.append(float(on_it.max()) if len(on_it) else None)
        return confidences

    def still_found(self, entry, seen, conf, waiting):
        """The predictions in `waiting` that are among a round's detections at `conf`.

        A label the model was never trained on is let through, since it cannot have an
        opinion on it.
        """
        labels = list(entry.get('labels') or [])
        kept = {}
        for image_path, annotations in waiting.items():
            if image_path not in seen:
                continue
            boxes, sure, found = seen[image_path]
            clear = np.flatnonzero(sure >= conf)
            found = [found[index] for index in clear]
            any_label = None in found
            rows = [a for a in annotations if a.label.short_label_code in labels]
            codes = [None if any_label else a.label.short_label_code for a in rows]
            agreed = self.agreeing([a.cropped_bbox for a in rows], codes, boxes[clear], found)
            rows = ([rows[index] for index in agreed]
                    + [a for a in annotations if a.label.short_label_code not in labels])
            if rows:
                kept[image_path] = rows
        return kept

    @staticmethod
    def agreeing(boxes, codes, found, found_codes):
        """Indices of the boxes a model finds too: same label, IoU of at least 0.5.

        One to one, best overlap first, so two predictions on one object cannot
        both be confirmed by the same detection.
        """
        if not len(boxes) or not len(found):
            return []
        overlap = box_iou(torch.as_tensor(np.asarray(boxes), dtype=torch.float32),
                          torch.as_tensor(np.asarray(found), dtype=torch.float32)).numpy()
        same = np.array([[code == other for other in found_codes] for code in codes])
        overlap = np.where(same, overlap, 0)

        agreed, taken = [], set()
        for index in np.argsort(-overlap, axis=None):
            row, column = divmod(int(index), len(found))
            if overlap[row, column] < 0.5:
                break
            if row in agreed or column in taken:
                continue
            agreed.append(row)
            taken.add(column)
        return sorted(agreed)

    def rejected_boxes(self, classes):
        """image path -> boxes of the predictions deleted there, for the included labels."""
        rejected = {}
        for image_path, raster in self.image_rasters():
            boxes = [box for code, *box in raster.rejected_predictions.values() if code in classes]
            if boxes:
                rejected[image_path] = boxes
        return rejected

    def drop_rejected(self, image_path, annotations):
        """The predictions worth showing: not the ones already deleted here.

        The same label on the same spot. Another label there is a new claim, and
        gets its own review.
        """
        raster = self.image_window.raster_manager.get_raster(image_path)
        rejected = {}
        for code, *box in (raster.rejected_predictions.values() if raster is not None else ()):
            rejected.setdefault(code, []).append(box)

        kept = []
        for annotation in annotations:
            boxes = rejected.get(annotation.predicted_code())
            if boxes:
                overlap = box_iou(torch.tensor([annotation.cropped_bbox], dtype=torch.float32),
                                  torch.tensor(boxes, dtype=torch.float32))
                if overlap.max() >= REJECT_IOU:
                    continue
            kept.append(annotation)
        return kept

    def update_pu_availability(self, *args):
        """Grey PU Dataset out for a model that cannot run it.

        Off as well as disabled, so a stale "True" cannot survive behind a
        greyed-out box and reach a round that never asked for it.

        The dropdown's families are refused by name. A path typed or browsed in
        is refused only when its run's args.yaml says it was trained from one of
        them, because a filename proves nothing and an earlier session's best.pt
        is the most ordinary thing to continue from. The real check happens
        against the built model, in TrainModelWorker.setup_pu_training, which
        fails the round with the reason rather than training something other
        than what was asked for.

        Asked of the model the next round starts from, which with Warm Start is
        the best round's rather than the one in the box. PU depends on it: stock
        weights cannot run it, and the first round's can.
        """
        if getattr(self, 'pu_dataset_combo', None) is None:
            return

        model = self.next_start_model()
        supported, reason, source = pu_can_start_from(model)

        self.pu_dataset_combo.setEnabled(supported)
        self.pu_dataset_label.setEnabled(supported)
        if supported:
            self.pu_dataset_combo.setToolTip(self.pu_dataset_tooltip)
            self.pu_unavailable_note.setVisible(False)
        else:
            self.pu_dataset_combo.setCurrentText("False")
            self.pu_dataset_combo.setToolTip(pu_unavailable_tooltip(model, reason, source))

            # pu_alternative already works out the same size YOLO11; saying it
            # here beats leaving it in a tooltip nobody hovers.
            name = os.path.basename(source) or source
            alternative = pu_alternative(source)
            if alternative:
                note = f"PU is off: {name} cannot run it. {alternative} is the same size and can."
            else:
                note = f"PU is off: {reason}"
                if pu_supported_model(model)[0]:  # stock weights
                    note += " Warm Start does that for you after the first round."
            self.pu_unavailable_note.setText(note)
            self.pu_unavailable_note.setVisible(True)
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
        """Whether the next round trains as positive-unlabeled."""
        combo = getattr(self, 'pu_dataset_combo', None)
        return bool(combo is not None and combo.isEnabled()
                    and combo.currentText() == "True")

    def pu_ignore_conf(self):
        """PU Threshold for the next round, or None when the task has no PU control."""
        spinbox = getattr(self, 'pu_threshold_spinbox', None)
        return None if spinbox is None else round(float(spinbox.value()), 4)

    def update_fit_availability(self, *_args):
        """Fit Boxes is live only while a SAM model is loaded, and off otherwise."""
        if self.fit_combo is None:
            return
        loaded = getattr(self.main_window.sam_deploy_predictor_dialog, 'loaded_model', None) is not None
        self.fit_combo.setEnabled(loaded)
        self.fit_label.setEnabled(loaded)
        if not loaded:
            self.fit_combo.setCurrentText("False")

    def fit_boxes_requested(self):
        """Whether SAM fits the predictions, as far as it is still loaded."""
        self.update_fit_availability()
        return self.fit_combo is not None and self.fit_combo.currentText() == "True"

    def update_budget_range(self, *_args):
        """Cap the Image Budget at the number of images the project holds.

        A budget larger than the project is a number that cannot mean anything,
        and the ceiling is what the spinbox is for. Left alone when the project
        has no images yet, so opening the dialog early does not pin the box to 1.
        A folder has no such cap: how much is in it is not known until a round
        looks.
        """
        if self.look_in_combo.currentData():
            self.budget_spinbox.setMaximum(MAX_BUDGET)
            return
        count = sum(1 for _path, _raster in self.image_rasters())
        if count > 0:
            self.budget_spinbox.setMaximum(count)

    def update_size_warning(self, grouped):
        """Warn when objects are too small to survive the resize to imgsz.

        Full-image inference at imgsz is the shape of v1, so a 4000 px image of
        40 px objects is downscaled roughly six times before the model sees
        anything. For those projects the loop does not converge however much is
        annotated, and there is no point letting somebody find that out over
        five rounds.
        """
        sizes = []
        longest = []
        raster_manager = self.image_window.raster_manager
        for image_path, annotations in grouped.items():
            raster = raster_manager.get_raster(image_path)
            if raster is None or not raster.width or not raster.height:
                continue
            edge = max(raster.width, raster.height)
            for annotation in annotations:
                try:
                    top_left = annotation.get_bounding_box_top_left()
                    bottom_right = annotation.get_bounding_box_bottom_right()
                except Exception:
                    continue
                extent = max(bottom_right.x() - top_left.x(), bottom_right.y() - top_left.y())
                if extent > 0:
                    sizes.append(extent)
                    longest.append(edge)

        if not sizes:
            self.warning_label.setVisible(False)
            return

        median_object = statistics.median(sizes)
        median_edge = statistics.median(longest)
        scale = self.imgsz_spinbox.value() / median_edge if median_edge else 1.0
        after = median_object * scale

        if after >= MIN_OBJECT_PIXELS:
            self.warning_label.setVisible(False)
            return

        self.warning_label.setText(
            f"Objects are small for these images: the typical one is {median_object:.0f} px "
            f"in a {median_edge:.0f} px image, so it reaches the model about "
            f"{after:.0f} px across. Detection is unreliable below roughly "
            f"{MIN_OBJECT_PIXELS} px. Raise Image Size, or wait for Work Area tiling.")
        self.warning_label.setVisible(True)

    def has_untrainable_annotations(self):
        """Whether the project holds annotations this task cannot learn from.

        A project of CoralNet points holds thousands of confirmed patches, and
        "nothing confirmed yet" reads as wrong to somebody looking at them
        unless it says why they do not count.
        """
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        return any(not isinstance(annotation, allowed_types)
                   for annotation in self.annotation_window.annotations_dict.values())

    @staticmethod
    def nothing_yet_advice(awaiting_total, task=None, untrainable=False):
        """What to do when there is nothing to train on yet.

        This is the state the dialog opens in for the person the feature exists
        for -- somebody with no annotations and no model -- so it should say
        where to start rather than only refusing.
        """
        if awaiting_total:
            return ("nothing confirmed yet - review some of the waiting predictions "
                    "(Review Predictions) and they become training data")
        if untrainable and task in TASK_LABELS:
            return (f"nothing to train on - {TASK_LABELS[task]} learns from "
                    f"{InPlaceTraining.TASK_SHAPE_NAMES[task]} only, so draw a handful "
                    f"of examples of each label on a few images, then train a first round")
        return ("nothing confirmed yet - draw a handful of examples of each label "
                "on a few images, then train a first round")

    def split_overrides(self, image_paths):
        """Per-image split assignments a user pinned on the raster.

        Nothing currently sets `split_override` -- it used to be reachable from
        the Image Window's context menu, pulled out because pinning a split for
        a raster list decoupled from any open session could drift out of sync
        with what the session knew. TODO: add a bulk "Pin to Train / Validation"
        control here, scoped to this session's highlighted images, so setting it
        stays coupled to a round.
        """
        raster_manager = self.image_window.raster_manager
        overrides = {}
        for image_path in image_paths:
            raster = raster_manager.get_raster(image_path)
            override = getattr(raster, 'split_override', None) if raster else None
            if override:
                overrides[image_path] = override
        return overrides

    def set_not_ready(self, message):
        """Report why a round cannot run, and make sure it cannot be started.

        Every path that fails to produce a dataset goes through here: leaving
        Train enabled after one of them offers a button that can only fail.
        """
        self.plan = None
        self.ready_status = False
        self.show_readiness(False, message)
        self.train_button.setEnabled(False)

    def show_readiness(self, ready, reason=""):
        """Set the ready line. The label stays short; the reason goes in its tooltip."""
        self.ready_reason = "" if ready else reason
        self.ready_label.setText("✅ Ready" if ready else "❌ Not Ready")
        if ready:
            tooltip = "A round can be started with the current selection."
        elif reason:
            tooltip = reason[:1].upper() + reason[1:]
        else:
            tooltip = "Whether a round can be started with the current selection."
        self.ready_label.setToolTip(tooltip)

    def readiness(self, groups, grouped, negatives):
        """Return (ready, reason) for what a round would train on.

        Only hard blockers. A label missing from a split is shown in red but
        does not block: early rounds legitimately have a rare class absent from
        validation, and refusing to train then would disable the feature in
        exactly the situation it exists for.

        Reasons name a remedy, because the ones that can occur here are not
        fixed by trying again. Splits are derived from the image paths, so an
        empty split stays empty however many times Refresh is pressed -- and on
        a small project it is not a rare accident: roughly one in ten ten-image
        projects has no validation split.
        """
        total = sum(len(paths) for paths in groups.values())

        if not groups.get('train'):
            return False, self.split_advice("no training images", total)
        if VAL_RATIO > 0 and not groups.get('val'):
            return False, self.split_advice("no validation images", total)
        if not grouped:
            if negatives:
                return False, "only negative images; confirm some annotations to train on"
            return False, "no annotations on the included labels"
        return True, ""

    @staticmethod
    def split_advice(reason, image_count):
        """Attach a remedy to an empty-split reason.

        Splits are stable per image path on purpose -- it is what stops an image
        migrating from train into validation between rounds and quietly
        inflating every metric after it. The cost is that a small project can
        land badly and stay there, so the way out has to be stated rather than
        guessed at, and it has to be a lever the application actually offers.
        """
        if image_count == 0:
            return "no images carry verified annotations for this task yet"
        if image_count < 20:
            return (f"{reason} ({image_count} images split by path, so Refresh will not "
                    f"change it - annotate more images)")
        return reason

    # ------------------------------------------------------------------
    # The training-data table
    # ------------------------------------------------------------------

    @staticmethod
    def order_labels(verified, awaiting):
        """The order rows appear in, which is also the order of class indices.

        Deterministic and stated once, because ``selected_labels`` reads it back
        as the class-index order the model is trained with, and
        ``trained_labels`` maps detections back through the same order. A
        reshuffle between those two points would attach predictions to the wrong
        labels, silently.
        """
        codes = set(verified) | set(awaiting)
        return sorted(codes, key=lambda code: (-verified.get(code, 0), code))

    def populate_label_table(self, verified, images, per_split, awaiting):
        """Rebuild the table, keeping anything the user has already unticked."""
        unchecked = self.unchecked_labels()

        self._populating_table = True
        self.label_table.setUpdatesEnabled(False)
        try:
            self.label_table.setRowCount(0)
            for code in self.order_labels(verified, awaiting):
                verified_count = verified.get(code, 0)
                row = self.label_table.rowCount()
                self.label_table.insertRow(row)

                # A label with nothing confirmed cannot be trained on: ticking it
                # would add a class index with no examples behind it.
                trainable = verified_count > 0
                checkbox = QCheckBox()
                checkbox.setChecked(trainable and code not in unchecked)
                checkbox.setEnabled(trainable)
                if not trainable:
                    checkbox.setToolTip(
                        "Nothing confirmed for this label yet, so there is nothing to train on.\n"
                        "Review some of its predictions first.")
                checkbox.stateChanged.connect(self.on_label_toggled)
                self.label_table.setCellWidget(row, COL_INCLUDE, self.centered(checkbox))

                self.label_table.setItem(row, COL_LABEL, self.centered_item(code))
                self.label_table.setItem(row, COL_VERIFIED, self.centered_item(verified_count))
                for column, split in ((COL_TRAIN, 'train'), (COL_VAL, 'val')):
                    self.label_table.setItem(
                        row, column, self.centered_item(per_split.get(split, {}).get(code, 0)))
                self.label_table.setItem(row, COL_IMAGES, self.centered_item(images.get(code, 0)))
                self.label_table.setItem(row, COL_AWAITING,
                                         self.centered_item(awaiting.get(code, 0)))
        finally:
            self.label_table.setUpdatesEnabled(True)
            self._populating_table = False

        self.color_split_cells()

    def color_split_cells(self):
        """Red where an included label has no examples in an active split."""
        ratios = {'train': TRAIN_RATIO, 'val': VAL_RATIO}

        for row in range(self.label_table.rowCount()):
            included = self.row_is_checked(row)
            for column, split in ((COL_TRAIN, 'train'), (COL_VAL, 'val')):
                item = self.label_table.item(row, column)
                if item is None:
                    continue
                empty = included and ratios[split] > 0 and item.text() == "0"
                app_theme.tint_item(item, EMPTY_SPLIT_COLOR if empty else FILLED_SPLIT_COLOR)

    def on_label_toggled(self, *_args):
        """Re-read the project when the included labels change."""
        if self._populating_table:
            return
        self.refresh_dataset()

    @staticmethod
    def centered(widget):
        """Wrap a widget so it sits centred in its cell."""
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch()
        layout.addWidget(widget)
        layout.addStretch()
        return container

    @staticmethod
    def centered_item(text):
        """A read-only, centred table item."""
        item = QTableWidgetItem(str(text))
        item.setTextAlignment(Qt.AlignCenter)
        return item

    def row_is_checked(self, row):
        """Whether the Include box on this row is ticked."""
        container = self.label_table.cellWidget(row, COL_INCLUDE)
        if container is None:
            return False
        checkbox = container.findChild(QCheckBox)
        return bool(checkbox is not None and checkbox.isChecked())

    def unchecked_labels(self):
        """Label codes the user has deliberately excluded, so a refresh keeps them.

        Only rows whose checkbox is enabled count: a row disabled for having
        nothing confirmed is not a choice the user made, and treating it as one
        would leave the label excluded after they review it.
        """
        excluded = set()
        for row in range(self.label_table.rowCount()):
            container = self.label_table.cellWidget(row, COL_INCLUDE)
            item = self.label_table.item(row, COL_LABEL)
            if container is None or item is None:
                continue
            checkbox = container.findChild(QCheckBox)
            if checkbox is not None and checkbox.isEnabled() and not checkbox.isChecked():
                excluded.add(item.text())
        return excluded

    def selected_labels(self):
        """Ticked label codes, in the row order that fixes their class indices."""
        return [self.label_table.item(row, COL_LABEL).text()
                for row in range(self.label_table.rowCount())
                if self.row_is_checked(row) and self.label_table.item(row, COL_LABEL) is not None]

    # ------------------------------------------------------------------
    # GPU sequencing
    # ------------------------------------------------------------------

    @staticmethod
    def free_gpu_memory():
        """Release cached GPU memory, leaving every deployed model in place.

        An earlier version unloaded every deploy dialog before training. That
        traded a problem the user can see -- an out-of-memory error, which the
        round already offers to retry at a smaller batch -- for one they cannot:
        a SAM or See Anything model silently gone, discovered only when they
        went to use it, and needing a manual redeploy. Freeing the allocator's
        unused blocks costs nobody anything.
        """
        gc.collect()
        try:
            from torch.cuda import empty_cache
            empty_cache()
        except Exception:
            pass

    @staticmethod
    def looks_like_oom(message):
        """Whether a training failure was the card running out of memory."""
        text = str(message).lower()
        return any(marker in text for marker in OOM_MARKERS)

    # ------------------------------------------------------------------
    # A round
    # ------------------------------------------------------------------

    def start_round(self):
        """Train on the current verified annotations."""
        if self.busy:
            QMessageBox.information(self, "Already Training", "A round is already running.")
            return

        self.refresh_dataset(quiet=False)
        if not self.ready_status or self.plan is None:
            QMessageBox.warning(self, "Not Ready",
                                f"Cannot train: {self.ready_reason or 'not ready'}.")
            return

        predictions, looked_at, used_conf, auto_note = {}, 0, None, ""
        train_on = self.train_on_combo.currentText() == "True"
        has_model = bool(self.best_round and self.last_model_path
                         and os.path.isfile(self.last_model_path))
        if train_on and has_model:
            checked = self.check_predictions()
            if checked is None:
                # A recount during the check saw a busy session and greyed it out.
                self.train_button.setEnabled(True)
                self.show_status("Active Learning: round not started, checking predictions was cancelled.")
                return
            predictions, looked_at, used_conf, auto_note = checked

        dataset = self.build_dataset(predictions)
        if dataset is None:
            QMessageBox.warning(self, "Nothing to Train On",
                                "There are no verified annotations for this task yet.")
            return

        try:
            data_path = dataset.prepare()
        except Exception as e:
            QMessageBox.critical(self, "Failed to Prepare Dataset", f"{e}")
            return

        # Captured before training rather than after it, so annotations confirmed
        # while this round runs count towards starting the next one.
        self.baseline_counts = dict(self._verified_counts)

        round_number = len(self.round_history) + 1
        run_name = f"round_{round_number:02d}_{datetime.datetime.now():%Y%m%d_%H%M%S}"

        model, warm_note = self.warm_start_source(list(dataset.names))
        # Before the line below, which may copy the file somewhere else.
        source = self.round_of(model)
        # Also covers a path typed straight into the combo, which never went
        # past Browse and so was never protected.
        model = self.protect_chosen_model(model)

        params = self.training_params(data_path, model, run_name)
        params['in_place_dataset'] = dataset
        # Ours too, popped by the worker: images PU's band has no business on,
        # because nothing on them is unannotated.
        params['pu_complete_images'] = sorted(self.plan['complete'] | self.plan['negatives'])
        # Ours as well: the rounds to average this one with, none when it cannot be.
        weights_kept = self.weights_combo.currentText()
        average_with = (self.rounds_to_average(model, list(dataset.names))
                        if weights_kept == WEIGHTS_AVERAGE else [])
        params['average_with'] = average_with
        # Full Rate needs no overrides: it is a first round's schedule on other
        # weights. Fine Tune does; see warm_start_schedule.
        fine_tune = self.fine_tunes(model, list(dataset.names))
        if fine_tune:
            params.update(warm_start_schedule(params, len(dataset.names)))

        self._pending = {
            'round': round_number,
            'dataset': dataset,
            'run_dir': os.path.join(params['project'], run_name),
            # What this round started from, for the saved summary: a session of
            # eight rounds is unreadable later without knowing which of them
            # were cold and which continued the one before.
            'base_model': model,
            # The model's class names are exactly these, in this order, so the
            # prediction pass needs them to map detections back onto labels.
            'labels': list(dataset.names),
            # Recorded on the round, not read back off the widget later: the
            # user can toggle it mid-session and round_improved has to know how
            # each round was actually trained.
            'pu_dataset': bool(params.get('pu_dataset')),
            'pu_ignore_conf': params.get('pu_ignore_conf') if params.get('pu_dataset') else None,
            'fine_tuned': fine_tune,
            # An average is no more picked by its score than a last epoch is, so
            # the two are compared with each other.
            'last_epoch': weights_kept in (WEIGHTS_LAST, WEIGHTS_AVERAGE),
            'averaged': len(average_with) + 1 if average_with else 0,
            'val_complete': self.plan['val_complete'],
            'warm_started': bool(self.last_model_path and model == self.last_model_path),
            'own_predictions': sum(len(rows) for rows in predictions.values()),
            'own_predictions_conf': used_conf,
            # Trained on from here, so no test of the model that comes out of it.
            # What is answered while this round trains still is one.
            'answered': [shown.id for shown, _right in self.sample_answers()],
            # Whether predictions ever trained this model, itself or a round it
            # continues. Only one they never did can judge them (independent_round).
            'independent': not predictions and (source is None or bool(source.get('independent'))),
            'stopped': False,
        }

        # Always: it releases only blocks nothing is using, leaves every deployed
        # model in place, and so has no cost worth putting a switch in front of.
        self.free_gpu_memory()

        self.train_button.setEnabled(False)
        self.train_button.setText(f"Training round {round_number}...")
        self.stop_button.setEnabled(True)

        self.epoch_bar.setRange(0, self.epochs_spinbox.value())
        self.epoch_bar.setValue(0)
        self.epoch_bar.setVisible(True)
        source_note = self.model_source_note(model, fine_tune)
        if train_on:
            used = self._pending['own_predictions']
            source_note += (f" Also trains on {used} of {plural(looked_at, 'unreviewed prediction')}."
                            if has_model else
                            " Train on Predictions starts with the next round.")
            source_note += f" {auto_note}" if auto_note else ""
        self.progress_label.setText(
            f"Round {round_number} starting on {dataset.image_count('train')} training "
            f"images. {source_note}" + (" " + warm_note if warm_note else ""))
        self.progress_label.setVisible(True)
        self.set_headline('running', f"Round {round_number} training")
        # The rounds fill in on the other tab, so send the user there to watch.
        self.tabs.setCurrentIndex(1)
        self.show_status(f"Active Learning: training round {round_number}...")
        print(f"Active Learning: round {round_number}. {source_note}")
        if warm_note:
            print(f"Active Learning: {warm_note}")
        if fine_tune:
            print(f"Active Learning: fine-tuning with {params['optimizer']} at "
                  f"lr0 {params['lr0']:.6f}, no warmup.")
        rejected = dataset.rejected_count('train')
        if rejected:
            print(f"Active Learning: {rejected} deleted predictions count as background.")

        self.worker = TrainModelWorker(params, self.main_window.device)
        self.worker.training_completed.connect(self.on_training_completed)
        self.worker.training_error.connect(self.on_training_error)
        self.worker.training_status.connect(self.on_training_status)
        self.worker.epoch_completed.connect(self.on_epoch_completed)
        self.worker.start()

    def warm_start_source(self, classes):
        """Return (model to train from, note about what warm starting did).

        Warm starting is only meaningful if this round's class indices agree
        with the ones the previous round's head was trained with. Two cases have
        to be told apart, and neither used to be:

          * The label set grew. Indices still line up, so the backbone is worth
            keeping -- but Ultralytics rebuilds the head for the new class count
            and loads only the weights that match, so the detection head is
            reset. Useful, and worth saying out loud rather than leaving the
            user to wonder why round 2 started worse than round 1 ended.
          * The label set changed shape. The old head would be loaded onto
            different classes, so warm starting is skipped for this round.
        """
        base = self.chosen_model()
        if self.warm_start_combo.currentText() == WARM_START_OFF:
            return base, ""
        if not self.last_model_path or not os.path.isfile(self.last_model_path):
            return base, ""

        previous = self.best_round.get('labels', []) if self.best_round else []
        if previous and classes[:len(previous)] != previous:
            return base, ("Warm start was skipped: the label set changed, so the previous "
                          "round's weights describe different classes.")

        note = ""
        if previous and len(classes) != len(previous):
            note = ("Warm start kept the backbone; the detection head was reset because "
                    "the label set grew.")
        return self.last_model_path, note

    def next_start_model(self):
        """The model the next round would start from if it were started now."""
        classes = self.plan['classes'] if self.plan else (self.best_round or {}).get('labels', [])
        return self.warm_start_source(classes)[0]

    def fine_tunes(self, model, classes):
        """Whether a round trains `model` at Fine Tune's reduced rate.

        Only when Fine Tune is chosen, and only onto the very label set the best
        round was trained with. A label set that grew resets the head, and a
        fresh head needs a first run's schedule.
        """
        return bool(self.warm_start_combo.currentText() == WARM_START_FINE
                    and self.last_model_path and model == self.last_model_path
                    and self.best_round and self.best_round.get('labels') == list(classes))

    def round_of(self, model):
        """The session's round whose folder holds this model file, or None."""
        if not model or not os.path.isfile(model):
            return None
        path = os.path.normcase(os.path.abspath(model))
        for entry in self.round_history:
            run_dir = os.path.normcase(os.path.abspath(entry.get('run_dir') or ''))
            if entry.get('run_dir') and path.startswith(run_dir + os.sep):
                return entry
        return None

    def adopted_chain(self):
        """The rounds behind the model in use, newest first.

        Each one warm started from the next. Ends where a round started from
        something else, or on another label set. Rounds that were set aside are not
        in it, since nothing was trained from them.
        """
        chain = []
        for entry in reversed(self.round_history):
            if not entry.get('adopted'):
                continue
            if chain and entry.get('labels') != chain[0].get('labels'):
                break
            chain.append(entry)
            if not entry.get('warm_started'):
                break
        return chain

    @staticmethod
    def own_weights(entry):
        """A round's own last epoch, not the average it may have kept. None once pruned."""
        return Base.round_checkpoint(entry.get('run_dir') or '', last=True)

    def rounds_to_average(self, model, classes):
        """The last epochs to average the next round with, oldest first.

        Only when it continues the best round on the same labels: the mean of two
        models trained apart is not a model.
        """
        if not self.best_round or model != self.last_model_path or self.best_round.get('labels') != classes:
            return []
        weights = [self.own_weights(entry) for entry in self.adopted_chain()[:AVERAGE_ROUNDS - 1]]
        return [path for path in reversed(weights) if path]

    def independent_round(self):
        """The latest adopted round whose model never trained on predictions, or None."""
        for entry in reversed(self.round_history):
            if (entry.get('adopted') and entry.get('independent')
                    and entry.get('weights') and os.path.isfile(entry['weights'])):
                return entry
        return None

    def rounds_in_use(self):
        """Older rounds a coming one still needs: to average with, and to judge predictions."""
        independent = self.independent_round()
        return self.adopted_chain()[:AVERAGE_ROUNDS - 1] + ([independent] if independent else [])

    # ------------------------------------------------------------------
    # Choosing a model to start from
    # ------------------------------------------------------------------

    def base_models_root(self):
        """Where a chosen model is copied when it needs protecting."""
        return os.path.join(self.runs_root(), BASE_MODEL_SUBDIR)

    def browse_base_model(self):
        """Pick a trained model for rounds to start from.

        Checked here rather than at round start: finding out that a
        segmentation model cannot drive a detection session belongs at the
        moment of choosing, not five minutes into training.
        """
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a Model to Train From", "",
            "Model weights (*.pt);;Model configs (*.yaml *.yml);;All files (*)")
        if not path:
            return

        usable, reason = self.validate_base_model(path)
        if not usable:
            QMessageBox.warning(self, "Cannot Use That Model", reason)
            return

        self.model_picker.add_your_model(self.protect_chosen_model(os.path.abspath(path)))
        self.refresh_dataset(quiet=False)

    def validate_base_model(self, path):
        """Return (usable, reason) for a model file the user picked.

        Two checks, both of which have cost somebody a round before:

        * **It has to exist.** Ultralytics treats an unresolvable path as a hub
          model rather than an error, and what follows is a segfault rather than
          an exception -- which is why `deploy_model()` carries the same guard.
        * **It has to be for this task.** A segmentation checkpoint in a
          detection session trains, badly, and the failure looks like a bad
          dataset rather than a bad model.
        """
        if not path or not os.path.isfile(path):
            return False, f"There is no file at:\n{path}"

        suffix = os.path.splitext(path)[1].lower()
        if suffix not in ('.pt', '.yaml', '.yml'):
            return False, ("A round trains from Ultralytics weights (.pt) or a model "
                           f"config (.yaml).\n\n{os.path.basename(path)} is neither. "
                           "An exported model (.onnx, .engine) cannot be trained from.")

        try:
            from ultralytics import YOLO
            task = getattr(YOLO(path), 'task', None)
        except Exception as e:
            return False, f"Ultralytics could not load that model:\n\n{e}"

        if task and task != self.task:
            return False, (f"That model is for {TASK_LABELS.get(task, task)}, and this is a "
                           f"{TASK_LABELS.get(self.task, self.task)} session.\n\n"
                           "Open the Active Learning session for its task, or choose a "
                           "different model.")

        return True, ""

    def inside_runs_root(self, path):
        """Whether a path lies under the directory this session writes rounds to."""
        try:
            root = os.path.abspath(self.runs_root())
            resolved = os.path.abspath(path)
        except Exception:
            return False
        return os.path.normcase(resolved).startswith(os.path.normcase(root) + os.sep)

    def protect_chosen_model(self, model):
        """Return a path to `model` that this dialog's housekeeping cannot delete.

        Nothing here ever writes to the model it trains from -- Ultralytics
        reads the checkpoint once and writes only under the round's own run
        directory. What *can* reach a chosen model is this dialog's two deletion
        paths, and only when the file sits inside the runs root:

        * `prune_round_weights()` removes the weights of rounds beyond the last
          few, so pointing round 5 at round 1's best.pt would delete it mid-session.
        * The New Session sweep offers every `round_*/weights` it does not own,
          checked by default -- and an earlier session's best.pt is the single
          most likely thing to pick.

        So a model from inside the runs root is copied to `base/`, which is not
        a `round_*` directory and therefore invisible to both. A model from
        anywhere else is used where it lies: nothing in this dialog can touch
        it, and copying it would cost tens of megabytes to protect against
        nothing.

        The copy is named for the original plus a hash of its contents, so
        choosing the same file twice reuses the same copy.
        """
        if not model or model == self.last_model_path:
            # The session's own best weights. Warm starting from them is the
            # normal path, and copying them every round would be absurd.
            return model
        if not os.path.isfile(model):
            # A bare name like "yolo11n.pt" that Ultralytics resolves itself.
            return model
        if not self.inside_runs_root(model):
            return model

        base_root = os.path.abspath(self.base_models_root())
        if os.path.normcase(os.path.abspath(model)).startswith(os.path.normcase(base_root)):
            return model  # already adopted

        adopted = self.adopt_base_model(model)
        return adopted or model

    def adopt_base_model(self, model):
        """Copy `model` into base/, returning the copy's path or None."""
        try:
            digest = self.file_digest(model)
            stem, suffix = os.path.splitext(os.path.basename(model))
            destination = os.path.join(self.base_models_root(), f"{stem}_{digest}{suffix}")

            if os.path.isfile(destination):
                return destination

            os.makedirs(self.base_models_root(), exist_ok=True)
            shutil.copy2(model, destination)
            print(f"Active Learning: copied {model} to {destination} so the session's "
                  f"own clean-up cannot remove the model it trains from.")
            return destination
        except Exception as e:
            print(f"Warning: could not copy the chosen model out of the runs folder: {e}")
            return None

    @staticmethod
    def file_digest(path, chunk=1 << 20):
        """A short content hash, so the same file is only ever copied once."""
        digest = hashlib.sha1()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(chunk), b''):
                digest.update(block)
        return digest.hexdigest()[:8]

    def model_source_note(self, model, fine_tune=False):
        """One phrase naming what this round is about to train from, and how fast.

        A warm-started round and a cold one looked identical on screen, and
        which of the two it was is the first thing worth knowing when reading
        the metric it produces. Naming the file also makes it plain that a cold
        round starts from a COCO-pretrained checkpoint rather than from nothing.
        """
        if self.last_model_path and model == self.last_model_path:
            previous = self.best_round.get('round') if self.best_round else None
            source = "the best round" if previous is None else f"round {previous}"
            rate = "a tenth of the learning rate" if fine_tune else "the full learning rate"
            return f"Warm starting from {source}'s weights, at {rate}."

        return f"Training from {os.path.basename(str(model))}."

    # ------------------------------------------------------------------
    # Keeping a session
    # ------------------------------------------------------------------

    def saveable_round(self):
        """The round a save would write, or None when there is nothing to keep.

        The best round rather than the newest, for the same reason everything
        else downstream uses it: a round that scored worse is recorded and set
        aside, and saving it would hand the user the model the session itself
        decided not to use. Its weights have to still be on disk -- pruning
        keeps only the most recent few, though it never touches the best one.
        """
        entry = self.best_round or (self.round_history[-1] if self.round_history else None)
        if not entry:
            return None

        weights = entry.get('weights')
        if not weights or not os.path.isfile(weights):
            return None

        return entry

    def session_stem(self, entry):
        """The name of the run a saved round came out of.

        The round's own run directory name -- `round_07_20260908_121045` -- with
        the task in front of it. That name is generated when the round starts,
        so it points back at the exact run folder that produced the model, and
        the timestamp keeps two runs of the same round number apart.

        This used to prefix every saved filename, because `best.pt` alone is
        unidentifiable a month later. Now that each save gets a folder of its
        own the folder carries the identity and the filenames can be plain, so
        this is recorded in session.json as `run_name` instead -- the link back
        to the run is worth keeping either way. The project's own filename was
        tried and is the wrong thing to reach for, since a project can be
        renamed, copied, or never saved at all, and none of that says anything
        about the session.
        """
        run_dir = entry.get('run_dir') if entry else None
        run_name = os.path.basename(os.path.normpath(run_dir)) if run_dir else ''

        if not run_name:
            # A record with no run directory: fall back to naming the moment it
            # was saved, which is still traceable and still unique.
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            run_name = f"round_{(entry or {}).get('round', 0):02d}_{stamp}"

        return f"{self.task}_{run_name}"

    def session_settings(self):
        """The settings this session ran with, so a saved model can be repeated."""
        return {
            'model': self.chosen_model(),
            'warm_start': self.warm_start_combo.currentText(),
            'weights': self.weights_combo.currentText(),
            'train_on_predictions': self.train_on_combo.currentText() == "True",
            'train_on_confidence': ("Auto" if self.train_on_spinbox.value() == AUTO_CONF
                                    else round(self.train_on_spinbox.value(), 2)),
            'fit_boxes': self.fit_combo is not None and self.fit_combo.currentText() == "True",
            'epochs': self.epochs_spinbox.value(),
            'patience': self.patience_spinbox.value(),
            'imgsz': self.imgsz_spinbox.value(),
            'batch': self.batch_spinbox.value(),
            'optimizer': self.optimizer_combo.currentText(),
            'dropout': self.dropout_spinbox.value(),
            'freeze_layers': self.freeze_layers_spinbox.value(),
            'weighted': self.weighted_combo.currentText() == "True",
            'pu_dataset': self.pu_dataset_requested(),
            'pu_ignore_conf': self.pu_ignore_conf() if self.pu_dataset_requested() else None,
            'single_cls': self.single_class_combo.currentText() == "True",
            'mask_ratio': self.mask_ratio_spinbox.value(),
            'workers': self.workers_spinbox.value(),
            'look_in': self.look_in_combo.currentData() or "This Project",
            'pick': self.pick_combo.currentText(),
            'image_budget': self.budget_spinbox.value(),
            'auto_train': self.auto_train_combo.currentText() == "True",
            'auto_train_per_label': self.auto_train_spinbox.value(),
        }

    def session_summary(self, entry):
        """Everything about the session that is not the weights themselves."""
        def thresholds():
            reader = self.main_window
            values = {}
            for name, method in (('uncertainty', 'get_uncertainty_thresh'),
                                 ('iou', 'get_iou_thresh'),
                                 ('area', 'get_area_thresh')):
                try:
                    values[name] = getattr(reader, method)()
                except Exception:
                    values[name] = None
            return values

        return {
            'saved': datetime.datetime.now().isoformat(timespec='seconds'),
            'task': self.task,
            # Which run folder produced these weights. The saved filenames used
            # to carry this and no longer need to; losing it altogether would
            # make a saved model untraceable back to the round that trained it.
            'run_name': self.session_stem(entry),
            'project': getattr(self.main_window, 'current_project_path', '') or '',
            'best_round': entry.get('round'),
            'labels': list(entry.get('labels') or []),
            # How the saved model was trained, which `settings` cannot say: that
            # is the widget now, and the toggle can change mid-session.
            'pu_dataset': bool(entry.get('pu_dataset')),
            'pu_ignore_conf': entry.get('pu_ignore_conf'),
            'last_epoch': bool(entry.get('last_epoch')),
            'averaged': entry.get('averaged', 0),
            'val_complete': bool(entry.get('val_complete')),
            'metrics': {
                'precision': entry.get('precision'),
                'recall': entry.get('recall'),
                'map50': entry.get('map50'),
                'map5095': entry.get('map5095'),
                'fitness': entry.get('fitness'),
                'epoch': entry.get('epoch'),
            },
            'rounds': [{
                'round': record.get('round'),
                'base_model': record.get('base_model'),
                'train_images': record.get('train_images'),
                'background': record.get('background'),
                'annotations': record.get('annotations'),
                'own_predictions': record.get('own_predictions', 0),
                'own_predictions_conf': record.get('own_predictions_conf'),
                'precision': record.get('precision'),
                'recall': record.get('recall'),
                'map50': record.get('map50'),
                'map5095': record.get('map5095'),
                'fitness': record.get('fitness'),
                'epoch': record.get('epoch'),
                'pu_dataset': bool(record.get('pu_dataset')),
                'pu_ignore_conf': record.get('pu_ignore_conf'),
                'fine_tuned': bool(record.get('fine_tuned')),
                'last_epoch': bool(record.get('last_epoch')),
                'averaged': record.get('averaged', 0),
                'val_complete': bool(record.get('val_complete')),
                'stopped': record.get('stopped'),
                'labels': list(record.get('labels') or []),
            } for record in self.round_history],
            'settings': self.session_settings(),
            'thresholds': thresholds(),
        }

    def save_session(self):
        """Copy the best model and its round's results somewhere they are kept.

        Rounds are written to a cache that prunes its own older weights and that
        New Session offers to empty, so without this there is no way for a
        session's model to outlive it except by knowing where to dig.

        The user picks where saves live, not what one save is called: each save
        makes its own timestamped folder underneath. See write_session().
        """
        entry = self.saveable_round()
        if entry is None:
            QMessageBox.information(
                self, "Save Session",
                "There is no finished round with weights to save yet.")
            return

        directory = QFileDialog.getExistingDirectory(
            self, "Choose a folder to save this session into")
        if not directory:
            return

        try:
            target = self.write_session(directory, entry)
        except Exception as e:
            print(f"Error saving the session: {e}")
            QMessageBox.critical(self, "Save Session", f"Could not save the session:\n\n{e}")
            return

        QMessageBox.information(
            self, "Save Session",
            f"Session saved to:\n\n{target}")

    def session_folder_name(self, entry):
        """The name of the folder one save writes into.

        Stamped with the moment of saving and named for the task and round it
        holds, so a destination folder collecting many saves sorts
        chronologically and every entry says what it is without being opened.

        The round's own run name carries a timestamp too -- the moment the round
        *started* -- but two timestamps in one folder name is noise, so that one
        goes into session.json as `run_name`.
        """
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        return f"{stamp}_{self.task}_round_{(entry or {}).get('round', 0):02d}"

    @staticmethod
    def unique_directory(parent, name):
        """`parent/name`, suffixed if something is already there.

        Two saves inside the same second are unlikely rather than impossible,
        and quietly writing the second one into the first one's folder would
        interleave two models' artefacts under identical filenames.
        """
        candidate = os.path.join(parent, name)
        if not os.path.exists(candidate):
            return candidate
        for index in range(2, 1000):
            candidate = os.path.join(parent, f"{name}_{index}")
            if not os.path.exists(candidate):
                return candidate
        raise OSError(f"No unused name left for '{name}' in {parent}")

    def write_session(self, directory, entry):
        """Create a timestamped folder under `directory` and fill it.

        Everything one save produces goes into a folder of its own: the model,
        the round's results.csv and its plots, and the summary.

        This used to write straight into the chosen directory with every
        filename prefixed by the task and run name. That kept saves from
        colliding, but it left the user to reassemble a session by reading
        prefixes off a flat list -- and after a few saves the folder was a wall
        of near-identical long names. A folder per save does the same job of
        keeping them apart, gets the grouping for free, and lets the filenames
        inside be plain.

        Returns the folder it created.
        """
        target = self.unique_directory(directory, self.session_folder_name(entry))
        os.makedirs(target)

        # best.pt, last.pt or average.pt, whichever this round kept.
        shutil.copy2(entry['weights'], os.path.join(target, os.path.basename(entry['weights'])))

        run_dir = entry.get('run_dir')
        if run_dir and os.path.isdir(run_dir):
            for name in sorted(os.listdir(run_dir)):
                source = os.path.join(run_dir, name)
                if not os.path.isfile(source):
                    # weights/ is the round's own checkpoints; the one it kept
                    # is already copied above.
                    continue
                if name == 'results.csv' or os.path.splitext(name)[1].lower() in PLOT_SUFFIXES:
                    shutil.copy2(source, os.path.join(target, name))

        with open(os.path.join(target, "session.json"), 'w') as handle:
            json.dump(self.session_summary(entry), handle, indent=2)

        return target

    # ------------------------------------------------------------------
    # Starting over
    # ------------------------------------------------------------------

    @staticmethod
    def directory_size(directory):
        """Bytes held under a directory; 0 if it is missing or unreadable."""
        total = 0
        for root, _dirs, files in os.walk(directory):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    continue
        return total

    def session_run_dirs(self):
        """The run directories this session has written, absolute."""
        dirs = {entry['run_dir'] for entry in self.round_history if entry.get('run_dir')}
        if self._pending and self._pending.get('run_dir'):
            dirs.add(os.path.abspath(self._pending['run_dir']))
        return dirs

    def weights_on_disk(self, run_dirs):
        """[(weights directory, bytes)] for the run directories that still hold any."""
        found = []
        for run_dir in sorted(run_dirs):
            weights = os.path.join(run_dir, 'weights')
            if not os.path.isdir(weights):
                continue
            size = self.directory_size(weights)
            if size:
                found.append((weights, size))
        return found

    def stale_round_weights(self):
        """[(weights directory, bytes)] for rounds no session can reach any more.

        A session is ephemeral by design, and its round history goes with it --
        so weights from a session that has ended cannot be warm started from,
        deployed, or even named by the dialog: nothing reads a run directory
        back off disk. They are also the entire cost of keeping rounds around.
        Measured on a real project: 10.9 MB of checkpoints against 3 MB of
        results.csv and plots per round, and eight abandoned sessions had left
        260 MB of weights nothing could ever load again.

        That asymmetry is the policy. The sweep takes `weights/` and leaves the
        run directory, because results.csv and the plots are what the plan says
        survives a session and they cost almost nothing to keep.
        """
        root = self.runs_root()
        if not os.path.isdir(root):
            return []

        mine = self.session_run_dirs()
        candidates = []
        for name in os.listdir(root):
            run_dir = os.path.abspath(os.path.join(root, name))
            if not name.startswith('round_') or not os.path.isdir(run_dir):
                continue
            if run_dir in mine:
                continue
            candidates.append(run_dir)

        return self.weights_on_disk(candidates)

    @staticmethod
    def as_megabytes(size):
        """A size in MB, for a sentence rather than a table."""
        return f"{size / (1024 * 1024):.0f} MB"

    def delete_weights(self, entries):
        """Remove the weights directories in `entries`, returning what went.

        Failures are reported and skipped rather than raised: a checkpoint held
        open by something else is a reason to keep the other ones, not to
        abandon the sweep.
        """
        removed = 0
        freed = 0
        for directory, size in entries:
            try:
                shutil.rmtree(directory)
            except Exception as e:
                print(f"Warning: could not delete {directory}: {e}")
                continue
            removed += 1
            freed += size

        for entry in self.round_history:
            weights = entry.get('weights')
            if weights and not os.path.isfile(weights):
                entry['weights'] = None

        return removed, freed

    def new_session(self):
        """Discard this session and start a fresh one, with the disk clean-up.

        The dialog is built once per task on the MainWindow and re-shown, so
        closing it never ended a session: the round counter and the best model
        carried straight into what looked like a new sitting. This is the seam
        that actually ends one.

        The clean-up rides along here because this is the only moment the answer
        to "which rounds no longer matter?" is knowable: the session that owned
        them is the one being thrown away.
        """
        if self.busy:
            QMessageBox.information(
                self, "Round Still Running",
                "A round is running. Stop it before starting a new session.")
            return

        rounds = len(self.round_history)
        mine = self.weights_on_disk(self.session_run_dirs())
        stale = self.stale_round_weights()

        prompt = SessionResetPrompt(
            rounds=rounds,
            mine=sum(size for _dir, size in mine),
            mine_count=len(mine),
            stale=sum(size for _dir, size in stale),
            stale_count=len(stale),
            parent=self)
        if prompt.exec_() != QDialog.Accepted:
            return

        entries = []
        if prompt.delete_mine():
            entries += mine
        if prompt.delete_stale():
            entries += stale

        removed, freed = self.delete_weights(entries)
        self.reset_session()

        message = "New session started."
        if removed:
            message += f" Freed {self.as_megabytes(freed)} from {removed} round folders."
        self.show_status(f"Active Learning: {message}")
        print(f"Active Learning: {message}")

    def reset_session(self):
        """Forget everything one sitting accumulated, and redraw.

        Annotations and marks are deliberately not touched: both are about the
        images, not about this sitting. What goes is the session's own
        bookkeeping, the rounds and the model they produced.
        """
        self.round_history = []
        self.best_round = None
        self.last_model_path = None
        self.last_round_outcome = None
        self.last_predicted_images = []
        self.last_source = None
        self.sampled = {}
        self.last_skipped = {}
        self.baseline_counts = None
        # The frozen class order goes too. It exists to keep round n+1's class
        # indices lined up with round n's weights, and there are no weights now.
        self.class_memory = []

        self.populate_history_table()
        self.rerun_button.setEnabled(False)
        self.epoch_bar.setVisible(False)
        self.progress_label.setVisible(False)
        self.refresh_dataset(quiet=False)
        self.update_pu_availability()
        self.update_next_step()
        self.update_status_message()

    def stop_round(self):
        """Ask the running round to end after the current epoch, or the search to end now."""
        if self.scan is not None:
            self.stop_button.setEnabled(False)
            self.scan.request_stop()
            self.progress_label.setText("Stopping. Picking from the images seen so far.")
            return
        if self.worker is None:
            return
        if self._pending:
            self._pending['stopped'] = True
        self.stop_button.setEnabled(False)
        self.worker.request_stop()
        self.progress_label.setText(
            "Stopping after this epoch. What has been trained so far is still saved.")
        self.show_status("Active Learning: stopping the round after this epoch...")

    def on_training_status(self, message):
        """Relay the worker's status to the panel that is already being watched."""
        self.progress_label.setText(message)
        self.progress_label.setVisible(True)
        self.post_status(message)

    def on_epoch_completed(self, epoch, total_epochs, losses, learning_rate):
        """Show per-epoch progress, which is the only sign a round is alive."""
        parts = [f"Epoch {epoch}/{total_epochs}"]
        if losses:
            parts.append(", ".join(f"{name} {value}" for name, value in list(losses.items())[:3]))
        parts.append(f"lr {learning_rate:.5f}")
        round_number = self._pending['round'] if self._pending else len(self.round_history) + 1
        self.epoch_bar.setValue(epoch)
        line = f"Round {round_number} · " + " · ".join(parts)
        self.progress_label.setText(line)
        self.progress_label.setVisible(True)

        # The same detail in the status bar, where it is visible with the dialog
        # behind the canvas -- which is where it will be for most of a round.
        # Without the round number: the headline segment beside it already says
        # which round this is, and saying it twice is what makes a status line
        # stop being read.
        self.post_status(" · ".join(parts))

    def training_params(self, data_path, model, run_name):
        """The parameter set for one round.

        Deliberately the same set the Train Model dialog sends, key for key, so
        a round is not a differently-configured kind of training that happens to
        share a worker -- and so a parameter added there is a visible omission
        here rather than a silent difference in behaviour.
        """
        params = {
            'exist_ok': TRAINING_DEFAULTS['exist_ok'],
            'plots': TRAINING_DEFAULTS['plots'],
            'task': self.task,
            'data': data_path,
            'model': model,
            # Absolute, and anchored to the project rather than to the working
            # directory. Ultralytics resolves a relative `project` under its own
            # runs directory -- the round would land in
            # runs/detect/.cache/active_learning/... while everything here
            # looked in .cache/active_learning/..., so results.csv and best.pt
            # were never found and the whole post-round chain did nothing.
            'project': os.path.abspath(self.runs_root()),
            'name': run_name,
            'epochs': self.epochs_spinbox.value(),
            'patience': self.patience_spinbox.value(),
            'imgsz': self.imgsz_spinbox.value(),
            'batch': self.batch_spinbox.value(),
            'single_cls': self.single_class_combo.currentText() == "True",
            'mask_ratio': self.mask_ratio_spinbox.value(),
            'weighted': self.weighted_combo.currentText() == "True",
            # Ours, not Ultralytics': the worker pops these before model.train().
            'pu_dataset': self.pu_dataset_requested(),
            'pu_ignore_conf': self.pu_ignore_conf(),
            'union_stopping': TRAINING_DEFAULTS['union_stopping'],
            'freeze_layers': self.freeze_layers_spinbox.value(),
            'dropout': self.dropout_spinbox.value(),
            'optimizer': self.optimizer_combo.currentText(),
            'workers': self.workers_spinbox.value(),
            'cache': self.cache_combo.currentData(),
            'save': self.save_combo.currentText() == "True",
            'save_period': self.save_period_spinbox.value(),
            'val': self.val_combo.currentText() == "True",
            'verbose': self.verbose_combo.currentText() == "True",
        }
        return params

    def on_training_error(self, message):
        """A failed round must leave the session usable.

        Out of memory is the expected failure rather than an exotic one, and
        halving the batch is what a person does next anyway -- so it is offered
        here instead of leaving them to find the spinbox.
        """
        round_number = self._pending['round'] if self._pending else len(self.round_history) + 1
        self.finish_round()

        # Recorded as an outcome rather than only shown in a message box: the
        # panel is what the user looks at afterwards, and a dismissed dialog
        # used to leave it describing the round before last as though this one
        # had never run.
        self.last_round_outcome = {
            'round': round_number,
            'failed': True,
            'map50': None,
            'fitness': None,
            'weights': None,
            'predictions': 0,
            'predicted_on': 0,
            'candidates': 0,
            'skipped': {},
            'deployed': False,
            'stopped': False,
        }
        self.update_next_step()

        batch = self.batch_spinbox.value()
        if self.looks_like_oom(message) and batch > 1:
            reply = QMessageBox.question(
                self, "Out of Memory",
                f"Training ran out of memory at batch {batch}.\n\n"
                f"Retry this round at batch {batch // 2}?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if reply == QMessageBox.Yes:
                self.batch_spinbox.setValue(batch // 2)
                self.start_round()
                return

        QMessageBox.critical(self, "Training Failed",
                             f"{message}\n\nThe round was abandoned; your annotations are unchanged.")

    def on_training_completed(self):
        """Record the round, then predict if that was asked for."""
        pending = getattr(self, '_pending', None)
        weights = None
        improved = False
        if pending:
            weights = self.round_checkpoint(pending['run_dir'], last=bool(pending.get('last_epoch')))
            average, scores = self.usable_average(pending) if weights else (None, None)
            weights = average or weights

            self.record_round(pending, weights, scores)
            improved = self.round_improved()
            self.round_history[-1]['adopted'] = bool(weights and improved)
            if weights and improved:
                self.last_model_path = weights
                self.best_round = self.round_history[-1]
                for annotation_id in pending.get('answered', ()):
                    self.sampled.pop(annotation_id, None)
                self.update_pu_availability()

        self.finish_round()

        # Start the outcome fresh: the passes below fill in what they produced,
        # and a stale count from the previous round would read as this one's.
        self.last_round_outcome = {
            'round': pending['round'] if pending else len(self.round_history),
            'map50': self.round_history[-1]['map50'] if self.round_history else None,
            'fitness': self.round_history[-1]['fitness'] if self.round_history else None,
            'recall': self.round_history[-1].get('recall') if self.round_history else None,
            'precision': self.round_history[-1].get('precision') if self.round_history else None,
            'weights': weights,
            'predictions': 0,
            'predicted_on': 0,
            'candidates': 0,
            'skipped': {},
            'deployed': False,
            'improved': improved,
            'stopped': bool(pending.get('stopped')) if pending else False,
            # The round whose model is still in use, when this one lost to it.
            'set_aside_for': (self.best_round.get('round')
                              if weights and not improved and self.best_round else None),
            'plateau': self.plateau(self.round_history),
        }

        # Everything downstream uses the best model, not the newest one. A round
        # that came out worse is recorded and then set aside: warm-starting from
        # it, predicting with it or deploying it would all be a step backwards
        # that nothing later in the session could undo.
        #
        # Set aside is not the end of the loop, though: the best model predicts
        # onto the next images exactly as it did after its own round. It used to
        # predict nothing here, and then nothing had changed by the next press of
        # Train -- training is deterministic, so that round repeated this one
        # bit for bit and was set aside again, and the session stalled for good.
        self._post_round = True
        try:
            if weights and improved:
                # Always, rather than behind a switch. A round that produced a
                # better model and then left it unloaded is a round whose result
                # cannot be used anywhere else in the application, and the pair
                # of Predict / Deploy switches read as if they were alternatives
                # when they are two unrelated things.
                self.last_round_outcome['deployed'] = self.deploy_model(weights, quiet=True)
            predict_with = self.post_round_weights(weights, self.last_model_path)
            if predict_with:
                self.after_training(predict_with)
        finally:
            # A search is still running if one was started; finish_search ends
            # the round when it is done.
            if self.scan is None:
                self.finish_post_round()

    def finish_post_round(self):
        """End a round, once its predictions are in or there are none to make."""
        self._post_round = False
        self.update_next_step()
        self.update_status_message()
        # The summary is on this tab, so land the user where the answer is.
        self.tabs.setCurrentIndex(1)

    def round_improved(self):
        """Whether the round just recorded beat the best comparable one before it.

        Comparable means the same label set **and** the same training mode: a
        round that added a class is a different measurement, not a worse one,
        so it is always adopted. So is a round with no metric at all --
        validation turned off, or results.csv unreadable -- because refusing to
        adopt on missing evidence would leave a session that can never adopt
        anything.

        PU Dataset rounds count as a different mode for the same reason, and it
        matters more than it looks. PU trades mAP for recall on purpose: a model
        that starts finding objects nobody boxed is scored down for it, because
        those finds land against val labels that do not contain them. So the
        first PU round almost always reports a lower mAP than the plain rounds
        before it, and comparing the two would leave the session permanently
        refusing to adopt a PU round and quietly predicting with the old model.
        PU rounds are ranked against PU rounds, rounds scored on complete images
        against each other, and so are rounds that kept their last epoch, whose
        score is not the highest of thirty; see round_mode.
        """
        if len(self.round_history) < 2:
            return True

        latest = self.round_history[-1]
        metric = Base.round_score(latest)
        if metric is None:
            return True

        comparable = [entry for entry in self.round_history[:-1]
                      if Base.round_score(entry) is not None
                      and Base.rounds_comparable(entry, latest)]
        if not comparable:
            return True

        best = max(comparable, key=Base.round_score)
        return metric > Base.round_score(best)

    @staticmethod
    def plateau(history):
        """(the rounds, the round before them) when the latest ones brought no clear gain.

        None otherwise. A gain is measured from the last round that made a clear one, so
        several small steps in the same direction add up to one. Only among rounds that
        can be compared with the latest, and that were left to finish.
        """
        if not history or history[-1].get('stopped'):
            return None
        rounds = [entry for entry in history
                  if Base.round_score(entry) is not None and not entry.get('stopped')
                  and Base.rounds_comparable(entry, history[-1])]
        if not rounds or rounds[-1] is not history[-1]:
            return None

        last_gain, since = rounds[0], []
        for entry in rounds[1:]:
            if Base.round_score(entry) - Base.round_score(last_gain) >= CLEAR_GAIN - 1e-9:
                last_gain, since = entry, []
            else:
                since.append(entry)
        if len(since) < PLATEAU_ROUNDS:
            return None
        return [entry['round'] for entry in since], last_gain['round']

    def usable_average(self, pending):
        """(weights, scores) of this round's average, or (None, None) to keep the round alone.

        Clears pending['averaged'] in the second case, so the round is recorded as
        what it is.
        """
        if not pending.get('averaged'):
            return None, None
        weights, scores = read_average(pending['run_dir'])
        alone = self.round_score(self.read_metrics(pending['run_dir'], last=True))
        average = self.round_score(scores)
        if weights and (alone is None or (average is not None and average >= AVERAGE_FLOOR * alone)):
            return weights, scores

        if weights:
            print(f"Active Learning: the average scored {average or 0:.3f} against {alone:.3f} for the "
                  f"round alone, so the round alone is kept.")
        pending['averaged'] = 0
        return None, None

    @staticmethod
    def post_round_weights(weights, best_weights):
        """The weights the prediction pass after a round uses, or None.

        Always the best model's: the round's own when it was adopted, since by
        then `best_weights` already is it, and otherwise the model it lost to,
        which is the one still deployed. None when the round produced no
        weights, because a run that failed has nothing to follow up.
        """
        if not weights or not best_weights or not os.path.isfile(best_weights):
            return None
        return best_weights

    @staticmethod
    def round_mode(entry):
        """What a score depends on besides labels: (PU, scored on complete images alone,
        read off the last epoch or an average of them)."""
        return (bool(entry.get('pu_dataset')), bool(entry.get('val_complete')),
                bool(entry.get('last_epoch')))

    @staticmethod
    def rounds_comparable(entry, other):
        """Whether two rounds' scores measure the same thing: same labels, same mode."""
        return (entry.get('labels') == other.get('labels')
                and Base.round_mode(entry) == Base.round_mode(other))

    def record_outcome(self, **fields):
        """Fold what a post-round pass produced into this round's summary."""
        if self.last_round_outcome is None:
            return
        self.last_round_outcome.update(fields)

    @staticmethod
    def next_step_parts(outcome):
        """(headline, detail, action) for one finished round.

        Written as an instruction rather than a report. The counts alone leave
        the user to work out that unconfirmed predictions are the input to the
        next round, which is the one thing the loop depends on them doing -- and
        the round that produces nothing needs to say so most of all, since that
        is the one where it is least obvious what went wrong.

        Split into three because the panel shows them in three different places:
        the headline is a coloured state line, the numbers inside it have their
        own tiles, and only the detail and the instruction are left as prose.
        """
        parts = [f"Round {outcome['round']} " + ("stopped early" if outcome.get('stopped')
                                                  else "finished")]
        if outcome.get('map50') is not None:
            parts.append(f"mAP50 {outcome['map50']:.3f}")
        # Both, because mAP50 alone is the number that stops moving: it is the
        # one people read, and the one that says a round changed nothing when
        # the model has in fact improved.
        if outcome.get('fitness') is not None:
            parts.append(f"mAP50-95 {outcome['fitness']:.3f}")
        if outcome.get('deployed'):
            parts.append("model deployed")
        if outcome.get('set_aside_for'):
            parts.append("set aside")
        headline = " · ".join(parts) + "."

        predictions = outcome.get('predictions', 0)

        skipped = Base.skipped_note(outcome.get('skipped'))
        # First, whichever branch follows: the predictions below are not this
        # round's, and nothing else on the panel would say so.
        aside = (Base.set_aside_note(outcome) + Base.plateau_note(outcome)
                 + Base.search_note(outcome))
        repeats = outcome.get('repeats', 0)
        looked_at = outcome.get('looked_at') or outcome.get('candidates', 0)

        if predictions:
            detail = aside + (f"{predictions} predictions are waiting on "
                              f"{outcome.get('predicted_on', 0)} images. ")
            if repeats:
                detail += f"{repeats} more were left out because you deleted them before. "
            action = ("Next: press Review Sample to check a mix of them in the Gallery, or walk "
                      "the queue with Next and Previous. Mark each prediction verified or for "
                      "review, and delete the wrong ones.")
        elif repeats:
            detail = aside + (f"The model found only what you had deleted before "
                              f"({repeats} predictions). " + skipped)
            action = ("Next: annotate more examples and train again, or choose a folder of "
                      "other images under Look In on the Setup tab.")
        elif outcome.get('weights') and not looked_at:
            # What was skipped is the whole answer here, and it used to be
            # invisible: a project where every image already carries unreviewed
            # predictions has nothing left to spend a budget on, and so does one
            # where the only candidate was the image on screen.
            where = f" in {outcome['folder']}" if outcome.get('folder') else ""
            detail = aside + f"No images were left to look at{where}. " + skipped
            action = ("Next: review what is already waiting, or choose a folder of other "
                      "images under Look In on the Setup tab.")
        elif outcome.get('weights'):
            # The threshold is named because it is the usual answer and the
            # least visible one: the round ran, the model predicted, and every
            # detection fell below the bar the user set somewhere else.
            detail = aside + (f"The model found nothing new above the uncertainty threshold on "
                              f"the {plural(looked_at, 'image')} it looked at "
                              f"(threshold {outcome.get('threshold', 0):.2f}). " + skipped)
            action = ("Next: lower the uncertainty threshold and press Re-run "
                      "Predictions, or annotate more examples and train again.")
        else:
            detail = "Training produced no weights. "
            action = "Next: check the console output for what went wrong."

        if outcome.get('plateau') and outcome.get('weights'):
            action = ("Next: stop here and press Save Session, or give the next round something new. "
                      "Check a Review Sample, annotate objects the model missed, or choose a folder "
                      "of different images under Look In on the Setup tab.")

        return headline, detail, action

    @staticmethod
    def set_aside_note(outcome):
        """Why the model in use is an earlier round's, or "" when it is not.

        A round that loses to an earlier one used to end with nothing on the
        panel but "No images were left to predict on", which was not true and
        sent the user looking for a problem with their images.
        """
        kept = (outcome or {}).get('set_aside_for')
        if not kept:
            return ""
        note = (f"It scored below round {kept}, so it was set aside and round {kept}'s "
                f"model stays deployed")
        if outcome.get('predictions'):
            note += ". That model made the predictions waiting for review"
        return note + ". "

    @staticmethod
    def plateau_note(outcome):
        """That the last rounds did not help, or "" while they do."""
        rounds, last_gain = (outcome or {}).get('plateau') or ((), None)
        if not rounds:
            return ""
        numbers = ", ".join(str(number) for number in rounds[:-1]) + f" and {rounds[-1]}"
        return (f"Rounds {numbers} brought no clear gain over round {last_gain}, so more of the "
                f"same will probably not help. ")

    @staticmethod
    def search_note(outcome):
        """What the search for images has to add, or "" when it went as it should.

        The images drawn by chance that came back empty are named because the
        Needs Review filter hides them, and an object the model missed is the one
        thing they are there to show.
        """
        note = ""
        if (outcome or {}).get('scan_error'):
            note += f"Looking for images ended early: {outcome['scan_error']}. "
        empty = (outcome or {}).get('empty') or []
        if empty:
            names = ", ".join(empty[:3]) + (f" and {len(empty) - 3} more" if len(empty) > 3 else "")
            note += (f"Nothing was found on {plural(len(empty), 'image')} drawn by chance ({names}): "
                     f"worth a look for objects the model missed. ")
        return note

    @staticmethod
    def skipped_note(skipped):
        """What the search passed over, as a sentence, or "" if it passed over nothing.

        The open image is the one worth naming: it is skipped so predictions do
        not land under the cursor mid-edit, and somebody who has just run a model
        on that image by hand and then watched a round produce nothing there has
        no way to find that out.
        """
        if not skipped:
            return ""

        parts = []
        if skipped.get('open'):
            parts.append("the image you have open")
        if skipped.get('awaiting'):
            parts.append(f"{skipped['awaiting']} already awaiting review")
        if skipped.get('negative'):
            parts.append(f"{skipped['negative']} marked negative")
        if skipped.get('complete'):
            parts.append(f"{skipped['complete']} marked complete")
        if skipped.get('already'):
            parts.append(f"{skipped['already']} already in the project")
        if skipped.get('unreadable'):
            parts.append(f"{skipped['unreadable']} that could not be read")
        if not parts:
            return ""
        return "Skipped: " + ", ".join(parts) + ". "

    def set_headline(self, state, text):
        """Set the callout's state: its tint, its glyph, its pill and its heading."""
        colour = STATE_COLOR[state]
        self.callout_frame.setStyleSheet(callout_style(colour))
        self.callout_icon.setText(STATE_ICON[state])
        self.callout_icon.setStyleSheet(callout_badge_style(colour))
        self.headline_label.setText(text)
        self.headline_label.setStyleSheet(f"color: {colour.name()};")
        self.state_pill.setText(STATE_WORD[state])
        self.state_pill.setStyleSheet(state_pill_style(colour))
        self.state_pill.setToolTip(STATE_TOOLTIP[state])
        self.post_status()

    @staticmethod
    def next_step_state(outcome):
        """Which of the five states a finished round left the session in.

        A round that trained and one that fell over used to read the same at a
        glance: one paragraph, same weight, same colour. The distinction that
        matters is whether there is something to do, something to fix, or
        nothing to worry about.
        """
        if not outcome:
            return 'idle', "No rounds yet"
        number = outcome.get('round', 0)
        if outcome.get('failed'):
            return 'error', f"Round {number} failed"
        if not outcome.get('weights'):
            return 'error', f"Round {number} produced no weights"
        if outcome.get('stopped'):
            return 'warn', f"Round {number} stopped early"
        if outcome.get('set_aside_for'):
            return 'warn', f"Round {number} set aside"
        return 'ok', f"Round {number} finished" + (", no clear gain" if outcome.get('plateau') else "")

    def latest_delta(self):
        """The change the last scored round made, for the Change tile.

        Rounds with no metric are skipped rather than ending the chain: a round
        that failed or was stopped before it validated should not blank a
        comparison the two rounds either side of it can still make.

        Anything metric_delta cannot express as a signed number -- no comparable
        round, or a round that changed its label set -- comes back blank. The
        table has room to say "new labels"; a tile the width of four characters
        does not, and a tile is read as a number.
        """
        scored = [entry for entry in self.round_history
                  if Base.round_score(entry) is not None]
        # Within the latest round's mode only: a PU round's mAP drop against a
        # plain round is the trade it was asked to make, not a loss.
        if scored:
            mode = Base.round_mode(scored[-1])
            scored = [entry for entry in scored if Base.round_mode(entry) == mode]
        if len(scored) < 2:
            return BLANK_STAT
        change = self.metric_delta(Base.round_score(scored[-1]),
                                   Base.round_score(scored[-2]),
                                   scored[-1].get('labels'), scored[-2].get('labels'))
        return change if change[:1] in "+-" and change != "-" else BLANK_STAT

    def update_stat_tiles(self):
        """Fill the four numbers, colouring the change by which way it went."""
        metric = None
        for entry in reversed(self.round_history):
            if entry.get('map50') is not None:
                metric = entry['map50']
                break

        delta = self.latest_delta()
        self.stat_values['map50'].setText(BLANK_STAT if metric is None else f"{metric:.3f}")
        self.stat_values['delta'].setText(delta)
        self.stat_values['awaiting'].setText(str(self.awaiting.get('total', 0)))
        self.stat_values['images'].setText(str(self.awaiting.get('images', 0)))

        if delta.startswith("+"):
            colour = STATE_OK
        elif delta.startswith("-") and delta != BLANK_STAT:
            colour = STATE_ERROR
        else:
            colour = app_theme.TEXT_SECONDARY_COLOR
        self.stat_values['delta'].setStyleSheet(f"color: {colour.name()};")

    def update_review_controls(self):
        """Say where the queue stands, and disable what would do nothing."""
        total = self.awaiting.get('total', 0)
        images = self.awaiting.get('images', 0)

        if total:
            plural = "image" if images == 1 else "images"
            self.queue_label.setText(
                f"{total} predictions awaiting review across {images} {plural}")
        else:
            self.queue_label.setText(
                "Nothing awaiting review - train a round to get predictions to confirm")

        position = self.review_position() if total else ""
        self.position_label.setText(position or "--")
        self.position_label.setStyleSheet(review_position_style(bool(position)))

        for button in (self.sample_button, self.previous_button, self.next_button,
                       self.verify_button, self.mark_review_button):
            button.setEnabled(bool(total))

        self.rerun_button.setEnabled(bool(self.last_model_path) and not self.busy)

    def keep_in_front(self):
        """Take focus back after an action that moved the canvas.

        Opening an image activates the main window, and the user pressed a
        button in here: the next press should land in the same place as the
        last one, without a trip through the taskbar. Minimized is left alone --
        that is the user saying they want the dialog out of the way.

        Only while this application is the one being used. The dialog is owned
        by the main window, so it cannot fall behind it and does not need
        raising for that -- but activateWindow() would still pull focus out of
        whatever else the user had switched to, which is the same rudeness as
        floating above the desktop, just intermittent.
        """
        if not self.isVisible() or self.isMinimized():
            return

        try:
            active = QApplication.activeWindow()
        except Exception:
            active = None
        if active is None:
            return

        try:
            self.raise_()
            self.activateWindow()
        except Exception:
            pass

    def review_position(self):
        """"3 of 24", when the selection is somewhere in the queue."""
        annotation = self.selected_review_annotation()
        if annotation is None:
            return ""
        order = self.review_order()
        try:
            return f"{order.index(annotation) + 1} of {len(order)}"
        except ValueError:
            return ""

    # ------------------------------------------------------------------
    # Walking the queue
    # ------------------------------------------------------------------

    def review_order(self):
        """The unreviewed annotations, in the order Previous and Next walk them.

        Grouped by image, then least confident first within an image. Ordering
        purely by confidence would be a better use of attention in the abstract
        and a worse one in practice: it jumps between images on every press, and
        the cost of loading a new image dwarfs the difference between the third
        and fourth most uncertain box on the one already open.
        """
        annotations = self.unverified_annotations()
        annotations.sort(key=lambda a: (a.image_path,
                                        self.top_confidence(a) or 0.0,
                                        str(a.id)))
        return annotations

    def selected_review_annotation(self):
        """The selected annotation, if it is one the queue is about."""
        selected = list(getattr(self.annotation_window, 'selected_annotations', []))
        if not selected:
            return None
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        for annotation in selected:
            if isinstance(annotation, allowed_types) and not getattr(annotation, 'verified', True):
                return annotation
        return None

    def selected_waiting(self):
        """Every selected annotation still waiting for review, on whichever image.

        The Gallery selects across images, and the canvas only knows about the ones
        on the image it is showing.
        """
        manager = getattr(self.main_window, 'selection_manager', None)
        selected = set(manager.get_selected_ids()) if manager is not None else set()
        return [a for a in self.unverified_annotations() if a.id in selected]

    def open_review_sample(self):
        """Show a fair handful of the waiting predictions in the Gallery.

        Whatever the last sample still has waiting stays in, topped up with new
        ones: otherwise pressing the button again would quietly pass over the
        predictions that were hard to answer, which are the ones that say most.
        """
        review_label = self.label_window.get_review_label()
        waiting = [a for a in self.unverified_annotations() if a.label is not review_label]
        if not waiting:
            self.show_status("Active Learning: nothing is awaiting review.")
            return

        sample = [a for a in waiting if a.id in self.sampled]
        rest = [a for a in waiting if a.id not in self.sampled]
        sample += [rest[index] for index in review_sample(
            [self.top_confidence(a) or 0.0 for a in rest], [a.image_path for a in rest],
            SAMPLE_SIZE - len(sample))]
        for a in sample:
            self.sampled.setdefault(a.id, SimpleNamespace(
                id=a.id, image_path=a.image_path, label=a.label, cropped_bbox=list(a.cropped_bbox)))

        # Or Ctrl+Space would confirm whatever happened to be selected before
        self.main_window.selection_manager.clear_selection()
        gallery = self.main_window.annotation_viewer_window
        self.main_window.gallery_dock.toggleView(True)
        if gallery.sort_combo.currentText() == "None":
            gallery.sort_combo.setCurrentText("Confidence")
        gallery.show_only({a.id for a in sample})
        self.show_status(f"Active Learning: {len(sample)} of {plural(len(waiting), 'waiting prediction')} "
                         "in the Gallery. Right: Ctrl+Space. Wrong: Delete. Cannot tell: Mark as Review.")

    def go_to_annotation(self, annotation):
        """Open the annotation's image if needed, then select and centre it."""
        try:
            if annotation.image_path != getattr(self.annotation_window,
                                                'current_image_path', None):
                self.image_window.load_image_by_path(annotation.image_path)
            self.annotation_window.unselect_annotations()
            self.annotation_window.select_annotation(annotation)
            self.annotation_window.center_on_annotation(annotation)
        except Exception as e:
            print(f"Warning: could not open the next annotation for review: {e}")
            return False
        return True

    def step_review(self, delta):
        """Move to the next or previous annotation awaiting review.

        Wraps around, because a review pass is a loop rather than a list with
        an end: running off the last one and being told so is less useful than
        arriving back at the first one still waiting.
        """
        order = self.review_order()
        if not order:
            self.show_status("Active Learning: nothing is awaiting review.")
            return

        current = self.selected_review_annotation()
        if current is None or current not in order:
            target = order[0] if delta > 0 else order[-1]
        else:
            target = order[(order.index(current) + delta) % len(order)]

        self.go_to_annotation(target)
        self.update_review_controls()
        self.keep_in_front()

    def act_on_current_annotation(self, action, description):
        """Apply `action` to the annotation under review, then move on.

        The annotation leaves the queue as a result, so the next one to look at
        is whatever has taken its place -- not the one after it, which would skip
        an annotation on every press.

        Several at once, or one on an image that is not open, were picked in the
        Gallery. The next ones are there too, so the canvas stays where it is.
        """
        chosen = self.selected_waiting()
        if len(chosen) > 1 or (chosen and chosen[0].image_path
                               != getattr(self.annotation_window, 'current_image_path', None)):
            for annotation in chosen:
                action(annotation)
            for image_path in {annotation.image_path for annotation in chosen}:
                self.image_window.update_image_annotations(image_path, update_counts=False)
            self.refresh_dataset()
            self.show_status(f"Active Learning: {plural(len(chosen), 'prediction')} {description}.")
            return

        order = self.review_order()
        if not order:
            self.show_status("Active Learning: nothing is awaiting review.")
            return

        current = self.selected_review_annotation()
        index = order.index(current) if current in order else 0
        annotation = current if current in order else order[0]

        try:
            action(annotation)
        except Exception as e:
            self.show_status(f"Active Learning: could not {description}: {e}")
            return

        # The raster's unverified counters are what the Needs Review filter
        # reads, and update_user_confidence does not touch them. Refreshed here
        # rather than left to a signal, which only reaches annotations connected
        # to the image currently on the canvas.
        image_path = getattr(annotation, 'image_path', None)
        if image_path:
            try:
                self.image_window.update_image_annotations(image_path, update_counts=False)
            except Exception:
                pass

        remaining = self.review_order()
        if remaining:
            self.go_to_annotation(remaining[min(index, len(remaining) - 1)])
        self.keep_in_front()
        self.refresh_dataset()
        self.show_status(f"Active Learning: {description}. {len(remaining)} left to review.")

    def verify_current_annotation(self):
        """Confirm the prediction under review: the model was right."""
        self.act_on_current_annotation(
            lambda annotation: annotation.update_verified(True), "marked verified")

    def review_current_annotation(self):
        """Park the prediction under review as Review: no decision yet.

        Relabelling it Review takes it out of the queue without teaching the
        model anything, because project_annotations() excludes the Review label
        from every round. That is the honest answer to a prediction a person
        cannot judge, and it is otherwise unreachable without leaving the loop.
        """
        review_label = self.label_window.get_review_label()
        if review_label is None:
            self.show_status("Active Learning: this project has no Review label.")
            return
        self.act_on_current_annotation(
            lambda annotation: annotation.update_user_confidence(review_label),
            "marked for review")

    def next_step_instruction(self, outcome):
        """The one line telling the user what to do, with no numbers in it."""
        if not outcome:
            if self.awaiting.get('total'):
                return ("Next: press Review Sample to check a mix of what is waiting in the "
                        "Gallery, or walk the queue with Next and Previous. Mark each prediction "
                        "verified or for review." + self.auto_train_note())
            return ("Next: confirm a handful of examples of each label, then train the "
                    "first round from the Setup tab.")
        if outcome.get('failed'):
            return ("Next: the round was abandoned and your annotations are unchanged. "
                    "Check the console for the error, then train again.")

        auto = self.auto_conf_note() + self.auto_train_note()
        _headline, detail, action = self.next_step_parts(outcome)
        if outcome.get('predictions'):
            # The tiles carry the counts now. Repeating them in a sentence
            # underneath is the wall of text this panel was rebuilt to remove --
            # and it pushed the instruction, the only part that asks the user to
            # do something, to the end of a paragraph. A set aside round is the
            # exception: which model made the predictions is not a count. Nor are
            # the images it found nothing on.
            return (self.set_aside_note(outcome) + self.plateau_note(outcome)
                    + self.search_note(outcome) + action + auto)
        # The rounds that produced nothing are the exception: what went wrong is
        # not a number, and no tile can show it.
        return detail + action + auto

    def auto_conf_note(self):
        """How many answers Auto is short of, or "" when Train on Predictions is not on Auto.

        Without them the next round uses no predictions, which would otherwise only be
        said once it is training.
        """
        if (self.train_on_combo.currentText() != "True" or self.best_round is None
                or self.train_on_spinbox.value() != AUTO_CONF):
            return ""
        answers = len(self.sample_answers())
        if answers >= AUTO_ANSWERS:
            return f" Train on Predictions has the {answers} Review Sample answers it needs."
        return (f" Train on Predictions needs {AUTO_ANSWERS} Review Sample answers about this model "
                f"and has {answers}.")

    def auto_train_note(self):
        """What the automatic trigger is still waiting for, if it is on.

        Named rather than left implicit: a round that starts by itself is
        surprising if you did not know it could, and one that never starts is
        worse -- a rare label short of its target will hold the trigger
        indefinitely, and nothing else on screen would say so.
        """
        if self.auto_train_combo.currentText() != "True":
            return ""
        if not self._auto_shortfall:
            return " The next round will start on its own."

        short = sorted(self._auto_shortfall.items(), key=lambda item: -item[1])[:3]
        detail = ", ".join(f"{code} {count}" for code, count in short)
        if len(self._auto_shortfall) > len(short):
            detail += f", +{len(self._auto_shortfall) - len(short)} more"
        return (f" Auto Train is waiting on {len(self._auto_shortfall)} labels "
                f"({detail} to go).")

    @staticmethod
    def instruction_html(text):
        """The instruction, with "Next:" starting a paragraph of its own.

        It is the only line on the tab that asks the user to do something, and
        as a clause at the end of a sentence it read as more of the report in
        front of it. A blank line and a bold lead-in is the difference between
        a panel that reports and one that instructs.
        """
        lead, marker, rest = text.partition("Next:")
        lead = escape(lead.strip())
        if not marker:
            return lead
        instruction = "<b>Next:</b> " + escape(rest.strip())
        return "<br><br>".join(part for part in (lead, instruction) if part)

    def update_next_step(self):
        """Put the round's summary on the panel, and enable what it offers."""
        outcome = self.last_round_outcome

        if self.worker is not None:
            number = self._pending['round'] if self._pending else len(self.round_history) + 1
            self.set_headline('running', f"Round {number} training")
        elif self.scan is not None:
            self.set_headline('running', "Looking for images to review")
        else:
            state, headline = self.next_step_state(outcome)
            self.set_headline(state, headline)

        self.update_stat_tiles()
        # The outcome is only half written while a search is running
        self.next_step_label.setText(self.instruction_html(
            "Next: keep annotating, or press Stop to pick from the images seen so far."
            if self.scan is not None else self.next_step_instruction(outcome)))
        self.update_review_controls()
        self.post_status()

    # ------------------------------------------------------------------
    # The review queue
    # ------------------------------------------------------------------

    def unverified_annotations(self, image_path=None):
        """Unreviewed annotations of this task, on one image or the whole project."""
        allowed_types = InPlaceTraining.TASK_ANNOTATION_TYPES.get(self.task, ())
        if image_path is not None:
            source = self.annotation_window.get_image_annotations(image_path)
        else:
            source = list(self.annotation_window.annotations_dict.values())
        return [annotation for annotation in source
                if isinstance(annotation, allowed_types)
                and not getattr(annotation, 'verified', True)]

    @staticmethod
    def top_confidence(annotation):
        """The annotation's best machine confidence, or None if it has none."""
        confidences = getattr(annotation, 'machine_confidence', None)
        if not confidences:
            return None
        try:
            return float(max(confidences.values()))
        except Exception:
            return None

    def apply_needs_review_filter(self):
        """Point the Image Window at the images a round left work on.

        Applied for the user rather than offered as a button: a round that
        produces predictions has, by definition, made the rest of the project
        irrelevant until they are dealt with, and the alternative is working out
        which twenty images out of a thousand changed.

        Synchronous on purpose: the threaded path returns before the table model
        has been updated, so filtered_paths would still hold the previous
        filter's answer.
        """
        try:
            self.image_window.filter_combo.check_item("Needs Review")
            self.image_window.filter_images(use_threading=False)
        except Exception as e:
            print(f"Warning: could not apply the Needs Review filter: {e}")

    def deploy_target(self):
        """The Deploy Model dialog matching this dialog's task."""
        attribute = f"{self.task}_deploy_model_dialog"
        return getattr(self.main_window, attribute, None)

    def deploy_model(self, weights, quiet=False):
        """Load `weights` into the task's Deploy Model dialog.

        Uses the dialog's own load path so the class-name table, the label
        mapping and the status text all end up in the state they would be in
        had the user loaded it by hand -- a half-loaded dialog claiming to hold
        a model it never mapped is worse than not deploying at all.

        Quietly, though: a round's model has no class_mapping.json and never
        will. It was trained on this project's labels, so its class names are
        their short codes -- "no class mapping found, shall I invent generic
        labels?" is a question with one answer, asked in the middle of a round
        the user is not watching, and a "Model loaded successfully" box behind
        it for every round after that.
        """
        if not weights or not os.path.isfile(weights):
            # Not defensive padding: Ultralytics treats an unresolvable path as
            # a hub model rather than an error, and the failure that follows is
            # not one a try block catches.
            print(f"Warning: refusing to deploy a missing weights file: {weights!r}")
            if not quiet:
                QMessageBox.warning(self, "Cannot Deploy",
                                    f"The weights file no longer exists:\n{weights}")
            return False

        dialog = self.deploy_target()
        if dialog is None:
            if not quiet:
                QMessageBox.warning(self, "Cannot Deploy",
                                    "No Deploy Model dialog for this task.")
            return False

        try:
            dialog.model_path = weights
            if hasattr(dialog, 'load_model_quietly'):
                dialog.load_model_quietly()
            else:
                dialog.load_model()
        except Exception as e:
            # Out of memory is the expected failure here rather than an exotic
            # one: the round has just finished training and the card may still
            # be holding what it needed. Nothing about it should cost the round,
            # which is already recorded, so it is reported and stepped over --
            # and the cached blocks are released so the prediction pass that
            # follows has a chance of fitting.
            if self.looks_like_oom(e):
                self.free_gpu_memory()
                message = ("Ran out of memory loading the round's model into the Deploy "
                           "dialog. The round itself is unaffected; deploy it by hand "
                           "once something else has released the card.")
            else:
                message = f"Could not deploy the model: {e}"
            print(f"Warning: {message}")
            if not quiet:
                QMessageBox.warning(self, "Deploy Failed", message)
            return False
        except BaseException as e:
            # load_model reaches Ultralytics, which can raise things that are not
            # Exceptions. Letting one through here would abandon the prediction
            # pass and the round summary along with it.
            print(f"Warning: deploying the round's model failed hard: {e!r}")
            return False

        if getattr(dialog, 'loaded_model', None) is None:
            return False

        self.show_status(f"Active Learning: deployed {os.path.basename(weights)}.")
        return True

    def finish_round(self):
        """Release the worker and re-enable the button."""
        self.worker = None
        self._pending = None
        self.train_button.setEnabled(True)
        self.train_button.setText("Train Round")
        # The epoch line describes a round that is over. What the round produced
        # arrives through show_status a moment later.
        self._activity = ""
        self.clear_progress()

    def clear_progress(self):
        """Take the progress line and Stop away, once nothing is running."""
        self.stop_button.setEnabled(False)
        # Epoch 27 of 30 is not something to leave on screen for the rest of the
        # session; the headline and the tiles say what came of it.
        self.epoch_bar.setVisible(False)
        self.progress_label.setVisible(False)
        # A round left running behind a closed dialog keeps reporting until it
        # finishes; this is where that ends.
        if not self.isVisible():
            self.end_status_reporting()

    def record_round(self, pending, weights, scores=None):
        """Add a row describing what this round trained on and how it scored.

        `scores` are the average's when that is what the round kept: results.csv
        only knows the epochs.
        """
        dataset = pending['dataset']
        metrics = self.read_metrics(pending['run_dir'], last=bool(pending.get('last_epoch'))) or {}
        metrics.update(scores or {})
        own_predictions = int(pending.get('own_predictions') or 0)

        self.round_history.append({
            'round': pending['round'],
            # The run directory, not just the weights inside it: pruning clears
            # 'weights' and the housekeeping still has to know which folders on
            # disk belong to this session.
            'run_dir': os.path.abspath(pending['run_dir']),
            'base_model': pending.get('base_model'),
            'train_images': dataset.image_count('train'),
            'background': dataset.negative_count('train'),
            # Confirmed ones, with the predictions it trained on beside them.
            'annotations': dataset.annotation_count('train') - own_predictions,
            'own_predictions': own_predictions,
            'own_predictions_conf': pending.get('own_predictions_conf'),
            'independent': bool(pending.get('independent')),
            'warm_started': bool(pending.get('warm_started')),
            'precision': metrics.get('precision'),
            'recall': metrics.get('recall'),
            'map50': metrics.get('map50'),
            'map5095': metrics.get('map5095'),
            'fitness': metrics.get('fitness'),
            'epoch': metrics.get('epoch'),
            'weights': weights,
            'labels': pending['labels'],
            'pu_dataset': bool(pending.get('pu_dataset')),
            'pu_ignore_conf': pending.get('pu_ignore_conf'),
            'fine_tuned': bool(pending.get('fine_tuned')),
            'last_epoch': bool(pending.get('last_epoch')),
            'averaged': int(pending.get('averaged') or 0),
            'val_complete': bool(pending.get('val_complete')),
            'stopped': bool(pending.get('stopped')),
        })

        self.populate_history_table()
        self.prune_round_weights()

    def populate_history_table(self):
        """Rebuild the Rounds table from the recorded history."""
        self.history_table.setRowCount(0)
        # The last scored round of each mode, as (score, labels). A PU round is
        # compared with the PU round before it, never with a plain one -- the
        # same rule round_improved adopts by.
        previous_by_mode = {}
        for entry in self.round_history:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)

            score = self.round_score(entry)
            mode = self.round_mode(entry)
            previous, previous_labels = previous_by_mode.get(mode, (None, None))

            def cell(key):
                value = entry.get(key)
                return f"{value:.3f}" if value is not None else "-"

            values = {
                HIST_ROUND: entry.get('round', row + 1),
                HIST_IMAGES: entry.get('train_images', 0),
                HIST_BACKGROUND: entry.get('background', 0),
                HIST_ANNOTATIONS: (f"{entry.get('annotations', 0)} + {entry['own_predictions']}"
                                   if entry.get('own_predictions') else entry.get('annotations', 0)),
                HIST_PRECISION: cell('precision'),
                HIST_RECALL: cell('recall'),
                HIST_MAP: cell('map50'),
                # mAP50-95 and fitness are the same number for detection. For
                # segmentation fitness adds box and mask, so the column shows
                # the mask figure it shares a heading with and the session goes
                # on scoring with the sum.
                HIST_FITNESS: cell('map5095') if entry.get('map5095') is not None
                              else cell('fitness'),
                # Against the score the round was judged by, not against mAP50:
                # a Change column that moves while the adopted model does not
                # would be answering a different question from the one the
                # session acts on.
                HIST_DELTA: self.metric_delta(score, previous,
                                              entry.get('labels'), previous_labels),
            }
            for column, value in values.items():
                self.history_table.setItem(row, column, self.centered_item(value))

            # The same green/red the Change tile uses. A column of signed
            # numbers is read for its direction first, and the sign alone is a
            # thin thing to read it from.
            self.color_delta_cell(row, values[HIST_DELTA])

            tags = [tag for tag, on in (("PU", mode[0]), ("complete", mode[1]),
                                        ("average", entry.get('averaged')),
                                        ("last epoch", mode[2] and not entry.get('averaged')),
                                        ("stopped", entry.get('stopped'))) if on]
            if tags:
                item = self.history_table.item(row, HIST_ROUND)
                if item is not None:
                    item.setText(f"{values[HIST_ROUND]} ({', '.join(tags)})")

            if score is not None:
                previous_by_mode[mode] = (score, entry.get('labels'))

    def color_delta_cell(self, row, text):
        """Colour one Change cell by which way the round went.

        Only a signed number gets a colour: "-" means there was nothing to
        compare against and "new labels" means the comparison would be
        meaningless, and neither is a regression to paint red.
        """
        item = self.history_table.item(row, HIST_DELTA)
        if item is None:
            return
        if text.startswith("+"):
            item.setForeground(QBrush(STATE_OK))
        elif text.startswith("-") and len(text) > 1:
            item.setForeground(QBrush(STATE_ERROR))

    @staticmethod
    def metric_delta(metric, previous, labels, previous_labels):
        """The change against the last comparable round.

        Comparable means the same label set. A round that added a class is not
        a worse round because its mAP fell -- it is a different measurement,
        and reporting a drop there would be actively misleading.
        """
        if metric is None or previous is None:
            return "-"
        if labels is not None and previous_labels is not None and labels != previous_labels:
            return "new labels"
        change = metric - previous
        return f"{change:+.3f}"

    def prune_round_weights(self):
        """Delete checkpoints from rounds nobody will go back to.

        Every round writes a full Ultralytics run directory, and nothing removed
        them: ten rounds is ten copies of best.pt and last.pt. Only the weights
        go -- results.csv and the plots are what the Rounds table and any later
        look at the run are built on, and they are small.
        """
        keep = {entry.get('weights') for entry in self.round_history[-KEEP_ROUND_WEIGHTS:]}
        keep.update(entry.get('weights') for entry in self.rounds_in_use())
        keep.add(self.last_model_path)

        for entry in self.round_history[:-KEEP_ROUND_WEIGHTS]:
            weights = entry.get('weights')
            if not weights or weights in keep:
                continue
            directory = os.path.dirname(weights)
            # A whole folder goes, so only ever one this dialog made
            if not os.path.isdir(directory) or not self.inside_runs_root(directory):
                continue
            try:
                shutil.rmtree(directory, ignore_errors=True)
                entry['weights'] = None
            except Exception as e:
                print(f"Warning: could not prune old round weights {directory}: {e}")

    @staticmethod
    def read_metrics(run_dir, last=False):
        """Read the round's scores out of results.csv, or None when unavailable.

        Returns {'precision', 'recall', 'map50', 'map5095', 'fitness', 'epoch'},
        all of which describe **the same epoch**, the one whose weights the round
        keeps: the one with the best fitness, which is the epoch ``best.pt`` was
        saved from, or with `last` the final one, which is ``last.pt``. Mixing
        the two up reports a different model from the one the round goes on to
        deploy and warm start from, and they are routinely several epochs apart.

        Fitness is Ultralytics' own, recomputed here because the trainer pops it
        out of the metrics dict before writing the csv. In 8.4.82 that is
        ``mAP50-95`` alone for detection (weights ``[0, 0, 0, 1]`` over
        ``[P, R, mAP50, mAP50-95]``) and the sum of the box and mask figures for
        segmentation, which is why every ``mAP50-95`` column present is added.

        It is the right criterion for "did this round improve the model?":
        mAP50 is not, since it saturates -- a project whose objects are easy to
        find sits at 0.99 from round two onwards -- while mAP50-95 keeps moving,
        because it also measures how well the boxes are placed.

        Precision and recall are read for the same epoch too, because fitness
        weights both at zero and they would otherwise be invisible anywhere else.
        """
        results_path = os.path.join(run_dir, 'results.csv')
        if not os.path.isfile(results_path):
            return None
        try:
            with open(results_path, 'r') as handle:
                lines = [line for line in handle.read().splitlines() if line.strip()]
            if len(lines) < 2:
                return None

            header = [column.strip() for column in lines[0].split(',')]
            fitness_columns = [i for i, name in enumerate(header) if 'mAP50-95' in name]

            # Segmentation logs box (B) and mask (M) of everything. The mask
            # figures are what a segmentation round is actually judged on by
            # eye, so those are the ones reported under the shared headings --
            # one table shape for both tasks. Fitness still adds box and mask
            # together, because that is what Ultralytics' own
            # SegmentMetrics.fitness does and therefore how best.pt was picked.
            suffix = '(M)' if any('(M)' in name for name in header) else '(B)'
            reported = {}
            for key, column in (('precision', 'precision'), ('recall', 'recall'),
                                ('map50', 'mAP50'), ('map5095', 'mAP50-95')):
                matches = [i for i, name in enumerate(header)
                           if column + suffix in name]
                if not matches:
                    # A csv predating the (B)/(M) suffixes, or one written by a
                    # validator that logged the bare name.
                    matches = [i for i, name in enumerate(header)
                               if name.endswith(column) or ('/' + column) in name]
                reported[key] = matches[0] if matches else None

            if reported['map50'] is None and not fitness_columns:
                return None

            best = None
            for line in lines[1:]:
                cells = line.split(',')

                def value(index):
                    if index is None:
                        return None
                    try:
                        return float(cells[index])
                    except (IndexError, ValueError):
                        return None

                fitness_parts = [value(i) for i in fitness_columns]
                fitness = (sum(part for part in fitness_parts if part is not None)
                           if any(part is not None for part in fitness_parts) else None)
                row = {key: value(index) for key, index in reported.items()}
                if fitness is None and row['map50'] is None:
                    continue

                # Ranked by whatever chose best.pt, so the numbers reported
                # always describe a model that exists: fitness, with mAP50
                # standing in only when validation produced no mAP50-95 column
                # at all.
                rank = fitness if fitness is not None else row['map50']
                if best is None or last or rank > best['rank']:
                    best = dict(row, rank=rank, fitness=fitness, epoch=value(0))

            if best is None:
                return None
            best.pop('rank')
            return best
        except Exception:
            return None

    @staticmethod
    def round_checkpoint(run_dir, last=False):
        """The weights a round keeps: best.pt, or with `last` last.pt. None if training left none."""
        path = os.path.join(run_dir, 'weights', 'last.pt' if last else 'best.pt')
        return path if os.path.isfile(path) else None

    @staticmethod
    def round_score(entry):
        """What a round is judged by: fitness, falling back to mAP50.

        One accessor rather than a key read in five places, because the fallback
        has to be the same everywhere: a round scored one way and compared
        another is a round that can be adopted for the wrong reason.
        """
        if entry is None:
            return None
        fitness = entry.get('fitness')
        return entry.get('map50') if fitness is None else fitness

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def image_source(self):
        """(folder, pick): where the next images come from and what decides between them.

        The folder is None for the project's own images.
        """
        return self.look_in_combo.currentData(), self.pick_combo.currentText()

    def browse_look_in(self):
        """Add a folder to Look In and select it."""
        folder = QFileDialog.getExistingDirectory(self, "Choose a Folder of Images")
        if not folder:
            return
        folder = folder.replace('\\', '/')
        index = self.look_in_combo.findData(folder)
        if index < 0:
            self.look_in_combo.addItem(os.path.basename(folder) or folder, folder)
            index = self.look_in_combo.count() - 1
            self.look_in_combo.setItemData(index, folder, Qt.ToolTipRole)
        self.look_in_combo.setCurrentIndex(index)

    def open_images(self, include_current=False):
        """The project's images a pass may predict on. What it passes over goes in last_skipped.

        :param include_current: Whether the image open on the canvas counts.
                                False for the automatic pass after a round, where
                                predictions would land under the user's cursor
                                mid-edit; True when the user asked for this pass
                                themselves, since the image they are looking at
                                is usually one they meant.
        """
        current = None if include_current else getattr(self.annotation_window,
                                                       'current_image_path', None)

        skipped = {'open': 0, MARK_NEGATIVE: 0, MARK_COMPLETE: 0, 'awaiting': 0}
        paths = []
        for image_path, raster in self.image_rasters():
            if current is not None and image_path == current:
                skipped['open'] += 1
                continue
            mark = raster.task_marks.get(self.task)
            if mark in skipped:
                # The user said there is nothing here, or nothing more. Predicting
                # anyway would propose exactly what they have ruled out.
                skipped[mark] += 1
                continue
            if any(not getattr(a, 'verified', True)
                   for a in self.annotation_window.get_image_annotations(image_path)):
                # Already carrying work for the user; do not pile more on.
                skipped['awaiting'] += 1
                continue
            paths.append(image_path)

        self.last_skipped = skipped
        return paths

    def find_images(self, weights, budget, keep=(), include_current=False):
        """Find up to `budget` images worth reviewing, then predict on them.

        Looking can mean a few thousand images, so it happens on a thread of its
        own and finish_search() takes over when it is done. The user can keep
        annotating meanwhile, or press Stop to pick from what has been seen.

        :param keep: Images to predict on again along with whatever is found.
        """
        model = self.load_trained_model(weights)
        if model is None:
            return

        folder, pick = self.image_source()
        self._search = {'model': model, 'folder': folder, 'pick': pick, 'budget': budget,
                        'keep': list(keep), 'include_current': include_current}

        if folder:
            paths = []
        else:
            paths = [path for path in self.open_images(include_current) if path not in set(keep)]

        # Random needs no model, only as many images as were asked for
        by_model = pick != PICK_RANDOM
        self.scan = ImageScan(
            paths=paths,
            folder=folder,
            project_paths=self.image_window.raster_manager.image_paths,
            model=model if by_model else None,
            settings={'conf': self.main_window.get_uncertainty_thresh(),
                      'iou': self.main_window.get_iou_thresh(),
                      'imgsz': self.imgsz_spinbox.value(),
                      'device': self.main_window.device},
            limit=max(SCAN_IMAGES, SCAN_PER_PICK * budget) if by_model else budget,
            batch=min(SCAN_BATCH, self.batch_spinbox.value()))

        if budget <= 0:
            # Only the images being kept, so there is nothing to look for
            self.finish_search()
            return

        self.scan.progress.connect(self.on_scan_progress)
        self.scan.finished.connect(self.finish_search)
        QApplication.instance().aboutToQuit.connect(self.scan.abandon)

        self.train_button.setEnabled(False)
        self.new_session_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        # Moving but empty until the scan knows how many images there are
        self.epoch_bar.setRange(0, 0)
        self.epoch_bar.setVisible(True)
        where = self.look_in_combo.currentText() if folder else "this project"
        self.progress_label.setText(f"Looking for images in {where}...")
        self.progress_label.setVisible(True)
        self.update_next_step()
        self.show_status(f"Active Learning: looking for images in {where}...")
        self.scan.start()

    def on_scan_progress(self, looked_at, total):
        """Show how far the search has got."""
        if self.scan is None or self.scan.stopping:
            return
        self.epoch_bar.setRange(0, total)
        self.epoch_bar.setValue(looked_at)
        line = f"Looked at {looked_at} of {total} images"
        self.progress_label.setText(line)
        self.post_status(line)

    def finish_search(self):
        """Bring in the best of what the scan saw and predict on it."""
        search, scan = self._search, self.scan
        if scan is None:
            return
        try:
            picks, by_chance = self.choose_images(scan, search)
            if search['folder']:
                picks = self.import_picks(picks)
                self.last_skipped = {'already': scan.already}
            self.last_skipped['unreadable'] = scan.unreadable

            # Cleared only now, so they stayed reviewable while the scan ran
            stale = [annotation for path in search['keep']
                     for annotation in self.unverified_annotations(path)]
            if stale:
                self.annotation_window.delete_annotations(stale)

            self.last_source = (search['folder'], search['pick'])
            self.record_outcome(looked_at=len(scan.seen), scan_error=scan.error,
                                folder=os.path.basename(search['folder'] or ''))
            self.run_predictions(search['model'], search['keep'] + picks)
            self.record_outcome(empty=[os.path.basename(path) for path in by_chance
                                       if path in picks and not self.unverified_annotations(path)])
        finally:
            scan.wait()
            scan.model = None
            self.release_model(search.pop('model'))
            self.scan = None
            self._search = None
            self.clear_progress()
            if self._post_round:
                self.finish_post_round()
            else:
                self.refresh_dataset()
                self.update_next_step()

    def choose_images(self, scan, search):
        """(images to bring in, the ones among them drawn by chance), from what the scan saw."""
        seen = scan.seen
        if not search['folder']:
            # Some may have been opened, marked or annotated while the scan ran
            still_open = set(self.open_images(search['include_current']))
            seen = {path: look for path, look in seen.items() if path in still_open}

        paths = list(seen)
        budget = search['budget']
        if search['pick'] == PICK_RANDOM:
            return paths[:budget], paths[:budget]

        names = getattr(search['model'], 'names', {})
        scores = image_scores([self.new_finds(path, look, names) for path, look in seen.items()],
                              search['pick'])
        chance = int(round(budget * CHANCE_SHARE))
        picks = [paths[index] for index in
                 pick_images(scores, [look.colours for look in seen.values()], budget - chance)]

        rest = sorted(set(paths) - set(picks))
        by_chance = random.sample(rest, min(chance, len(rest)))
        return picks + by_chance, by_chance

    def new_finds(self, image_path, look, names):
        """Confidences of the boxes on this image that predicting on it would add.

        Not the ones outside the area threshold, on top of an annotation, or
        where the user deleted the same prediction before.
        """
        keep = look.confidences > self.main_window.get_uncertainty_thresh()
        raster = self.image_window.raster_manager.get_raster(image_path)

        image_area, m2_per_px = (raster_metrics(raster) if raster is not None
                                 else (look.size[0] * look.size[1], None))
        bounds = resolve_area_bounds_px(self.main_window.get_area_thresh_min(),
                                        self.main_window.get_area_thresh_max(),
                                        get_area_mode(self.main_window), image_area, m2_per_px)
        if bounds is not None:
            areas = (look.boxes[:, 2] - look.boxes[:, 0]) * (look.boxes[:, 3] - look.boxes[:, 1])
            keep &= (areas >= bounds[0]) & (areas <= bounds[1])

        if raster is not None and keep.any():
            known = []
            for annotation in self.annotation_window.get_image_annotations(image_path):
                if isinstance(annotation, (RectangleAnnotation, PolygonAnnotation)):
                    corner, opposite = (annotation.get_bounding_box_top_left(),
                                        annotation.get_bounding_box_bottom_right())
                    known.append((corner.x(), corner.y(), opposite.x(), opposite.y()))
            keep &= self.overlaps(look.boxes, known) <= self.main_window.get_iou_thresh()

            codes = np.array([names.get(index) for index in look.classes], dtype=object)
            rejected = {}
            for code, *box in raster.rejected_predictions.values():
                rejected.setdefault(code, []).append(box)
            for code, boxes in rejected.items():
                keep &= (codes != code) | (self.overlaps(look.boxes, boxes) < REJECT_IOU)

        return look.confidences[keep]

    @staticmethod
    def overlaps(boxes, others):
        """Each box's largest IoU with any of `others`, 0 when there are none."""
        if not len(boxes) or not len(others):
            return np.zeros(len(boxes))
        return box_iou(torch.as_tensor(np.asarray(boxes), dtype=torch.float32),
                       torch.as_tensor(np.asarray(others), dtype=torch.float32)).max(dim=1).values.numpy()

    def import_picks(self, paths):
        """Add picked images to the project, returning the ones that made it in."""
        if paths:
            self.main_window.import_images.import_files(paths)
        raster_manager = self.image_window.raster_manager
        return [path for path in paths if raster_manager.has_image_path(path)]

    @property
    def trained_labels(self):
        """Class names of the model in use, in class-index order.

        The best round's, not the newest round's, because that is the model
        predictions actually come from. Reading them off the newest round would
        map class 0 through a label list the loaded weights were never trained
        with, and mislabel everything without erroring.
        """
        if self.best_round:
            return self.best_round.get('labels', [])
        return self.round_history[-1]['labels'] if self.round_history else []

    def after_training(self, weights):
        """Find images to predict on with the round's weights, if that was asked for."""
        if self.predict_combo.currentText() == "True":
            self.find_images(weights, self.budget_spinbox.value())

    def load_trained_model(self, weights):
        """Load the round's weights, or None with the reason already reported."""
        try:
            from ultralytics import YOLO
        except Exception as e:
            QMessageBox.warning(self, "Prediction Failed", f"Could not load Ultralytics: {e}")
            return None
        try:
            return YOLO(weights)
        except Exception as e:
            QMessageBox.warning(self, "Prediction Failed", f"Could not load the trained model: {e}")
            return None

    @staticmethod
    def release_model(model):
        """Give the weights back before the next round needs the card."""
        del model
        gc.collect()
        try:
            from torch.cuda import empty_cache
            empty_cache()
        except Exception:
            pass

    def predict_each(self, model, image_paths, title, conf=None):
        """Yield (image_path, results) per image, behind one progress bar.

        A failure on one image is printed and skipped: losing a whole pass
        because a single file could not be read would cost the round. Whether the
        user cancelled is left in _pass_cancelled. `conf` is the uncertainty
        threshold unless given.
        """
        self._pass_cancelled = False
        progress_bar = ProgressBar(self, title=title)
        progress_bar.show()
        progress_bar.start_progress(len(image_paths))
        # Inference is on this thread, so the progress dialog is the only place
        # a long pass can be interrupted from.
        progress_bar.cancel_button.setEnabled(True)
        try:
            for image_path in image_paths:
                if progress_bar.canceled:
                    print("Active Learning: prediction pass cancelled.")
                    self._pass_cancelled = True
                    break
                try:
                    results = model.predict(
                        image_path,
                        conf=self.main_window.get_uncertainty_thresh() if conf is None else conf,
                        iou=self.main_window.get_iou_thresh(),
                        imgsz=self.imgsz_spinbox.value(),
                        device=self.main_window.device,
                        verbose=False,
                    )
                    for result in results:
                        result.path = image_path
                    yield image_path, results
                except Exception as e:
                    print(f"Warning: prediction failed for {image_path}: {e}")
                progress_bar.update_progress()
        finally:
            progress_bar.stop_progress()
            progress_bar.close()

    def results_processor(self):
        """A ResultsProcessor mapping the trained classes onto project labels.

        Predictions land unverified on their own: update_machine_confidence
        clears the flag for anything carrying a machine prediction. That is the
        invariant the loop depends on -- without it a later round would train on
        this round's guesses -- so tests/active_learning/test_session.py pins it
        rather than leaving it to be rediscovered.
        """
        class_mapping = {}
        for code in self.trained_labels:
            label = self.label_window.get_label_by_short_code(code)
            if label is not None:
                class_mapping[code] = label.to_dict()
        return ResultsProcessor(self.main_window, class_mapping)

    def fit_boxes(self, sam, image_path, annotations):
        """(the predictions with SAM's boxes, how many it changed), surest first.

        A box SAM cannot fit, or fits to something that spills out of it, stays as
        the model drew it. Fitting can also bring two predictions onto one object,
        or one onto an annotation already there. That is the same object twice, so
        the less sure one goes.

        :param sam: The SAM Deploy Predictor dialog, between begin_batch and end_batch.
        """
        annotations = sorted(annotations, key=lambda a: -(self.top_confidence(a) or 0.0))
        settings = fitting_ops.FitSettings()
        try:
            source = fitting_ops.ImageSource(image_path, settings.max_full_pixels)
            fits = fitting_ops.fit_boxes(sam.loaded_model, source, [a.cropped_bbox for a in annotations],
                                         sam._snapped_imgsz(), settings)
        except Exception as e:
            print(f"Warning: could not fit the boxes on {image_path}: {e}")
            return annotations, 0

        annotated = [a.cropped_bbox for a in self.annotation_window.get_image_annotations(image_path)
                     if isinstance(a, (RectangleAnnotation, PolygonAnnotation))]
        same_object = self.main_window.get_iou_thresh()
        kept, changed = [], 0
        for annotation, fit in zip(annotations, fits):
            if fit.action == fitting_ops.UPDATED:
                annotation = self.with_box(annotation, fit.box)
                others = annotated + [a.cropped_bbox for a in kept if a.label is annotation.label]
                if self.overlaps([annotation.cropped_bbox], others)[0] > same_object:
                    continue
                changed += 1
            kept.append(annotation)
        return kept, changed

    @staticmethod
    def with_box(annotation, box):
        """The same prediction with another box. For one that is not in the project yet."""
        left, top, right, bottom = box
        fitted = RectangleAnnotation(QPointF(left, top), QPointF(right, bottom),
                                     label=annotation.label, image_path=annotation.image_path,
                                     transparency=annotation.transparency,
                                     show_confidence=annotation.show_confidence)
        fitted.verified = annotation.verified
        fitted.user_confidence = dict(annotation.user_confidence)
        fitted.machine_confidence = dict(annotation.machine_confidence)
        return fitted

    def run_predictions(self, model, image_paths):
        """Predict onto the chosen images, leaving everything unverified.

        Blocking on purpose for now. The recommended model is nano and the
        budget is small, so the wait is short and bounded, and a modal pass is
        far simpler than reconciling predictions that land while the user is
        editing the same image.
        """
        self.last_predicted_images = list(image_paths)
        # Predictions too, or a pass that adds none would keep the last one's
        self.record_outcome(candidates=len(image_paths), predictions=0, predicted_on=0, repeats=0,
                            skipped=dict(self.last_skipped),
                            threshold=self.main_window.get_uncertainty_thresh())
        if not image_paths:
            # What the search passed over is the whole explanation here.
            self.show_status("Active Learning: found no images to predict on. "
                             + self.skipped_note(self.last_skipped))
            return

        results_processor = self.results_processor()

        # The pass runs on this thread, so the bar will not repaint during it.
        # Setting it first means the bar says what the frozen window is doing
        # rather than still reporting the training that finished a moment ago.
        self.show_status(f"Active Learning: predicting on {len(image_paths)} images...")

        added = repeats = refitted = 0
        sam = self.main_window.sam_deploy_predictor_dialog if self.fit_boxes_requested() else None
        session = sam.begin_batch() if sam is not None else None
        try:
            for image_path, results in self.predict_each(model, image_paths,
                                                         "Predicting on Un-reviewed Images"):
                try:
                    if self.task == 'segment':
                        annotations = results_processor.build_segmentation_annotations(results)
                    else:
                        annotations = results_processor.build_detection_annotations(results)
                    found = len(annotations)
                    annotations = self.drop_rejected(image_path, annotations)
                    repeats += found - len(annotations)
                    if sam is not None and annotations:
                        annotations, changed = self.fit_boxes(sam, image_path, annotations)
                        refitted += changed
                        # Again, since what the user deleted was a fitted box too
                        found = len(annotations)
                        annotations = self.drop_rejected(image_path, annotations)
                        repeats += found - len(annotations)
                    if annotations:
                        self.annotation_window.add_annotations(annotations)
                        added += len(annotations)
                except Exception as e:
                    print(f"Warning: could not add annotations for {image_path}: {e}")
        finally:
            if sam is not None:
                sam.end_batch(session)

        # The Image Window is pointed at what is now waiting, rather than left
        # showing the whole project with the new work hidden somewhere in it.
        self.apply_needs_review_filter()
        self.annotation_window.load_annotations()
        self.record_outcome(predictions=added, predicted_on=len(image_paths), repeats=repeats)
        self.show_status(f"Active Learning: {added} predictions added across "
                         f"{len(image_paths)} images, all awaiting review."
                         + (f" SAM changed {plural(refitted, 'box', 'boxes')}." if sam is not None else "")
                         + (f" {repeats} you had deleted before were left out." if repeats else ""))

    def show_status(self, message):
        """Say what just happened, as part of the session's status-bar line.

        Folded into the line rather than posted as a message of its own: a
        timed message expires and takes the whole session's state with it, and
        a prediction pass that reported "37 predictions added" and then lost it
        to a mouse-over eight seconds later was reporting nothing at all.
        """
        self.post_status(message)
        if not self._reporting:
            try:
                self.main_window.status_bar.showMessage(message, 8000)
            except Exception:
                pass
