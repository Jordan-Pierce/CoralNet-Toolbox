"""Positive-unlabeled (PU) detection training: the ignore-band design.

In a positive-unlabeled dataset some objects are annotated and many real ones are
not: the normal state of an annotation project, where a reviewer marks what they
came for and leaves the rest of the frame alone. A stock detector treats every
region without an annotation as background, so it is punished for correctly firing
on the objects nobody got to, and it learns to stop finding them.

The weights a run starts from look through the training images once, before
training. Regions they are fairly sure about, that nobody has annotated, are
**left out of the classification loss** for the whole run rather than called
background. Nothing is added to the batch. The annotations the user drew are the
only positives the model ever sees.

    annotations                               -> positives, untouched
    starting weights' score >= ignore_conf    -> left out of the class loss
    everything else                           -> background, as normal

The band is the whole feature. Its one setting is ``ignore_conf``, the score at
which a region enters it: :data:`IGNORE_CONF` (0.25, the value it was measured
with) unless the user sets PU Threshold in a dialog.

So the starting weights must already know the user's labels. Stock COCO weights
would find nothing useful, and the trainer refuses them (:meth:`_PURun.get_model`):
the first round of a project is trained without PU, and later ones start from it.
The regions travel through augmentation with their image
(``InPlaceTraining.carrying_dataset``) and never change during a run. What the
model learns to find along the way is still background until the next run looks.

What a person has settled is left out of the band. Active Learning passes the
images marked complete or negative as ``complete_images``: nothing on them is
unknown, so whatever the model sees there without an annotation is a false
positive, and it stays background. The same goes for a single prediction a person
has deleted. Active Learning's dataset carries those boxes in its labels, under
``rejected``.

Three kinds of model, one design:

    - Detection models with the anchor-based v8 loss. Every anchor centered in a
      region is left out, unless it was matched to an annotation. NMS removes these
      models' duplicates, so nothing has to be learned from them.
    - Instance segmentation. ``v8SegmentationLoss`` reaches its class term through
      the same ``get_assigned_targets_and_loss``, so :class:`PUDetectionLoss` and
      :class:`PUSegmentationLoss` differ only in which loss :class:`_PUIgnoreBand`
      is mixed into. The mask term only reads anchors matched to an annotation, and
      the band never touches those.
    - RT-DETR, for detection (:class:`PURTDETRLoss`). It has no anchors: 300 queries
      each predict one box, and matching pairs every annotation with exactly one of
      them. Per region only the most confident unmatched query is left out. RT-DETR
      has no NMS either: it learns to report an object once by being punished for
      every further query on it, and that punishment has to stay.

Not end-to-end YOLO models (yolov10, yolo26, and the ``Segment26`` head that
yolo26-seg carries: they use E2ELoss, a different object), and not semantic
segmentation (``SemanticSegment`` is a per-pixel classifier with no anchor grid to
mask; the Export Dataset dialog's "Treat as Ignore (Index 255)" option is the
blunt, static version of this feature for that task). ``supports_pu`` is the gate,
and it reads the built model rather than guessing from the filename.

Measured 2026-12-24 on RT-DETR-L already trained on organisms, trained on for 40
epochs on 202 Tator frames with 252 annotations and many organisms left without
one. Half the encoder frozen, three repeats, AP50 on 60 images from held-out dives
judged by eye:

    before training                       0.800
    plain training                        0.725 last epoch, 0.768 best epoch
    an earlier RT-DETR band (see below)   0.770             0.793
    this one                              0.797             0.798

So it kept the model from being damaged by the missing annotations. It did not make
the model better: for that the annotations themselves have to grow.

The same for YOLO11n, already trained on organisms, on 30 held-out Tator frames judged
the same way. Last epoch, mean of three repeats, AP50, and in brackets how many of the
organisms it finds at 0.5 confidence:

                          252 human annotations    1,139 predictions added
    before training       0.727 (47%)              0.727 (47%)
    plain training        0.675 (0%)               0.843 (38%)
    the replaced version  0.680 (23%)              0.820 (53%)
    this one              0.767 (31%)              0.851 (47%)

With only the few human annotations it is worth +0.092 over plain training (90% range
0.066 to 0.118). Once confident predictions have been added to them little is left to
protect: +0.009 (0.002 to 0.010). The replaced version ran with its mosaic schedule, which
is not what separates them: this one scores 0.768 on it.

**What this replaced.** Until 2026-12-24 the YOLO models used a live teacher
instead: an EMA copy of the model in training, asked again on every batch, after a
warmup, with mosaic switched off once it was active. It could start from stock
weights, it cost a forward pass per batch and about 1.4x the time, and what it
excused moved with the model being trained. Its numbers are not this version's, but
they are the only ones on complete test labels, so they are kept. African Wildlife,
yolo11n/1024, 60 epochs, three seeds, both arms on the same mosaic schedule
(data/PU_results):

    20% of train boxes removed  -> +0.0222 mAP50-95, +0.0272 recall, 3 of 3 seeds
    labels already complete     -> +0.0054 mAP50-95, sd 0.0097, behind in 1 of 3

With a complete dataset there is nothing for the band to recover. Offer this for a
dataset that really is positive-unlabeled, not as a general improvement. Neither
version was measured on segmentation.

The earlier RT-DETR band is from tator-tools (``tator_tools/pu_rtdetr.py``, numbers
in ``results_table.csv``). It asks a live teacher in every batch and excuses every
unmatched query centered in a region. One run each, against plain RT-DETR, scored
on validation splits that were partly labeled themselves:

    FathomNet-2026, 32 species  -> mAP50 0.230 to 0.280, recall 0.330 to 0.300
    MDBC corals, single class   -> mAP50 0.197 to 0.151, recall 0.379 to 0.434

**A real project's val and test splits are PU too**, and that spoils the scores.
Measured by scoring the same checkpoints against a test split thinned by the same
20%, in data/PU_results/PU_VAL_BIAS.md:

    mAP50-95   -0.125   |  precision  -0.184   <- the measurement, not the model
    mAP50      -0.145   |  recall     within 0.017, no consistent sign

The damage was near-uniform across all four arms, so comparisons on one PU split
hold while absolute numbers are not reportable at all. Recall is the metric to
trust and to select on: a "false positive" and a recovered object cannot be told
apart on a PU split, so precision there is a lower bound rather than an estimate. A
small exhaustively annotated val set is worth more than any of this, because it is
the only thing that restores honest absolutes, fitness and early stopping.

Early stopping is the part of that which this module has to handle rather than
document, because the user cannot be asked to notice it. It is not PU's alone: any
run validated on a partly labeled split has the same problem, so
:class:`UnionEarlyStopping` lives here but the Active Learning dialog installs it on
its plain rounds too (:func:`install_union_stopping`). Ultralytics stops on
``fitness``, and ``Metric.fitness()`` weights are ``[0, 0, 0, 1]`` over
``[P, R, mAP50, mAP50-95]``: mAP50-95 alone, the number a PU split understates. A
run that is still getting better at finding unlabeled objects can have falling
fitness and be stopped while improving. :class:`UnionEarlyStopping` waits for both
fitness and recall to stall. It can stop later than the stock rule, never earlier.
That is not hypothetical: in the runs trained with a PU validation split (A5/A6 in
data/PU_results) fitness peaked at epoch 48 on one seed while recall went on
improving to epoch 59, and the Active Learning dialog's ``patience`` of 10 would have
ended that run one epoch before its best recall.

One thing is deliberately left out. *Injection*, adding the model's own confident
boxes to the batch as positives during a run, would break the contract this module
is built on: the positives are exactly the boxes the user drew. It is also the part
that failed when it was tried on RT-DETR (same tator-tools table): on MDBC precision
fell from 0.23 to between 0.03 and 0.04, and on FathomNet-2026 it only about matched
plain training. Growing the annotations between runs is Active Learning's job.

References:
    - S2Teacher (2025): https://arxiv.org/abs/2504.11111
    - Co-mining (2021): https://arxiv.org/abs/2012.01950
    - Object Detection as a Positive-Unlabeled Problem (2020):
      https://arxiv.org/abs/2002.04672
"""

import os
import re
import shutil
import textwrap
from copy import copy, deepcopy
from concurrent.futures import ThreadPoolExecutor

import yaml
import numpy as np
import torch
from torchvision.ops import nms

import ultralytics.data.build as detection_build
from ultralytics.models.rtdetr import train as rtdetr_train
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.segment.train import SegmentationTrainer
from ultralytics.utils.loss import v8DetectionLoss, v8SegmentationLoss
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import autocast, unwrap_model
from ultralytics.utils import LOGGER, RANK


# How sure the starting weights have to be about something nobody annotated before
# it is left out of the loss. Both dialogs offer it as PU Threshold, because it is
# the one setting that trades directly against the data: lower protects more missed
# objects, and lets more of the model's own false positives escape the loss with
# them. The default is the only value measured.
IGNORE_CONF = 0.25
IGNORE_CONF_MIN = 0.05  # PU Threshold's range in the dialogs
IGNORE_CONF_MAX = 0.95
DEDUP_IOU = 0.30        # a region this close to an annotation is redundant
REJECT_IOU = 0.50       # a region this close to a deleted prediction is the same mistake
MAX_REGIONS = 300       # per image, the most confident ones

# RT-DETR only. A query counts as being on an ignored region from this overlap.
QUERY_IOU = 0.50
# The logit an ignored query's scores are set to: a score of 2e-9, so its loss is
# nothing and, being a constant, it carries no gradient either.
IGNORED_LOGIT = -20.0

# The extra checkpoint a PU run leaves beside best.pt: the epoch that recalled
# best, rather than the epoch that scored best. Ultralytics selects best.pt on
# fitness, which for detection is mAP50-95 alone -- precision and recall are both
# weighted zero -- and mAP is exactly the number PU is expected to spend.
#
# What this is NOT: the checkpoint to deploy. That was measured directly -- three
# seeds trained with a PU *validation* split, which is the case it exists for, then
# both checkpoints scored on clean test:
#
#     recall    -0.0036 mean, better in 1 of 3 seeds
#     mAP50-95  +0.0129 mean, better in 2 of 3 (one of them an exact tie, the
#               same epoch chosen twice)
#
# It does not reliably deliver more recall even when val is PU, which is the one
# thing it is for. No consistent winner, so best.pt stays what every consumer
# loads -- that also keeps it consistent with how Active Learning ranks rounds and
# with read_metrics' invariant that the reported epoch is the deployed one. This is
# kept as the record of the best-recall epoch, and it is worth something: on the
# one seed where fitness selection went wrong it was +0.0366 mAP50-95 ahead.
RECALL_CHECKPOINT = 'recall_best.pt'

# The families the anchor-based v8 loss covers, as a user reads them. Every
# community detection or segmentation config ends in that same Detect or Segment
# head, so they qualify too; DINOv2 is the one community family the dialogs list
# (ModelCatalog.LISTED_COMMUNITY_FAMILIES), so it is the one named here.
PU_FAMILIES = "YOLOv3u, YOLOv5u, YOLOv8, YOLOv9, YOLO11, YOLO12 or DINOv2"

# What the dialogs append to the PU Dataset tooltip, enabled or not, so the
# models it works with are stated rather than left to be found by elimination.
PU_MODELS_NOTE = ("Works with: YOLOv3u, YOLOv5u, YOLOv8, YOLOv9, YOLO11, YOLO12 and\n"
                  "DINOv2, for detection and for instance segmentation (-seg), and\n"
                  "RT-DETR for detection.\n"
                  "Not available for: YOLOv10, YOLO26 (yolo26-seg included).")

# Why a stock model cannot start a PU run, and what to do about it.
PU_WEIGHTS_NOTE = ("PU Dataset needs weights already trained on your labels, because the model "
                   "looks for the unlabeled objects before training starts. Train once without "
                   "PU Dataset, then start from that model.")

# The PU Threshold tooltip, the same in both dialogs.
PU_THRESHOLD_NOTE = ("How sure the model has to be about something you did not label before\n"
                     "that spot is left out of the loss, instead of counted as background.\n"
                     "Used only when PU Dataset is True.\n\n"
                     "Lower leaves out more: more of the objects you missed are protected,\n"
                     "and more of the model's own mistakes escape the loss with them.\n"
                     "Higher leaves out less, and behaves more like normal training.\n\n"
                     "0.25 is the default and the only value that was measured.")

# How far back pu_supported_model follows a checkpoint's run records. A warm
# started Active Learning round is a chain of best.pt files, one per round.
MAX_LINEAGE = 16


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def _has_rtdetr_head(model):
    """Whether a loaded model, as Ultralytics' YOLO() returns it, is an RT-DETR."""
    layers = getattr(getattr(model, 'model', model), 'model', None)
    return bool(layers) and 'RTDETR' in type(layers[-1]).__name__.upper()


def supports_pu(model):
    """Whether PU can run on this built model, and why not when it cannot.

    Returns ``(True, "")`` or ``(False, reason)``.

    Reads the model's **head**, which is the only thing that actually decides.
    Neither the filename nor the model class will do it: ``YOLO()`` loads
    RT-DETR, YOLO26 and YOLO11 weights all into a plain ``DetectionModel``, and
    a checkpoint can be named anything. What separates them is the last module
    and whether it carries a one-to-one branch --

        Detect, no one2one_cv2   -> v8DetectionLoss      (PU works)
        Segment, no one2one_cv2  -> v8SegmentationLoss   (PU works)
        Detect / Segment26 /
          v10Detect, with
          one2one_cv2            -> E2ELoss           (yolov10, yolo26)
        RTDETRDecoder            -> RTDETRDetectionLoss  (PU works, its own way)
        SemanticSegment          -> SemanticSegmentationLoss

    -- so those are what is asked. The final check is the same one
    ``v8DetectionLoss.__init__`` makes: it reads ``stride``, ``nc`` and
    ``reg_max`` off the head, and a head missing any of them raises inside the
    constructor rather than returning a usable loss. That is also what refuses
    ``SemanticSegment``, which has ``stride`` and ``nc`` but no ``reg_max``
    because it predicts no boxes at all -- there is no name check for it, and it
    needs none.

    Whether its weights know the user's labels is the trainer's to check, in
    :meth:`_PURun.get_model`.

    What this does *not* settle is which task the run is. A ``Segment`` head
    passes here, and training it through the detection trainer would build a
    ``DetectionModel`` and never train a mask, so the caller has to pair the
    answer with :func:`pu_trainer_for`.
    """
    inner = getattr(model, 'model', model)
    layers = getattr(inner, 'model', None)
    if layers is None or not len(layers) or not hasattr(inner, 'args'):
        return False, "This does not look like an Ultralytics detection model."

    head = layers[-1]
    head_name = type(head).__name__

    if _has_rtdetr_head(model):
        return True, ""
    # one2one_cv2 is the test DetectionModel.init_criterion itself uses to pick
    # E2ELoss (8.4.153). The end2end flag alone is not enough: a YOLO26 head
    # reports end2end False and still trains through E2ELoss.
    if (getattr(head, 'one2one_cv2', None) is not None
            or getattr(inner, 'end2end', False) or 'v10' in head_name.lower()):
        return False, ("End-to-end models (YOLOv10, YOLO26) train through E2ELoss, "
                       f"a pair of losses this does not wrap. Use a {PU_FAMILIES} "
                       "model instead.")
    if not all(hasattr(head, attr) for attr in ('stride', 'nc', 'reg_max')):
        return False, (f"This model's head ({head_name}) is not the anchor-based "
                       "detection head the ignore band masks.")
    return True, ""


# Families whose name is enough to rule them out, for greying the control out
# before anything is downloaded or built. Matched against the file's basename.
#   yolo10 / yolov10, yolo26  -> end-to-end, E2ELoss
_UNSUPPORTED_NAMES = (
    (re.compile(r'yolo_?v?(10|26)', re.I),
     "YOLOv10 and YOLO26 are end-to-end models and train through a different "
     "loss, which this does not wrap."),
)


def pu_supported_name(name):
    """Whether a model *name* is known to be unusable, before anything is built.

    Returns ``(True, "")`` when PU may be offered, ``(False, reason)`` when the
    name alone settles it. This exists only so the dialogs can grey the control
    out: naming a weights file is not proof of what is inside it, so this is
    deliberately one-sided. It refuses what it can positively identify -- the
    dropdown entries, which are the case that matters -- and allows everything
    else through to :func:`supports_pu`, which reads the built model and is the
    check that actually protects the run.

    The asymmetry is the point. Greying out a browsed ``best.pt`` because its
    name is unfamiliar would block the most ordinary use there is: continuing
    from weights an earlier round produced.
    """
    base = os.path.basename(str(name or "")).strip()
    if not base:
        return True, ""
    for pattern, reason in _UNSUPPORTED_NAMES:
        if pattern.search(base):
            return False, reason
    return True, ""


def _trained_from(path):
    """The model a checkpoint was trained from, per its run's args.yaml, or None.

    Ultralytics writes args.yaml into every run folder, beside the weights/
    folder that holds best.pt, and its ``model`` entry is what the run was
    started from. That is the record of what is inside a checkpoint, and it
    costs a small YAML read rather than unpickling the model.
    """
    path = str(path or "").strip()
    if not path or not os.path.isfile(path):
        return None

    folder = os.path.dirname(os.path.abspath(path))
    # weights/best.pt keeps its record one level up; a checkpoint copied out
    # with its results (Save Session) keeps it alongside
    if os.path.basename(folder).lower() == 'weights':
        folder = os.path.dirname(folder)

    args_path = os.path.join(folder, 'args.yaml')
    if not os.path.isfile(args_path):
        return None
    try:
        with open(args_path, 'r') as file:
            args = yaml.safe_load(file)
    except Exception:
        return None

    parent = args.get('model') if isinstance(args, dict) else None
    return str(parent) if parent else None


def pu_supported_model(model):
    """:func:`pu_supported_name`, extended back through a checkpoint's lineage.

    Returns ``(supported, reason, source)``, where ``source`` is the name that
    settled it: the model itself, or the model an earlier run trained it from.

    A browsed ``best.pt`` says nothing by its name, but its run folder records
    what it was trained from, and that model may itself be an earlier run's
    checkpoint. Following those records refuses a fine tuned YOLO26 the same as
    the dropdown entry it came from. Still one-sided, like the name check: a
    checkpoint with no record is allowed, and :func:`supports_pu` decides once
    the model is built.
    """
    current = str(model or "").strip()
    seen = set()
    for _ in range(MAX_LINEAGE):
        supported, reason = pu_supported_name(current)
        if not supported:
            if current != str(model or "").strip():
                reason = "It was trained from {}. {}".format(os.path.basename(current), reason)
            return False, reason, current

        parent = _trained_from(current)
        if not parent:
            break
        key = os.path.normcase(os.path.abspath(parent)) if os.path.isfile(parent) else parent
        if key in seen:
            break
        seen.add(key)
        current = parent

    return True, "", str(model or "").strip()


# Weights as they ship, which know somebody else's labels, by the exact names the
# dropdowns use. A config (.yaml) holds no weights at all.
_STOCK_WEIGHTS = re.compile(r'^(yolov?\d+(-(spp|tiny))?[a-z]?6?u?(-(seg|oiv7))?|rtdetr-[a-z0-9]+)\.pt$|\.ya?ml$', re.I)


def pu_can_start_from(model):
    """:func:`pu_supported_model`, for the weights a run would start from right now.

    The difference is stock weights. Their family can run PU, but only from weights
    that already know the user's labels, and those do not. Only the name itself is
    asked, never what it was trained from: a best.pt that began as yolo11n.pt is
    exactly what is wanted. The weights are checked for real, against the labels,
    when the run starts (:meth:`_PURun.get_model`).
    """
    supported, reason, source = pu_supported_model(model)
    if supported and _STOCK_WEIGHTS.search(os.path.basename(source)):
        return False, PU_WEIGHTS_NOTE, source
    return supported, reason, source


# The size letter of a refused family, so the suggestion keeps the model the
# same size. YOLOv10's b (balanced) sits between m and l; l is the nearer offer.
_REFUSED_SIZE = re.compile(r'yolo_?v?(?:10|26)([nsmblx])', re.I)


def pu_alternative(name):
    """The YOLO11 model of the same size and task as a refused one, or None.

    The task suffix is carried across, because the offer has to be a model the
    user can actually train: the alternative to ``yolo26n-seg.pt`` is
    ``yolo11n-seg.pt``, and suggesting ``yolo11n.pt`` there would answer a
    segmentation question with a detection model.
    """
    base = os.path.basename(str(name or ""))
    match = _REFUSED_SIZE.search(base)
    if not match:
        return None
    size = match.group(1).lower()
    suffix = "-seg" if "-seg" in base.lower() else ""
    return "yolo11{}{}.pt".format('l' if size == 'b' else size, suffix)


def pu_unavailable_tooltip(model, reason, source):
    """The PU Dataset tooltip for a model that cannot run it: why, and what can."""
    name = os.path.basename(str(model or "")) or "this model"
    lines = ["Not available for {}.".format(name),
             textwrap.fill(reason, width=78),
             "",
             PU_MODELS_NOTE]

    alternative = pu_alternative(source)
    if alternative:
        lines.append("Try {} instead: the same size, and it supports PU Dataset.".format(alternative))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------------------------------------------------------


class _PUIgnoreBand:
    """Leaves what is inside an image's ignored regions out of the class loss.

    Mixed in front of ``v8DetectionLoss`` or ``v8SegmentationLoss``. Both reach
    their classification term through ``get_assigned_targets_and_loss``, which
    is the single method this overrides, so the feature is the same code on both
    tasks rather than two copies that have to be kept in step.

    The trainer sets ``ignore`` before every batch: one tensor of normalized xyxy
    boxes per image. With nothing in it this is the stock loss, on the stock code
    path.

    It never writes to ``batch``. The model's positives are exactly the boxes and
    polygons the user drew. On a segmentation model the mask term is untouched for
    the same reason: ``v8SegmentationLoss`` builds it from the ``fg_mask`` this
    method hands back, and an anchor matched to an annotation is never ignored.
    """

    is_pu_criterion = True  # read by the trainer's callbacks

    def __init__(self, model, *args, ignore_conf=IGNORE_CONF, **kwargs):
        # *args/**kwargs pass tal_topk and tal_topk2 through to whichever loss
        # this is mixed into, so neither subclass has to restate that signature.
        super().__init__(model, *args, **kwargs)
        self.ignore_conf = ignore_conf
        self.ignore = ()
        # Regions seen in the epoch in progress, and in the one before it.
        self.epoch_ignore_count = 0
        self.last_ignore_count = 0
        # The names belonging to *this* method's three-element loss tensor,
        # which is not always self.loss_names: v8SegmentationLoss rewrites that
        # to five entries (box, seg, cls, dfl, sem), and zipping five names
        # against three values would label the cls term "seg_loss". The trainer
        # takes its progress-bar headings from the criterion's dict on the first
        # batch, so a wrong key here is a wrong column for the whole run.
        self._pu_loss_names = ("box_loss", "cls_loss",
                               "dfl_loss" if self.use_dfl else "l1_loss")

    def _kept_anchors(self, centers, size, fg_mask):
        """(bs, num_anchors) float mask: 0 for an anchor to leave out, 1 to keep.

        Every anchor centered in a region, not just the best one: NMS removes a
        YOLO model's duplicates, so nothing has to be learned from them.
        """
        keep = torch.ones(fg_mask.shape, device=centers.device)
        for i, boxes in enumerate(self.ignore):
            if len(boxes):
                x1, y1, x2, y2 = (boxes.to(centers) * size).T[..., None]
                x, y = centers.T
                keep[i][((x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)).any(0)] = 0.0
        # An anchor the assigner matched to an annotation is never dropped.
        return torch.where(fg_mask.bool(), torch.ones_like(keep), keep)

    def get_assigned_targets_and_loss(self, preds, batch):
        """The stock body with one masked term.

        Mirrors ``v8DetectionLoss.get_assigned_targets_and_loss`` (checked
        against ultralytics 8.4.153 and 8.4.171, the ends of the supported
        range) because the regions have to be taken out of ``bce_loss``
        *before* it is reduced, and the stock method reduces on the way out.
        A batch with no regions goes to the stock method itself.

        Two deliberate divergences from the newest stock body, both kept for the
        8.4.153 floor and neither of them changing the result: ``max(..., 1)``
        rather than ``.clamp_(min=1)``, and the ``if fg_mask.sum()`` guard
        around ``bbox_loss`` that stock dropped once ``BboxLoss`` learned to
        return zero on an empty foreground by itself.

        ``v8SegmentationLoss`` calls this too and takes its assigned targets
        from the first return value, so the mask term it then computes is built
        on the same ``fg_mask`` -- the user's own annotations -- and never sees
        a region.
        """
        if not any(len(boxes) for boxes in self.ignore):
            return super().get_assigned_targets_and_loss(preds, batch)

        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))  # (bs, num_anchors, nc)
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        # The one PU line. Note the divisor is left alone: dividing by the
        # surviving anchors instead would re-inflate the loss to its old scale
        # and undo the exclusion.
        keep = self._kept_anchors(anchor_points * stride_tensor, imgsz[[1, 0, 1, 0]], fg_mask)
        bce_loss = bce_loss * keep.unsqueeze(-1)
        loss[1] = bce_loss.sum() / target_scores_sum  # BCE

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )
        # WARNING: line below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[0] += pred_distri[..., :0].sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain
        # A dict, not the bare tensor: the trainer averages the epoch's losses
        # with loss_items.items().
        # _pu_loss_names rather than self.loss_names -- see __init__.
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self._pu_loss_names, loss.detach())),
        )  # loss(box, cls, dfl)


class PUDetectionLoss(_PUIgnoreBand, v8DetectionLoss):
    """The stock detection loss with the ignored regions left out."""


class PUSegmentationLoss(_PUIgnoreBand, v8SegmentationLoss):
    """The stock instance segmentation loss with the ignored regions left out.

    Nothing to add. ``v8SegmentationLoss.loss`` gets its box, cls and dfl terms
    by calling ``get_assigned_targets_and_loss``, which the mixin has already
    replaced, and then adds its mask term from the assigned targets it gets
    back. The regions reach the classification loss and stop there.
    """


class PURTDETRLoss(RTDETRDetectionLoss):
    """RT-DETR's loss with one query per ignored region left out of the class term.

    The trainer sets ``ignore`` before every batch: one tensor of normalized xyxy
    boxes per image. With nothing in it this is the stock loss, on the stock code
    path. The box terms never change, since they only ever read matched queries.

    This applies to every decoder layer and to the encoder's proposals, each with
    its own matching. The denoising queries ("_dn") are left alone: they are noised
    copies of the user's own annotations, not guesses about the image.
    """

    is_pu_criterion = True  # read by the trainer's callbacks

    def __init__(self, *args, ignore_conf=IGNORE_CONF, **kwargs):
        super().__init__(*args, **kwargs)
        self.ignore_conf = ignore_conf
        self.ignore = ()
        self.epoch_ignore_count = 0
        self.last_ignore_count = 0

    def _get_loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, postfix="", match_indices=None):
        if postfix != "_dn" and any(len(boxes) for boxes in self.ignore):
            # Matched here, on the untouched scores, so what is ignored can never
            # change which query an annotation is given.
            if match_indices is None:
                match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)
            ignored = self._ignored_queries(pred_bboxes, pred_scores, match_indices)
            pred_scores = pred_scores.masked_fill(ignored[..., None], IGNORED_LOGIT)
        return super()._get_loss(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, postfix, match_indices)

    @torch.no_grad()
    def _ignored_queries(self, pred_bboxes, pred_scores, match_indices):
        """(bs, num_queries) bool: the most confident unmatched query on each region.

        One, not all of them. A second query on the same object is a duplicate, and
        duplicates have to stay punished whether or not the object is annotated.
        """
        ignored = torch.zeros(pred_scores.shape[:2], dtype=torch.bool, device=pred_scores.device)
        for i, boxes in enumerate(self.ignore):
            if not len(boxes):
                continue
            # float32: the area of a small normalized box does not survive half precision
            on_region = box_iou(xywh2xyxy(pred_bboxes[i].float()), boxes.float()) >= QUERY_IOU
            scores = pred_scores[i].float().sigmoid().amax(-1, keepdim=True) * on_region
            scores[match_indices[i][0]] = 0  # an annotation's own query is never ignored
            best, query = scores.max(0)
            ignored[i, query[best > 0]] = True
        return ignored


# ----------------------------------------------------------------------------------------------------------------------
# Early stopping
# ----------------------------------------------------------------------------------------------------------------------


def epoch_recall(metrics):
    """Validation recall out of an Ultralytics metrics dict, or None.

    Prefers the mask figure when there is one, matching how the rest of the
    toolbox reports a segmentation run, and falls back to any key that names
    recall so a future column rename degrades to "no recall" rather than to a
    wrong number.
    """
    for key in ('metrics/recall(M)', 'metrics/recall(B)'):
        if key in metrics:
            try:
                return float(metrics[key])
            except (TypeError, ValueError):
                return None
    for key, value in metrics.items():
        if 'recall' in key.lower():
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


class UnionEarlyStopping:
    """``EarlyStopping`` over the union of fitness and validation recall.

    Ultralytics stops on ``fitness``, which for detection is mAP50-95 alone. On a
    positive-unlabeled val split every object the model newly finds counts
    against it, so a run can be improving at exactly the job it was given while
    its fitness falls. Stock early stopping then ends it mid-improvement, and the
    Active Learning dialog's ``patience`` of 10 makes that likely rather than
    theoretical. That is PU's problem first -- PU spends mAP on purpose -- but
    not only PU's: an Active Learning val split is partly labeled whatever the
    round trains with, and a warm-started plain round that dips and then
    recovers was being ended at epoch 11 of 30, before it could.

    So this waits for **both** signals to stall: ``patience`` is measured from the
    more recent of the last fitness improvement and the last recall improvement.
    It can stop later than the stock rule and never earlier, which is why it is
    safe to install unconditionally. The user's ``patience`` value is still the
    user's -- this changes what counts as "no improvement", not how long to wait
    for it.

    Deliberately not a subclass: ``EarlyStopping.__call__`` logs its own stop
    message, and delegating would print "training stopped early" on epochs this
    rule goes on to veto.

    ``possible_stop`` is as load-bearing as the return value. The trainer reads it
    to decide whether to validate at all (``if self.args.val or final_epoch or
    self.stopper.possible_stop or self.stop``), and recall only exists if
    validation ran, so it is reported from the union too.
    """

    def __init__(self, patience, recall_of):
        self.patience = patience or float('inf')
        # Called with no arguments; returns this epoch's validation recall or None.
        self._recall_of = recall_of
        self.best_fitness = 0.0
        self.best_epoch = 0
        self.best_recall = None
        self.best_recall_epoch = 0
        self.possible_stop = False

    def __call__(self, epoch, fitness):
        if fitness is None:  # val=False; matches EarlyStopping's own guard
            return False

        if fitness > self.best_fitness or self.best_fitness == 0:
            self.best_epoch = epoch
            self.best_fitness = fitness
        fitness_delta = epoch - self.best_epoch

        recall = None
        try:
            recall = self._recall_of()
        except Exception:  # a metrics dict this cannot read must not end the run
            recall = None
        if recall is not None and (self.best_recall is None or recall > self.best_recall):
            self.best_recall = recall
            self.best_recall_epoch = epoch
        # With no recall to read, fall back to fitness alone rather than to a
        # delta of zero, which would be a run that can never stop.
        recall_delta = (epoch - self.best_recall_epoch
                        if self.best_recall is not None else fitness_delta)

        # The union: stalled only where neither has improved recently.
        delta = min(fitness_delta, recall_delta)
        self.possible_stop = delta >= (self.patience - 1)
        stop = delta >= self.patience
        if stop and RANK in (-1, 0):
            LOGGER.info(
                f"Early stopping: no improvement in fitness (best epoch "
                f"{self.best_epoch}, {self.best_fitness:.4f}) or recall (best epoch "
                f"{self.best_recall_epoch}"
                + (f", {self.best_recall:.4f}" if self.best_recall is not None else "")
                + f") for {self.patience} epochs. Both are required to stall, because "
                f"on a partly labeled val split recall can still be improving while "
                f"fitness falls.")
        return stop


# The name this had while only PU runs installed it.
_PUEarlyStopping = UnionEarlyStopping


def install_union_stopping(trainer):
    """Callback: swap a trainer's ``EarlyStopping`` for :class:`UnionEarlyStopping`.

    Registered on ``on_pretrain_routine_end``, which Ultralytics fires at the end
    of ``_setup_train``, right after it creates the stock stopper -- so this
    replaces it before the first epoch. A PU trainer installs its own and does
    not need this.
    """
    trainer.stopper = UnionEarlyStopping(
        getattr(trainer.args, 'patience', 0),
        lambda: epoch_recall(getattr(trainer, 'metrics', None) or {}),
    )
    if RANK in (-1, 0):
        LOGGER.info(f"Early stopping waits for fitness AND recall to stall "
                    f"(patience={trainer.stopper.patience}).")


# ----------------------------------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------------------------------


class _PURun:
    """What every PU run shares, as a mixin over a stock trainer.

    The weights a run starts from look through the training images once, before
    training. What they are fairly sure about, and no person has settled, is left out
    of the loss for the whole run. Only the training loss differs from a stock run:
    the EMA copy, which is what gets saved, keeps the stock loss, so best.pt is an
    ordinary checkpoint.

    Its settings are taken as constructor arguments because Ultralytics builds the
    trainer itself from the class it is handed, as
    ``trainer(overrides=..., _callbacks=...)``, and refuses any key it does not
    know in ``overrides``. A caller that sets any hands it
    ``functools.partial(trainer, pu_ignore_conf=...)``:

        pu_ignore_conf      the score at which a region is left out of the loss
        pu_complete_images  image paths, as the dataset spells them, left alone
        pu_progress         called as (done, total) while the model looks through
                            the images; returning False ends the search early

    Everything else is the constants at the top of this module.
    """

    pu_dataset_slot = None  # (module, name) the stock trainer builds its dataset from

    def __init__(self, *args, pu_ignore_conf=None, pu_complete_images=(), pu_progress=None, **kwargs):
        if pu_ignore_conf is None:
            pu_ignore_conf = IGNORE_CONF
        pu_ignore_conf = float(pu_ignore_conf)
        # Strictly inside (0, 1): at 0 every prediction would be left out, and at
        # 1 none would, which is PU switched off by another name.
        if not 0.0 < pu_ignore_conf < 1.0:
            raise ValueError(f"PU Threshold must be between 0 and 1 (got {pu_ignore_conf}).")
        self.pu_ignore_conf = pu_ignore_conf
        self.pu_complete_images = tuple(pu_complete_images or ())
        self.pu_progress = pu_progress
        # im_file -> regions found on it, normalized xywh. Kept because Ultralytics
        # builds the dataset again after running out of memory.
        self._pu_regions = {}
        self._pu_finder = None  # the starting weights, until they have looked
        self._pu_classes = []  # the finder's classes that are among the user's labels
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Finding the regions
    # ------------------------------------------------------------------

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Refuse weights that cannot recognize any of the labels being trained.

        They would find no regions, or the wrong ones, and the run would quietly
        be normal training. One class to one class passes whatever the two are
        called: Ultralytics copies that head across as it is.

        The weights themselves are kept to do the looking, not the model built from
        them: with a new label its class layer starts over and recognizes nothing.
        """
        def spelled(names):
            return {index: str(name).strip().lower() for index, name in dict(names or {}).items()}

        labels = set(spelled(self.data["names"]).values())
        known = spelled(getattr(weights, "names", None))
        self._pu_classes = [index for index, name in known.items() if name in labels]
        if not self._pu_classes and len(labels) == len(known) == 1:
            self._pu_classes = list(known)
        if not self._pu_classes:
            raise ValueError(PU_WEIGHTS_NOTE)
        self._pu_finder = weights
        return super().get_model(cfg, weights, verbose)

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":
            return super().build_dataset(img_path, mode, batch)
        if self.args.tile:
            raise ValueError("PU Dataset cannot train with 'tile' on.")

        # Imported here: this module also has to load on its own, without Qt.
        from coralnet_toolbox.MachineLearning.InPlaceTraining import carrying_dataset

        # The stock trainer constructs the class its module names, with no way to
        # ask for another, so one that can carry the regions through augmentation
        # stands in for it during this call.
        module, name = self.pu_dataset_slot
        named = getattr(module, name)
        setattr(module, name, carrying_dataset(named))
        try:
            dataset = super().build_dataset(img_path, mode, batch)
        finally:
            setattr(module, name, named)

        self._pu_find_regions(dataset, batch)
        nothing = np.zeros((0, 4), dtype=np.float32)
        for label in dataset.labels:
            label["ignored"] = self._pu_regions.get(label["im_file"], nothing)
        # Again, now that there are boxes to carry.
        dataset.transforms = dataset.build_transforms(hyp=copy(self.args))
        return dataset

    @torch.no_grad()
    def _pu_find_regions(self, dataset, batch=None):
        """Run the starting weights over the training images, once.

        Keeps what they are at least PU Threshold sure of, unless a person has
        already settled it: annotated it, deleted it, or marked the image complete.
        """
        complete = set(self.pu_complete_images)
        todo = [i for i, label in enumerate(dataset.labels)
                if label["im_file"] not in self._pu_regions and label["im_file"] not in complete]
        if not todo or self._pu_finder is None:
            return
        LOGGER.info(f"PU: looking for unlabeled objects on {len(todo)} training images...")

        # A copy, so nothing about the caller's model changes: RT-DETR's decoder
        # caches its anchors during a forward pass.
        model = deepcopy(unwrap_model(self._pu_finder)).float().to(self.device).eval()
        size = max(1, min(int(batch or 8), 8))
        side = dataset.imgsz
        # Off while loading, or the images would be kept for mosaic and then handed
        # to every dataloader worker.
        augment, dataset.augment = dataset.augment, False
        try:
            with ThreadPoolExecutor(size) as pool:
                for start in range(0, len(todo), size):
                    if self.pu_progress is not None and self.pu_progress(start, len(todo)) is False:
                        LOGGER.info(f"PU: stopped looking after {start} images.")
                        break
                    indices = todo[start:start + size]
                    loaded = [image[0] for image in pool.map(dataset.load_image, indices)]
                    # YOLO images keep their shape, so each is padded to a square.
                    # RT-DETR's already are one.
                    images = np.full((len(loaded), side, side, loaded[0].shape[-1]), 114, dtype=loaded[0].dtype)
                    for image, whole in zip(loaded, images):
                        whole[:image.shape[0], :image.shape[1]] = image
                    if images.shape[-1] == 3:
                        images = images[..., ::-1]  # BGR to RGB
                    images = torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).to(self.device).float() / 255
                    with autocast(bool(self.amp), device=self.device.type):
                        preds = model(images)
                    # The predictions are first in however many tuples a head returns.
                    while isinstance(preds, (list, tuple)):
                        preds = preds[0]
                    found = self._pu_detections(preds.float(), model, side)
                    for i, image, (boxes, scores) in zip(indices, loaded, found):
                        height, width = image.shape[:2]
                        boxes = boxes * boxes.new_tensor([side / width, side / height] * 2)
                        label = dataset.labels[i]
                        self._pu_regions[label["im_file"]] = self._pu_unsettled(boxes.clamp(0, 1), scores, label)
                else:
                    self._pu_finder = None
        finally:
            dataset.augment = augment
        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        counts = [len(regions) for regions in self._pu_regions.values()]
        LOGGER.info(f"PU: {sum(counts)} regions on {sum(map(bool, counts))} of {len(dataset.labels)} "
                    f"images are left out of the loss.")

    def _pu_detections(self, preds, model, side):
        """Per image, (xyxy boxes as fractions of the square, scores) from PU Threshold up."""
        raise NotImplementedError

    def _pu_unsettled(self, boxes, scores, label):
        """One image's confident predictions that no person has ruled on, as xywh."""
        boxes = boxes[nms(boxes, scores, 0.5)[:MAX_REGIONS]]
        for settled, limit in ((label["bboxes"], DEDUP_IOU), (label.get("rejected"), REJECT_IOU)):
            if settled is not None and len(settled) and len(boxes):
                settled = xywh2xyxy(torch.as_tensor(settled, dtype=boxes.dtype, device=boxes.device))
                boxes = boxes[box_iou(boxes, settled).amax(1) < limit]
        return xyxy2xywh(boxes).cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------
    # The run
    # ------------------------------------------------------------------

    def _pu_criterion(self, model):
        """The loss this trainer trains with."""
        raise NotImplementedError

    def _setup_train(self):
        super()._setup_train()
        self._pu_install(self._pu_criterion(unwrap_model(self.model)))

    def preprocess_batch(self, batch):
        """Hand each batch's regions to the loss, which the model never shows them to."""
        batch = super().preprocess_batch(batch)
        crit = getattr(self.model, "criterion", None)
        if getattr(crit, "is_pu_criterion", False):
            crit.ignore = [boxes.to(self.device) for boxes in batch["ignored"]]
            crit.epoch_ignore_count += sum(map(len, crit.ignore))
        return batch

    def pu_epoch_note(self):
        """One short phrase describing what PU did this epoch, for the GUI log."""
        crit = getattr(self.model, "criterion", None)
        return f"PU: {crit.epoch_ignore_count} regions left out" if getattr(crit, "is_pu_criterion", False) else ""

    def _pu_epoch_start(self, *args, **kwargs):
        if self.epoch > 0:
            self._pu_close_epoch(self.model.criterion)

    def _pu_install(self, criterion):
        """Swap the loss in, and set up what a PU run records and stops on."""
        # Ultralytics builds the criterion lazily on the first loss call and
        # caches it here, so assigning it now is what swaps the loss.
        self.model.criterion = criterion

        # One row per completed epoch: how many regions its batches carried.
        self.pu_diag_csv = os.path.join(str(self.save_dir), "pu_diagnostics.csv")
        os.makedirs(str(self.save_dir), exist_ok=True)
        with open(self.pu_diag_csv, "w") as f:
            f.write("epoch,ignore_conf,ignore_count\n")

        # Stop on the union of fitness and recall, not on fitness alone. Installed
        # after super()._setup_train(), which is what creates the stock stopper.
        self.stopper = UnionEarlyStopping(
            getattr(self.args, 'patience', 0),
            lambda: self.epoch_recall(getattr(self, 'metrics', None) or {}),
        )

        self._pu_best_recall = None
        self.add_callback("on_train_epoch_start", self._pu_epoch_start)
        # on_model_save, not on_fit_epoch_end: see _pu_track_recall.
        self.add_callback("on_model_save", self._pu_track_recall)
        self.add_callback("on_train_end", self._pu_finalize)

    # Also a method, as it was before it moved out to serve plain runs too.
    epoch_recall = staticmethod(epoch_recall)

    def _pu_track_recall(self, *args, **kwargs):
        """Keep a copy of the epoch that recalled best, as recall_best.pt.

        ``best.pt`` is selected by Ultralytics on fitness, which for detection is
        mAP50-95 alone. Under PU that is the number being deliberately spent: a
        model that starts finding objects nobody labelled scores those finds as
        false positives, so it can go on improving at the job it was given while
        its fitness falls, and the epoch worth keeping is never written.

        This runs as ``on_model_save``, which Ultralytics fires right after it
        has appended the epoch's row to results.csv and written ``last.pt`` -- so
        ``last.pt`` is exactly this epoch's model, and copying it is cheaper and
        far safer than re-serialising a checkpoint by hand. Whoever reads the run
        afterwards can find the same epoch by taking the best recall in
        results.csv; both use a strict improvement, so both settle a tie on the
        earlier epoch.

        Not ``on_fit_epoch_end``, which this used to be. ``final_eval`` fires that
        once more after the last epoch, carrying best.pt's re-validation in
        ``trainer.metrics`` while ``last.pt`` is still the final epoch, so a
        re-validated recall a hair above the best epoch's copied the final epoch
        over recall_best.pt. Measured in scripts/PU_Testbed.py: 3 of 18 rounds,
        and in 2 of those the file then held the wrong epoch. ``final_eval`` never
        fires ``on_model_save``.

        Best-effort throughout: a failure here must not end a run that is
        otherwise fine, because ``best.pt`` is still there to fall back on.
        """
        if RANK not in (-1, 0):
            return
        try:
            recall = self.epoch_recall(getattr(self, 'metrics', None) or {})
            if recall is None or (self._pu_best_recall is not None
                                  and recall <= self._pu_best_recall):
                return

            wdir = str(getattr(self, 'wdir', '') or
                       os.path.join(str(self.save_dir), 'weights'))
            last = os.path.join(wdir, 'last.pt')
            if not os.path.isfile(last):
                # save=False, or an epoch Ultralytics chose not to write.
                return

            shutil.copyfile(last, os.path.join(wdir, RECALL_CHECKPOINT))
            self._pu_best_recall = recall
            LOGGER.info(f"PU: epoch {self.epoch + 1} is the best recall so far "
                        f"({recall:.4f}); saved {RECALL_CHECKPOINT}.")
        except Exception as e:
            LOGGER.warning(f"PU: could not update {RECALL_CHECKPOINT} (non-fatal): {e}")

    def _pu_log_diagnostics(self, epoch, crit):
        if RANK not in (-1, 0):
            return
        with open(self.pu_diag_csv, "a") as f:
            f.write(f"{epoch + 1},{crit.ignore_conf:.4f},{crit.last_ignore_count}\n")

    def _pu_close_epoch(self, crit):
        """Write the finished epoch's row and start counting the next one."""
        crit.last_ignore_count = crit.epoch_ignore_count
        self._pu_log_diagnostics(self.epoch - 1, crit)
        crit.epoch_ignore_count = 0

    def _pu_finalize(self, *args, **kwargs):
        """Write the last epoch's row; no epoch-start call is coming to do it."""
        crit = getattr(self.model, "criterion", None)
        if not getattr(crit, "is_pu_criterion", False):
            return
        crit.last_ignore_count = crit.epoch_ignore_count
        self._pu_log_diagnostics(self.epoch, crit)


class _PUAnchorTrainer(_PURun):
    """A PU run on an anchor-based YOLO head.

    Mixed in front of ``DetectionTrainer`` or ``SegmentationTrainer``. Which of
    those it is decides the model class, the validator and the dataset. Pairing them
    wrong is silent rather than loud: a segmentation run put through
    ``DetectionTrainer`` builds a ``DetectionModel``, trains happily, and never trains
    a mask. Call :func:`pu_trainer_for` rather than picking a class by hand.
    """

    pu_dataset_slot = (detection_build, 'YOLODataset')
    pu_loss_cls = None  # set by the concrete trainers below

    def _pu_criterion(self, model):
        return self.pu_loss_cls(model, ignore_conf=self.pu_ignore_conf)

    def _pu_detections(self, preds, model, side):
        # nc is load-bearing on a segmentation model: left out, NMS takes the mask
        # coefficients after the class scores for more classes.
        found = non_max_suppression(preds, conf_thres=self.pu_ignore_conf, iou_thres=0.5, max_det=MAX_REGIONS,
                                    nc=model.model[-1].nc, classes=self._pu_classes)
        return [(pred[:, :4] / side, pred[:, 4]) for pred in found]


class PUDetectionTrainer(_PUAnchorTrainer, DetectionTrainer):
    """DetectionTrainer that leaves unannotated objects its starting weights can see
    out of the loss."""

    pu_loss_cls = PUDetectionLoss


class PUSegmentationTrainer(_PUAnchorTrainer, SegmentationTrainer):
    """The same over SegmentationTrainer, which is what builds a ``SegmentationModel``
    and makes ``metrics/recall(M)``, the figure :func:`epoch_recall` prefers."""

    pu_loss_cls = PUSegmentationLoss


class PURTDETRTrainer(_PURun, rtdetr_train.RTDETRTrainer):
    """The same over RTDETRTrainer."""

    pu_dataset_slot = (rtdetr_train, 'RTDETRDataset')

    def _pu_criterion(self, model):
        return PURTDETRLoss(nc=model.nc, use_vfl=True, ignore_conf=self.pu_ignore_conf)

    def _pu_detections(self, preds, model, side):
        found = []
        classes = torch.tensor(self._pu_classes, device=preds.device)
        for pred in preds:  # (queries, xywh as fractions + score + class)
            pred = pred[(pred[:, 4] >= self.pu_ignore_conf) & torch.isin(pred[:, 5], classes)]
            found.append((xywh2xyxy(pred[:, :4]), pred[:, 4]))
        return found


# The tasks PU can train, and the trainer each one needs. The dialogs read this
# rather than naming a class, so adding a task is one entry here instead of a
# condition in every caller -- and so no caller can pair a task with the wrong
# trainer, which trains without error and without masks.
PU_TRAINERS = {
    'detect': PUDetectionTrainer,
    'segment': PUSegmentationTrainer,
}


def pu_trainer_for(task, model=None):
    """The PU trainer for a task, or None when that task has no PU path.

    None is the answer for classify and semantic, and it is the same answer the
    dialogs use to decide whether to offer the control at all. Give it the built
    model too when there is one: RT-DETR detects like the others but needs its own
    trainer.
    """
    task = str(task or "").strip().lower()
    if task == 'detect' and model is not None and _has_rtdetr_head(model):
        return PURTDETRTrainer
    return PU_TRAINERS.get(task)
