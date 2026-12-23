# Refit annotations to the objects inside them: rectangles with SAM box prompts,
# polygons from SAM's masks, and plain bounding boxes for polygons. Qt-free; the
# Fitting tab of the Morphological Operations dialog drives it.

import os
import warnings
from time import perf_counter as _now
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# Before rasterio loads GDAL: decode compressed TIFF tiles on every core
os.environ.setdefault('GDAL_NUM_THREADS', 'ALL_CPUS')

import cv2
import numpy as np
import torch

# Plain photos have no georeferencing; rasterio warns on every open. Set once
# here: warnings.catch_warnings() is not thread-safe, and images open on threads.
try:
    from rasterio.errors import NotGeoreferencedWarning
    warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
except ImportError:
    pass


CV2_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')

# What fit_boxes decides for each box; see decide
UPDATED = 'updated'
REVIEW = 'review'
UNCHANGED = 'unchanged'
IGNORED = 'ignored'


@dataclass
class FitSettings:
    """Every knob of a fit. The tab exposes none of them yet.

    Defaults come from the loose-box benchmark (MIR TagLab polygon bounds as
    ground truth, 631 boxes each grown 5-40% per side): feeding the refit back
    as the prompt three times lifted mean IoU 0.649 -> 0.704; growth above 10%
    meant about half the refits were worse than the original; a SAM score
    under 0.8 was a coin flip.
    """

    # Decoding
    iterations: int = 3             # times each refit is fed back as the prompt (decoder only)
    chunk: int = 256                # box prompts decoded per batch; halves on out-of-memory
    keep_islands: bool = False      # fit the whole mask, not only the piece overlapping the box

    # Encoding
    mode: str = 'auto'              # auto: whole image when it shows a box large enough, else crops
    min_object_px: float = 64       # smallest short side (encoder pixels) a box is shown to SAM at
    context: float = 0.5            # crop context around each box, as a fraction of its size per side
    min_crop: int = 256             # smallest crop side (image pixels)
    max_full_pixels: float = 64e6   # larger images are read by window and use crops only

    # Decision (percent; change = 1 - IoU(old, new))
    min_score: float = 0.5          # lower SAM predicted IoU fails
    min_change: float = 0.0         # at or below, the box is left alone
    review_threshold: float = 70.0  # at or below, the refit replaces the original
    max_growth: float = 10.0        # refits with more of their area outside the original go to review
    ignore_threshold: float = 100.0  # above review_threshold and at or below this, review; above, dropped

    # Polygons
    polygon_epsilon: float = 1.0    # Douglas-Peucker tolerance, in traced pixels
    max_polygon_side: int = 1024    # a mask is traced at most this many pixels a side


# ----------------------------------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------------------------------


def to_bgr(bands):
    """BGR uint8 [H, W, 3] from rasterio's [C, H, W] bands (gray repeated, >8-bit stretched)."""
    bands = bands[:3] if bands.shape[0] >= 3 else np.repeat(bands[:1], 3, axis=0)
    if bands.dtype != np.uint8:
        bands = bands.astype(np.float32)
        low, high = np.nanmin(bands), np.nanmax(bands)
        bands = ((bands - low) * (255.0 / max(high - low, 1e-6))).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(bands.transpose(1, 2, 0)[..., ::-1])


class ImageSource:
    """One image's pixels in BGR, whole or by window.

    An image up to ``max_full_pixels`` is read whole; a larger one keeps no
    pixels and is read by window on a thread of its own, which also owns its
    rasterio handle (handles are not thread-safe). The app's own Raster handle
    is never touched.

    EXIF orientation is ignored, as the app's rasterio reads ignore it, so the
    pixels line up with the annotations.
    """

    def __init__(self, path, max_full_pixels):
        import rasterio

        self.path = path
        with rasterio.open(path) as src:
            self.width, self.height = src.width, src.height
            self.windowed = self.width * self.height > max_full_pixels
            self.full = None if self.windowed else self._read_full(src)
        self._src = None

    def _read_full(self, src):
        if os.path.splitext(self.path)[1].lower() in CV2_EXTENSIONS:
            bgr = cv2.imread(self.path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is not None and bgr.shape[:2] == (self.height, self.width):
                return bgr
        return to_bgr(src.read())

    def _read_window(self, window):
        import rasterio
        from rasterio.windows import Window

        if self._src is None:
            self._src = rasterio.open(self.path)
        x0, y0, x1, y1 = window
        indexes = [1, 2, 3] if self._src.count >= 3 else [1]
        return to_bgr(self._src.read(indexes, window=Window(x0, y0, x1 - x0, y1 - y0)))

    def _close(self):
        if self._src is not None:
            self._src.close()
            self._src = None

    def windows(self, windows, lookahead=3):
        """Yield the BGR pixels of each ``(x0, y0, x1, y1)`` in order, reading ahead."""
        if not self.windowed:
            for x0, y0, x1, y1 in windows:
                yield np.ascontiguousarray(self.full[y0:y1, x0:x1])
            return
        reader = ThreadPoolExecutor(max_workers=1)
        pending = deque()
        try:
            queue = iter(windows)
            for window in queue:
                pending.append(reader.submit(self._read_window, window))
                if len(pending) > lookahead:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
            reader.submit(self._close).result()
            reader.shutdown()


def read_ahead(paths, max_full_pixels):
    """Yield ``(path, future)`` per path, the next image already loading on a thread.

    ``future.result()`` is the path's ImageSource, or raises the read's error.
    Reading the next image while SAM fits the current one takes the read off
    the critical path: about a fifth of the time per HD frame (179 to 142 ms a
    frame with sam2.1_b). At most two images are held: the one being fitted
    and the next. Closing the generator early (a canceled run) drops a read not
    yet started and waits for one in progress.
    """
    paths = list(paths)
    if not paths:
        return
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(ImageSource, paths[0], max_full_pixels)
        try:
            for i, path in enumerate(paths):
                current = pending
                pending = None
                if i + 1 < len(paths):
                    pending = reader.submit(ImageSource, paths[i + 1], max_full_pixels)
                yield path, current
        finally:
            if pending is not None:
                pending.cancel()


# ----------------------------------------------------------------------------------------------------------------------
# Encode planning
# ----------------------------------------------------------------------------------------------------------------------


def square_window(x0, y0, x1, y1, side, width, height):
    """A ``side``-square around the rect's center, shifted inside the image (and clipped to it)."""
    side_w, side_h = min(side, width), min(side, height)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    left = int(round(min(max(cx - side_w / 2.0, 0), width - side_w)))
    top = int(round(min(max(cy - side_h / 2.0, 0), height - side_h)))
    return left, top, int(left + side_w), int(top + side_h)


def pack_crops(boxes, ids, width, height, imgsz, min_object_px, context, min_crop):
    """Group boxes into shared square crops; returns ``[(window, ids)]``.

    Each box brings its context window (the box grown by ``context`` of its size
    on every side) and a cap on the crop side: the largest side at which its
    short side still spans ``min_object_px`` pixels once the crop is resized to
    ``imgsz``. A box joins the existing crop it grows least, if the grown crop
    stays within every member's cap; otherwise it starts a crop of its own.
    Crops are squared up to their long side (the encoder pads to a square
    anyway, so that context is free) and never below ``min_crop``.
    """
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    win = np.stack([
        np.clip(boxes[:, 0] - context * bw, 0, width),
        np.clip(boxes[:, 1] - context * bh, 0, height),
        np.clip(boxes[:, 2] + context * bw, 0, width),
        np.clip(boxes[:, 3] + context * bh, 0, height),
    ], axis=1)
    own = np.maximum(win[:, 2] - win[:, 0], win[:, 3] - win[:, 1])
    cap = np.maximum.reduce([imgsz * np.minimum(bw, bh) / float(min_object_px), own,
                             np.full(len(boxes), float(min_crop))])

    rects = np.zeros((len(boxes), 4))
    caps = np.zeros(len(boxes))
    members = []
    # Row-major, so a crop fills with neighbours before the next starts
    for k in np.lexsort((win[:, 0], win[:, 1])):
        g = len(members)
        if g:
            r = rects[:g]
            side = np.maximum(np.maximum(r[:, 2], win[k, 2]) - np.minimum(r[:, 0], win[k, 0]),
                              np.maximum(r[:, 3], win[k, 3]) - np.minimum(r[:, 1], win[k, 1]))
            fits = side <= np.minimum(caps[:g], cap[k])
            if fits.any():
                j = np.flatnonzero(fits)[np.argmin(side[fits])]
                rects[j, :2] = np.minimum(rects[j, :2], win[k, :2])
                rects[j, 2:] = np.maximum(rects[j, 2:], win[k, 2:])
                caps[j] = min(caps[j], cap[k])
                members[j].append(k)
                continue
        rects[g] = win[k]
        caps[g] = cap[k]
        members.append([k])

    plans = []
    for j, group in enumerate(members):
        x0, y0, x1, y1 = rects[j]
        side = int(np.ceil(max(x1 - x0, y1 - y0, min_crop)))
        plans.append((square_window(x0, y0, x1, y1, side, width, height), ids[np.asarray(group)]))
    return plans


def plan_encodes(boxes, source, imgsz, settings, context):
    """``[(window, ids, kind)]``: which encode each box is decoded against."""
    width, height = source.width, source.height
    short = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    whole = np.zeros(len(boxes), dtype=bool)
    if not source.windowed:
        if settings.mode == 'image':
            whole[:] = True
        elif settings.mode == 'auto':
            whole = short * imgsz / float(max(width, height)) >= settings.min_object_px

    plans = []
    if whole.any():
        plans.append(((0, 0, width, height), np.flatnonzero(whole), 'image'))
    rest = np.flatnonzero(~whole)
    if rest.size:
        for window, ids in pack_crops(boxes[rest], rest, width, height, imgsz,
                                      settings.min_object_px, context, settings.min_crop):
            plans.append((window, ids, 'crop'))
    return plans


# ----------------------------------------------------------------------------------------------------------------------
# SAM
# ----------------------------------------------------------------------------------------------------------------------


def encode(predictor, image):
    """Encode one BGR image; its features stay on ``predictor.features``."""
    predictor.reset_image()
    predictor.set_image(image)


@torch.inference_mode()
def decode(predictor, boxes, crop_hw, chunk):
    """Yield ``(start, logits [n, L, L], scores [n])`` for box prompts in crop pixels.

    Calls the prompt and mask decoders directly, as inference_features does,
    but stops at the low-resolution logits. inference_features would upsample
    every mask to the crop's full size (see mask_boxes). The chunk halves on an
    out-of-memory error, as predict_from_results does.
    """
    dst = tuple(predictor.imgsz)
    start = 0
    while start < len(boxes):
        try:
            prompts = predictor._prepare_prompts(dst, crop_hw, bboxes=boxes[start:start + chunk])
            logits, scores = predictor._inference_features(predictor.features, *prompts,
                                                           multimask_output=False)
        except torch.cuda.OutOfMemoryError:
            if chunk <= 1:
                raise
            chunk //= 2
            torch.cuda.empty_cache()
            continue
        yield start, logits, scores
        start += len(logits)


def _extent(profile):
    """``(lo, hi)`` of a 1D logit profile's positive run, in cell-edge units, or None.

    Cell k's logit sits at k + 0.5. Each edge is put where the logit crosses
    zero between the last negative cell and the first positive one, by linear
    interpolation, which is where a bilinear upsample puts the mask's edge.
    """
    idx = np.flatnonzero(profile > 0)
    if idx.size == 0:
        return None
    i0, i1 = idx[0], idx[-1]
    lo = 0.0 if i0 == 0 else i0 - 0.5 + profile[i0 - 1] / (profile[i0 - 1] - profile[i0])
    last = len(profile) - 1
    hi = float(len(profile)) if i1 == last else i1 + 0.5 + profile[i1] / (profile[i1] - profile[i1 + 1])
    return lo, hi


def mask_boxes(logits, crop_hw, prompts, keep_islands, keep_grids=False):
    """Refit boxes in crop pixels from SAM's low-resolution mask logits.

    Works on the decoder's grid (256 cells a side for SAM and SAM 2) instead of
    the full-size masks: those are a float per crop pixel per box, gigabytes for
    a few hundred boxes on a 24 MP image, to find four numbers each. The valid
    (unpadded) part of the grid is cut out exactly as ultralytics' scale_masks
    cuts it, so cell coordinates map to crop pixels as its upsample does.

    Unless ``keep_islands``, only the connected piece of the mask that overlaps
    the prompt box most is kept, so a stray blob elsewhere in the crop does not
    stretch the refit.

    Returns ``(boxes [n, 4], edge [n, 4], grids [n])``: boxes are NaN where SAM
    found nothing; edge is True for each side (left, top, right, bottom) the
    mask reaches the crop's border on. With ``keep_grids``, each grid is the
    cleaned logits around the mask as ``(cells, c0, r0, sx, sy)`` for
    grid_polygon (cell (r, c) of ``cells`` is grid cell (r0 + r, c0 + c), and a
    cell is sx by sy crop pixels); otherwise every grid is None.
    """
    n, size = logits.shape[0], logits.shape[-1]
    h, w = crop_hw
    gain = min(size / h, size / w)
    vw = size - int(round(size - w * gain + 0.1))
    vh = size - int(round(size - h * gain + 0.1))
    grid = logits[:, :vh, :vw].float().contiguous().cpu().numpy()
    sx, sy = w / vw, h / vh

    boxes = np.full((n, 4), np.nan)
    edge = np.zeros((n, 4), dtype=bool)
    grids = [None] * n
    for i in range(n):
        cells = grid[i]
        positive = cells > 0
        if not positive.any():
            continue
        if not keep_islands:
            count, components = cv2.connectedComponents(positive.view(np.uint8), connectivity=8)
            if count > 2:
                px0, py0, px1, py1 = prompts[i]
                c0 = int(np.clip(np.floor(px0 / sx), 0, vw - 1))
                r0 = int(np.clip(np.floor(py0 / sy), 0, vh - 1))
                c1 = int(np.clip(np.ceil(px1 / sx), c0 + 1, vw))
                r1 = int(np.clip(np.ceil(py1 / sy), r0 + 1, vh))
                votes = np.bincount(components[r0:r1, c0:c1].ravel(), minlength=count)
                votes[0] = 0
                if not votes.any():
                    votes = np.bincount(components.ravel(), minlength=count)
                    votes[0] = 0
                cells = np.where(positive & (components != votes.argmax()), np.float32(-1), cells)
        x = _extent(cells.max(axis=0))
        y = _extent(cells.max(axis=1))
        if x is None or y is None:
            continue
        boxes[i] = (x[0] * sx, y[0] * sy, x[1] * sx, y[1] * sy)
        edge[i] = (x[0] < 1.0, y[0] < 1.0, x[1] > vw - 1.0, y[1] > vh - 1.0)
        if keep_grids:
            # The positive cells plus one cell of the negative margin, which
            # places the zero crossing the upsample traces
            c0, c1 = max(int(np.floor(x[0])) - 1, 0), min(int(np.ceil(x[1])) + 1, vw)
            r0, r1 = max(int(np.floor(y[0])) - 1, 0), min(int(np.ceil(y[1])) + 1, vh)
            grids[i] = (np.array(cells[r0:r1, c0:c1], dtype=np.float32), c0, r0, sx, sy)
    return boxes, edge, grids


def decode_boxes(predictor, prompts, crop_hw, settings, timers, keep_grids=False):
    """``(boxes, scores, edge, grids)`` for box prompts against the encoded crop; see mask_boxes."""
    boxes = np.full((len(prompts), 4), np.nan)
    scores = np.zeros(len(prompts))
    edge = np.zeros((len(prompts), 4), dtype=bool)
    grids = [None] * len(prompts)
    tick = _now()
    for start, logits, score in decode(predictor, prompts, crop_hw, settings.chunk):
        stop = start + len(logits)
        scores[start:stop] = score.float().cpu().numpy()
        timers['sam'] += _now() - tick
        tick = _now()
        boxes[start:stop], edge[start:stop], grids[start:stop] = mask_boxes(
            logits, crop_hw, prompts[start:stop], settings.keep_islands, keep_grids)
        timers['post'] += _now() - tick
        tick = _now()
    timers['sam'] += _now() - tick
    return boxes, scores, edge, grids


class FitState:
    """Per-box results of one image's fit, filled in by run_plans."""

    def __init__(self, n):
        self.refits = np.full((n, 4), np.nan)
        self.scores = np.zeros(n)
        self.how = np.full(n, '', dtype=object)
        self.clipped = np.zeros(n, dtype=bool)
        # (cells, c0, r0, sx, sy, ox, oy) per box, when polygons are wanted
        self.grids = [None] * n


def run_plans(predictor, source, plans, boxes, state, settings, timers, keep_grids=False):
    """Encode each planned window and decode its boxes into ``state``.

    SAM reads a box prompt as "the object filling this box", so a loose box
    comes back with some of its surroundings. Each refit is therefore given back
    as the next prompt, up to ``settings.iterations`` times, against the same
    encoded features (decoder only, so nearly free); a box stops once it moves
    less than a pixel, and keeps its last refit if a later prompt finds nothing.

    A refit that reaches a crop border which is not also the image's border has
    probably been cut off by the crop; it is flagged in ``state.clipped``.
    """
    windows = [window for window, _, _ in plans]
    tick = _now()
    for (window, ids, kind), pixels in zip(plans, source.windows(windows)):
        timers['read'] += _now() - tick

        tick = _now()
        x0, y0, x1, y1 = window
        offset = np.array([x0, y0, x0, y0], dtype=np.float32)
        crop_hw = pixels.shape[:2]
        encode(predictor, pixels)
        timers['sam'] += _now() - tick

        prompts = boxes[ids] - offset
        found = np.full((len(ids), 4), np.nan)
        score = np.zeros(len(ids))
        edge = np.zeros((len(ids), 4), dtype=bool)
        grids = [None] * len(ids)
        active = np.arange(len(ids))
        for _ in range(max(1, settings.iterations)):
            step, step_score, step_edge, step_grids = decode_boxes(
                predictor, prompts[active], crop_hw, settings, timers, keep_grids)
            ok = ~np.isnan(step).any(axis=1)
            done = active[ok]
            moved = np.abs(step[ok] - prompts[done]).max(axis=1) if ok.any() else np.zeros(0)
            found[done], score[done], edge[done] = step[ok], step_score[ok], step_edge[ok]
            for local, index in zip(np.flatnonzero(ok), done):
                grids[index] = step_grids[local]
            prompts[done] = step[ok].astype(np.float32)
            active = done[moved >= 1.0]
            if not active.size:
                break

        at_border = np.array([x0 <= 0, y0 <= 0, x1 >= source.width, y1 >= source.height])
        state.refits[ids] = found + offset
        state.scores[ids] = score
        state.how[ids] = kind
        state.clipped[ids] = (edge & ~at_border).any(axis=1)
        for local, index in enumerate(ids):
            state.grids[index] = None if grids[local] is None else (*grids[local], x0, y0)
        tick = _now()


def refine_image(predictor, source, boxes, imgsz, settings, timers, keep_grids=False):
    """A FitState for one image's boxes.

    Boxes cut off by their crop get one more try, alone in crops with three
    times the context; one still cut off then stays flagged.
    """
    state = FitState(len(boxes))

    plans = plan_encodes(boxes, source, imgsz, settings, settings.context)
    run_plans(predictor, source, plans, boxes, state, settings, timers, keep_grids)

    retry = np.flatnonzero(state.clipped)
    if retry.size:
        plans = [(window, ids, 'crop-retry') for window, ids in
                 pack_crops(boxes[retry], retry, source.width, source.height, imgsz,
                            settings.min_object_px, 3 * settings.context, settings.min_crop)]
        run_plans(predictor, source, plans, boxes, state, settings, timers, keep_grids)
    return state


# ----------------------------------------------------------------------------------------------------------------------
# Polygons
# ----------------------------------------------------------------------------------------------------------------------


def grid_polygon(entry, epsilon, max_side):
    """``(exterior, holes)`` in image pixels from a kept grid (see mask_boxes), or None.

    Upsamples only the mask's own cells, bilinearly and with the same cell to
    pixel mapping as ultralytics' scale_masks (align_corners=False), at one
    sample per image pixel up to ``max_side`` samples a side. The largest
    outer contour is kept with the holes inside it.
    """
    cells, c0, r0, sx, sy, ox, oy = entry
    rows, cols = cells.shape
    left, top = c0 * sx, r0 * sy
    width, height = cols * sx, rows * sy
    scale = min(1.0, max_side / max(width, height, 1e-6))
    out_w, out_h = max(1, int(np.ceil(width * scale))), max(1, int(np.ceil(height * scale)))

    # Sample centres in crop pixels, then in the ROI's cell coordinates, where
    # a cell's logit sits at its centre (k + 0.5 cell edges, i.e. index k)
    xs = left + (np.arange(out_w) + 0.5) / scale
    ys = top + (np.arange(out_h) + 0.5) / scale
    u = (xs / sx - 0.5 - c0).astype(np.float32)
    v = (ys / sy - 0.5 - r0).astype(np.float32)
    map_x = np.ascontiguousarray(np.broadcast_to(u[None, :], (out_h, out_w)))
    map_y = np.ascontiguousarray(np.broadcast_to(v[:, None], (out_h, out_w)))
    upsampled = cv2.remap(cells, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = (upsampled > 0).astype(np.uint8)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS)
    if not contours or hierarchy is None:
        return None
    outer = [i for i in range(len(contours)) if hierarchy[0][i][3] == -1]
    if not outer:
        return None
    best = max(outer, key=lambda i: cv2.contourArea(contours[i]))

    def to_image(contour):
        ring = cv2.approxPolyDP(contour, epsilon, closed=True)
        if len(ring) < 3:
            return None
        points = ring.reshape(-1, 2).astype(np.float64)
        points = (points + 0.5) / scale
        points[:, 0] += left + ox
        points[:, 1] += top + oy
        return [(float(x), float(y)) for x, y in points]

    exterior = to_image(contours[best])
    if exterior is None:
        return None
    holes = []
    for i in range(len(contours)):
        if hierarchy[0][i][3] == best:
            hole = to_image(contours[i])
            if hole is not None:
                holes.append(hole)
    return exterior, holes


# ----------------------------------------------------------------------------------------------------------------------
# Decisions
# ----------------------------------------------------------------------------------------------------------------------


def iou(a, b):
    """IoU of matching rows of two [n, 4] xyxy arrays."""
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def growth(refits, boxes):
    """Percent of each refit's area that lies outside its original box."""
    iw = np.clip(np.minimum(refits[:, 2], boxes[:, 2]) - np.maximum(refits[:, 0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(refits[:, 3], boxes[:, 3]) - np.maximum(refits[:, 1], boxes[:, 1]), 0, None)
    area = (refits[:, 2] - refits[:, 0]) * (refits[:, 3] - refits[:, 1])
    return 100.0 * (1.0 - np.where(area > 0, iw * ih / np.maximum(area, 1e-9), 1.0))


def decide(change, grown, score, failure, settings):
    """The action for one refit.

    Growth, not change, flags suspicious refits: a loose box refit correctly
    changes a lot, but a refit that spills outside the original box is often
    a merge with a neighbour.
    """
    if failure:
        return failure
    if score < settings.min_score:
        return 'failed: low score'
    if change <= settings.min_change:
        return UNCHANGED
    if grown > settings.max_growth:
        return REVIEW if change <= settings.ignore_threshold else IGNORED
    if change <= settings.review_threshold:
        return UPDATED
    if change <= settings.ignore_threshold:
        return REVIEW
    return IGNORED


# ----------------------------------------------------------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class BoxFit:
    """What fit_boxes found for one input box."""

    action: str             # UPDATED, REVIEW, UNCHANGED, IGNORED or 'failed: ...'
    box: tuple = None       # (x0, y0, x1, y1) refit, image pixels
    score: float = 0.0      # SAM's predicted IoU
    change: float = 0.0     # percent, 1 - IoU(old, new)
    growth: float = 0.0     # percent of the refit outside the original
    polygon: tuple = None   # (exterior, holes) in image pixels, when polygons were asked for


def normalize_boxes(boxes):
    """[n, 4] float xyxy with x0 <= x1 and y0 <= y1."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.concatenate([np.minimum(boxes[:, :2], boxes[:, 2:]),
                           np.maximum(boxes[:, :2], boxes[:, 2:])], axis=1)


def fit_boxes(predictor, source, boxes, imgsz, settings, polygons=False, timers=None):
    """Refit ``boxes`` ([n, 4] xyxy, image pixels) on ``source`` with SAM; one BoxFit each.

    ``predictor`` is an ultralytics SAM / SAM 2 / SAM 3 interactive predictor
    with its model set up; ``imgsz`` the size it encodes at. Its features are
    overwritten. With ``polygons``, each fit also carries the traced mask, and
    a fit whose mask cannot be traced fails.
    """
    timers = Counter() if timers is None else timers
    old = normalize_boxes(boxes)
    clipped_boxes = old.copy()
    clipped_boxes[:, 0::2] = clipped_boxes[:, 0::2].clip(0, source.width)
    clipped_boxes[:, 1::2] = clipped_boxes[:, 1::2].clip(0, source.height)
    valid = ((clipped_boxes[:, 2] - clipped_boxes[:, 0]) >= 1) & \
            ((clipped_boxes[:, 3] - clipped_boxes[:, 1]) >= 1)

    n = len(old)
    state = FitState(n)
    if valid.any():
        sub = np.flatnonzero(valid)
        found = refine_image(predictor, source, clipped_boxes[sub], imgsz, settings, timers, polygons)
        state.refits[sub], state.scores[sub] = found.refits, found.scores
        state.how[sub], state.clipped[sub] = found.how, found.clipped
        for local, index in enumerate(sub):
            state.grids[index] = found.grids[local]

    refits = np.nan_to_num(state.refits)
    overlap = iou(old, refits)
    grown = growth(refits, old)

    fits = []
    for i in range(n):
        failure = None
        if not valid[i]:
            failure = 'failed: empty or off-image box'
        elif np.isnan(state.refits[i]).any():
            failure = 'failed: no mask'
        elif state.clipped[i]:
            failure = 'failed: cut off by crop'

        polygon = None
        if polygons and failure is None:
            tick = _now()
            polygon = grid_polygon(state.grids[i], settings.polygon_epsilon, settings.max_polygon_side) \
                if state.grids[i] is not None else None
            timers['post'] += _now() - tick
            if polygon is None:
                failure = 'failed: no mask'

        change = 100.0 * (1.0 - overlap[i])
        action = decide(change, grown[i], state.scores[i], failure, settings)
        if failure:
            fits.append(BoxFit(action))
            continue
        fits.append(BoxFit(action, tuple(float(v) for v in state.refits[i]), float(state.scores[i]),
                           float(change), float(grown[i]), polygon))
    return fits


def pending_pair_ids(items):
    """Ids of both annotations of every refit pair from an earlier run still present.

    ``items`` is ``[(id, data dict)]`` for one image. A review annotation is
    linked to its original by ``data['sam_refine']['original_id']``; fitting
    either again would add a third box for the same object, so both are
    skipped until the pair is settled by deleting one of them.
    """
    items = list(items)
    present = {ann_id for ann_id, _data in items}
    ids = set()
    for ann_id, data in items:
        link = (data or {}).get('sam_refine')
        if isinstance(link, dict) and link.get('original_id') in present:
            ids.update((ann_id, link['original_id']))
    return ids
