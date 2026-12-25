# coralnet_toolbox/Explorer/core/verified_similarity.py
"""
Ranks predictions by how much they look like the verified annotations of their label.

A detector's own confidence says little about its unsure predictions. What the verified
annotations look like does, but only next to what the background looks like: a sea whip
over sand shares most of its features with sand. So each image that gets features also
gets a few from random places nobody annotated (`background_boxes`), and a prediction is
scored by a linear model that tells its label from those and from the other labels.

Measured 2026-12-24 on organisms in Tator video, 30 frames from held-out dives, 104 right
and 22 wrong predictions of 0.25 to 0.6 confidence. The number is how often a right one
ranks above a wrong one (0.5 is chance). DINOv2 Small, image tokens at 1024, no upsampling:

    the detector's confidence                    0.49
    nearest verified annotations, on their own   0.36
    the same, minus the nearest background       0.73
    this                                         0.81, and 0.80 with 50 verified
    this, on features upsampled 4x               0.78, and over three times as slow

It ranks, and no more than that. Of the better half 94% were right, leaving out those that
could not be judged by eye, and 66% counting those as wrong. One label only: how it does
with many has not been measured. Features from crops did worse (0.60), so the sort is
offered for image tokens.
"""

import numpy as np

# Random places per image. The measurement had about as many as there were annotations.
BACKGROUND_PER_IMAGE = 8
# A label with fewer verified annotations than this is not ranked.
MIN_VERIFIED = 10
# Pull of the linear model toward zero, relative to the spread of the features. 0.1 to 10
# ranked alike with 1,391 verified annotations; with 50, 10 was best (0.80 against 0.71).
RIDGE = 10.0


def background_ids(image_path):
    """The ids an image's background features are cached under."""
    return [f"background:{image_path}:{k}" for k in range(BACKGROUND_PER_IMAGE)]


def background_boxes(image_hw, boxes, count=BACKGROUND_PER_IMAGE, tries=400, seed=0):
    """Up to `count` random x1, y1, x2, y2 boxes that keep away from every box of `boxes`.

    `boxes` is every annotation on the image, predictions included, and each new box takes
    the size of one of them. A crowded image gives fewer, or none.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not len(boxes):
        return boxes
    rng = np.random.default_rng(seed)
    limit = np.array([image_hw[1], image_hw[0]], dtype=np.float64)
    sizes = np.clip(boxes[:, 2:] - boxes[:, :2], 1, limit * 0.6)[rng.integers(len(boxes), size=tries)]
    corners = rng.uniform(size=(tries, 2)) * (limit - sizes)
    found = np.hstack([corners, corners + sizes])

    overlap = (np.minimum(found[:, None, 2:], boxes[None, :, 2:])
               - np.maximum(found[:, None, :2], boxes[None, :, :2])).clip(0).prod(-1)
    area = sizes.prod(1)[:, None]
    known = (boxes[:, 2:] - boxes[:, :2]).clip(1e-6).prod(1)[None]
    # At most a sliver of either one inside the other
    clear = ((overlap <= 0.15 * area) & (overlap <= 0.30 * known)
             & (overlap <= 0.05 * (area + known - overlap)))
    return found[clear.all(1)][:count]


def rank_by_verified(verified, labels, predictions, predicted, background):
    """How much each prediction looks like the verified annotations of its label.

    Args:
        verified: (N, D) features of the verified annotations.
        labels: their N label codes.
        predictions: (M, D) features of the predictions.
        predicted: their M label codes, None for a prediction without a label of its own,
            which is scored as the label it looks most like.
        background: (B, D) features of places nobody annotated.

    Returns (M,) scores from 0 to 1, NaN where the label has too few verified annotations.
    All NaN when there is nothing to tell a label from.
    """
    scores = np.full(len(predictions), np.nan)
    labels = np.asarray(labels, dtype=object)
    codes = [code for code in sorted(set(labels.tolist())) if (labels == code).sum() >= MIN_VERIFIED]
    if not codes or not len(predictions) or len(codes) + bool(len(background)) < 2:
        return scores

    def unit(rows):
        rows = np.asarray(rows, dtype=np.float64)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True).clip(1e-12)

    groups = [unit(np.asarray(verified)[labels == code]) for code in codes]
    if len(background):
        groups.append(unit(background))

    # Least squares onto "is it this label", every group counting the same whatever its
    # size. One solve serves every label.
    x = np.vstack(groups)
    group = np.repeat(np.arange(len(groups)), [len(rows) for rows in groups])
    weight = 1.0 / (len(groups) * np.bincount(group)[group])
    y = np.eye(len(groups))[group][:, :len(codes)]
    x_mean, y_mean = weight @ x, weight @ y
    x -= x_mean
    spread = x.T @ (x * weight[:, None])
    spread[np.diag_indices_from(spread)] += RIDGE * np.trace(spread) / len(spread) + 1e-12
    model = np.linalg.solve(spread, x.T @ (weight[:, None] * (y - y_mean)))

    fit = ((unit(predictions) - x_mean) @ model + y_mean).clip(0, 1)
    column = {code: k for k, code in enumerate(codes)}
    for row, code in enumerate(predicted):
        if code is None:
            scores[row] = fit[row].max()
        elif code in column:
            scores[row] = fit[row, column[code]]
    return scores
