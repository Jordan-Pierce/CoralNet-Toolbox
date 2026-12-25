"""Looks through many images with a round's model, to find the ones worth reviewing.

A round used to choose its images before predicting on them, which came down to
chance unless the project had been baked for features. Here the model sees the
images first and the choice follows from what it found. They can come from a
folder outside the project: only the chosen ones are imported.

The scan has a thread of its own and only reads. The dialog turns what it saw
into scores and hands them to pick_images().
"""

import os
import random
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from PyQt5.QtCore import QThread, pyqtSignal

from coralnet_toolbox.Features.Extractor import ColorExtractor
from coralnet_toolbox.IO.QtImportImages import SUPPORTED_IMAGE_EXTENSIONS
from coralnet_toolbox.utilities import find_copies


PICK_CONFIDENT = "Most Confident"
PICK_UNCERTAIN = "Least Certain"
PICK_RANDOM = "Random"

# The share of a budget drawn by chance from everything the scan looked at. The
# rest goes where the model found something, so without these nobody would ever
# be shown an object the model cannot see yet.
CHANCE_SHARE = 0.1

# How many images one scan looks at: this many, or this many per image wanted,
# whichever is more. They are a random part of a larger folder, so a round stays
# short and the next one sees others.
SCAN_IMAGES = 2000
SCAN_PER_PICK = 50

# The colour distance under which an image counts for less because it looks like
# one already picked. Measured on dive video: frames two seconds apart sit at
# 0.003, frames of different dives at 0.06.
NEAR_COPY = 0.05
SAME_PICTURE = 1e-5

# Images predicted on together, and the threads reading the next ones meanwhile
SCAN_BATCH = 16
READERS = 4


# ----------------------------------------------------------------------------------------------------------------------
# Picking
# ----------------------------------------------------------------------------------------------------------------------


def colour_summary(image):
    """A small vector describing a BGR image's colours, for telling near-copies apart."""
    if (image[..., 0] == image[..., 1]).all() and (image[..., 1] == image[..., 2]).all():
        # Grey has no hue or saturation, so every grey image would look like a
        # copy of the others. Its brightness is shown as hue instead.
        image = cv2.applyColorMap(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_HSV)
    return ColorExtractor().extract_pooled(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def image_scores(finds, pick):
    """How much each image is worth bringing in, 0 for one with nothing new on it.

    :param finds: Per image, the confidences of the new boxes found on it.
    :param pick: PICK_CONFIDENT or PICK_UNCERTAIN.
    """
    finds = [np.asarray(confidences, dtype=np.float64) for confidences in finds]
    if pick == PICK_CONFIDENT:
        # Squared, so a crowd of weak guesses does not outrank a few sure finds
        return np.array([(confidences ** 2).sum() for confidences in finds])

    # Doubt beyond the usual, rather than doubt added up: a crowded image has
    # plenty of both kinds of box, so a plain sum picks the same images as above
    doubts = [1.0 - np.abs(2.0 * confidences - 1.0) for confidences in finds]
    usual = np.concatenate(doubts).mean() if any(len(doubt) for doubt in doubts) else 0.0
    scores = np.array([(doubt - usual).sum() for doubt in doubts])

    # An image surer than usual still beats an empty one, but only comes after
    # everything in doubt
    last_resort = 1e-3 / (1.0 - np.minimum(scores, 0.0))
    found = np.array([len(doubt) > 0 for doubt in doubts], dtype=bool)
    return np.where(scores > 0, scores, np.where(found, last_resort, 0.0))


def pick_images(scores, colours, count):
    """Indices of up to `count` images, the one most worth bringing in first.

    Goes by score, except that an image counts for less the more it looks like
    one already picked, and for nothing when it is the same picture. An image
    that scores 0 is never picked.
    """
    if len(scores) == 0:
        return []

    scores = np.array(scores, dtype=np.float64)
    colours = np.asarray(colours, dtype=np.float32)
    colours = colours / np.maximum(np.linalg.norm(colours, axis=1, keepdims=True), 1e-12)
    novelty = np.ones(len(scores))

    picks = []
    while len(picks) < count:
        worth = scores * novelty
        best = int(worth.argmax())
        if worth[best] <= 0:
            break
        picks.append(best)
        scores[best] = 0.0

        distance = 1.0 - colours @ colours[best]
        distance[distance < SAME_PICTURE] = 0.0
        novelty = np.minimum(novelty, distance / NEAR_COPY)

    return picks


def review_sample(confidences, images, count):
    """Indices of up to `count` predictions to check by eye, a fair mix of what is waiting.

    Takes turns between bands of confidence a tenth wide, so how often the model is
    right can be read off at every confidence rather than only where most of its
    predictions sit. Within a band it is chance, from the image that has given the
    fewest so far, so that as many images as possible get something confirmed.

    :param confidences: Per prediction, how sure the model is, 0 to 1.
    :param images: Per prediction, the image it is on.
    """
    bands = {}
    for index in random.sample(range(len(confidences)), len(confidences)):
        bands.setdefault(min(int(confidences[index] * 10), 9), []).append(index)

    picks, given = [], Counter()
    while len(picks) < count and any(bands.values()):
        for band in sorted(bands):
            if not bands[band] or len(picks) == count:
                continue
            index = min(bands[band], key=lambda i: given[images[i]])
            bands[band].remove(index)
            given[images[index]] += 1
            picks.append(index)

    return picks


def right_cutoff(confidences, right, waiting, share, least):
    """The lowest confidence above which the model is right often enough, from a checked sample.

    Read in the bands review_sample picks from. The sample has as many from a band where
    few predictions wait as from one where most do, so each band counts for what is
    waiting in it rather than for its answers.

    :param confidences: Per answer, how sure the model is, 0 to 1.
    :param right: Per answer, whether the prediction was right.
    :param waiting: Confidence of every prediction the cutoff will be used on.
    :param share: How many of the ones above the cutoff have to be right, 0 to 1.
    :param least: Answers needed above a cutoff before it is believed.
    :return: (cutoff, share right above it), or None when no confidence will do.
    """
    def band(confidence):
        return min(int(confidence * 10), 9)

    answers = {}
    for confidence, was_right in zip(confidences, right):
        answers.setdefault(band(confidence), []).append(was_right)
    counts = Counter(band(confidence) for confidence in waiting)

    best, answered, total, total_right = None, 0, 0, 0.0
    for lowest in sorted(answers, reverse=True):
        answered += len(answers[lowest])
        total += counts[lowest]
        total_right += counts[lowest] * sum(answers[lowest]) / len(answers[lowest])
        if answered >= least and total and total_right / total >= share - 1e-9:
            best = (lowest / 10, total_right / total)
    return best


# ----------------------------------------------------------------------------------------------------------------------
# Looking
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class Look:
    """What the scan saw on one image. Boxes are xyxy, in the image's own pixels."""
    size: tuple
    colours: np.ndarray
    boxes: np.ndarray
    confidences: np.ndarray
    classes: np.ndarray


class ImageScan(QThread):
    """Runs a model over images on a thread of its own and keeps what it saw.

    Nothing is added to the project from here, so a scan stopped part way is
    simply a shorter one: whatever is in `seen` can be picked from.
    """

    # Images looked at so far, and how many it will look at
    progress = pyqtSignal(int, int)

    def __init__(self, paths=(), folder=None, project_paths=(), model=None, settings=None,
                 limit=SCAN_IMAGES, batch=SCAN_BATCH, parent=None):
        """
        :param paths: The images to look at, when no folder is given.
        :param folder: Look at the images in here instead, subfolders included.
        :param project_paths: The project's images, which a folder scan leaves out.
        :param model: The loaded model, or None to only find images that open.
        :param settings: What to call model.predict with, imgsz included.
        :param limit: Stop after this many images.
        """
        super().__init__(parent)
        self.paths = list(paths)
        self.folder = folder
        self.project_paths = list(project_paths)
        self.model = model
        self.settings = dict(settings or {})
        self.limit = limit
        self.batch = max(1, batch)

        self.seen = {}  # image path -> Look, in the order they were looked at
        self.available = 0
        self.already = 0
        self.unreadable = 0
        self.error = ""
        self.stopping = False

    def request_stop(self):
        """Ask the scan to end after the images it is on."""
        self.stopping = True

    def abandon(self):
        """End the scan and wait for it, for when the application is closing."""
        self.request_stop()
        self.wait()

    def run(self):
        """Look at the images, in a random order."""
        try:
            paths = self.find_images() if self.folder else self.paths
            self.available = len(paths)
            random.shuffle(paths)
            self.look_at(paths)
        except Exception as e:
            traceback.print_exc()
            self.error = str(e) or type(e).__name__

    def find_images(self):
        """The folder's images, without the ones the project already has."""
        found = []
        for root, folders, names in os.walk(self.folder):
            if self.stopping:
                break
            # Hidden ones hold caches, or are the '._' files macOS leaves behind
            folders[:] = [name for name in folders if not name.startswith('.')]
            found.extend(os.path.join(root, name).replace('\\', '/') for name in names
                         if not name.startswith('.')
                         and os.path.splitext(name)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS)

        copies = find_copies(found, self.project_paths)
        self.already = len(copies)
        return [path for path in found if path not in copies]

    def look_at(self, paths):
        """Fill `seen` from `paths`, up to the limit."""
        total = min(self.limit, len(paths))
        chunks = [paths[start:start + self.batch] for start in range(0, len(paths), self.batch)]

        with ThreadPoolExecutor(READERS) as pool:
            coming = pool.map(self.read, chunks[0]) if chunks else ()
            for index, chunk in enumerate(chunks):
                # The next images are read while the model is busy with these
                images = coming
                coming = pool.map(self.read, chunks[index + 1]) if index + 1 < len(chunks) else ()

                opened = []
                for path, image in zip(chunk, images):
                    if image is None:
                        self.unreadable += 1
                    else:
                        opened.append((path, *image))
                opened = opened[:self.limit - len(self.seen)]

                if self.stopping:
                    break
                self.predict(opened)
                self.progress.emit(len(self.seen), total)
                if len(self.seen) >= self.limit:
                    break

    def read(self, path):
        """(image, size, colours) with the image as small as the model wants it, or None.

        Shrunk here rather than by the model, so that a batch of large images is
        never held in full. The same resize the model would do.
        """
        try:
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            height, width = image.shape[:2]
            scale = self.settings.get('imgsz', 640) / max(height, width)
            if scale < 1:
                image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_LINEAR)
            return image, (width, height), colour_summary(image)
        except Exception as e:
            print(f"Warning: could not read {path}: {e}")
            return None

    def predict(self, opened):
        """Add a batch of (path, image, size, colours) to `seen`, with its predictions.

        Images of one shape go through together. Mixed shapes would be padded to
        a square, which is not how a picked image is predicted on afterwards.
        """
        by_shape = {}
        for entry in opened:
            by_shape.setdefault(entry[1].shape, []).append(entry)

        for shape, entries in by_shape.items():
            results = [None] * len(entries)
            if self.model is not None:
                results = self.model.predict([entry[1] for entry in entries], verbose=False, **self.settings)

            for (path, _image, size, colours), result in zip(entries, results):
                boxes = np.zeros((0, 4), np.float32)
                confidences = classes = np.zeros(0, np.float32)
                if result is not None and result.boxes is not None:
                    stretch = np.array([size[0] / shape[1], size[1] / shape[0]] * 2, np.float32)
                    boxes = result.boxes.xyxy.cpu().numpy() * stretch
                    confidences = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy()
                self.seen[path] = Look(size, colours, boxes, confidences, classes.astype(int))
