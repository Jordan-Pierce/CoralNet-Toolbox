"""Averaging the weights of the last rounds of one model.

Rounds that each continue the one before end up close together, on different
sides of the same good solution, and the mean of their weights is steadier than
any one of them. Measured on an RT-DETR-L over ten rounds of Tator dives: round 7
on its own found 81% of the organisms on held-out frames (with 90% of its
predictions right), its mean with the two rounds before it 86%. In two earlier
rounds the mean came out about level, so it is a likely gain, not a certain one.

It only works along one chain. Two models trained apart from the same start can
be far enough apart that their mean is worse than both, which is why the caller
passes rounds that warm started from each other, and why the mean is scored
before it is used.

Free of Qt, so the training worker and the Active Learning dialog can share it.
"""

import json
import os

import torch


# ----------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------


# What the worker leaves in a run folder: the averaged weights beside best.pt and
# last.pt, and how they scored beside results.csv.
AVERAGE_WEIGHTS = 'average.pt'
AVERAGE_SCORES = 'average.json'


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def average_weights(paths, out):
    """Write the mean of several checkpoints of one model to `out`.

    Args:
        paths (list): Checkpoints, oldest first. The last one supplies everything
            that is not a weight: class names, training arguments, yaml.
        out (str): Where the averaged checkpoint goes.

    Raises:
        ValueError: If the checkpoints are not the same model with the same classes.
    """
    checkpoints = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
    models = []
    for checkpoint in checkpoints:
        ema = checkpoint.get('ema')
        models.append((ema if ema is not None else checkpoint['model']).float())

    newest = models[-1]
    states = [model.state_dict() for model in models]
    shapes = {name: tuple(value.shape) for name, value in states[-1].items()}
    for path, model, state in zip(paths, models, states):
        if {name: tuple(value.shape) for name, value in state.items()} != shapes:
            raise ValueError(f"{path} is a different model from {paths[-1]}")
        if getattr(model, 'names', None) != getattr(newest, 'names', None):
            raise ValueError(f"{path} has other classes than {paths[-1]}")

    # Whole numbers, such as a count of batches seen, are the newest round's.
    newest.load_state_dict({
        name: (sum(state[name].double() for state in states) / len(states)).to(value.dtype)
        if value.is_floating_point() else value
        for name, value in states[-1].items()})

    checkpoint = dict(checkpoints[-1])
    checkpoint.update(model=newest.half(), ema=None, optimizer=None)
    torch.save(checkpoint, out)


def round_scores(results):
    """A validation's results_dict under the names the Rounds table uses.

    Fitness is every mAP50-95 added up, box and mask, which is how the table
    works it out from a round's results.csv.
    """
    suffix = '(M)' if any('(M)' in name for name in results) else '(B)'
    fitness = [value for name, value in results.items() if 'mAP50-95' in name]
    scores = {key: results.get(f'metrics/{name}{suffix}')
              for key, name in (('precision', 'precision'), ('recall', 'recall'),
                                ('map50', 'mAP50'), ('map5095', 'mAP50-95'))}
    scores['fitness'] = sum(fitness) if fitness else None
    return {key: None if value is None else float(value) for key, value in scores.items()}


def write_scores(run_dir, scores):
    """Leave the averaged model's scores in its run folder."""
    with open(os.path.join(run_dir, AVERAGE_SCORES), 'w') as handle:
        json.dump(scores, handle, indent=2)


def read_average(run_dir):
    """(averaged weights, their scores) of a run, or (None, None) when it made none."""
    weights = os.path.join(run_dir, 'weights', AVERAGE_WEIGHTS)
    try:
        with open(os.path.join(run_dir, AVERAGE_SCORES)) as handle:
            scores = json.load(handle)
    except (OSError, ValueError):
        return None, None
    return (weights, scores) if os.path.isfile(weights) else (None, None)
