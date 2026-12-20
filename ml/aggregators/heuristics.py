"""Further heuristic slide aggregators (thesis Appendix B.2).

Each aggregator is an `rationai.mlkit` `Aggregator`: `update` takes a batch of
tile scores (and their `x`, `y` for the spatial one), `compute` gives the slide
score and the slide target (max of the tile targets), as `MaxAggregator`,
`MeanPoolMaxAggregator` and `TopKAggregator` do. The same classes therefore
serve the test-time callback (batch by batch) and the postprocessing of logged
tile prediction tables (one update with all tiles of a slide).

With p_1, ..., p_n the tile scores of a slide and p_(1) >= ... >= p_(n) sorted:

- `MeanAggregator`: (1/n) sum p_i.
- `TopFractionMeanAggregator`: the mean of the ceil(q n) highest scores.
- `QuantileAggregator`: the q-quantile of the scores.
- `LogSumExpAggregator`: (1/r) log((1/n) sum exp(r p_i)), a smooth maximum.
- `PowerMeanAggregator`: ((1/n) sum p_i^a)^(1/a), a smooth maximum.
- `NoisyOrAggregator`: sum -log(1 - p_i), a monotone transform of the
  probability that at least one tile is positive (unbounded above).
- `LargestRegionAggregator`: the number of cells of the largest 8-connected
  region of heatmap cells scoring at least `cell_threshold`.
"""

import math
from abc import abstractmethod
from typing import Any

import numpy as np
import torch
from rationai.mlkit.metrics.aggregators import Aggregator, HeatmapAggregator
from scipy import ndimage
from torch import Tensor


class TileScoresAggregator(Aggregator):
    """Collects all tile scores of a slide; subclasses map them to one score."""

    preds: list[Tensor]
    targets: list[Tensor]

    def __init__(self) -> None:
        super().__init__()
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, targets: Tensor, **kwargs: Any) -> None:
        self.preds.append(preds.flatten())
        self.targets.append(targets.flatten())

    @abstractmethod
    def _aggregate(self, p: Tensor) -> Tensor: ...

    def compute(self) -> tuple[Tensor, Tensor]:
        p = torch.cat(self.preds).double()
        return self._aggregate(p).float(), torch.cat(self.targets).max()


class MeanAggregator(TileScoresAggregator):
    """Mean of the tile scores (correct for batched updates, unlike mlkit's)."""

    def _aggregate(self, p: Tensor) -> Tensor:
        return p.mean()


class TopFractionMeanAggregator(TileScoresAggregator):
    """Mean of the ceil(q n) highest tile scores.

    Arguments:
        q (float): Fraction of the tiles, in (0, 1].
    """

    def __init__(self, q: float) -> None:
        super().__init__()
        self.q = q

    def _aggregate(self, p: Tensor) -> Tensor:
        k = max(1, math.ceil(self.q * p.numel()))
        return torch.topk(p, k).values.mean()


class QuantileAggregator(TileScoresAggregator):
    """The q-quantile of the tile scores (linear interpolation).

    Arguments:
        q (float): Quantile, in [0, 1].
    """

    def __init__(self, q: float) -> None:
        super().__init__()
        self.q = q

    def _aggregate(self, p: Tensor) -> Tensor:
        return torch.quantile(p, self.q)


class LogSumExpAggregator(TileScoresAggregator):
    """(1/r) log((1/n) sum exp(r p_i)), approaching max pooling for large r.

    Arguments:
        r (float): Sharpness, > 0.
    """

    def __init__(self, r: float) -> None:
        super().__init__()
        self.r = r

    def _aggregate(self, p: Tensor) -> Tensor:
        return (torch.logsumexp(self.r * p, dim=0) - math.log(p.numel())) / self.r


class PowerMeanAggregator(TileScoresAggregator):
    """((1/n) sum p_i^a)^(1/a), approaching max pooling for large a.

    Arguments:
        a (float): Exponent, > 0.
    """

    def __init__(self, a: float) -> None:
        super().__init__()
        self.a = a

    def _aggregate(self, p: Tensor) -> Tensor:
        return p.clamp(min=0).pow(self.a).mean().pow(1 / self.a)


class NoisyOrAggregator(TileScoresAggregator):
    """sum -log(1 - p_i): -log of the probability that no tile is positive.

    Arguments:
        eps (float): Scores are clamped to 1 - eps, so a score of 1 stays finite.
    """

    def __init__(self, eps: float = 1e-7) -> None:
        super().__init__()
        self.eps = eps

    def _aggregate(self, p: Tensor) -> Tensor:
        return -torch.log1p(-p.clamp(0, 1 - self.eps)).sum()


class LargestRegionAggregator(HeatmapAggregator):
    """Cells of the largest 8-connected heatmap region scoring at least `cell_threshold`.

    The heatmap is the one of `MeanPoolMaxAggregator` and `TopKAggregator`
    (cells of `stride_tile` px, each the mean of the tiles covering it).

    Arguments:
        extent_tile (int): Size of the tile.
        stride_tile (int): Tile stride.
        cell_threshold (float): A cell is positive at this score or above,
            normally the model's tile threshold.
    """

    def __init__(self, extent_tile: int, stride_tile: int, cell_threshold: float):
        super().__init__(extent_tile, stride_tile)
        self.cell_threshold = cell_threshold

    def compute(self) -> tuple[Tensor, Tensor]:
        positive = (self._get_heatmap() >= self.cell_threshold).cpu().numpy()
        labels, n = ndimage.label(positive, structure=np.ones((3, 3), dtype=int))
        largest = np.bincount(labels.ravel())[1:].max() if n else 0
        return torch.tensor(float(largest)), torch.cat(self.targets).max()
