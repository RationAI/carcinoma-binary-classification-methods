import math
from pathlib import Path

from rationai.masks.mask_builders import ScalarMaskBuilder
from torch import Tensor

from ml.callbacks.heatmap_callback import HeatmapCallback
from ml.typing import TilingSlideMetadata


class CenterScalarMaskBuilder(ScalarMaskBuilder):
    """Scalar mask builder where each tile paints only its central square.

    The square has the size of the stride (e.g. the inner 112x112 of a 224x224 tile
    with stride 112), so the predictions never overlap.
    """

    def __init__(
        self,
        save_dir: Path | str,
        filename: str,
        extent_x: int,
        extent_y: int,
        mpp_x: float,
        mpp_y: float,
        extent_tile: int,
        stride: int,
        device: str = "cpu",
    ) -> None:
        self.offset = (extent_tile - stride) // 2
        super().__init__(
            save_dir,
            filename,
            extent_x,
            extent_y,
            mpp_x,
            mpp_y,
            extent_tile=stride,
            # The assembler snaps coordinates to a grid of gcd(extent_tile, stride), so
            # the grid must be fine enough to keep the offset (56 px for 224/112)
            stride=math.gcd(stride, self.offset),
            device=device,
        )

    def update(self, data: Tensor, xs: Tensor, ys: Tensor) -> None:
        super().update(data, xs + self.offset, ys + self.offset)

    def save(self) -> Path:
        # Fails on duplicated tiles or tiles that are not aligned to the stride grid
        if (self.assembler._count > 1).any():
            raise ValueError(f"Overlapping tile centers in {self.filename.name}")
        return super().save()


class CenterHeatmapCallback(HeatmapCallback):
    """Heatmap callback where each tile predicts only its central square.

    Unlike in `HeatmapCallback`, there are no overlaps, hence no averaging.
    """

    artifact_path = "heatmaps_center"

    def _create_mask_builder(
        self, slide: TilingSlideMetadata, save_dir: Path
    ) -> ScalarMaskBuilder:
        return CenterScalarMaskBuilder(
            save_dir=save_dir,
            filename=Path(slide["path"]).stem,
            extent_x=slide["extent_x"],
            extent_y=slide["extent_y"],
            mpp_x=slide["mpp_x"],
            mpp_y=slide["mpp_y"],
            extent_tile=slide["tile_extent_x"],
            stride=slide["stride_x"],
        )
