"""Exports a carcinoma tile classifier to ONNX for the RationAI model service.

Only the linear head is exported: the model service runs Virchow2 itself, and the
head takes its output, `float32 (N, 2, 1280)` (class token and mean patch token),
which is the 2560-dim embedding the head was trained on. The graph returns the
carcinoma probability `(N, 1)`; the decision threshold (`tile_threshold`) is
applied on the heatmap, not in the graph.
"""

import hashlib
import tempfile
from pathlib import Path

import hydra
import mlflow
import numpy as np
import onnxruntime as ort
import torch
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger


class Head(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(weight.shape[1], 1)
        self.proj.load_state_dict({"weight": weight, "bias": bias})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(x.flatten(1)))  # (N, 2, 1280) -> (N, 1)


@with_cli_args(["+deployment=export_virchow2_head"])
@hydra.main(config_path="../configs", config_name="deployment", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    checkpoint = mlflow.artifacts.download_artifacts(
        config.model_data.public_checkpoint
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    head = Head(
        state["state_dict"]["decode_head.proj.weight"],
        state["state_dict"]["decode_head.proj.bias"],
    ).eval()

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / config.onnx_name
        torch.onnx.export(
            head,
            (torch.zeros(2, 2, 1280),),
            str(path),
            input_names=["input"],
            output_names=["output"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch_size")}},
            external_data=False,  # weights inside the .onnx file, not in a .data file
        )

        # the graph computes the same as the PyTorch head
        x = torch.randn(8, 2, 1280)
        session = ort.InferenceSession(str(path))
        onnx_out = session.run(None, {"input": x.numpy()})[0]
        with torch.no_grad():
            np.testing.assert_allclose(onnx_out, head(x).numpy(), atol=1e-5)

        logger.log_artifact(str(path), artifact_path="onnx")
        logger.log_hyperparams(
            {"onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )


if __name__ == "__main__":
    main()
