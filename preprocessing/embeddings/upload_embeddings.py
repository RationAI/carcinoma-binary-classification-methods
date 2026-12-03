"""Uploads locally stored merged embeddings (written by merge_embeddings.py) to MLflow.

The upload of the sharded parquets can take days, so it is a separate job from the
merge. The local copy (`embeddings_path`, by default the data config's
`tiles_filtered_w_<encoder>_path_224`) can be used for verification, training and
testing right away; once the upload finishes, put the logged artifact URI
(`mlflow-artifacts:/<exp>/<run>/artifacts/<artifact_path>`) to
`tiles_filtered_w_<encoder>_uri_224` in the data config.
"""

from pathlib import Path

import hydra
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger


@with_cli_args(["+preprocessing=upload_embeddings"])
@hydra.main(config_path="../../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    embeddings_path = Path(config.embeddings_path)
    # same layout as the merge output (and as store_embeddings downloads it)
    for part in ("slides", "tiles"):
        assert (embeddings_path / part).is_dir(), f"{embeddings_path / part} not found"

    logger.log_artifacts(
        local_dir=str(embeddings_path), artifact_path=config.artifact_path
    )
    print(f"Uploaded {embeddings_path} as artifact '{config.artifact_path}'")


if __name__ == "__main__":
    main()
