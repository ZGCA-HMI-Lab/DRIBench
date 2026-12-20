"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

import numpy as np
import tqdm
import tyro

import openpi.models.model as _model
from openpi.policies import aloha_policy
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def supports_numeric_stats(data_config: _config.DataConfig) -> bool:
    """Only bypass images for transforms whose numeric outputs are image independent."""
    repack = data_config.repack_transforms.inputs
    inputs = data_config.data_transforms.inputs
    return (
        data_config.rlds_data_dir is None
        and data_config.root is not None
        and len(repack) == 1
        and type(repack[0]) is transforms.RepackTransform
        and repack[0].structure.get("state") == "observation.state"
        and repack[0].structure.get("actions") == "action"
        and tuple(data_config.action_sequence_keys) == ("action",)
        and len(inputs) in (1, 2)
        and type(inputs[0]) is aloha_policy.AlohaInputs
        and not inputs[0].adapt_to_pi
        and (len(inputs) == 1 or type(inputs[1]) is transforms.DeltaActions)
    )


def create_numeric_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
):
    """Read numeric Arrow columns, retaining LeRobot episode padding and batch order.

    Dataset construction reuses the training input validation. We never call its
    __getitem__, so no video is opened and no tensor is transferred to a GPU.
    Keep the original batch boundaries for identical RunningStats histograms.
    """
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    while isinstance(dataset, _data_loader.TransformedDataset):
        dataset = dataset._dataset
    columns = dataset.hf_dataset.select_columns(["observation.state", "action"]).with_format("numpy")[:]
    states = np.asarray(columns["observation.state"], dtype=np.float32)
    actions = np.asarray(columns["action"], dtype=np.float32)
    episode_ends = np.asarray(dataset.episode_data_index["to"])
    if len(states) != len(actions) or episode_ends[-1] != len(states):
        raise ValueError("Numeric dataset length does not match episode metadata")
    num_batches = len(states) // batch_size
    if num_batches < 1:
        raise ValueError("Dataset is smaller than one statistics batch")
    apply_transforms = transforms.compose(data_config.data_transforms.inputs)

    def batches():
        offsets = np.arange(action_horizon)
        for start in range(0, num_batches * batch_size, batch_size):
            indices = np.arange(start, start + batch_size)
            ends = episode_ends[np.searchsorted(episode_ends, indices, side="right")]
            query = np.minimum(indices[:, None] + offsets, ends[:, None] - 1)
            # AlohaInputs only reshapes images; tiny placeholders let us reuse the
            # configured numeric transforms, including masked delta actions.
            batch = apply_transforms({
                "state": states[indices].copy(),
                "actions": actions[query].copy(),
                "images": {"cam_high": np.zeros((3, 1, 1), dtype=np.uint8)},
            })
            yield {key: batch[key] for key in ("state", "actions")}

    print(f"Numeric-only statistics: {len(states)} frames, {num_batches} batches; video decoding disabled", flush=True)
    return batches(), num_batches


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def main(config_name: str, max_frames: int | None = None, fast: bool = True, num_workers: int | None = None):
    """Compute stats; fast skips videos for supported local Aloha configurations.

    --no-fast uses the original loader. --max-frames retains its original random
    sampling behavior and uses the original loader as well.
    num_workers overrides reader processes for the original loader only.
    """
    if num_workers is not None and num_workers < 0:
        raise ValueError("num_workers must be nonnegative")
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    if fast and max_frames is None and supports_numeric_stats(data_config):
        if num_workers is not None:
            print("Numeric-only statistics uses bulk reads; --num-workers applies to the original loader only.", flush=True)
        data_loader, num_batches = create_numeric_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model
        )
    elif data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model,
            config.num_workers if num_workers is None else num_workers, max_frames
        )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

    output_path = config.assets_dirs / data_config.repo_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    tyro.cli(main)
