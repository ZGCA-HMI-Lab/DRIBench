import logging

import hydra
from omegaconf import DictConfig

from fastwam.runtime import run_training
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    try:
        run_training(cfg)
    except Exception:
        # Hydra's train.log otherwise misses exceptions printed only to stderr.
        logging.getLogger(__name__).exception("Training failed")
        raise


if __name__ == "__main__":
    main()
