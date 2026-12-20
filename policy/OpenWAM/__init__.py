"""DRIBench shared model-server entry point; lowercase openwam is the model package."""
from .rpc_policy import get_model, reset_model

__all__ = ['get_model', 'reset_model']
