# flake8: noqa
# Keep lightweight symbols eager, and import the trainer lazily. This avoids
# pulling torchmetrics/transformers when scripts only need model/config classes.
from .model import BaseModel
from .datamodule import BaseDataModule
from .params import BaseParams


def __getattr__(name):
    if name == 'BaseMethod':
        from .method import BaseMethod
        return BaseMethod
    if name == 'CosineAnnealingWarmupRestarts':
        from .lr import CosineAnnealingWarmupRestarts
        return CosineAnnealingWarmupRestarts
    raise AttributeError(name)
