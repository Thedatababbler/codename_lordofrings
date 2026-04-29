def build_dataset(*args, **kwargs):
    from .datasets import build_dataset as _build_dataset
    return _build_dataset(*args, **kwargs)


def build_model(*args, **kwargs):
    from .models import build_model as _build_model
    return _build_model(*args, **kwargs)


def build_method(*args, **kwargs):
    from .method import build_method as _build_method
    return _build_method(*args, **kwargs)
