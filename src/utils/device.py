import warnings

import torch


def resolve_device(device_str: str) -> str:
    d = (device_str or "cpu").lower()
    if d == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        warnings.warn("MPS no disponible; usando CPU.")
        return "cpu"
    if d == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        warnings.warn("CUDA no disponible; usando CPU.")
        return "cpu"
    return "cpu"
