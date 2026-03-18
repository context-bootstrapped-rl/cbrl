try:
    import torch.distributed.tensor as dist_tensor
    if not hasattr(dist_tensor, "DTensor"):
        from torch.distributed._tensor import DTensor

        dist_tensor.DTensor = DTensor
except Exception:
    pass

from .ppo.ray_trainer import RayPPOTrainer

__all__ = ["RayPPOTrainer"]
