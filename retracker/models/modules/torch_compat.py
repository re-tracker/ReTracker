"""
PyTorch version compatibility utilities
"""

import torch


def get_custom_fwd_decorator():
    """
    Get the appropriate custom_fwd decorator based on PyTorch version.

    Returns:
        A decorator function that works with both PyTorch 1.x and 2.x
    """
    try:
        return torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    except (AttributeError, TypeError):
        return torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)


# Alternative: direct decorator for method decoration
def custom_fwd_compatible(func):
    """
    A decorator that applies custom_fwd with version compatibility.

    Usage:
        @custom_fwd_compatible
        def my_method(self, ...):
            ...
    """

    try:
        return torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)(func)
    except (AttributeError, TypeError):
        return torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)(func)
