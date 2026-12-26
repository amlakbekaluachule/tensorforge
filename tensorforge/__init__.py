"""TensorForge — reverse-mode autodiff + neural nets from scratch (NumPy only)."""

from .tensor import Tensor, no_grad
from .nn import Activation, Linear, MLP, Module
from .optim import Adam, SGD
from .losses import cross_entropy_loss, log_softmax, mse_loss, softmax
from .gradcheck import gradcheck

__version__ = "1.0.0"
__all__ = [
    "Tensor", "no_grad", "Module", "Linear", "Activation", "MLP",
    "SGD", "Adam", "mse_loss", "cross_entropy_loss", "log_softmax",
    "softmax", "gradcheck", "__version__",
]
