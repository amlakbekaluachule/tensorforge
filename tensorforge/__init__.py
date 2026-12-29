"""TensorForge — reverse-mode autodiff + neural nets from scratch (NumPy only)."""

from .tensor import Tensor, no_grad
from .nn import (
    Activation,
    BatchNorm1d,
    Dropout,
    Embedding,
    LayerNorm,
    Linear,
    MLP,
    Module,
    MultiHeadAttention,
    Sequential,
    TransformerBlock,
    TransformerLM,
    scaled_dot_product_attention,
)
from .optim import (
    Adam,
    AdamW,
    CosineAnnealingLR,
    ExponentialLR,
    LinearWarmupDecayLR,
    OneCycleLR,
    ReduceLROnPlateau,
    SGD,
    StepLR,
    WarmupCosineLR,
)
from .losses import (
    binary_cross_entropy_with_logits,
    cross_entropy_loss,
    cross_entropy_with_logits_2d,
    huber_loss,
    log_softmax,
    mse_loss,
    softmax,
)
from .autograd import clip_grad_norm_, grad, grad_norm, hessian, hvp, jacobian
from .gradcheck import gradcheck
from .dataloader import (
    Compose,
    DataLoader,
    Dataset,
    Normalize,
    OneHot,
    Subset,
    TensorDataset,
    TransformedDataset,
)
from .init import (
    calculate_gain,
    kaiming_normal_,
    kaiming_uniform_,
    xavier_normal_,
    xavier_uniform_,
)
from .serialization import load_checkpoint, save_checkpoint
from .quantization import QuantizedLinear, int8_matmul, quantize_weights_per_channel, replace_linears
from .checkpoint import CheckpointedBlock, checkpoint
from .mixed_precision import GradScaler, MasterWeights, fp16_round

__version__ = "2.0.0"
__all__ = [
    "Tensor", "no_grad",
    "Module", "Linear", "Activation", "MLP", "Sequential",
    "LayerNorm", "BatchNorm1d", "Dropout", "Embedding",
    "MultiHeadAttention", "TransformerBlock", "TransformerLM",
    "scaled_dot_product_attention",
    "SGD", "Adam", "AdamW",
    "StepLR", "ExponentialLR", "CosineAnnealingLR", "WarmupCosineLR",
    "LinearWarmupDecayLR", "OneCycleLR", "ReduceLROnPlateau",
    "mse_loss", "cross_entropy_loss", "cross_entropy_with_logits_2d",
    "binary_cross_entropy_with_logits", "huber_loss",
    "log_softmax", "softmax",
    "grad", "hessian", "hvp", "jacobian", "grad_norm", "clip_grad_norm_",
    "gradcheck", "__version__",
    "Dataset", "TensorDataset", "Subset", "TransformedDataset", "DataLoader",
    "Compose", "Normalize", "OneHot",
    "save_checkpoint", "load_checkpoint",
    "calculate_gain", "xavier_normal_", "xavier_uniform_",
    "kaiming_normal_", "kaiming_uniform_",
    "QuantizedLinear", "int8_matmul", "quantize_weights_per_channel", "replace_linears",
    "CheckpointedBlock", "checkpoint",
    "GradScaler", "MasterWeights", "fp16_round",
]
