"""Model architectures for the EEG-to-Audiovisual Retrieval ensemble."""
from .dual_stream import (
    AudioFrozenNet,
    MultibandDualConfig,
    MultibandDualEncoder,
    TemporalDualConfig,
    TemporalDualEncoder,
)
from .visual_tf import VisualEEGTransformer, VisualTransformerConfig

__all__ = [
    "AudioFrozenNet",
    "MultibandDualConfig",
    "MultibandDualEncoder",
    "TemporalDualConfig",
    "TemporalDualEncoder",
    "VisualEEGTransformer",
    "VisualTransformerConfig",
]
