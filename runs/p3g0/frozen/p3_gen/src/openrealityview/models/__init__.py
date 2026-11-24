"""Learned models (torch, GUARDED): LSS-BEV multi-camera lift-splat and the novel-view U-Net.

Importing this package never requires torch. Constructing a model raises ImportError with an
explanation when torch is missing. Model status: UNTRAINED, design + code only. No checkpoint exists.
"""

from .lss_bev import TORCH_AVAILABLE

__all__ = ["TORCH_AVAILABLE"]
