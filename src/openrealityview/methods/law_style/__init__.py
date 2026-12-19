"""LAW-style baseline (approximation): behaviour cloning with an auxiliary next-latent prediction loss.

Training: ``scripts/p6_train.py --mode law`` (stage ``train_law_main``). Saved and evaluated as a BC policy.
See README.md in this folder.
"""

from .law import LawAux, build_law_aux, law_train_step

MODE = "law"
__all__ = ["LawAux", "MODE", "build_law_aux", "law_train_step"]
