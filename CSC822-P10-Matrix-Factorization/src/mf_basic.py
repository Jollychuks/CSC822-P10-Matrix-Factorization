"""Equation 1/2: plain low-rank ratings model trained on observed entries."""

from src.models import MatrixFactorization


class BasicMF(MatrixFactorization):
    def __init__(self, **kwargs):
        super().__init__(variant="basic", **kwargs)
