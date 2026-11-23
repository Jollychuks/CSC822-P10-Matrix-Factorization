"""Equations 4/5: global, user and item biases plus factor interactions."""

from src.models import MatrixFactorization


class BiasMF(MatrixFactorization):
    def __init__(self, **kwargs):
        super().__init__(variant="bias", **kwargs)
