"""Equation 7 subset: time-varying user bias, static item/user factors."""

from src.models import MatrixFactorization


class TemporalMF(MatrixFactorization):
    def __init__(self, **kwargs):
        super().__init__(variant="temporal", **kwargs)
