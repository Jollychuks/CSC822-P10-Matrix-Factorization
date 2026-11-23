"""Equation 6 with training-only rating-presence implicit signals."""

from src.models import MatrixFactorization


class ImplicitMF(MatrixFactorization):
    def __init__(self, **kwargs):
        super().__init__(variant="implicit", **kwargs)
