"""Test-time training on a small open-weights model.

Adapt the weights to the test input with a self-supervised objective built from
that input alone, answer, then revert — and report the accuracy gain against
what the gradient steps cost.
"""

__version__ = "0.0.1"
