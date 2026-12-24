"""Article Generator - a multi-agent article research/write/review workflow."""

__version__ = "1.1.0"
__author__ = "Multi-Agent Team"

from .graph import graph
from .models import State

__all__ = ["graph", "State", "__version__"]
