from enum import Enum

import torch.nn as nn

from .layout import HierarchicalLayout
from .parser import parse
from .renderer import render

__all__ = ["draw", "DrawMode"]


class DrawMode(Enum):
    """Rendering style for draw().

    Attributes:
        DEFAULT: Basic node graph with no special styling.
    """

    DEFAULT = "default"


def draw(model: nn.Module, path: str, mode: DrawMode = DrawMode.DEFAULT) -> None:
    """Render a PyTorch model as a node graph and save it to a PNG file.

    Args:
        model: The PyTorch module to visualize. All child layers must have a
            registered parser.
        path: Output file path.
        mode: Rendering style. See DrawMode for available options.

    Raises:
        ValueError: If mode is not a DrawMode value, or if the model contains
            unsupported layer types.
    """
    if not isinstance(mode, DrawMode):
        raise ValueError(
            f"Unsupported mode '{mode}'. Available modes: {list(DrawMode)}."
        )
    graph = parse(model)
    HierarchicalLayout().apply(graph)
    render(graph, path)
