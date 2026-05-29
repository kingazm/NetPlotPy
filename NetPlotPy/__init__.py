from enum import Enum
import torch.nn as nn
from .parser import parse, register_layer_parser
from .layout import HierarchicalLayout
from .renderer import render


class DrawMode(Enum):
    DEFAULT = "default"


def draw(model: nn.Module, path: str = "example.png", mode: DrawMode = DrawMode.DEFAULT) -> None:
    if not isinstance(mode, DrawMode):
        raise ValueError(f"Unsupported mode '{mode}'. Available modes: {list(DrawMode)}.")
    graph = parse(model)
    HierarchicalLayout().apply(graph)
    render(graph, path)
