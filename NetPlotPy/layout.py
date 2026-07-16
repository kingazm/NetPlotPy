from typing import Protocol

from .models import Graph, LayeredGraph


class Layout(Protocol):
    def apply(self, graph: Graph) -> None: ...


class HierarchicalLayout:
    def __init__(self, x_spacing: float = 4.0, y_spacing: float = 4.0) -> None:
        self.x_spacing = x_spacing
        self.y_spacing = y_spacing

    def apply(self, graph: LayeredGraph) -> None:
        for layer_idx, layer in enumerate(graph.layers):
            n = len(layer.nodes)
            for node_idx, node in enumerate(layer.nodes):
                node.x = layer_idx * self.x_spacing
                node.y = (node_idx - (n - 1) / 2) * self.y_spacing
