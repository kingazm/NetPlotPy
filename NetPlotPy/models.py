from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise


@dataclass
class Node:
    x: float = 0.0
    y: float = 0.0
    label: str = ""


@dataclass
class Edge:
    src: Node
    dst: Node
    label: str = ""


@dataclass
class Bounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    def expanded(self, margin: float) -> Bounds:
        return Bounds(
            x_min=self.x_min - margin,
            x_max=self.x_max + margin,
            y_min=self.y_min - margin,
            y_max=self.y_max + margin,
        )

    @classmethod
    def from_nodes(cls, nodes: list[Node]) -> Bounds:
        return cls(
            x_min=min(n.x for n in nodes),
            x_max=max(n.x for n in nodes),
            y_min=min(n.y for n in nodes),
            y_max=max(n.y for n in nodes),
        )


@dataclass
class Graph:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    @property
    def bounds(self) -> Bounds:
        return Bounds.from_nodes(self.nodes)

@dataclass
class Layer:
    nodes: list[Node] = field(default_factory=list)
    label: str = ""


@dataclass
class LayeredGraph(Graph):
    layers: list[Layer] = field(default_factory=list)

    def add_layer(self, size: int, label: str = "") -> None:
        nodes = [Node() for _ in range(size)]
        self.nodes.extend(nodes)
        self.layers.append(Layer(nodes=nodes, label=label))

    def connect_sequential(self) -> None:
        if self.edges:
            raise RuntimeError(
                "connect_sequential() has already been called on this graph"
            )
        for curr, nxt in pairwise(self.layers):
            for src in curr.nodes:
                for dst in nxt.nodes:
                    self.edges.append(Edge(src, dst))
