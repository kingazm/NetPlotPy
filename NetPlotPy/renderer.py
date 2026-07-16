import math

import matplotlib.axes
import matplotlib.pyplot as plt

from .models import Edge, Graph, Layer, LayeredGraph, Node

_MARGIN = 2.0
_SCALE = 0.5  # inches per data unit
_NODE_RADIUS = 0.4
_LABEL_PADDING = 0.35


def render(graph: Graph, path: str = "mlp_example.png") -> None:
    bounds = graph.bounds.expanded(_MARGIN)

    fig, ax = plt.subplots(figsize=(bounds.width * _SCALE, bounds.height * _SCALE))
    ax.set_xlim(bounds.x_min, bounds.x_max)
    ax.set_ylim(bounds.y_min, bounds.y_max)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("#f8f8f8")

    for node in graph.nodes:
        _render_node(node, ax)

    for edge in graph.edges:
        _render_edge(edge, ax)

    if isinstance(graph, LayeredGraph):
        for layer in graph.layers:
            if layer.label:
                _render_layer_label(layer, ax)

    _save(fig, path)


def _render_node(node: Node, ax: matplotlib.axes.Axes) -> None:
    _draw_node(ax, node.x, node.y, r=_NODE_RADIUS, label=node.label)


def _render_edge(edge: Edge, ax: matplotlib.axes.Axes) -> None:
    _draw_arrow(ax, edge.src.x, edge.src.y, edge.dst.x, edge.dst.y)


def _render_layer_label(layer: Layer, ax: matplotlib.axes.Axes) -> None:
    x = layer.nodes[0].x
    y_top = max(n.y for n in layer.nodes)
    ax.text(
        x,
        y_top + _NODE_RADIUS + _LABEL_PADDING,
        layer.label,
        ha="center",
        va="bottom",
        fontsize=10,
        fontfamily="monospace",
        color="#333",
        zorder=4,
    )


def _save(fig, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {path}")


def _draw_node(
    ax: matplotlib.axes.Axes,
    cx: float,
    cy: float,
    r: float,
    label: str,
    fc="white",
    ec="#444",
    lw=1.2,
    fontsize=11,
) -> None:
    circle = plt.Circle((cx, cy), r, fc=fc, ec=ec, linewidth=lw, zorder=3)
    ax.add_patch(circle)
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        zorder=4,
        fontfamily="monospace",
    )


def _draw_arrow(
    ax: matplotlib.axes.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    r=0,
    color="#555",
    lw=1.5,
    style="->",
    alpha=1.0,
) -> None:
    if r > 0:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        x1, y1 = x1 + ux * r, y1 + uy * r
        x2, y2 = x2 - ux * r, y2 - uy * r
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0),
        alpha=alpha,
        zorder=2,
    )
