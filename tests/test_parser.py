import pytest
import torch.nn as nn

from NetPlotPy.models import LayeredGraph
from NetPlotPy.parser import parse


def _linear_chain(*sizes: int) -> nn.Sequential:
    return nn.Sequential(
        *[nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)]
    )


class TestParse:
    def test_returns_layered_graph(self):
        assert isinstance(parse(_linear_chain(3, 4)), LayeredGraph)

    def test_layer_count(self):
        graph = parse(_linear_chain(3, 4, 2))
        assert len(graph.layers) == 3

    def test_layer_sizes(self):
        graph = parse(_linear_chain(3, 4, 2))
        assert [len(layer.nodes) for layer in graph.layers] == [3, 4, 2]

    def test_edge_count(self):
        graph = parse(_linear_chain(3, 4, 2))
        assert len(graph.edges) == 3 * 4 + 4 * 2  # 20

    def test_single_layer_model(self):
        graph = parse(_linear_chain(2, 5))
        assert [len(layer.nodes) for layer in graph.layers] == [2, 5]
        assert len(graph.edges) == 10

    def test_layer_labels_describe_linear_transform(self):
        graph = parse(_linear_chain(3, 4, 2))
        assert [layer.label for layer in graph.layers] == [
            "Linear(3->4)",
            "Linear(4->2)",
            "",
        ]

    def test_unsupported_layer_type_raises(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
        with pytest.raises(ValueError, match="Unsupported layer type 'ReLU'"):
            parse(model)

    def test_empty_model_raises(self):
        class Empty(nn.Module):
            def forward(self, x):
                return x

        with pytest.raises(ValueError, match="no supported layers"):
            parse(Empty())
