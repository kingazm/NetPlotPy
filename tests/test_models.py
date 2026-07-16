import pytest

from NetPlotPy.models import Bounds, LayeredGraph, Node


class TestBounds:
    def test_width(self):
        assert Bounds(x_min=0, x_max=4, y_min=0, y_max=2).width == 4

    def test_height(self):
        assert Bounds(x_min=0, x_max=4, y_min=0, y_max=2).height == 2

    def test_expanded_adds_margin_on_all_sides(self):
        b = Bounds(x_min=1, x_max=3, y_min=1, y_max=3).expanded(1)
        assert b == Bounds(x_min=0, x_max=4, y_min=0, y_max=4)

    def test_from_nodes(self):
        nodes = [Node(x=0, y=-2), Node(x=4, y=2)]
        b = Bounds.from_nodes(nodes)
        assert b == Bounds(x_min=0, x_max=4, y_min=-2, y_max=2)


class TestLayeredGraph:
    def test_add_layer_populates_nodes_and_layers(self):
        g = LayeredGraph()
        g.add_layer(3)
        assert len(g.nodes) == 3
        assert len(g.layers) == 1
        assert len(g.layers[0].nodes) == 3

    def test_add_layer_defaults_to_empty_label(self):
        g = LayeredGraph()
        g.add_layer(3)
        assert g.layers[0].label == ""

    def test_add_layer_stores_label(self):
        g = LayeredGraph()
        g.add_layer(3, label="Linear(3->3)")
        assert g.layers[0].label == "Linear(3->3)"

    def test_add_multiple_layers_accumulates_nodes(self):
        g = LayeredGraph()
        g.add_layer(3)
        g.add_layer(2)
        assert len(g.nodes) == 5
        assert len(g.layers) == 2

    def test_connect_sequential_edge_count(self):
        g = LayeredGraph()
        g.add_layer(3)
        g.add_layer(2)
        g.connect_sequential()
        assert len(g.edges) == 6  # 3 * 2

    def test_connect_sequential_edges_span_correct_layers(self):
        g = LayeredGraph()
        g.add_layer(2)
        g.add_layer(2)
        g.connect_sequential()
        for node in g.layers[0].nodes:
            assert any(e.src is node for e in g.edges)
        for node in g.layers[1].nodes:
            assert any(e.dst is node for e in g.edges)

    def test_connect_sequential_raises_on_second_call(self):
        g = LayeredGraph()
        g.add_layer(2)
        g.add_layer(2)
        g.connect_sequential()
        with pytest.raises(RuntimeError):
            g.connect_sequential()

    def test_bounds_reflects_node_positions(self):
        g = LayeredGraph()
        g.add_layer(2)
        g.nodes[0].x, g.nodes[0].y = 0.0, -4.0
        g.nodes[1].x, g.nodes[1].y = 4.0, 4.0
        b = g.bounds
        assert b.x_min == 0.0 and b.x_max == 4.0
        assert b.y_min == -4.0 and b.y_max == 4.0
