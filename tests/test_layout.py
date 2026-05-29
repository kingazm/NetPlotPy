from NetPlotPy.models import LayeredGraph
from NetPlotPy.layout import HierarchicalLayout


def _graph(*layer_sizes: int) -> LayeredGraph:
    g = LayeredGraph()
    for size in layer_sizes:
        g.add_layer(size)
    return g


class TestHierarchicalLayout:
    def test_x_positions_use_spacing(self):
        g = _graph(1, 1, 1)
        HierarchicalLayout(x_spacing=4.0).apply(g)
        assert g.layers[0][0].x == 0.0
        assert g.layers[1][0].x == 4.0
        assert g.layers[2][0].x == 8.0

    def test_single_node_layer_is_vertically_centered(self):
        g = _graph(1)
        HierarchicalLayout().apply(g)
        assert g.layers[0][0].y == 0.0

    def test_two_node_layer_is_symmetric_around_zero(self):
        g = _graph(2)
        HierarchicalLayout(y_spacing=4.0).apply(g)
        assert g.layers[0][0].y == -2.0
        assert g.layers[0][1].y ==  2.0

    def test_three_node_layer_is_symmetric_around_zero(self):
        g = _graph(3)
        HierarchicalLayout(y_spacing=4.0).apply(g)
        assert g.layers[0][0].y == -4.0
        assert g.layers[0][1].y ==  0.0
        assert g.layers[0][2].y ==  4.0

    def test_custom_spacing_is_applied(self):
        g = _graph(1, 1)
        HierarchicalLayout(x_spacing=10.0, y_spacing=6.0).apply(g)
        assert g.layers[1][0].x == 10.0
