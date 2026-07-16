import matplotlib.pyplot as plt

from NetPlotPy.models import Layer, Node
from NetPlotPy.renderer import _NODE_RADIUS, _render_layer_label


class TestRenderLayerLabel:
    def test_draws_text_with_layer_label(self):
        fig, ax = plt.subplots()
        layer = Layer(
            nodes=[Node(x=0.0, y=-2.0), Node(x=0.0, y=2.0)],
            label="Linear(3->4)")
        _render_layer_label(layer, ax)
        plt.close(fig)
        assert [t.get_text() for t in ax.texts] == ["Linear(3->4)"]

    def test_label_positioned_above_topmost_node(self):
        fig, ax = plt.subplots()
        layer = Layer(
            nodes=[Node(x=1.0, y=-2.0), Node(x=1.0, y=2.0)],
            label="Linear(3->4)")
        _render_layer_label(layer, ax)
        plt.close(fig)
        x, y = ax.texts[0].get_position()
        assert x == 1.0
        assert y > 2.0 + _NODE_RADIUS
