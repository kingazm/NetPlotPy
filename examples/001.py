import sys

sys.path.insert(0, ".")

from NetPlotPy import draw
from tests.test_integration import SimpleMLP

model = SimpleMLP(input_dim=3, hidden_dim=3, output_dim=1)
draw(model, "001_example_graph.png")
