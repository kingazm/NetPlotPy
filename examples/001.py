import sys

sys.path.insert(0, ".")

from tests.test_integration import SimpleMLP
from NetPlotPy import draw

model = SimpleMLP(input_dim=3, hidden_dim=3, output_dim=1)
draw(model, "001_example_graph.png")
