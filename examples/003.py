import torch.nn as nn

from NetPlotPy import draw

model = nn.Sequential(
    nn.Linear(3, 3),
    nn.ReLU(),
    nn.Linear(3, 1),
)

draw(model, "003_example_graph.png")
