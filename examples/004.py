import torch.nn as nn

from NetPlotPy import draw

model = nn.Sequential(
    nn.Linear(4, 6),
    nn.Linear(6, 3),
    nn.Linear(3, 2),
)

draw(model, "004_example_graph.png")
