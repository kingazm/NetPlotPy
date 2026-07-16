import torch.nn as nn
import torch.nn.functional as F

from NetPlotPy import draw


class OutOfOrderMLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

model = OutOfOrderMLP(input_dim=3, hidden_dim=4, output_dim=1)
draw(model, "005_example_graph.png")
