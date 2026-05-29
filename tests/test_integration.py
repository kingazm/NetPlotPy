import pytest
import torch.nn as nn
import torch.nn.functional as F
from NetPlotPy import draw, DrawMode


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim + 1)
        self.fc4 = nn.Linear(hidden_dim + 1, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def test_draw_produces_png(tmp_path):
    model = SimpleMLP(input_dim=3, hidden_dim=3, output_dim=1)
    out = tmp_path / "mlp.png"
    draw(model, str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_draw_custom_path(tmp_path):
    model = nn.Sequential(nn.Linear(2, 4), nn.Linear(4, 1))
    out = tmp_path / "subdir" / "graph.png"
    out.parent.mkdir()
    draw(model, str(out))
    assert out.exists()


def test_unsupported_mode_raises(tmp_path):
    model = nn.Sequential(nn.Linear(3, 1))
    with pytest.raises(ValueError, match="Unsupported mode"):
        draw(model, str(tmp_path / "out.png"), mode="colored")


def test_sequential_with_relu_raises(tmp_path):
    model = nn.Sequential(
        nn.Linear(3, 3),
        nn.ReLU(),
        nn.Linear(3, 1),
    )
    with pytest.raises(ValueError, match="Unsupported layer type 'ReLU'"):
        draw(model, str(tmp_path / "003.png"))


def test_sequential_graph_structure(tmp_path):
    model = nn.Sequential(
        nn.Linear(3, 3),
        nn.Linear(3, 1),
    )
    out = tmp_path / "sequential.png"
    draw(model, str(out))
    assert out.exists()
    assert out.stat().st_size > 0
