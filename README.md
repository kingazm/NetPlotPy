# NetPlotPy

Visualize PyTorch neural networks as node graphs exported to PNG.

![MLP example](mlp_example.png)

## Install

```bash
pip install NetPlotPy
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quick start

```python
import torch.nn as nn
from NetPlotPy import draw

model = nn.Sequential(
    nn.Linear(3, 3),
    nn.Linear(3, 1),
)

draw(model, "output.png")
```

## Supported layers

| Layer | Notes |
|-------|-------|
| `nn.Linear` | Input and output nodes are drawn per feature |

## Extending with custom layers

Register a parser for any unsupported layer type:

```python
import torch.nn as nn
from NetPlotPy import register_layer_parser
from NetPlotPy.models import LayeredGraph

def parse_conv2d(module: nn.Conv2d, graph: LayeredGraph) -> int:
    graph.add_layer(module.in_channels)
    return module.out_channels

register_layer_parser(nn.Conv2d, parse_conv2d)
```

The parser receives the module and the graph being built. It should call `graph.add_layer(n)` for the input size and return the output size as an `int`.

## Docs

Generate and open locally:

```bash
pdoc NetPlotPy -o docs/
open docs/NetPlotPy.html
```

## Running tests

```bash
python -m pytest tests/
```
