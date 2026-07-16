from collections.abc import Callable

import torch.nn as nn

from .models import LayeredGraph

LayerParser = Callable[[nn.Module, LayeredGraph], int]

_LAYER_PARSERS: dict[type[nn.Module], LayerParser] = {}


def register_layer_parser(module_type: type[nn.Module], parser: LayerParser) -> None:
    _LAYER_PARSERS[module_type] = parser


def _parse_linear(module: nn.Linear, graph: LayeredGraph) -> int:
    label = f"Linear({module.in_features}->{module.out_features})"
    graph.add_layer(module.in_features, label=label)
    return module.out_features


register_layer_parser(nn.Linear, _parse_linear)


def parse(model: nn.Module) -> LayeredGraph:
    graph = LayeredGraph()
    output_size = 0

    for _, module in model.named_children():
        module_type = type(module)
        if module_type not in _LAYER_PARSERS:
            raise ValueError(
                f"Unsupported layer type '{module_type.__name__}'. "
                f"Register a parser via register_layer_parser()."
            )
        output_size = _LAYER_PARSERS[module_type](module, graph)

    if not graph.layers:
        raise ValueError(
            f"Model '{type(model).__name__}' contains no supported layers."
        )

    graph.add_layer(output_size)
    graph.connect_sequential()
    return graph
