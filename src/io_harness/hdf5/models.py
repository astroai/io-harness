"""What the readers for models of PyTorch have in common: the weights of a real model, as a dictionary, as a module, and
in a checkpoint.
"""

from pathlib import Path

import torch

from io_harness.hdf5 import weights


def tensors(path):
    """{name: tensor}, each with memory of its own."""
    found = {}
    for name, array in weights.read(path).items():
        if isinstance(array, tuple):
            kind, bits = array
            found[name] = torch.from_numpy(bits).view({"BF16": torch.bfloat16}[kind])
        else:
            found[name] = torch.from_numpy(array)
    return found


def module(state):
    """A model with this state, but full of zeros. The names say how its parts lie in each other."""
    whole = torch.nn.Module()
    for name, tensor in state.items():
        *above, last = name.split(".")
        part = whole
        for step in above:
            if step not in part._modules:
                part.add_module(step, torch.nn.Module())
            part = part._modules[step]
        empty = torch.zeros_like(tensor)
        if tensor.is_floating_point():
            part.register_parameter(last, torch.nn.Parameter(empty, requires_grad=False))
        else:
            part.register_buffer(last, empty)
    return whole


def tied(state):
    """The same with the weights, and with a second name for the first of them, as in models whose input and output
    share a matrix.
    """
    whole = module(state)
    whole.load_state_dict(state)
    whole.register_module("second", torch.nn.Module())
    whole.second.register_parameter("name", next(whole.parameters()))
    return whole


def layers(state):
    """The same with the layers of PyTorch that such weights belong to, because a layer decides how they are turned."""
    whole = torch.nn.Module()
    for name, tensor in state.items():
        *above, layer, last = name.split(".") if "." in name else (None, name)
        if last != "weight":
            continue
        size, bias = tensor.shape, f"{name.removesuffix('weight')}bias" in state
        if "embed" in name and tensor.ndim == 2:
            made = torch.nn.Embedding(*size)
        else:
            made = {
                1: lambda size=size: torch.nn.LayerNorm(size),
                2: lambda size=size, bias=bias: torch.nn.Linear(size[1], size[0], bias),
                3: lambda size=size, bias=bias: torch.nn.Conv1d(size[1], size[0], size[2], bias=bias),
            }[tensor.ndim]()
        part = whole
        for step in above:
            if step not in part._modules:
                part.add_module(step, torch.nn.Module())
            part = part._modules[step]
        part.add_module(layer, made)
    return whole.requires_grad_(False)


def checkpoint(state):
    """What a training keeps, with everything that torch.save takes without pickling code: the model, the state of Adam
    in the form that torch.optim gives it, and how far the training is.
    """
    weights = [tensor for tensor in state.values() if tensor.is_floating_point()]
    moments = {
        i: {"step": torch.tensor(7.0), "exp_avg": tensor * 0.125, "exp_avg_sq": tensor * tensor}
        for i, tensor in enumerate(weights)
    }
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-08, "weight_decay": 0, "amsgrad": False, "foreach": None}
    return {
        "model": state,
        "optimizer": {"state": moments, "param_groups": [group | {"params": list(range(len(weights)))}]},
        "epoch": 7,
        "best": None,
        "losses": [2.5, 1.25, 0.1],
        "note": "naïve\nsecond line",
        "random": torch.arange(5000, dtype=torch.uint8),
    }


class Models:
    """For readers whose tensors are those of PyTorch. They still need `save`, `load` and `fill` of their own, and
    `save_module` for a model.
    """

    def there_and_back(self, state, path):
        model = tied(state)
        empty = tied({name: torch.zeros_like(tensor) for name, tensor in state.items()})
        return self.fill((empty, self.save_module(model, path)))

    def state(self, path):
        return tensors(path)

    def saved(self, source, place):
        return place if Path(place).exists() else self.save(self.state(source), place)

    def largest(self, saved):
        return {name: tensor.max() for name, tensor in self.load(saved).items()}

    def empty(self, source, place):
        return module(self.state(source)), self.saved(source, place)


class Checkpoints(Models):
    """The same for those that take more than tensors."""

    def checkpoint(self, path):
        return checkpoint(tensors(path))

    def saved_checkpoint(self, source, place):
        return place if Path(place).exists() else self.save_checkpoint(self.checkpoint(source), place)

    def tied(self, state, path):
        name = next(iter(state))
        found = self.load(self.save(state | {"the same": state[name]}, path))
        found[name].zero_()
        return not found["the same"].any()
