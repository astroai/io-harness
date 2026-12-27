"""PyTorch itself, whose format is a zip archive with a pickle and the memory of the tensors."""

import torch

from io_harness.hdf5 import contract, models


class Reader(models.Checkpoints, contract.Reader):
    libraries = ("torch",)

    def threads(self, n):
        torch.set_num_threads(n)

    def save(self, state, path):
        torch.save(state, path)
        return path

    def load(self, saved):
        return torch.load(saved, weights_only=True)

    def one(self, saved, name):
        return torch.load(saved, weights_only=True, mmap=True)[name].clone()

    def fill(self, empty):
        model, saved = empty
        model.load_state_dict(torch.load(saved, weights_only=True, mmap=True))
        return model.state_dict()

    save_checkpoint, load_checkpoint = save, load

    def save_module(self, model, path):
        return self.save(model.state_dict(), path)
