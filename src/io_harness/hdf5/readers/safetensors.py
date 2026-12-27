"""safetensors, a format for the weights of models alone: a header, and the tensors one after the other."""

import safetensors.torch
import torch

from io_harness.hdf5 import contract, models


class Reader(models.Models, contract.Reader):
    libraries = ("safetensors", "torch")

    def threads(self, n):
        torch.set_num_threads(n)

    def save(self, state, path):
        safetensors.torch.save_file(state, path)
        return path

    def load(self, saved):
        return safetensors.torch.load_file(saved)

    def one(self, saved, name):
        with safetensors.safe_open(saved, "pt") as file:
            return file.get_tensor(name).clone()  # it has only mapped the file

    def fill(self, empty):
        model, saved = empty
        safetensors.torch.load_model(model, saved)
        return model.state_dict()

    def save_module(self, model, path):
        safetensors.torch.save_model(model, path)
        return path
