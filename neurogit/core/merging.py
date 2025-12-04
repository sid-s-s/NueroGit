import torch
import torch.nn as nn
from typing import Dict, List
import numpy as np

def apply_permutation_to_layer(layer: nn.Module, permutation: np.ndarray, next_permutation: np.ndarray = None):
    """
    Permutes the weights of a Linear layer.
    permutation: indices to reorder the OUTPUT neurons (rows of weight matrix, bias).
    next_permutation: indices to reorder the INPUT neurons (columns of weight matrix).
    """
    with torch.no_grad():
        if isinstance(layer, nn.Linear):
            # Reorder output neurons (rows)
            if permutation is not None:
                layer.weight.data = layer.weight.data[permutation, :]
                if layer.bias is not None:
                    layer.bias.data = layer.bias.data[permutation]
            
            # Reorder input neurons (columns) - this comes from the previous layer's permutation
            if next_permutation is not None:
                layer.weight.data = layer.weight.data[:, next_permutation]

def merge_models(model_a: nn.Module, model_b: nn.Module, alpha: float = 0.5) -> nn.Module:
    """
    Naively merges model_b into model_a with weight alpha.
    Assumes model_b is already aligned to model_a.
    """
    for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
        param_a.data = (1 - alpha) * param_a.data + alpha * param_b.data
    return model_a
