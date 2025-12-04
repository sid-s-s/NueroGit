import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 512)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(512, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu(self.layer1(x))
        x = self.layer2(x)
        return x

def get_activations(model: nn.Module, data: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Runs a forward pass and captures activations for each layer.
    """
    activations = {}
    
    def get_hook(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook

    hooks = []
    # Hook layer1 output (before ReLU usually, or after? Alignment usually done on pre-activation or post-activation)
    # Let's do post-activation for now as it represents the feature map.
    # Actually, for permutation, we usually align the output of the linear layer (pre-activation).
    # But let's hook the Linear layer output directly.
    
    hooks.append(model.layer1.register_forward_hook(get_hook('layer1')))
    
    with torch.no_grad():
        model(data)
        
    for h in hooks:
        h.remove()
        
    return activations
