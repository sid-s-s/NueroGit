import torch
import torch.nn as nn
import numpy as np
import copy
from neurogit.core.model_utils import SimpleMLP, get_activations
from neurogit.core.alignment import find_permutation
from neurogit.core.merging import apply_permutation_to_layer, merge_models

def generate_synthetic_data(n_samples=100):
    return torch.randn(n_samples, 784)

def permute_model_hidden_layer(model, seed=42):
    """
    Manually permutes the hidden layer of the model.
    Returns the permuted model and the permutation indices used.
    """
    permuted_model = copy.deepcopy(model)
    rng = np.random.default_rng(seed)
    
    # Layer 1 output size is 512
    perm_indices = rng.permutation(512)
    
    # Apply permutation to Layer 1 (Output)
    # We need to reorder the rows of W1 and the bias b1
    with torch.no_grad():
        permuted_model.layer1.weight.data = permuted_model.layer1.weight.data[perm_indices, :]
        permuted_model.layer1.bias.data = permuted_model.layer1.bias.data[perm_indices]
        
        # Apply permutation to Layer 2 (Input)
        # We need to reorder the columns of W2
        permuted_model.layer2.weight.data = permuted_model.layer2.weight.data[:, perm_indices]
        
    return permuted_model, perm_indices

def evaluate_diff(model_a, model_b):
    """
    Computes the L2 norm of the difference between weights.
    """
    diff = 0.0
    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        diff += torch.norm(p_a - p_b).item()
    return diff

def run_demo():
    print("🧠 NeuroGit Demo: Merging Permuted Neural Networks")
    print("==================================================")
    
    # 1. Initialize Model A (The "Base")
    model_a = SimpleMLP()
    print("[1] Initialized Model A.")
    
    # 2. Create Model B by permuting Model A (The "Branch")
    # This simulates two models that learned the same features but in different orders.
    model_b, true_perm = permute_model_hidden_layer(model_a)
    print("[2] Created Model B by randomly permuting hidden neurons of Model A.")
    
    # Verify they are functionally identical
    data = generate_synthetic_data()
    out_a = model_a(data)
    out_b = model_b(data)
    diff_out = torch.norm(out_a - out_b).item()
    print(f"    -> Functional Difference (Output L2): {diff_out:.6f} (Should be ~0.0)")
    
    # Verify weights are different
    weight_diff = evaluate_diff(model_a, model_b)
    print(f"    -> Weight Difference (L2): {weight_diff:.6f} (Should be large)")
    
    # 3. Naive Merge
    print("\n[3] Attempting Naive Merge (0.5*A + 0.5*B)...")
    model_naive = copy.deepcopy(model_a)
    # Manually average
    for p_n, p_b in zip(model_naive.parameters(), model_b.parameters()):
        p_n.data = 0.5 * p_n.data + 0.5 * p_b.data
        
    out_naive = model_naive(data)
    diff_naive = torch.norm(out_a - out_naive).item()
    print(f"    -> Naive Merge Output Difference: {diff_naive:.6f} (FAILURE)")
    
    # 4. NeuroGit Merge (Alignment + Merge)
    print("\n[4] Attempting NeuroGit Merge (Align -> Merge)...")
    
    # Step A: Get Activations for Calibration
    print("    -> Running calibration pass...")
    acts_a = get_activations(model_a, data)
    acts_b = get_activations(model_b, data)
    
    # Step B: Find Permutation
    print("    -> Calculating optimal permutation (Hungarian Algorithm)...")
    # We only permuted layer 1's output (which is layer 2's input)
    # acts['layer1'] corresponds to the output of layer 1
    perm_indices = find_permutation(acts_a['layer1'], acts_b['layer1'])
    
    # Step C: Apply Permutation to Model B
    print("    -> Aligning Model B to Model A...")
    model_b_aligned = copy.deepcopy(model_b)
    
    # Apply to Layer 1 (Output permutation)
    # And Layer 2 (Input permutation)
    # In this simple case, we know the structure. In a real CLI, we'd traverse the graph.
    apply_permutation_to_layer(model_b_aligned.layer1, perm_indices, next_permutation=None)
    apply_permutation_to_layer(model_b_aligned.layer2, permutation=None, next_permutation=perm_indices)
    
    # Step D: Merge
    model_neurogit = merge_models(copy.deepcopy(model_a), model_b_aligned, alpha=0.5)
    
    out_neurogit = model_neurogit(data)
    diff_neurogit = torch.norm(out_a - out_neurogit).item()
    print(f"    -> NeuroGit Merge Output Difference: {diff_neurogit:.6f} (SUCCESS)")
    
    if diff_neurogit < 1e-5:
        print("\n✅ SUCCESS: NeuroGit successfully reconstructed the original model from a permuted copy!")
    else:
        print("\n❌ FAILURE: Alignment failed.")

if __name__ == "__main__":
    run_demo()
