import torch
import numpy as np
from scipy.optimize import linear_sum_assignment

def compute_correlation_matrix(activations_a: torch.Tensor, activations_b: torch.Tensor) -> np.ndarray:
    """
    Computes the correlation matrix between the activations of two layers.
    activations_a: (num_samples, num_neurons_a)
    activations_b: (num_samples, num_neurons_b)
    Returns: (num_neurons_a, num_neurons_b) cost matrix (negative correlation)
    """
    # Normalize activations to have zero mean and unit variance
    a_centered = activations_a - activations_a.mean(dim=0, keepdim=True)
    b_centered = activations_b - activations_b.mean(dim=0, keepdim=True)
    
    a_norm = a_centered / (a_centered.norm(dim=0, keepdim=True) + 1e-8)
    b_norm = b_centered / (b_centered.norm(dim=0, keepdim=True) + 1e-8)
    
    # Compute correlation (dot product of normalized vectors)
    # Result: (num_neurons_a, num_neurons_b)
    correlation = torch.mm(a_norm.T, b_norm).cpu().numpy()
    
    # We want to maximize correlation, so we minimize negative correlation
    return -correlation

def find_permutation(activations_a: torch.Tensor, activations_b: torch.Tensor) -> np.ndarray:
    """
    Finds the permutation of neurons in B that best aligns with A.
    Returns: indices such that B[:, indices] is aligned with A.
    """
    cost_matrix = compute_correlation_matrix(activations_a, activations_b)
    
    # linear_sum_assignment solves the min-cost bipartite matching problem
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # col_ind[i] is the index in B that matches row i in A
    # We want to reorder B to match A, so we need the inverse mapping?
    # No, if row 0 matches col 5, it means A[0] ~ B[5].
    # So if we want B_new[0] to be B[5], we need indices such that indices[0] = 5.
    # This is exactly what col_ind provides if row_ind is sorted (0, 1, 2...).
    
    # Ensure row_ind is sorted
    if not np.all(row_ind == np.arange(len(row_ind))):
        # Sort by row index
        sort_idx = np.argsort(row_ind)
        col_ind = col_ind[sort_idx]
        
    return col_ind
