# This file was written by Max Bullach with assistance from GitHub Copilot.

# src/metrics/geometric.py
import sys
import os
import numpy as np
import torch
from scipy.spatial.distance import cdist, directed_hausdorff
from scipy.optimize import linear_sum_assignment

# Dynamically add src/external/apml to sys.path
try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # geometric.py is in src/metrics/, so we go up two levels to src/
    # then into external/apml/src
    apml_path = os.path.join(current_dir, '..', 'external', 'apml', 'src')
    if apml_path not in sys.path:
        sys.path.append(apml_path)
    
    from loss.apml_loss import AdaptiveProbabilisticMatchingLoss as APML # type: ignore
except ImportError:
    APML = None
except Exception as e:
    print(f"Error importing APML: {e}")
    APML = None

def to_tensor(p):
    """Converts a (N,3) Numpy array to a (1, N, 3) Float Tensor."""
    return torch.from_numpy(p).float().unsqueeze(0)

def to_numpy(p):
    """Converts a Tensor back to a (N,3) Numpy array."""
    return p.squeeze(0).cpu().numpy()

def compute_apml(p1, p2):
    """
    Calculates APML loss between two point clouds.
    Input: p1, p2 are (N, 3) numpy arrays.
    """
    if APML is None:
        raise ImportError("APML module could not be imported.")
        
    t1 = to_tensor(p1)
    t2 = to_tensor(p2)
    
    # Get the number of points (N)
    num_points = p1.shape[0]
    
    loss_fn = APML(min_softmax_value=0.8)
    
    with torch.no_grad():
        # This returns the SUM of matching costs
        loss = loss_fn(t1, t2)
        
    # Normalize by N to get the average distance per point
    return float(loss.item()) / num_points

def apml_torch(p1, p2):
    """
    Batched APML using PyTorch.
    p1: (B, N, 3)
    p2: (B, M, 3)
    Returns: (B,) tensor
    """
    if APML is None:
         raise ImportError("APML module not found")
    
    # Get number of points (assuming p1 and p2 have same N for matching)
    B, N, _ = p1.shape
    
    loss_fn = APML(min_softmax_value=0.8)
    
    losses = []
    for i in range(B):
        # inputs must be (1, N, 3)
        l = loss_fn(p1[i:i+1], p2[i:i+1])
        losses.append(l)
        
    # Stack into (B,) tensor
    total_losses = torch.stack(losses).view(-1)
    
    # Normalize by N
    return total_losses / N


def chamfer_distance(p1, p2):
    """
    Calculates symmetric Chamfer Distance.
    Mean distance from each point in p1 to nearest in p2, plus vice versa.
    """
    # Calculate all pairwise distances
    dist_matrix = cdist(p1, p2, 'euclidean')
    
    # Min dist from p1 to p2
    dist_p1_to_p2 = np.min(dist_matrix, axis=1)
    # Min dist from p2 to p1
    dist_p2_to_p1 = np.min(dist_matrix, axis=0)
    
    return np.mean(dist_p1_to_p2) + np.mean(dist_p2_to_p1)

def sinkhorn_emd(p1, p2, epsilon=0.05, iter=50):
    """
    Approximate Earth Mover's Distance using Sinkhorn iterations.
    p1, p2: (B, N, 3) Tensors (Batched Point Clouds)
    """
    B, N, D = p1.shape
    
    # 1. Compute pairwise distance
    # shape: (B, N, N)
    # Use p=2 (Euclidean) for standard EMD (W1). 
    dist = torch.cdist(p1, p2, p=2)
    
    # 2. Optimal Transport Kernel
    # Log-domain stability check: if epsilon is very small, this can underflow.
    K = torch.exp(-dist / epsilon)
    
    # 3. Initialize dual vectors
    # We initiate v with 1s; u is overwritten in the first loop anyway.
    v = torch.ones((B, N), dtype=p1.dtype, device=p1.device)
    
    # 4. Sinkhorn Iterations
    # We aim for row/col sums of 1/N (probability mass), 
    # but standard sinkhorn updates targets sums of 1. 
    # We will just divide the final cost by N later.
    for _ in range(iter):
        # u update: Match row marginals
        u = 1.0 / (K @ v.unsqueeze(-1)).squeeze(-1)
        
        # v update: Match col marginals
        v = 1.0 / (K.transpose(1, 2) @ u.unsqueeze(-1)).squeeze(-1)
        
    # 5. Compute Cost
    # Transport plan P = diag(u) * K * diag(v)
    # The current P has row sums = 1 (Total mass = N)
    transport_plan = u.unsqueeze(-1) * K * v.unsqueeze(-2)
    
    # Cost = sum(P * dist)
    cost = (transport_plan * dist).sum(dim=(1, 2))
    
    # Normalize cost by N to treat these as probability distributions (mass=1)
    return cost / N

def earth_movers_distance(p1, p2):
    """
    Wrapper for single samples.
    Input: p1, p2 are (N, 3) numpy arrays or tensors.
    """
    # Ensure inputs are tensors
    if not isinstance(p1, torch.Tensor):
        p1 = torch.tensor(p1, dtype=torch.float32)
    if not isinstance(p2, torch.Tensor):
        p2 = torch.tensor(p2, dtype=torch.float32)
        
    # Add Batch Dimension (1, N, 3)
    t1 = p1.unsqueeze(0)
    t2 = p2.unsqueeze(0)
    
    cost = sinkhorn_emd(t1, t2)
    
    return float(cost.item())

def compute_hausdorff_distance(u, v):
    """
    Compute the Symmetric Hausdorff Distance between two point clouds.
    u, v: (N, 3) arrays
    """
    # directed_hausdorff returns (dist, index_u, index_v)
    d1 = directed_hausdorff(u, v)[0]
    d2 = directed_hausdorff(v, u)[0]
    return max(d1, d2)

def chamfer_distance_torch(p1, p2):
    """
    Batched Chamfer Distance using PyTorch.
    p1: (B, N, 3) or (N, 3)
    p2: (B, M, 3) or (M, 3)
    Returns: (B,) tensor of distances
    """
    if p1.dim() == 2: p1 = p1.unsqueeze(0)
    if p2.dim() == 2: p2 = p2.unsqueeze(0)
    
    # calc dist matrix (B, N, M)
    dist = torch.cdist(p1, p2) # Euclidean distance
    
    # min dist from p1 to p2 (B, N)
    min_dist_p1, _ = torch.min(dist, dim=2)
    
    # min dist from p2 to p1 (B, M)
    min_dist_p2, _ = torch.min(dist, dim=1)
    
    # mean over points --> (B,)
    term1 = torch.mean(min_dist_p1, dim=1)
    term2 = torch.mean(min_dist_p2, dim=1)
    
    return term1 + term2

def hausdorff_distance_torch(p1, p2):
    """
    Batched Symmetric Hausdorff Distance using PyTorch.
    p1: (B, N, 3)
    p2: (B, M, 3)
    Returns: (B,) tensor
    """
    if p1.dim() == 2: p1 = p1.unsqueeze(0)
    if p2.dim() == 2: p2 = p2.unsqueeze(0)
    
    dist = torch.cdist(p1, p2) # (B, N, M)
    
    # Directed p1 -> p2: max of min distances
    min_d1, _ = torch.min(dist, dim=2) # (B, N)
    d1, _ = torch.max(min_d1, dim=1)   # (B,)
    
    # Directed p2 -> p1
    min_d2, _ = torch.min(dist, dim=1) # (B, M)
    d2, _ = torch.max(min_d2, dim=1)   # (B,)
    
    return torch.max(d1, d2)

METRIC_REGISTRY = {
    "chamfer": chamfer_distance,
    "emd": earth_movers_distance,
    "hausdorff": compute_hausdorff_distance,
    "apml": compute_apml
}