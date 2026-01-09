"""
Point Transformer v3 (PTv3) for Sulcus Acusticus Segmentation.
Optimized for NVIDIA Hopper (H100) Architecture.

This script implements a high-performance segmentation pipeline for
anatomical point cloud data.
"""

# ==============================================================================
# --- 0. CONFIGURATION & ENVIRONMENT SETUP ---
# ==============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import numpy as np
import trimesh  # For mesh loading and geometric processing
import glob
import os
import datetime
import time
import matplotlib.pyplot as plt
import pandas as pd
from scipy.spatial import cKDTree

# HARDWARE ACCELERATION (H100 / Hopper Optimization)

# Enable TensorFloat-32 (TF32) on matmuls and cuDNN to leverage H100 Tensor Cores.
# This provides significant speedup (up to 10x-20x) with minimal precision loss.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# HYPERPARAMETERS & CONFIGURATION

# Point cloud resolution: H100 VRAM allows for high-density sampling
NUM_POINTS = 32768
# Batch size: Adjusted for H100 80GB/96GB memory footprint
BATCH_SIZE = 8
EPOCHS = 1000
NUM_CLASSES = 2  # Binary Segmentation: Background vs. Sulcus

# Path Configuration
DATA_DIR = "./data"
RESULTS_DIR = "./results"
VAL_SPLIT = 0.2

# ENVIRONMENT INITIALIZATION

# Device runtime selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    print(f"🖥️ Hardware Acceleration: {torch.cuda.get_device_name(0)}")
    print(
        f"📊 Allocated VRAM for this run: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    )
else:
    print("⚠️ WARNING: CUDA not detected. Running on CPU.")

# Experiment Tracking: Create unique directory for each run
timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
OUTPUT_DIR = os.path.join(RESULTS_DIR, f"run_{timestamp}_ptv3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"🚀 H100 Optimized Script Initialized. Results will be saved in: {OUTPUT_DIR}")

# ==============================================================================
# --- 1. UTLITY MODULES & DATA PREPROCESSING ---
# ==============================================================================

"""
Utility functions for point cloud normalization and dataset preprocessing.
Includes a caching mechanism to avoid redundant KDTree computations.
"""


def normalize_point_cloud(points):
    """
    Applies standard unit-sphere normalization to a point cloud.

    Args:
        points (np.ndarray): Input points of shape (N, 3).

    Returns:
        np.ndarray: Zero-mean centered and scaled points within [-1, 1] range.
    """
    # Zero-mean centering (Translation invariance)
    centroid = np.mean(points, axis=0)
    points = points - centroid

    # Unit sphere scaling (Scale invariance)
    m = np.max(np.sqrt(np.sum(points**2, axis=1)))

    # Safety check for degenerate point clouds or empty meshes
    if m < 1e-6:
        print("⚠️ Warning: Empty or collapsed point cloud detected.")
        return points
    points = points / m
    return points


def precompute_or_load_dataset(
    otoply_dir, sulcus_dir, num_points=16384, cache_dir="./data_cache"
):
    """
    Handles mesh loading, uniform sampling, and automated labeling.
    Implements a persistent cache to bypass expensive KDTree operations during restarts.

    Args:
        otoply_dir (str): Directory containing the full bone .ply files.
        sulcus_dir (str): Directory containing the ground-truth sulcus .ply files.
        num_points (int): Number of points to sample per mesh.
        cache_dir (str): Directory where .npy cache files are stored.

    Returns:
        tuple: (all_points, all_labels) as NumPy arrays.
    """

    os.makedirs(cache_dir, exist_ok=True)

    # Persistence pathing based on sampling resolution
    cache_file_points = os.path.join(cache_dir, f"all_points_{num_points}.npy")
    cache_file_labels = os.path.join(cache_dir, f"all_labels_{num_points}.npy")

    # Fast-path: Load precomputed data if available
    if os.path.exists(cache_file_points) and os.path.exists(cache_file_labels):
        print(f"⚡ Loading precomputed dataset from cache: {cache_dir}")
        return np.load(cache_file_points), np.load(cache_file_labels)

    print(
        "🛠️ Cache not found. Beginning spatial indexing and sampling (this may take several minutes)..."
    )

    # Collect and sort file paths to ensure consistent indexing
    train_files = sorted(glob.glob(os.path.join(otoply_dir, "*.ply")))
    sulcus_files = sorted(glob.glob(os.path.join(sulcus_dir, "*.ply")))

    if len(train_files) == 0:
        raise ValueError(f"No .ply files found in {otoply_dir}")

    all_points = []
    all_labels = []

    for i in range(len(train_files)):
        try:
            # Load raw meshes
            mesh_oto = trimesh.load(train_files[i])
            mesh_sul = trimesh.load(sulcus_files[i])

            # Surface sampling: Sampling points uniformly across the mesh surface
            pts_oto = mesh_oto.sample(num_points)
            pts_sul_ref = mesh_sul.sample(num_points)

            # Spatial Labeling via KDTree
            # We determine the label by calculating the proximity of each 'otolith' point
            # to the reference 'sulcus' mesh.
            tree = cKDTree(pts_sul_ref)
            distances, _ = tree.query(pts_oto)

            # Dynamic Heuristic Thresholding:
            # Instead of a fixed radius, we calculate the local density (mean resolution)
            # of the sulcus mesh to define a proportional "closeness" threshold.
            tree_internal = cKDTree(pts_sul_ref)
            dists_int, _ = tree_internal.query(pts_sul_ref, k=2)
            mean_resolution = np.mean(dists_int[:, 1])

            # Heuristic: 3x the average distance between points is a robust proximity boundary
            threshold = mean_resolution * 3.0

            # Generate binary labels (0: Background, 1: Sulcus)
            labels = (distances < threshold).astype(np.int64)

            all_points.append(pts_oto)
            all_labels.append(labels)

            if i % 10 == 0:
                print(
                    f"   Processed {i}/{len(train_files)}: {os.path.basename(train_files[i])}"
                )

        except Exception as e:
            print(f"⚠️ Error processing {train_files[i]}: {e}")
            continue

    # Convert to high-performance NumPy arrays
    # Float32 is preferred for GPU memory alignment, Int64 for PyTorch Loss functions
    all_points = np.array(all_points, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)

    # Persist to disk
    print("💾 Saving processed dataset to cache...")
    np.save(cache_file_points, all_points)
    np.save(cache_file_labels, all_labels)

    return all_points, all_labels


# ==============================================================================
# --- 2. Dataset et DataLoader PyTorch ---
# ==============================================================================

"""
Data Pipeline: Implements custom Dataset logic with geometric augmentations 
and optimized DataLoaders for high-throughput GPU training.
"""


class PointCloudDataset(Dataset):
    """
    Custom Dataset for anatomical point cloud segmentation.

    Attributes:
        points (np.ndarray): Shape (N_samples, N_points, 3).
        labels (np.ndarray): Shape (N_samples, N_points).
        is_training (bool): Enables/disables data augmentation.
    """

    def __init__(self, points, labels, is_training=True, transform=None):
        self.points = points
        self.labels = labels
        self.is_training = is_training

    def __len__(self):
        return len(self.points)

    def __getitem__(self, idx):
        # Deep copy to prevent accidental mutation of the cached arrays
        point_cloud = self.points[idx].copy().astype(np.float32)
        label = self.labels[idx].astype(np.int64)

        # Systematic normalization to ensure data consistency
        point_cloud = normalize_point_cloud(point_cloud)

        # Apply geometric transformations during training
        if self.is_training:
            point_cloud = self._augment(point_cloud)

        # Conversion to Torch Tensors
        # xyz: Input coordinates for PTv3
        # target: Ground truth segmentation labels
        xyz = torch.from_numpy(point_cloud)
        target = torch.from_numpy(label)

        return xyz, target

    def _augment(self, points):
        """
        Applies heavy 3D augmentations to improve model generalization
        and prevent overfitting on anatomical structures.
        """

        # 1. Random SO(3) Rotation
        # Crucial for Point Transformers to learn orientation-invariant features
        theta_x = np.random.uniform(0, 2 * np.pi)
        theta_y = np.random.uniform(0, 2 * np.pi)
        theta_z = np.random.uniform(0, 2 * np.pi)

        # Elemental rotation matrices
        Rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(theta_x), -np.sin(theta_x)],
                [0, np.sin(theta_x), np.cos(theta_x)],
            ]
        )
        Ry = np.array(
            [
                [np.cos(theta_y), 0, np.sin(theta_y)],
                [0, 1, 0],
                [-np.sin(theta_y), 0, np.cos(theta_y)],
            ]
        )
        Rz = np.array(
            [
                [np.cos(theta_z), -np.sin(theta_z), 0],
                [np.sin(theta_z), np.cos(theta_z), 0],
                [0, 0, 1],
            ]
        )

        # Combined Rotation Matrix: R = Rz * Ry * Rx
        R_matrix = Rz @ Ry @ Rx
        points = points @ R_matrix.T

        # 2. Random Scaling
        # Simulates biological variation in structure size (+/- 15%)
        scale = np.random.uniform(0.85, 1.15)
        points *= scale

        # 3. Random Translation (Shift)
        # Small centroid displacement to improve localization robustness
        shift = np.random.uniform(-0.1, 0.1, size=(1, 3))
        points += shift

        # 4. Point Jittering
        # Adds fine-grained Gaussian noise to simulate sensor/sampling artifacts
        noise = np.random.normal(0, 0.002, size=points.shape)
        points += noise

        return points.astype(np.float32)


def get_data_loaders(points, labels, batch_size, val_split=0.2):
    """
    Splits data and creates DataLoaders optimized for NVIDIA H100.

    Args:
        points (np.ndarray): Full dataset points.
        labels (np.ndarray): Full dataset labels.
        batch_size (int): Training batch size.
        val_split (float): Ratio of data used for validation.

    Returns:
        tuple: (train_loader, val_loader)
    """

    dataset_size = len(points)
    indices = list(range(dataset_size))
    split = int(np.floor(val_split * dataset_size))

    # Shuffle for random sampling
    np.random.seed(42)
    np.random.shuffle(indices)

    train_indices, val_indices = indices[split:], indices[:split]

    # Explicit subsetting for better debugging visibility
    train_points, train_labels = points[train_indices], labels[train_indices]
    val_points, val_labels = points[val_indices], labels[val_indices]

    train_dataset = PointCloudDataset(train_points, train_labels, is_training=True)
    val_dataset = PointCloudDataset(val_points, val_labels, is_training=False)

    # --------------------------------------------------------------------------
    # H100 DATA PIPELINE OPTIMIZATION
    # --------------------------------------------------------------------------
    # pin_memory=True: Speeds up Host-to-Device (CPU to GPU) transfers.
    # drop_last=True: Ensures stable batch statistics during training.
    # num_workers: Suggesting 4-8 for optimal throughput on Hopper architectures.
    # --------------------------------------------------------------------------
    num_workers = 1

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    print(
        f"📦 DataLoaders ready: {len(train_indices)} train samples, {len(val_indices)} val. (Batch: {batch_size})"
    )
    return train_loader, val_loader


# ==============================================================================
# --- 3. POINT TRANSFORMER MODEL (H100 OPTIMIZED) ---
# ==============================================================================

"""
Point Transformer v3 Architecture for Segmentation.
Optimized for high-memory GPUs (H100) using a hybrid approach:
- Local k-NN Attention for geometric feature extraction.
- Global FlashAttention for long-range spatial context.
"""


def index_points(points, idx):
    """
    Utility function to gather features from neighbor indices.

    Args:
        points (torch.Tensor): Input cloud [B, N, C]
        idx (torch.Tensor): Neighbor indices [B, N, k]
    Returns:
        torch.Tensor: Gathered neighbor features [B, N, k, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = (
        torch.arange(B, dtype=torch.long, device=device)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    new_points = points[batch_indices, idx, :]
    return new_points


def query_knn(xyz, k):
    """
    Fast k-Nearest Neighbors search using brute-force distance matrix.
    Highly parallelized for NVIDIA Tensor Cores.
    """
    dist = torch.cdist(xyz, xyz)
    _, idx = dist.topk(k=k, dim=-1, largest=False)
    return idx


class PointTransformerLayer(nn.Module):
    """
    Hybrid Transformer Layer capable of Local or Global attention.
    """

    def __init__(self, dim, num_heads=8, k=16, use_local=True):
        super().__init__()
        self.use_local = use_local
        self.k = k
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        if use_local:
            # Relative Positional Encoding (RPE) for local geometry
            self.pos_encoding = nn.Sequential(
                nn.Linear(3, dim), nn.ReLU(), nn.Linear(dim, dim)
            )

    def forward(self, x, xyz):
        B, N, C = x.shape

        if self.use_local:
            # --- LOCAL VECTOR ATTENTION ---
            # 1. Neighbor Grouping
            k_idx = query_knn(xyz, self.k)
            knn_x = index_points(x, k_idx)  # Neighbor features [B, N, k, C]
            knn_xyz = index_points(xyz, k_idx)  # Neighbor coords [B, N, k, 3]

            # 2. Inject Local Geometry
            local_xyz = knn_xyz - xyz.unsqueeze(2)  # Centering neighbors
            pos_enc = self.pos_encoding(local_xyz)
            knn_x = knn_x + pos_enc

            # 3. Multi-Head Attention Preparation
            qkv = self.qkv(knn_x)
            # [3, B, N, Heads, k, D]
            qkv = qkv.reshape(B, N, self.k, 3, self.num_heads, self.head_dim)

            qkv = qkv.permute(3, 0, 1, 4, 2, 5)
            q, k_v, v = qkv[0], qkv[1], qkv[2]

            # 4. Manual Scaled Dot-Product Attention
            # [B, N, Heads, k, k] attention map
            attn_scores = (q @ k_v.transpose(-2, -1)) * self.scale
            attn_probs = F.softmax(attn_scores, dim=-1)  # [B, N, Heads, k, k]

            # Weighted Sum & Reshape back to feature dimension
            out = attn_probs @ v
            out = out.permute(0, 1, 3, 2, 4).reshape(B, N, self.k, C)

            # 5. Local Aggregation (Max Pooling over k neighbors)
            x_out = out.max(dim=2)[0]  # [B, N, C]

        else:
            # --- GLOBAL ATTENTION (FlashAttention Optimized) ---
            # Ideal for H100: Uses F.scaled_dot_product_attention for memory efficiency
            qkv = (
                self.qkv(x)
                .reshape(B, N, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]

            # This call invokes FlashAttention-2 kernels on Hopper GPUs
            x_out = F.scaled_dot_product_attention(q, k, v)
            x_out = x_out.transpose(1, 2).reshape(B, N, C)

        return self.proj(x_out)


class SulcusSegmentationModel(nn.Module):
    """
    Main Segmentation Network combining residual Point Transformer blocks.
    """

    def __init__(self, num_points, num_classes):
        super().__init__()
        self.dim = 128
        self.k = 24

        # Initial geometry embedding
        self.fc1 = nn.Sequential(
            nn.Linear(3, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, self.dim)
        )

        # Stacking Transformer Layers (Local -> Global)
        self.layer1 = PointTransformerLayer(self.dim, k=self.k, use_local=True)
        self.layer2 = PointTransformerLayer(self.dim, k=self.k, use_local=True)
        self.layer3 = PointTransformerLayer(self.dim, use_local=False)

        # Output head: maps latent features to class logits
        self.seg_head = nn.Sequential(
            nn.Linear(self.dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, labels=None):
        xyz = x.clone()  # Keep original coordinates for spatial indexing
        x = self.fc1(x)

        # Residual Blocks
        x = x + self.layer1(x, xyz)
        x = x + self.layer2(x, xyz)
        x = x + self.layer3(x, xyz)

        logits = self.seg_head(x)
        # Transpose to [B, Classes, N] for standard CrossEntropyLoss compatibility
        return logits.transpose(1, 2)


# ==============================================================================
# --- 4. LOSS FUNCTIONS (STABILITY & IMBALANCE HANDLING) ---
# ==============================================================================

"""
Loss functions optimized for highly imbalanced segmentation tasks.
Combining Focal Loss for point-wise difficulty and Dice Loss for structural overlap.
"""


class FocalLoss(nn.Module):
    """
    Implementation of Focal Loss to address extreme class imbalance.
    Reduces the loss contribution from easy-to-classify background points
    and focuses on hard-to-detect sulcus regions.
    """

    def __init__(self, gamma=2.0, alpha=None):
        """
        Args:
            gamma (float): Focusing parameter. Higher values reduce the loss
                           contribution of easy samples.
            alpha (Tensor/list/float): Class weights. Vital for Background vs. Sulcus.
        """

        super().__init__()
        self.gamma = gamma

        # Handle alpha weighting for class balancing
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([1 - alpha, alpha])
        elif isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        else:
            self.alpha = alpha  # Expected to be a pre-configured Tensor

    def forward(self, logits, targets):
        """
        Args:
            logits (torch.Tensor): Output from model [Batch, Classes, Num_Points].
            targets (torch.Tensor): Ground truth indices [Batch, Num_Points].
        """

        # Ensure alpha weight tensor is on the same device as the model output
        if self.alpha is not None and self.alpha.device != logits.device:
            self.alpha = self.alpha.to(logits.device)

        # 1. Compute standard Cross Entropy without reduction to maintain point-wise loss
        # F.cross_entropy internally applies log_softmax for numerical stability.
        ce_loss = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)

        # 2. Extract p_t (the probability of the true class)
        # Using the log-space identity: pt = exp(-ce_loss)
        pt = torch.exp(-ce_loss)

        # 3. Apply Focal term: (1 - pt)^gamma
        # This modulates the loss such that well-classified points contribute nearly zero.
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()


class DiceLoss(nn.Module):
    """
    Implements Dice Loss to maximize the overlap between predicted and
    ground-truth masks. Highly effective for maintaining topological consistency.
    """

    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        Args:
            logits: Predicted class scores [B, C, N].
            targets: Target labels [B, N].
        """

        # Convert logits to class probabilities via Softmax
        probs = F.softmax(logits, dim=1)

        # Isolate the Sulcus class (Class 1)
        pred_sulcus = probs[:, 1, :]
        target_sulcus = (targets == 1).float()

        # Compute Intersection and Union for the Dice Coefficient
        intersection = (pred_sulcus * target_sulcus).sum(dim=1)
        union = pred_sulcus.sum(dim=1) + target_sulcus.sum(dim=1)

        # Calculate Dice score (smoothness prevents division by zero)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        # Minimize (1 - Dice) to maximize the structural overlap
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Multi-objective Loss Function:
    Total Loss = FocalLoss (point-level accuracy) + DiceLoss (structural overlap).
    """

    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.focal = FocalLoss(gamma=gamma, alpha=alpha)
        self.dice = DiceLoss()

    def forward(self, outputs, labels):
        # Weighted sum could be applied here if one loss dominates
        return self.focal(outputs, labels) + self.dice(outputs, labels)


# ==============================================================================
# --- 5. TRAINING UTILITIES & PERFORMANCE OPTIMIZATION ---
# ==============================================================================

"""
Training and Evaluation Utilities.
Optimized for NVIDIA H100 using Automatic Mixed Precision (AMP) with BFloat16.
"""


def compute_iou(logits, labels, num_classes=2):
    """
    Computes Intersection over Union (IoU) per class.

    Args:
        logits (torch.Tensor): Model output [B, C, N].
        labels (torch.Tensor): Ground truth [B, N].
        num_classes (int): Number of segmentation classes.

    Returns:
        tuple: (mean_iou, sulcus_iou)
    """

    # Convert logits to class predictions
    preds = torch.argmax(logits, dim=1)  # Shape: [B, N]

    iou_list = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls

        # Intersection: True Positives
        # Union: (True Positives + False Positives + False Negatives)
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()

        if union == 0:
            # Handle cases where the class is completely absent from the batch
            iou_list.append(float("nan"))
        else:
            iou_list.append((intersection / union).item())

    # Return Mean IoU across all classes and specific IoU for the Sulcus (Class 1)
    return np.nanmean(iou_list), iou_list[1]


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, scaler=None):
    """
    Executes one training epoch with hardware-specific optimizations.
    """

    model.train()
    total_loss = 0
    total_iou_sulcus = 0
    count = 0

    for i, (points, labels) in enumerate(dataloader):
        # Move data to GPU (Non-blocking=True would be even faster if combined with pinned memory)
        points, labels = (
            points.to(device),
            labels.to(device),
        )

        # ----------------------------------------------------------------------
        # H100 OPTIMIZATION: GRADIENT RESET
        # Using set_to_none=True avoids a 'memset' operation, speeding up training.
        # ----------------------------------------------------------------------
        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------------------------
        # H100 OPTIMIZATION: BFloat16 MIXED PRECISION
        # Hopper GPUs excel at BF16. It provides Float32 dynamic range at
        # half the memory footprint and significantly higher throughput.
        # ----------------------------------------------------------------------
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            # Forward pass: model expects [B, N, 3], outputs [B, C, N]
            outputs = model(points)
            loss = loss_fn(outputs, labels)

        # Backward pass
        if scaler is not None:
            # Note: Scaler is optional for BF16 but included for pipeline flexibility
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        # Monitoring Metrics
        with torch.no_grad():
            _, sulcus_iou = compute_iou(outputs, labels)
            total_iou_sulcus += sulcus_iou
            count += 1

        if (i + 1) % 10 == 0:
            print(
                f"  Batch {i + 1}/{len(dataloader)} | Loss: {loss.item():.4f} | Sulcus IoU: {sulcus_iou:.2%}"
            )

    avg_loss = total_loss / len(dataloader)
    avg_sulcus_iou = total_iou_sulcus / count

    print(
        f"📈 Train Epoch Summary -> Loss: {avg_loss:.4f} | Sulcus IoU: {avg_sulcus_iou:.2%}"
    )
    return avg_loss, avg_sulcus_iou


def evaluate(model, dataloader, loss_fn, device):
    """
    Evaluates model performance on the validation set.
    """

    model.eval()
    total_loss = 0
    total_iou_sulcus = 0
    total_miou = 0
    count = 0

    with torch.no_grad():
        for points, labels in dataloader:
            points, labels = points.to(device), labels.to(device)

            # Performance consistency: Use autocast even during evaluation
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(points)
                loss = loss_fn(outputs, labels)

            total_loss += loss.item()

            # Compute Class-wise and Mean IoU
            miou, sulcus_iou = compute_iou(outputs, labels)
            total_iou_sulcus += sulcus_iou
            total_miou += miou
            count += 1

    avg_loss = total_loss / len(dataloader)
    avg_sulcus_iou = total_iou_sulcus / count
    avg_miou = total_miou / count

    print(
        f"🔍 Validation Summary -> Loss: {avg_loss:.4f} | mIoU: {avg_miou:.2%} | 🐟 Sulcus IoU: {avg_sulcus_iou:.2%}"
    )

    return avg_loss, avg_sulcus_iou


# ==============================================================================
# --- 6. MAIN EXECUTION PIPELINE ---
# ==============================================================================

if __name__ == "__main__":
    # --------------------------------------------------------------------------
    # DATA & LOGGING CONFIGURATION
    # --------------------------------------------------------------------------
    # Mapping specific directories for the H100 environment
    OTOPLY = os.path.join(DATA_DIR, "ply_mul_bar")
    SULCUS = os.path.join(DATA_DIR, "sulcus")
    CSV_LOG_FILE = os.path.join(OUTPUT_DIR, "training_log.csv")

    # --- A. DATA LOADING (Optimized Persistent Cache) ---
    print("⏳ Loading dataset (checking for precomputed cache)...")
    # Utilizing the utility from Block 1 to bypass slow KDTree labeling
    all_points_np, all_labels_np = precompute_or_load_dataset(
        OTOPLY, SULCUS, num_points=NUM_POINTS
    )

    # --- B. PIPELINE INITIALIZATION ---
    # Normalization and heavy SO(3) augmentations are performed on-the-fly
    # to maximize CPU/GPU parallelism and minimize RAM footprint.
    train_loader, val_loader = get_data_loaders(
        all_points_np, all_labels_np, batch_size=BATCH_SIZE, val_split=VAL_SPLIT
    )

    # --- C. MODEL SETUP & COMPILATION ---
    print(f"🔧 Initializing Point Transformer v3 on {DEVICE}...")
    model = SulcusSegmentationModel(num_points=NUM_POINTS, num_classes=2).to(DEVICE)

    # --------------------------------------------------------------------------
    # ULTRA OPTIMIZATION: TORCH.COMPILE
    # Analyzes the model graph to fuse CUDA kernels.
    # On H100, this typically yields a 25-30% throughput increase for PTv3.
    # --------------------------------------------------------------------------
    # try:
    #     print("🚀 Compiling model with TorchDynamo (Inductor backend)...")
    #     model = torch.compile(model)
    # except Exception as e:
    #     print(f"⚠️ torch.compile not available or failed: {e}. Proceeding in Eager mode.")

    # --- D. OPTIMIZATION STRATEGY ---
    # AdamW: Decoupled weight decay for better transformer convergence
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

    # Cosine Annealing: Gradually reduces LR to fine-tune the weights near convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6
    )

    # Loss Configuration: Balanced alpha to mitigate False Positives
    # [0.35, 0.65] provides a conservative bias toward Sulcus detection
    criterion = CombinedLoss(gamma=2.0, alpha=[0.35, 0.65]).to(DEVICE)

    # --- E. TRAINING LOOP & CHECKPOINTING ---
    best_sulcus_iou = 0.0
    history = []

    print(f"🔥 Starting training for {EPOCHS} epochs...")
    start_time = time.time()

    for epoch in range(EPOCHS):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} | LR: {current_lr:.6f} ---")

        # Training Phase
        train_loss, train_iou = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE
        )

        # Validation Phase
        val_loss, val_iou = evaluate(model, val_loader, criterion, DEVICE)

        # Learning Rate Scheduling
        scheduler.step()

        # Telemetry Logging
        epoch_stats = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_sulcus_iou": train_iou,
            "val_loss": val_loss,
            "val_sulcus_iou": val_iou,
            "lr": current_lr,
        }
        history.append(epoch_stats)

        # Incremental CSV saving to prevent data loss on interruptions
        df_log = pd.DataFrame(history)
        df_log.to_csv(CSV_LOG_FILE, index=False)

        # Model Checkpointing based on Sulcus IoU (Primary Metric)
        if val_iou > best_sulcus_iou:
            print(
                f"💾 New Performance Record! (Sulcus IoU: {best_sulcus_iou:.2%} -> {val_iou:.2%})"
            )
            best_sulcus_iou = val_iou
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))

        # Time management / ETA calculation
        elapsed = time.time() - start_time
        avg_time_per_epoch = elapsed / (epoch + 1)
        remaining = avg_time_per_epoch * (EPOCHS - (epoch + 1))
        print(
            f"⏱️ Elapsed: {datetime.timedelta(seconds=int(elapsed))} | Remaining: {datetime.timedelta(seconds=int(remaining))}"
        )

    # --- F. POST-TRAINING ANALYSIS & VIZ ---
    print("\n✅ Training Complete. Generating diagnostics...")

    # 1. Performance Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(df_log["train_loss"], label="Train Loss")
    plt.plot(df_log["val_loss"], label="Val Loss")
    plt.title("Focal-Dice Loss Curve")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(df_log["train_sulcus_iou"], label="Train Sulcus IoU")
    plt.plot(df_log["val_sulcus_iou"], label="Val Sulcus IoU")
    plt.title("Sulcus IoU Evolution")
    plt.xlabel("Epoch")
    plt.legend()

    plt.savefig(os.path.join(OUTPUT_DIR, "training_metrics.png"))
    print(f"📊 Graphics saved in {OUTPUT_DIR}")

    # 2. 3D Qualitative Evaluation (Error Analysis)
    # Reloading the best weight configuration
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pth")))
    model.eval()

    viz_dir = os.path.join(OUTPUT_DIR, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)

    with torch.no_grad():
        val_iter = iter(val_loader)
        batch_points, batch_labels = next(val_iter)  # (B, N, 3), (B, N)
        batch_points = batch_points.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(batch_points)
            preds = torch.argmax(logits, dim=1)  # (B, N)

        # Generate color-coded point clouds for error analysis
        for i in range(min(5, len(batch_points))):
            pts = batch_points[i].cpu().numpy()
            gt = batch_labels[i].numpy()
            pred = preds[i].cpu().numpy()

            # Error Visualization Logic:
            # - Green: True Positive (Correct Sulcus)
            # - Red: False Positive (Incorrect Sulcus)
            # - Blue: False Negative (Missed Sulcus)
            # - Grey: Background (default)
            colors = np.full(pts.shape, 200, dtype=np.uint8)
            tp = (gt == 1) & (pred == 1)  # True Positive
            fp = (gt == 0) & (pred == 1)  # False Positive
            fn = (gt == 1) & (pred == 0)  # False Negative

            colors[tp] = [0, 255, 0]  # Green
            colors[fp] = [255, 0, 0]  # Red
            colors[fn] = [0, 0, 255]  # Blue

            # Save ply
            cloud = trimesh.PointCloud(pts, colors=colors)
            cloud.export(os.path.join(viz_dir, f"val_sample_{i}_analysis.ply"))

    print(f"🏆 Pipeline execution successful. Results saved to: {OUTPUT_DIR}")
