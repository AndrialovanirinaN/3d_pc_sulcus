"""
PointNet++ Architecture for Sulcus Acusticus Segmentation.
Optimized for NVIDIA Hopper (H100) Architecture.

PointNet++ uses hierarchical feature learning through Set Abstraction
and Feature Propagation modules, making it robust for local geometric structures.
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
import trimesh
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

# Explicitly set matmul precision to leverage Tensor Cores efficiently.
torch.set_float32_matmul_precision("high")

# HYPERPARAMETERS & CONFIGURATION

# Point cloud resolution: H100 VRAM allows for high-density sampling
NUM_POINTS = 32768
# Batch size: Adjusted for H100 80GB/96GB memory footprint
BATCH_SIZE = 4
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
PointNet++ Preprocessing Utilities.
Handles isotropic normalization, uniform surface sampling, and distance-based labeling.
"""


def normalize_point_cloud(points):
    """
    Applies standard unit-sphere normalization to the point cloud.
    This ensures translation and scale invariance, which is critical for
    PointNet++'s local grouping layers (Set Abstraction).

    Args:
        points (np.ndarray): Input coordinates of shape (N, 3).

    Returns:
        np.ndarray: Centered and scaled points within the [-1, 1] range.
    """

    # Step 1: Zero-mean centering (Translation Invariance)
    centroid = np.mean(points, axis=0)
    points = points - centroid

    # Step 2: Unit-sphere scaling (Scale Invariance)
    m = np.max(np.sqrt(np.sum(points**2, axis=1)))

    # Safety check for degenerate geometry
    if m < 1e-6:
        print("⚠️ Warning: Empty or zero-radius point cloud detected.")
        return points

    points = points / m

    return points


def precompute_or_load_dataset(
    otoply_dir, sulcus_dir, num_points=16384, cache_dir="./data_cache"
):
    """
    Processes raw .ply files into labeled point clouds.
    Implements a persistent caching system to bypass redundant spatial
    indexing and KDTree computations.

    Args:
        otoply_dir (str): Path to full anatomical meshes.
        sulcus_dir (str): Path to ground-truth sulcus-only meshes.
        num_points (int): Sampling resolution.
        cache_dir (str): Directory for .npy serialized storage.

    Returns:
        tuple: (all_points, all_labels) as high-performance NumPy arrays.
    """
    os.makedirs(cache_dir, exist_ok=True)

    # Persistence pathing
    cache_file_points = os.path.join(cache_dir, f"all_points_{num_points}.npy")
    cache_file_labels = os.path.join(cache_dir, f"all_labels_{num_points}.npy")

    # Fast-load from cache if data was previously processed
    if os.path.exists(cache_file_points) and os.path.exists(cache_file_labels):
        print(f"⚡ Loading precomputed dataset from cache: {cache_dir} ...")
        return np.load(cache_file_points), np.load(cache_file_labels)

    print("🛠️ Cache not found. Sampling meshes and computing labels...")

    train_files = sorted(glob.glob(os.path.join(otoply_dir, "*.ply")))
    sulcus_files = sorted(glob.glob(os.path.join(sulcus_dir, "*.ply")))

    if len(train_files) == 0:
        raise ValueError(f"No .ply files found in {otoply_dir}")

    all_points = []
    all_labels = []

    for i in range(len(train_files)):
        try:
            # Load mesh geometry
            mesh_oto = trimesh.load(train_files[i])
            mesh_sul = trimesh.load(sulcus_files[i])

            # Uniform Surface Sampling
            # We sample N points to ensure consistent input size for PointNet++
            pts_oto = mesh_oto.sample(num_points)
            pts_sul_ref = mesh_sul.sample(num_points)

            # Spatial Labeling Logic:
            # We determine the "Sulcus" label by querying the distance of each
            # point in the main mesh to the nearest point in the sulcus reference.
            tree = cKDTree(pts_sul_ref)
            distances, _ = tree.query(pts_oto)

            # Dynamic Heuristic Thresholding:
            # We compute the local resolution (mean distance between neighbors)
            # of the sulcus to define a proximity boundary that scales with the mesh.
            tree_internal = cKDTree(pts_sul_ref)
            dists_int, _ = tree_internal.query(pts_sul_ref, k=2)
            mean_resolution = np.mean(dists_int[:, 1])

            # Proximity Heuristic: 3x the average point spacing
            threshold = mean_resolution * 3.0

            # Binary Mask: 0 = Background, 1 = Sulcus
            labels = (distances < threshold).astype(np.int64)

            all_points.append(pts_oto)
            all_labels.append(labels)

            if i % 10 == 0:
                print(
                    f"   Processed {i}/{len(train_files)}: {os.path.basename(train_files[i])}"
                )

        except Exception as e:
            print(f"⚠️ Error processing file {train_files[i]}: {e}")
            continue

    # Final conversion to optimized formats
    # Float32 is ideal for H100 GPU compute throughput
    all_points = np.array(all_points, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)

    # Serialize for future use
    print("💾 Saving processed dataset to cache...")
    np.save(cache_file_points, all_points)
    np.save(cache_file_labels, all_labels)

    return all_points, all_labels


# ==============================================================================
# --- 2. PYTORCH DATASET & HIGH-PERFORMANCE DATALOADER ---
# ==============================================================================

"""
Data Pipeline: Implements custom Dataset logic with geometric augmentations 
and optimized DataLoaders for PointNet++ training on H100 hardware.
"""


class PointCloudDataset(Dataset):
    """
    Custom Dataset for anatomical point cloud segmentation.

    Attributes:
        points (np.ndarray): Dataset coordinates, shape (N_samples, N_points, 3).
        labels (np.ndarray): Ground truth labels, shape (N_samples, N_points).
        is_training (bool): Enables stochastic geometric augmentations.
    """

    def __init__(self, points, labels, is_training=True, transform=None):
        self.points = points
        self.labels = labels
        self.is_training = is_training

    def __len__(self):
        return len(self.points)

    def __getitem__(self, idx):
        # Local copy to prevent accidental mutation of the global cache
        point_cloud = self.points[idx].copy().astype(np.float32)
        label = self.labels[idx].astype(np.int64)

        # Enforce unit-sphere normalization for geometric consistency
        point_cloud = normalize_point_cloud(point_cloud)

        # Apply 3D augmentations during the training phase
        if self.is_training:
            point_cloud = self._augment(point_cloud)

        # Cast to Tensors: (N, 3) for coordinates and (N) for labels
        xyz = torch.from_numpy(point_cloud)
        target = torch.from_numpy(label)

        return xyz, target

    def _augment(self, points):
        """
        Applies rigid and non-rigid transformations to improve model robustness.
        Critical for PointNet++ to handle varied anatomical orientations.
        """

        # 1. Random SO(3) Rotation
        # Generates a random rotation matrix to ensure orientation invariance.
        theta_x = np.random.uniform(0, 2 * np.pi)
        theta_y = np.random.uniform(0, 2 * np.pi)
        theta_z = np.random.uniform(0, 2 * np.pi)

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

        # Apply composite rotation matrix: R = Rz * Ry * Rx
        R_matrix = Rz @ Ry @ Rx
        points = points @ R_matrix.T

        # 2. Random Scaling (+/- 15%)
        # Mimics natural variations in anatomical size.
        scale = np.random.uniform(0.85, 1.15)
        points *= scale

        # 3. Random Translation (Shift)
        # Small translation to prevent the model from over-relying on the origin.
        shift = np.random.uniform(-0.1, 0.1, size=(1, 3))
        points += shift

        # 4. Point Jittering (Local Gaussian Noise)
        # Simulates sensor noise/sampling artifacts.
        noise = np.random.normal(0, 0.002, size=points.shape)
        points += noise

        return points.astype(np.float32)


def get_data_loaders(points, labels, batch_size, val_split=0.2):
    """
    Prepares train and validation loaders with H100-optimized settings.

    Args:
        points (np.ndarray): Input dataset.
        labels (np.ndarray): Target labels.
        batch_size (int): Samples per batch.
        val_split (float): Ratio of dataset for validation.

    Returns:
        tuple: (train_loader, val_loader)
    """

    dataset_size = len(points)
    indices = list(range(dataset_size))
    split = int(np.floor(val_split * dataset_size))

    # Standard shuffle for reproducible splits
    np.random.seed(42)
    np.random.shuffle(indices)

    train_indices, val_indices = indices[split:], indices[:split]

    train_points, train_labels = points[train_indices], labels[train_indices]
    val_points, val_labels = points[val_indices], labels[val_indices]

    train_dataset = PointCloudDataset(train_points, train_labels, is_training=True)
    val_dataset = PointCloudDataset(val_points, val_labels, is_training=False)

    # --------------------------------------------------------------------------
    # H100 DATALOADER OPTIMIZATION
    # --------------------------------------------------------------------------
    # num_workers: Recommended 4-8 per GPU to saturate the H100 compute.
    # pin_memory: Accelerates CPU -> GPU page-locked memory transfers.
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
# --- 3. POINTNET++ MSG MODEL (HIERARCHICAL FEATURE LEARNING) ---
# ==============================================================================

"""
PointNet++ Model with Multi-Scale Grouping (MSG).
Designed for robust hierarchical feature extraction from unstructured point clouds.
Optimized for high-density anatomical data (32k points).
"""


def square_distance(src, dst):
    """
    Computes squared Euclidean distance between two sets of points.
    Optimized via matrix multiplication for GPU Tensor Cores.

    Args:
        src: Source points [B, N, 3]
        dst: Destination points [B, M, 3]
    Returns:
        dist: Per-point squared distance [B, N, M]
    """

    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src**2, -1).view(B, N, 1)
    dist += torch.sum(dst**2, -1).view(B, 1, M)

    # Numerical Stability: Clamping prevents negative distances due to float precision errors
    dist = torch.clamp(dist, min=1e-10)
    return dist


def index_points(points, idx):
    """
    Gathers points based on a provided index tensor.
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


def farthest_point_sample(xyz, npoint):
    """
    Performs Farthest Point Sampling (FPS) to uniformly downsample the point cloud.
    This ensures maximum coverage of the underlying geometry.
    """

    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Local region grouping: Finds all points within a 'ball' radius of the query point.
    """

    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = (
        torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    )
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius**2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


class PointNetSetAbstractionMsg(nn.Module):
    """
    Set Abstraction (SA) Module with Multi-Scale Grouping (MSG).
    Downsamples points and extracts multi-scale local features.
    """

    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list):
        super().__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)
        B, _, N = xyz.shape
        S = self.npoint
        xyz = xyz.permute(0, 2, 1)

        # 1. Subsampling via FPS
        if S < N:
            fps_idx = farthest_point_sample(xyz, S)
            new_xyz = index_points(xyz, fps_idx)
        else:
            new_xyz = xyz

        # 2. Multi-Scale Feature Extraction
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, 3)  # Centering local coordinates

            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            # Transform to [B, Channels, Samples, GroupSize] for 2D Conv (MLP)
            grouped_points = grouped_points.permute(0, 3, 2, 1)  # [B, D, K, S]

            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))

            # Max pooling to aggregate local features
            new_points = torch.max(grouped_points, 2)[0]
            new_points_list.append(new_points)

        # Concatenate features from different scales
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat


class PointNetFeaturePropagation(nn.Module):
    """
    Feature Propagation (FP) Module for Upsampling.
    Uses Inverse Distance Weighted (IDW) interpolation to propagate
    features from subsampled points back to the original resolution.
    """

    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        points2 = points2.permute(0, 2, 1)

        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            # 1. Calculate distances for interpolation
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # 3-Nearest Neighbors

            # 2. Inverse Distance Weighting
            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm

            # 3. Propagate features
            interpolated_points = torch.sum(
                index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2
            )

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)

        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))

        return new_points


class PointNet2MSG(nn.Module):
    """
    PointNet++ Segmentation Network with Multi-Scale Grouping.
    Optimized for high-resolution input (32768 points).
    """

    def __init__(self, num_classes=2):
        super().__init__()
        # Encoder: Hierarchical Downsampling & Feature Learning
        self.sa1 = PointNetSetAbstractionMsg(
            8192, [0.1, 0.2], [32, 64], 0, [[32, 32, 64], [64, 64, 128]]
        )
        self.sa2 = PointNetSetAbstractionMsg(
            2048, [0.2, 0.4], [32, 64], 64 + 128, [[64, 64, 128], [128, 128, 256]]
        )
        self.sa3 = PointNetSetAbstractionMsg(
            512, [0.4, 0.8], [64, 128], 128 + 256, [[128, 128, 256], [256, 256, 512]]
        )
        self.sa4 = PointNetSetAbstractionMsg(
            128, [0.8, 1.2], [64, 128], 256 + 512, [[256, 256, 512], [512, 512, 1024]]
        )

        # Decoder: Feature Propagation & Skip Connections
        self.fp4 = PointNetFeaturePropagation(512 + 1024 + 256 + 512, [512, 512])
        self.fp3 = PointNetFeaturePropagation(128 + 256 + 512, [512, 512])
        self.fp2 = PointNetFeaturePropagation(64 + 128 + 512, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128 + 0, [128, 128, 128])

        # Segmentation Head
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, xyz):
        l0_points = None
        l0_xyz = xyz

        # Hierarchical Encoding
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        # Upsampling & Skip Connections
        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)

        # Final classification
        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        return x


# ==============================================================================
# --- 4. LOSS FUNCTIONS (IMBALANCE HANDLING) ---
# ==============================================================================

"""
Loss functions optimized for extreme class imbalance in 3D segmentation.
Combines point-wise Focal Loss with structural Dice Loss.
"""


class FocalLoss(nn.Module):
    """
    Implements Focal Loss to focus learning on hard misclassified points.
    Highly effective for detecting the thin sulcus structure against a
    massive background.
    """

    def __init__(self, gamma=2.0, alpha=None):
        """
        Args:
            gamma (float): Focusing parameter. Higher values increase focus on hard samples.
            alpha (Tensor/list/float): Class weights to balance background/foreground.
        """
        super().__init__()
        self.gamma = gamma

        # Handle alpha device mapping and initialization
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([1 - alpha, alpha])
        elif isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        else:
            self.alpha = alpha

    def forward(self, logits, targets):
        """
        Args:
            logits (torch.Tensor): Model output [B, C, N].
            targets (torch.Tensor): Class labels [B, N].
        """

        if self.alpha is not None and self.alpha.device != logits.device:
            self.alpha = self.alpha.to(logits.device)

        # Calculate weighted Cross Entropy (without reduction for point-wise modulation)
        ce_loss = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)

        # Compute p_t (true class probability) in a numerically stable way
        pt = torch.exp(-ce_loss)

        # Apply the focal modulation factor
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()


class DiceLoss(nn.Module):
    """
    Implements Dice Loss to maximize the spatial overlap (F1-score)
    between the predicted and target sulcus regions.
    """

    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # Transform logits to probabilities
        probs = F.softmax(logits, dim=1)

        # Target only the Sulcus class (Index 1)
        pred_sulcus = probs[:, 1, :]
        target_sulcus = (targets == 1).float()

        # Intersection and Union computation for the Dice coefficient
        intersection = (pred_sulcus * target_sulcus).sum(dim=1)
        union = pred_sulcus.sum(dim=1) + target_sulcus.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        # Minimize (1 - Dice) to maximize structural consistency
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Hybrid Loss: Focal Loss (local hard-mining) + Dice Loss (global overlap).
    Standard objective for high-precision medical segmentation.
    """

    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.focal = FocalLoss(gamma=gamma, alpha=alpha)
        self.dice = DiceLoss()

    def forward(self, outputs, labels):
        return self.focal(outputs, labels) + self.dice(outputs, labels)


# ==============================================================================
# --- 5. TRAINING UTILITIES & H100 PERFORMANCE OPTIMIZATION ---
# ==============================================================================

"""
Training and Evaluation Utilities.
Leverages NVIDIA H100 BFloat16 Mixed Precision and Gradient Clipping 
for maximum throughput and numerical stability.
"""


def compute_iou(logits, labels, num_classes=2):
    """
    Computes Intersection over Union (IoU) per class.

    Args:
        logits (torch.Tensor): Model output of shape [B, C, N].
        labels (torch.Tensor): Ground truth indices of shape [B, N].
        num_classes (int): Number of semantic categories.

    Returns:
        tuple: (Mean IoU, Sulcus-specific IoU).
    """

    preds = torch.argmax(logits, dim=1)  # Predicted class indices [B, N]

    iou_list = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls

        # Standard IoU formula: TP / (TP + FP + FN)
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()

        if union == 0:
            # Handle cases where the class is missing from the batch to avoid NaN
            iou_list.append(float("nan"))
        else:
            iou_list.append((intersection / union).item())

    # nanmean ignores missing classes in the batch for a more accurate mIoU
    return np.nanmean(iou_list), iou_list[1]


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, scaler=None):
    """
    Executes a single training epoch with AMP (BFloat16) and Gradient Clipping.
    """

    model.train()
    total_loss = 0
    total_iou_sulcus = 0
    count = 0

    for i, (points, labels) in enumerate(dataloader):
        points, labels = (
            points.to(device),
            labels.to(device),
        )

        # Optimization: set_to_none=True is faster than zero_grad()
        # as it avoids a full memory reset of the gradient buffers.
        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------------------------
        # H100 MIXED PRECISION: BFloat16
        # Provides the dynamic range of Float32 at half the memory footprint.
        # Optimized for Hopper Tensor Cores.
        # ----------------------------------------------------------------------
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(points)
            loss = loss_fn(outputs, labels)

        # Backpropagation logic
        if scaler is not None:
            # Scale loss for FP16 stability (less critical for BF16 but safe)
            scaler.scale(loss).backward()

            # --- GRADIENT STABILIZATION ---
            # Unscaling is required before clipping the gradients
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard BF16/FP32 backward pass
            loss.backward()
            # Clip gradients to prevent numeric divergence in deep PointNet layers
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

        # Metric Monitoring (Performed in no_grad to save VRAM)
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
    Performs inference on the validation set using Mixed Precision.
    """

    model.eval()
    total_loss = 0
    total_iou_sulcus = 0
    total_miou = 0
    count = 0

    with torch.no_grad():
        for points, labels in dataloader:
            points, labels = points.to(device), labels.to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(points)
                loss = loss_fn(outputs, labels)

            total_loss += loss.item()

            # Compute Class-wise and Mean Intersection over Union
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
# --- 6. MAIN PIPELINE EXECUTION ---
# ==============================================================================

if __name__ == "__main__":
    # --------------------------------------------------------------------------
    # DATA PATHS & LOGGING SETUP
    # --------------------------------------------------------------------------
    OTOPLY = os.path.join(DATA_DIR, "ply_mul_bar")
    SULCUS = os.path.join(DATA_DIR, "sulcus")
    CSV_LOG_FILE = os.path.join(OUTPUT_DIR, "training_log.csv")

    # --- A. DATA LOADING (Persistent Cache Interface) ---
    print("⏳ Initializing intelligent data loading...")
    # Leveraging the cached dataset to bypass heavy KDTree computations
    all_points_np, all_labels_np = precompute_or_load_dataset(
        OTOPLY, SULCUS, num_points=NUM_POINTS
    )

    # --- B. DATA PIPELINE & AUGMENTATION ---
    # Normalization and SO(3) rotations are applied 'on-the-fly' to optimize
    # CPU/GPU overlap and maintain a low RAM footprint.
    train_loader, val_loader = get_data_loaders(
        all_points_np, all_labels_np, batch_size=BATCH_SIZE, val_split=VAL_SPLIT
    )

    # --- C. MODEL INITIALIZATION (H100 Optimized) ---
    print(f"🔧 Initializing PointNet++ MSG Baseline on {DEVICE}...")
    model = PointNet2MSG(num_classes=2).to(DEVICE)

    # --------------------------------------------------------------------------
    # H100 OPTIMIZATION: TORCH.COMPILE
    # Compiles the PointNet++ graph into fused CUDA kernels for ~20-30% speedup.
    # Note: Requires a compatible Triton/PyTorch environment.
    # --------------------------------------------------------------------------
    # try:
    #     print("🚀 Compiling PointNet++ graph (torch.compile)...")
    #     model = torch.compile(model)
    # except Exception as e:
    #     print(f"⚠️ Compilation skipped: {e}")

    # --- D. OPTIMIZATION, SCHEDULING & CRITERION ---
    # AdamW: Superior weight decay handling for deep point-based architectures
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

    # Cosine Annealing: Smoothly decays LR to improve final weight convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6
    )

    # Combined Loss: Focal (hard-mining) + Dice (structural overlap)
    # Alpha [0.35, 0.65] is tuned to balance precision and recall for the Sulcus.
    criterion = CombinedLoss(gamma=2.0, alpha=[0.35, 0.65]).to(DEVICE)

    # --- E. TRAINING & TELEMETRY LOOP ---
    best_sulcus_iou = 0.0
    history = []

    print(f"🔥 Starting Training Session for {EPOCHS} Epochs...")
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

        # Learning Rate Step
        scheduler.step()

        # Update Telemetry Logs
        epoch_stats = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_sulcus_iou": train_iou,
            "val_loss": val_loss,
            "val_sulcus_iou": val_iou,
            "lr": current_lr,
        }
        history.append(epoch_stats)

        # Incremental CSV saving ensures log persistence in case of system failure
        df_log = pd.DataFrame(history)
        df_log.to_csv(CSV_LOG_FILE, index=False)

        # Model Checkpointing: Tracks the 'best' version based on Sulcus IoU
        if val_iou > best_sulcus_iou:
            print(f"💾 Metric Improved! (IoU: {best_sulcus_iou:.2%} -> {val_iou:.2%})")
            best_sulcus_iou = val_iou
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))

        # Time Management
        elapsed = time.time() - start_time
        avg_time_per_epoch = elapsed / (epoch + 1)
        remaining = avg_time_per_epoch * (EPOCHS - (epoch + 1))
        print(
            f"⏱️ Elapsed: {datetime.timedelta(seconds=int(elapsed))} | Remaining: {datetime.timedelta(seconds=int(remaining))}"
        )

    # --- F. POST-TRAINING ANALYSIS & VISUALIZATION ---
    print("\n✅ Training Complete. Generating Qualitative Analysis...")

    # 1. Plot Performance Curves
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
    plt.title("Sulcus IoU (Target Metric)")
    plt.xlabel("Epoch")
    plt.legend()

    plt.savefig(os.path.join(OUTPUT_DIR, "training_metrics.png"))
    print(f"📊 Graphics saved in {OUTPUT_DIR}")

    # 2. 3D Error Analysis Visualization (.PLY Export)
    # Load the champion weights for the visual report
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pth")))
    model.eval()

    viz_dir = os.path.join(OUTPUT_DIR, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)

    with torch.no_grad():
        val_iter = iter(val_loader)
        batch_points, batch_labels = next(val_iter)
        batch_points = batch_points.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(batch_points)
            preds = torch.argmax(logits, dim=1)  # (B, N)

        # Export 5 samples for visual inspection
        for i in range(min(5, len(batch_points))):
            pts = batch_points[i].cpu().numpy()
            gt = batch_labels[i].numpy()
            pred = preds[i].cpu().numpy()

            # Color-coded Error Analysis:
            # - Green: True Positive (Correct)
            # - Red: False Positive (Hallucination)
            # - Blue: False Negative (Missed detection)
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

    print(f"🏆 Pipeline Complete. Artifacts stored in: {OUTPUT_DIR}")
