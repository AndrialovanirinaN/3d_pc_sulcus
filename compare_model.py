"""
Model Benchmarking Suite: PTV3 vs. PointNet++ MSG.
Optimized for NVIDIA H100 (Hopper) inference evaluation.

This script performs a side-by-side comparison of two state-of-the-art 3D
segmentation architectures on the Sulcus Acusticus dataset.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import trimesh
import glob
import os
import pandas as pd
import time
from scipy.spatial import cKDTree
from tqdm import tqdm

# ==============================================================================
# GLOBAL CONFIGURATION & PATHS
# ==============================================================================

# Benchmark resolution: Must match the training resolution for valid results
NUM_POINTS = 32768
NUM_CLASSES = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Validation Data Directories (Specialized split for performance testing)
VAL_DATA_DIR = "./data/val_sp"
VAL_LABEL_DIR = "./data/val_sulcus"
OUT_DIR = "./results/comparison_val_final"

# Pre-trained Model Weight Paths (Checkpoints from previous training runs)
# Note: Ensure these paths align with your local results structure.
PATH_PTV3 = "./results/run_20251207-190451_ptv3/best_model.pth"
PATH_PN2 = "./results/run_20251208-091029_pointnetplus/best_model.pth"

# Filesystem Initialization
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "viz_ptv3"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "viz_pn2"), exist_ok=True)

# Hardware Telemetry
print(
    f"🖥️  Hardware: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
)

# ==============================================================================
# Part A: Point Transformer v3 Architecture (Optimized for Inference)
# ==============================================================================

"""
PTV3 Implementation: Optimized for high-throughput inference on Hopper GPUs.
Combines relative positional encoding with a hybrid local-global attention strategy.
"""


def index_points(points, idx):
    """
    Gathering utility for neighbor feature indexing.

    Args:
        points (torch.Tensor): Feature tensor [Batch, Points, Channels].
        idx (torch.Tensor): Index tensor [Batch, Points, K].

    Returns:
        torch.Tensor: Grouped features [Batch, Points, K, Channels].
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
    Efficient k-Nearest Neighbors search using GPU-accelerated cdist.
    Leverages H100 Tensor Cores for distance matrix computation.
    """
    dist = torch.cdist(xyz, xyz)
    _, idx = dist.topk(k=k, dim=-1, largest=False)
    return idx


class PointTransformerLayer(nn.Module):
    """
    Multi-head Self-Attention layer supporting both Local (k-NN) and Global contexts.
    """

    def __init__(self, dim, num_heads=8, k=16, use_local=True):
        super().__init__()
        self.use_local = use_local
        self.k = k
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        # Shared projection for Query, Key, and Value
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        if use_local:
            # MLP-based Relative Positional Encoding (RPE)
            self.pos_encoding = nn.Sequential(
                nn.Linear(3, dim), nn.ReLU(), nn.Linear(dim, dim)
            )

    def forward(self, x, xyz):
        B, N, C = x.shape

        if self.use_local:
            # --- LOCAL ATTENTION PIPELINE ---
            k_idx = query_knn(xyz, self.k)
            knn_x = index_points(x, k_idx)
            knn_xyz = index_points(xyz, k_idx)

            # Compute relative coordinates for spatial awareness
            local_xyz = knn_xyz - xyz.unsqueeze(2)
            pos_enc = self.pos_encoding(local_xyz)

            # Inject geometry into the feature space
            knn_x = knn_x + pos_enc

            # Reshape for multi-head attention: [3, B, N, Heads, k, Head_Dim]
            qkv = (
                self.qkv(knn_x)
                .reshape(B, N, self.k, 3, self.num_heads, self.head_dim)
                .permute(3, 0, 1, 4, 2, 5)
            )
            q, k_v, v = qkv[0], qkv[1], qkv[2]

            # Scalar dot-product attention on the local patch
            attn_scores = (q @ k_v.transpose(-2, -1)) * self.scale
            attn_probs = F.softmax(attn_scores, dim=-1)

            # Aggregation: Weighted sum followed by Max Pooling across neighbors
            out = (attn_probs @ v).permute(0, 1, 3, 2, 4).reshape(B, N, self.k, C)
            x_out = out.max(dim=2)[0]

        else:
            # --- GLOBAL ATTENTION PIPELINE ---
            # Optimized using FlashAttention-2 kernels (F.scaled_dot_product_attention)
            qkv = (
                self.qkv(x)
                .reshape(B, N, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]

            x_out = (
                F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
            )
        return self.proj(x_out)


class SulcusSegmentationModel_PTV3(nn.Module):
    """
    Sulcus Segmentation Network utilizing Point Transformer v3 blocks.
    Architecture: MLP Embedding -> 2x Local Blocks -> 1x Global Block -> Segment Head.
    """

    def __init__(self, num_points, num_classes):
        super().__init__()
        self.dim = 128
        self.k = 24

        # Initial geometric embedding
        self.fc1 = nn.Sequential(
            nn.Linear(3, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, self.dim)
        )

        # Hierarchical Transformer stack
        self.layer1 = PointTransformerLayer(self.dim, k=self.k, use_local=True)
        self.layer2 = PointTransformerLayer(self.dim, k=self.k, use_local=True)
        self.layer3 = PointTransformerLayer(self.dim, use_local=False)

        # Multi-layer classification head
        self.seg_head = nn.Sequential(
            nn.Linear(self.dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        xyz = x.clone()
        x = self.fc1(x)

        # Residual skip connections for gradient stability during inference
        x = x + self.layer1(x, xyz)
        x = x + self.layer2(x, xyz)
        x = x + self.layer3(x, xyz)

        logits = self.seg_head(x)
        # Final output transposed for CrossEntropy compatibility [Batch, Classes, Points]
        return logits.transpose(1, 2)


# ==============================================================================
# Part B: PointNet++ MSG Architecture (The Comparative Baseline)
# ==============================================================================

"""
PointNet++ Architecture with Multi-Scale Grouping (MSG).
Acts as the baseline for performance comparison, focusing on hierarchical 
spatial abstractions rather than attention-based modeling.
"""


def square_distance(src, dst):
    """
    Optimized Squared Euclidean distance between point sets.
    Formula: (a-b)^2 = a^2 - 2ab + b^2
    """

    B, N, _ = src.shape
    _, M, _ = dst.shape
    # -2ab term
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    # a^2 and b^2 terms
    dist += torch.sum(src**2, -1).view(B, N, 1)
    dist += torch.sum(dst**2, -1).view(B, 1, M)
    # Numerical stability: clamp to prevent negative values from precision drift
    dist = torch.clamp(dist, min=1e-10)
    return dist


def farthest_point_sample(xyz, npoint):
    """
    Uniformly downsamples the point cloud by iteratively picking the most
    distant point relative to the current set of sampled centroids.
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
    Local grouping logic: identifies neighbors within a specific 3D radius.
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
    MSG Set Abstraction: Learns features across multiple spatial scales
    simultaneously to handle varying point densities in the sulcus area.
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
        # Initial permutations for internal logic compatibility
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)
        B, _, N = xyz.shape
        S = self.npoint
        xyz = xyz.permute(0, 2, 1)

        # 1. FPS Downsampling
        if S < N:
            fps_idx = farthest_point_sample(xyz, S)
            new_xyz = index_points(xyz, fps_idx)
        else:
            new_xyz = xyz

        # 2. Multi-Scale Ball Querying and Feature Learning
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, 3)  # Relative normalization

            if points is not None:
                # points must be formatted as (B, N, C) for indexing
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            # Dimensional shift for 2D Convolutions [B, D, K, S]
            grouped_points = grouped_points.permute(0, 3, 2, 1)
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))

            # Aggregate local features via Max Pooling
            new_points = torch.max(grouped_points, 2)[0]
            new_points_list.append(new_points)

        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat


class PointNetFeaturePropagation(nn.Module):
    """
    Feature Propagation: Upsamples latent features back to original resolution
    using skip-connections and Inverse Distance Weighted (IDW) interpolation.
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
        # Prepare points2 for interpolation indexing
        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            # Spatial interpolation via IDW
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]
            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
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
    Main PointNet++ Baseline using Multi-Scale Grouping modules.
    Hierarchy: SA1 (8192) -> SA2 (2048) -> SA3 (512) -> SA4 (128)
    """

    def __init__(self, num_classes=2):
        super().__init__()
        # Encoding Layers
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

        # Decoding Layers (Propagation)
        self.fp4 = PointNetFeaturePropagation(512 + 1024 + 256 + 512, [512, 512])
        self.fp3 = PointNetFeaturePropagation(128 + 256 + 512, [512, 512])
        self.fp2 = PointNetFeaturePropagation(64 + 128 + 512, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128 + 0, [128, 128, 128])

        # Classification Segment Head
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, xyz):
        l0_points = None
        l0_xyz = xyz
        # Hierarchy pass
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)
        # Propagation pass
        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)
        # Final prediction
        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        return x


# ==============================================================================
# Part C: Evaluation Utilities & Execution Engine
# ==============================================================================

"""
Benchmarking Core: Implements spatial labeling, comparative metrics, 
and color-coded error visualization for model performance assessment.
"""


def normalize_point_cloud(points):
    """
    Standardizes the point cloud to a unit sphere.
    Crucial for aligning data with pre-trained model distributions.
    """

    centroid = np.mean(points, axis=0)
    points = points - centroid
    m = np.max(np.sqrt(np.sum(points**2, axis=1)))

    if m < 1e-6:
        return points
    return points / m


def compute_iou(pred, target, cls=1):
    """
    Computes Intersection over Union (IoU) for a specific class.
    Primary metric for segmentation overlap accuracy.

    Args:
        pred (np.ndarray): Predicted class masks.
        target (np.ndarray): Ground truth masks.
        cls (int): Target class index (default: 1 for Sulcus).
    """
    intersection = np.logical_and(target == cls, pred == cls).sum()
    union = np.logical_or(target == cls, pred == cls).sum()

    if union == 0:
        return 0.0
    return intersection / union


def save_comparison_ply(points, target, pred, filename, folder):
    """
    Generates color-coded .PLY files for intuitive error analysis.

    Color Schema:
    - Green: True Positive (TP) - Accurate Sulcus detection.
    - Red: False Positive (FP) - Model-induced noise/hallucination.
    - Blue: False Negative (FN) - Missed Sulcus geometry.
    - Grey: True Negative (TN) - Correct background classification.
    """

    colors = np.full(points.shape, 200, dtype=np.uint8)  # Default: Grey (Background)

    # Boolean masks for each error state
    tp = (target == 1) & (pred == 1)
    fp = (target == 0) & (pred == 1)
    fn = (target == 1) & (pred == 0)

    # Apply color mapping
    colors[tp] = [0, 255, 0]  # TP: Green
    colors[fp] = [255, 0, 0]  # FP: Red
    colors[fn] = [0, 0, 255]  # FN: Blue

    # Export as a PointCloud for 3D inspection (e.g., in MeshLab or CloudCompare)
    cloud = trimesh.PointCloud(points, colors=colors)
    cloud.export(os.path.join(folder, filename))


def load_data_sample(oto_path, sulcus_path, num_points):
    """
    On-the-fly preprocessing for validation samples.
    Includes mesh loading, surface sampling, and distance-based labeling.
    """

    # 1. Mesh I/O
    mesh_oto = trimesh.load(oto_path)
    mesh_sul = trimesh.load(sulcus_path)

    # 2. Surface Sampling (Uniform distribution)
    pts_oto = mesh_oto.sample(num_points)
    pts_sul_ref = mesh_sul.sample(num_points)

    # 3. Dynamic Ground Truth Labeling
    # We define the sulcus label by proximity to the reference sulcus mesh.
    tree = cKDTree(pts_sul_ref)
    distances, _ = tree.query(pts_oto)

    # Threshold calculation based on the local resolution of the reference mesh
    tree_internal = cKDTree(pts_sul_ref)
    dists_int, _ = tree_internal.query(pts_sul_ref, k=2)
    mean_resolution = np.mean(dists_int[:, 1])
    threshold = mean_resolution * 3.0

    labels = (distances < threshold).astype(np.int64)

    # 4. Feature Normalization
    pts_norm = normalize_point_cloud(pts_oto)

    return pts_norm, labels


def run_evaluation():
    """
    Main Benchmarking Loop: Compares PTV3 and PointNet++ across the validation set.
    Measures both geometric accuracy (IoU) and computational latency (ms).
    """

    # 1. Model Initialization & Weight Loading
    print("🔄 Loading pre-trained models for inference...")

    # Load Point Transformer v3
    print("  -> Initializing PTV3...")
    model_ptv3 = SulcusSegmentationModel_PTV3(
        num_points=NUM_POINTS, num_classes=NUM_CLASSES
    ).to(DEVICE)
    try:
        model_ptv3.load_state_dict(torch.load(PATH_PTV3, map_location=DEVICE))
    except FileNotFoundError:
        print(f"❌ PTV3 weights not found at: {PATH_PTV3}")
        return
    model_ptv3.eval()

    # Load PointNet++ MSG
    print("  -> Initializing PointNet++...")
    model_pn2 = PointNet2MSG(num_classes=NUM_CLASSES).to(DEVICE)
    try:
        model_pn2.load_state_dict(torch.load(PATH_PN2, map_location=DEVICE))
    except FileNotFoundError:
        print(f"❌ PointNet++ weights not found at: {PATH_PN2}")
        return
    model_pn2.eval()

    # 2. Dataset Preparation
    oto_files = sorted(glob.glob(os.path.join(VAL_DATA_DIR, "*.ply")))
    sulcus_files = sorted(glob.glob(os.path.join(VAL_LABEL_DIR, "*.ply")))

    if len(oto_files) == 0:
        print(f"❌ No validation files found in {VAL_DATA_DIR}")
        return

    results = []

    print(f"🚀 Benchmarking started on {len(oto_files)} samples...")

    # Inference Loop
    with torch.no_grad():
        for i in tqdm(range(len(oto_files))):
            fname = os.path.basename(oto_files[i])

            # Preprocessing: Load and label ground truth on-the-fly
            pts, gt_labels = load_data_sample(oto_files[i], sulcus_files[i], NUM_POINTS)

            # Tensor Conversion (1, N, 3)
            pts_tensor = torch.from_numpy(pts).float().unsqueeze(0).to(DEVICE)

            # --- PTV3 INFERENCE ---
            t0 = time.time()

            # AMP Autocast simulates production performance on H100
            with torch.cuda.amp.autocast(enabled=True):
                logits_ptv3 = model_ptv3(pts_tensor)
            pred_ptv3 = torch.argmax(logits_ptv3, dim=1).squeeze(0).cpu().numpy()
            time_ptv3 = (time.time() - t0) * 1000

            # --- POINTNET++ INFERENCE ---
            t0 = time.time()
            with torch.cuda.amp.autocast(enabled=True):
                logits_pn2 = model_pn2(pts_tensor)

            # Security: Ensure channel-last/channel-first consistency
            if logits_pn2.shape[-1] == NUM_CLASSES:
                logits_pn2 = logits_pn2.transpose(1, 2)

            pred_pn2 = torch.argmax(logits_pn2, dim=1).squeeze(0).cpu().numpy()
            time_pn2 = (time.time() - t0) * 1000

            # --- METRIC COMPUTATION ---
            iou_ptv3 = compute_iou(pred_ptv3, gt_labels, cls=1)
            iou_pn2 = compute_iou(pred_pn2, gt_labels, cls=1)

            # --- EXPORT ANALYSIS VISUALS ---
            save_comparison_ply(
                pts,
                gt_labels,
                pred_ptv3,
                f"PTV3_{fname}",
                os.path.join(OUT_DIR, "viz_ptv3"),
            )
            save_comparison_ply(
                pts,
                gt_labels,
                pred_pn2,
                f"PN2_{fname}",
                os.path.join(OUT_DIR, "viz_pn2"),
            )

            results.append(
                {
                    "Ind_name": fname,
                    "IoU_ptv3": iou_ptv3,
                    "IoU_pointnetplus": iou_pn2,
                    "Time_ptv3_ms": time_ptv3,
                    "Time_pn2_ms": time_pn2,
                    "Delta_IoU": iou_ptv3
                    - iou_pn2,  # Positive value indicates PTV3 superiority
                }
            )

    # 3. Statistical Export
    df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, "comparison_results.csv")
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 50)
    print(f"✅ Benchmark Complete. Report saved to: {csv_path}")
    print(f"📊 Mean Sulcus IoU (PTV3): {df['IoU_ptv3'].mean():.4%}")
    print(f"📊 Mean Sulcus IoU (PN2) : {df['IoU_pointnetplus'].mean():.4%}")
    print("=" * 50)


if __name__ == "__main__":
    run_evaluation()
