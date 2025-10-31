"""
Comprehensive Evaluation Metrics for TCR-Epitope-MHC Metric Learning

This module provides evaluation metrics and visualizations specifically designed for
TCR-epitope prediction using metric learning.

PRIMARY TASK: Given a TCR (alpha/beta chains + genes), rank all candidate epitope-MHC
pairs and retrieve the correct binding partner.

KEY METRICS (in order of importance):
1. **Retrieval Metrics** (MOST IMPORTANT):
   - Recall@K: Percentage of times the correct epitope-MHC is in top-K predictions
   - MRR (Mean Reciprocal Rank): Average 1/rank of the correct answer
   - Use these to assess how well the model retrieves correct binding partners

2. **Ranking Quality**:
   - Rank distribution: Where does the true target appear in rankings?
   - Per-epitope performance: Which epitopes are hard to predict?

3. **Classification Metrics** (SECONDARY):
   - Treats similarity scores as binding vs non-binding classification
   - Less relevant for retrieval tasks but useful for threshold tuning
   - WARNING: Diagonal=binding, off-diagonal=non-binding is a simplification

4. **Embedding Quality**:
   - Intra-class vs inter-class separation
   - Helps diagnose why retrieval might fail
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn.functional as F
from tqdm import tqdm


# ============================================================================
# 1. RETRIEVAL METRICS (Core for Metric Learning)
# ============================================================================

def compute_retrieval_metrics(model, dataloader, device, k_values=[1, 3, 5, 10, 20, 30, 40, 50]):
    """
    Compute Recall@K and Mean Reciprocal Rank (MRR) for retrieval tasks.

    For each TCR, we retrieve the top-K most similar epitope-MHC pairs
    and check if the true target is in the top-K.

    Args:
        model: Trained TCREpitopeMHCMatcher
        dataloader: DataLoader with (tcr_batch, target_batch)
        device: torch device
        k_values: List of K values for Recall@K

    Returns:
        dict with metrics
    """
    model.eval()

    recall_at_k = {k: [] for k in k_values}
    reciprocal_ranks = []

    with torch.no_grad():
        for tcr_batch, target_batch in tqdm(dataloader, desc="Computing retrieval metrics"):
            # Move to device
            tcr_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tcr_batch.items()}
            target_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in target_batch.items()}

            # Get embeddings and similarity matrix
            tcr_emb, target_emb, similarity_matrix = model(tcr_batch, target_batch)

            # For each TCR, rank all targets by similarity
            batch_size = similarity_matrix.shape[0]
            for i in range(batch_size):
                similarities = similarity_matrix[i]  # [batch_size]

                # Get ranking (indices sorted by similarity, descending)
                ranked_indices = torch.argsort(similarities, descending=True)

                # Find position of true target (diagonal element)
                true_rank = (ranked_indices == i).nonzero(as_tuple=True)[0].item() + 1  # 1-indexed

                # Recall@K
                for k in k_values:
                    recall_at_k[k].append(1.0 if true_rank <= k else 0.0)

                # Reciprocal rank
                reciprocal_ranks.append(1.0 / true_rank)

    # Aggregate metrics
    results = {
        f'Recall@{k}': np.mean(recall_at_k[k]) for k in k_values
    }
    results['MRR'] = np.mean(reciprocal_ranks)

    return results


# ============================================================================
# 2. CLASSIFICATION METRICS (Convert to binary classification)
# ============================================================================

def compute_classification_metrics(model, dataloader, device, threshold=0.5):
    """
    Treat metric learning as binary classification: binding vs non-binding.

    WARNING: This is a SECONDARY metric for TCR-epitope prediction!
    - The primary task is RETRIEVAL (ranking), not binary classification
    - This metric artificially treats diagonal (correct pairs) as "binding"
      and off-diagonal (incorrect pairs) as "non-binding"
    - In reality, some off-diagonal pairs might actually bind (unknown to us)
    - Use Recall@K and MRR as PRIMARY metrics instead

    Positive pairs: (TCR, true epitope-MHC) with similarity > threshold
    Negative pairs: (TCR, wrong epitope-MHC) with similarity < threshold

    Returns:
        dict with precision, recall, F1, accuracy, confusion matrix
    """
    model.eval()

    y_true = []
    y_pred = []
    y_scores = []

    with torch.no_grad():
        for tcr_batch, target_batch in tqdm(dataloader, desc="Computing classification metrics"):
            tcr_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tcr_batch.items()}
            target_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in target_batch.items()}

            tcr_emb, target_emb, similarity_matrix = model(tcr_batch, target_batch)

            batch_size = similarity_matrix.shape[0]

            # Diagonal elements = true pairs (label=1)
            # Off-diagonal = negative pairs (label=0)
            for i in range(batch_size):
                for j in range(batch_size):
                    score = similarity_matrix[i, j].item()
                    label = 1 if i == j else 0

                    y_true.append(label)
                    y_scores.append(score)
                    y_pred.append(1 if score > threshold else 0)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # Compute metrics
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix
    )

    results = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'y_true': y_true,
        'y_scores': y_scores
    }

    return results


# ============================================================================
# 3. EMBEDDING QUALITY METRICS
# ============================================================================

def compute_embedding_quality(model, dataloader, device):
    """
    Measure the quality of learned embeddings:
    - Intra-class compactness (same epitope-MHC)
    - Inter-class separation (different epitope-MHC)
    """
    model.eval()

    # Collect all embeddings and labels
    all_tcr_emb = []
    all_target_emb = []
    all_labels = []

    with torch.no_grad():
        for tcr_batch, target_batch in tqdm(dataloader, desc="Collecting embeddings"):
            tcr_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tcr_batch.items()}
            target_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in target_batch.items()}

            tcr_emb, target_emb, _ = model(tcr_batch, target_batch)

            all_tcr_emb.append(tcr_emb.cpu())
            all_target_emb.append(target_emb.cpu())
            all_labels.extend(target_batch['label'])

    all_tcr_emb = torch.cat(all_tcr_emb, dim=0)
    all_target_emb = torch.cat(all_target_emb, dim=0)

    # Compute intra-class and inter-class distances
    unique_labels = list(set(all_labels))
    label_to_idx = {label: [i for i, l in enumerate(all_labels) if l == label]
                    for label in unique_labels}

    intra_class_dists = []
    inter_class_dists = []

    for label in unique_labels:
        indices = label_to_idx[label]
        if len(indices) < 2:
            continue

        # Intra-class: distances within same class
        class_embs = all_target_emb[indices]
        for i in range(len(class_embs)):
            for j in range(i+1, len(class_embs)):
                dist = torch.dist(class_embs[i], class_embs[j]).item()
                intra_class_dists.append(dist)

        # Inter-class: distances to other classes
        other_indices = [i for i in range(len(all_labels)) if i not in indices]
        if len(other_indices) > 0:
            other_embs = all_target_emb[other_indices]
            for class_emb in class_embs:
                for other_emb in other_embs[:10]:  # Sample 10 for efficiency
                    dist = torch.dist(class_emb, other_emb).item()
                    inter_class_dists.append(dist)

    results = {
        'intra_class_mean': np.mean(intra_class_dists),
        'intra_class_std': np.std(intra_class_dists),
        'inter_class_mean': np.mean(inter_class_dists),
        'inter_class_std': np.std(inter_class_dists),
        'separation_ratio': np.mean(inter_class_dists) / np.mean(intra_class_dists)
    }

    return results


def compute_ranking_quality(model, dataloader, device):
    """
    Analyze the quality of ranking for each TCR query.

    For each TCR, we get the rank of the true target and analyze:
    - Rank distribution (histogram of where true targets appear)
    - Percentage of queries with rank <= various thresholds
    - Mean/median/std of ranks

    Returns:
        dict with ranking statistics and raw ranks list
    """
    model.eval()

    all_ranks = []

    with torch.no_grad():
        for tcr_batch, target_batch in tqdm(dataloader, desc="Computing ranking quality"):
            tcr_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tcr_batch.items()}
            target_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in target_batch.items()}

            tcr_emb, target_emb, similarity_matrix = model(tcr_batch, target_batch)

            batch_size = similarity_matrix.shape[0]
            for i in range(batch_size):
                similarities = similarity_matrix[i]
                ranked_indices = torch.argsort(similarities, descending=True)
                true_rank = (ranked_indices == i).nonzero(as_tuple=True)[0].item() + 1
                all_ranks.append(true_rank)

    all_ranks = np.array(all_ranks)

    results = {
        'mean_rank': np.mean(all_ranks),
        'median_rank': np.median(all_ranks),
        'std_rank': np.std(all_ranks),
        'min_rank': np.min(all_ranks),
        'max_rank': np.max(all_ranks),
        'percent_rank1': np.mean(all_ranks == 1) * 100,
        'percent_rank_le5': np.mean(all_ranks <= 5) * 100,
        'percent_rank_le10': np.mean(all_ranks <= 10) * 100,
        'percent_rank_le50': np.mean(all_ranks <= 50) * 100,
        'all_ranks': all_ranks  # For plotting
    }

    return results


def analyze_per_epitope_performance(model, dataloader, device, top_n=20):
    """
    Analyze Recall@1 performance for each unique epitope-MHC combination.

    This helps identify which epitopes are easy vs hard to predict.

    Returns:
        dict mapping epitope-MHC label to {recall@1, count}
    """
    model.eval()

    from collections import defaultdict
    epitope_correct = defaultdict(int)
    epitope_total = defaultdict(int)

    with torch.no_grad():
        for tcr_batch, target_batch in tqdm(dataloader, desc="Per-epitope analysis"):
            tcr_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in tcr_batch.items()}
            target_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in target_batch.items()}

            tcr_emb, target_emb, similarity_matrix = model(tcr_batch, target_batch)

            # Get top-1 predictions
            top1_preds = torch.argmax(similarity_matrix, dim=1)

            batch_size = similarity_matrix.shape[0]
            for i in range(batch_size):
                label = target_batch['label'][i]
                epitope_total[label] += 1
                if top1_preds[i] == i:
                    epitope_correct[label] += 1

    # Compute recall@1 for each epitope
    epitope_performance = {}
    for label in epitope_total:
        epitope_performance[label] = {
            'recall@1': epitope_correct[label] / epitope_total[label],
            'count': epitope_total[label]
        }

    # Sort by frequency
    sorted_epitopes = sorted(epitope_performance.items(),
                             key=lambda x: x[1]['count'],
                             reverse=True)

    return dict(sorted_epitopes[:top_n])


# ============================================================================
# 4. VISUALIZATION FUNCTIONS
# ============================================================================

def plot_confusion_matrix(cm, title='Confusion Matrix', save_path=None):
    """Plot confusion matrix heatmap."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Binding', 'Binding'],
                yticklabels=['Non-Binding', 'Binding'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_roc_curve(y_true, y_scores, title='ROC Curve', save_path=None):
    """Plot ROC curve and compute AUC."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    return roc_auc


def plot_precision_recall_curve(y_true, y_scores, title='Precision-Recall Curve', save_path=None):
    """Plot Precision-Recall curve and compute AP."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2,
             label=f'PR curve (AP = {ap:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    return ap


def plot_retrieval_metrics(metrics_dict, title='Retrieval Metrics', save_path=None):
    """Bar plot of Recall@K and MRR metrics."""
    fig, ax = plt.subplots(figsize=(10, 6))

    metric_names = list(metrics_dict.keys())
    metric_values = list(metrics_dict.values())

    colors = ['#1f77b4' if 'Recall' in name else '#ff7f0e' for name in metric_names]
    bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.7, edgecolor='black')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_embedding_distribution(intra_dists, inter_dists, title='Embedding Distance Distribution', save_path=None):
    """Plot distribution of intra-class vs inter-class distances."""
    plt.figure(figsize=(10, 6))

    plt.hist(intra_dists, bins=50, alpha=0.6, label='Intra-class (same epitope-MHC)',
             color='green', edgecolor='black')
    plt.hist(inter_dists, bins=50, alpha=0.6, label='Inter-class (different epitope-MHC)',
             color='red', edgecolor='black')

    plt.xlabel('L2 Distance', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_similarity_matrix_sample(similarity_matrix, labels, title='Similarity Matrix Sample', save_path=None):
    """
    Visualize a sample similarity matrix (batch).
    Diagonal should be high (correct pairs), off-diagonal low (incorrect pairs).
    """
    plt.figure(figsize=(10, 8))

    sns.heatmap(similarity_matrix.cpu().numpy(),
                annot=True, fmt='.2f', cmap='RdYlGn',
                vmin=-1, vmax=1, center=0,
                xticklabels=labels[:similarity_matrix.shape[1]],
                yticklabels=labels[:similarity_matrix.shape[0]])

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Target Epitope-MHC', fontsize=12)
    plt.ylabel('TCR', fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_rank_distribution(ranks, title='Rank Distribution of True Targets', save_path=None):
    """
    Plot histogram showing where true targets appear in rankings.

    A good model should have most ranks = 1 (peak at left side).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Full distribution
    ax1.hist(ranks, bins=min(50, max(ranks)), color='steelblue', edgecolor='black', alpha=0.7)
    ax1.axvline(x=1, color='green', linestyle='--', linewidth=2, label='Rank 1 (Perfect)')
    ax1.axvline(x=5, color='orange', linestyle='--', linewidth=2, label='Rank 5')
    ax1.axvline(x=10, color='red', linestyle='--', linewidth=2, label='Rank 10')
    ax1.set_xlabel('Rank of True Target', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Full Rank Distribution', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Zoomed to top-20 ranks
    ranks_top20 = ranks[ranks <= 20]
    ax2.hist(ranks_top20, bins=20, color='coral', edgecolor='black', alpha=0.7)
    ax2.axvline(x=1, color='green', linestyle='--', linewidth=2, label='Rank 1')
    ax2.axvline(x=5, color='orange', linestyle='--', linewidth=2, label='Rank 5')
    ax2.axvline(x=10, color='red', linestyle='--', linewidth=2, label='Rank 10')
    ax2.set_xlabel('Rank of True Target', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Rank Distribution (Top-20 Only)', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_per_epitope_performance(epitope_performance, title='Per-Epitope Performance', save_path=None):
    """
    Plot Recall@1 and sample count for each epitope-MHC combination.
    """
    labels = list(epitope_performance.keys())
    recalls = [v['recall@1'] for v in epitope_performance.values()]
    counts = [v['count'] for v in epitope_performance.values()]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Recall@1 performance
    colors = ['green' if r >= 0.7 else 'orange' if r >= 0.5 else 'red' for r in recalls]
    ax1.barh(range(len(labels)), recalls, color=colors, edgecolor='black', alpha=0.7)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels([l[:40] for l in labels], fontsize=9)
    ax1.set_xlabel('Recall@1', fontsize=11)
    ax1.set_title('Per-Epitope Recall@1 Performance', fontsize=13, fontweight='bold')
    ax1.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='50% threshold')
    ax1.axvline(x=0.7, color='gray', linestyle='--', alpha=0.5, label='70% threshold')
    ax1.set_xlim([0, 1.0])
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3, axis='x')

    # Sample counts
    ax2.barh(range(len(labels)), counts, color='steelblue', edgecolor='black', alpha=0.7)
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels([l[:40] for l in labels], fontsize=9)
    ax2.set_xlabel('Number of Test Samples', fontsize=11)
    ax2.set_title('Sample Count per Epitope', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')

    plt.suptitle(title, fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# ============================================================================
# 5. COMPREHENSIVE EVALUATION PIPELINE
# ============================================================================

def quick_tcr_evaluation(model, dataloader, device):
    """
    Quick evaluation focusing on most important metrics for TCR-epitope prediction.

    Use this for rapid checks during model development.
    For full evaluation, use run_comprehensive_evaluation().

    Returns:
        dict with key retrieval metrics
    """
    print("=" * 60)
    print("QUICK TCR-EPITOPE EVALUATION")
    print("=" * 60)

    # Compute core metrics
    retrieval = compute_retrieval_metrics(model, dataloader, device, k_values=[1, 5, 10, 20, 30, 40, 50])
    ranking = compute_ranking_quality(model, dataloader, device)

    print("\n1. RETRIEVAL PERFORMANCE (Primary Metrics)")
    print("-" * 60)
    print(f"  Recall@1:  {retrieval['Recall@1']:.3f}  →  {retrieval['Recall@1']*100:.1f}% correct in top-1")
    print(f"  Recall@5:  {retrieval['Recall@5']:.3f}  →  {retrieval['Recall@5']*100:.1f}% correct in top-5")
    print(f"  Recall@10: {retrieval['Recall@10']:.3f}  →  {retrieval['Recall@10']*100:.1f}% correct in top-10")
    print(f"  Recall@20: {retrieval['Recall@20']:.3f}  →  {retrieval['Recall@20']*100:.1f}% correct in top-20")
    print(f"  Recall@30: {retrieval['Recall@30']:.3f}  →  {retrieval['Recall@30']*100:.1f}% correct in top-30")
    print(f"  Recall@40: {retrieval['Recall@40']:.3f}  →  {retrieval['Recall@40']*100:.1f}% correct in top-40")
    print(f"  Recall@50: {retrieval['Recall@50']:.3f}  →  {retrieval['Recall@50']*100:.1f}% correct in top-50")
    print(f"  MRR:       {retrieval['MRR']:.3f}  →  Avg rank position: {1/retrieval['MRR']:.2f}")

    print("\n2. RANKING QUALITY")
    print("-" * 60)
    print(f"  Mean Rank:   {ranking['mean_rank']:.2f}")
    print(f"  Median Rank: {ranking['median_rank']:.0f}")
    print(f"  % Rank = 1:  {ranking['percent_rank1']:.1f}%")
    print(f"  % Rank ≤ 5:  {ranking['percent_rank_le5']:.1f}%")
    print(f"  % Rank ≤ 10: {ranking['percent_rank_le10']:.1f}%")

    print("\n" + "=" * 60)

    return {'retrieval': retrieval, 'ranking': ranking}


def run_comprehensive_evaluation(model, val_loader, test_loader, device, save_dir='.'):
    """
    Run all evaluation metrics and create visualizations for TCR-epitope prediction.

    IMPORTANT: Metrics are ordered by relevance for TCR-epitope retrieval task:
    1. Retrieval metrics (PRIMARY) - Recall@K, MRR
    2. Ranking quality - Where do true targets appear?
    3. Per-epitope analysis - Which epitopes are hard?
    4. Classification metrics (SECONDARY) - Binary prediction performance
    5. Embedding quality - Diagnostic tool

    Args:
        model: Trained TCREpitopeMHCMatcher model
        val_loader: Validation DataLoader
        test_loader: Test DataLoader
        device: torch device
        save_dir: Directory to save plots

    Returns:
        dict with all metrics
    """
    # Create save directory if it doesn't exist
    import os
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 80)
    print("COMPREHENSIVE TCR-EPITOPE PREDICTION EVALUATION")
    print("=" * 80)
    print("\nTask: For each TCR, rank all epitope-MHC candidates and retrieve the")
    print("      correct binding partner from the ranked list.")
    print("=" * 80)

    results = {}

    # ========================================================================
    # 1. RETRIEVAL METRICS (PRIMARY - MOST IMPORTANT)
    # ========================================================================
    print("\n" + "=" * 80)
    print("1. RETRIEVAL PERFORMANCE (Primary Metrics)")
    print("=" * 80)

    retrieval_metrics_val = compute_retrieval_metrics(model, val_loader, device)
    retrieval_metrics_test = compute_retrieval_metrics(model, test_loader, device)

    results['retrieval_val'] = retrieval_metrics_val
    results['retrieval_test'] = retrieval_metrics_test

    print("\nValidation Set:")
    for k, v in retrieval_metrics_val.items():
        if 'Recall' in k:
            print(f"  {k:12s}: {v:.3f}  →  {v*100:.1f}% of TCRs: correct epitope in top-{k.split('@')[1]}")
        else:
            print(f"  {k:12s}: {v:.3f}  →  Average rank position: {1/v:.2f}")

    print("\nTest Set:")
    for k, v in retrieval_metrics_test.items():
        if 'Recall' in k:
            print(f"  {k:12s}: {v:.3f}  →  {v*100:.1f}% of TCRs: correct epitope in top-{k.split('@')[1]}")
        else:
            print(f"  {k:12s}: {v:.3f}  →  Average rank position: {1/v:.2f}")

    # Plot retrieval metrics
    plot_retrieval_metrics(retrieval_metrics_test,
                          title='Test Set Retrieval Performance',
                          save_path=f'{save_dir}/retrieval_metrics.png')

    # ========================================================================
    # 2. RANKING QUALITY ANALYSIS
    # ========================================================================
    print("\n" + "=" * 80)
    print("2. RANKING QUALITY ANALYSIS")
    print("=" * 80)

    ranking_quality = compute_ranking_quality(model, test_loader, device)
    results['ranking_quality'] = ranking_quality

    print(f"\n  Mean Rank:     {ranking_quality['mean_rank']:.2f}")
    print(f"  Median Rank:   {ranking_quality['median_rank']:.0f}")
    print(f"  Std Dev:       {ranking_quality['std_rank']:.2f}")
    print(f"  Best (Min):    {ranking_quality['min_rank']}")
    print(f"  Worst (Max):   {ranking_quality['max_rank']}")
    print(f"\n  % Perfect (Rank=1):  {ranking_quality['percent_rank1']:.1f}%")
    print(f"  % Rank ≤ 5:          {ranking_quality['percent_rank_le5']:.1f}%")
    print(f"  % Rank ≤ 10:         {ranking_quality['percent_rank_le10']:.1f}%")
    print(f"  % Rank ≤ 50:         {ranking_quality['percent_rank_le50']:.1f}%")

    # Plot rank distribution
    plot_rank_distribution(ranking_quality['all_ranks'],
                          title='Rank Distribution - Where True Epitopes Appear',
                          save_path=f'{save_dir}/rank_distribution.png')

    # ========================================================================
    # 3. PER-EPITOPE PERFORMANCE
    # ========================================================================
    print("\n" + "=" * 80)
    print("3. PER-EPITOPE PERFORMANCE ANALYSIS")
    print("=" * 80)

    epitope_perf = analyze_per_epitope_performance(model, test_loader, device, top_n=20)
    results['per_epitope'] = epitope_perf

    print("\nTop 20 Most Frequent Epitope-MHC Combinations:")
    print(f"{'Epitope-MHC':<45} {'Recall@1':>10} {'Samples':>10}")
    print("-" * 70)
    for label, metrics in list(epitope_perf.items())[:20]:
        print(f"{label[:44]:<45} {metrics['recall@1']:>10.3f} {metrics['count']:>10d}")

    # Plot per-epitope performance
    plot_per_epitope_performance(epitope_perf,
                                title='Per-Epitope Performance Analysis',
                                save_path=f'{save_dir}/per_epitope_performance.png')

    # ========================================================================
    # 4. CLASSIFICATION METRICS (SECONDARY)
    # ========================================================================
    print("\n" + "=" * 80)
    print("4. CLASSIFICATION METRICS (Secondary - for reference)")
    print("=" * 80)
    print("\n⚠️  NOTE: These metrics treat the task as binary classification")
    print("    (binding vs non-binding), which is a simplification.")
    print("    Focus on Retrieval metrics above for primary evaluation.\n")

    clf_metrics = compute_classification_metrics(model, test_loader, device)

    results['classification'] = {
        'accuracy': clf_metrics['accuracy'],
        'precision': clf_metrics['precision'],
        'recall': clf_metrics['recall'],
        'f1_score': clf_metrics['f1_score']
    }

    print(f"  Accuracy:  {clf_metrics['accuracy']:.4f}")
    print(f"  Precision: {clf_metrics['precision']:.4f}")
    print(f"  Recall:    {clf_metrics['recall']:.4f}")
    print(f"  F1-Score:  {clf_metrics['f1_score']:.4f}")

    # Plot confusion matrix
    plot_confusion_matrix(clf_metrics['confusion_matrix'],
                         title='Binding Prediction (Diagonal=True Pairs)',
                         save_path=f'{save_dir}/confusion_matrix.png')

    # Plot ROC curve
    roc_auc = plot_roc_curve(clf_metrics['y_true'], clf_metrics['y_scores'],
                             title='ROC Curve - Binding Prediction',
                             save_path=f'{save_dir}/roc_curve.png')
    results['roc_auc'] = roc_auc

    # Plot Precision-Recall curve
    pr_auc = plot_precision_recall_curve(clf_metrics['y_true'], clf_metrics['y_scores'],
                                         title='Precision-Recall Curve',
                                         save_path=f'{save_dir}/pr_curve.png')
    results['pr_auc'] = pr_auc

    # ========================================================================
    # 5. EMBEDDING QUALITY (DIAGNOSTIC)
    # ========================================================================
    print("\n" + "=" * 80)
    print("5. EMBEDDING QUALITY (Diagnostic)")
    print("=" * 80)

    emb_quality = compute_embedding_quality(model, test_loader, device)
    results['embedding_quality'] = emb_quality

    print(f"\n  Intra-class distance (mean): {emb_quality['intra_class_mean']:.4f}  ← Lower = tighter clusters")
    print(f"  Intra-class distance (std):  {emb_quality['intra_class_std']:.4f}")
    print(f"  Inter-class distance (mean): {emb_quality['inter_class_mean']:.4f}  ← Higher = better separation")
    print(f"  Inter-class distance (std):  {emb_quality['inter_class_std']:.4f}")
    print(f"  Separation Ratio:            {emb_quality['separation_ratio']:.4f}  ← Higher is better (>1.0)")
    print(f"\n  Interpretation: Ratio = {emb_quality['separation_ratio']:.2f} means embeddings of different")
    print(f"                  epitopes are {emb_quality['separation_ratio']:.2f}x farther apart than same epitopes")

    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE! - SUMMARY")
    print("=" * 80)
    print(f"\n📊 KEY RESULTS (Test Set):")
    print(f"   Recall@1:  {retrieval_metrics_test['Recall@1']:.3f}  ({retrieval_metrics_test['Recall@1']*100:.1f}% perfect predictions)")
    print(f"   Recall@5:  {retrieval_metrics_test['Recall@5']:.3f}  ({retrieval_metrics_test['Recall@5']*100:.1f}% correct in top-5)")
    print(f"   Recall@10: {retrieval_metrics_test['Recall@10']:.3f}  ({retrieval_metrics_test['Recall@10']*100:.1f}% correct in top-10)")
    print(f"   MRR:       {retrieval_metrics_test['MRR']:.3f}  (avg rank: {1/retrieval_metrics_test['MRR']:.2f})")
    print(f"\n💡 Model Quality: ", end="")
    if retrieval_metrics_test['Recall@1'] >= 0.7:
        print("EXCELLENT - Most TCRs get correct epitope as top prediction")
    elif retrieval_metrics_test['Recall@1'] >= 0.5:
        print("GOOD - Many TCRs get correct epitope in top predictions")
    elif retrieval_metrics_test['Recall@5'] >= 0.7:
        print("MODERATE - Model needs refinement but shows promise")
    else:
        print("NEEDS IMPROVEMENT - Consider model architecture or data quality")
    print(f"\n📁 Plots saved to: {save_dir}/")
    print("=" * 80)

    return results
