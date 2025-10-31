# TCR-Epitope-MHC Binding Prediction with Metric Learning

A deep learning model for predicting T-cell receptor (TCR) binding to peptide-MHC (pMHC) complexes using metric learning and contrastive learning approaches.

## Overview

This model uses **metric learning** to learn embeddings where matching TCR-pMHC pairs are close together in the embedding space. It leverages:

- **ESM2 protein language model** for sequence embeddings (two variants: 8M and 650M parameters)
- **Cross-attention architecture** for TCR-epitope-MHC feature integration
- **InfoNCE contrastive loss** for learning discriminative embeddings
- **Gene embeddings** (TRAV, TRBV, TRAJ, TRBJ)
- **MHC allele embeddings** for pMHC context

Unlike generative models, this is a **binding prediction model** that determines whether a TCR will bind to a specific pMHC complex.

## Model Architecture

```
Input Features:
├── TRA CDR3 sequence → ESM2 embeddings (320D or 1280D)
├── TRB CDR3 sequence → ESM2 embeddings (320D or 1280D)
├── TRAV gene → Embedding (32D)
├── TRBV gene → Embedding (32D)
├── TRAJ gene → Embedding (32D)
├── TRBJ gene → Embedding (32D)
├── Epitope sequence → ESM2 embeddings (320D or 1280D)
└── MHC allele → Embedding (64D)

TCR Encoder:
├── Cross-attention between TRA and TRB CDR3
├── Gene-conditioned attention
└── Output: TCR embedding (256D)

Epitope-MHC Encoder:
├── Combine epitope ESM2 features + MHC embedding
├── Projection layers
└── Output: pMHC embedding (256D)

Metric Learning:
├── Cosine similarity between TCR and pMHC embeddings
├── InfoNCE contrastive loss
└── Prediction: Binding score (similarity)
```

## Model Variants

### 1. ESM2-t6-8M (Lightweight)
- **Parameters**: ~8M
- **Embedding dimension**: 320D
- **Model size**: 26 MB
- **GPU memory**: < 8 GB
- **Use case**: Fast inference, limited resources

### 2. ESM2-t33-650M (High Performance)
- **Parameters**: ~650M
- **Embedding dimension**: 1280D
- **Model size**: 198 MB
- **GPU memory**: < 24 GB
- **Use case**: Maximum accuracy

## Performance Metrics

### Dataset
- **Total samples**: 10,000 TCR-pMHC pairs
- **Training set**: 7,004 samples (70%)
- **Validation set**: 1,496 samples (15%)
- **Test set**: 1,500 samples (15%)
- **Unique pMHC combinations**: 146 epitope-MHC pairs
- **Stratified split**: Ensures balanced representation across pMHC complexes

### ESM2-t6-8M Results (Test Set)

The lightweight 8M parameter model achieves strong retrieval performance:

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Recall@1** | **38.0%** | Correct pMHC in top-1 prediction |
| **Recall@3** | **66.5%** | Correct pMHC in top-3 predictions |
| **Recall@5** | **79.8%** | Correct pMHC in top-5 predictions |
| **Recall@10** | **92.4%** | Correct pMHC in top-10 predictions |

**Key Insights**:
- Fast inference with minimal GPU memory (< 8 GB)
- Good retrieval accuracy for screening applications
- Suitable for high-throughput TCR repertoire analysis
- Nearly perfect recall at top-20 (94.9%)

### ESM2-t33-650M Results (Test Set)

The high-capacity 650M parameter model delivers superior performance:

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Recall@1** | **43.8%** | Correct pMHC in top-1 prediction |
| **Recall@3** | **73.3%** | Correct pMHC in top-3 predictions |
| **Recall@5** | **84.6%** | Correct pMHC in top-5 predictions |
| **Recall@10** | **96.1%** | Correct pMHC in top-10 predictions |
| **Recall@20** | **99.6%** | Correct pMHC in top-20 predictions |
| **Recall@30** | **100.0%** | Perfect recall at top-30 |

**Key Insights**:
- +5.8% improvement in Recall@1 over ESM2-8M
- +6.8% improvement in Recall@3
- Nearly perfect retrieval at top-10 (96.1%)
- Best for applications requiring highest accuracy

### Model Performance Comparison

| Metric | ESM2-8M | ESM2-650M | Improvement |
|--------|---------|-----------|-------------|
| Recall@1 | 38.0% | 43.8% | **+5.8%** |
| Recall@3 | 66.5% | 73.3% | **+6.8%** |
| Recall@5 | 79.8% | 84.6% | **+4.8%** |
| Recall@10 | 92.4% | 96.1% | **+3.7%** |
| Model Size | 26 MB | 198 MB | 7.6x larger |
| Inference Speed | Fast | Moderate | ~8x slower |
| GPU Memory | < 8 GB | < 24 GB | 3x more |

### Practical Interpretation

**What do these metrics mean?**

- **Recall@1 = 43.8%**: When you have a TCR, there's a 43.8% chance the correct pMHC is the #1 ranked match
- **Recall@10 = 96.1%**: 96.1% of the time, you only need to experimentally validate the top-10 candidates to find the match
- **Use case for R@5 = 84.6%**: For 5-plex experimental validation, you'd find the correct pMHC in 84.6% of cases

**Choosing a Model**:
- **Use ESM2-8M** for: High-throughput screening, limited compute, real-time applications
- **Use ESM2-650M** for: Maximum accuracy, research applications, when compute is available

### Evaluation Metrics Used

- **Recall@K**: Percentage of times the correct pMHC appears in top-K predictions
- **Contrastive Accuracy**: Percentage of correct TCR-to-pMHC matches in contrastive learning
- **Embedding Quality**: t-SNE/UMAP visualization of learned embeddings
- **Per-Epitope Analysis**: Performance breakdown by individual epitope-MHC pairs

## Installation

### Requirements

```bash
pip install torch>=2.0.0
pip install transformers>=4.30.0
pip install pandas
pip install scikit-learn
pip install matplotlib
pip install seaborn
pip install umap-learn
```

### Model Files

Large model checkpoints are tracked with Git LFS:
- `model/TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_8M/best_tcr_epitope_mhc_matcher.pth` (26 MB)
- `model/TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_650M/best_tcr_epitope_mhc_matcher.pth` (198 MB)

Make sure to install Git LFS before cloning:
```bash
git lfs install
git clone <repository-url>
```

## Usage

### Loading the Model

```python
import torch
from transformers import AutoTokenizer, EsmModel

# Load ESM2 model (8M variant)
esm_model = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D")
tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")

# Load trained model
checkpoint = torch.load('model/TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_8M/best_tcr_epitope_mhc_matcher.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

### Predicting TCR-pMHC Binding

```python
# Prepare input data
tcr_batch = {
    'tra_cdr3_ids': torch.tensor([[...]]),  # TRA CDR3 tokenized
    'trb_cdr3_ids': torch.tensor([[...]]),  # TRB CDR3 tokenized
    'trav': torch.tensor([14]),
    'trbv': torch.tensor([29]),
    'traj': torch.tensor([5]),
    'trbj': torch.tensor([2]),
    'epitope_ids': torch.tensor([[...]]),    # Epitope tokenized
    'mhc_allele': torch.tensor([10])
}

# Get embeddings
with torch.no_grad():
    tcr_embedding = model.encode_tcr(tcr_batch)
    pmhc_embedding = model.encode_pmhc(tcr_batch)

    # Compute similarity score
    similarity = torch.nn.functional.cosine_similarity(
        tcr_embedding, pmhc_embedding, dim=1
    )

    binding_score = similarity.item()
    print(f"Binding score: {binding_score:.4f}")

    # Threshold for binding prediction
    is_binding = binding_score > 0.5
    print(f"Prediction: {'Binding' if is_binding else 'Non-binding'}")
```

### Batch Retrieval: Find Best pMHC for a TCR

```python
# Given one TCR, find best matching pMHC from candidates
tcr_embedding = model.encode_tcr(tcr_batch)  # (1, 256)
pmhc_embeddings = model.encode_pmhc(pmhc_candidates)  # (N, 256)

# Compute all similarities
similarities = torch.nn.functional.cosine_similarity(
    tcr_embedding.unsqueeze(1),  # (1, 1, 256)
    pmhc_embeddings.unsqueeze(0),  # (1, N, 256)
    dim=2
).squeeze(0)  # (N,)

# Get top-K matches
top_k = 5
top_k_scores, top_k_indices = torch.topk(similarities, k=top_k)

for rank, (idx, score) in enumerate(zip(top_k_indices, top_k_scores), 1):
    print(f"{rank}. pMHC #{idx}: {score:.4f}")
```

## Training

The model was trained using:
- **Dataset**: 146 pMHC complexes with TCR binding data
- **Loss**: InfoNCE contrastive loss
- **Strategy**: Contrastive learning with in-batch negatives
- **Optimizer**: AdamW
- **Data augmentation**: Random negative sampling

See the notebooks for full training pipeline:
- `TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_8M.ipynb`
- `TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_650M.ipynb`

## Evaluation

The notebooks include comprehensive evaluation:

### Section 6: Evaluation Metrics
- Contrastive accuracy (TCR-to-pMHC and pMHC-to-TCR)
- Top-K retrieval performance
- Embedding visualization (t-SNE, UMAP)
- Confusion matrices

### Section 8: Inference
- Load trained model
- Single sample prediction
- Batch retrieval
- Confidence scoring

## Files

- `TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_8M.ipynb` - ESM2-8M variant
- `TCR_model_modeling - Epitope_MHC_MetricLearning - CrossAttention - fundation_ESM2_650M.ipynb` - ESM2-650M variant
- `comprehensive_evaluation_metrics.py` - Evaluation utilities
- `data/full_training_set_146pmhc_For_classification.csv` - Training data
- `model/` - Trained model checkpoints (Git LFS)

## Model Summary

| Feature | ESM2-8M | ESM2-650M |
|---------|---------|-----------|
| Parameters | ~8M | ~650M |
| Embedding Dim | 320D | 1280D |
| Model Size | 26 MB | 198 MB |
| GPU Memory | < 8 GB | < 24 GB |
| Inference Speed | Fast | Moderate |
| **Recall@1** | **38.0%** | **43.8%** |
| **Recall@5** | **79.8%** | **84.6%** |
| **Recall@10** | **92.4%** | **96.1%** |
| Best For | High-throughput | Maximum accuracy |

## Key Differences from Epitope Generation Model

This model **predicts binding** (classification/retrieval) rather than **generating epitopes**:
- **Task**: Binary/ranking (does TCR bind to pMHC?)
- **Architecture**: Dual encoder with metric learning
- **Output**: Similarity score (0-1)
- **Loss**: InfoNCE contrastive loss
- **Use case**: Screen TCR candidates against known pMHC complexes

The epitope generation model:
- **Task**: Sequence generation
- **Architecture**: Encoder-decoder with autoregressive transformer
- **Output**: Epitope sequence (amino acids)
- **Loss**: Cross-entropy
- **Use case**: Predict what epitope a TCR will recognize

## Citation

If you use this model in your research, please cite:

```bibtex
@software{tcr_pmhc_matcher,
  title = {TCR-Epitope-MHC Binding Prediction with Metric Learning},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/tcr-pmhc-matcher}
}
```

## License

[Specify your license here]

## Acknowledgments

- ESM2 protein language model by Meta AI
- Built with PyTorch and HuggingFace Transformers
