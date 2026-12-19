# DATA304 Final Project — Which Product Are These Reviews About?

Student ID: **2026952040**

Given five reviews of the same product, the code returns the 10 most likely products out of a catalog of
50,000 products. Best public Kaggle score: **Recall@10 = 0.630** (`2026952040_final.csv`).

## Pipeline

1. **BM25** (`bm25s`, Snowball stemming) and a fine-tuned **E5 bi-encoder** (`intfloat/e5-base`) each search the
   whole catalog. The dense scores are normalized per product (dual softmax: each product answers one query).
2. **Reciprocal Rank Fusion** of the two rankings → top-200 candidates.
3. A **cross-encoder** (E5, listwise loss) and a **late-interaction model** (ColBERT-style, E5) rerank the top-100.
4. **Final RRF fusion** of the first-stage ranking and both rerankers → top-10 submitted to Kaggle.

| Method | Kaggle R@10 | Validation R@10 |
|---|---|---|
| BM25 | 0.300 | 0.363 |
| E5 bi-encoder + per-product normalization | 0.605 | 0.574 |
| RRF (BM25 + bi-encoder) | 0.591 | 0.586 |
| RRF → cross-encoder | 0.505 | 0.494 |
| RRF + cross-encoder + late interaction (**final**) | **0.630** | 0.618 |

## Repository content

| File | Content |
|---|---|
| `project.ipynb` | The whole pipeline: data, BM25, bi-encoder, fusion, rerankers, final submission |
| `README.md` | This file |

## Requirements

- Python 3.10
- An NVIDIA GPU (tested on an **NVIDIA L4**, 24 GB, AWS). Training on CPU is not realistic.
- Packages (installed by the first cell of the notebook):

```bash
pip install torch numpy pandas tqdm bm25s PyStemmer transformers
```

Tested versions: `torch 2.10.0+cu128`, `transformers 5.20`, `bm25s 0.3.17`, `numpy 2.2`.

The pre-trained model `intfloat/e5-base` is downloaded automatically from the Hugging Face Hub.
No external LLM API is used.

## Data

Put the provided files in a folder named `project_release/` next to the notebook:

```
project_release/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

The data files are not included in the repository.

## How to reproduce

Open `project.ipynb` and **run all cells in order, from top to bottom** (in JupyterLab: *Run → Restart Kernel and
Run All Cells*). The last cell writes the final submission:

```
2026952040_final.csv
```

### Option A — use the trained models (fast, ~2 h on an L4)

1. Download the trained models and cached results from Google Drive:
   **https://drive.google.com/drive/folders/14CzcLEEAzMU2uYkolgNuhcC0XRoDY2I7?usp=drive_link**
2. Unzip the archive next to the notebook so that the folder `outputs_e5/` contains `bi_encoder/`,
   `cross_encoder_best/` and `late_interaction.pt`.
3. Set `FORCE_RETRAIN = False` in **every** cell where it appears (configuration cell, before the bi-encoder and
   before the cross-encoder), then run all cells. Trained models and cached rankings are reloaded instead of being
   recomputed.

### Option B — retrain everything (~8–10 h on an L4)

Delete (or rename) the folder `outputs_e5/` and run all cells. Every model is trained again and every intermediate
result is recomputed and cached in `outputs_e5/`.

Approximate running times on an NVIDIA L4: bi-encoder training 1–2 h, encoding 20 min, cross-encoder training
2–3 h, late-interaction training 1–2 h, test reranking about 1.5 h per reranker.

### Resuming after an interruption

Every expensive step saves its result in `outputs_e5/` (`.npy` rankings, embeddings, models). Test reranking is
done in blocks of 1,000 queries and saved after each block. If the kernel stops, run the cells again from the
top: finished steps are reloaded and the reranking resumes where it stopped.

## Reproducibility

- Seeds are fixed for Python, NumPy and PyTorch (`SEED = 42`, `torch.cuda.manual_seed_all`).
- The 80/20 train/validation split is drawn with a seeded generator and saved in `outputs_e5/split_indices.npz`.
- Hyperparameters chosen on validation (RRF weights, normalization temperature and strength, fusion weights) are
  printed by the notebook and either set in the code or selected automatically by the cell that tunes them.
- Small numerical differences can appear between GPUs because of mixed-precision (`float16`) computation.

## Main hyperparameters

| Component | Setting |
|---|---|
| BM25 | k1 = 1.5, b = 0.75, English stop words, Snowball stemmer, top-200 |
| Bi-encoder | E5-base, mean pooling, InfoNCE (τ = 0.05), in-batch + 1 BM25 hard negative, batch 32, lr 2e-5, 2 epochs, review-splitting augmentation |
| Per-product normalization | T = 0.05, λ = 1.0 |
| RRF | k = 60, BM25 weight 1.0, dense weight 1.5 |
| Cross-encoder | E5-base, 1 positive + 7 negatives from the RRF top-100, listwise cross-entropy, lr 1e-5, 3 epochs, reranks top-100 |
| Late interaction | E5-base + 128-d token projection, averaged MaxSim, τ = 0.05, batch 16, lr 1e-5, 2 epochs, reranks top-100 |
