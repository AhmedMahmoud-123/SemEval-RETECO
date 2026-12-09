# RETECO SemEval-2027 — Track 1a: Temporal-Grounded Retrieval

This repository contains a two-part experimental retrieval pipeline for **RETECO SemEval-2027 Track 1a**. The project investigates how lexical retrieval, dense retrieval, query-encoder fine-tuning, LLM-assisted query planning, and a neural retriever can be combined to improve temporal-grounded passage retrieval across the 13 RETECO domains.

The experiments are implemented as Kaggle notebooks and use the RETECO v1.1 Track 1 dataset.

## Notebooks

| Notebook | Purpose | Main result |
|---|---|---|
| `semeval-reteco-task-1a-part1.ipynb` | Establishes the BM25 and BGE-small baselines, evaluates weighted RRF, and investigates reranking, LLM query planning, and fine-tuning the BGE query encoder. | Produces cached document embeddings and retrieval runs used by the later experiments, along with ablation results and a fine-tuned BGE hybrid run. |
| `semevel-reteco-task-1a-part2.ipynb` | Continues from cached retrieval artifacts, implements chunked dense retrieval, fine-tunes BGE, and adds DIVER Retriever 4B rescoring. | Compares the fine-tuned hybrid, DIVER-only rescoring, and their fused system; exports per-domain TREC runs, metrics, and bootstrap results. |

**Run Part 1 before Part 2.** Part 2 is designed to restore and reuse the generated cache files rather than rebuild all baseline artifacts from scratch. Its setup cell expects a Kaggle input backup whose extracted contents include both a `cache/` directory and a `reteco_final_outputs/` directory. If there are no previous final outputs, an empty `reteco_final_outputs/` directory can be included alongside the cache when preparing that backup.

> **Filename note:** The uploaded Part 2 notebook currently uses `semevel` (rather than `semeval`) in its filename. The README uses that exact filename; consider renaming it for consistency before publishing the repository.

## Retrieval pipeline

### Part 1 — Baselines and encoder/query-planning experiments

1. **BM25 retrieval:** uses the prebuilt RETECO Lucene indexes through Pyserini with `k1 = 0.9` and `b = 0.4`.
2. **Dense retrieval:** uses `BAAI/bge-small-en-v1.5`. Document embeddings are normalized and cached as NumPy `.npy` files; query text is cleaned and prefixed with BGE's retrieval instruction.
3. **Hybrid retrieval:** combines BM25 and dense rankings using weighted Reciprocal Rank Fusion (RRF). The dense weight is selected using the training split and then held fixed for development evaluation.
4. **Cross-encoder ablation:** tests `BAAI/bge-reranker-base` on the top-100 hybrid candidates.
5. **LLM query planning:** uses `Qwen/Qwen2.5-3B-Instruct` to generate up to three shorter search queries from a long query. The original and planned-query rankings are fused.
6. **BGE query-encoder fine-tuning:** fine-tunes the query encoder using training queries and relevance judgments while keeping the cached document embeddings frozen. A held-out portion of the training data is used for validation and model/epoch selection.
7. **Fine-tuned BGE plus query planning:** evaluates whether query planning adds value after query-encoder fine-tuning, including alternative ways of encoding the planned queries.

### Part 2 — DIVER rescoring and final evaluation

1. Restores cached document embeddings and baseline train/development retrieval runs.
2. Loads the RETECO corpus and performs dense retrieval in document chunks to limit GPU memory usage.
3. Fine-tunes and evaluates the BGE query encoder, then builds the fine-tuned BGE + BM25 hybrid.
4. Uses `AQ-MedAI/Diver-Retriever-4B-1020` to rescore the top **100** candidates for each query.
5. Selects the DIVER fusion weight on held-out training validation data, then freezes it for the final development evaluation.
6. Compares three systems: **FT hybrid**, **DIVER rescoring top-100**, and **FT hybrid + DIVER**.
7. Runs paired, domain-stratified bootstrap analysis and exports TREC-format runs and per-domain metrics.

## Evaluation protocol

- **Dataset:** RETECO v1.1, Track 1 (`track1_tempo`).
- **Coverage:** all 13 domains.
- **Primary metric:** macro-averaged nDCG@10.
- **Secondary metric:** macro-averaged Recall@100.
- **Macro averaging:** calculate the metric separately for each domain, then take the mean across the 13 domains. This gives each domain equal weight rather than weighting domains by their number of queries.
- **Tuning discipline:** retrieval and fusion hyperparameters are selected using training data or a held-out validation subset of training data. The development split is used for final comparison, not for selecting the DIVER fusion weight.
- **Significance analysis:** Part 2 uses paired resampling within domains and reports confidence intervals, query-weighted gain, domain wins, and a binomial sign-test result.

Development-set results should be described as **DEV results**; they are not a guarantee of performance on a hidden test set.

## Environment and requirements

The notebooks are written for **Kaggle Notebooks**, not as standalone local Python scripts. They use Kaggle paths such as `/kaggle/input` and `/kaggle/working`.

Recommended environment:

- A Kaggle notebook session with **Internet** enabled so the RETECO dataset and model checkpoints can be downloaded.
- A Kaggle **GPU accelerator**. Part 2 explicitly stops if CUDA is unavailable, and the DIVER 4B stage is resource-intensive.
- Sufficient disk space for the corpus, document embeddings, model checkpoints, cached retrieval runs, and final exports. The cache can become large.

The notebooks install most additional Python dependencies in their setup cells.

| Notebook | Main dependencies / runtime requirements |
|---|---|
| Part 1 | Java 21, `sentence-transformers`, `pyserini`, `pytrec_eval-terrier`, `scipy`, plus the standard Kaggle scientific-Python stack. |
| Part 2 | Kaggle PyTorch with CUDA, `sentence-transformers`, `pytrec_eval-terrier`, `transformers`, `accelerate`, `huggingface_hub`, and `scipy`. |

The models and dataset are downloaded from their public repositories when required:

- [RETECO SemEval-2027 dataset](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027)
- [BGE-small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [BGE reranker base](https://huggingface.co/BAAI/bge-reranker-base)
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [DIVER Retriever 4B](https://huggingface.co/AQ-MedAI/Diver-Retriever-4B-1020)

## How to run

### 1. Run Part 1

1. Upload or open `semeval-reteco-task-1a-part1.ipynb` in Kaggle.
2. Enable Internet and select a GPU accelerator.
3. Run the notebook from top to bottom, keeping the cells in order because later sections reuse variables and cached artifacts created earlier.
4. Keep `QUICK_TEST = False` for the full 13-domain experiment. Setting it to `True` processes only the first three domains and is intended as a quick resource check; its macro score is not comparable to a full 13-domain result.
5. The cross-encoder reranker can be skipped by setting `RUN_RERANKER = False`. The query-planning experiment can reuse cached plans on subsequent runs.
6. Keep the generated `/kaggle/working/cache` directory and the notebook's output files. They are needed for the continuation in Part 2.

### 2. Prepare the Part 2 artifact backup

Part 2 searches Kaggle inputs for a backup directory containing:

```text
cache/
reteco_final_outputs/
```

The `cache/` directory must contain, at minimum, the per-domain document-embedding files (`<domain>_<count>.npy`) and the cached baseline run files (`runs_<domain>_dev.pkl` and `runs_<domain>_train.pkl`). Preserve the full cache when possible because it also contains fine-tuned models, checkpoints, and other reusable experiment artifacts.

Package the directories in a ZIP or Kaggle Dataset, attach that dataset to the Part 2 notebook, and confirm that it appears under `/kaggle/input`. The setup code extracts ZIP files and restores the two directories into `/kaggle/working`.

### 3. Run Part 2

1. Upload or open `semevel-reteco-task-1a-part2.ipynb` in Kaggle.
2. Attach the artifact backup as a notebook input.
3. Enable Internet and a GPU accelerator with enough available memory for the selected models.
4. Run the notebook from top to bottom. The setup validates that all 13 domains have the required embedding and train/development run caches before continuing.
5. The optional Qwen temporal-gap experiment is controlled by `RUN_GAP_SMOKE`. Set it to `False` to skip that experiment when focusing on the main retrieval pipeline.
6. Allow the DIVER validation stage to select its fusion weight before the final DEV scoring and export sections run.

**Tip:** Kaggle sessions can disconnect or run out of GPU/RAM. The notebooks cache expensive stages by domain so completed work can be reused. When resuming, restore the artifact backup first and rerun the setup cells before continuing with the required later sections.

## Outputs

### Part 1

Typical outputs are written under `/kaggle/working/`:

- `cache/` — document embeddings, BM25/dense run caches, query plans, and fine-tuned encoder artifacts.
- `run_dev_1a/` — per-domain hybrid TREC runs from the baseline experiment.
- `dev_results.csv` — BM25, dense, and hybrid baseline comparison.
- `dev_rerank.csv` — cross-encoder reranking ablation results.
- `dev_plan.csv` — query-planning experiment results.
- `dev_ft_plan.csv` and `ablation_final.csv` — fine-tuned encoder / query-planning comparisons.
- `run_dev_ft_hybrid.trec` — a combined TREC run for the fine-tuned BGE hybrid.

### Part 2

Final artifacts are written under `/kaggle/working/reteco_final_outputs/`:

```text
reteco_final_outputs/
├── final_system_comparison.csv
├── bootstrap_results.json
├── ft_hybrid/
│   ├── metrics.csv
│   └── track1_tempo/<domain>/run_1a_dev.trec
├── diver_only/
│   ├── metrics.csv
│   └── track1_tempo/<domain>/run_1a_dev.trec
└── ft_hybrid_diver/
    ├── metrics.csv
    └── track1_tempo/<domain>/run_1a_dev.trec
```

The notebook also creates `/kaggle/working/reteco_backup_manifest.json`, which inventories the cached and exported files, including their sizes. The selected DIVER validation configuration and intermediate outputs are stored in `cache/`.

## Important configuration notes

- **Do not tune on DEV:** keep the training/validation selection stages separate from the final development evaluation.
- **Full-domain evaluation:** use all 13 domains for reported macro scores. The Part 1 quick-test option is for debugging only.
- **GPU memory:** Part 2 processes document embeddings in chunks and releases models between stages, but the DIVER 4B model still requires a capable GPU environment.
- **Hugging Face authentication:** the referenced dataset and models are public. A token is generally optional. If you use a Kaggle Secret named `HF_TOKEN`, do not hard-code it in the notebook or commit it to GitHub; remove an invalid token if it causes authentication errors on public downloads.
- **Backups:** keep the cache and exported runs outside the temporary Kaggle session by saving notebook outputs or packaging them as a Kaggle Dataset.

## References

- [RETECO task page](https://datascienceuibk.github.io/RETECO/task.html)
- [RETECO official repository and starter kit](https://github.com/DataScienceUIBK/RETECO)
- [RETECO dataset on Hugging Face](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027)

---

**Project:** RETECO SemEval-2027 — Track 1a (Temporal-Grounded Information Retrieval)
