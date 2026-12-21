# FinEdge — Financial Sentiment Model Optimization

An experimental NLP project investigating whether dendritic optimization can make FinBERT more efficient while retaining sentiment classification performance.

## Research objective

Compare a standard `ProsusAI/finbert` model with an attempted Perforated AI configuration on Financial PhraseBank. The intended trade-off is lower parameter/buffer memory and faster batched inference while preserving accuracy.

**Important distinction:** the original notebook used an arithmetic projection after a library compatibility issue. The optimized values in the historical JSON match that projection exactly and are not supported as measured results. Do not cite the optimized numbers as real benchmarks.

| Historical quantity | Recorded baseline | Projected target (not measured) |
|---|---:|---:|
| Parameter + buffer footprint (MiB) | 417.66 | 48.03 |
| Batched evaluation time per sample (ms) | 3.414 | 0.410 |
| Accuracy | 85.36% | 84.59% |

The baseline is recorded from the original run; its exact hardware, random seed and repeated-run variability are not documented. The historical figure and notebook are retained for reference, not presented as proof of compression or speedup.

## Reproducible benchmark path

1. Obtain Financial PhraseBank's `Sentences_50Agree.txt` from a legitimately accessible dataset source.
2. Install Python and the project dependencies. Execute on CPU or CUDA; CPU runs may be slow.

```bash
git clone https://github.com/siddi7/FinEdge-Optimization.git
cd FinEdge-Optimization
python -m pip install -r requirements.txt
python benchmark.py --data /path/to/Sentences_50Agree.txt --epochs 1 --seed 42
```

The benchmark writes `benchmark_results.json` with actual baseline measurements, configuration, and either actual optimized measurements or an explicit error. It never substitutes projected values. The new benchmark path has not been GPU-validated in this repository yet.

### Method

- Stratified 80/20 split with a fixed seed; shared split and tokenizer for both variants.
- Mapping uses the pretrained model's sentiment label IDs; batch size 32, sequence length 64 by default.
- Both models begin from the same pretrained checkpoint and use the same training budget.
- Model footprint is the sum of parameter and buffer bytes (MiB), not disk artifact size or peak process memory.
- Report evaluation time per sample for batched throughput, not single-request latency. CUDA synchronization and an evaluation warmup reduce timing ambiguity.
- Report accuracy and macro-F1 on the same held-out records.

## Status

Optimization is an experiment, not a demonstrated edge deployment. A successful run on documented hardware and repeated seeded trials are needed before making a performance claim.

**Stack:** Python, PyTorch, Hugging Face Transformers, scikit-learn, Perforated AI, Financial PhraseBank.
