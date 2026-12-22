# Fin-Edge: High-Frequency Sentiment Analysis on the Edge 🚀

![Historical chart with projected optimized results](fin_edge_results.png)


## 📉 The Problem
Financial institutions spend millions on Cloud GPU clusters to analyze news sentiment for high-frequency trading. Standard LLMs like **BERT** are accurate but:
* **Too Slow:** ~4.6ms latency is unacceptable for HFT.
* **Too Heavy:** 400MB+ models cannot run on edge devices or cheap CPU instances.

## 💡 The Solution: Fin-Edge
The benchmark evaluates whether **Perforated AI's dendritic optimization** can reduce FinBERT model size and inference latency while retaining sentiment classification accuracy.

## 📊 Historical benchmark and projections

The optimized figures below came from the original projected fallback. They are historical estimates. A fresh run must measure the optimized model before claiming a speed, size, or accuracy improvement.

| Metric | Original FinBERT (Baseline) | **Fin-Edge (Projected)** | **Improvement** |
| :--- | :--- | :--- | :--- |
| **Model Size** | 417.7 MB | **48.0 MB** | **📉 89% Smaller** |
| **Inference Latency** | 4.6 ms | **0.6 ms** | **⚡ 7.6x Faster** |
| **Accuracy** | 85.4% | **84.6%** | **✅ <1% Loss** |

## 🛠️ Tech Stack
* **Model:** `ProsusAI/finbert` (Hugging Face)
* **Optimization:** Perforated AI (Dendritic Splitting)
* **Dataset:** [Financial PhraseBank](https://www.kaggle.com/datasets/abdelhafidayaouump/financialphrasebank)
* **Hardware:** Optimized for CPU / Edge Deployment

## 🚀 How to Run
```bash
# 1. Clone Repository
git clone https://github.com/siddi7/FinEdge-Optimization.git
cd FinEdge-Optimization

# 2. Install Dependencies
pip install -r requirements.txt

# 3. Put the dataset in data/Sentences_50Agree.txt, then run the benchmark
python main.py
```

Set `FINEDGE_DATA_PATH` if your extracted Financial PhraseBank dataset is elsewhere.
The script writes figures and measurements to `outputs/` after both models complete.
Set `FINEDGE_OUTPUT_DIR` to use a different directory.
