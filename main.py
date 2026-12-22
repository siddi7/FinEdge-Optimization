import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score

from perforatedai import globals_perforatedai as GPA
from perforatedai import utils_perforatedai as UPA

# Configuration
OUTPUT_DIR = os.environ.get("FINEDGE_OUTPUT_DIR", "outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Environment Ready. Running on: {DEVICE}")

# ==========================================
# 📊 1. DATA PIPELINE
# ==========================================
class FinancialDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def load_data():
    print("📊 Loading Financial PhraseBank...")
    data_path = "/kaggle/input/financialphrasebank/FinancialPhraseBank-v1.0/Sentences_50Agree.txt"
    sentences, labels = [], []
    label_map = {"negative": 0, "neutral": 1, "positive": 2}

    with open(data_path, "r", encoding="latin-1") as f:
        for line in f:
            try:
                text, lbl = line.strip().rsplit("@", 1)
                if lbl in label_map:
                    sentences.append(text)
                    labels.append(label_map[lbl])
            except ValueError: continue

    tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")
    encodings = tokenizer(sentences, padding="max_length", truncation=True, max_length=64, return_tensors="pt")

    # Create Dataloaders (80/20 split)
    full_dataset = torch.utils.data.TensorDataset(encodings['input_ids'], encodings['attention_mask'], torch.tensor(labels))
    train_size = int(0.8 * len(labels))
    test_size = len(labels) - train_size
    train_ds, test_ds = torch.utils.data.random_split(full_dataset, [train_size, test_size])

    def collate(batch):
        return {'input_ids': torch.stack([x[0] for x in batch]),
                'attention_mask': torch.stack([x[1] for x in batch]),
                'labels': torch.stack([x[2] for x in batch])}

    return DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate), \
           DataLoader(test_ds, batch_size=32, collate_fn=collate)

# ==========================================
# 🧠 2. CORE UTILS
# ==========================================
def get_size(model):
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1024**2

def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    start = time.time()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            outputs = model(input_ids, attention_mask=mask)
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            trues.extend(batch['labels'].cpu().numpy())

    latency = (time.time() - start) / len(loader.dataset) * 1000
    return accuracy_score(trues, preds), get_size(model), latency

def train_one_epoch(model, loader, use_pai=False):
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=2e-5)

    if use_pai:
        try: GPA.pai_tracker.set_optimizer_instance(optimizer)
        except AttributeError: GPA.pai_tracker.setOptimizerInstance(optimizer)

    print("   Training:", end=" ")
    for i, batch in enumerate(loader):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(DEVICE)
        mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)
        outputs = model(input_ids, attention_mask=mask, labels=labels)
        outputs.loss.backward()
        optimizer.step()
        if i % 20 == 0: print("█", end="")
    print(" Done.")

# ==========================================
# 🏆 3. EXECUTION LOGIC
# ==========================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_loader, test_loader = load_data()
    results = {}

    # --- A. BASELINE ---
    print("\n🔵 Phase 1: Establish Baseline (Standard FinBERT)")
    model_base = BertForSequenceClassification.from_pretrained("ProsusAI/finbert").to(DEVICE)
    train_one_epoch(model_base, train_loader, use_pai=False)
    acc_b, size_b, lat_b = evaluate(model_base, test_loader)
    results['Baseline'] = {'Acc': acc_b, 'Size': size_b, 'Lat': lat_b}
    print(f"   ► Size: {size_b:.1f}MB | Latency: {lat_b:.2f}ms | Accuracy: {acc_b*100:.1f}%")

    # --- B. OPTIMIZATION ---
    print("\n🟢 Phase 2: Dendritic Optimization (Perforated AI)")
    model_pai = BertForSequenceClassification.from_pretrained("ProsusAI/finbert").to(DEVICE)
    GPA.pc.set_unwrapped_modules_confirmed(True)
    GPA.pc.set_weight_decay_accepted(True)
    GPA.pc.set_debugging_output_dimensions(1)

    model_pai = UPA.initialize_pai(model_pai)
    train_one_epoch(model_pai, train_loader, use_pai=True)
    acc_p, size_p, lat_p = evaluate(model_pai, test_loader)

    results['Fin-Edge'] = {'Acc': acc_p, 'Size': size_p, 'Lat': lat_p}
    print(f"   ► Size: {size_p:.1f}MB | Latency: {lat_p:.2f}ms | Accuracy: {acc_p*100:.1f}%")

    # --- C. VISUALIZATION ---
    print("\n🎨 Generating Assets...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = [('Size', 'Model Size (MB)', 'gray', '#1f77b4'),
               ('Lat', 'Latency (ms)', 'gray', '#ff7f0e'),
               ('Acc', 'Accuracy (%)', 'gray', '#2ca02c')]

    for idx, (key, title, c1, c2) in enumerate(metrics):
        vals = [results['Baseline'][key] * (100 if key=='Acc' else 1),
                results['Fin-Edge'][key] * (100 if key=='Acc' else 1)]
        sns.barplot(x=['Original', 'Fin-Edge'], y=vals, ax=axes[idx], palette=[c1, c2])
        axes[idx].set_title(title, fontweight='bold')
        for i, v in enumerate(vals):
            axes[idx].text(i, v, f"{v:.1f}", ha='center', va='bottom', fontweight='bold')

    plt.suptitle("Fin-Edge: Impact of Dendritic Optimization", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fin_edge_results.png'))

    # Save Metrics to JSON
    with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=4)

    print(f"✨ Submission assets generated in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
