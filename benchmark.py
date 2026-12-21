"""Run a non-projecting FinBERT comparison; failures remain failures."""
import argparse
import gc
import json
import time
from pathlib import Path


def read_examples(path):
    rows = []
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if "@" not in line:
            continue
        sentence, label = line.rsplit("@", 1)
        label = label.strip().lower()
        if sentence.strip() and label in {"positive", "negative", "neutral"}:
            rows.append((sentence.strip(), label))
    if not rows:
        raise ValueError("No valid Financial PhraseBank examples")
    return rows


def benchmark(args):
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, set_seed

    checkpoint = "ProsusAI/finbert"
    config = AutoConfig.from_pretrained(checkpoint)
    mapping = {str(label).lower(): int(index) for index, label in config.id2label.items()}
    if set(mapping) != {"positive", "negative", "neutral"}:
        raise ValueError(f"Unexpected sentiment label mapping: {mapping}")
    rows = read_examples(args.data)
    texts, labels = zip(*rows)
    y = [mapping[label] for label in labels]
    train_ids, test_ids = train_test_split(list(range(len(rows))), test_size=.2,
                                          random_state=args.seed, stratify=y)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    encoded = tokenizer(list(texts), padding="max_length", truncation=True,
                        max_length=args.max_length, return_tensors="pt")
    targets = torch.tensor(y)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    def loader(indices, shuffle):
        dataset = TensorDataset(encoded["input_ids"][indices], encoded["attention_mask"][indices], targets[indices])
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed))

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def measure(model):
        model.eval()
        data = loader(test_ids, False)
        preds, truth = [], []
        with torch.no_grad():
            warm_ids, warm_mask, _ = next(iter(data))
            model(input_ids=warm_ids.to(device), attention_mask=warm_mask.to(device))
            sync()
            start = time.perf_counter()
            for ids, mask, labels in data:
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                truth.extend(labels.tolist())
            sync()
            elapsed = time.perf_counter() - start
        footprint = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
        return {"accuracy": float(accuracy_score(truth, preds)),
                "macro_f1": float(f1_score(truth, preds, average="macro", zero_division=0)),
                "parameter_buffer_mib": footprint / 1024 ** 2,
                "batched_ms_per_sample": elapsed * 1000 / len(test_ids),
                "test_examples": len(test_ids)}

    def train(model, tracker=None):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        if tracker is not None:
            setter = getattr(tracker, "set_optimizer_instance", None) or getattr(tracker, "setOptimizerInstance", None)
            if setter is None:
                raise RuntimeError("Unsupported Perforated AI optimizer interface")
            setter(optimizer)
        for _ in range(args.epochs):
            for ids, mask, labels in loader(train_ids, True):
                optimizer.zero_grad()
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                             labels=labels.to(device)).loss
                loss.backward()
                optimizer.step()
        return measure(model)

    result = {"configuration": {"checkpoint": checkpoint, "seed": args.seed, "epochs": args.epochs,
                                "batch_size": args.batch_size, "max_length": args.max_length,
                                "device": str(device),
                                "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                                "torch_version": torch.__version__, "train_examples": len(train_ids),
                                "test_examples": len(test_ids), "label_mapping": mapping}}
    set_seed(args.seed)
    baseline = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
    result["baseline"] = {"status": "measured", **train(baseline)}
    del baseline
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.baseline_only:
        result["optimized"] = {"status": "not_attempted"}
        return result
    try:
        from perforatedai import globals_perforatedai as GPA
        from perforatedai import utils_perforatedai as UPA
        set_seed(args.seed)
        optimized = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
        GPA.pc.set_unwrapped_modules_confirmed(True)
        GPA.pc.set_weight_decay_accepted(True)
        GPA.pc.set_debugging_output_dimensions(1)
        optimized = UPA.initialize_pai(optimized)
        result["optimized"] = {"status": "measured", **train(optimized, GPA.pai_tracker)}
    except (Exception, SystemExit) as exc:
        result["optimized"] = {"status": "failed", "error_type": type(exc).__name__,
                               "error": str(exc)[:1000]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local Financial PhraseBank text file")
    parser.add_argument("--output", default="benchmark_results.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length) < 1:
        parser.error("epochs, batch size and max length must be positive")
    result = benchmark(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 1 if result["optimized"]["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
