"""Fine-tune a pretrained multilingual transformer (mT5) on the same splits.

  python src/train_mt5.py --split random
  python src/train_mt5.py --split unseen_obj
Writes results/mt5_<split>_metrics.json and results/mt5_<split>_predictions.jsonl
Note: mT5 is unstable in fp16, so training uses fp32 (bf16 if the GPU supports it).
"""
import argparse, json, os, time
import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
from scoring import load_jsonl, score, save_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random", choices=["random", "unseen_obj"])
    ap.add_argument("--model", default="google/mt5-small")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    d = f"data/splits/{a.split}"
    tr, va, te = (load_jsonl(f"{d}/{p}.jsonl") for p in ["train", "val", "test"])

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model)

    def to_ds(rows, expand):
        if expand:   # one training example per reference
            data = [{"src": r["input"], "tgt": ref} for r in rows for ref in r["references"]]
        else:
            data = [{"src": r["input"], "tgt": r["references"][0]} for r in rows]
        ds = Dataset.from_list(data)
        return ds.map(lambda b: {**tok(b["src"], max_length=48, truncation=True),
                                 "labels": tok(text_target=b["tgt"], max_length=48,
                                               truncation=True)["input_ids"]},
                      batched=True, remove_columns=["src", "tgt"])

    train_ds, val_ds = to_ds(tr, True), to_ds(va, False)
    steps = -(-len(train_ds) // a.batch_size) * a.epochs
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = Seq2SeqTrainingArguments(
        output_dir=f"checkpoints/mt5_{a.split}", per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=64, learning_rate=a.lr, num_train_epochs=a.epochs,
        weight_decay=0.01, warmup_steps=int(0.05 * steps), eval_strategy="epoch", save_strategy="no",
        predict_with_generate=False,
        bf16=bf16, fp16=False, logging_steps=50, report_to="none", seed=a.seed)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds,
                             eval_dataset=val_ds,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model),
                             processing_class=tok)
    t0 = time.time()
    trainer.train()

    model.eval()
    dev = model.device
    preds = []
    for i in range(0, len(te), 64):
        enc = tok([r["input"] for r in te[i:i + 64]], return_tensors="pt", padding=True,
                  truncation=True, max_length=48).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=40, num_beams=4)
        preds += tok.batch_decode(out, skip_special_tokens=True)

    m = score(preds, te)
    m.update(model="mt5-small", split=a.split, train_minutes=round((time.time() - t0) / 60, 1))
    os.makedirs("results", exist_ok=True)
    json.dump(m, open(f"results/mt5_{a.split}_metrics.json", "w"), indent=2)
    save_predictions(preds, te, f"results/mt5_{a.split}_predictions.jsonl")
    print(json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
