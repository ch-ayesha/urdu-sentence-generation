"""Word-level LSTM encoder-decoder, the same family of model as the original thesis.

  python src/lstm_baseline.py --split random
  python src/lstm_baseline.py --split unseen_obj
Writes results/lstm_<split>_metrics.json and results/lstm_<split>_predictions.jsonl
"""
import argparse, json, os, random, time
from collections import Counter
import torch
import torch.nn as nn
from scoring import load_jsonl, score, save_predictions

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<s>", "</s>"


class Vocab:
    def __init__(self, seqs, min_freq=1):
        c = Counter(t for s in seqs for t in s)
        self.itos = [PAD, UNK, BOS, EOS] + sorted(t for t, n in c.items() if n >= min_freq)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def enc(self, toks):
        return [self.stoi.get(t, 1) for t in toks]

    def dec(self, ids):
        out = []
        for i in ids:
            if i == 3:
                break
            if i > 3:
                out.append(self.itos[i])
        return out


def src_tokens(row):
    # field markers let the model know which word is the subject, verb and object
    return (["<S>"] + row["subject"].split() + ["<V>"] + row["verb"].split()
            + ["<O>"] + row["object"].split())


class Seq2Seq(nn.Module):
    def __init__(self, n_src, n_tgt, emb=256, hid=512, attention=False):
        super().__init__()
        self.attention = attention
        self.src_emb = nn.Embedding(n_src, emb, padding_idx=0)
        self.tgt_emb = nn.Embedding(n_tgt, emb, padding_idx=0)
        self.enc = nn.LSTM(emb, hid, batch_first=True)
        self.dec = nn.LSTM(emb, hid, batch_first=True)
        self.out = nn.Linear(hid * (2 if attention else 1), n_tgt)

    def encode(self, src):
        h, (hn, cn) = self.enc(self.src_emb(src))
        return h, (hn, cn)

    def step(self, y, state, enc_h, src_mask):
        o, state = self.dec(self.tgt_emb(y), state)
        if self.attention:
            att = torch.bmm(o, enc_h.transpose(1, 2)).masked_fill(~src_mask[:, None, :], -1e9)
            ctx = torch.bmm(att.softmax(-1), enc_h)
            o = torch.cat([o, ctx], -1)
        return self.out(o), state

    def forward(self, src, tgt_in):
        enc_h, state = self.encode(src)
        logits, _ = self.step(tgt_in, state, enc_h, src != 0)
        return logits

    @torch.no_grad()
    def greedy(self, src, max_len=20):
        enc_h, state = self.encode(src)
        y = torch.full((src.size(0), 1), 2, dtype=torch.long, device=src.device)
        outs = []
        for _ in range(max_len):
            logits, state = self.step(y, state, enc_h, src != 0)
            y = logits[:, -1].argmax(-1, keepdim=True)
            outs.append(y)
        return torch.cat(outs, 1).tolist()


def pad(seqs):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [0] * (m - len(s)) for s in seqs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random", choices=["random", "unseen_obj"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--attention", action="store_true",
                    help="add dot-product attention (the thesis model had none)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = f"data/splits/{a.split}"
    tr, va, te = (load_jsonl(f"{d}/{p}.jsonl") for p in ["train", "val", "test"])

    # one training pair per reference sentence
    pairs = [(src_tokens(r), ref.split()) for r in tr for ref in r["references"]]
    sv, tv = Vocab([p[0] for p in pairs]), Vocab([p[1] for p in pairs])
    model = Seq2Seq(len(sv.itos), len(tv.itos), attention=a.attention).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    lossf = nn.CrossEntropyLoss(ignore_index=0)

    def predict(rows):
        model.eval(); preds = []
        for i in range(0, len(rows), 256):
            b = rows[i:i + 256]
            ids = model.greedy(pad([sv.enc(src_tokens(r)) for r in b]).to(dev))
            preds += [" ".join(tv.dec(x)) for x in ids]
        return preds

    best, best_state = -1, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); random.shuffle(pairs); tot = 0
        for i in range(0, len(pairs), a.batch_size):
            b = pairs[i:i + a.batch_size]
            src = pad([sv.enc(s) for s, _ in b]).to(dev)
            tgt = pad([[2] + tv.enc(t) + [3] for _, t in b]).to(dev)
            logits = model(src, tgt[:, :-1])
            loss = lossf(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(b)
        val = score(predict(va), va)["chrF"]
        print(f"epoch {ep:2d} loss {tot / len(pairs):.3f} val chrF {val:.1f}", flush=True)
        if val > best:
            best, best_state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    preds = predict(te)
    m = score(preds, te)
    name = "lstm_attn" if a.attention else "lstm"
    m.update(model=name, split=a.split, train_minutes=round((time.time() - t0) / 60, 1))
    os.makedirs("results", exist_ok=True)
    json.dump(m, open(f"results/{name}_{a.split}_metrics.json", "w"), indent=2)
    save_predictions(preds, te, f"results/{name}_{a.split}_predictions.jsonl")
    print(json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
