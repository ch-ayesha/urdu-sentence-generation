"""Clean the SOV dataset and build two evaluation splits.

  random      : unique (subject, verb, object) inputs split 80/10/10 at random.
                Measures how well a model reproduces patterns it has seen.
  unseen_obj  : 15% of objects are held out completely; every input that uses them is in test.
                Measures generalisation to words the model never saw paired with any template.

Inputs that appear several times with different sentences are merged, and all their sentences
are kept as multiple references for evaluation.
Output: data/splits/{random,unseen_obj}/{train,val,test}.jsonl
"""
import argparse, json, os, random, re, unicodedata
import pandas as pd

DIACRITICS = re.compile(r"[ً-ْٰ]")


def norm(s: str) -> str:
    """Unicode NFKC (maps Arabic presentation forms to base letters) and tidy whitespace."""
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace("‌", " ").replace("‍", "")
    return re.sub(r"\s+", " ", s).strip()


def eval_norm(s: str) -> str:
    """Extra normalisation used only for scoring: drop diacritics and final punctuation."""
    s = DIACRITICS.sub("", norm(s))
    s = re.sub(r"\s*[۔.!?؟]+\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def make_input(subj, verb, obj):
    return f"subject: {subj} | verb: {verb} | object: {obj}"


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"subjects": "subject", "verbs": "verb", "objects": "object", "sentences": "sentence"})
    df = df.dropna(subset=["sentence"])
    for c in ["subject", "verb", "object"]:
        df[c] = df[c].fillna("-").map(norm)
    df["sentence"] = df["sentence"].map(norm)
    df = df[df.sentence.str.len() > 0].drop_duplicates()
    grouped = (df.groupby(["subject", "verb", "object"]).sentence
               .apply(lambda s: list(dict.fromkeys(s))).reset_index(name="references"))
    grouped["input"] = [make_input(*r) for r in zip(grouped.subject, grouped.verb, grouped.object)]
    return df, grouped


def write(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sov_urdu_sentences.csv")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heldout_obj_frac", type=float, default=0.15)
    a = ap.parse_args()

    raw, g = load(a.data)
    print(f"raw rows: {len(raw)} | unique inputs: {len(g)} | inputs with >1 reference: "
          f"{(g.references.str.len() > 1).sum()}")
    cols = ["input", "subject", "verb", "object", "references"]

    # random split
    g = g.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    n = len(g); n_tr, n_va = int(0.8 * n), int(0.1 * n)
    for name, part in [("train", g[:n_tr]), ("val", g[n_tr:n_tr + n_va]), ("test", g[n_tr + n_va:])]:
        write(part[cols], f"{a.out}/random/{name}.jsonl")

    # unseen-object split: hold out whole objects (excluding the '-' placeholder)
    objs = sorted(o for o in g.object.unique() if o != "-")
    rnd = random.Random(a.seed)
    held = set(rnd.sample(objs, int(len(objs) * a.heldout_obj_frac)))
    test = g[g.object.isin(held)]
    rest = g[~g.object.isin(held)].reset_index(drop=True)
    n_va = int(0.1 * len(rest))
    for name, part in [("train", rest[n_va:]), ("val", rest[:n_va]), ("test", test)]:
        write(part[cols], f"{a.out}/unseen_obj/{name}.jsonl")
    print(f"unseen_obj: {len(held)} held-out objects, {len(test)} test inputs")
    for s in ["random", "unseen_obj"]:
        sizes = {p: sum(1 for _ in open(f"{a.out}/{s}/{p}.jsonl")) for p in ["train", "val", "test"]}
        print(s, sizes)


if __name__ == "__main__":
    main()
