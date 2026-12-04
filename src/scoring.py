"""Scoring for generated Urdu sentences, with multiple references per input.

Metrics
  BLEU / chrF        : sacreBLEU corpus scores against all references of each input
  exact_match        : prediction equals any reference (after normalisation)
  object_kept        : the input object appears in the prediction (content preservation)
  ending_match       : last two words (verb + auxiliary, which carry gender/number/person
                       agreement in Urdu) match the ending of any reference
"""
import json
import sacrebleu
from data import eval_norm


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def score(preds, rows):
    refs = [[eval_norm(r) for r in row["references"]] for row in rows]
    hyps = [eval_norm(p) for p in preds]
    k = max(len(r) for r in refs)
    ref_streams = [[r[i] if i < len(r) else r[0] for r in refs] for i in range(k)]
    bleu = sacrebleu.corpus_bleu(hyps, ref_streams).score
    chrf = sacrebleu.corpus_chrf(hyps, ref_streams).score
    em = sum(h in r for h, r in zip(hyps, refs)) / len(hyps) * 100
    # inputs without an object ('-') are left out of this metric
    kept = [eval_norm(row["object"]) in h for row, h in zip(rows, hyps) if row["object"] != "-"]
    obj_kept = sum(kept) / max(len(kept), 1) * 100
    end = lambda s: " ".join(s.split()[-2:])
    end_m = sum(end(h) in {end(x) for x in r} for h, r in zip(hyps, refs)) / len(hyps) * 100
    return {"BLEU": round(bleu, 1), "chrF": round(chrf, 1), "exact_match_%": round(em, 1),
            "object_kept_%": round(obj_kept, 1), "ending_match_%": round(end_m, 1), "n": len(hyps)}


def save_predictions(preds, rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for p, r in zip(preds, rows):
            f.write(json.dumps({"input": r["input"], "prediction": p, "references": r["references"]},
                               ensure_ascii=False) + "\n")
