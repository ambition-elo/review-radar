"""Golden-set evaluation for the NEGATIVE class (Handbook ch.2 & 7)."""
from analyze import infer

# hand-labelled truth (True = negative/complaint)
GOLDEN = [
    ("The app keeps buffering during peak hours, so frustrating.", True),
    ("Love the new dashboard, so clean and fast!", False),
    ("A bit expensive for what it offers honestly.", True),
    ("Great content library but the app crashes on login.", True),
    ("Best regional shows, binge-watched all weekend.", False),
    ("Subtitles are out of sync constantly.", True),
    ("Cheaper than Netflix and better local content.", False),
    ("Downloads for offline are a lifesaver on my commute.", False),
    ("Keeps logging me out randomly.", True),
    ("Customer support was quick and helpful.", False),
    # --- harder cases: sarcasm, negation, mixed sentiment ---
    ("Wow, another update that breaks everything. Just brilliant.", True),   # sarcasm
    ("Not bad, actually way better than I expected.", False),                # negation -> positive
    ("Great content BUT it drains my battery like crazy.", True),            # mixed, real complaint
    ("It's fine I guess. Does the job.", False),                             # lukewarm, not a complaint
    ("Five stars for the shows, zero for the buffering.", True),             # mixed
]
NEG = {"negative", "mixed"}

def run():
    tp = fp = fn = tn = 0
    for text, truth in GOLDEN:
        pred = infer(text).get("sentiment") in NEG
        if pred and truth: tp += 1
        elif pred and not truth: fp += 1
        elif not pred and truth: fn += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    acc = (tp + tn) / len(GOLDEN)
    print(f"Confusion (NEGATIVE): TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}  Accuracy={acc:.3f}")
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}

if __name__ == "__main__":
    run()
