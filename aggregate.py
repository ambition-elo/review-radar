"""Turn per-review records into stats and the insights table."""
from collections import Counter, defaultdict

NEG = {"negative", "mixed"}

def stats(records):
    n = len(records) or 1
    pos = sum(1 for r in records if r.get("sentiment") == "positive")
    neg = sum(1 for r in records if r.get("sentiment") in NEG)
    return {
        "total": len(records),
        "positive_rate": round(pos / n, 3),
        "net_sentiment": round((pos - neg) / n, 3),   # -1..+1
        "negative": neg, "positive": pos,
    }

def topic_table(records):
    """Rows: topic, mentions, pct_neg, example_quote."""
    counts = Counter()
    neg_counts = defaultdict(int)
    example = {}
    for r in records:
        for t in (r.get("topics") or []):
            counts[t] += 1
            if r.get("sentiment") in NEG:
                neg_counts[t] += 1
            example.setdefault(t, r.get("text", ""))
    rows = []
    for topic, m in counts.most_common():
        rows.append({
            "topic": topic,
            "mentions": m,
            "pct_neg": round(100 * neg_counts[topic] / m),
            "example": example.get(topic, ""),
        })
    return rows
