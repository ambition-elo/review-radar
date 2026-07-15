# Review Radar (Project S2)
Turn a pile of reviews into a structured, measured, dashboard-ready insights table.
Stack: Python · Google Gemini · Streamlit · pandas.

## Concepts (see S2_Review_Radar_DeepDive.docx)
Inferring · classification · extraction → JSON · batching · aggregation · evaluation (precision/recall).

## Run
1. python -m venv .venv && source .venv/bin/activate
2. pip install -r requirements.txt
3. cp .env.example .env   # add GEMINI_API_KEY
4. streamlit run app.py   # uses data/reviews_sample.csv by default

## Files → build tasks
- analyze.py   : call Gemini per review → one JSON record (sentiment, anger, topics, feature, competitor)  (Task: inference)
- aggregate.py : records → stats (positive_rate, net_sentiment) + the insights table                       (Task: aggregation)
- eval.py      : golden-set → confusion matrix → precision / recall / F1                                    (Task: evaluation)
- app.py       : Streamlit UI — KPIs, topic chart, insights table, example quotes                           (Task: dashboard)

## Stretch (Handbook 4 & 5)
- Batch 8-10 reviews per call (fewer API calls). See infer_batch() stub in analyze.py.
- Cluster reviews by embedding to discover topics you didn't predefine.
