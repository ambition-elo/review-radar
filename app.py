"""Review Radar dashboard.  Run: streamlit run app.py"""
import pandas as pd
import streamlit as st
from analyze import run_all, MODEL
from aggregate import stats, topic_table

st.set_page_config(page_title="Review Radar", page_icon="📡", layout="wide")
st.title("📡 Review Radar")
st.caption(f"Sentiment + topics + extraction over reviews · model: {MODEL}")

up = st.file_uploader("Upload a CSV with an 'id' and 'text' column (optional)", type="csv")
df = pd.read_csv(up) if up else pd.read_csv("data/reviews_sample.csv")
st.write(f"Loaded **{len(df)}** reviews.")

if st.button("Analyze reviews"):
    with st.spinner("Inferring sentiment & topics (one call per review)…"):
        records = run_all(df.to_dict("records"))
    s = stats(records)

    c1, c2, c3 = st.columns(3)
    c1.metric("Reviews", s["total"])
    c2.metric("Positive rate", f"{s['positive_rate']*100:.0f}%")
    c3.metric("Net sentiment", f"{s['net_sentiment']:+.2f}")

    rows = topic_table(records)
    tt = pd.DataFrame(rows)
    st.subheader("Topic frequency")
    if not tt.empty:
        st.bar_chart(tt.set_index("topic")["mentions"])
    st.subheader("Insights table")
    st.dataframe(tt, use_container_width=True)

    st.subheader("All records")
    st.dataframe(pd.DataFrame(records)[["id","sentiment","anger","topics","feature","competitor","text"]],
                 use_container_width=True)
    st.info("Next: run `python eval.py` in the terminal to measure precision/recall of the negative detector.")
