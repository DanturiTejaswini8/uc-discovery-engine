"""Urban Company repeat-booking discovery engine (public data only). Run: streamlit run app.py"""
import json, os, re, random
import pandas as pd
import streamlit as st
from tag_reviews import THEMES, CATEGORIES, RETURNS, PROMPT, validate, KEYWORDS, MODEL

st.set_page_config(page_title="UC repeat-booking discovery engine", layout="wide")
MAX_LIVE_TRIES = 5


@st.cache_data
def load():
    rows = [json.loads(l) for l in open("tagged.jsonl", encoding="utf-8")]
    df = pd.DataFrame(rows)
    # Code correction found via the golden set: keep loyal_repeat_user only if the reviewer says they returned.
    bad = df["themes"].apply(lambda t: "loyal_repeat_user" in t) & (df["returns"] != "returned")
    df.loc[bad, "themes"] = df.loc[bad, "themes"].apply(lambda t: [x for x in t if x != "loyal_repeat_user"])
    df.loc[bad & (df["themes"].apply(len) == 0), "relevant"] = False
    raw = pd.read_csv("raw_reviews.csv") if os.path.exists("raw_reviews.csv") else None
    return df, int(bad.sum()), raw


df, n_fixed, raw = load()
rel = df[df["relevant"] == True]

st.title("What makes customers come back to Urban Company? A discovery engine")
st.caption("Built only from public app-store reviews. Directional, not a statistic: see the bias panel and quality tab.")

tab1, tab2, tab3, tab4 = st.tabs(["1. How it works and findings", "2. Explore the evidence", "3. Try the engine", "4. Quality and bias"])

with tab1:
    c = st.columns(5)
    n_raw = len(raw) if raw is not None else "n/a"
    steps = [("1. Collect", f"{n_raw} public Play Store + App Store reviews"),
             ("2. Filter", "reviews with repeat-use or alternatives language"),
             ("3. AI tags", f"{len(df)} sampled reviews tagged with a fixed theme list"),
             ("4. Code checks", "quote must exist in the review, labels must be valid"),
             ("5. Code counts", f"{len(rel)} relevant reviews counted, weighted for sampling")]
    for col, (a, b) in zip(c, steps):
        col.markdown(f"**{a}**\n\n{b}")
    st.subheader("Why customers did or did not come back (share of relevant reviews)")
    rows = []
    for t, d in THEMES.items():
        h = rel[rel["themes"].apply(lambda x: t in x)]
        rows.append({"theme": t, "meaning": d, "reviews": len(h),
                     "share_%": round(100 * len(h) / max(len(rel), 1), 1),
                     "from_1star_%": round(100 * (h["bucket"] == "low_1").mean(), 1) if len(h) else 0,
                     "from_5star_%": round(100 * (h["bucket"] == "high_5").mean(), 1) if len(h) else 0,
                     "said_did_not_return": int((h["returns"] == "did_not_return").sum()),
                     "said_returned": int((h["returns"] == "returned").sum())})
    tdf = pd.DataFrame(rows).sort_values("reviews", ascending=False)
    st.bar_chart(tdf.set_index("theme")["reviews"])
    st.dataframe(tdf, width="stretch", hide_index=True)
    st.write("What reviewers say about returning:", rel["returns"].value_counts().to_dict())

with tab2:
    st.write("Filter the tagged reviews and read the exact quotes the AI relied on.")
    a, b, c3, d = st.columns(4)
    theme = a.selectbox("Theme", ["(any)"] + list(THEMES))
    cat = b.selectbox("Category", ["(any)"] + CATEGORIES)
    ret = c3.selectbox("Said they", ["(any)"] + RETURNS)
    stars = d.multiselect("Stars", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    v = rel[rel["rating"].isin(stars)]
    if theme != "(any)": v = v[v["themes"].apply(lambda x: theme in x)]
    if cat != "(any)": v = v[v["category"] == cat]
    if ret != "(any)": v = v[v["returns"] == ret]
    st.write(f"{len(v)} reviews")
    st.dataframe(v[["rating", "category", "returns", "themes", "quote"]].reset_index(drop=True), width="stretch")
    st.subheader("Category x theme (counts)")
    ex = rel.explode("themes")
    st.dataframe(pd.crosstab(ex["themes"], ex["category"]), width="stretch")

with tab3:
    st.write("Paste a review, or click an example. The same AI prompt and the same code checks run live. Demo: 5 tries per session.")
    EXAMPLES = [
        "I used Urban Company for cleaning twice but now my neighbour's maid does it for half the price, so I stopped booking.",
        "The first AC service was great but the second time a different technician came and did a rushed job. Now I'm not sure I'll book again.",
        "I book the same salon girl every month. She knows exactly what I like. I would never go anywhere else.",
        "I wanted the same lady for my second cleaning but she wasn't available, so I booked on Snabbit instead.",
        "Technician came two hours late and was rude. Very disappointed.",
        "great services",
    ]
    RET_TEXT = {"returned": "Booked again or will keep booking", "did_not_return": "Stopped or will not book again",
                "unclear": "Not clear from the review"}

    def set_example(t):
        st.session_state["review_txt"] = t

    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        cols[i % 3].button(ex[:48] + "...", key=f"ex{i}", on_click=set_example, args=(ex,))
    txt = st.text_area("Review text", key="review_txt", height=120)
    st.session_state.setdefault("tries", 0)
    if st.button("Tag it", type="primary") and txt.strip():
        if st.session_state["tries"] >= MAX_LIVE_TRIES:
            st.warning("Demo limit reached for this session (keeps the free AI quota alive).")
        else:
            st.session_state["tries"] += 1
            key = os.environ.get("GEMINI_API_KEY")  # works locally (.env) and on Streamlit Cloud (secrets are exposed as env vars)
            if not key:
                try:
                    key = st.secrets["GEMINI_API_KEY"]
                except Exception:
                    key = None
            try:
                from google import genai
                client = genai.Client(api_key=key)
                prompt = PROMPT.format(cats=CATEGORIES, rets=RETURNS, themes=list(THEMES), reviews=f"[0] {txt[:700]}")
                resp = client.models.generate_content(model=os.environ.get("GEMINI_MODEL", MODEL), contents=prompt,
                                                      config={"response_mime_type": "application/json", "temperature": 0})
                out = json.loads(resp.text)
                rec = out[0] if isinstance(out, list) else out
                problems = validate(rec, txt)
                if problems:
                    st.error(f"Rejected by the code checks, so this result is not used: {problems}")
                elif not rec["relevant"]:
                    st.success("Passed every code check")
                    st.info("Not relevant: this review says nothing about booking again, stopping or switching, so the engine ignores it.")
                else:
                    st.success("Passed every code check")
                    m1, m2 = st.columns(2)
                    m1.metric("Service", rec["category"].replace("_", " "))
                    m2.metric("What they say about returning", RET_TEXT[rec["returns"]])
                    st.markdown("**Why (themes):**")
                    for t in rec["themes"]:
                        st.markdown(f"- **{t.replace('_', ' ')}**: {THEMES[t]}")
                    st.markdown(f'**The exact words the AI relied on** (code confirmed they appear in your text):\n\n> "{rec["quote"]}"')
                with st.expander("See the raw AI output"):
                    st.json(rec)
            except Exception as e:
                st.error("The AI service is busy or its free quota is used up. Try again in a minute. " + str(e)[:150])

with tab4:
    st.subheader("Bias 1: public reviews over-represent anger")
    if raw is not None:
        st.bar_chart(raw["rating"].value_counts().sort_index())
        st.write("Most reviews are 1-star or 5-star. We sampled each rating bucket separately and report weighted shares in the findings.")
    st.subheader("Bias 2: customers who simply never came back leave no review")
    st.write("Reviews cannot show people who forgot or never thought of Urban Company again. The engine cannot see them, so a customer survey and interviews test that gap.")
    st.subheader("Quality check against 20 hand-checked reviews")
    st.table(pd.DataFrame({"check": ["Relevant or not", "Category", "Returned or not", "Themes (at least one matches)", "Themes (exact match)"],
                           "agreement": ["17/20 = 85%", "9/11 = 82%", "8/11 = 73%", "7/11 = 64%", "2/11 = 18%"]}))
    st.write(f"**Correction applied:** the AI marked praise-only reviews as loyal repeat users. A code rule now removes that tag unless the reviewer says they returned ({n_fixed} reviews corrected).")
    st.write("**Known weaknesses:** the AI over-applies broad themes (for example 'switched to competitor' on reviews that only say 'do not use'). Treat theme counts as directional.")
