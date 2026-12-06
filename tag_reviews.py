"""
Discovery engine, steps 2-4: FILTER -> AI TAGS -> CODE CHECKS.

Setup:   pip install google-genai python-dotenv pandas
         Create a file called .env in this folder containing one line:
         GEMINI_API_KEY=your_key_here
Run:     python tag_reviews.py          (tags SAMPLE_PER_BUCKET reviews per rating bucket)
Output:  tagged.jsonl    reviews that passed every code check
         rejected.jsonl  AI outputs that FAILED a check (keep this: evidence for your log)
The script is resumable: re-run it and it skips reviews already done.
"""
import json, os, re, time, random
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
MODEL = "gemini-3.5-flash-lite"      # if you get a "model not found" error, copy a current model name from Google AI Studio
BATCH = 8                       # reviews per AI call (saves free-tier quota)
SAMPLE_PER_BUCKET = 250         # 250 x 3 buckets = 750 reviews. Raise later if quota allows.
SEED = 7

CATEGORIES = ["ac_service", "cleaning", "salon_spa", "plumber_electrician_carpenter",
              "appliance_repair", "pest_control", "painting", "multiple", "not_stated"]
RETURNS = ["returned", "did_not_return", "unclear"]
THEMES = {
    "remembers_only_when_broken": "Thinks of the app only when something breaks or is urgent",
    "unaware_of_other_services": "Did not know the app offers other services",
    "prefers_known_local_provider": "Uses a local provider, neighbour, family contact or WhatsApp group instead",
    "price_vs_local": "Says the app costs more than local options",
    "quality_inconsistent": "Quality varies between professionals/visits, so trust is unstable",
    "cannot_rebook_same_pro": "Wants the same professional again but cannot easily get them",
    "booking_effort": "Booking or app flow feels like too much effort",
    "issue_not_resolved": "Redo, refund, support or warranty problem left them put off",
    "no_reminder_or_followup": "No reminder, follow-up or sense of what is due next",
    "loyal_repeat_user": "Uses the app regularly or repeatedly and says why",
    "switched_to_competitor": "Moved to another app or service (e.g. Yes Madam, Snabbit, Pronto)",
    "trust_or_safety": "Trust or safety concern about professionals entering the home",
    "delay_or_no_show": "Late, cancelled or no-show professional",
    "other": "Relevant to repeat use but fits none of the above",
}

KEYWORDS = re.compile(
    r"again|repeat|regular|every (month|week|year)|always|next time|never (again|use|book)|"
    r"stopped|switch|alternative|instead|local|neighbo|whatsapp|known|same (person|guy|girl|pro|boy)|"
    r"third time|second time|first time|\bused to\b|keep (using|booking)|book(ed)? (again|more)|"
    r"yes ?madam|snabbit|pronto|justdial|maid|ac service|plumber|electrician|salon|cleaning",
    re.I)

PROMPT = """You are coding public app reviews about Urban Company (India home services).
For EACH review decide whether it says anything about repeat use, rebooking, alternatives, or why the person did or did not come back.
Return ONLY a JSON list, one object per review, in this exact shape:
{{"id": <int>, "relevant": true/false, "category": one of {cats}, "returns": one of {rets},
 "themes": [zero or more of {themes}], "quote": "<exact words copied from the review, max 25 words, empty if not relevant>"}}
Rules:
- Use ONLY the allowed values. Do not invent themes.
- "quote" must be copied character-for-character from the review. Never paraphrase it.
- "returned" only if the reviewer says they booked more than once or will keep booking; "did_not_return" only if they say they stopped/will not book again.
- If the review is only about one bad visit and says nothing about coming back, relevant=false.
Reviews:
{reviews}
"""


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def validate(rec, original_text):
    """Returns a list of problems. Empty list = passed."""
    problems = []
    if rec.get("category") not in CATEGORIES: problems.append("bad_category")
    if rec.get("returns") not in RETURNS: problems.append("bad_returns")
    themes = rec.get("themes", [])
    if not isinstance(themes, list) or any(t not in THEMES for t in themes): problems.append("bad_theme")
    if rec.get("relevant"):
        if not themes: problems.append("relevant_but_no_theme")
        q = norm(rec.get("quote", ""))
        if not q: problems.append("no_quote")
        elif q not in norm(original_text): problems.append("quote_not_in_review")
        elif len(q.split()) > 30: problems.append("quote_too_long")
    else:
        if themes: problems.append("irrelevant_but_has_themes")
    return problems


def load_sample():
    df = pd.read_csv("raw_reviews.csv").reset_index(drop=True)
    df["review_id"] = df.index
    df["bucket"] = df["rating"].map(lambda r: "low_1" if r == 1 else ("high_5" if r == 5 else "mid_2to4"))
    df = df[df["text"].str.contains(KEYWORDS, na=False)]
    print("After keyword filter:", len(df))
    print(df["bucket"].value_counts())
    parts = [g.sample(min(len(g), SAMPLE_PER_BUCKET), random_state=SEED) for _, g in df.groupby("bucket")]
    return pd.concat(parts)


def done_ids():
    ids = set()
    for f in ("tagged.jsonl", "rejected.jsonl"):
        if os.path.exists(f):
            ids |= {json.loads(l)["review_id"] for l in open(f, encoding="utf-8")}
    return ids


def call_ai(client, batch):
    block = "\n".join(f'[{i}] {r.text[:700]}' for i, r in enumerate(batch.itertuples()))
    prompt = PROMPT.format(cats=CATEGORIES, rets=RETURNS, themes=list(THEMES), reviews=block)
    resp = client.models.generate_content(
        model=MODEL, contents=prompt, config={"response_mime_type": "application/json", "temperature": 0})
    return json.loads(resp.text)


def main():
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    sample = load_sample()
    sample = sample[~sample["review_id"].isin(done_ids())]
    print("To tag now:", len(sample))
    ok = bad = 0
    for start in range(0, len(sample), BATCH):
        batch = sample.iloc[start:start + BATCH]
        try:
            out = call_ai(client, batch)
        except Exception as e:
            print("AI call failed, waiting 30s:", str(e)[:120]); time.sleep(30); continue
        by_idx = {o.get("id"): o for o in out if isinstance(o, dict)}
        for i, r in enumerate(batch.itertuples()):
            rec = by_idx.get(i)
            meta = {"review_id": int(r.review_id), "source": r.source, "rating": int(r.rating),
                    "date": r.date, "bucket": r.bucket, "text": r.text}
            if rec is None:
                problems = ["missing_from_output"]
            else:
                problems = validate(rec, r.text)
            if problems:
                bad += 1
                with open("rejected.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({**meta, "ai": rec, "problems": problems}, ensure_ascii=False) + "\n")
            else:
                ok += 1
                with open("tagged.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({**meta, **{k: rec[k] for k in ("relevant", "category", "returns", "themes", "quote")}},
                                       ensure_ascii=False) + "\n")
        print(f"Progress {start + len(batch)}/{len(sample)}  passed={ok} rejected={bad}")
        time.sleep(4)   # stay under free-tier rate limits
    print("Done. Passed:", ok, "Rejected:", bad)


if __name__ == "__main__":
    main()
