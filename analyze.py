"""Infer a structured record from each review (reuses the S1 Gemini pattern)."""
import os, json, re, time, warnings
from dotenv import load_dotenv
import google.generativeai as genai

warnings.filterwarnings("ignore"); load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

def pick_model():
    avail = [m.name for m in genai.list_models() if "generateContent" in m.supported_generation_methods]
    for pref in ("gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"):
        for m in avail:
            if pref in m: return m
    return avail[0]
MODEL = pick_model()

TOPICS = ["buffering","playback","pricing","ads","login","ux","content",
          "subtitles","downloads","support","billing","performance","language","other"]

SYSTEM = "You are a precise product-review analyst. Output ONLY one minified JSON object, no prose, no code fences."

def _prompt(text):
    return (f"Analyze the review and return JSON with keys:\n"
            f"  sentiment: one of positive | negative | neutral | mixed\n"
            f"  anger: true or false\n"
            f"  topics: array of up to 3 lowercase topics chosen ONLY from {TOPICS}\n"
            f"  feature: a string or null\n"
            f"  competitor: a string or null\n"
            f'Review: """{text}"""')

def _strip(t):
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t); t = re.sub(r"\n?```$", "", t)
    return t.strip()

def infer(text, retries=2):
    model = genai.GenerativeModel(MODEL, system_instruction=SYSTEM)
    cfg = genai.types.GenerationConfig(temperature=0, max_output_tokens=512)
    for attempt in range(retries + 1):
        try:
            r = model.generate_content(_prompt(text), generation_config=cfg)
            return json.loads(_strip(r.text))
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                time.sleep(3)          # rate-limited: wait and retry
            elif attempt == retries:
                return {"sentiment": "unknown", "anger": None, "topics": [],
                        "feature": None, "competitor": None, "_error": str(e)[:80]}
    return {"sentiment": "unknown", "topics": []}

def run_all(reviews):
    """reviews: list of {'id','text'} -> list of records with the fields merged in."""
    out = []
    for r in reviews:
        rec = infer(r["text"])
        rec["id"] = r["id"]; rec["text"] = r["text"]
        out.append(rec)
        time.sleep(0.3)                # gentle on the free-tier rate limit
    return out

# ---- STRETCH (Handbook ch.4): batch many reviews per call to cut API calls ----
def infer_batch(reviews):
    """TODO: send ~8 numbered reviews in one prompt, ask for a JSON array of records
    each with an 'id', then map back. Fewer calls = cheaper & faster."""
    raise NotImplementedError("Stretch task — implement batching")
