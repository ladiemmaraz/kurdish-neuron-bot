from datetime import datetime
from difflib import SequenceMatcher
import json
import os
import re
import threading
import time
import requests
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

app = Flask(__name__)
CORS(app)

# ====================== ڕێکخستنی Gemini و کاتی خۆکار ======================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
AUTO_LEARN_INTERVAL_SECONDS = 10 * 60  # هەر ١٠ دەقیقە جارێک (600 چرکە)
MAX_TASKS = 10

gemini_client = None
if genai and GEMINI_API_KEY:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)


# ====================== ناسینەوەی زمان و یەکخستنی ڕێنووسی کوردی ======================
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def detect_lang(text: str) -> str:
    latin_count = len(re.findall(r"[A-Za-z]", text or ""))
    arabic_kurdish_count = len(re.findall(r"[\u0600-\u06FF]", text or ""))
    if latin_count > arabic_kurdish_count:
        return "en"
    return "ku"


def normalize_kurdish(text: str) -> str:
    if not text:
        return ""
    text = text.strip().lower()
    text = DIACRITICS_RE.sub("", text)
    replacements = {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ە",
        "ۀ": "ە",
        "ؤ": "ۆ",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = re.sub(r"ه(?=\s|$|[؟?!.,])", "ە", text)
    text = re.sub(r"\bجیە\b", "چیە", text)
    text = re.sub(r"\bجییە\b", "چییە", text)
    text = re.sub(r"\bکونتۆم\b", "کوانتۆم", text)
    return " ".join(text.split())


def strip_question_marks(text: str) -> str:
    return text.rstrip("؟?!.,").strip()


# ====================== داتای ڕاهێنانی نیۆرۆن ======================
raw_training_sentences = [
    "سڵاو", "سلاو", "hello", "hi", "چۆنی سڵاو", "سڵاو چۆنی", "سڵاو چۆنیت",
    "بەیانی باش", "بەیانیت باش", "بەیانی تۆ باش", "بەیانی تۆش باش", "بەیانی تۆ باش چۆنی",
    "ئێوارە باش", "ئێوارەت باش", "شەو باش", "شەوت باش", "ڕۆژ باش", "ڕۆژت باش",
    "چۆنیت", "چۆنی", "خۆشیت", "حاڵت چۆنە", "چۆنیت چاکیت", "باشیت", "چۆنی باشی",
    "ناوت چیە", "ناوی تۆ چیە", "تۆ کێیت",
    "کات", "کاتژمێر", "سەعات چەندە", "سعات چەندە",
    "ڕۆژ", "بەروار", "ئەمڕۆ چەندە",
    "سوپاس", "زۆر سوپاس", "دەستخۆش",
    "یارمەتی", "help", "چۆن کار دەکەیت",
    "کۆمپوتەر چیە", "کۆمپیوتەر چیە", "کۆمپوتەر چییە",
    "پایثۆن چیە", "python چیە",
    "بەخێر", "خواحافیز", "exit", "بای",
]

training_labels = [
    "greeting", "greeting", "greeting", "greeting", "greeting", "greeting", "greeting",
    "good_morning", "good_morning", "good_morning", "good_morning", "good_morning",
    "good_evening", "good_evening", "good_night", "good_night", "greeting", "greeting",
    "how_are_you", "how_are_you", "how_are_you", "how_are_you", "how_are_you", "how_are_you", "how_are_you",
    "name", "name", "name",
    "time", "time", "time", "time",
    "date", "date", "date",
    "thanks", "thanks", "thanks",
    "help", "help", "help",
    "computer", "computer", "computer",
    "python", "python",
    "goodbye", "goodbye", "goodbye", "goodbye",
]

responses = {
    "greeting": "سڵاو! بەخێربێیت، چۆن دەتوانم یارمەتیت بدەم؟",
    "good_morning": "بەیانی تۆش باش! هیوادارم ڕۆژێکی خۆشت هەبێت، چۆن دەتوانم یارمەتیت بدەم؟",
    "good_evening": "ئێوارە تۆش باش! چۆن دەتوانم یارمەتیت بدەم؟",
    "good_night": "شەوی تۆش شاد و ئارام بێت!",
    "how_are_you": "من باشم، سوپاس! تۆ چۆنیت؟ چ پرسیارێکت هەیە؟",
    "name": "من چاتبۆتی زیرەکی کوردیم بە سیستەمی تۆڕی دەماری (Neuron) و Gemini API؛ هەموو ١٠ دەقیقە جارێک ئەرکەکان دەپشکنم.",
    "thanks": "بە هیچ! هەمیشە لە خزمەتدام.",
    "help": "دەتوانیت هەر پرسیارێکی زانستی یان گشتیم لێ بکەیت، یان لە (ئەرکەکان) تا ١٠ ئەرک بنووسیت تا بەدوایاندا بگەڕێم.",
    "computer": "کۆمپیوتەر ئامێرێکی ئەلیکترۆنییە بۆ پرۆسەکردن و هەڵگرتنی زانیاری.",
    "python": "پایثۆن زمانێکی پرۆگرامسازی بەهێز و ئاسانە کە بۆ زیرەکی دەستکرد و وێب بەکاردێت.",
    "goodbye": "بای بای! کاتێکی خۆش.",
}

CHITCHAT_WORDS = {
    "سڵاو", "سلاو", "بەیانی", "بەیانیت", "ئێوارە", "ئێوارەت", "شەو", "شەوت",
    "باش", "باشی", "باشیت", "چۆنی", "چۆنیت", "خۆشیت", "حاڵت", "تۆ", "تۆش",
    "سوپاس", "دەستخۆش", "بای", "خواحافیز", "ئەرێ", "بەڵێ", "نەخێر", "چاک",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "learned_data.json")

state_lock = threading.Lock()
store = {
    "learned_qa": {},
    "auto_topics": [
        "مێژووی کورد",
        "زیرەکی دەستکرد",
        "کوانتۆم میکانیک",
        "پایثۆن",
    ],
    "tasks": [],
    "last_auto_run": None,
    "rotation_index": 0,
    "change_log": [],
}


def is_pure_chitchat(text: str) -> bool:
    """پشکنین دەکات ئایا ڕستەکە تەنها سڵاو و هەواڵپرسینی ڕۆژانەیە تا نەچێتە ویکیپیدیا."""
    words = strip_question_marks(normalize_kurdish(text)).split()
    if not words:
        return True
    return all(w in CHITCHAT_WORDS for w in words)


def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)

        raw_qa = raw.get("learned_qa", {})
        migrated_qa = {}
        for k, v in raw_qa.items():
            nk = normalize_kurdish(k)
            if not nk or is_pure_chitchat(nk):
                continue
            if isinstance(v, dict):
                migrated_qa[nk] = {
                    "answer": str(v.get("answer", "")).strip(),
                    "origin": v.get("origin", "manual"),
                    "updated_at": v.get("updated_at", datetime.now().isoformat(timespec="seconds")),
                }
            else:
                migrated_qa[nk] = {
                    "answer": str(v).strip(),
                    "origin": "manual",
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }

        store["learned_qa"] = migrated_qa
        topics = raw.get("auto_topics")
        if isinstance(topics, list) and topics:
            store["auto_topics"] = [normalize_kurdish(t) for t in topics if normalize_kurdish(t)]
        tasks = raw.get("tasks")
        if isinstance(tasks, list):
            store["tasks"] = [str(t).strip() for t in tasks if str(t).strip()][:MAX_TASKS]
        store["last_auto_run"] = raw.get("last_auto_run")
        store["rotation_index"] = int(raw.get("rotation_index", 0))
        store["change_log"] = raw.get("change_log", [])[-50:]


def save_data():
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)


# ====================== سیستەمی نیۆرۆن (MLPClassifier) ======================
def build_neuron_model():
    X = [normalize_kurdish(s) for s in raw_training_sentences]
    y = list(training_labels)

    for q in store["learned_qa"].keys():
        q_norm = normalize_kurdish(q)
        if q_norm and not is_pure_chitchat(q_norm):
            X.append(q_norm)
            y.append("learned_topic")

    neuron_net = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=600,
        random_state=42,
    )
    pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), neuron_net)
    pipeline.fit(X, y)
    return pipeline


load_data()
save_data()
neuron_model = build_neuron_model()


def retrain_neuron():
    global neuron_model
    neuron_model = build_neuron_model()


# ====================== گەڕانی زیرەک لە یادگە ======================
def find_smart_learned_answer(query: str):
    qa_map = store["learned_qa"]
    if not qa_map:
        return None, 0.0

    query_lang = detect_lang(query)
    q_clean = normalize_kurdish(query)
    q_no_mark = strip_question_marks(q_clean)
    if not q_no_mark:
        return None, 0.0

    matched_keys = []
    for k, entry in qa_map.items():
        ans_text = entry.get("answer", "") if isinstance(entry, dict) else str(entry)
        item_lang = detect_lang(f"{k} {ans_text}")
        if item_lang == query_lang:
            matched_keys.append(k)

    if not matched_keys:
        return None, 0.0

    for candidate in [q_clean, q_no_mark, q_no_mark + "؟", q_no_mark + "?"]:
        if candidate in matched_keys:
            return qa_map[candidate]["answer"], 1.0

    clean_keys = [strip_question_marks(k) for k in matched_keys]

    if len(q_no_mark.split()) >= 2:
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2))
            tfidf_matrix = vec.fit_transform(clean_keys + [q_no_mark])
            sims = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
            best_idx = int(sims.argmax())
            best_tfidf = float(sims[best_idx])
            if best_tfidf >= 0.76:
                return qa_map[matched_keys[best_idx]]["answer"], best_tfidf
        except ValueError:
            pass

    best_key = None
    best_ratio = 0.0
    for k in matched_keys:
        ratio = SequenceMatcher(None, q_no_mark, strip_question_marks(k)).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_key = k

    min_ratio = 0.90 if len(q_no_mark) < 4 else 0.82
    if best_key and best_ratio >= min_ratio:
        return qa_map[best_key]["answer"], best_ratio

    return None, 0.0


# ====================== سەرچاوە باوەڕپێکراوەکان (Gemini + Wikipedia) ======================
def ask_gemini(prompt: str, use_search: bool = True, lang: str = "ku"):
    if not gemini_client:
        return None
    if lang == "en":
        sys_inst = (
            "You are a helpful, accurate, and concise assistant. "
            "Respond strictly in clear English (2 to 4 sentences). "
            "Do not fabricate facts; if unsure, say so plainly."
        )
    else:
        sys_inst = (
            "تۆ یاریدەدەرێکی کوردی ڕاستگۆ، ورد و باوەڕپێکراویت. "
            "وەڵامەکانت بە کوردییەکی سۆرانیی پاراو، ڕوون و پوخت بنووسە (٢ تا ٤ ڕستە). "
            "زانیاری هەڵبەستراو مەنووسە؛ ئەگەر دڵنیا نەبوویت بە ڕاشکاوی بڵێ دڵنیا نیم."
        )
    try:
        config_kwargs = {"system_instruction": sys_inst}
        if use_search and types:
            config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        config = types.GenerateContentConfig(**config_kwargs) if types else None
        res = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=config,
        )
        text = (res.text or "").strip()
        return text if text else None
    except Exception:
        return None


def search_wiki_title(topic: str, lang: str = "ckb"):
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    headers = {"User-Agent": "KurdishNeuronWebBot/4.2"}
    topic_norm = normalize_kurdish(topic)
    min_sim = 0.70 if len(topic_norm) < 4 else 0.45

    try:
        resp = requests.get(
            api_url,
            params={"action": "opensearch", "search": topic, "limit": 1, "namespace": 0, "format": "json"},
            headers=headers,
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if len(data) >= 2 and data[1]:
                title = data[1][0]
                if SequenceMatcher(None, topic_norm, normalize_kurdish(title)).ratio() >= min_sim:
                    return title
    except requests.RequestException:
        pass

    try:
        resp = requests.get(
            api_url,
            params={"action": "query", "list": "search", "srsearch": topic, "srlimit": 1, "format": "json"},
            headers=headers,
            timeout=5,
        )
        if resp.status_code == 200:
            hits = resp.json().get("query", {}).get("search", [])
            if hits:
                title = hits[0].get("title", "")
                if SequenceMatcher(None, topic_norm, normalize_kurdish(title)).ratio() >= min_sim:
                    return title
    except requests.RequestException:
        return None
    return None


def fetch_wiki_summary(topic: str, lang: str = "ckb"):
    if not topic or is_pure_chitchat(topic):
        return None
    headers = {"User-Agent": "KurdishNeuronWebBot/4.2"}
    matched_title = search_wiki_title(topic, lang=lang)
    candidates = [matched_title] if matched_title else ([topic] if len(normalize_kurdish(topic)) >= 4 else [])

    for title in candidates:
        url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}"
        try:
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("type") == "disambiguation":
                    continue
                extract = (payload.get("extract") or "").strip()
                if extract:
                    extract = re.sub(r"\s+", " ", extract)
                    sentences = extract.split(". ")
                    short_text = ". ".join(sentences[:3]).strip()
                    return short_text if short_text.endswith(".") else short_text + "."
        except requests.RequestException:
            continue
    return None


def fetch_reliable_knowledge(topic: str, lang: str = "ku"):
    if lang == "en":
        gem_prompt = f"Write a concise, accurate summary in English about: {topic}"
    else:
        gem_prompt = f"پوختەیەکی باوەڕپێکراو و ورد بە کوردی دەربارەی «{topic}» بنووسە."

    gem_ans = ask_gemini(gem_prompt, use_search=True, lang=lang)
    if gem_ans:
        return gem_ans, "Gemini + Google Search"

    if lang == "ku":
        wiki_ckb = fetch_wiki_summary(topic, lang="ckb")
        if wiki_ckb:
            return wiki_ckb, "ویکیپیدیای کوردی"

    return None, None


# ====================== سیستەمی ئەرکەکان (تا ١٠ ئەرک) و فێربوونی هەر ١٠ دەقیقە ======================
def parse_learn_command(query: str):
    q = strip_question_marks(normalize_kurdish(query))
    m = re.search(r"(?:ئەمڕۆ\s+)?(?:دەربارەی|باسی)\s+(.+?)\s+(?:فێر\s*ببە|فێرببە|بزانە)$", q)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"^(.+?)\s+(?:فێر\s*ببە|فێرببە)$", q)
    if m2:
        return m2.group(1).strip()
    return None


def has_search_intent(query: str) -> bool:
    q = normalize_kurdish(query)
    return bool(re.search(r"\b(بە\s*دوای|بە\s*دوات|بگەڕێ|بگەڕە|گەڕان)\b", q))


def extract_topic(query: str) -> str:
    cleaned = strip_question_marks(normalize_kurdish(query))
    patterns = [
        r"\bبە\s*دوای\b", r"\bبە\s*دوات\b", r"\bبگەڕێ\b", r"\bبگەڕە\b",
        r"\bگەڕان\b", r"\bچییە\b", r"\bچیە\b", r"\bکییە\b", r"\bکیە\b",
        r"\bباسی\b", r"\bدەربارەی\b", r"\bکۆدی\b", r"\bمانای\b", r"\bواتای\b",
    ]
    for pat in patterns:
        cleaned = re.sub(pat, " ", cleaned)
    return " ".join(cleaned.split()).strip()


def compare_and_store_topic(topic: str, new_answer: str, source: str):
    topic_norm = normalize_kurdish(topic)
    if not topic_norm or not new_answer or is_pure_chitchat(topic_norm):
        return "skipped", "پشتگوێ خرا"

    existing = store["learned_qa"].get(topic_norm)
    now_str = datetime.now().isoformat(timespec="seconds")

    if not existing:
        store["learned_qa"][topic_norm] = {
            "answer": new_answer,
            "origin": "auto",
            "updated_at": now_str,
        }
        store["change_log"].append({
            "time": now_str,
            "topic": topic_norm,
            "action": "added",
            "source": source,
        })
        store["change_log"] = store["change_log"][-50:]
        return "added", f"نوێ زیاد کرا ({source})"

    if existing.get("origin") == "manual":
        return "kept_manual", "وەڵامی دەستی پارێزراوە"

    old_ans = existing.get("answer", "")
    sim = SequenceMatcher(None, old_ans, new_answer).ratio()

    if sim < 0.90 and len(new_answer) >= max(25, int(len(old_ans) * 0.75)):
        store["learned_qa"][topic_norm] = {
            "answer": new_answer,
            "origin": "auto",
            "updated_at": now_str,
        }
        store["change_log"].append({
            "time": now_str,
            "topic": topic_norm,
            "action": "updated_after_comparison",
            "similarity": round(sim, 2),
            "source": source,
        })
        store["change_log"] = store["change_log"][-50:]
        return "updated", f"بە مقارەنە نوێ کرایەوە (هاوشێوەیی پێشوو: {int(sim*100)}%)"

    return "unchanged", f"بە مقارەنە گۆڕانکاری پێویست نەبوو ({int(sim*100)}%)"


def learn_topic_now(topic: str):
    topic_norm = normalize_kurdish(topic)
    if not topic_norm or is_pure_chitchat(topic_norm):
        return None, None, "بابەت گونجاو نییە"

    new_ans, source = fetch_reliable_knowledge(topic_norm, lang=detect_lang(topic_norm))
    if not new_ans:
        return None, None, "لە سەرچاوە باوەڕپێکراوەکان زانیاری نەدۆزرایەوە"

    with state_lock:
        if topic_norm not in store["auto_topics"]:
            store["auto_topics"].append(topic_norm)
        status, detail = compare_and_store_topic(topic_norm, new_ans, source)
        save_data()
    retrain_neuron()
    return new_ans, source, f"{status}: {detail}"


def run_task_learning_cycle():
    """یەک ئەرک لە لیستی ئەرکەکان جێبەجێ دەکات و لە یادگە پاشەکەوتی دەکات."""
    with state_lock:
        tasks = store.get("tasks") or []
        if not tasks:
            return None
        current_task = tasks.pop(0)
        store["tasks"] = tasks
        store["last_auto_run"] = datetime.now().isoformat(timespec="seconds")
        save_data()

    topic = extract_topic(current_task) or current_task
    lang = detect_lang(current_task)
    ans, src = fetch_reliable_knowledge(topic, lang=lang)
    if ans:
        with state_lock:
            compare_and_store_topic(normalize_kurdish(topic), ans, src or "Task Queue")
            save_data()
        retrain_neuron()
    return current_task


def run_two_hour_learning_cycle():
    """یەک بابەت بە نۆرە لە سەرچاوە باوەڕپێکراوەکان دەپشکنێت و مقارەنەی دەکات."""
    with state_lock:
        topics = store.get("auto_topics") or []
        if not topics:
            return
        idx = store.get("rotation_index", 0) % len(topics)
        target_topic = topics[idx]
        store["rotation_index"] = (idx + 1) % len(topics)
        store["last_auto_run"] = datetime.now().isoformat(timespec="seconds")

    new_ans, source = fetch_reliable_knowledge(target_topic, lang=detect_lang(target_topic))
    if new_ans:
        with state_lock:
            compare_and_store_topic(target_topic, new_ans, source)
            save_data()
        retrain_neuron()


def background_scheduler():
    while True:
        time.sleep(AUTO_LEARN_INTERVAL_SECONDS)
        run_task_learning_cycle()
        run_two_hour_learning_cycle()


threading.Thread(target=background_scheduler, daemon=True).start()


def save_new_qa(question: str, answer: str):
    q_clean = normalize_kurdish(question)
    base_q = strip_question_marks(q_clean)
    now_str = datetime.now().isoformat(timespec="seconds")
    variants = {
        q_clean,
        base_q,
        base_q + "؟",
        base_q.replace("چیە", "چییە"),
        base_q.replace("چییە", "چیە"),
    }
    with state_lock:
        for v in variants:
            nv = normalize_kurdish(v)
            if nv:
                store["learned_qa"][nv] = {
                    "answer": answer.strip(),
                    "origin": "manual",
                    "updated_at": now_str,
                }
        save_data()
    retrain_neuron()


# ====================== ڕووکاری وێب ======================
HTML_PAGE = """
<!DOCTYPE html>
<html lang="ckb" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>چاتبۆتی زیرەکی کوردی</title>
<style>
  body { font-family: Tahoma, Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; display: flex; justify-content: center; align-items: center; min-height: 100vh; }
  .chat-container { width: 100%; max-width: 560px; height: 90vh; background: #1e293b; border-radius: 16px; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.45); }
  .header { background: #1d4ed8; padding: 14px 16px; font-weight: bold; font-size: 16px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .header-btns { display: flex; gap: 6px; flex-wrap: wrap; }
  .messages { flex: 1; padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
  .msg { max-width: 82%; padding: 10px 14px; border-radius: 12px; line-height: 1.55; font-size: 14px; white-space: pre-wrap; }
  .user { background: #2563eb; align-self: flex-start; border-bottom-right-radius: 2px; }
  .bot { background: #334155; align-self: flex-end; border-bottom-left-radius: 2px; }
  .meta { font-size: 11px; color: #cbd5e1; margin-top: 5px; opacity: 0.85; }
  .panel { background: #0f172a; padding: 10px 12px; border-top: 1px solid #334155; display: none; flex-direction: column; gap: 6px; font-size: 13px; }
  .panel input { padding: 8px; border-radius: 8px; border: 1px solid #475569; background: #1e293b; color: white; }
  .input-area { display: flex; padding: 12px; background: #0f172a; gap: 8px; }
  .input-area input { flex: 1; padding: 12px; border-radius: 10px; border: none; background: #1e293b; color: white; outline: none; }
  button { background: #2563eb; color: white; border: none; padding: 8px 12px; border-radius: 9px; cursor: pointer; font-weight: bold; font-size: 12px; }
  button.sec { background: #334155; }
</style>
</head>
<body>
<div class="chat-container">
  <div class="header">
    <span>چاتبۆتی زیرەکی کوردی</span>
    <div class="header-btns">
      <button class="sec" onclick="togglePanel('tasksPanel', loadTasks)">ئەرکەکان</button>
      <button class="sec" onclick="togglePanel('statsPanel', loadStats)">ئامار</button>
      <button class="sec" onclick="togglePanel('teachPanel')">+ فێرکردن</button>
    </div>
  </div>

  <div class="messages" id="messages">
    <div class="msg bot">سڵاو! بەخێربێیت. پرسیارێکم لێ بکە، یان لە (ئەرکەکان) تا ١٠ ئەرک بنووسە تا هەر ١٠ دەقیقە جارێک بەدوایاندا بگەڕێم.</div>
  </div>

  <div class="panel" id="tasksPanel">
    <div id="tasksList">ئەرکەکان بار دەکرێن...</div>
    <input type="text" id="taskInput" placeholder="ئەرکەکەت لێرە بنووسە (تا ١٠ ئەرک)...">
    <div style="display:flex; gap:6px; flex-wrap:wrap;">
      <button onclick="addTask()">زیادکردنی ئەرک</button>
      <button class="sec" onclick="runTaskNow()">ئێستا جێبەجێی بکە</button>
      <button class="sec" onclick="clearTasks()">سڕینەوەی هەموو</button>
    </div>
  </div>

  <div class="panel" id="statsPanel">
    <div id="statsContent">لە بارکردندایە...</div>
    <button onclick="runCycleNow()">پشکنین و فێربوونی خۆکار ئێستا</button>
  </div>

  <div class="panel" id="teachPanel">
    <input type="text" id="teachQ" placeholder="پرسیار بنووسە...">
    <input type="text" id="teachA" placeholder="وەڵامی ڕاست بنووسە...">
    <button onclick="sendTeach()">پاشەکەوتکردن</button>
  </div>

  <div class="input-area">
    <input type="text" id="userInput" placeholder="پەیامەکەت لێرە بنووسە..." onkeypress="if(event.key==='Enter') sendMessage()">
    <button onclick="sendMessage()">ناردن</button>
  </div>
</div>

<script>
let lastTopic = "";

function addMessage(text, sender, meta = "") {
  const box = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg " + sender;
  div.innerText = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "meta";
    m.innerText = meta;
    div.appendChild(m);
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function togglePanel(id, onOpen) {
  const target = document.getElementById(id);
  const willShow = target.style.display !== "flex";
  document.getElementById("tasksPanel").style.display = "none";
  document.getElementById("statsPanel").style.display = "none";
  document.getElementById("teachPanel").style.display = "none";
  if (willShow) {
    target.style.display = "flex";
    if (onOpen) onOpen();
  }
}

async function loadTasks() {
  const res = await fetch("/api/tasks");
  const d = await res.json();
  const list = d.tasks || [];
  document.getElementById("tasksList").innerText = list.length
? "ئەرکە چاوەڕوانکراوەکان (" + list.length + "/" + d.max_tasks + "):
" + list.map((t, i) => (i + 1) + ". " + t).join("
")
: "هیچ ئەرکێک نییە (" + list.length + "/" + d.max_tasks + "). ئەرکێک بنووسە تا هەر ١٠ دەقیقە جارێک بەدوایدا بگەڕێت.";
}

async function addTask() {
  const inp = document.getElementById("taskInput");
  const task = inp.value.trim();
  if (!task) return;
  const res = await fetch("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task })
  });
  const d = await res.json();
  inp.value = "";
  addMessage(d.message, "bot", "سیستەمی ئەرکەکان");
  loadTasks();
}

async function runTaskNow() {
  const res = await fetch("/api/tasks/run-now", { method: "POST" });
  const d = await res.json();
  addMessage(d.message, "bot", "جێبەجێکردنی ئەرک");
  loadTasks();
}

async function clearTasks() {
  const res = await fetch("/api/tasks", { method: "DELETE" });
  const d = await res.json();
  addMessage(d.message, "bot", "سیستەمی ئەرکەکان");
  loadTasks();
}

async function loadStats() {
  const res = await fetch("/api/stats");
  const s = await res.json();
  document.getElementById("statsContent").innerText =
    `کۆی زانیاری فێربوو: ${s.total_qa} (خۆکار: ${s.auto_count} | دەستی: ${s.manual_count})\n` +
    `ئەرکە چاوەڕوانکراوەکان: ${s.pending_tasks} / ${s.max_tasks} (هەر ١٠ دەقیقە)\n` +
    `دوایین فێربوونی خۆکار: ${s.last_auto_run || "هێشتا ئەنجام نەدراوە"}`;
}

async function runCycleNow() {
  const res = await fetch("/api/auto-learn-now", { method: "POST" });
  const data = await res.json();
  addMessage(data.message, "bot", "خولی ١٠ دەقیقەیی");
  loadStats();
}

async function sendMessage() {
  const input = document.getElementById("userInput");
  const text = input.value.trim();
  if (!text) return;
  addMessage(text, "user");
  input.value = "";

  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: text, last_topic: lastTopic })
  });
  const data = await res.json();
  addMessage(data.reply, "bot", data.source || "");

  if (data.unknown) {
    document.getElementById("teachQ").value = text;
    togglePanel("teachPanel");
  } else {
    lastTopic = text;
  }
}

async function sendTeach() {
  const q = document.getElementById("teachQ").value.trim();
  const a = document.getElementById("teachA").value.trim();
  if (!q || !a) return;

  const res = await fetch("/api/teach", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q, answer: a })
  });
  const data = await res.json();
  addMessage(data.message, "bot");
  document.getElementById("teachQ").value = "";
  document.getElementById("teachA").value = "";
  document.getElementById("teachPanel").style.display = "none";
}
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML_PAGE)


@app.route("/api/tasks", methods=["GET", "POST", "DELETE"])
def tasks_api():
    with state_lock:
        if request.method == "GET":
            return jsonify({"tasks": store.get("tasks", []), "max_tasks": MAX_TASKS})

        if request.method == "DELETE":
            store["tasks"] = []
            save_data()
            return jsonify({"tasks": [], "message": "هەموو ئەرکەکان سڕانەوە."})

        data = request.get_json(silent=True) or {}
        new_task = (data.get("task") or "").strip()
        if not new_task:
            return jsonify({"message": "تکایە ئەرکێک بنووسە."}), 400

        tasks = store.get("tasks", [])
        if len(tasks) >= MAX_TASKS:
            return jsonify({"message": f"تەنها دەتوانیت تا {MAX_TASKS} ئەرک دابنێیت."}), 400

        tasks.append(new_task)
        store["tasks"] = tasks
        save_data()
        return jsonify({"tasks": tasks, "message": f"ئەرک زیاد کرا ({len(tasks)}/{MAX_TASKS})."})


@app.route("/api/tasks/run-now", methods=["POST"])
def run_task_now_api():
    executed = run_task_learning_cycle()
    if executed:
        return jsonify({"message": f"ئەرکی «{executed}» جێبەجێ کرا و لە یادگە پاشەکەوت کرا."})
    return jsonify({"message": "هیچ ئەرکێک لە لیستەکەدا نەبوو."})


@app.route("/api/stats", methods=["GET"])
def stats_api():
    with state_lock:
        qa_list = list(store["learned_qa"].values())
        auto_cnt = sum(1 for item in qa_list if item.get("origin") == "auto")
        manual_cnt = sum(1 for item in qa_list if item.get("origin") == "manual")
        return jsonify({
            "total_qa": len(qa_list),
            "auto_count": auto_cnt,
            "manual_count": manual_cnt,
            "pending_tasks": len(store.get("tasks", [])),
            "max_tasks": MAX_TASKS,
            "topics_count": len(store["auto_topics"]),
            "last_auto_run": store["last_auto_run"],
            "recent_changes": store["change_log"][-5:],
        })


@app.route("/api/auto-learn-now", methods=["POST"])
def auto_learn_now_api():
    run_task_learning_cycle()
    run_two_hour_learning_cycle()
    return jsonify({"message": "خولی پشکنین و مقارەنەی زانیارییەکان ئەنجام درا."})


@app.route("/api/chat", methods=["POST"])
def chat_api():
    data = request.get_json(silent=True) or {}
    raw_msg = (data.get("message") or "").strip()
    last_topic = (data.get("last_topic") or "").strip()

    if not raw_msg:
        return jsonify({"reply": "تکایە پەیامێک بنووسە.", "unknown": False})

    query_lang = detect_lang(raw_msg)
    user_norm = normalize_kurdish(raw_msg)

    learn_topic = parse_learn_command(user_norm)
    if learn_topic:
        ans, src, status_msg = learn_topic_now(learn_topic)
        if ans:
            return jsonify({
                "reply": ans,
                "source": f"فێر بووم دەربارەی «{learn_topic}» ({src} | {status_msg})",
                "unknown": False,
            })
        return jsonify({
            "reply": f"نەمتوانی دەربارەی «{learn_topic}» زانیاری باوەڕپێکراو بهێنمەوە.",
            "unknown": True,
        })

    predicted = neuron_model.predict([user_norm])[0]
    confidence = float(max(neuron_model.predict_proba([user_norm])[0]))

    if predicted != "learned_topic" and confidence >= 0.45:
        if predicted == "time":
            return jsonify({"reply": f"کاتژمێر {datetime.now().strftime('%H:%M')}", "source": f"Neuron ({confidence:.0%})", "unknown": False})
        if predicted == "date":
            return jsonify({"reply": f"ئەمڕۆ {datetime.now().strftime('%Y/%m/%d')}", "source": f"Neuron ({confidence:.0%})", "unknown": False})
        return jsonify({"reply": responses.get(predicted, "تێنەگەیشتم."), "source": f"Neuron ({confidence:.0%})", "unknown": False})

    if is_pure_chitchat(user_norm):
        return jsonify({"reply": "سڵاو! چۆن دەتوانم یارمەتیت بدەم؟", "source": "گفتوگۆی ڕۆژانە", "unknown": False})

    if user_norm in ["زیاتر", "زیاتر بڵێ", "ڕوونی بکەرەوە", "بۆچی"] and last_topic:
        gem_more = ask_gemini(f"زیاتر و ڕوونتر بە کوردی دەربارەی «{last_topic}» بنووسە.", use_search=True, lang="ku")
        if gem_more:
            return jsonify({"reply": gem_more, "source": f"پەیوەست بە: {last_topic} (Gemini)", "unknown": False})

    ans, score = find_smart_learned_answer(raw_msg)
    if ans:
        note = "یادگەی ناوخۆیی" if score == 1.0 else f"هاوشێوەیی یادگە: {int(score * 100)}%"
        return jsonify({"reply": ans, "source": note, "unknown": False})

    direct_gem = ask_gemini(raw_msg, use_search=True, lang=query_lang)
    if direct_gem:
        if query_lang == "ku":
            topic = extract_topic(user_norm) or user_norm
            if topic and not is_pure_chitchat(topic):
                with state_lock:
                    compare_and_store_topic(topic, direct_gem, "Gemini")
                    save_data()
        return jsonify({"reply": direct_gem, "source": "Gemini", "unknown": False})

    if query_lang == "ku":
        topic = extract_topic(user_norm) or user_norm
        new_ans, src, _ = learn_topic_now(topic)
        if new_ans:
            return jsonify({"reply": new_ans, "source": f"سەرچاوە: {src}", "unknown": False})

    return jsonify({
        "reply": "Could not find a reliable answer right now." if query_lang == "en" else "تێنەگەیشتم و زانیاری باوەڕپێکراوم نەدۆزییەوە. دەتوانیت لە (فێرکردن) وەڵامەکەم فێر بکەیت:",
        "unknown": True,
    })


@app.route("/api/teach", methods=["POST"])
def teach_api():
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    a = (data.get("answer") or "").strip()
    if not q or not a:
        return jsonify({"message": "پرسیار و وەڵام پێویستن."}), 400
    save_new_qa(q, a)
    return jsonify({"message": f"سوپاس! فێر بووم و تۆڕی نیۆرۆنیش نوێ کرایەوە: «{q}» → «{a}»"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)