from datetime import datetime
import json
import os
import requests
import re

learned_qa = {}
DATA_FILE = "learned_data.json"

def load_data():
    global learned_qa
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            learned_qa = data.get("learned_qa", {})

def save_data():
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump({"learned_qa": learned_qa}, f, ensure_ascii=False, indent=2)

def detect_language(text):
    kurdish_chars = "ئەێۆوڕڵژچپڤکگھ"
    for char in text:
        if char in kurdish_chars:
            return "ku"
    return "en"

def clean_query(text):
    """پاککردنەوەی پرسیار بۆ گەڕانی باشتر"""
    text = text.lower().strip()

    # لابردنی وشە باوەکان
    remove_words = [
        "what is", "what's", "who is", "tell me about", "explain",
        "چیە", "چییە", "چی یە", "واتای چیە", "پێم بڵێ", "لەسەر",
        "؟", "?", "!", "۔"
    ]
    for w in remove_words:
        text = text.replace(w, " ")

    # لابردنی بۆشایی زیادە
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def search_wikipedia(query, lang="en"):
    query = clean_query(query)
    if not query:
        return None

    try:
        # یەکەم: گەڕان بۆ دۆزینەوەی ناوی ڕاستی پەڕەکە
        if lang == "ku":
            search_url = "https://ckb.wikipedia.org/w/api.php"
        else:
            search_url = "https://en.wikipedia.org/w/api.php"

        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 1
        }
        headers = {"User-Agent": "KurdishChatbot/1.0"}
        r = requests.get(search_url, params=params, headers=headers, timeout=6)

        if r.status_code != 200:
            return None

        data = r.json()
        search_results = data.get("query", {}).get("search", [])
        if not search_results:
            return None

        page_title = search_results[0]["title"]

        # دووەم: وەرگرتنی پوختەی پەڕەکە
        if lang == "ku":
            summary_url = f"https://ckb.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(page_title)}"
        else:
            summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(page_title)}"

        r2 = requests.get(summary_url, headers=headers, timeout=6)
        if r2.status_code == 200:
            extract = r2.json().get("extract")
            if extract:
                sentences = extract.split(". ")
                short = ". ".join(sentences[:2]).strip()
                if not short.endswith("."):
                    short += "."
                return short

        return None
    except Exception as e:
        return None

def teach(question=None, answer=None):
    if question is None:
        print("\n--- فێرکردن ---")
        question = input("پرسیار: ").strip().lower()
        if not question:
            return
        answer = input("وەڵام: ").strip()
        if not answer:
            return

    learned_qa[question.lower()] = answer
    save_data()
    print(f"✓ فێر بووم: «{question}» → «{answer}»\n")

load_data()

print("=" * 55)
print("   چاتبۆتی زیرەک (گەڕانی باشترکراو)")
print("=" * 55)
print("فەرمانەکان: فێر | لیست | بەخێر\n")

while True:
    user_input = input("تۆ: ").strip()
    if not user_input:
        continue

    user_lower = user_input.lower()
    lang = detect_language(user_input)

    if user_lower in ["فێر", "teach"]:
        teach()
        continue

    if user_lower in ["لیست", "list"]:
        if learned_qa:
            print("\nشتە فێربووەکان:")
            for q, a in learned_qa.items():
                print(f"  • {q} → {a}")
            print()
        else:
            print("هێشتا هیچم فێر نەبووە.\n")
        continue

    if user_lower in ["بەخێر", "exit", "bye", "goodbye", "خواحافیز"]:
        print("چاتبۆت: بای بای!")
        break

    # شتە فێربووەکان
    found = False
    for q, a in learned_qa.items():
        if q in user_lower or user_lower in q:
            print("چاتبۆت:", a)
            found = True
            break
    if found:
        continue

    # پرسیارە سادەکان
    if any(w in user_lower for w in ["سڵاو", "سلاو", "hello", "hi"]):
        print("چاتبۆت:", "سڵاو! چۆنیت؟" if lang == "ku" else "Hello!")
        continue

    if any(w in user_lower for w in ["چۆنیت", "چۆنی", "how are you"]):
        print("چاتبۆت:", "من باشم، سوپاس!" if lang == "ku" else "I'm fine!")
        continue

    if any(w in user_lower for w in ["ناوت", "what is your name", "who are you"]):
        print("چاتبۆت:", "من چاتبۆتێکم کە لە ئینتەرنێت فێر دەبەم.")
        continue

    if any(w in user_lower for w in ["کات", "time", "سەعات", "کاتژمێر"]):
        print("چاتبۆت:", datetime.now().strftime("%H:%M"))
        continue

    # گەڕانی ئینتەرنێت
    print("چاتبۆت: چاوەڕێ بە، لە ئینتەرنێت دەگەڕێم...")
    result = search_wikipedia(user_input, lang)

    # ئەگەر بە کوردی نەیدۆزیەوە، بە ئینگلیزی تاقی بکەرەوە
    if not result and lang == "ku":
        result = search_wikipedia(user_input, "en")

    if result:
        print("چاتبۆت:", result)
        save = input("پاشەکەوتی بکەم؟ (بەڵێ/yes / نەخێر/no): ").strip().lower()
        if save in ["بەڵێ", "yes", "y"]:
            teach(user_lower, result)
    else:
        print("چاتبۆت: نەمتوانی زانیاری بدۆزمەوە.")
        choice = input("دەتەوێت خۆت فێرم بکەیت؟ (بەڵێ/yes / نەخێر/no): ").strip().lower()
        if choice in ["بەڵێ", "yes", "y"]:
            teach()