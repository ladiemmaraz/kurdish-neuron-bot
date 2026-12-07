import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

DATA_FILE = Path(os.environ.get("DATA_FILE", "learned_data.json"))
MAX_TASKS = 10
TASK_INTERVAL_SECONDS = 600
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

DEFAULT_STORE = {
    "learned_qa": {},
    "tasks": [],
    "stats": {
        "total_messages": 0,
        "local_hits": 0,
        "gemini_hits": 0,
        "wiki_hits": 0,
        "tasks_completed": 0,
        "last_tick_at": None,
    },
}

_lock = threading.Lock()


def _normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ە")
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_lang(text: str) -> str:
    if not text:
        return "ckb"
    sorani_chars = len(re.findall(r"[ئەووڕێکۆپڵگژۆێ]", text))
    arabic_script = len(re.findall(r"[\u0600-\u06FF]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    if sorani_chars > 0 or arabic_script >= max(2, latin_chars):
        return "ckb"
    return "en"


def load_store() -> dict:
    with _lock:
        if not DATA_FILE.exists():
            save_store_unlocked(DEFAULT_STORE)
            return json.loads(json.dumps(DEFAULT_STORE))
        try:
            raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        store = json.loads(json.dumps(DEFAULT_STORE))
        if isinstance(raw, dict):
            if isinstance(raw.get("learned_qa"), dict):
                store["learned_qa"] = {
                    str(k).strip(): str(v).strip()
                    for k, v in raw["learned_qa"].items()
                    if str(k).strip() and str(v).strip()
                }
            if isinstance(raw.get("tasks"), list):
                store["tasks"] = [
                    str(t).strip() for t in raw["tasks"] if str(t).strip()
                ][:MAX_TASKS]
            if isinstance(raw.get("stats"), dict):
                for k in store["stats"]:
                    if k in raw["stats"]:
                        store["stats"][k] = raw["stats"][k]
        return store


def save_store_unlocked(store: dict) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = DATA_FILE.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp_path.replace(DATA_FILE)


def save_store(store: dict) -> None:
    with _lock:
        save_store_unlocked(store)


def find_local_answer(query: str, learned_qa: dict, threshold: float = 0.78):
    norm_q = _normalize_text(query)
    if not norm_q or len(norm_q) < 2:
        return None
    if norm_q in learned_qa:
        return learned_qa[norm_q], 1.0

    best_ans = None
    best_score = 0.0
    for k, ans in learned_qa.items():
        norm_k = _normalize_text(k)
        if not norm_k or len(norm_k) < 2:
            continue
        score = SequenceMatcher(None, norm_q, norm_k).ratio()
        if score > best_score:
            best_score = score
            best_ans = ans

    effective_threshold = 0.82 if len(norm_q) < 10 else threshold
    if best_ans and best_score >= effective_threshold:
        return best_ans, round(best_score, 3)
    return None


def search_wikipedia(topic: str, lang: str = "ckb"):
    wiki_lang = "ckb" if lang == "ckb" else "en"
    encoded = urllib.parse.quote(topic.strip())
    url = f"https://{wiki_lang}.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "KurdishNeuronBot/1.0 (contact@roshanikurd.com)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            extract = (data.get("extract") or "").strip()
            title = (data.get("title") or topic).strip()
            if extract:
                return f"**{title}:** {extract}"
    except Exception:
        pass
    return None


def ask_gemini(prompt: str, lang: str = "ckb"):
    if not GEMINI_API_KEY:
        return None
    system_instruction = (
        "تۆ یاریدەدەرێکی زیرەکی کوردیت. بە کوردی سۆرانیی ڕوون، ورد و سوودبەخش وەڵام بدەرەوە."
        if lang == "ckb"
        else "You are a helpful, accurate, and concise AI assistant. Answer clearly in English."
    )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(GEMINI_MODEL)}:generateContent?key={urllib.parse.quote(GEMINI_API_KEY)}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1024},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            if candidates:
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                if text:
                    return text
    except Exception:
        return None
    return None


def answer_query(message: str, learn_if_new: bool = True):
    lang = detect_lang(message)
    store = load_store()
    learned_qa = store["learned_qa"]

    local_hit = find_local_answer(message, learned_qa)
    if local_hit:
        ans, score = local_hit
        store["stats"]["local_hits"] += 1
        save_store(store)
        return ans, f"یادگەی ناوخۆ ({score})"

    gemini_ans = ask_gemini(message, lang=lang)
    if gemini_ans:
        store["stats"]["gemini_hits"] += 1
        if learn_if_new and len(_normalize_text(message)) >= 3:
            store["learned_qa"][_normalize_text(message)] = gemini_ans
        save_store(store)
        return gemini_ans, f"Gemini ({GEMINI_MODEL})"

    wiki_ans = search_wikipedia(message, lang=lang)
    if wiki_ans:
        store["stats"]["wiki_hits"] += 1
        if learn_if_new and len(_normalize_text(message)) >= 3:
            store["learned_qa"][_normalize_text(message)] = wiki_ans
        save_store(store)
        return wiki_ans, f"ویکیپیدیا ({lang})"

    save_store(store)
    if lang == "ckb":
        return (
            "ببورە، لە ئێستادا وەڵامی ئەم پرسیارەم لە یادگە یان سەرچاوەکاندا نەدۆزییەوە. "
            "دەتوانیت لە بەشی (فێرکردن) وەڵامەکەی فێر بکەیت یان GEMINI_API_KEY لە Render جێگیر بکەیت.",
            "نەدۆزرایەوە",
        )
    return (
        "Sorry, I couldn't find an answer in local memory or reference sources right now. "
        "You can teach it via Teach or configure GEMINI_API_KEY on Render.",
        "Not found",
    )


def run_single_task() -> str:
    store = load_store()
    tasks = store.get("tasks", [])
    store["stats"]["last_tick_at"] = int(time.time())
    if not tasks:
        save_store(store)
        return "هیچ ئەرکێک لە ڕیزدا نییە."

    current_task = tasks.pop(0)
    store["tasks"] = tasks
    save_store(store)

    lang = detect_lang(current_task)
    prompt = (
        f"دەربارەی ئەم بابەتە کورتەیەکی زانستی و ڕوونی کوردی بنووسە: {current_task}"
        if lang == "ckb"
        else f"Provide a clear, accurate summary on this topic: {current_task}"
    )

    result = ask_gemini(prompt, lang=lang) or search_wikipedia(current_task, lang=lang)
    store = load_store()
    if result:
        key = _normalize_text(current_task)
        if key:
            store["learned_qa"][key] = result
        store["stats"]["tasks_completed"] += 1
        msg = f"ئەرکی «{current_task}» جێبەجێ کرا و لە یادگە پاشەکەوت کرا."
    else:
        store["tasks"].append(current_task)
        store["tasks"] = store["tasks"][:MAX_TASKS]
        msg = f"جێبەجێکردنی «{current_task}» سەرکەوتوو نەبوو؛ لە ڕیزدا مایەوە."

    save_store(store)
    return msg


def _scheduler_loop() -> None:
    while True:
        time.sleep(TASK_INTERVAL_SECONDS)
        try:
            run_single_task()
        except Exception:
            pass


_scheduler_thread = threading.Thread(target=_scheduler_loop, daemon=True)
_scheduler_thread.start()



import os, json, hmac, hashlib, secrets, time
AUTH_SECRET=os.environ.get("AUTH_SECRET","change-this-secret-key-in-render")
AUTH_USERS=json.loads(os.environ.get("AUTH_USERS_JSON","{\"admin\": \"neuron123\"}"))
def make_token(u):
    pl=f"{u}:{int(time.time())}:{secrets.token_hex(6)}"
    return pl+"."+hmac.new(AUTH_SECRET.encode(),pl.encode(),hashlib.sha256).hexdigest()
def verify_token(t):
    if not t or "." not in t: return None
    pl,sig=t.rsplit(".",1)
    if not hmac.compare_digest(sig,hmac.new(AUTH_SECRET.encode(),pl.encode(),hashlib.sha256).hexdigest()): return None
    u=pl.split(":",1)[0]
    return u if u in AUTH_USERS else None
def current_user():
    from flask import request
    a=request.headers.get("Authorization","")
    tok=a[7:].strip() if a.startswith("Bearer ") else request.cookies.get("neuron_auth","")
    return verify_token(tok)
def clean_reader_text(txt):
    if not txt: return ""
    t=re.sub(r"```[\w-]*\n?|```|#{1,6}\s*|\*\*|__|`|[-*_]{3,}","",str(txt))
    return re.sub(r"\n{3,}","\n\n",t).strip()

HTML_PAGE = "<!DOCTYPE html>\n<html lang=\"ckb\" dir=\"rtl\">\n<head>\n<meta charset=\"UTF-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n<title>چاتبۆتی زیرەکی کوردی (Neuron)</title>\n<style>\n  body { font-family: Tahoma, Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; display: flex; justify-content: center; align-items: center; min-height: 100vh; padding: 12px; box-sizing: border-box; }\n  .chat-container { width: 100%; max-width: 640px; height: 90vh; background: #1e293b; border-radius: 16px; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.45); border: 1px solid #334155; }\n  .header { background: #1d4ed8; padding: 14px 16px; font-weight: bold; font-size: 15px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }\n  .header-btns { display: flex; gap: 6px; flex-wrap: wrap; }\n  .messages { flex: 1; padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }\n  .msg { max-width: 84%; padding: 10px 14px; border-radius: 12px; line-height: 1.6; font-size: 14px; white-space: pre-wrap; }\n  .user { background: #2563eb; align-self: flex-start; border-bottom-right-radius: 2px; }\n  .bot { background: #334155; align-self: flex-end; border-bottom-left-radius: 2px; }\n  .meta { font-size: 11px; color: #cbd5e1; margin-top: 5px; opacity: 0.85; }\n  .panel { background: #0f172a; padding: 12px 14px; border-top: 1px solid #334155; display: none; flex-direction: column; gap: 8px; font-size: 13px; }\n  .panel input { padding: 8px 10px; border-radius: 8px; border: 1px solid #475569; background: #1e293b; color: white; font-family: inherit; }\n  .tasks-box { background: #1e293b; padding: 10px; border-radius: 8px; white-space: pre-wrap; line-height: 1.6; }\n  .input-area { display: flex; padding: 12px; background: #0f172a; gap: 8px; border-top: 1px solid #334155; }\n  .input-area input { flex: 1; padding: 11px 12px; border-radius: 10px; border: 1px solid #475569; background: #1e293b; color: white; outline: none; font-family: inherit; }\n  button { background: #2563eb; color: white; border: none; padding: 8px 12px; border-radius: 9px; cursor: pointer; font-weight: bold; font-size: 12px; font-family: inherit; }\n  button:hover { background: #1d4ed8; }\n  button.sec { background: #334155; }\n  button.sec:hover { background: #475569; }\n  button.danger { background: #b91c1c; }\n  button.danger:hover { background: #991b1b; }\n</style>\n</head>\n<body>\n<div class=\"chat-container\">\n  <div class=\"header\">\n    <span>چاتبۆتی زیرەکی کوردی (Neuron)</span>\n    <div class=\"header-btns\">\n      <button type=\"button\" class=\"sec\" onclick=\"togglePanel('tasksPanel', loadTasks)\">ئەرکەکان</button>\n      <button type=\"button\" class=\"sec\" onclick=\"togglePanel('statsPanel', loadStats)\">ئامار</button>\n      <button type=\"button\" class=\"sec\" onclick=\"togglePanel('teachPanel')\">+ فێرکردن</button>\n    </div>\n  </div>\n\n  <div class=\"messages\" id=\"messages\">\n    <div class=\"msg bot\">سڵاو! بەخێربێیت. پرسیارێکم لێ بکە، یان لە (ئەرکەکان) تا ١٠ ئەرک بنووسە تا هەر ١٠ دەقیقە جارێک بەدوایاندا بگەڕێم.</div>\n  </div>\n\n  <div class=\"panel\" id=\"tasksPanel\">\n    <div id=\"tasksList\" class=\"tasks-box\">ئەرکەکان بار دەکرێن...</div>\n    <input type=\"text\" id=\"taskInput\" placeholder=\"ئەرکەکەت لێرە بنووسە (تا ١٠ ئەرک)...\">\n    <div style=\"display:flex; gap:6px; flex-wrap:wrap;\">\n      <button type=\"button\" onclick=\"addTask()\">زیادکردنی ئەرک</button>\n      <button type=\"button\" class=\"sec\" onclick=\"runTaskNow()\">ئێستا جێبەجێی بکە</button>\n      <button type=\"button\" class=\"danger\" onclick=\"clearTasks()\">سڕینەوەی هەموو</button>\n    </div>\n  </div>\n\n  <div class=\"panel\" id=\"statsPanel\">\n    <div id=\"statsContent\" class=\"tasks-box\">لە بارکردندایە...</div>\n  </div>\n\n  <div class=\"panel\" id=\"teachPanel\">\n    <input type=\"text\" id=\"teachQ\" placeholder=\"پرسیار بنووسە...\">\n    <input type=\"text\" id=\"teachA\" placeholder=\"وەڵامی ڕاست بنووسە...\">\n    <button type=\"button\" onclick=\"sendTeach()\">پاشەکەوتکردن</button>\n  </div>\n\n  <div class=\"input-area\">\n    <input type=\"text\" id=\"userInput\" placeholder=\"پەیامەکەت لێرە بنووسە...\" onkeydown=\"if(event.key==='Enter') sendMessage()\">\n    <button type=\"button\" onclick=\"sendMessage()\">ناردن</button>\n  </div>\n</div>\n\n<script>\nlet lastTopic = \"\";\n\nfunction addMessage(text, sender, meta = \"\") {\n  const box = document.getElementById(\"messages\");\n  const div = document.createElement(\"div\");\n  div.className = \"msg \" + sender;\n  div.innerText = text;\n  if (meta) {\n    const m = document.createElement(\"div\");\n    m.className = \"meta\";\n    m.innerText = meta;\n    div.appendChild(m);\n  }\n  box.appendChild(div);\n  box.scrollTop = box.scrollHeight;\n}\n\nfunction togglePanel(id, onOpen) {\n  const target = document.getElementById(id);\n  const willShow = target.style.display !== \"flex\";\n  document.getElementById(\"tasksPanel\").style.display = \"none\";\n  document.getElementById(\"statsPanel\").style.display = \"none\";\n  document.getElementById(\"teachPanel\").style.display = \"none\";\n  if (willShow) {\n    target.style.display = \"flex\";\n    if (onOpen) onOpen();\n  }\n}\n\nasync function loadTasks() {\n  const res = await fetch(\"/api/tasks\");\n  const d = await res.json();\n  const list = d.tasks || [];\n  const maxT = d.max_tasks || 10;\n  document.getElementById(\"tasksList\").innerText = list.length\n    ? \"ئەرکە چاوەڕوانکراوەکان (\" + list.length + \"/\" + maxT + \"):\\n\" + list.map((t, i) => (i + 1) + \". \" + t).join(\"\\n\")\n    : \"هیچ ئەرکێک نییە (\" + list.length + \"/\" + maxT + \"). ئەرکێک بنووسە تا هەر ١٠ دەقیقە جارێک بەدوایدا بگەڕێت.\";\n}\n\nasync function addTask() {\n  const inp = document.getElementById(\"taskInput\");\n  const task = inp.value.trim();\n  if (!task) return;\n  const res = await fetch(\"/api/tasks\", {\n    method: \"POST\",\n    headers: { \"Content-Type\": \"application/json\" },\n    body: JSON.stringify({ task })\n  });\n  const d = await res.json();\n  inp.value = \"\";\n  if (d.message) addMessage(d.message, \"bot\", \"سیستەمی ئەرکەکان\");\n  loadTasks();\n}\n\nasync function runTaskNow() {\n  const res = await fetch(\"/api/tasks/run-now\", { method: \"POST\" });\n  const d = await res.json();\n  if (d.message) addMessage(d.message, \"bot\", \"جێبەجێکردنی ئەرک\");\n  loadTasks();\n}\n\nasync function clearTasks() {\n  const res = await fetch(\"/api/tasks\", { method: \"DELETE\" });\n  const d = await res.json();\n  if (d.message) addMessage(d.message, \"bot\", \"سیستەمی ئەرکەکان\");\n  loadTasks();\n}\n\nasync function loadStats() {\n  const res = await fetch(\"/api/stats\");\n  const d = await res.json();\n  const s = d.stats || {};\n  document.getElementById(\"statsContent\").innerText =\n    \"کۆی نامەکان: \" + (s.total_messages || 0) + \"\\n\" +\n    \"وەڵامی یادگە: \" + (s.local_hits || 0) + \"\\n\" +\n    \"وەڵامی Gemini: \" + (s.gemini_hits || 0) + \"\\n\" +\n    \"وەڵامی ویکیپیدیا: \" + (s.wiki_hits || 0) + \"\\n\" +\n    \"ئەرکە جێبەجێکراوەکان: \" + (s.tasks_completed || 0);\n}\n\nasync function sendMessage() {\n  const input = document.getElementById(\"userInput\");\n  const text = input.value.trim();\n  if (!text) return;\n  addMessage(text, \"user\");\n  input.value = \"\";\n\n  try {\n    const res = await fetch(\"/api/chat\", {\n      method: \"POST\",\n      headers: { \"Content-Type\": \"application/json\" },\n      body: JSON.stringify({ message: text, last_topic: lastTopic })\n    });\n    const data = await res.json();\n    addMessage(data.reply || \"وەڵام نەدرایەوە.\", \"bot\", data.source || \"\");\n    lastTopic = text;\n  } catch (err) {\n    addMessage(\"هەڵەیەک لە پەیوەندی بە سێرڤەرەوە ڕوویدا.\", \"bot\", \"هەڵە\");\n  }\n}\n\nasync function sendTeach() {\n  const q = document.getElementById(\"teachQ\").value.trim();\n  const a = document.getElementById(\"teachA\").value.trim();\n  if (!q || !a) return;\n\n  const res = await fetch(\"/api/teach\", {\n    method: \"POST\",\n    headers: { \"Content-Type\": \"application/json\" },\n    body: JSON.stringify({ question: q, answer: a })\n  });\n  const data = await res.json();\n  addMessage(data.message || \"پاشەکەوت کرا.\", \"bot\", \"فێرکردن\");\n  document.getElementById(\"teachQ\").value = \"\";\n  document.getElementById(\"teachA\").value = \"\";\n  document.getElementById(\"teachPanel\").style.display = \"none\";\n}\n</script>\n</body>\n</html>\n"


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)



@app.route("/api/auth/login",methods=["POST"])
def api_auth_login():
    from flask import request,jsonify,make_response
    d=request.get_json(silent=True) or {}
    u,pw=str(d.get("username","")).strip(),str(d.get("password",""))
    if u in AUTH_USERS and hmac.compare_digest(str(AUTH_USERS[u]),pw):
        tok=make_token(u); resp=make_response(jsonify({"ok":True,"user":u,"token":tok}))
        resp.set_cookie("neuron_auth",tok,httponly=True,samesite="Lax",path="/"); return resp
    return jsonify({"ok":False,"message":"یوزەرنێم یان پاسوۆرد هەڵەیە."}),401
@app.route("/api/auth/logout",methods=["POST"])
def api_auth_logout():
    from flask import jsonify,make_response
    resp=make_response(jsonify({"ok":True})); resp.delete_cookie("neuron_auth",path="/"); return resp
@app.route("/api/auth/me",methods=["GET"])
def api_auth_me():
    from flask import jsonify; u=current_user(); return jsonify({"authenticated":bool(u),"user":u or ""})

@app.route("/api/chat", methods=["POST"])
def api_chat():
    payload = request.get_json(silent=True) or {}
    msg = str(payload.get("message") or "").strip()
    if not msg:
        return jsonify({"reply": "تکایە پرسیارێک بنووسە.", "source": "سیستەم"}), 400
    store = load_store()
    store["stats"]["total_messages"] += 1
    save_store(store)
    reply, source = answer_query(msg)
    return jsonify({"reply": reply, "source": source})


@app.route("/api/tasks", methods=["GET", "POST", "DELETE"])
def api_tasks():
    if not current_user():
        from flask import jsonify
        return jsonify({"message":"تەنها بەکارهێنەرانی چوونەژوورەوە دەتوانن ئەم کردارە بکەن."}),401
    store = load_store()
    tasks = store.get("tasks", [])
    if request.method == "GET":
        return jsonify({"tasks": tasks, "max_tasks": MAX_TASKS})
    if request.method == "DELETE":
        store["tasks"] = []
        save_store(store)
        return jsonify({"tasks": [], "max_tasks": MAX_TASKS, "message": "هەموو ئەرکەکان سڕانەوە."})

    payload = request.get_json(silent=True) or {}
    new_task = str(payload.get("task") or "").strip()
    if not new_task:
        return jsonify({"message": "تکایە دەقی ئەرکەکە بنووسە."}), 400
    if len(tasks) >= MAX_TASKS:
        return jsonify({"tasks": tasks, "max_tasks": MAX_TASKS, "message": f"تەنها دەتوانیت تا {MAX_TASKS} ئەرک دابنێیت."}), 400
    tasks.append(new_task)
    store["tasks"] = tasks
    save_store(store)
    return jsonify({"tasks": tasks, "max_tasks": MAX_TASKS, "message": f"ئەرک زیاد کرا ({len(tasks)}/{MAX_TASKS})."})


@app.route("/api/tasks/run-now", methods=["POST"])
def api_run_task_now():
    msg = run_single_task()
    store = load_store()
    return jsonify({"message": msg, "tasks": store.get("tasks", []), "max_tasks": MAX_TASKS})


@app.route("/api/stats", methods=["GET"])
def api_stats():
    if not current_user():
        from flask import jsonify
        return jsonify({"message":"تەنها بەکارهێنەرانی چوونەژوورەوە دەتوانن ئەم کردارە بکەن."}),401
    store = load_store()
    return jsonify({"stats": store.get("stats", {}), "tasks_count": len(store.get("tasks", [])), "max_tasks": MAX_TASKS})


@app.route("/api/teach", methods=["POST"])
def api_teach():
    if not current_user():
        from flask import jsonify
        return jsonify({"message":"تەنها بەکارهێنەرانی چوونەژوورەوە دەتوانن ئەم کردارە بکەن."}),401
    payload = request.get_json(silent=True) or {}
    q = str(payload.get("question") or "").strip()
    a = str(payload.get("answer") or "").strip()
    if not q or not a:
        return jsonify({"message": "پرسیار و وەڵام هەردووکیان پێویستن."}), 400
    key = _normalize_text(q)
    if not key:
        return jsonify({"message": "دەقی پرسیارەکە گونجاو نییە."}), 400
    store = load_store()
    store["learned_qa"][key] = a
    save_store(store)
    return jsonify({"message": "لە یادگەدا پاشەکەوت کرا."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
