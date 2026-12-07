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


HTML_PAGE = """<!DOCTYPE html>
<html lang="ckb" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kurdish Neuron Bot</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Tahoma, Arial, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      display: flex;
      justify-content: center;
      min-height: 100vh;
      padding: 16px;
    }
    .chat-container {
      width: 100%;
      max-width: 720px;
      background: #1e293b;
      border-radius: 14px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      border: 1px solid #334155;
    }
    .header {
      padding: 12px 16px;
      background: #0f172a;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      border-bottom: 1px solid #334155;
    }
    .header-title { font-weight: bold; font-size: 15px; }
    .header-actions { display: flex; gap: 6px; flex-wrap: wrap; }
    button {
      background: #2563eb;
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 7px 12px;
      cursor: pointer;
      font-size: 13px;
    }
    button:hover { background: #1d4ed8; }
    button.sec { background: #334155; }
    button.sec:hover { background: #475569; }
    button.danger { background: #b91c1c; }
    button.danger:hover { background: #991b1b; }
    .messages {
      flex: 1;
      padding: 16px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-height: 360px;
      max-height: 65vh;
    }
    .msg {
      padding: 10px 14px;
      border-radius: 10px;
      max-width: 88%;
      white-space: pre-wrap;
      line-height: 1.6;
      font-size: 14px;
    }
    .msg.user { background: #2563eb; align-self: flex-start; }
    .msg.bot { background: #334155; align-self: flex-end; }
    .msg-meta { font-size: 11px; opacity: 0.75; margin-top: 4px; }
    .panel {
      display: none;
      padding: 14px 16px;
      background: #0f172a;
      border-top: 1px solid #334155;
      flex-direction: column;
      gap: 10px;
    }
    .panel.open { display: flex; }
    input, textarea {
      width: 100%;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid #475569;
      background: #1e293b;
      color: #f8fafc;
      font-family: inherit;
      font-size: 13px;
    }
    .row { display: flex; gap: 8px; flex-wrap: wrap; }
    .tasks-box {
      background: #1e293b;
      padding: 10px;
      border-radius: 8px;
      white-space: pre-wrap;
      font-size: 13px;
      line-height: 1.6;
    }
    .input-area {
      display: flex;
      gap: 8px;
      padding: 12px 16px;
      background: #0f172a;
      border-top: 1px solid #334155;
    }
  </style>
</head>
<body>
  <div class="chat-container">
    <div class="header">
      <div class="header-title">چاتبۆتی زیرەکی کوردی (Neuron)</div>
      <div class="header-actions">
        <button type="button" class="sec" onclick="togglePanel('tasksPanel', loadTasks)">ئەرکەکان</button>
        <button type="button" class="sec" onclick="togglePanel('statsPanel', loadStats)">ئامار</button>
        <button type="button" class="sec" onclick="togglePanel('teachPanel', null)">فێرکردن</button>
      </div>
    </div>

    <div id="messages" class="messages">
      <div class="msg bot">سڵاو! بەخێربێیت. پرسیارێکم لێ بکە، یان لە (ئەرکەکان) تا ١٠ ئەرک بنووسە تا هەر ١٠ دەقیقە جارێک بەدوایاندا بگەڕێم.</div>
    </div>

    <div id="tasksPanel" class="panel">
      <div class="row">
        <input id="taskInput" type="text" placeholder="بابەتێک بنووسە (تا ١٠ ئەرک)..." />
        <button type="button" onclick="addTask()">زیادکردنی ئەرک</button>
      </div>
      <div id="tasksList" class="tasks-box">ئەرکەکان بار دەکرێن...</div>
      <div class="row">
        <button type="button" onclick="runTaskNow()">ئێستا جێبەجێی بکە</button>
        <button type="button" class="danger" onclick="clearTasks()">سڕینەوەی هەموو</button>
      </div>
    </div>

    <div id="statsPanel" class="panel">
      <div id="statsBox" class="tasks-box">ئامار بار دەکرێت...</div>
    </div>

    <div id="teachPanel" class="panel">
      <input id="teachQ" type="text" placeholder="پرسیار یان بابەت..." />
      <textarea id="teachA" rows="2" placeholder="وەڵام یان زانیاری..."></textarea>
      <button type="button" onclick="teachItem()">پاشەکەوتکردن لە یادگە</button>
    </div>

    <div class="input-area">
      <input id="msgInput" type="text" placeholder="پرسیارەکەت بنووسە..." onkeydown="if(event.key==='Enter') sendMessage()" />
      <button type="button" onclick="sendMessage()">ناردن</button>
    </div>
  </div>

  <script>
    function togglePanel(panelId, onOpen) {
      const panels = document.querySelectorAll(".panel");
      panels.forEach(function(p) {
        if (p.id === panelId) {
          p.classList.toggle("open");
          if (p.classList.contains("open") && typeof onOpen === "function") {
            onOpen();
          }
        } else {
          p.classList.remove("open");
        }
      });
    }

    function addMessage(text, sender, meta) {
      const box = document.getElementById("messages");
      const div = document.createElement("div");
      div.className = "msg " + sender;
      div.textContent = text;
      if (meta) {
        const m = document.createElement("div");
        m.className = "msg-meta";
        m.textContent = meta;
        div.appendChild(m);
      }
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    async function sendMessage() {
      const inp = document.getElementById("msgInput");
      const text = inp.value.trim();
      if (!text) return;
      inp.value = "";
      addMessage(text, "user");
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text })
        });
        const d = await res.json();
        addMessage(d.reply || "وەڵام نەدرایەوە.", "bot", d.source || "");
      } catch (err) {
        addMessage("هەڵەیەک لە پەیوەندی بە سێرڤەرەوە ڕوویدا.", "bot", "هەڵە");
      }
    }

    async function loadTasks() {
      const box = document.getElementById("tasksList");
      try {
        const res = await fetch("/api/tasks");
        const d = await res.json();
        const list = d.tasks || [];
        const maxT = d.max_tasks || 10;
        if (list.length > 0) {
          const lines = list.map(function(t, i) { return (i + 1) + ". " + t; });
          box.textContent = "ئەرکە چاوەڕوانکراوەکان (" + list.length + "/" + maxT + "):\n" + lines.join("\n");
        } else {
          box.textContent = "هیچ ئەرکێک نییە (0/" + maxT + "). ئەرکێک بنووسە تا هەر ١٠ دەقیقە جارێک بەدوایدا بگەڕێت.";
        }
      } catch (err) {
        box.textContent = "هەڵە لە بارکردنی ئەرکەکان.";
      }
    }

    async function addTask() {
      const inp = document.getElementById("taskInput");
      const task = inp.value.trim();
      if (!task) return;
      try {
        const res = await fetch("/api/tasks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ task: task })
        });
        const d = await res.json();
        inp.value = "";
        await loadTasks();
        if (d.message) addMessage(d.message, "bot", "سیستەمی ئەرکەکان");
      } catch (err) {
        addMessage("زیادکردنی ئەرک سەرکەوتوو نەبوو.", "bot", "هەڵە");
      }
    }

    async function runTaskNow() {
      try {
        const res = await fetch("/api/tasks/run-now", { method: "POST" });
        const d = await res.json();
        await loadTasks();
        if (d.message) addMessage(d.message, "bot", "سیستەمی ئەرکەکان");
      } catch (err) {
        addMessage("جێبەجێکردنی ئەرک سەرکەوتوو نەبوو.", "bot", "هەڵە");
      }
    }

    async function clearTasks() {
      try {
        const res = await fetch("/api/tasks", { method: "DELETE" });
        const d = await res.json();
        await loadTasks();
        if (d.message) addMessage(d.message, "bot", "سیستەمی ئەرکەکان");
      } catch (err) {
        addMessage("سڕینەوەی ئەرکەکان سەرکەوتوو نەبوو.", "bot", "هەڵە");
      }
    }

    async function loadStats() {
      const box = document.getElementById("statsBox");
      try {
        const res = await fetch("/api/stats");
        const d = await res.json();
        const s = d.stats || {};
        box.textContent =
          "کۆی نامەکان: " + (s.total_messages || 0) + "\n" +
          "وەڵامی یادگە: " + (s.local_hits || 0) + "\n" +
          "وەڵامی Gemini: " + (s.gemini_hits || 0) + "\n" +
          "وەڵامی ویکیپیدیا: " + (s.wiki_hits || 0) + "\n" +
          "ئەرکە جێبەجێکراوەکان: " + (s.tasks_completed || 0);
      } catch (err) {
        box.textContent = "هەڵە لە بارکردنی ئامار.";
      }
    }

    async function teachItem() {
      const qEl = document.getElementById("teachQ");
      const aEl = document.getElementById("teachA");
      const q = qEl.value.trim();
      const a = aEl.value.trim();
      if (!q || !a) return;
      try {
        const res = await fetch("/api/teach", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q, answer: a })
        });
        const d = await res.json();
        qEl.value = "";
        aEl.value = "";
        addMessage(d.message || "پاشەکەوت کرا.", "bot", "فێرکردن");
      } catch (err) {
        addMessage("پاشەکەوتکردن سەرکەوتوو نەبوو.", "bot", "هەڵە");
      }
    }
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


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
    store = load_store()
    return jsonify({"stats": store.get("stats", {}), "tasks_count": len(store.get("tasks", [])), "max_tasks": MAX_TASKS})


@app.route("/api/teach", methods=["POST"])
def api_teach():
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
