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
def clean_bot_symbols(text: str) -> str:
    if not text:
        return ""
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[*•▪▸]+\s+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"[*~^|]{2,}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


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
                    str(k).strip(): (str(v.get("answer","")).strip() if isinstance(v, dict) else str(v).strip())
                    for k, v in raw["learned_qa"].items()
                    if str(k).strip() and (str(v.get("answer","")).strip() if isinstance(v, dict) else str(v).strip())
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
    global DATA_FILE
    with _lock:
        try:
            save_store_unlocked(store)
        except Exception:
            DATA_FILE = pathlib.Path("/tmp/learned_data.json")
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
        return gemini_ans, ""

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

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ckb" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>چاتبۆتی زیرەکی کوردی</title>
<style>
* { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
html, body { margin: 0; padding: 0; height: 100%; font-family: Tahoma, Arial, sans-serif; background: #0f172a; color: #f8fafc; overflow: hidden; }
body { display: flex; justify-content: center; align-items: center; }
.chat-container { width: 100%; max-width: 680px; height: 100dvh; max-height: 100dvh; background: #1e293b; display: flex; flex-direction: column; overflow: hidden; border: 1px solid #334155; }
@media (min-width: 640px) { body { padding: 12px; } .chat-container { height: 92dvh; border-radius: 16px; box-shadow: 0 12px 32px rgba(0,0,0,0.45); } }
.header { background: #1d4ed8; padding: 11px 12px; font-weight: bold; font-size: 16px; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; flex-shrink: 0; }
.brand-wrap { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.role-badge { background: rgba(15,23,42,0.45); padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: normal; }
.header-btns { display: flex; gap: 5px; flex-wrap: wrap; }
.messages { flex: 1; padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; -webkit-overflow-scrolling: touch; }
.msg { max-width: 88%; padding: 10px 13px; border-radius: 13px; line-height: 1.65; font-size: 16px; white-space: pre-wrap; word-break: break-word; }
.user { background: #2563eb; align-self: flex-start; border-bottom-right-radius: 3px; }
.bot { background: #334155; align-self: flex-end; border-bottom-left-radius: 3px; }
.meta { font-size: 11px; color: #cbd5e1; margin-top: 5px; opacity: 0.85; }
.panel { background: #0f172a; padding: 10px 12px; border-top: 1px solid #334155; display: none; flex-direction: column; gap: 7px; font-size: 13px; max-height: 44dvh; overflow-y: auto; flex-shrink: 0; }
.panel input { width: 100%; padding: 9px 10px; border-radius: 8px; border: 1px solid #475569; background: #1e293b; color: white; font-family: inherit; font-size: 16px; }
.info-box { background: #1e293b; padding: 9px 10px; border-radius: 8px; white-space: pre-wrap; line-height: 1.6; border: 1px solid #334155; }
.input-area { display: flex; padding: 10px; background: #0f172a; gap: 7px; border-top: 1px solid #334155; flex-shrink: 0; }
.input-area input { flex: 1; min-width: 0; padding: 10px 12px; border-radius: 10px; border: 1px solid #475569; background: #1e293b; color: white; outline: none; font-family: inherit; font-size: 15px; }
button { background: #2563eb; color: white; border: none; padding: 6px 8px; border-radius: 9px; cursor: pointer; font-weight: bold; font-size: 12px; font-family: inherit; min-height: 32px; }
button:hover { background: #1d4ed8; }
button.sec { background: #334155; }
button.sec:hover { background: #475569; }
button.danger { background: #b91c1c; }
button.danger:hover { background: #991b1b; }
.hidden { display: none !important; }
</style>
</head>
<body>
<div class="chat-container">
  <div class="header">
    <div class="brand-wrap"><span>چاتبۆتی زیرەکی کوردی</span><span id="roleBadge" class="role-badge">بەکارهێنەری ئاسایی</span></div>
    <div class="header-btns">
      <button type="button" id="btnTasks" class="sec hidden" onclick="togglePanel('tasksPanel',loadTasks)">ئەرکەکان</button>
      <button type="button" id="btnStats" class="sec hidden" onclick="togglePanel('statsPanel',loadStats)">ئامار</button>
      <button type="button" id="btnTeach" class="sec hidden" onclick="togglePanel('teachPanel')">+ فێرکردن</button>
      <button type="button" id="btnLogin" class="sec" onclick="togglePanel('loginPanel')">چوونەژوورەوە</button>
      <button type="button" id="btnLogout" class="danger hidden" onclick="logoutUser()">دەرچوون</button>
    </div>
  </div>
  <div class="messages" id="messages"><div class="msg bot">سڵاو! بەخێربێیت. پرسیارێکم لێ بکە، یان ئەگەر هەژماری تایبەتت هەیە بچۆرە ژوورەوە.</div></div>
  <div class="panel" id="loginPanel">
    <div class="info-box">چوونەژوورەوە تایبەتە بە ئەوانەی یوزەرنێم و پاسوۆردیان هەیە.</div>
    <input type="text" id="loginUser" placeholder="یوزەرنێم..." autocomplete="username">
    <input type="password" id="loginPass" placeholder="پاسوۆرد..." autocomplete="current-password" onkeydown="if(event.key==='Enter')loginUser()">
    <div style="display:flex;gap:6px;"><button type="button" onclick="loginUser()">چوونەژوورەوە</button><button type="button" class="sec" onclick="hideAllPanels()">داخستن</button></div>
  </div>
  <div class="panel" id="tasksPanel"><div id="tasksList" class="info-box">بار دەکرێت...</div><input type="text" id="taskInput" placeholder="ئەرک بنووسە..."><div style="display:flex;gap:6px;flex-wrap:wrap;"><button type="button" onclick="addTask()">زیادکردن</button><button type="button" class="sec" onclick="runTaskNow()">جێبەجێی بکە</button><button type="button" class="danger" onclick="clearTasks()">سڕینەوە</button></div></div>
  <div class="panel" id="statsPanel"><div id="statsContent" class="info-box">بار دەکرێت...</div></div>
  <div class="panel" id="teachPanel"><input type="text" id="teachQ" placeholder="پرسیار..."><input type="text" id="teachA" placeholder="وەڵام..."><button type="button" onclick="sendTeach()">پاشەکەوتکردن</button></div>
  <div class="input-area"><input type="text" id="userInput" placeholder="پەیامەکەت بنووسە..." onkeydown="if(event.key==='Enter')sendMessage()"><button type="button" onclick="sendMessage()">ناردن</button></div>
</div>
<script>
let lastTopic="", authToken=localStorage.getItem("neuron_token")||"", currentUser="";
function authHeaders(x={}){const h=Object.assign({},x); if(authToken) h["Authorization"]="Bearer "+authToken; return h;}
function applyRoleUI(u){currentUser=u||""; const ok=Boolean(currentUser); document.getElementById("roleBadge").innerText=ok?("بەڕێوەبەر: "+currentUser):"بەکارهێنەری ئاسایی"; ["btnTasks","btnStats","btnTeach","btnLogout"].forEach(id=>document.getElementById(id).classList.toggle("hidden",!ok)); document.getElementById("btnLogin").classList.toggle("hidden",ok); if(!ok) ["tasksPanel","statsPanel","teachPanel"].forEach(id=>document.getElementById(id).style.display="none");}
async function checkSession(){if(!authToken){applyRoleUI("");return;} try{const r=await fetch("/api/auth/me",{headers:authHeaders()}); const txt=await r.text(); let d={}; try{d=JSON.parse(txt);}catch(_){addMessage("Server error ("+r.status+"): "+txt.slice(0,120),"bot","Error"); return;} if(d.authenticated&&d.user) applyRoleUI(d.user); else {authToken=""; localStorage.removeItem("neuron_token"); applyRoleUI("");}}catch(e){applyRoleUI("");}}
function addMessage(t,s,m=""){const box=document.getElementById("messages"),d=document.createElement("div"); d.className="msg "+s; d.innerText=t; if(m){const el=document.createElement("div"); el.className="meta"; el.innerText=m; d.appendChild(el);} box.appendChild(d); box.scrollTop=box.scrollHeight;}
function hideAllPanels(){["loginPanel","tasksPanel","statsPanel","teachPanel"].forEach(id=>document.getElementById(id).style.display="none");}
function togglePanel(id,fn){if((id==="tasksPanel"||id==="statsPanel"||id==="teachPanel")&&!currentUser){addMessage("ئەم بەشە تایبەتە بە ئەوانەی چوونەژوورەوەیان کردووە.","bot","دەسەڵات"); id="loginPanel"; fn=null;} const el=document.getElementById(id),show=el.style.display!=="flex"; hideAllPanels(); if(show){el.style.display="flex"; if(fn)fn();}}
async function loginUser(){const u=document.getElementById("loginUser").value.trim(),pw=document.getElementById("loginPass").value; if(!u||!pw)return; const r=await fetch("/api/auth/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:u,password:pw})}); const d=await r.json(); if(r.ok&&d.token){authToken=d.token; localStorage.setItem("neuron_token",authToken); document.getElementById("loginUser").value=""; document.getElementById("loginPass").value=""; hideAllPanels(); applyRoleUI(d.user); addMessage("بەخێربێیت "+d.user,"bot","چوونەژوورەوە");}else addMessage(d.message||"هەڵەیە","bot","چوونەژوورەوە");}
async function logoutUser(){await fetch("/api/auth/logout",{method:"POST",headers:authHeaders()}).catch(()=>{}); authToken=""; localStorage.removeItem("neuron_token"); hideAllPanels(); applyRoleUI(""); addMessage("چوویتە دەرەوە.","bot","دەسەڵات");}
async function loadTasks(){const r=await fetch("/api/tasks",{headers:authHeaders()}); const d=await r.json(); if(!r.ok){document.getElementById("tasksList").innerText=d.message||"دەسەڵات نییە.";return;} const l=d.tasks||[],m=d.max_tasks||10; document.getElementById("tasksList").innerText=l.length?"ئەرکەکان ("+l.length+"/"+m+"):\
"+l.map((x,k)=>(k+1)+". "+x).join("\
"):"هیچ ئەرکێک نییە ("+l.length+"/"+m+").";}
async function addTask(){const inp=document.getElementById("taskInput"),task=inp.value.trim(); if(!task)return; const r=await fetch("/api/tasks",{method:"POST",headers:authHeaders({"Content-Type":"application/json"}),body:JSON.stringify({task})}); const d=await r.json(); inp.value=""; if(d.message)addMessage(d.message,"bot","ئەرکەکان"); loadTasks();}
async function runTaskNow(){const r=await fetch("/api/tasks/run-now",{method:"POST",headers:authHeaders()}); const d=await r.json(); if(d.message)addMessage(d.message,"bot","ئەرکەکان"); loadTasks();}
async function clearTasks(){const r=await fetch("/api/tasks",{method:"DELETE",headers:authHeaders()}); const d=await r.json(); if(d.message)addMessage(d.message,"bot","ئەرکەکان"); loadTasks();}
async function loadStats(){const r=await fetch("/api/stats",{headers:authHeaders()}); const d=await r.json(); if(!r.ok){document.getElementById("statsContent").innerText=d.message||"دەسەڵات نییە.";return;} const st=d.stats||{}; document.getElementById("statsContent").innerText="کۆی نامەکان: "+(st.total_messages||0)+"\
یادگە: "+(st.local_hits||0)+"\
Gemini: "+(st.gemini_hits||0)+"\
ویکیپیدیا: "+(st.wiki_hits||0)+"\
ئەرکەکان: "+(st.tasks_completed||0);}
async function sendMessage(){const inp=document.getElementById("userInput"),text=inp.value.trim(); if(!text)return; addMessage(text,"user"); inp.value=""; try{const r=await fetch("/api/chat",{method:"POST",headers:authHeaders({"Content-Type":"application/json"}),body:JSON.stringify({message:text,last_topic:lastTopic})}); const d=await r.json(); addMessage(d.reply||"وەڵام نەدرایەوە.","bot",d.source||""); lastTopic=text;}catch(e){addMessage("هەڵەیەک لە پەیوەندی ڕوویدا.","bot","هەڵە");}}
async function sendTeach(){const q=document.getElementById("teachQ").value.trim(),a=document.getElementById("teachA").value.trim(); if(!q||!a)return; const r=await fetch("/api/teach",{method:"POST",headers:authHeaders({"Content-Type":"application/json"}),body:JSON.stringify({question:q,answer:a})}); const txt=await r.text(); let d={}; try{d=JSON.parse(txt);}catch(_){addMessage("Server error ("+r.status+"): "+txt.slice(0,140),"bot","Error");return;} addMessage(d.message||"پاشەکەوت کرا.","bot","فێرکردن"); document.getElementById("teachQ").value=""; document.getElementById("teachA").value=""; document.getElementById("teachPanel").style.display="none";}
checkSession();
</script>
</body>
</html>"""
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
    clean_reply = clean_bot_symbols(reply)
    if str(source or "").strip().lower() not in ("local", "سیستەم", "error", "هەڵە"):
        _auto_learn_qa(msg, clean_reply, source)
    return jsonify({"reply": clean_reply, "source": source})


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
    try:
        from flask import request, jsonify
        d = request.get_json(silent=True) or {}
        q = str(d.get("question") or d.get("q") or "").strip()
        a = str(d.get("answer") or d.get("a") or "").strip()
        if not q or not a:
            return jsonify({"ok": False, "message": "پرسیار و وەڵام پێویستن."}), 400
        store = load_store()
        if not isinstance(store, dict):
            store = {}
        qa = store.setdefault("learned_qa", {})
        key = _normalize_text(q) if "_normalize_text" in globals() else q.lower().strip()
        qa[key] = a
        save_store(store)
        return jsonify({"ok": True, "message": "پاشەکەوت کرا."})
    except Exception as e:
        return jsonify({"ok": False, "message": f"هەڵە لە پاشەکەوتکردن: {e}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)

def _auto_learn_qa(q, a, src=""):
    try:
        q_clean = " ".join(str(q or "").strip().split())
        a_clean = " ".join(str(a or "").strip().split())
        if len(q_clean) < 4 or len(a_clean) < 20:
            return
        low_a = a_clean.lower()
        if any(bad in low_a for bad in ["error", "هەڵە", "ببورە", "نەدۆزرایەوە"]):
            return
        with _lock:
            st = load_store()
            if not isinstance(st, dict):
                st = {}
            qa = st.setdefault("learned_qa", {})
            key = _normalize_text(q_clean) if "_normalize_text" in globals() else q_clean.lower()
            if key not in qa:
                qa[key] = a_clean
                if len(qa) > 500:
                    first_key = next(iter(qa))
                    del qa[first_key]
                save_store_unlocked(st)
    except Exception:
        pass
