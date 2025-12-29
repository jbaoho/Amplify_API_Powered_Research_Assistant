import os
import json
import sys
import requests
from typing import Optional, List, Dict, Any
from sklearn.feature_extraction.text import CountVectorizer
from smolagents import MultiStepAgent, Tool

# ---------- smolagents compatibility helpers ----------
try:
    from smolagents.tools import AUTHORIZED_TYPES as _AUTHORIZED_TYPES  # type: ignore
except Exception:
    _AUTHORIZED_TYPES = None

_PREFERRED = ["list", "array", "object", "dict", "json", "string", "boolean", "number", "integer"]

def _pick_output_type():
    if isinstance(_AUTHORIZED_TYPES, (list, tuple)) and _AUTHORIZED_TYPES:
        for t in _PREFERRED:
            if t in _AUTHORIZED_TYPES:
                return t
        return _AUTHORIZED_TYPES[0]
    return "list"

_OUTPUT_TYPE = _pick_output_type()

def _coerce_to_output_type(payload_list):
    if _OUTPUT_TYPE in ("list", "array"):
        return payload_list
    if _OUTPUT_TYPE in ("object", "dict", "json"):
        return {"data": payload_list}
    if _OUTPUT_TYPE == "string":
        return json.dumps(payload_list)
    if _OUTPUT_TYPE == "boolean":
        return bool(payload_list)
    if _OUTPUT_TYPE in ("number", "integer"):
        return len(payload_list)
    return payload_list

def _dbg(*args):
    if os.getenv("AMPLIFY_DEBUG"):
        print("[AMPLIFY_DEBUG]", *args, file=sys.stderr)


# ======================================================
# Tool: Amplify /files/query  (supports 'prefix' and client-side 'contains')
# ======================================================
class APITool(Tool):
    name = "amplify_files_query"
    description = (
        "List Amplify files via POST /files/query. Supports 'prefix' (API) and "
        "'contains' (client-side) matching of filenames."
    )
    inputs = {
        "keyword": {
            "type": "string",
            "description": "Search term. For 'prefix' mode, must match file name start.",
            "nullable": True,
            "default": None,
        },
        "match_mode": {
            "type": "string",
            "description": "Either 'prefix' (API namePrefix) or 'contains' (client-side).",
            "nullable": True,
            "default": "prefix",
        },
        "page_size": {
            "type": "integer",
            "description": "Items per page.",
            "nullable": True,
            "default": 25,
        },
        "max_pages": {
            "type": "integer",
            "description": "Max pages to fetch.",
            "nullable": True,
            "default": 3,
        },
    }
    output_type = "list"  # overwritten after class def if needed

    def __init__(self):
        self.BASE_URL = os.getenv("AMPLIFY_BASE_URL", "https://prod-api.vanderbilt.ai").rstrip("/")
        self.TOKEN = os.getenv("AMPLIFY_API_KEY")
        self.is_initialized = True
        self._last_payload_list: List[Dict[str, Any]] = []
        self._last_payload_json = "[]"

    def _post(self, path, body):
        headers = {
            "Authorization": f"Bearer {self.TOKEN}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        url = f"{self.BASE_URL}{path}"
        _dbg("POST", url, "body:", body)
        resp = requests.post(url, json=body, headers=headers, timeout=20)
        _dbg("Status:", resp.status_code)
        return resp

    def _query_page(self, name_prefix, page_size, page_index, page_key):
        data_obj = {
            "pageSize": int(page_size),
            "pageIndex": int(page_index),
            "forwardScan": False,
            "sortIndex": "createdAt",
            "namePrefix": name_prefix if name_prefix is not None else "",
        }
        if page_key:
            data_obj["pageKey"] = page_key
        body = {"data": data_obj}

        resp = self._post("/files/query", body)
        if resp.status_code != 200:
            raise RuntimeError(f"/files/query -> {resp.status_code}: {resp.text[:500]}")
        payload = resp.json() or {}
        data = payload.get("data", {}) if isinstance(payload, dict) else {}
        return data.get("items", []) or [], data.get("pageKey")

    def forward(
        self,
        keyword: Optional[str] = None,
        match_mode: Optional[str] = "prefix",
        page_size: Optional[int] = 25,
        max_pages: Optional[int] = 3,
    ):
        if not self.TOKEN:
            raise RuntimeError("AMPLIFY_API_KEY not set in environment.")
        if not keyword or not isinstance(keyword, str) or not keyword.strip():
            raise ValueError("keyword is required and must be a non-empty string.")

        kw = keyword.strip()
        mode = (match_mode or "prefix").lower()
        pages = int(max_pages or 1)
        psize = int(page_size or 25)

        results = []
        self._last_payload_list = []
        self._last_payload_json = "[]"

        # 1) prefix search
        page_key = None
        for i in range(pages):
            items, page_key = self._query_page(kw, psize, i, page_key)
            _dbg("items (prefix) returned:", len(items))
            results.extend(items)
            if page_key is None:
                break

        # 2) contains fallback
        if (not results) and mode == "contains":
            page_key = None
            collected = []
            kw_lower = kw.lower()
            for i in range(pages):
                items, page_key = self._query_page("", psize, i, page_key)
                _dbg("items (no-prefix) returned:", len(items))
                for it in items:
                    name = (it.get("name") or "")
                    if kw_lower in name.lower():
                        collected.append(it)
                if page_key is None:
                    break
            results = collected

        normalized = [
            {
                "id": it.get("id", ""),
                "name": it.get("name", "") or "",
                "type": it.get("type", "") or "",
                "createdBy": it.get("createdBy", "") or "",
                "createdAt": it.get("createdAt", "") or "",
                "tags": it.get("tags", []) or [],
                "knowledgeBase": it.get("knowledgeBase", "") or "",
                "totalItems": it.get("totalItems", None),
                "description": it.get("description", "") or "",
            }
            for it in results
        ]

        self._last_payload_list = normalized
        try:
            self._last_payload_json = json.dumps(normalized)
        except Exception:
            self._last_payload_json = "[]"

        return _coerce_to_output_type(normalized)

APITool.output_type = _OUTPUT_TYPE


# ======================================================
# Tool: AssistantChatTool — posts to {BASE}/chat with {"data": {...}}
# (matches the working example payload)
# ======================================================
def _pick_output_type_for_assistant():
    prefs = ["object", "dict", "json", "list", "array", "string"]
    if isinstance(_AUTHORIZED_TYPES, (list, tuple)) and _AUTHORIZED_TYPES:
        for t in prefs:
            if t in _AUTHORIZED_TYPES:
                return t
        return _AUTHORIZED_TYPES[0]
    return "object"
_ASSIST_OUTPUT_TYPE = _pick_output_type_for_assistant()

def _coerce_assistant_output(payload):
    t = _ASSIST_OUTPUT_TYPE
    if t in ("object", "dict", "json"):
        return payload
    if t in ("list", "array"):
        return [payload]
    if t == "string":
        return json.dumps(payload)
    return payload

class AssistantChatTool(Tool):
    """
    Send chat messages to an Amplify assistant using the same payload schema
    as the working example:

      POST {AMPLIFY_BASE_URL}/chat
      headers: Authorization: Bearer {AMPLIFY_API_KEY}
      body: {
        "data": {
          "temperature": 0.5,
          "max_tokens": 4096,
          "dataSources": [],
          "messages": [{"role":"user","content":"..."}],
          "options": {
            "assistantId": "...",
            "model": {"id": "gpt-4o-mini"}
          }
        }
      }

    Env:
      AMPLIFY_BASE_URL  -> e.g. https://prod-api.vanderbilt.ai
      AMPLIFY_API_KEY   -> your Bearer token
      AMPLIFY_MODEL_ID  -> optional (defaults to gpt-4o-mini)
    """
    name = "amplify_assistant_chat"
    description = "Send a messages[] list to an Amplify assistant via /chat (Bearer)."
    inputs = {
        "assistant_id": {"type": "string", "description": "Assistant ID from the UI.", "nullable": True, "default": None},
        "messages": {
            "type": "array",
            "description": "List of {'role','content'} dicts.",
            "items": {"type": "object"},
            "nullable": True,
            "default": None
        },
        "temperature": {"type": "number", "description": "Sampling temperature", "nullable": True, "default": 0.5},
        "max_tokens": {"type": "integer", "description": "Max tokens to generate", "nullable": True, "default": 4096},
        "data_sources": {
            "type": "array",
            "description": "Optional dataSources value",
            "items": {"type": "object"},
            "nullable": True,
            "default": None
        },
        "model_id": {"type": "string", "description": "Model id (defaults to env or gpt-4o-mini)", "nullable": True, "default": None},
    }
    output_type = "object"  # overwritten after class def

    def __init__(self):
        self.BASE = (os.getenv("AMPLIFY_BASE_URL") or "https://prod-api.vanderbilt.ai").rstrip("/")
        self.API_KEY = os.getenv("AMPLIFY_API_KEY")
        self.DEFAULT_MODEL = os.getenv("AMPLIFY_MODEL_ID") or "gpt-4o-mini"
        self.is_initialized = True

    def _headers(self):
        if not self.API_KEY:
            raise RuntimeError("Set AMPLIFY_API_KEY.")
        return {"Authorization": f"Bearer {self.API_KEY}", "Content-Type": "application/json", "Accept": "application/json"}

    def forward(
        self,
        assistant_id: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.5,
        max_tokens: int = 4096,
        data_sources: Optional[List[Dict[str, Any]]] = None,
        model_id: Optional[str] = None,
    ):
        if not self.BASE:
            raise RuntimeError("Set AMPLIFY_BASE_URL (e.g., https://prod-api.vanderbilt.ai).")
        if not assistant_id or not isinstance(assistant_id, str):
            raise ValueError("assistant_id is required (string).")
        if not messages or not isinstance(messages, list):
            raise ValueError("messages is required (list of {'role','content'}).")

        url = f"{self.BASE}/chat"
        payload = {
            "data": {
                "temperature": float(temperature if temperature is not None else 0.5),
                "max_tokens": int(max_tokens if max_tokens is not None else 4096),
                "dataSources": data_sources if isinstance(data_sources, list) else [],
                "messages": messages,
                "options": {
                    "assistantId": assistant_id,
                    "model": {"id": (model_id or self.DEFAULT_MODEL)}
                },
            }
        }

        _dbg("POST", url, "body:", payload)
        try:
            r = requests.post(url, headers=self._headers(), data=json.dumps(payload), timeout=30)
        except requests.RequestException as e:
            raise RuntimeError(f"Network error @ {url}: {e!r}") from e

        _dbg("Status:", r.status_code)
        if r.status_code != 200:
            if r.status_code == 401:
                raise RuntimeError("401 Unauthorized — check AMPLIFY_API_KEY")
            if r.status_code == 403:
                raise RuntimeError("403 Forbidden — key invalid/expired or route not permitted for this key")
            if r.status_code == 404:
                raise RuntimeError("404 Not Found — check assistant_id")
            raise RuntimeError(f"{url} -> {r.status_code}: {r.text[:400]}")

        # Normalize reply shapes:
        # - {"data":"<string>"}
        # - {"data":{"text":"..."}}
        # - {"message":{"content":"..."}}
        # - {"messages":[...]}
        try:
            data = r.json()
        except ValueError:
            raise RuntimeError(f"Non-JSON response: {r.text[:200]}")

        reply = None
        if isinstance(data, dict):
            d = data.get("data", data)
            if isinstance(d, str):
                reply = d
            elif isinstance(d, dict):
                reply = d.get("text") or d.get("reply") or d.get("content")
            if not reply and "message" in data and isinstance(data["message"], dict):
                reply = data["message"].get("content") or data["message"].get("text")
            if not reply and "messages" in data and isinstance(data["messages"], list) and data["messages"]:
                last = data["messages"][-1]
                if isinstance(last, dict):
                    reply = last.get("content") or last.get("text")

        return _coerce_assistant_output({"reply": reply, "raw": data, "endpoint": url})

AssistantChatTool.output_type = _ASSIST_OUTPUT_TYPE


# ---------------- Agent ----------------
class ResearchAssistantAgent(MultiStepAgent):
    def __init__(self):
        tools = [APITool(), AssistantChatTool()]
        super().__init__(tools=tools, model="gpt-4o-mini")
        self.api_tool = tools[0]
        self.assistant_tool = tools[1]

    def initialize_system_prompt(self):
        # Return a string; 'system_prompt' property is read-only in smolagents.
        return "You are a research assistant that helps users find and summarize relevant academic papers or local Amplify files."

    def run(self):
        try:
            description = input("Please describe your research: ").strip()
        except EOFError:
            description = ""

        # --- 1) Ask your Amplify Assistant using /chat schema (matches working example) ---
        assistant_id = os.getenv("AMPLIFY_ASSISTANT_ID")
        messages = [{"role": "user", "content": description or "Hello from API"}]

        assistant_reply = None
        try:
            res = self.assistant_tool(
                assistant_id=assistant_id,
                messages=messages,
                temperature=0.5,
                max_tokens=4096,
                data_sources=[],  # customize if your tenant uses them
                model_id=os.getenv("AMPLIFY_MODEL_ID") or "gpt-4o-mini",
            )
            if isinstance(res, dict):
                assistant_reply = res.get("reply") or (res.get("raw") or {}).get("data")
            elif isinstance(res, list) and res and isinstance(res[0], dict):
                assistant_reply = res[0].get("reply")
            elif isinstance(res, str):
                try:
                    parsed = json.loads(res)
                    assistant_reply = parsed.get("reply", res)
                except Exception:
                    assistant_reply = res
        except Exception as e:
            print(f"[assistant call error] {e}", file=sys.stderr)

        if assistant_reply:
            print("\n--- Assistant Reply ---")
            print(assistant_reply)
            print()

        # --- 2) (Optional) Also list matching files via /files/query for visibility ---
        keywords = self.extract_keywords(description)
        all_results = []
        tool = self.api_tool
        for kw in keywords:
            try:
                out = tool(keyword=kw, page_size=25, max_pages=3)
            except Exception as e:
                print(f"[Tool error for keyword '{kw}']: {e}", file=sys.stderr)
                continue

            if isinstance(out, list):
                all_results.extend(out)
            elif isinstance(out, dict) and isinstance(out.get("data"), list):
                all_results.extend(out["data"])
            elif isinstance(out, str):
                try:
                    parsed = json.loads(out)
                    if isinstance(parsed, list):
                        all_results.extend(parsed)
                    elif isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
                        all_results.extend(parsed["data"])
                except json.JSONDecodeError:
                    pass
            elif isinstance(out, (int, float)) and out > 0:
                all_results.extend(getattr(tool, "_last_payload_list", []))
            elif isinstance(out, bool) and out:
                all_results.extend(getattr(tool, "_last_payload_list", []))

        summaries = self.summarize_results(all_results, description)
        self.display_results(summaries)

    def extract_keywords(self, description: str):
        base_keywords = []
        if description:
            try:
                vectorizer = CountVectorizer(stop_words="english", max_features=10)
                _ = vectorizer.fit_transform([description])
                base_keywords = list(vectorizer.get_feature_names_out())
            except ValueError:
                base_keywords = []
        generated_keywords = [
            w.strip(",.;:()[]{}\"'").lower()
            for w in description.split()
            if len(w.strip(",.;:()[]{}\"'")) > 4
        ]
        keywords = list({k for k in [*base_keywords, *generated_keywords] if k})
        return keywords or ["research"]

    def summarize_results(self, papers, user_description):
        out = []
        for p in papers:
            out.append({
                "title": p.get("name", "No Title"),
                "description": p.get("description", "") or "",
                "relation": f"This file relates to your research focusing on '{user_description}'.",
                "citation": f"{p.get('createdBy','Unknown')} ({p.get('createdAt','n.d.')})  — id: {p.get('id','')}",
            })
        return out

    def display_results(self, results):
        if not results:
            print("No relevant papers found.")
            if os.getenv("AMPLIFY_DEBUG"):
                print("Hint: ensure AMPLIFY_API_KEY is valid and that your Amplify account actually has files whose names start with your keywords. "
                      "See stderr for API statuses.", file=sys.stderr)
            return
        for r in results:
            print("Title:", r["title"])
            if r.get("description"):
                print("Description:", r["description"])
            print("Relation:", r["relation"])
            print("Citation:", r["citation"])
            print()

if __name__ == "__main__":
    agent = ResearchAssistantAgent()
    agent.run()
