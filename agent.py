"""AI Finance Companion — Priya Sharma"""

import json
import os
import sys
from datetime import date, timedelta
from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

if not os.environ.get("GEMINI_API_KEY"):
    raise SystemExit("GEMINI_API_KEY not set. Add it to .env before running.")

# ── Config ────────────────────────────────────────────────────────────────────

USER_PROFILE = {
    "name": "Priya Sharma",
    "age": 28,
    "city": "Bangalore",
    "monthly_income_inr": 120000,
    "stated_goal": "Save ₹15 lakh in 2 years for a house down payment in Bangalore",
}

SESSION_DATES = {1: "Monday, Nov 3 2025", 2: "Thursday, Nov 6 2025"}
SESSION_TODAY = {1: date(2025, 11, 3), 2: date(2025, 11, 6)}
MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")
MODEL_NAME = "gemini-2.0-flash"

# ── Memory Layer ──────────────────────────────────────────────────────────────

def load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_memory(mem: dict) -> None:
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2, ensure_ascii=False)
    _log("MEMORY SAVED", json.dumps(mem, indent=2, ensure_ascii=False))

# ── Logging ───────────────────────────────────────────────────────────────────

def _log(tag: str, msg: str = "") -> None:
    print(f"\n[{tag}] {msg}")

# ── Tool Executor ─────────────────────────────────────────────────────────────

from tools import TOOLS

def execute_tool(name: str, args: dict) -> str:
    _log("TOOL CALL", f"{name}({args})")
    fn = TOOLS.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    result = fn(**args)
    # tools.py leaves date-filtering to the caller — do it in code, not in the LLM
    if name == "get_recent_transactions" and "days" in args:
        from tools import CURRENT_SESSION
        cutoff = (SESSION_TODAY[CURRENT_SESSION] - timedelta(days=args["days"])).isoformat()
        result = [t for t in result if t["date"] >= cutoff]
    result_str = json.dumps(result, ensure_ascii=False)
    _log("TOOL RESULT", result_str)
    return result_str

# ── Tool Declarations ─────────────────────────────────────────────────────────

TOOL_CONFIG = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="get_recent_transactions",
        description="Get the user's transactions for the last N days. Returns a list with date, amount (negative=debit), category, merchant.",
        parameters={
            "type": "object",
            "properties": {"days": {"type": "integer", "description": "How many days back to fetch"}},
            "required": ["days"],
        },
    ),
    types.FunctionDeclaration(
        name="get_account_balance",
        description="Get CURRENT account balances in INR. Always call this for live data — never use a remembered balance, which may be stale.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    types.FunctionDeclaration(
        name="get_upcoming_bills",
        description="Get scheduled bills and auto-debits due in the next N days.",
        parameters={
            "type": "object",
            "properties": {"days": {"type": "integer", "description": "Days to look ahead (default 30)"}},
            "required": [],
        },
    ),
    types.FunctionDeclaration(
        name="set_reminder",
        description="Set a reminder for the user on a specific date.",
        parameters={
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "content": {"type": "string", "description": "Reminder message"},
            },
            "required": ["date", "content"],
        },
    ),
])

# ── System Prompt ─────────────────────────────────────────────────────────────

def build_system_prompt(session_num: int, memory: dict) -> str:
    p = USER_PROFILE
    prompt = f"""You are a personal AI finance companion for {p['name']}, {p['age']}, Bangalore.
Income: ₹{p['monthly_income_inr']:,}/month post-tax, credited on the 1st.
Goal: {p['stated_goal']}.
Today: {SESSION_DATES[session_num]}.

TOOL DISCIPLINE:
- Balances, bills, and transactions change over time — always fetch live via tools before quoting any figures. Never present a remembered number as current.
- Memory holds decisions, plans, and commitments only — not point-in-time financial data.
- Call set_reminder whenever the user asks, or when you judge it will help them follow through.

STYLE: Concise, warm, specific. No generic advice. Think like a trusted advisor who knows this person's full picture.
"""
    if session_num == 2 and memory:
        prompt += f"""
MEMORY FROM SESSION 1 (Monday, Nov 3):
{json.dumps(memory, indent=2, ensure_ascii=False)}

SESSION 2 — in your response to the user (without being asked):
1. Proactively connect the purchase question to the savings plan above.
2. Fetch live balance and upcoming bills via tools first — do not quote any numbers until you have done this.
3. Give a nuanced answer that weighs this purchase against her house fund goal specifically.
4. Call set_reminder if it helps her act on the decision.
"""
    return prompt.strip()

# ── Memory Extraction ─────────────────────────────────────────────────────────

_EXTRACT_PROMPT = """Extract what to persist to long-term memory from this conversation.
Return ONLY valid JSON — no markdown fences, no explanation.

RULES:
- Include: decisions, savings plan, commitments, reminders set (check tool calls), behavioral spending patterns.
- Exclude: current account balances and raw transaction data — those are point-in-time and will be stale next session.

JSON shape:
{
  "session_1_date": "2025-11-03",
  "savings_plan": {
    "monthly_target_inr": <number — what she committed to transferring to house fund>,
    "goal": "<her stated long-term goal>",
    "allocation": {"<label>": <monthly_inr>},
    "committed_on": "2025-11-03"
  },
  "commitments": ["<specific things Priya agreed to do>"],
  "reminders_set": [{"date": "YYYY-MM-DD", "content": "<string>"}],
  "spending_insights": ["<behavioral patterns — NOT point-in-time balances>"]
}"""

def _history_to_text(history: list) -> str:
    """Render chat history as readable text. Includes tool calls so extraction sees set_reminder."""
    lines = []
    for content in history:
        role = "User" if content.role == "user" else "Agent"
        for part in content.parts:
            if part.text:
                lines.append(f"{role}: {part.text}")
            elif part.function_call:
                fc = part.function_call
                lines.append(f"[Agent called: {fc.name}({dict(fc.args)})]")
    return "\n".join(lines)

def extract_memory(history: list, client: genai.Client) -> dict:
    _log("MEMORY EXTRACTION", "Extracting session memory via LLM...")
    history_text = _history_to_text(history)
    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=f"CONVERSATION:\n{history_text}\n\nINSTRUCTION:\n{_EXTRACT_PROMPT}",
        config=types.GenerateContentConfig(temperature=0),
    )
    raw = resp.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    try:
        mem = json.loads(raw)
        _log("EXTRACTED", json.dumps(mem, indent=2, ensure_ascii=False))
        return mem
    except json.JSONDecodeError:
        _log("EXTRACT WARNING", f"Non-JSON response — storing raw:\n{raw}")
        return {"raw_summary": raw}

# ── Agent Loop ────────────────────────────────────────────────────────────────

def run_turn(chat, user_msg: str) -> str:
    """Send one user message, resolve all tool calls in a loop, return final text."""
    response = chat.send_message(user_msg)
    while True:
        tool_calls = [p.function_call for p in response.parts if p.function_call]
        if not tool_calls:
            break
        fn_responses = []
        for fc in tool_calls:
            result = execute_tool(fc.name, dict(fc.args))
            fn_responses.append(
                types.Part.from_function_response(name=fc.name, response={"result": result})
            )
        response = chat.send_message(fn_responses)
    return response.text

# ── Session Runner ────────────────────────────────────────────────────────────

def run_session(session_num: int, messages: list) -> None:
    bar = "=" * 60
    print(f"\n{bar}\n  SESSION {session_num} — {SESSION_DATES[session_num]}\n{bar}")

    memory = load_memory()
    _log("MEMORY LOADED", json.dumps(memory, indent=2) if memory else "(empty — first session)")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    chat = client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            system_instruction=build_system_prompt(session_num, memory),
            tools=[TOOL_CONFIG],
            temperature=0.3,
        ),
    )

    for i, msg in enumerate(messages, 1):
        print(f"\n{'─' * 55}\nTURN {i}\n[USER] {msg}")
        reply = run_turn(chat, msg)
        print(f"\n[AGENT] {reply}")

    if session_num == 1:
        mem = extract_memory(chat.get_history(), client)
        save_memory(mem)
        print(f"\n{bar}\n  SESSION 1 COMPLETE\n  memory.json written to disk.\n  → Set CURRENT_SESSION = 2 in tools.py, then re-run.\n{bar}")
    else:
        print(f"\n{bar}\n  SESSION 2 COMPLETE\n{bar}")

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from tools import CURRENT_SESSION
    from sessions import SESSION_1, SESSION_2
    msgs = SESSION_1 if CURRENT_SESSION == 1 else SESSION_2
    run_session(CURRENT_SESSION, msgs)
