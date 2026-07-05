"""
Vision-only computer-use agent.

Loop: screenshot -> VLM (NVIDIA NIM) -> JSON action -> pyautogui -> repeat.
No accessibility tree — the model sees only pixels.

Usage:
    .venv/bin/python agent.py "open Safari and search for weather in Tokyo"
    .venv/bin/python agent.py --max-steps 30 "your task"

Abort at any time by slamming the mouse into the top-left corner
(pyautogui failsafe) or Ctrl+C in the terminal.
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time

import pyautogui
import requests
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

INVOKE_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "qwen/qwen3-vl-32b-instruct"
API_KEY = os.getenv("OPEN_ROUTER_API_KEY")

# Longest image side sent to the model. Coordinates come back in this
# space and are scaled to the real screen before acting.
MAX_IMG_SIDE = 1440

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.3

SYSTEM_PROMPT = """\
You are a computer-use agent controlling a macOS machine through screenshots and mouse/keyboard actions.

Each turn you receive the current screenshot. Respond with your reasoning followed by EXACTLY ONE action as a JSON object on the last line, wrapped in a ```json code block.

Coordinates are NORMALIZED to 0-1000 on both axes: x=0 is the left edge, x=1000 the right edge; y=0 the top edge, y=1000 the bottom edge of the screenshot.

Available actions:
{"action": "click", "x": <int>, "y": <int>}
{"action": "double_click", "x": <int>, "y": <int>}
{"action": "right_click", "x": <int>, "y": <int>}
{"action": "move", "x": <int>, "y": <int>}                       # hover only
{"action": "drag", "x": <int>, "y": <int>, "to_x": <int>, "to_y": <int>}
{"action": "type", "text": "<string>"}                            # types into the focused element
{"action": "key", "keys": ["command", "space"]}                   # hotkey / single key press
{"action": "scroll", "x": <int>, "y": <int>, "amount": <int>}     # positive = up, negative = down; scrolls at (x, y)
{"action": "wait", "seconds": <float>}                            # wait for UI to settle / page to load
{"action": "done", "success": true|false, "summary": "<what happened>"}

Key names for "key": command, ctrl, alt/option, shift, enter, esc, tab, space, backspace, delete, up, down, left, right, f1-f12, plus any single character.

Memory: you have NO memory between turns except the action history shown to you. Every action MUST include a "note" field — a short message to your future self recording progress and anything learned, e.g. {"action": "click", "x": 162, "y": 339, "note": "opening result 1/5: ycombinator.com official site"} or {"action": "click", "x": 195, "y": 60, "note": "done reading result 1 (YC = startup accelerator, funds 2x/year); going back; next open result 2"}. When reading a page for a later summary, put the key facts in the note — otherwise they are lost.

Rules:
- ONE action per turn. After it executes you get a fresh screenshot.
- Check your history notes FIRST to see what is already done. Never redo a step your notes say is complete.
- Click targets precisely: aim at the CENTER of buttons, fields, links.
- ALWAYS click an input field immediately before typing into it — never assume it has focus.
- After typing, VERIFY in the next screenshot that your text actually appeared. If it did not, the field was not focused: click directly on it, then retype. Do not repeat the same "type" action twice in a row.
- Use "key" with ["command", "space"] to open Spotlight for launching apps on macOS.
- If the screen has not changed after your action, try a different approach instead of repeating it.
- If a page/app is still loading, use "wait".
- When the task is complete (or impossible), use "done" with an honest summary.
- Never invent coordinates for things you cannot see in the screenshot.
"""


def screenshot_b64():
    """Grab screen, downscale for the model. Returns (b64_png, img_w, img_h, screen_w, screen_h)."""
    img = pyautogui.screenshot()
    screen_w, screen_h = pyautogui.size()  # logical points, what pyautogui clicks in
    scale = min(1.0, MAX_IMG_SIDE / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode(), img.width, img.height, screen_w, screen_h


def call_model(messages):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Accept": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 16384,
        "temperature": 0.60,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0,
        "repetition_penalty": 1,
        "stream": False,
    }
    for attempt in range(3):
        resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=300)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        if resp.status_code in (429, 500, 502, 503) and attempt < 2:
            wait = 5 * (attempt + 1)
            print(f"  API {resp.status_code}, retrying in {wait}s...")
            time.sleep(wait)
            continue
        raise RuntimeError(f"API error {resp.status_code}: {resp.text[:500]}")


def parse_action(text):
    """Pull the last JSON object with an "action" key out of the model reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates += re.findall(r"(\{[^{}]*\"action\"[^{}]*\})", text)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "action" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


def execute(act, img_w, img_h, screen_w, screen_h):
    """Run one action. Model coords are normalized 0-1000; scale to screen space."""

    def pt(x, y):
        px = round(min(max(x, 0), 1000) / 1000 * screen_w)
        py = round(min(max(y, 0), 1000) / 1000 * screen_h)
        return min(px, screen_w - 1), min(py, screen_h - 1)

    name = act["action"]
    if name == "click":
        x, y = pt(act["x"], act["y"])
        pyautogui.click(x, y)
    elif name == "double_click":
        x, y = pt(act["x"], act["y"])
        pyautogui.doubleClick(x, y)
    elif name == "right_click":
        x, y = pt(act["x"], act["y"])
        pyautogui.rightClick(x, y)
    elif name == "move":
        x, y = pt(act["x"], act["y"])
        pyautogui.moveTo(x, y, duration=0.2)
    elif name == "drag":
        x, y = pt(act["x"], act["y"])
        tx, ty = pt(act["to_x"], act["to_y"])
        pyautogui.moveTo(x, y, duration=0.2)
        pyautogui.dragTo(tx, ty, duration=0.6, button="left")
    elif name == "type":
        pyautogui.write(act["text"], interval=0.02)
    elif name == "key":
        keys = [k.lower().replace("option", "alt").replace("cmd", "command") for k in act["keys"]]
        pyautogui.hotkey(*keys) if len(keys) > 1 else pyautogui.press(keys[0])
    elif name == "scroll":
        x, y = pt(act.get("x", 500), act.get("y", 500))
        pyautogui.moveTo(x, y)
        pyautogui.scroll(act["amount"] * 5)  # pyautogui units are tiny; amplify
    elif name == "wait":
        time.sleep(min(float(act.get("seconds", 2)), 15))
    else:
        raise ValueError(f"unknown action: {name}")


def describe(act):
    name = act["action"]
    detail = {k: v for k, v in act.items() if k != "action"}
    return f"{name} {json.dumps(detail, ensure_ascii=False)}" if detail else name


def run(task, max_steps):
    history = []  # text log of past steps, fed back to the model
    last_act = None  # previous action minus note, for repeat detection
    print(f"Task: {task}\nModel: {MODEL}\nFailsafe: slam mouse to top-left corner to abort.\n")
    time.sleep(2)  # give user a moment to bring the target screen forward

    for step in range(1, max_steps + 1):
        b64, img_w, img_h, screen_w, screen_h = screenshot_b64()

        history_txt = "\n".join(history[-40:]) if history else "(none yet — this is the first step)"
        user_text = (
            f"TASK: {task}\n\n"
            "Coordinates are normalized 0-1000 on both axes.\n"
            f"Step {step} of max {max_steps}.\n\n"
            f"Previous steps:\n{history_txt}\n\n"
            "Current screenshot is attached. Decide the next single action."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ]

        print(f"--- step {step}/{max_steps} ---")
        reply = call_model(messages)
        act = parse_action(reply)

        if act is None:
            print(f"  no parsable action in reply:\n{reply[:800]}")
            history.append(f"{step}. MODEL ERROR: reply had no valid action JSON")
            continue

        # show trimmed reasoning + the action
        reasoning = re.sub(r"```.*?```", "", reply, flags=re.DOTALL).strip()
        if reasoning:
            print(f"  model: {reasoning[:300]}")
        print(f"  action: {describe(act)}")

        if act["action"] == "done":
            ok = act.get("success", False)
            print(f"\n{'DONE' if ok else 'GAVE UP'}: {act.get('summary', '')}")
            return ok

        try:
            execute(act, img_w, img_h, screen_w, screen_h)
            entry = f"{step}. {describe(act)}"
            prev = {k: v for k, v in act.items() if k != "note"}
            if prev == last_act:
                entry += "  <-- WARNING: you repeated the exact same action as last step. It is NOT working. You MUST try something different (e.g. click the target field first, or use another UI path)."
            last_act = prev
            history.append(entry)
        except pyautogui.FailSafeException:
            print("\nABORTED by failsafe (mouse in corner).")
            return False
        except Exception as e:
            print(f"  execution failed: {e}")
            history.append(f"{step}. {describe(act)} -> FAILED: {e}")

        time.sleep(1.0)  # let the UI settle before the next screenshot

    print(f"\nSTOPPED: hit max steps ({max_steps}) without 'done'.")
    return False


def main():
    ap = argparse.ArgumentParser(description="Vision-only computer-use agent (pyautogui + NVIDIA NIM)")
    ap.add_argument("task", help="natural-language task to perform")
    ap.add_argument("--max-steps", type=int, default=25)
    args = ap.parse_args()

    if not API_KEY:
        sys.exit("OPEN_ROUTER_API_KEY not set — put it in .env")

    ok = run(args.task, args.max_steps)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
