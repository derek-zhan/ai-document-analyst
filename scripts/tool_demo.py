"""
Day 4 — Tool calling basics, with no framework.

Run from the project root (makes real, paid API calls):

    python -m scripts.tool_demo
    python -m scripts.tool_demo "Compare the tolerances of CAL-200 and PRS-310"

THE BIG IDEA
------------
Claude never runs code itself. Tool calling is a conversation protocol:

  1. We send Claude the question PLUS a list of tools (name, description, JSON schema).
  2. If Claude needs a tool, it stops and replies with stop_reason == "tool_use" and one
     or more `tool_use` blocks: "please call get_device_specs with {'device_id': 'CAL-200'}".
  3. OUR code validates the arguments, runs the function, and sends the output back as a
     `tool_result` block in a new user message.
  4. Claude reads the result and either asks for another tool (back to step 2) or writes
     the final answer (stop_reason == "end_turn").

Because our code sits between the model and every action, we decide what is allowed.
That is the foundation for Week 3's safety work (read-only vs. approved writes).

The Anthropic SDK also has a "tool runner" helper that drives this loop for you. We write
the loop by hand here on purpose, so every step is visible.
"""

import os
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from app.analyzers import refusal_fallback_kwargs
from app.pricing import estimate_cost_usd

load_dotenv()  # ANTHROPIC_API_KEY, ANTHROPIC_MODEL from .env

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")

# Safety limit: never let the loop run forever (e.g. if the model keeps calling tools).
MAX_TURNS = 5


# ---------------------------------------------------------------------------
# 1. The "business system" — a fake device database.
#    In Week 3 this becomes a call to the mock .NET API. All data is synthetic.
# ---------------------------------------------------------------------------
DEVICES: dict[str, dict] = {
    "CAL-200": {
        "name": "CAL-200 Pressure Calibrator",
        "range": "0–200 bar",
        "accuracy_tolerance": "±0.025% of full scale",
        "calibration_interval_months": 12,
    },
    "PRS-310": {
        "name": "PRS-310 Pressure Sensor",
        "range": "0–350 bar",
        "accuracy_tolerance": "±0.1% of full scale",
        "calibration_interval_months": 24,
    },
    "THM-050": {
        "name": "THM-050 Thermometer Probe",
        "range": "-50–150 °C",
        "accuracy_tolerance": "±0.05 °C",
        "calibration_interval_months": 6,
    },
}


# ---------------------------------------------------------------------------
# 2. The tool function — plain Python, no AI involved, easy to unit test.
#    It raises ValueError for bad input; the loop turns that into an error result.
# ---------------------------------------------------------------------------
def get_device_specs(device_id: str) -> dict:
    """Return the specs for one device. Read-only: it never changes anything."""
    if not isinstance(device_id, str) or not device_id.strip():
        raise ValueError("device_id must be a non-empty string")
    # Treat model output as untrusted input: normalise it before using it.
    key = device_id.strip().upper()
    if key not in DEVICES:
        known = ", ".join(sorted(DEVICES))
        raise ValueError(f"Unknown device '{device_id}'. Known devices: {known}")
    return {"device_id": key, **DEVICES[key]}


# ---------------------------------------------------------------------------
# 3. The tool definition Claude sees. The model only knows what we write here,
#    so the description matters as much as the code: say what the tool does and
#    when to use it.
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "name": "get_device_specs",
        "description": (
            "Look up the technical specifications of a calibration device by its ID "
            "(for example 'CAL-200'). Returns name, measurement range, accuracy tolerance "
            "and calibration interval. Use this whenever the user asks about a specific "
            "device instead of guessing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "device_id": {"type": "string", "description": "Device ID, e.g. 'CAL-200'"},
            },
            "required": ["device_id"],
            # Reject any extra arguments the model might invent.
            "additionalProperties": False,
        },
        # strict: the API guarantees tool inputs match the schema exactly.
        "strict": True,
    }
]

# Maps tool names to Python functions. Only tools listed here can ever run:
# if the model asks for anything else, we refuse.
TOOL_FUNCTIONS = {"get_device_specs": get_device_specs}


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (content for Claude, is_error)."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return f"Error: unknown tool '{name}'", True
    try:
        result = function(**tool_input)
    except (TypeError, ValueError) as exc:
        # Send the error back to Claude instead of crashing. Claude can read it and
        # recover, e.g. tell the user the device does not exist.
        return f"Error: {exc}", True
    return str(result), False


# ---------------------------------------------------------------------------
# 4. The loop.
# ---------------------------------------------------------------------------
def ask(question: str) -> str:
    client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    # The API is stateless: we keep the whole conversation and resend it every turn.
    messages = [{"role": "user", "content": question}]
    total_cost = 0.0

    for turn in range(1, MAX_TURNS + 1):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system="You answer questions about calibration devices. Use tools for device facts; never invent specs.",
            tools=TOOLS,
            messages=messages,
            # Refusal fallback where the model supports it (see app/analyzers.py).
            **refusal_fallback_kwargs(MODEL),
        )

        # Cost accounting for this round trip (every turn is billed separately).
        cost = estimate_cost_usd(response.model, response.usage.input_tokens, response.usage.output_tokens) or 0.0
        total_cost += cost
        print(
            f"[turn {turn}] stop_reason={response.stop_reason} "
            f"in={response.usage.input_tokens} out={response.usage.output_tokens} cost=${cost:.4f}"
        )

        # Always add Claude's reply to the history, unchanged. It may contain thinking
        # blocks and tool_use blocks; the API needs them back exactly as sent.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            print(f"Total estimated cost: ${total_cost:.4f}")
            return "".join(block.text for block in response.content if block.type == "text")

        if response.stop_reason == "refusal":
            return "The model declined to answer this request."

        if response.stop_reason == "max_tokens":
            return "The answer was cut off (max_tokens reached)."

        if response.stop_reason == "tool_use":
            # Claude may ask for several tools at once (e.g. two devices).
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(f"  -> Claude calls {block.name}({block.input})")
                content, is_error = run_tool(block.name, block.input)
                print(f"  <- {'ERROR ' if is_error else ''}{content}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,  # links this result to Claude's request
                    "content": content,
                    "is_error": is_error,
                })
            # All results go back together in ONE user message.
            messages.append({"role": "user", "content": tool_results})
            continue

        # Any other stop reason (e.g. pause_turn): just send the conversation back.

    return f"Stopped after {MAX_TURNS} turns without a final answer."


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What's the accuracy tolerance of CAL-200, and how often must it be calibrated?"
    print(f"Q: {question}\n")
    print(f"\nA: {ask(question)}")
