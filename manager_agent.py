"""LLM function-calling router and local intent fallback."""
from __future__ import annotations

import re
from echoped_settings import MODEL
from llm_client import get_client


def local_intent_route(user_message: str) -> str:
    """Fallback intent routing when LLM tools are unavailable."""
    text = user_message.lower()
    # Keep legacy multilingual keywords as escaped data, not prompts.
    legacy_segmentation = ('\u5206\u5272', '\u63a9\u7801', '\u63d0\u53d6\u5de6\u5fc3\u5ba4', '\u5206\u5272\u89c6\u9891')
    legacy_calculation = ('\u5c04\u8840\u5206\u6570', '\u8bca\u65ad', '\u62a5\u544a', '\u8bc4\u4f30', '\u5fc3\u529f\u80fd')
    if re.search(r"\b(?:ef|lvef|edv|esv|ejection fraction|diagnos\w*|report\w*|assess\w*|evaluat\w*|cardiac function|heart function)\b", text) or any(k in text for k in legacy_calculation):
        return "calculation"
    if re.search(r"\b(?:mask\w*|segment\w*|extract (?:the )?left ventricl\w*)\b", text) or any(k in text for k in legacy_segmentation):
        return "segmentation"
    return "qa"


def ask_manager_agent(user_message: str, video_a4c: str, video_psax: str) -> str:
    """Route requests using LLM function calling, with a local keyword fallback on failure."""
    system_prompt = """You are a professional medical AI Manager Agent.
Your core responsibility is to select the next action based on the user's intent (intent routing).

Choose one of the following three routes:
1. Branch A (QA): For general medical knowledge questions, do not call any tools; answer directly.
2. Branch B (Segmentation only): If the user explicitly requests only left ventricular masks or segmented videos, call segmentation_tool only.
3. Branch C (Full report): If the user requests LVEF or ejection fraction assessment, or a diagnostic report, call calculation_tool.
"""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "segmentation_tool",
                "description": "Extract left ventricular masks from A4C and PSAX videos using EchoPed-SAM3. Call this tool when the user only requests masks or segmented videos.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "video_a4c": {"type": "string", "description": "Path to the A4C video file"},
                        "video_psax": {"type": "string", "description": "Path to the PSAX video file"},
                    },
                    "required": ["video_a4c", "video_psax"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculation_tool",
                "description": "Extract cardiac-cycle curves from segmented videos and compute LVEF, EDV, and ESV using the 5/6 area-length method. Call this tool for LVEF assessment or a diagnostic report.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "video_a4c": {"type": "string", "description": "Path to the A4C video file"},
                        "video_psax": {"type": "string", "description": "Path to the PSAX video file"},
                    },
                    "required": ["video_a4c", "video_psax"],
                },
            },
        },
    ]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"A4C attachment: {video_a4c}\nPSAX attachment: {video_psax}\nQuestion: {user_message}"},
    ]

    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        response_message = response.choices[0].message
        if getattr(response_message, "tool_calls", None):
            tool_names = [call.function.name for call in response_message.tool_calls]
            print(f"[Manager Agent] Selected tools: {', '.join(tool_names)}")
            if "calculation_tool" in tool_names:
                return "calculation"
            if "segmentation_tool" in tool_names:
                return "segmentation"

        # Treat a response without tool calls as QA.
        print("[Manager Agent] No tool calls; selected QA.")
        return "qa"
    except Exception as exc:
        print(f"[Manager Agent] LLM routing failed; using local keyword fallback. Error: {exc}")
        route = local_intent_route(user_message)
        print(f"[Manager Agent] Local fallback route: {route}")
        return route
