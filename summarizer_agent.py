"""LLM-based report generation and medical question answering."""
from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict, List

from echoped_settings import MODEL
from llm_client import get_client


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def summarizer_agent(user_message: str, numerical_data: Dict[str, Any], plot_paths: Dict[str, str]) -> str:
    """Generate the final report from numerical results and cardiac-cycle curves."""
    system_prompt = """You are a top-tier attending pediatric cardiologist and an expert in ultrasound image analysis (Summarizer Agent).
Your responsibility is to process the results or intents passed from the Manager Agent and generate a final response based on the specific task type:

[Task Handling Guidelines]
1. [QA Task]: If the user asks a general medical question, directly answer it based on your professional medical knowledge. Keep the response accurate, concise, and professional.
2. [Segmentation Task]: If the user only requested image segmentation, briefly summarize the execution result and mention the generated outputs.
3. [Report Generation Task]: If the user requests a full LVEF evaluation and diagnostic report, comprehensively evaluate the measured EF numerical data and the cardiac cycle curve graphs.

[Diagnostic Criteria for Pediatric Patients]
- >= 55% is Normal
- 50% - 55% is Mildly Abnormal
- < 50% is Severely Abnormal

[Report Requirements]
1. Explain the clinical significance of LVEF, EDV, and ESV.
2. Evaluate the A4C and PSAX cardiac-cycle curves: smoothness, noise, jumps, and whether ED/ES points are reasonable.
3. Combine the user's question to provide targeted advice.
4. Use clear, structured English, professional but understandable to ordinary patients.
"""

    vision_content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Original user question: {user_message}\n\n"
                "Numerical measurements from the tool (including LVEF, EDV, and ESV):\n"
                f"{json.dumps(numerical_data, ensure_ascii=False, indent=2)}\n\n"
                "Analyze the measurements and the quality of the accompanying cardiac-cycle curves to generate the final report."
            ),
        }
    ]

    if os.path.exists(plot_paths.get("A4C", "")):
        vision_content.append({"type": "text", "text": "[Figure 1: A4C analysis curve]"})
        vision_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encode_image(plot_paths['A4C'])}"},
            }
        )

    if os.path.exists(plot_paths.get("PSAX", "")):
        vision_content.append({"type": "text", "text": "[Figure 2: PSAX analysis curve]"})
        vision_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encode_image(plot_paths['PSAX'])}"},
            }
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": vision_content},
    ]

    print("[Summarizer Agent] Analyzing results and generating the final report...")
    response = get_client().chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content or ""


def qa_agent(user_message: str) -> str:
    system_prompt = """You are a professional, cautious pediatric echocardiography question-answering assistant. Answer medical knowledge questions in English, accurately, concisely, and clearly."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    response = get_client().chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content or ""
