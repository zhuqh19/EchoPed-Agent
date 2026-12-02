#!/usr/bin/env python3
"""EchoPedAgent command-line entry point.

Usage:
    # Edit API_KEY, BASE_URL and MODEL in echoped_settings.py first.
    python EchoPedAgent.py
    python EchoPedAgent.py --a4c /path/to/a4c.avi --psax /path/to/psax.avi --no-agent
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from echoped_settings import DEFAULT_PAIRS_FILE, DEFAULT_PAIRS_BASE_DIR
from manager_agent import ask_manager_agent, local_intent_route
from summarizer_agent import qa_agent, summarizer_agent
from diagnostic_pipeline import get_diagnostic_result, run_diagnostic_pipeline
# Preserve the existing public model-loading entry points.
from sam3_inference import get_model, setup_model


def medical_agent_chat(user_message: str, video_a4c: str, video_psax: str):
    """Orchestrate the multimodal medical agent workflow."""
    print("=" * 50)
    print(f"User question: {user_message}")
    print(f"A4C attachment: {video_a4c}")
    print(f"PSAX attachment: {video_psax}")
    print("=" * 50)

    print("[Manager Agent] Routing the request...")
    route = ask_manager_agent(user_message, video_a4c, video_psax)

    if route == "qa":
        print("[Manager Agent] Branch A: QA.")
        answer = qa_agent(user_message)
        print("\n" + "=" * 20 + " Answer " + "=" * 20)
        print(answer)
        print("=" * 46 + "\n")
        return

    tool_result = get_diagnostic_result(video_a4c, video_psax)
    if tool_result.get("status") != "success":
        print("Tool execution failed. Error: ", tool_result.get("message"))
        return

    if route == "segmentation":
        print("[Manager Agent] Branch B: Segmentation only.")
        vid_paths = tool_result.get("video_paths", {})
        frame_paths = tool_result.get("frame_paths", {})
        print("\n[Result] Mask extraction completed!")
        print(f"A4C masked video: {vid_paths.get('A4C', 'Not generated')}")
        print(f"PSAX masked video: {vid_paths.get('PSAX', 'Not generated')}")
        print(f"ED/ES keyframes: {json.dumps(frame_paths, ensure_ascii=False, indent=2)}")
        print("\n")
        return

    # calculation / report
    print("[Manager Agent] Branch C: Passing results to the Summarizer Agent.")
    final_report = summarizer_agent(
        user_message,
        tool_result["numerical_data"],
        tool_result["plot_paths"],
    )
    print("\n" + "=" * 20 + " Final report (Summarizer Agent) " + "=" * 20)
    print(final_report)
    print("=" * 64 + "\n")


def load_selected_pairs(
    pairs_file: str = DEFAULT_PAIRS_FILE,
    base_dir: str = DEFAULT_PAIRS_BASE_DIR,
) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    current_pair: Dict[str, str] = {}

    if not os.path.exists(pairs_file):
        print(f"Error: {pairs_file} not found.")
        return []

    with open(pairs_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("VisitID:"):
            if current_pair:
                pairs.append(current_pair)
            parts = line.split(",")
            visit_id = parts[0].split(": ", 1)[1]
            gt_ef = line.split("GT_EF: ", 1)[1] if "GT_EF: " in line else "Unknown"
            current_pair = {"VisitID": visit_id, "GT_EF": gt_ef}
        elif line.startswith("A4C:"):
            current_pair["A4C"] = os.path.join(base_dir, line.split(": ", 1)[1])
        elif line.startswith("PSAX:"):
            current_pair["PSAX"] = os.path.join(base_dir, line.split(": ", 1)[1])

    if current_pair:
        pairs.append(current_pair)

    return pairs


def run_interactive():
    print("Loading test cases from selected_pairs.txt...")
    pairs = load_selected_pairs()

    if not pairs:
        print("No pairs found.")
        return

    print(f"\nFound {len(pairs)} test cases.")
    for i, p in enumerate(pairs):
        print(f"{i + 1}. VisitID: {p.get('VisitID')} (GT EF: {p.get('GT_EF', 'Unknown')})")

    while True:
        try:
            choice = input("\nSelect a case number (q to quit): ")
            if choice.lower() == "q":
                break

            idx = int(choice) - 1
            if not 0 <= idx < len(pairs):
                print("Invalid selection. Try again.")
                continue

            selected = pairs[idx]
            question = f"Please assess the ejection fraction using the echocardiography videos for case {selected['VisitID']}."

            if not os.path.exists(selected.get("A4C", "")) or not os.path.exists(selected.get("PSAX", "")):
                print(f"Error: Video files missing for {selected.get('VisitID')}")
                print(f"Expected A4C: {selected.get('A4C')}")
                print(f"Expected PSAX: {selected.get('PSAX')}")
                continue

            medical_agent_chat(question, selected["A4C"], selected["PSAX"])
        except ValueError:
            print("Enter a number.")
        except KeyboardInterrupt:
            print("\nExiting.")
            break


def parse_args():
    parser = argparse.ArgumentParser(description="EchoPedAgent: dual-view echocardiography analysis")
    parser.add_argument("--a4c", type=str, default="", help="Path to the A4C video")
    parser.add_argument("--psax", type=str, default="", help="Path to the PSAX video")
    parser.add_argument(
        "--question",
        type=str,
        default="Please assess the ejection fraction.",
        help="User question",
    )
    parser.add_argument("--no-agent", action="store_true", help="Run the quantitative pipeline without the LLM and print JSON")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.a4c and args.psax:
        if args.no_agent:
            result = run_diagnostic_pipeline(args.a4c, args.psax)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            medical_agent_chat(args.question, args.a4c, args.psax)
        return

    run_interactive()

if __name__ == "__main__":
    main()
