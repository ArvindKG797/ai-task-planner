# ai_reasoner.py (formerly reasoner.py)
import subprocess
from typing import Dict, Any

CONFIG = {
    "use_ollama": True,
    "ollama_model": "deepseek-v2:16b"# Your specified model
}

def call_ollama(prompt: str, model: str) -> str:
    """Run Ollama locally and return its response."""
    # NOTE: Using subprocess.run for Ollama
    try:
        proc = subprocess.run(
            ["ollama", "run", model],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            check=True,
        )
        return proc.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"Ollama Call Error: {e.stderr}")
        return f"Ollama Error: Cannot connect to {model}."


def generate_explanation(
    task: Dict[str, Any],
    suggested_assignee: str,
    match_score: float,
    reason_bits: Dict[str, Any]
) -> str:
    """
    Generate a concise, professional explanation for why an employee is suitable.
    """

    matched_skills = ", ".join(reason_bits.get("matched_skills", [])) or "relevant skills"
    workload_percent = reason_bits.get("workload_percent", 0)
    current_days_until = reason_bits.get("current_days_until")
    current_max_priority = reason_bits.get("current_max_priority", "Low")
    delay_risk = reason_bits.get("delay_risk", "Low")

    task_name = task.get("title") or "This task"
    task_priority = (task.get("priority") or "Normal").capitalize()
    task_deadline = task.get("due_date")

    # --- Clean deadline phrasing ---
    if current_days_until is None or current_days_until >= 9999:
        deadline_text = "no immediate deadline pressure"
    elif current_days_until <= 0:
        deadline_text = "an overdue critical deadline"
    else:
        deadline_text = f"a deadline in {current_days_until} days"

    # --- Deterministic fallback (NO LLM) ---
    simple_explanation = (
        f"{task_name} is a {task_priority}-priority task. "
        f"{suggested_assignee} has a {match_score*100:.0f}% skill match, covering {matched_skills}. "
        f"Their current workload is {workload_percent:.0f}%, with {deadline_text}. "
        f"Predicted delivery risk is {delay_risk}. "
        f"This makes them a balanced and reliable choice."
    )

    if not CONFIG.get("use_ollama"):
        return simple_explanation

    try:
        prompt = f"""
You are an AI assistant helping a manager assign work.

Write a **clear, professional explanation (max 70 words)** for why the following employee
is a good choice. Be decisive, avoid repetition, and do not invent facts.

Task: {task_name}
Task priority: {task_priority}
Task due_date: {task_deadline}

Employee: {suggested_assignee}
Skill Match: {match_score*100:.0f}%
Matched Skills: {matched_skills}
Current Workload: {workload_percent:.0f}%
due_date Pressure: {deadline_text}
Delay Risk: {delay_risk}
Highest Existing Task priority: {current_max_priority}

Rules:
- Mention delay risk once.
- If multiple candidates are equally suitable, imply balanced availability.
- Do NOT mention internal metrics or system terms.
"""

        out = call_ollama(prompt, CONFIG["ollama_model"])
        if out and "Ollama Error" not in out:
            return out.replace("\n", " ").strip()

    except Exception as e:
        print(f"LLM explanation error: {e}")

    return simple_explanation