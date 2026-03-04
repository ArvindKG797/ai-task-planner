# AI Task Planner - Core Module (Python)

This repository contains a standalone AI decision engine for a task planner.
It reads **tasks** and **employees** from CSV or Excel files, computes:

- Skill matching (who fits a task)
- priority (High/Medium/Low)
- Delay risk (Low/Medium/High)
- An AI-generated explanation (optionally via local **ollama** CLI)

## Structure

```
ai_task_planner/
  data/
    tasks.csv, tasks.xlsx
    employees.csv, employees.xlsx
  ai_core/
    skill_matcher.py
    priority_engine.py
    delay_predictor.py
    ai_reasoner.py
  main.py
  requirements.txt
  README.md
```

## How to run

1. Create a virtual environment and install requirements:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # or .\.venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. Run the orchestrator (it will auto-pick files in `data/`):
   ```bash
   python main.py --out data/ai_output.xlsx
   ```

3. To enable Ollama (optional): update `ai_core/ai_reasoner.py` CONFIG to set `use_ollama=True`
   and set `ollama_model` to the model name you have locally. The code expects `ollama` CLI
   to be available on PATH and uses `ollama run <model> --prompt "..."` command. Adjust if your setup differs.

## Notes

- Input accepts CSV or XLSX for both tasks and employees. The module is tolerant to minor column name variations.
- Explanation generation falls back to a deterministic string when Ollama is not available or disabled.
- This module is intentionally lightweight and designed to be integrated later into your backend or used as a
  standalone command-line tool.