from typing import Optional
import json
import subprocess
import shlex

MODEL_NAME = "mistral:instruct" 
# ---------------------

SYSTEM_PROMPT = """
You are an expert Text-to-SQL translator. Your task is to convert a user's question into a valid, executable PostgreSQL SELECT query based ONLY on the provided database schema.

### Database Schema (PostgreSQL)
-- NOTE: Task IDs and Employee IDs are stored as TEXT/VARCHAR.
CREATE TABLE users (
    "employee_id" VARCHAR(50) PRIMARY KEY,
    "first_name" VARCHAR(255) NOT NULL,
    "skillset" TEXT,
    "current_tasks" TEXT -- Comma-separated list of task_ids
);
CREATE TABLE tasks (
    "task_id" VARCHAR(50) PRIMARY KEY,
    "title" VARCHAR(255) NOT NULL,
    "description" TEXT,
    "required_skills" TEXT,
    "priority" VARCHAR(50),
    "due_date" DATE,
    "Status" VARCHAR(50) DEFAULT 'New',
    "ai_suggested_employees" VARCHAR(50) REFERENCES users("employee_id")
);
CREATE TABLE output_log (
    "Log_ID" SERIAL PRIMARY KEY,
    "Timestamp" TIMESTAMP WITH TIME ZONE,
    "task_id" VARCHAR(50),
    "employee_id" VARCHAR(50),
    "AI_Rank" INTEGER
);

### Rules
1. ALWAYS use the exact table and column names enclosed in DOUBLE QUOTES (e.g., "employee_id", "title").
2. ALWAYS join the 'users' and 'tasks' tables on "tasks"."ai_suggested_employees" = "users"."employee_id" when querying both.
3. NEVER generate explanatory text, markdown formatting (like ```sql), or comments. RETURN ONLY the raw SQL query.
4. Filter text columns using ILIKE for case-insensitivity (e.g., WHERE "first_name" ILIKE '%Arvind%').
"""

def generate_sql_query(question: str) -> Optional[str]:
    """
    Executes the Ollama CLI command directly via subprocess using shell=True.
    """
    print(f"\n[Ollama Agent]: Generating SQL for: '{question}' (Using CLI Subprocess, shell=True)...")
    
    # 1. Prepare the full prompt string
    full_prompt = f"{SYSTEM_PROMPT}\n---\nUSER QUESTION: {question}"
    
    # 2. Quoting the prompt is essential for the shell
    quoted_prompt = shlex.quote(full_prompt)

    # 3. Create the command as a single string
    command = f"ollama run {MODEL_NAME} {quoted_prompt} --json"
    
    try:
        # Execute the command with shell=True
        result = subprocess.run(
            command, 
            capture_output=True, 
            text=True, 
            check=True,
            shell=True, 
            encoding='utf-8'
        )
        
        # 4. Parse the audit_logs (standard Ollama JSON streaming)
        output_lines = result.stdout.strip().split('\n')
        
        # Look for the last valid JSON response line
        final_response_json = {}
        for line in reversed(output_lines):
            try:
                final_response_json = json.loads(line)
                if 'response' in final_response_json:
                    break
            except json.JSONDecodeError:
                continue

        sql_query = final_response_json.get("response", "").strip()

        # 5. Clean the audit_logs
        if "```sql" in sql_query:
            sql_query = sql_query.split("```sql")[-1].split("```")[0].strip()

        if sql_query.lower().startswith("select") or sql_query.lower().startswith("with"):
             return sql_query
        
        # Fallback if a clean query wasn't found in the response field
        if not sql_query:
             print("Warning: Could not extract query from JSON response. Falling back to raw audit_logs.")
             sql_query = result.stdout.strip()
             if "```sql" in sql_query:
                sql_query = sql_query.split("```sql")[-1].split("```")[0].strip()
             if sql_query.lower().startswith("select"):
                return sql_query

        return None

    except subprocess.CalledProcessError as e:
        print(f"CLI Error (Code {e.returncode}): Ollama failed. Stderr: {e.stderr}")
        return None
    except Exception as e:
        print(f"General Error during CLI execution: {e}")
        return None