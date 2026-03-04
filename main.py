import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
from rag import RAGAgent
from ai_core.skill_matcher import match_skills
from ai_core.priority_engine import calculate_employee_pressure
from ai_core.ai_reasoner import generate_explanation
from ai_core.scoring import calculate_final_score
from ai_core.delay_predictor import predict_delay
from ai_core.DB import get_employee_delay_rate
from ai_core.DB import (
    load_all_tables_from_db, 
    write_new_assignment,          
    update_main_tables,            
    initialize_database_schema, 
    insert_new_task, 
    update_existing_task,
    update_task_completion_status,
)
from ai_core.db_config import TASK_COLUMNS, USER_COLUMNS

NUM_SUGGESTIONS = 10
MIN_SKILL_SCORE = 0.5 

def parse_current_tasks(task_list_str: Optional[str]) -> List[str]:
    """Safely converts the current_tasks string into a list of Task IDs."""
    if not task_list_str:
        return []
    # Assumes task IDs are stored as a comma-separated string
    return [s.strip() for s in str(task_list_str).split(',') if s.strip()]


def find_assigned_employee_id(task_id: str) -> Optional[str]:
    """Finds the employee_id currently assigned to a task by querying the DB."""
    try:
        data = load_all_tables_from_db()
        tasks_df = data['tasks']
        task_row = tasks_df[tasks_df[TASK_COLUMNS['task_id']].astype(str) == str(task_id)]
        
        if not task_row.empty:
            employee_id = task_row.iloc[0].get(TASK_COLUMNS['assigned_to'])
            if pd.notna(employee_id) and employee_id is not None:
                return str(employee_id)
    except Exception:
        pass
    return None

def orchestrate_task_assignment(task_data: pd.Series, employees_df: pd.DataFrame) -> pd.DataFrame:
    """
    Core orchestration logic: matches, filters, ranks, and generates suggestions.
    """
    ai_rows = []

    task_id = task_data[TASK_COLUMNS['task_id']]
    task_skills = task_data[TASK_COLUMNS['skills_required']]

    employee_metrics = []

    for _, emp in employees_df.iterrows():
        employee_id = emp[USER_COLUMNS['employee_id']]
        emp_name = emp[USER_COLUMNS['name']]
        emp_skillset = emp[USER_COLUMNS['skillset']]

        current_tasks_raw = emp[USER_COLUMNS['current_tasks']]
        current_tasks_str = current_tasks_raw if pd.notna(current_tasks_raw) else ""

        # Skill match
        score, matched = match_skills(task_skills, emp_skillset)

        # Workload + deadline pressure
        workload_percent, days_until_soonest, max_priority = calculate_employee_pressure(current_tasks_str)

        # ✅ NEW: deterministic final score
        final_score = calculate_final_score(score, workload_percent)

        # ✅ NEW: delay risk (safe default, no DB dependency)
        historical_delay_rate = get_employee_delay_rate(employee_id)

        delay_risk = predict_delay(
        assignee_workload_percent=workload_percent,
        historical_delay_rate=historical_delay_rate
)

        employee_metrics.append({
            "employee_id": employee_id,
            "first_name": emp_name,
            "Match_Score": score,
            "Final_Score": final_score,
            "Delay_Risk": delay_risk,
            "Matched_Skills": matched,
            "Workload_Percent": workload_percent,
            "Days_Until_Soonest": days_until_soonest if days_until_soonest is not None else 9999,
            "Max_priority": max_priority,
            "current_tasks_Str": current_tasks_str
        })

    metrics_df = pd.DataFrame(employee_metrics)

    qualified_df = metrics_df[metrics_df['Match_Score'] >= MIN_SKILL_SCORE].copy()
    if qualified_df.empty:
        return pd.DataFrame()

    # ✅ FIXED: rank by final weighted score
    qualified_df = qualified_df.sort_values(
    by=[
        "Final_Score",          # primary ranking
        "Workload_Percent",     # secondary (prefer less busy)
        "Days_Until_Soonest",   # tertiary (more time = safer)
        "employee_id"                # final deterministic tie-break
    ],
    ascending=[
        False,  # higher final score first
        True,   # lower workload first
        False,  # more days until deadline first
        True    # stable ordering
    ]
)

    suggestions_df = qualified_df.head(NUM_SUGGESTIONS).reset_index(drop=True)

    for rank, row in suggestions_df.iterrows():
        reason_bits = {
            "matched_skills": row['Matched_Skills'],
            "workload_percent": row['Workload_Percent'],
            "current_days_until": row['Days_Until_Soonest'],
            "current_max_priority": row['Max_priority'],
            "delay_risk": row['Delay_Risk']
        }

        explanation = generate_explanation(
            task_data,
            row['first_name'],
            row['Match_Score'],
            reason_bits=reason_bits
        )

        ai_rows.append({
            "Rank": rank + 1,
            "task_id": task_id,
            "Suggested_Assignee": row['first_name'],
            "Suggested_employee_id": row['employee_id'],
            "Match_Score": round(row['Match_Score'] * 100, 1),
            "Final_Score": round(row['Final_Score'], 3),
            "Workload_Percent": round(row['Workload_Percent'], 1),
            "Delay_Risk": row['Delay_Risk'],
            "AI_Notes": explanation,
            "current_tasks_Str": row['current_tasks_Str']
        })

    return pd.DataFrame(ai_rows)

def run_qna_workflow():
    """
    Workflow for the interactive Q&A Chatbot using the RAG Agent.
    """
    print("\n--- AI Q&A Chatbot ---")
    print("Initializing RAG Agent...")
    rag_agent = RAGAgent()
    
    if rag_agent.needs_rebuild():
        print("🔄 Changes detected. Rebuilding RAG index...")
        rag_agent.load_db_and_build_index()
        rag_agent.load_index()

    if rag_agent.index is None:
        print("RAG Agent failed to initialize. Cannot proceed with Q&A.")
        return

    print("Welcome! Ask a question about tasks or employees (type 'exit' to return).")

    while True:
        user_query = input("Ask a question > ").strip()
        
        if user_query.lower() == 'exit':
            print("Exiting Q&A Chatbot.")
            break
        
        if not user_query:
            continue
            
        print(f"DEBUG: Received query: '{user_query}'")
        
        retrieved_context = rag_agent.search(user_query, k=3)
        print(f"DEBUG: Retrieved {len(retrieved_context)} context chunks.")
        
        final_answer = rag_agent.generate_answer(
            user_query, 
            context=retrieved_context, 
            llm_model="deepseek-v2:16b" 
        )
        
        print(f"\nAI Answer: {final_answer}\n")

def simulate_manager_selection(suggestions_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if suggestions_df.empty:
        return None
        
    print("\n--- AI Suggestions for Manager ---")
    print(suggestions_df[['Rank', 'Suggested_Assignee', 'Match_Score', 'Workload_Percent', 'AI_Notes']].to_markdown(index=False))
    
    valid_ranks = suggestions_df['Rank'].tolist()
    selection_rank = None
    
    while selection_rank not in valid_ranks:
        try:
            rank_input = input(f"\nEnter the Rank (1-{len(valid_ranks)}) of the employee to assign, or type '0' to cancel: ")
            selection_rank = int(rank_input)
            
            if selection_rank == 0:
                print("Assignment cancelled by manager.")
                return None
            
            if selection_rank not in valid_ranks:
                print(f"Invalid rank. Please enter a number between 1 and {len(valid_ranks)}.")
        except ValueError:
            print("Invalid input. Please enter a number.")

    final_selection = suggestions_df[suggestions_df['Rank'] == selection_rank].iloc[0].to_dict() 
    
    task_id = final_selection['task_id']
    current_tasks = parse_current_tasks(final_selection['current_tasks_Str'])
    
    if str(task_id) not in current_tasks:
        current_tasks.append(str(task_id))
    
    final_selection['New_current_tasks_Str'] = ", ".join(current_tasks)

    print(f"\nManager selects Rank {final_selection['Rank']} ({final_selection['Suggested_Assignee']}).")
    
    return final_selection


def run_assignment_workflow(task_data: pd.Series, employees_df: pd.DataFrame):

    suggestions_df = orchestrate_task_assignment(task_data, employees_df)
    
    if suggestions_df.empty:
        print("Assignment failed: No suitable employees found.")
        return

    final_selection = simulate_manager_selection(suggestions_df)
    
    if not final_selection:
        print("Assignment cancelled by manager or selection failed.")
        return
    task_id = str(final_selection['task_id'])
    employee_id = str(final_selection['Suggested_employee_id'])
    
    id = write_new_assignment(
        task_id=task_id,
        employee_id=employee_id,
        rank=final_selection['Rank'],
        explanation=final_selection['AI_Notes']
    )
    
    if id is None:
        print("FATAL: Failed to log assignment. Stopping update sequence.")
        return

    update_main_tables(
        task_id=task_id,
        employee_id=employee_id,
        emp_name=final_selection['Suggested_Assignee'],
        new_current_tasks_str=final_selection['New_current_tasks_Str']
    )
    print("Assignment logged and main tables updated successfully.")


def get_new_task_input() -> pd.Series:
    print("\n--- NEW TASK INPUT ---")
    
    task_id = input(f"Enter new Task ID (e.g., T001 or 1001): ")
    if not task_id:
        print("Task ID cannot be empty.")
        return pd.Series()

    task_name = input("Enter Task name: ")
    task_description = input("Enter Task description: ")
    skills_required = input("Enter Skills Required (comma-separated, e.g., Python, SQL, AWS): ")
    priority = input("Enter priority (e.g., High, Normal, Low): ")
    deadline = input("Enter due_date (YYYY-MM-DD, e.g., 2025-12-30) or leave blank: ")
    
    new_task_data = {
        TASK_COLUMNS['task_id']: task_id,
        "title": task_name,
        "description": task_description,
        TASK_COLUMNS['skills_required']: skills_required,
        TASK_COLUMNS['priority']: priority,
        TASK_COLUMNS['deadline']: deadline or None,
        TASK_COLUMNS['assigned_to']: None          
    }
    
    return pd.Series(new_task_data)


def get_updated_task_input() -> pd.Series:
    print("\n--- UPDATE EXISTING TASK INPUT ---")
    
    task_id = input(f"Enter EXISTING Task ID to update (e.g., T001 or 1001): ")
    if not task_id:
        print("Task ID cannot be empty.")
        return pd.Series()

    print("\nEnter NEW values for the task fields:")
    task_name = input("Enter Task name: ")
    task_description = input("Enter Task description: ")
    skills_required = input("Enter Skills Required (comma-separated, e.g., Python, SQL, AWS): ")
    priority = input("Enter priority (e.g., High, Normal, Low): ")
    deadline = input("Enter due_date (YYYY-MM-DD, e.g., 2025-12-30) or leave blank: ")
    
    updated_task_data = {
        TASK_COLUMNS['task_id']: str(task_id), 
        "title": task_name,
        "description": task_description,
        TASK_COLUMNS['skills_required']: skills_required,
        TASK_COLUMNS['priority']: priority,
        TASK_COLUMNS['deadline']: deadline or None,
    }
    
    return pd.Series(updated_task_data)


def get_task_completion_input(employees_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    print("\n--- TASK COMPLETION INPUT ---")
    
    task_id = input(f"Enter Task ID to mark as COMPLETED: ")
    if not task_id:
        print("Task ID cannot be empty.")
        return None
    
    employee_id = find_assigned_employee_id(task_id)

    if not employee_id:
        print(f"Error: Task ID {task_id} is not currently assigned or does not exist.")
        return None

    emp_row = employees_df[employees_df[USER_COLUMNS['employee_id']].astype(str) == employee_id]
    if emp_row.empty:
        print(f"Error: Employee ID {employee_id} not found in employee data.")
        return None
        
    current_tasks_str = emp_row.iloc[0][USER_COLUMNS['current_tasks']]
    
    current_tasks_list = parse_current_tasks(current_tasks_str)
    
    if str(task_id) in current_tasks_list:
        current_tasks_list.remove(str(task_id))
    
    new_current_tasks_str = ", ".join(current_tasks_list)
    
    print(f"Task {task_id} currently assigned to {employee_id} will be marked completed.")
    
    return {
        'task_id': str(task_id),
        'employee_id': employee_id,
        'new_current_tasks_str': new_current_tasks_str
    }


def main():

    try:
        print("Running database initialization...")
        initialize_database_schema() 
    except Exception as e:
        print(f"\n--- FATAL: Database initialization failed. Check DB credentials in db_config.py ---")
        print(f"Error: {e}")
        return

    try:
        data = load_all_tables_from_db()
        employees_df = data['employees'] 
    except Exception as e:
        print(f"\n--- FATAL: Failed to load employee data. Check table existence or column names. ---")
        print(f"Error: {e}")
        return
    print("\n--- OPERATION SELECTION ---")
    operation = input("Do you want to (A)ssign a NEW Task, (U)pgrade an EXISTING Task, (C)omplete a Task, or (Q)uery the DB? (A/U/C/Q): ").upper()

    if operation == 'A':

        task_to_assign = get_new_task_input()
        if task_to_assign.empty: return

        task_id_val = task_to_assign[TASK_COLUMNS['task_id']]
        print(f"Attempting to insert new task {task_id_val} into tasks table...")
        if not insert_new_task(task_to_assign): return

        run_assignment_workflow(task_to_assign, employees_df)
        
    elif operation == 'U':
        task_to_upgrade = get_updated_task_input()
        if task_to_upgrade.empty: return
        task_id_val = task_to_upgrade[TASK_COLUMNS['task_id']]
        print(f"Attempting to update existing task {task_id_val} in tasks table...")
        if not update_existing_task(task_to_upgrade): return

        print(f"\nTask ID {task_id_val} details updated successfully.")
        
        reassign_prompt = input("Do you want to REASSIGN this task now based on the new details? (Y/N): ").upper()
        
        if reassign_prompt == 'Y':
            print("\nInitiating Reassignment Workflow...")
            run_assignment_workflow(task_to_upgrade, employees_df)
        else:
            print("Reassignment skipped. Task details updated successfully.")

    elif operation == 'C':
        completion_data = get_task_completion_input(employees_df)
        if not completion_data:
            print("Task completion aborted.")
            return

        success = update_task_completion_status(
            task_id=completion_data['task_id'],
            employee_id=completion_data['employee_id'],
            new_current_tasks_str=completion_data['new_current_tasks_str']
        )
        
        if success:
            print("Task successfully marked as COMPLETED and employee unassigned.")
        else:
            print("Task completion failed due to database error.")

    elif operation == 'Q':
        run_qna_workflow()
        
    else:
        print("Invalid operation selected. Exiting.")
        return
        
    print("\n AI Task Planning Workflow Complete.")


if __name__ == "__main__":
    main()