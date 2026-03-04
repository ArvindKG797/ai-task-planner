# ai_core/models.py
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date

# --- Input Models ---

class NewTaskInput(BaseModel):
    """Data received from the React form when submitting a new task."""
    task_id: str = Field(..., description="Unique ID for the task, e.g., 'T001'.")
    task_name: str
    description: str
    skills_required: str = Field(..., description="Comma-separated string of required skills.")
    priority: str = Field(default="Normal", description="Initial priority (High, Normal, Low).")
    deadline: Optional[date] = Field(None, description="Task deadline (YYYY-MM-DD).")

class AssignmentConfirm(BaseModel):
    """Data received when the manager selects a suggestion."""
    task_id: str
    suggested_employee_id: str = Field(..., alias="Suggested_employee_id")
    ai_suggestion_rank: int = Field(..., alias="Rank")
    ai_notes: str = Field(..., alias="AI_Notes")
    new_current_tasks_str: str = Field(..., alias="New_current_tasks_Str")


# --- Output Models ---

class AISuggestion(BaseModel):
    """Structure for a single AI suggestion sent back to React."""
    Rank: int
    task_id: str
    Suggested_Assignee: str
    Suggested_employee_id: str
    Match_Score: float = Field(..., description="Skill match score (0-100).")
    Workload_Percent: float
    AI_Notes: Optional[str] = Field(None)
    current_tasks_Str: Optional[str] = Field(None)