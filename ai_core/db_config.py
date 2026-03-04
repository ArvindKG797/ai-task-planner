DB_HOST = "localhost"
DB_NAME = "Details"
DB_USER = "postgres"
DB_PASSWORD = "arvind"

TASK_TABLE = "tasks"
TASK_COLUMNS = {
    "task_id": "task_id", 
    "assigned_to": "ai_suggested_employees", 
    "deadline": "due_date",
    "priority": "priority",
    "skills_required": "required_skills",
    "description": "description"
}

USER_TABLE = "employees"
USER_COLUMNS = {
    "employee_id": "employee_id",
    "name": "first_name",
    "skillset": "skillset",
    "current_tasks": "current_tasks" 
}

LOG_TABLE = "audit_logs"  
LOG_COLUMNS = {
    "id": "id",    
    "task_id": "task_id",  
    "employee_id": "employee_id",       
    "assignment_date": "created_at",
    "ai_suggestion_rank": "ai_suggestion_rank",
    "description": "description"
}
