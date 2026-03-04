from datetime import datetime
from dateutil import parser
from typing import Optional, Tuple, Any
from .DB import get_db_connection, execute_query
from .db_config import TASK_TABLE, TASK_COLUMNS

def days_until(deadline: Any) -> Optional[int]:
    if not deadline:
        return None
        
    d = None
    if isinstance(deadline, str):
        try:
            d = parser.parse(deadline).date()
        except Exception:
            return None
    elif isinstance(deadline, datetime):
        d = deadline.date()
    else:
        try:
            d = deadline.date()
        except AttributeError:
            d = deadline
    
    return (d - datetime.today().date()).days

def compute_task_priority(deadline: Any, complexity: str = "Medium", priority_level: str = "Normal") -> str:
    days = days_until(deadline)
    complexity = (complexity or "Medium").lower()
    priority_level = (priority_level or "Normal").lower()

    # --- NEW: handle missing deadline ---
    if days is None:
        if priority_level == "high":
            return "Medium"
        return "Low"

    # --- Existing logic ---
    if days <= 2:
        return "High"
    if complexity == "high" and days <= 5:
        return "High"
    if days <= 5 or complexity == "medium" or priority_level == "high":
        return "Medium"

    return "Low"
def calculate_employee_pressure(task_id_list: str) -> Tuple[float, Optional[int], str]:
    """
    Calculates the combined workload and deadline pressure for an employee.
    
    Args:
        task_id_list: Comma-separated string of task_ids from employees.current_tasks.
        
    Returns:
        Tuple: (Workload_Percent, Days_Until_Soonest_due_date, Max_priority)
    """
    if not task_id_list:
        return 0.0, None, "Low"

    task_ids = [s.strip() for s in task_id_list.split(',') if s.strip()]
    
    WORKLOAD_MAX_CAPACITY = 10 
    workload_percent = min(100.0, (len(task_ids) / WORKLOAD_MAX_CAPACITY) * 100)
    conn = None
    try:
        conn = get_db_connection()
        task_list_str = ", ".join([f"'{tid}'" for tid in task_ids])
        query = f"""
        SELECT 
            "{TASK_COLUMNS['deadline']}", 
            "{TASK_COLUMNS['priority']}"
        FROM {TASK_TABLE}
        WHERE "{TASK_COLUMNS['task_id']}" IN ({task_list_str})
        ORDER BY "{TASK_COLUMNS['deadline']}" ASC;
        """
        results, col_names = execute_query(conn, query, fetch_results=True)

        if not results:
            return workload_percent, None, "Low"

        soonest_days = 365
        max_priority = "Low"
        priority_map = {"high": 3, "medium": 2, "low": 1, "normal": 2}

        for deadline, priority_str in results:
            current_days = days_until(deadline)
            if current_days is not None:
                soonest_days = min(soonest_days, current_days)
            
            p_val = priority_map.get(str(priority_str).lower(), 1)
            max_p_val = priority_map.get(max_priority.lower(), 1)
            if p_val > max_p_val:
                max_priority = str(priority_str)
                
        final_days = soonest_days if soonest_days != 365 else None
        
        return workload_percent, final_days, max_priority
        
    except Exception as e:
        print(f"Error calculating employee pressure: {e}")
        return workload_percent, None, "Low"
    finally:
        if conn:
            conn.close()