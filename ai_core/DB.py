import psycopg2
import pandas as pd
from typing import Optional, Dict, Tuple
import datetime
import numpy as np
from sqlalchemy import create_engine


# Assuming db_config.py defines connection details and table/column names
from ai_core.db_config import (
    DB_HOST, DB_NAME, DB_USER, DB_PASSWORD,
    TASK_TABLE, USER_TABLE, LOG_TABLE,
    TASK_COLUMNS, USER_COLUMNS
)

# --- Database Connection and Query Execution ---
def get_sqlalchemy_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}"
    )

def get_db_connection():
    """Establishes and returns a connection to the PostgreSQL database."""
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        return conn
    except psycopg2.Error as e:
        print(f"FATAL: Database connection failed: {e}")
        return None

def execute_query(conn, query, params=None, fetch_results=False) -> Tuple[list, list]:
    """
    Executes a SQL query. Commits changes for DML/DDL. 
    Returns data (rows, columns) for SELECT queries if fetch_results=True.
    """
    cursor = conn.cursor()
    results = []
    col_names = []
    try:
        cursor.execute(query, params)
        
        # --- FIX: Retrieve results only if requested and available ---
        if fetch_results and cursor.description: 
            results = cursor.fetchall()
            col_names = [desc[0] for desc in cursor.description]
            
        conn.commit()
        
        return results, col_names # Always return the two-item tuple
        
    except psycopg2.Error as e:
        conn.rollback()
        print(f"SQL Execution Error: {e}") 
        raise e
    finally:
        cursor.close()
        
    return [], [] # Fallback return if error handling above doesn't catch it

# --- Initialization ---

def initialize_database_schema():
    """Creates the necessary tables if they don't exist (tasks, users, output_log)."""
    conn = get_db_connection()
    if conn is None:
        return

    cursor = conn.cursor()

    try:
        # 1. Create Tasks Table (No changes needed)
        cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {TASK_TABLE} (
            "{TASK_COLUMNS['task_id']}" VARCHAR(50) PRIMARY KEY,
            "title" VARCHAR(255) NOT NULL,
            "description" TEXT,
            "{TASK_COLUMNS['skills_required']}" TEXT NOT NULL,
            "{TASK_COLUMNS['priority']}" VARCHAR(50),
            "{TASK_COLUMNS['deadline']}" DATE,
            "Status" VARCHAR(50) DEFAULT 'New',
            "{TASK_COLUMNS['assigned_to']}" VARCHAR(50)
        );
        """)

        # 2. Create Users/Employees Table (No changes needed)
        cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {USER_TABLE} (
            "{USER_COLUMNS['employee_id']}" VARCHAR(50) PRIMARY KEY,
            "{USER_COLUMNS['name']}" VARCHAR(255) NOT NULL,
            "{USER_COLUMNS['skillset']}" TEXT,
            "{USER_COLUMNS['current_tasks']}" TEXT DEFAULT '',
            "Role" VARCHAR(100)
        );
        """)
        
        # 3. Create Output Log Table
        # --- FINAL FIX: Using consistent Mixed Case for ALL columns ---
        cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
            "Log_ID" SERIAL PRIMARY KEY,
            "created_at" TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP, 
            "task_id" VARCHAR(50) NOT NULL,
            "employee_id" VARCHAR(50),
            "Emp_first_name" VARCHAR(255),
            "AI_Rank" INTEGER,
            "AI_Notes" TEXT
        );
        """)
        # -----------------------------------------------------------------

        conn.commit()
        print("Database schema initialization complete.")
    except psycopg2.Error as e:
        print(f"Error initializing schema: {e}")
        conn.rollback()
    finally:
        cursor.close()
        conn.close()

# --- Read/Load Data (No changes needed) ---

def load_all_tables_from_db() -> Dict[str, pd.DataFrame]:
    """Loads all critical tables (tasks, users) into DataFrames."""
    engine = get_sqlalchemy_engine()

    data = {}
    try:
        employees_query = f"SELECT * FROM {USER_TABLE};"
        data['employees'] = pd.read_sql(employees_query, engine)

        tasks_query = f"SELECT * FROM {TASK_TABLE};"
        data['tasks'] = pd.read_sql(tasks_query, engine)

    except Exception as e:
        print(f"Error loading tables from DB: {e}")
        raise e

    return data
# --- Write/Update Data Functions (No changes needed in insert/update task) ---

def insert_new_task(task_data: pd.Series) -> bool:
    """Inserts a new task into the tasks table."""
    conn = get_db_connection()
    if conn is None:
        return False
        
    insert_query = f"""
    INSERT INTO {TASK_TABLE} (
        "{TASK_COLUMNS['task_id']}", "title", "description", "{TASK_COLUMNS['skills_required']}", 
        "{TASK_COLUMNS['priority']}", "{TASK_COLUMNS['deadline']}", "Status"
    ) VALUES (%s, %s, %s, %s, %s, %s, 'New');
    """
    
    values = (
        task_data.get(TASK_COLUMNS['task_id']),
        task_data.get('title'),
        task_data.get('description'),
        task_data.get(TASK_COLUMNS['skills_required']),
        task_data.get(TASK_COLUMNS['priority']),
        task_data.get(TASK_COLUMNS['deadline'])
    )

    try:
        # execute_query is used here for a DML operation (INSERT)
        execute_query(conn, insert_query, values)
        print(f"✅ Successfully inserted new task {task_data.get(TASK_COLUMNS['task_id'])} into {TASK_TABLE}.")
        return True
    except Exception as e:
        print(f"FATAL: Error inserting new task: {e}")
        return False
    finally:
        conn.close()


def update_existing_task(task_data: pd.Series) -> bool:
    """Updates the details of an existing task in the tasks table (used for Upgrades)."""
    conn = get_db_connection()
    if conn is None:
        return False
        
    task_id = str(task_data.get(TASK_COLUMNS['task_id']))
    
    update_query = f"""
    UPDATE {TASK_TABLE} 
    SET 
        "title" = %s,
        "description" = %s, 
        "{TASK_COLUMNS['skills_required']}" = %s, 
        "{TASK_COLUMNS['priority']}" = %s, 
        "{TASK_COLUMNS['deadline']}" = %s
    WHERE "{TASK_COLUMNS['task_id']}" = %s;
    """
    
    values = (
        task_data.get('title'),
        task_data.get('description'),
        task_data.get(TASK_COLUMNS['skills_required']),
        task_data.get(TASK_COLUMNS['priority']),
        task_data.get(TASK_COLUMNS['deadline']),
        task_id
    )

    try:
        # execute_query is used here for a DML operation (UPDATE)
        execute_query(conn, update_query, values)
        print(f"✅ Successfully updated details for Task ID {task_id} in the {TASK_TABLE} table.")
        return True
    except Exception as e:
        print(f"FATAL: Error updating task {task_id}: {e}")
        return False
    finally:
        conn.close()


def write_new_assignment(task_id: str, employee_id: str, rank: int, explanation: str) -> Optional[int]:
    """Logs the final AI assignment selection to the log table."""
    conn = get_db_connection()
    if conn is None:
        return None
    
    cursor = conn.cursor()
    try:
        # Fetch employee name for the log (assuming employee_id is valid)
        name_query = f"SELECT \"{USER_COLUMNS['name']}\" FROM {USER_TABLE} WHERE \"{USER_COLUMNS['employee_id']}\" = %s;"
        cursor.execute(name_query, (employee_id,))
        emp_name = cursor.fetchone()[0]

        # --- FINAL FIX: Log Insertion Query using consistent Mixed Case ---
        log_query = f"""
        INSERT INTO {LOG_TABLE} (
            "created_at", "task_id", "employee_id", "Emp_first_name", "AI_Rank", "AI_Notes"
        ) VALUES (NOW(), %s, %s, %s, %s, %s)
        RETURNING "Log_ID";
        """
        # -----------------------------------------------------------------

        cursor.execute(log_query, (task_id, employee_id, emp_name, rank, explanation))
        id = cursor.fetchone()[0]
        conn.commit()
        print(f"✅ Assignment logged successfully. Log ID: {id}")
        return id
    except Exception as e:
        print(f"FATAL: Error writing assignment log: {e}")
        conn.rollback()
        return None
    finally:
        cursor.close()
        conn.close()


def update_main_tables(task_id: str, employee_id: str, emp_name: str, new_current_tasks_str: str) -> bool:
    """Updates the tasks and user tables after an assignment."""
    conn = get_db_connection()
    if conn is None:
        return False
        
    cursor = conn.cursor()
    try:
        # 1. Update the original tasks table
        task_update_query = f"""
        UPDATE {TASK_TABLE}
        SET "{TASK_COLUMNS['assigned_to']}" = %s, 
            "Status" = 'Assigned'
        WHERE "{TASK_COLUMNS['task_id']}" = %s;
        """
        cursor.execute(task_update_query, (employee_id, task_id))

        # 2. Update the employee's current tasks
        user_update_query = f"""
        UPDATE {USER_TABLE}
        SET "{USER_COLUMNS['current_tasks']}" = %s
        WHERE "{USER_COLUMNS['employee_id']}" = %s;
        """
        cursor.execute(user_update_query, (new_current_tasks_str, employee_id))
        
        conn.commit()
        print("✅ Main tables (tasks and users) updated successfully.")
        return True
    except Exception as e:
        print(f"FATAL: Error updating main tables: {e}")
        conn.rollback()
        return False
    finally:
        cursor.close()
        conn.close()


def update_task_completion_status(task_id: str, employee_id: str, new_current_tasks_str: str) -> bool:
    """
    Updates the task status to 'Completed' and removes the task from the 
    assigned employee's current tasks string (Non-transactional multi-step update).
    """
    conn = get_db_connection()
    if conn is None:
        return False
        
    cursor = conn.cursor()
    try:
        # 1. Update the original tasks table (Set Status to Completed)
        task_update_query = f"""
        UPDATE {TASK_TABLE}
        SET "Status" = 'Completed'
        WHERE "{TASK_COLUMNS['task_id']}" = %s;
        """
        cursor.execute(task_update_query, (task_id,))

        # 2. Update the employee's current tasks (Remove task ID)
        user_update_query = f"""
        UPDATE {USER_TABLE}
        SET "{USER_COLUMNS['current_tasks']}" = %s
        WHERE "{USER_COLUMNS['employee_id']}" = %s;
        """
        cursor.execute(user_update_query, (new_current_tasks_str, employee_id))
        
        conn.commit()
        return True

    except Exception as e:
        print(f"FATAL: Error completing task {task_id}. Check if one update succeeded and one failed.")
        print(f"Error: {e}")
        conn.rollback()
        return False

    finally:
        cursor.close()
        conn.close()

def execute_select_query(query: str) -> Optional[pd.DataFrame]:
    """Executes a SELECT query and returns the results as a Pandas DataFrame."""
    conn = get_db_connection()
    if conn is None:
        print("Error: Could not establish database connection for query.")
        return None
    
    try:
        # Use pandas read_sql to execute the query and return a DataFrame
        results_df = pd.read_sql(query, conn)
        return results_df
    except psycopg2.Error as e:
        print(f"Error executing SQL query: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during query execution: {e}")
        return None
    finally:
        conn.close()

def get_employee_delay_rate(employee_id: str) -> float:
    """
    Calculates historical delay rate for an employee.
    Safe fallback if completion data is unavailable.
    """
    conn = get_db_connection()
    if conn is None:
        return 0.0

    try:
        cursor = conn.cursor()

        # --- Check if Completed_Date column exists ---
        cursor.execute("""
            SELECT 1
            FROM information_schema.columns
            WHERE table_name = %s
              AND column_name = 'Completed_Date';
        """, (TASK_TABLE.lower(),))

        if cursor.fetchone() is None:
            # Column does not exist → no history available
            return 0.0

        query = f"""
        SELECT
            COUNT(*) FILTER (
                WHERE "Status" = 'Completed'
                  AND "{TASK_COLUMNS['deadline']}" IS NOT NULL
                  AND "Completed_Date" > "{TASK_COLUMNS['deadline']}"
            ) AS delayed,
            COUNT(*) FILTER (
                WHERE "Status" = 'Completed'
                  AND "{TASK_COLUMNS['deadline']}" IS NOT NULL
            ) AS total
        FROM {TASK_TABLE}
        WHERE "{TASK_COLUMNS['assigned_to']}" = %s;
        """

        cursor.execute(query, (employee_id,))
        delayed, total = cursor.fetchone()

        if not total or total == 0:
            return 0.0

        return round(delayed / total, 3)

    except Exception as e:
        print(f"Delay rate calculation skipped for {employee_id}: {e}")
        return 0.0

    finally:
        conn.close()
































        