# rag.py
import os
import faiss
import numpy as np
import json
import psycopg2
import re
import requests
from typing import List, Dict, Tuple, Optional, Any
from hashlib import md5
import time
import string

DB_HOST = "localhost"
DB_NAME = "Details"
DB_USER = "postgres"
DB_PASSWORD = "arvind"
DB_PORT = "5432"

FAISS_INDEX_PATH = "rag_index.faiss"
METADATA_PATH = "rag_metadata.json"
HASH_FILE_PATH = "index_state.hash"

OLLAMA_EMBEDDING_API_URL = "http://localhost:11434/api/embeddings"
OLLAMA_LLM_API_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL_NAME = "deepseek-v2:16b"

EMPLOYEE_COLUMNS = {
    "employee_id": "employee_id",
    "name": "first_name",
    "skillset": "skillset",
    "current_tasks": "current_tasks"
}

TASK_COLUMNS = {
    "task_id": "task_id",
    "name": "title",
    "status": "Status",
    "required_skills": "Required_Skills",
    "assigned_to": "ai_suggested_employees",
    "deadline": "due_date",
    "description": "description"
}

STRICT_TOOLS = {
    "excel", "word", "powerpoint", "jira", "photoshop", "figma",
    "trello", "slack", "outlook", "teams", "zoom", "canva", "ms excel"
}


class RAGAgent:
    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []
        self.task_lookup: Dict[str, Dict[str, Any]] = {}
        self.known_skills: set = set()
        # conversation memory
        self.last_list_results: List[Dict[str, Any]] = []
        self.last_query_type: Optional[str] = None
        self.last_entity_type: Optional[str] = None
        # load index (auto-heal/build if missing)
        self.load_index()

    # ---------------- DB ----------------
    def get_db_connection(self):
        try:
            return psycopg2.connect(
                host=DB_HOST,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
                port=DB_PORT
            )
        except Exception as e:
            print(f"DB Error: {e}")
            return None

    # ---------------- EMBEDDINGS ----------------
    def generate_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        """
        Call Ollama embedding endpoint (nomic-embed-text).
        Returns np.ndarray of shape (len(texts), dim) or None on failure.
        """
        try:
            embeddings = []
            for t in texts:
                resp = requests.post(
                    OLLAMA_EMBEDDING_API_URL,
                    json={"model": OLLAMA_EMBEDDING_MODEL, "prompt": t},
                    timeout=60
                )
                resp.raise_for_status()
                data = resp.json()
                emb = None
                # tolerant extraction (various Ollama / wrapper shapes)
                if isinstance(data, dict):
                    if "embedding" in data:
                        emb = data["embedding"]
                    elif "embeddings" in data:
                        emb = data["embeddings"]
                    elif isinstance(data.get("data"), list) and len(data["data"]) > 0 and isinstance(data["data"][0], dict):
                        emb = data["data"][0].get("embedding")
                if emb is None:
                    return None
                # normalize shape
                if isinstance(emb, list) and len(emb) > 0 and isinstance(emb[0], list):
                    emb_vec = emb[0]
                else:
                    emb_vec = emb
                embeddings.append(emb_vec)
            return np.array(embeddings, dtype=np.float32)
        except Exception:
            return None

    # ---------------- LOAD DB ----------------
    def load_all_tables_from_db(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """
        Loads employees and tasks from Postgres and builds known_skills whitelist.
        Returns (employees_dict, tasks_dict)
        employees keys are cleaned employee_id strings (alphanumeric lower)
        tasks keys are cleaned task_id strings (alphanumeric lower)
        """
        conn = self.get_db_connection()
        if not conn:
            return {}, {}

        employees, tasks = {}, {}
        self.known_skills = set()

        try:
            with conn.cursor() as cur:
                # Employees
                try:
                    cur.execute('SELECT * FROM employees;')
                    cols = [d[0] for d in cur.description]
                    for row in cur.fetchall():
                        d = {k.lower(): v for k, v in zip(cols, row)}
                        raw_id = d.get(EMPLOYEE_COLUMNS["employee_id"].lower())
                        eid = re.sub(r'[^a-zA-Z0-9]', '', str(raw_id)).lower()

                        raw_skills = d.get(EMPLOYEE_COLUMNS['skillset'].lower(), "") or ""
                        for s in raw_skills.split(','):
                            s_clean = s.strip().lower()
                            if s_clean:
                                self.known_skills.add(s_clean)

                        employees[eid] = d
                except Exception:
                    # table might not exist or empty
                    pass

                # Tasks
                try:
                    cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'tasks';")
                    task_cols_db = [r[0] for r in cur.fetchall()]
                    has_desc = any(c.lower() == "description" for c in task_cols_db)

                    cur.execute('SELECT * FROM tasks;')
                    cols = [d[0] for d in cur.description]
                    for row in cur.fetchall():
                        d = {k.lower(): v for k, v in zip(cols, row)}
                        raw_tid = d.get(TASK_COLUMNS["task_id"].lower())
                        tid = re.sub(r'[^a-zA-Z0-9]', '', str(raw_tid)).lower()
                        if not has_desc:
                            d['description'] = d.get('description', "") or ""
                        tasks[tid] = d
                except Exception:
                    pass

        finally:
            try:
                conn.close()
            except Exception:
                pass

        return employees, tasks

    def build_task_chunks(self, employees: Dict[str, Dict[str, Any]], tasks: Dict[str, Dict[str, Any]]) -> List[str]:
        """
        Builds RAG chunks for tasks with embedded employee information.
        This prevents hallucination because employee facts travel with task context.
        """
        documents: List[str] = []

        for tid, task in tasks.items():

            assigned_emp = task.get(TASK_COLUMNS["assigned_to"].lower())

            emp_summary = "employee_id=None | name=None | current_tasks=None | skillset=None"

            if assigned_emp:
                eid = re.sub(r'[^a-zA-Z0-9]', '', str(assigned_emp)).lower()

                emp = employees.get(eid)

                if emp:
                    emp_summary = (
                        f"employee_id={emp.get(EMPLOYEE_COLUMNS['employee_id'].lower())} | "
                        f"name={emp.get(EMPLOYEE_COLUMNS['name'].lower())} | "
                        f"current_tasks={emp.get(EMPLOYEE_COLUMNS['current_tasks'].lower())} | "
                        f"skillset={emp.get(EMPLOYEE_COLUMNS['skillset'].lower())}"
                    )

            chunk_text = f"""
CHUNK_ID: TASK:{task.get(TASK_COLUMNS["task_id"].lower())}

Task: {task.get(TASK_COLUMNS["name"].lower())}

Task fields:
task_id={task.get(TASK_COLUMNS["task_id"].lower())} |
status={task.get(TASK_COLUMNS["status"].lower())} |
due_date={task.get(TASK_COLUMNS["deadline"].lower())} |
required_skills={task.get(TASK_COLUMNS["required_skills"].lower())} |
description={task.get("description")}

Assigned employee:
{emp_summary}

Source:
db_table=tasks
"""
            documents.append(chunk_text.strip())

        return documents

    # ---------------- INDEX BUILD ----------------
    def create_indexable_chunks(self, employees: Dict[str, Dict[str, Any]], tasks: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Create metadata chunks from employees and tasks for indexing.
        """
        chunks: List[Dict[str, Any]] = []
        self.task_lookup = tasks

        # Employees
        for clean_eid, row in employees.items():
            name = row.get(EMPLOYEE_COLUMNS['name'].lower(), "Unknown")
            eid_orig = row.get(EMPLOYEE_COLUMNS['employee_id'].lower(), "N/A")
            skills = str(row.get(EMPLOYEE_COLUMNS['skillset'].lower(), "") or "")
            raw_tasks = str(row.get(EMPLOYEE_COLUMNS['current_tasks'].lower(), "") or "")

            assigned_task_ids: List[str] = []
            if raw_tasks and raw_tasks.lower() != 'none':
                for t in raw_tasks.split(','):
                    tclean = re.sub(r'[^a-zA-Z0-9]', '', t).lower()
                    if tclean:
                        assigned_task_ids.append(tclean)

            chunks.append({
                "text": f"{name} {eid_orig} {skills}",
                "source_id": clean_eid,
                "type": "employee",
                "data": {
                    "name": name,
                    "id": eid_orig,
                    "skills": skills,
                    "task_ids": assigned_task_ids
                }
            })

        # Tasks
        for clean_tid, row in tasks.items():
            name = row.get(TASK_COLUMNS['name'].lower(), "Unknown")
            tid_orig = row.get(TASK_COLUMNS['task_id'].lower(), "N/A")
            deadline = row.get(TASK_COLUMNS['deadline'].lower(), None)
            desc = row.get("description", "") or ""
            assigned = row.get(TASK_COLUMNS['assigned_to'].lower(), "") or ""

            chunks.append({
                "text": f"{name} {tid_orig} {desc}",
                "source_id": clean_tid,
                "type": "task",
                "data": {
                    "name": name,
                    "id": tid_orig,
                    "deadline": deadline,
                    "description": desc,
                    "assigned_to": assigned
                }
            })

        return chunks

    def get_db_hash(self) -> str:
        conn = self.get_db_connection()
        if not conn:
            return ""
        try:
            cur = conn.cursor()
            cur.execute('SELECT * FROM employees ORDER BY "employee_id"')
            d1 = str(cur.fetchall())
            cur.execute('SELECT * FROM tasks ORDER BY "task_id"')
            d2 = str(cur.fetchall())
            return md5((d1 + d2).encode()).hexdigest()
        except Exception:
            return ""
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def load_db_and_build_index(self):
        # load DB tables
        employees, tasks = self.load_all_tables_from_db()

        # produce indexable metadata (employee + task records)
        self.metadata = self.create_indexable_chunks(employees, tasks)

        # produce enhanced task chunk texts (task + embedded employee info)
        task_chunks = self.build_task_chunks(employees, tasks)

        # replace task text only in metadata while preserving employee records
        task_index = 0
        for m in self.metadata:
            if m["type"] == "task":
                if task_index < len(task_chunks):
                    m["text"] = task_chunks[task_index]
                task_index += 1

        # now build texts list and embeddings
        texts = [m["text"] for m in self.metadata]
        embeddings = self.generate_embeddings(texts)

        if embeddings is not None:
            d = embeddings.shape[1]
            try:
                self.index = faiss.IndexFlatL2(d)
                self.index.add(embeddings)
                faiss.write_index(self.index, FAISS_INDEX_PATH)
                with open(METADATA_PATH, 'w', encoding='utf-8') as f:
                    json.dump(self.metadata, f, indent=4)
                with open(HASH_FILE_PATH, "w", encoding='utf-8') as f:
                    f.write(self.get_db_hash())
                print(f"✅ Index built with {len(self.metadata)} records.")
            except Exception as e:
                print(f"Index build error: {e}")

    # ---------------- SEARCH ----------------
    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if not query:
            return []

        norm_q = str(query).strip().lower()
        norm_q = norm_q.translate(str.maketrans('', '', string.punctuation))

        # Basic intent flags
        # smart list detection: require listing word + known skill or explicit employee mention + skill
        listing_words = ["list", "find", "show", "who", "with"]
        is_list_intent = False
        if any(w in norm_q for w in listing_words) and any(skill in norm_q for skill in self.known_skills):
            is_list_intent = True
        if ("employee" in norm_q or "employees" in norm_q) and any(skill in norm_q for skill in self.known_skills):
            is_list_intent = True

        is_task_query = "task" in norm_q
        # consider employee query when single token (possible name) and not clearly list intent
        is_employee_query = any(w in norm_q for w in ["employee", "person"]) or (not is_list_intent and len(norm_q.split()) == 1)
        is_skill_query = any(skill in norm_q for skill in self.known_skills)

        # 0: direct numeric ID match for employees
        if norm_q.isdigit():
            for m in self.metadata:
                if str(m.get("data", {}).get("id", "")).lower() == norm_q:
                    return [m]

        # 1: direct task id match
        if is_task_query:
            match = re.search(r'\d+', norm_q)
            if match:
                tid = match.group()
                for m in self.metadata:
                    if m.get("type") == "task" and str(m.get("data", {}).get("id", "")).lower() == tid:
                        return [m]

        matched_chunks: List[Dict[str, Any]] = []
        tokens = re.split(r'\W+', norm_q)

        # Fast hybrid: if user explicitly asked to list employees with a skill
        if is_list_intent and is_skill_query:
            # compute valid skills present in query
            valid_skills = [skill for skill in self.known_skills if skill in norm_q]
            logic_mode = "OR" if " or " in norm_q else "AND"
            results = []
            for m in self.metadata:
                if m.get("type") != "employee":
                    continue
                emp_skills = str(m.get("data", {}).get("skills", "")).lower()
                # collect hits for each requested skill
                hits = []
                for skill in valid_skills:
                    hits.append(bool(re.search(r'\b' + re.escape(skill) + r'\b', emp_skills)))
                if logic_mode == "AND" and valid_skills and all(hits):
                    results.append(m)
                elif logic_mode == "OR" and any(hits):
                    results.append(m)
            if results:
                # save full objects for memory follow-ups
                try:
                    self.last_list_results = results
                    self.last_query_type = "employee_list"
                    self.last_entity_type = "employee"
                except Exception:
                    self.last_list_results = []
                    self.last_query_type = None
                    self.last_entity_type = None
                return results

        # Word-boundary strict skill filter (list intent) - fallback if previous didn't handle
        if is_list_intent:
            valid_skills_in_query = [t for t in tokens if t and t in self.known_skills]
            if valid_skills_in_query:
                skill_matches = []
                logic_mode = "OR" if " or " in norm_q else "AND"
                for m in self.metadata:
                    if m.get("type") != "employee":
                        continue
                    emp_skills_str = str(m.get("data", {}).get("skills", "")).lower()
                    hits = []
                    for req_skill in valid_skills_in_query:
                        hits.append(bool(re.search(r'\b' + re.escape(req_skill) + r'\b', emp_skills_str)))
                    if (logic_mode == "AND" and all(hits)) or (logic_mode == "OR" and any(hits)):
                        skill_matches.append(m)
                if skill_matches:
                    try:
                        self.last_list_results = skill_matches
                        self.last_query_type = "employee_list"
                        self.last_entity_type = "employee"
                    except Exception:
                        self.last_list_results = []
                        self.last_query_type = None
                        self.last_entity_type = None
                    return skill_matches

        # 2: exact first_name/id match across metadata (non-list scenarios)
        for m in self.metadata:
            d = m.get("data", {})
            name = str(d.get("name", "")).lower()
            idstr = str(d.get("id", "")).lower()
            if (name and name in norm_q) or (idstr and idstr in norm_q):
                if m not in matched_chunks:
                    matched_chunks.append(m)

        # 3: skill filter appended to matched_chunks for non-list queries
        valid_skills_in_query = [t for t in tokens if t and t in self.known_skills]
        if valid_skills_in_query:
            for m in self.metadata:
                if m.get("type") != "employee":
                    continue
                emp_skills_str = str(m.get("data", {}).get("skills", "")).lower()
                hits = [bool(re.search(r'\b' + re.escape(req_skill) + r'\b', emp_skills_str)) for req_skill in valid_skills_in_query]
                if any(hits) and m not in matched_chunks:
                    matched_chunks.append(m)

        # 4: vector fallback only when necessary
        is_garbage = not any(re.findall(r'[a-z0-9]+', norm_q))
        if not matched_chunks and self.index and not is_garbage and len(norm_q) >= 3:
            emb = self.generate_embeddings([norm_q])
            if emb is not None:
                ntotal = getattr(self.index, "ntotal", 0) or 8
                D, I = self.index.search(emb.reshape(1, -1), min(8, ntotal))
                matched_chunks = [self.metadata[i] for i in I[0] if i != -1]

        return matched_chunks[:k]

    # ---------------- Normalization & Formatting ----------------
    def normalize_query(self, query: str) -> str:
        q = (query or "").strip().lower()
        q = q.translate(str.maketrans('', '', string.punctuation))
        # possessive cleanup only (do not convert 'skillset' -> 'skill')
        if "'s" in q:
            q = q.replace("'s", "")
        # normalize plural 'skills' -> 'skill' but keep 'skillset' untouched
        q = re.sub(r'\bskills\b', 'skill', q)
        q = q.replace("artificial intelligence", "ai")
        return q

    def _format_skill_list(self, raw_skills: str) -> str:
        if not raw_skills:
            return ""
        pieces = [s.strip() for s in raw_skills.split(",") if s.strip()]
        def pretty(tok: str) -> str:
            low = tok.lower()
            acronyms = {"ai", "sql", "aws", "pcb", "c", "c++", "c#", "js", "html", "css", "ml", "gpu"}
            if low in acronyms:
                return tok.upper()
            if tok.isupper():
                return tok
            return tok.capitalize()
        return ", ".join(pretty(p) for p in pieces)

    # ---------------- ANSWER GENERATION ----------------
    def generate_answer(self, query: str, context: List[Dict[str, Any]], llm_model: str) -> str:
        """
        Generate a grounded answer from context.
        The flow is intentionally ordered:
         1) LIST intent -> names-or-detailed list (uses raw_q for intent)
         2) TASK intent -> task view
         3) EMPLOYEE detail -> single employee profile (only if explicit & not list)
         4) fallback LLM
        """
        if not context:
            return "No matching records found."

        raw_q = (query or "").strip().lower()  # use raw query for intent detection
        norm_q = self.normalize_query(query)  # normalized for safe matching of names/ids
        tokens = norm_q.split()

        # intent flags using raw_q (safer against earlier transformations)
        listing_words = ["list", "find", "show", "who", "with"]
        is_list_intent = False
        if any(w in raw_q for w in listing_words) and any(skill in raw_q for skill in self.known_skills):
            is_list_intent = True
        if ("employee" in raw_q or "employees" in raw_q) and any(skill in raw_q for skill in self.known_skills):
            is_list_intent = True

        wants_skills = any(p in raw_q for p in ["mention", "show skills", "show skill", "show details", "details", "skill details", "full skill", "full skill set"])
        wants_tasks = any(p in raw_q for p in ["current task", "current tasks", "assigned", "tasks", "task details", "show current tasks"])
        followup_short = any(p in raw_q for p in ["also mention", "also show", "also list", "also give", "also include", "also display"])

        # ---------------- Conversational Memory (follow-ups) ----------------
        if any(p in raw_q for p in ["their", "them", "those", "these"]) or followup_short:
            if getattr(self, "last_query_type", None) == "employee_list":
                memory = getattr(self, "last_list_results", [])
                if not memory:
                    return "No previous list context available."
                responses = []
                for emp in memory:
                    d = emp.get("data", {})
                    name = d.get("name")
                    emp_id = d.get("id")
                    lines = [f"{name} ({emp_id})"]
                    if wants_skills:
                        skills = d.get("skills", "")
                        if skills:
                            lines.append("Skills:")
                            for s in skills.split(","):
                                s = s.strip()
                                if s:
                                    lines.append(f"- {s}")
                    if wants_tasks or "deadline" in raw_q:
                        task_ids = d.get("task_ids") or []
                        if task_ids:
                            tid = task_ids[0]
                            task = self.task_lookup.get(re.sub(r'[^a-zA-Z0-9]', '', str(tid)).lower(), {}) or {}
                            tname = task.get(TASK_COLUMNS['name'].lower(), "") or ""
                            t_dl = task.get(TASK_COLUMNS['deadline'].lower(), None)
                            t_dl_str = "Not specified" if (not t_dl or str(t_dl).strip().lower() == "nan") else str(t_dl)
                            lines.append("")
                            lines.append("📌 Current Task")
                            lines.append(f"{str(tid).upper()} — {tname}")
                            lines.append("⏰ Deadline")
                            lines.append(t_dl_str)
                    responses.append("\n".join(lines))
                return "\n\n".join(responses)

        # ---------------- TEMPLATE 3: LIST (run first) ----------------
        if is_list_intent:
            # build employees ctx from provided context metadata
            employees_ctx = [c for c in context if c.get("type") == "employee"]
            # apply tool filter if present
            for tool in STRICT_TOOLS:
                if tool in raw_q:
                    employees_ctx = [c for c in employees_ctx if tool in (c["data"].get("skills") or "").lower()]
            employees_ctx = sorted(employees_ctx, key=lambda c: (c["data"].get("name") or "").lower())
            TOTAL_MATCHES = len(employees_ctx)
            MAX_RETURN = 500
            if TOTAL_MATCHES == 0:
                return "No relevant employees found matching your criteria."
            # reset and save memory (store full objects)
            self.last_list_results = []
            try:
                self.last_list_results = employees_ctx
                self.last_query_type = "employee_list"
                self.last_entity_type = "employee"
            except Exception:
                self.last_list_results = []
                self.last_query_type = None
                self.last_entity_type = None
            # compact names-only mode unless details explicitly requested
            explicit_detail_request = wants_skills or wants_tasks
            if not explicit_detail_request:
                header = f"Found {TOTAL_MATCHES} matching employees. Showing first {min(TOTAL_MATCHES, MAX_RETURN)}:\n"
                lines = [f"{c['data'].get('name')} ({c['data'].get('id')})" for c in employees_ctx[:MAX_RETURN]]
                return header + "\n".join(lines)
            # detailed mode
            lines = []
            for c in employees_ctx[:MAX_RETURN]:
                d = c["data"]
                name = d.get("name")
                eid = d.get("id")
                skills = d.get("skills") or ""
                skill_lines = [f"• {s.strip().capitalize()}" for s in str(skills).split(",") if s.strip()]
                lines.append(f"👤 {name} ({eid})")
                lines.append("🧠 Skills")
                lines.extend(skill_lines or ["• Not specified"])
                if wants_tasks:
                    raw_task_ids = d.get("task_ids") or ""
                    tids = []
                    if isinstance(raw_task_ids, str):
                        tids = [t.strip() for t in raw_task_ids.split(",") if t.strip()]
                    elif isinstance(raw_task_ids, (list, tuple)):
                        tids = [str(t).strip() for t in raw_task_ids if t]
                    if tids:
                        tid = tids[0]
                        task = self.task_lookup.get(re.sub(r'[^a-zA-Z0-9]', '', str(tid)).lower(), {}) or {}
                        t_name = task.get(TASK_COLUMNS['name'].lower(), "") or ""
                        t_dl = task.get(TASK_COLUMNS['deadline'].lower(), None)
                        t_dl_str = "Not specified" if (not t_dl or str(t_dl).strip().lower() == "nan") else str(t_dl)
                        lines.append("")
                        lines.append("📌 Current Task")
                        lines.append(f"{str(tid).upper()} — {t_name}")
                        lines.append("")
                        lines.append("⏰ Deadline")
                        lines.append(t_dl_str)
                lines.append("")  # spacer
            return "\n".join(lines).strip()

        # ---------------- TEMPLATE 2: TASK DETAIL ----------------
        if any(w in norm_q for w in ["task", "case"]) or re.search(r'\bt\d+\b', norm_q):
            tasks_ctx = [c for c in context if c.get("type") == "task"]
            if tasks_ctx:
                responses = []
                for t in tasks_ctx:
                    d = t["data"]
                    tid = str(d.get("id", "")).strip()
                    tname = str(d.get("name", "")).strip()
                    desc = str(d.get("description", "")).strip()
                    assigned = str(d.get("assigned_to", "")).strip()
                    deadline = d.get("deadline", None)
                    deadline_str = str(deadline) if deadline is not None else "None"
                    asked_by_id = tid and tid.lower() in norm_q
                    asked_by_name = tname and tname.lower() in norm_q
                    left = f"{tid.upper()} ({tname})" if asked_by_id and not asked_by_name else f"{tname} ({tid.upper()})"
                    desc_part = f" — [{desc}]" if desc else ""
                    assigned_part = f" currently assigned to {assigned}" if assigned else " currently unassigned"
                    resp = f"{left}{desc_part} —{assigned_part} which has a deadline of {deadline_str}"
                    responses.append(resp)
                return "\n\n".join(responses)

        # ---------------- TEMPLATE 1: EMPLOYEE DETAIL (only explicit requests) ----------------
        context_names = {str(c.get("data", {}).get("name", "")).lower(): c for c in context if c.get("type") == "employee"}
        context_ids = {str(c.get("data", {}).get("id", "")).lower(): c for c in context if c.get("type") == "employee"}

        single_token = len(tokens) == 1
        token0 = tokens[0] if tokens else ""

        explicit_person_request = ("tell me about" in raw_q) or ("who is " in raw_q) or ("who's " in raw_q)
        explicit_id_request = bool(re.match(r'^\d+$', token0))
        single_token_matches_name = single_token and (token0 in context_names or token0 in context_ids)

        if explicit_person_request or explicit_id_request or single_token_matches_name:
            # build a target list of matching employees (exact)
            target_emps = []
            for c in context:
                if c.get("type") != "employee":
                    continue
                name = str(c["data"].get("name", "")).lower()
                empid = str(c["data"].get("id", "")).lower()
                if (name and name in norm_q) or (empid and empid in norm_q) or (single_token and (token0 == name or token0 == empid)):
                    target_emps.append(c)
            # fallback: if none matched explicitly, and there are employee chunks in context, show first few
            if not target_emps:
                for c in context:
                    if c.get("type") == "employee":
                        target_emps.append(c)

            # dedupe & format
            if target_emps:
                responses = []
                seen_ids = set()
                for emp in target_emps:
                    d = emp["data"]
                    employee_id = str(d.get("id", "")).strip()
                    if employee_id:
                        if employee_id.lower() in seen_ids:
                            continue
                        seen_ids.add(employee_id.lower())
                    else:
                        name_try = str(d.get("name", "")).strip().lower()
                        if name_try in seen_ids:
                            continue
                        seen_ids.add(name_try)

                    name = str(d.get("name", "")).strip()
                    skills_raw = d.get("skills", "") or ""
                    skills_list = [s.strip() for s in skills_raw.split(",") if s.strip()]

                    lines = []
                    lines.append(f"👤 {name} ({employee_id})")
                    lines.append("")
                    lines.append("🧠 Skills")
                    if skills_list:
                        for s in skills_list:
                            lines.append(f"• {s.capitalize()}")
                    else:
                        lines.append("• Not specified")

                    raw_task_ids = d.get("task_ids") or ""
                    task_ids = []
                    if isinstance(raw_task_ids, str):
                        task_ids = [t.strip() for t in raw_task_ids.split(",") if t.strip()]
                    elif isinstance(raw_task_ids, (list, tuple)):
                        task_ids = [str(t).strip() for t in raw_task_ids if t]

                    if task_ids:
                        tid = task_ids[0]
                        task = self.task_lookup.get(re.sub(r'[^a-zA-Z0-9]', '', str(tid)).lower(), {}) or {}
                        t_name = task.get(TASK_COLUMNS['name'].lower(), "") or ""
                        t_dl = task.get(TASK_COLUMNS['deadline'].lower(), None)
                        t_dl_str = "Not specified" if (not t_dl or str(t_dl).strip().lower() == "nan") else str(t_dl)
                        lines.append("")
                        lines.append("📌 Current Task")
                        lines.append(f"{str(tid).upper()} — {t_name}")
                        lines.append("")
                        lines.append("⏰ Deadline")
                        lines.append(t_dl_str)

                    responses.append("\n".join(lines))
                return "\n\n".join(responses)

        # ---------------- FALLBACK: LLM grounded on context ----------------
        ctx_txt = "\n".join([c.get('text', '') for c in context])
        prompt = (f"SYSTEM: Answer based only on context below.\n\nCONTEXT:\n{ctx_txt}\n\nQUESTION: {query}\n\nAnswer concisely.")
        try:
            res = requests.post(OLLAMA_LLM_API_URL, json={"model": llm_model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}})
            return res.json().get("response", "") or "No answer generated."
        except Exception:
            return "Failed to call LLM for fallback."

    # ---------------- LOAD INDEX ----------------
    def load_index(self):
        valid_schema = False
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
            try:
                with open(METADATA_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list) and data and isinstance(data[0], dict):
                        valid_schema = True
                        self.metadata = data
                        try:
                            self.index = faiss.read_index(FAISS_INDEX_PATH)
                        except Exception:
                            self.index = None
                        # repopulate task_lookup and known_skills
                        _, tasks = self.load_all_tables_from_db()
                        self.task_lookup = tasks
                        self.known_skills = set()
                        for m in self.metadata:
                            if m.get("type") == "employee":
                                raw = m.get("data", {}).get("skills", "")
                                for s in str(raw).split(','):
                                    if s.strip():
                                        self.known_skills.add(s.strip().lower())
            except Exception:
                pass

        if not valid_schema:
            print("Index outdated or missing. Auto-Healing...")
            self.load_db_and_build_index()

    def needs_rebuild(self) -> bool:
        if not os.path.exists(HASH_FILE_PATH):
            return True
        try:
            existing = open(HASH_FILE_PATH, "r", encoding='utf-8').read().strip()
            return self.get_db_hash() != existing
        except Exception:
            return True


if __name__ == "__main__":
    agent = RAGAgent()
    if agent.needs_rebuild():
        print("🔄 Changes detected. Rebuilding index...")
        agent.load_db_and_build_index()
    else:
        print("✅ Ready.")

    while True:
        try:
            q = input("\nAsk a question > ")
            if not q or q.lower().strip() in ['exit', 'quit']:
                break
            ctx = agent.search(q, k=110)
            print(f"\nAI Answer: {agent.generate_answer(q, ctx, LLM_MODEL_NAME)}\n")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            break