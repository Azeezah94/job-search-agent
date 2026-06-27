"""
Job Search Agent — Autonomous Job Discovery & Tracking
Author: Azeezat Akinola

A LangGraph agent that searches for job listings, filters them against a
candidate profile, scores fit, and tracks applications in a local database —
built to solve my own job search problem.
"""

import json
import sqlite3
from datetime import datetime
from typing import TypedDict, Annotated
import operator

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_community.tools.tavily_search import TavilySearchResults


DB_PATH = "job_applications.db"


# ── Database Setup ────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, company TEXT, url TEXT,
            match_score INTEGER, status TEXT DEFAULT 'found',
            date_found TEXT, notes TEXT
        )
    """)
    conn.commit()
    conn.close()


# ── Tools ──────────────────────────────────────────────────────────────────────
@tool
def search_jobs(query: str) -> str:
    """Search the web for job listings matching a query."""
    search = TavilySearchResults(max_results=8)
    results = search.invoke(query)
    return json.dumps(results)


@tool
def score_job_match(job_description: str, candidate_profile: str) -> str:
    """Score how well a job description matches a candidate's profile (0-100)."""
    llm = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)
    prompt = f"""Score this job match from 0-100 based on skills and experience overlap.
Return ONLY a JSON object: {{"score": <int>, "reasoning": "<1 sentence>"}}

CANDIDATE PROFILE:
{candidate_profile}

JOB DESCRIPTION:
{job_description}"""
    response = llm.invoke(prompt)
    return response.content


@tool
def save_job(title: str, company: str, url: str, match_score: int, notes: str = "") -> str:
    """Save a job listing to the tracking database."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO jobs (title, company, url, match_score, date_found, notes) VALUES (?, ?, ?, ?, ?, ?)",
        (title, company, url, match_score, datetime.now().isoformat(), notes),
    )
    conn.commit()
    conn.close()
    return f"Saved: {title} at {company} (match: {match_score}%)"


@tool
def get_tracked_jobs(min_score: int = 0) -> str:
    """Retrieve tracked jobs above a minimum match score, sorted best first."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT title, company, match_score, status, url FROM jobs WHERE match_score >= ? ORDER BY match_score DESC",
        (min_score,),
    ).fetchall()
    conn.close()
    return json.dumps([
        {"title": r[0], "company": r[1], "match_score": r[2], "status": r[3], "url": r[4]}
        for r in rows
    ])


@tool
def update_application_status(job_title: str, company: str, new_status: str) -> str:
    """Update the application status for a tracked job (e.g. 'applied', 'interview', 'rejected')."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE jobs SET status = ? WHERE title = ? AND company = ?",
        (new_status, job_title, company),
    )
    conn.commit()
    conn.close()
    return f"Updated {job_title} at {company} -> {new_status}"


TOOLS = [search_jobs, score_job_match, save_job, get_tracked_jobs, update_application_status]


# ── Agent Graph ────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    candidate_profile: str


SYSTEM_PROMPT = """You are a job search agent helping a candidate find and track relevant roles.

Candidate profile:
{profile}

Your job: search for matching roles, score each one against the candidate's profile,
save promising matches (score 60+) to the tracking database, and report back a
clean summary of what you found. Be concise but thorough."""


def build_agent():
    llm = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0).bind_tools(TOOLS)
    tool_node = ToolNode(TOOLS)

    def call_model(state: AgentState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        return "tools" if last_message.tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    agent = build_agent()

    candidate_profile = """
    Data Scientist with M.S. Information Technology (4.0 GPA), 3 publications in
    multimodal AI/LLMs. Skills: Python, SQL, BigQuery, TensorFlow, PyTorch,
    HuggingFace, Power BI, AWS, Azure, Docker, LangChain. Looking for remote
    Data Scientist or ML Engineer roles, open to any industry.
    """

    task = "Search for remote Data Scientist jobs posted this week and score them against my profile."

    result = agent.invoke({
        "messages": [
            ("system", SYSTEM_PROMPT.format(profile=candidate_profile)),
            ("human", task),
        ],
        "candidate_profile": candidate_profile,
    })

    print(result["messages"][-1].content)
