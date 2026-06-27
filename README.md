# Job Search Agent — Autonomous Job Discovery & Tracking
**Author:** Azeezat Akinola | [LinkedIn](https://www.linkedin.com/in/azeezat-akinola-710b73113) | [Portfolio](https://Azeezah94.github.io)

A LangGraph multi-tool agent that searches the web for job listings, scores them against a candidate profile using an LLM, and tracks applications in a local database — built to solve my own job search problem.

## How it works
The agent autonomously decides which tools to call and in what order:
1. **search_jobs** — searches the web for listings matching a query
2. **score_job_match** — LLM scores each listing against the candidate profile (0-100)
3. **save_job** — persists promising matches to a SQLite database
4. **get_tracked_jobs** — retrieves saved jobs, filterable by match score
5. **update_application_status** — tracks application progress (applied, interview, rejected)

## Why this is "agentic," not just a script
The LLM decides which tools to call, in what sequence, and when it has enough information to stop — it isn't a fixed pipeline. Built with LangGraph's state graph for proper conditional tool-calling loops.

## Tech Stack
Python, LangGraph, LangChain, Claude (Anthropic), Tavily Search API, SQLite

## Setup
```bash
git clone https://github.com/Azeezah94/job-search-agent
cd job-search-agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"
export TAVILY_API_KEY="your-key-here"
python agent.py
```

## Example
```python
from agent import build_agent, init_db

init_db()
agent = build_agent()
result = agent.invoke({
    "messages": [("human", "Find remote ML engineer jobs and track the best matches")]
})
print(result["messages"][-1].content)
```
