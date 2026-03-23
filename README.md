# AI Code Review Bot

A multi-agent AI code reviewer built with LangGraph. Automatically detects the programming language, runs 4 specialist reviewers in parallel, scores the code, and generates a structured review report — with a Streamlit frontend.

---

## What it does

- **Auto detects** the programming language
- Runs **4 reviewers in parallel** simultaneously:
  - 🐛 Bug reviewer — logic errors, edge cases, null handling
  - ✨ Quality reviewer — naming, structure, best practices
  - ⚡ Performance reviewer — loops, complexity, memory
  - 🔒 Hardcode reviewer — secrets, magic numbers, config values
- Scores the code **0–100** with a per-category breakdown
- Generates a **final structured report** with top 3 fixes
- Supports **paste code** or **upload a file**
- Saves **review history** in the sidebar

---

## Agent Architecture

```
Code input (paste / file)
        ↓
Language detector        ← auto detects Python, JS, Java, etc.
        ↓
┌──────────────────────────────────────────┐
│  Parallel reviewers (run simultaneously) │
│  Bug · Quality · Performance · Hardcode  │
└──────────────────────────────────────────┘
        ↓
Aggregator               ← sync point, merges all 4 results
        ↓
Code scorer              ← overall score + per-category breakdown
        ↓
Report generator         ← final structured review report
        ↓
Shown to user
```

---

## Project Structure

```
.
├── app.py            # Streamlit frontend + LangGraph backend
├── .env              # API keys (never commit this)
├── .env.example      # Template for environment variables
├── pyproject.toml    # Dependencies managed by uv
└── README.md
```

---

## Setup

### 1. Install uv
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Install dependencies
```bash
uv add langchain langgraph langchain-groq langchain-core python-dotenv streamlit pydantic
```

### 3. Set up environment variables

Create a `.env` file:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your free Groq API key at: https://console.groq.com

---

## Running the app

```bash
streamlit run app.py
```

---

## Supported File Types

| Extension | Language |
|---|---|
| `.py` | Python |
| `.js` | JavaScript |
| `.ts` | TypeScript |
| `.java` | Java |
| `.cpp` / `.c` | C / C++ |
| `.cs` | C# |
| `.go` | Go |
| `.rb` | Ruby |
| `.rs` | Rust |
| `.php` | PHP |

---

## Scoring Breakdown

| Category | Max Score | What it measures |
|---|---|---|
| 🐛 Bugs | 25 | Logic errors, edge cases, null handling |
| ✨ Quality | 25 | Naming, structure, readability, best practices |
| ⚡ Performance | 25 | Loop efficiency, complexity, memory usage |
| 🔒 Hardcoding | 25 | Secrets, magic numbers, config values |
| **Total** | **100** | |

| Score | Grade |
|---|---|
| 75–100 | 🟢 Good |
| 50–74 | 🟡 Fair |
| 0–49 | 🔴 Needs Work |

---

## Key Concepts Used

| Concept | Where used |
|---|---|
| `StateGraph` | Overall agent orchestration |
| `Send` | Parallel execution of 4 reviewers simultaneously |
| Structured output (Pydantic) | Language detection, review results, scoring |
| Aggregator node | Sync point after parallel reviewers converge |
| Session state | Persisting review history across Streamlit reruns |
| File upload | Reading and decoding uploaded code files |

---

## State Schema

```python
class State(TypedDict):
    code:               str       # submitted code
    language:           str       # auto detected language
    bug_review:         str       # bug reviewer output
    quality_review:     str       # quality reviewer output
    performance_review: str       # performance reviewer output
    hardcode_review:    str       # hardcode reviewer output
    bug_score:          int       # 0-25
    quality_score:      int       # 0-25
    performance_score:  int       # 0-25
    hardcode_score:     int       # 0-25
    score:              int       # total 0-100
    final_report:       str       # compiled final report
```

---

## Environment Variables

| Variable | Description | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | Groq inference API key | https://console.groq.com |

---
<img width="1919" height="871" alt="Screenshot 2026-03-23 104556" src="https://github.com/user-attachments/assets/f01f1929-b782-4f8a-a2ca-437bf31389ae" />
<img width="1919" height="873" alt="Screenshot 2026-03-23 104612" src="https://github.com/user-attachments/assets/243a2191-21d7-4aa1-86ac-eef3792d8dd1" />
<img width="1919" height="879" alt="Screenshot 2026-03-23 104634" src="https://github.com/user-attachments/assets/c4f65221-6a3f-46c1-8e8e-973bc4f1fc01" />
<img width="1917" height="863" alt="Screenshot 2026-03-23 104702" src="https://github.com/user-attachments/assets/a3cb42d8-0060-4efa-8614-6ce8719f9a09" />


## Notes

- All 4 reviewers run **simultaneously** using LangGraph's `Send` — much faster than sequential execution.
- Review history is stored **in memory only** — resets on app restart.
- The language detector runs first so each reviewer can apply language-specific rules.
- To swap the model, change the `ChatGroq` model name in `app.py`.
