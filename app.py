from dotenv import load_dotenv
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.constants import Send
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
import operator

load_dotenv()

llm = init_chat_model("llama-3.3-70b-versatile", model_provider="groq")

class State(TypedDict):
    code:               str           # raw submitted code
    language:           str | None    # auto detected language
    bug_review:         str | None    # output from bug reviewer
    quality_review:     str | None    # output from quality reviewer
    performance_review: str | None    # output from performance reviewer
    hardcode_review:    str | None    # output from hardcode reviewer
    bug_score:          int | None    # ← must exist
    quality_score:      int | None    # ← must exist
    performance_score:  int | None    # ← must exist
    hardcode_score:     int | None
    score:              int | None    # overall quality score 0-100
    final_report:       str | None    # compiled final report

#structured schema outputs
class LanguageResult(BaseModel):
    language: str = Field(description="The programming language of the code e.g. Python, JavaScript, Java, C++")

class BugReviewResult(BaseModel):
    issues: list[str] = Field(description="List of bugs, logic errors, edge cases found. Empty list if none.")
    severity: str = Field(description="Overall severity: critical / moderate / minor / none")

class QualityReviewResult(BaseModel):
    issues: list[str] = Field(description="List of code quality issues: naming, structure, readability, best practices.")
    severity: str = Field(description="Overall severity: critical / moderate / minor / none")

class PerformanceReviewResult(BaseModel):
    issues: list[str] = Field(description="List of performance issues: inefficient loops, memory waste, complexity.")
    severity: str = Field(description="Overall severity: critical / moderate / minor / none")

class HardcodeReviewResult(BaseModel):
    issues: list[str] = Field(description="List of hardcoded values: magic numbers, secrets, config values, URLs.")
    severity: str = Field(description="Overall severity: critical / moderate / minor / none")

class ScoreResult(BaseModel):
    score: int = Field(description="Overall code quality score from 0 to 100")
    bug_score:         int = Field(description="Bug score 0-25")
    quality_score:     int = Field(description="Quality score 0-25")
    performance_score: int = Field(description="Performance score 0-25")
    hardcode_score:    int = Field(description="Hardcode score 0-25")

#language detector
def detect_language(state: State):
    detector_llm = llm.with_structured_output(LanguageResult)
    result = detector_llm.invoke([
        {"role": "system", "content": "Detect the programming language of the following code. Return just the language name."},
        {"role": "user",   "content": state["code"]}
    ])
    return {"language": result.language}

# Concept — Parallel execution with Send:
# Instead of chaining nodes one after another, Send lets you dispatch multiple nodes simultaneously. 
# All 4 reviewers get the same state and run at the same time. 
# This is like Promise.all() in JavaScript — much faster than sequential execution.

def bug_reviewer(state: State):
    reviewer_llm = llm.with_structured_output(BugReviewResult)
    result = reviewer_llm.invoke([
        {"role": "system", "content": f"""You are an expert {state['language']} bug reviewer.
            Carefully analyze the code for:
            - Logic errors and incorrect conditions
            - Off-by-one errors
            - Null/None/undefined handling
            - Missing edge cases
            - Incorrect assumptions
            - Unhandled exceptions
            Be specific — mention line numbers or variable names where possible."""},
        {"role": "user", "content": state["code"]}
    ])
    issues_text = "\n".join(f"- {i}" for i in result.issues) if result.issues else "No issues found."
    return {"bug_review": f"**Severity: {result.severity}**\n{issues_text}"}


def quality_reviewer(state: State):
    reviewer_llm = llm.with_structured_output(QualityReviewResult)
    result = reviewer_llm.invoke([
        {"role": "system", "content": f"""You are an expert {state['language']} code quality reviewer.
            Analyze the code for:
            - Poor variable/function/class naming
            - Code duplication (DRY violations)
            - Missing or poor documentation/comments
            - Function length and single responsibility
            - Code readability and clarity
            - Language-specific best practices for {state['language']}
            Be specific and constructive."""},
        {"role": "user", "content": state["code"]}
    ])
    issues_text = "\n".join(f"- {i}" for i in result.issues) if result.issues else "No issues found."
    return {"quality_review": f"**Severity: {result.severity}**\n{issues_text}"}


def performance_reviewer(state: State):
    reviewer_llm = llm.with_structured_output(PerformanceReviewResult)
    result = reviewer_llm.invoke([
        {"role": "system", "content": f"""You are an expert {state['language']} performance reviewer.
            Analyze the code for:
            - Inefficient loops or nested loops that could be simplified
            - Unnecessary memory allocation
            - Repeated expensive operations that could be cached
            - Poor time/space complexity choices
            - Unnecessary database or API calls in loops
            - Missing lazy evaluation opportunities
            Be specific with suggestions."""},
        {"role": "user", "content": state["code"]}
    ])
    issues_text = "\n".join(f"- {i}" for i in result.issues) if result.issues else "No issues found."
    return {"performance_review": f"**Severity: {result.severity}**\n{issues_text}"}


def hardcode_reviewer(state: State):
    reviewer_llm = llm.with_structured_output(HardcodeReviewResult)
    result = reviewer_llm.invoke([
        {"role": "system", "content": f"""You are an expert {state['language']} code reviewer focused on hardcoding issues.
            Analyze the code for:
            - Hardcoded API keys, passwords, tokens, secrets
            - Magic numbers (unexplained numeric literals)
            - Hardcoded file paths or URLs
            - Hardcoded environment-specific config values
            - Hardcoded usernames or emails
            - Values that should be in config files or environment variables
            Flag every instance specifically."""},
        {"role": "user", "content": state["code"]}
    ])
    issues_text = "\n".join(f"- {i}" for i in result.issues) if result.issues else "No issues found."
    return {"hardcode_review": f"**Severity: {result.severity}**\n{issues_text}"}

# Prallel router - This function fans out to all 4 reviewers simultaneously
def run_parallel_reviews(state: State):
    return [
        Send("bug_reviewer",         state),
        Send("quality_reviewer",     state),
        Send("performance_reviewer", state),
        Send("hardcode_reviewer",    state),
    ]

def aggregator(state: State):
    # Just a pass-through — all 4 reviews are already in state
    # This node exists to be a synchronisation point after parallel execution
    return {}


def score_code(state: State):
    result = llm.with_structured_output(ScoreResult).invoke([
        {"role": "system", "content": """Score the code out of 100 based on the reviews.
            You MUST return all five fields:
            - score: total out of 100 (sum of all four below)
            - bug_score: 0-25 (25 = no bugs)
            - quality_score: 0-25 (25 = excellent quality)
            - performance_score: 0-25 (25 = fully optimized)
            - hardcode_score: 0-25 (25 = no hardcoding issues)"""},
        {"role": "user", "content": f"""
            Language: {state['language']}
            Bug Review:         {state['bug_review']}
            Quality Review:     {state['quality_review']}
            Performance Review: {state['performance_review']}
            Hardcode Review:    {state['hardcode_review']}
        """}
    ])
    return {
        "score":             result.score,
        "bug_score":         result.bug_score,
        "quality_score":     result.quality_score,
        "performance_score": result.performance_score,
        "hardcode_score":    result.hardcode_score,
    }

def generate_report(state: State):
    report = llm.invoke([
        {"role": "system", "content": """You are a senior code reviewer writing a final review report.
            Summarize all findings into a clear, structured, actionable report.
            Be constructive and specific. Group issues by category.
            End with a prioritized list of the top 3 things to fix first."""},
        {"role": "user", "content": f"""
            Language: {state['language']}
            Overall Score: {state['score']}/100

            Bug Review:
            {state['bug_review']}

            Quality Review:
            {state['quality_review']}

            Performance Review:
            {state['performance_review']}

            Hardcode Review:
            {state['hardcode_review']}
        """}
    ])
    return {"final_report": report.content}

graph_builder = StateGraph(State)

# Register nodes
graph_builder.add_node("detect_language",      detect_language)
graph_builder.add_node("bug_reviewer",         bug_reviewer)
graph_builder.add_node("quality_reviewer",     quality_reviewer)
graph_builder.add_node("performance_reviewer", performance_reviewer)
graph_builder.add_node("hardcode_reviewer",    hardcode_reviewer)
graph_builder.add_node("aggregator",           aggregator)
graph_builder.add_node("score_code",           score_code)
graph_builder.add_node("generate_report",      generate_report)

# Edges
graph_builder.add_edge(START, "detect_language")

# Fan out to all 4 reviewers in parallel after language detection
graph_builder.add_conditional_edges(
    "detect_language",
    run_parallel_reviews,
    ["bug_reviewer", "quality_reviewer", "performance_reviewer", "hardcode_reviewer"]
)

# All 4 reviewers converge at aggregator
graph_builder.add_edge("bug_reviewer",         "aggregator")
graph_builder.add_edge("quality_reviewer",     "aggregator")
graph_builder.add_edge("performance_reviewer", "aggregator")
graph_builder.add_edge("hardcode_reviewer",    "aggregator")

# Rest of pipeline
graph_builder.add_edge("aggregator",     "score_code")
graph_builder.add_edge("score_code",     "generate_report")
graph_builder.add_edge("generate_report", END)

graph = graph_builder.compile()

import streamlit as st

st.set_page_config(page_title="Code Review Bot", page_icon="🔍", layout="wide")
st.title("🔍 AI Code Review Bot")
st.caption("Paste your code or upload a file — get a full review instantly.")

# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 Review History")

    if "history" not in st.session_state:
        st.session_state.history = []

    if not st.session_state.history:
        st.caption("No reviews yet...")
    else:
        for i, review in enumerate(reversed(st.session_state.history)):
            col1, col2 = st.columns([4, 1])
            with col1:
                score = review["score"]
                emoji = "🟢" if score >= 75 else "🟡" if score >= 50 else "🔴"
                if st.button(
                    f"{emoji} {review['language']} — {score}/100",
                    key=f"hist_{i}",
                    use_container_width=True
                ):
                    st.session_state.selected_review = review
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_{i}"):
                    st.session_state.history.pop(-(i + 1))
                    st.rerun()

# ── Input area ───────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📝 Paste Code", "📁 Upload File"])

code_input = None

with tab1:
    pasted_code = st.text_area(
        "Paste your code here",
        height=300,
        placeholder="def hello():\n    print('Hello World')"
    )
    if pasted_code:
        code_input = pasted_code

with tab2:
    uploaded_file = st.file_uploader(
        "Upload a code file",
        type=["py", "js", "ts", "java", "cpp", "c", "cs", "go", "rb", "rs", "php"]
    )
    if uploaded_file:
        code_input = uploaded_file.read().decode("utf-8")
        st.code(code_input, language="text")

# ── Review button ─────────────────────────────────────────────────
if code_input:
    if st.button("🚀 Run Review", type="primary", use_container_width=True):
        with st.spinner("Running all reviewers in parallel..."):
            result = graph.invoke({"code": code_input})
            st.session_state.selected_review = result
            st.session_state.history.append(result)
            st.rerun()

# ── Display review ────────────────────────────────────────────────
if "selected_review" in st.session_state:
    review = st.session_state.selected_review
    score  = review.get("score", 0)

    st.divider()

    # Score banner
    col1, col2, col3 = st.columns(3)
    col1.metric("Language",      review.get("language", "Unknown"))
    col2.metric("Overall Score", f"{score}/100")
    col3.metric("Grade", "🟢 Good" if score >= 75 else "🟡 Fair" if score >= 50 else "🔴 Needs Work")

    st.divider()

    # Score breakdown bar
    st.subheader("📊 Score Breakdown")

    breakdown = [
        ("🐛 Bugs",        "bug_score"),
        ("✨ Quality",     "quality_score"),
        ("⚡ Performance", "performance_score"),
        ("🔒 Hardcoding",  "hardcode_score"),
    ]

    #st.write(review)

    for label, key in breakdown:
        val = review.get(key) or 0
        st.progress(val / 25, text=f"{label}: {val}/25")

    st.divider()

    # Individual reviews in expanders
    st.subheader("🔎 Detailed Reviews")

    with st.expander("🐛 Bug Review", expanded=True):
        st.markdown(review.get("bug_review", "No review available."))

    with st.expander("✨ Code Quality Review", expanded=True):
        st.markdown(review.get("quality_review", "No review available."))

    with st.expander("⚡ Performance Review", expanded=True):
        st.markdown(review.get("performance_review", "No review available."))

    with st.expander("🔒 Hardcoding Review", expanded=True):
        st.markdown(review.get("hardcode_review", "No review available."))

    st.divider()

    # Final report
    st.subheader("📄 Final Report")
    st.markdown(review.get("final_report", "No report generated."))