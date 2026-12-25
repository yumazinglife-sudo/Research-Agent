
import os
import re
import json
import requests

from typing import TypedDict, List, Dict, Optional
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

from langgraph.graph import StateGraph, END


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()


class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

    MODEL = "llama3-8b-8192"
    TAVILY_URL = "https://api.tavily.com/search"

    MAX_RESULTS = 3
    MAX_REPLANS = 1
    MAX_PDF_CHARS = 10000
    MAX_CONTEXT_CHARS = 12000
    REQUEST_TIMEOUT = 30

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing")

    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY is missing")


client = Groq(api_key=Config.GROQ_API_KEY)


# ============================================================
# 2. STATE SCHEMA
# ============================================================

class ResearchState(TypedDict, total=False):
    topic: str
    subquestions: List[str]
    findings: List[Dict]
    summary: str
    report: str
    citations: List[str]

    pdf_text: str

    attempted_replanning: bool
    replan_needed: bool
    replan_count: int

    confidence_scores: List[float]
    overall_confidence: float

    errors: List[str]


# ============================================================
# 3. LLM SERVICE
# ============================================================

def call_llm(prompt: str) -> str:
    """Centralized Groq API invocation."""

    response = client.chat.completions.create(
        model=Config.MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 4. PDF PROCESSING
# ============================================================

def extract_pdf_text(pdf_path: str) -> str:
    """Extract text from an uploaded PDF."""

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Input file must be a PDF")

    reader = PdfReader(str(path))

    pages = []

    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)

    extracted_text = "\n".join(pages)

    return extracted_text[:Config.MAX_PDF_CHARS]


# ============================================================
# 5. PLANNER NODE
# ============================================================

def planner_node(state: ResearchState) -> Dict:

    topic = state["topic"]

    prompt = f"""
    You are an expert research planner.

    Break down this research topic into 3-5
    specific, searchable research questions.

    Topic: {topic}

    Return ONLY a numbered list.
    """

    response = call_llm(prompt)

    questions = re.findall(
        r"^\s*(?:\d+[.)]\s*|[-*]\s*)(.+)$",
        response,
        re.MULTILINE
    )

    if not questions:
        questions = [
            line.strip()
            for line in response.splitlines()
            if line.strip()
        ]

    questions = questions[:5]

    if not questions:
        raise ValueError("Planner generated no research questions")

    return {
        "subquestions": questions,
        "replan_needed": False
    }


# ============================================================
# 6. SEARCH SERVICE
# ============================================================

def tavily_search(query: str) -> List[Dict]:
    """Search the web using Tavily."""

    headers = {
        "Authorization": f"Bearer {Config.TAVILY_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "query": query,
        "include_answer": True,
        "include_raw_content": False,
        "include_images": False,
        "max_results": Config.MAX_RESULTS
    }

    response = requests.post(
        Config.TAVILY_URL,
        headers=headers,
        json=payload,
        timeout=Config.REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    results = []

    for item in data.get("results", []):

        results.append({
            "question": query,
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", "")
        })

    return results


# ============================================================
# 7. GATHERER NODE
# ============================================================

def gatherer_node(state: ResearchState) -> Dict:

    findings = []
    citations = set()
    errors = []

    empty_results = 0

    for question in state.get("subquestions", []):

        try:
            search_results = tavily_search(question)

            if not search_results:
                empty_results += 1
                continue

            for item in search_results:

                findings.append(item)

                if item["url"]:
                    citations.add(item["url"])

        except Exception as error:

            errors.append(
                f"Search failed for '{question}': {error}"
            )

            empty_results += 1

    # Replanning logic
    replan_count = state.get("replan_count", 0)

    replan_needed = (
        empty_results >= max(
            1,
            len(state.get("subquestions", [])) // 2
        )
        and replan_count < Config.MAX_REPLANS
    )

    return {
        "findings": findings,
        "citations": list(citations),
        "replan_needed": replan_needed,
        "replan_count": replan_count,
        "attempted_replanning": replan_needed,
        "errors": errors
    }


# ============================================================
# 8. CONFIDENCE SCORING
# ============================================================

def rate_confidence(text: str) -> float:
    """
    Evaluate factual confidence from 0 to 100.

    This is an LLM-generated estimate, not a
    statistically calibrated probability.
    """

    prompt = f"""
    Evaluate the factual reliability of this research finding.

    Consider:
    - Evidence quality
    - Specificity
    - Internal consistency
    - Verifiability
    - Potential unsupported claims

    Return ONLY a JSON object:

    {{
        "confidence": 75
    }}

    Finding:
    {text}
    """

    try:

        response = call_llm(prompt)

        match = re.search(
            r"\{.*?\}",
            response,
            re.DOTALL
        )

        if not match:
            return 50.0

        data = json.loads(match.group())

        score = float(data["confidence"])

        return max(0.0, min(100.0, score))

    except Exception:
        return 50.0


# ============================================================
# 9. SUMMARIZATION SERVICE
# ============================================================

def summarize_text(text: str, topic: str) -> str:

    prompt = f"""
    Summarize the following research evidence.

    Research topic: {topic}

    Instructions:
    - Preserve important factual details.
    - Avoid unsupported conclusions.
    - Identify uncertainties.
    - Do not invent information.

    Research evidence:
    {text[:3000]}
    """

    return call_llm(prompt)


# ============================================================
# 10. SYNTHESIZER NODE
# ============================================================

def synthesizer_node(state: ResearchState) -> Dict:

    topic = state["topic"]

    partial_summaries = []
    confidence_scores = []

    # PDF context
    pdf_context = state.get("pdf_text", "")

    if pdf_context:

        pdf_summary = summarize_text(
            pdf_context[:3000],
            topic
        )

        partial_summaries.append(
            f"PDF Evidence:\n{pdf_summary}"
        )

        confidence_scores.append(
            rate_confidence(pdf_summary)
        )

    # Web research
    for finding in state.get("findings", []):

        evidence = (
            f"Question: {finding['question']}\n"
            f"Title: {finding['title']}\n"
            f"Content: {finding['content']}\n"
            f"Source: {finding['url']}"
        )

        try:

            summary = summarize_text(
                evidence,
                topic
            )

            partial_summaries.append(summary)

            confidence_scores.append(
                rate_confidence(summary)
            )

        except Exception as error:

            partial_summaries.append(
                f"Summarization error: {error}"
            )

    combined = "\n\n".join(
        partial_summaries
    )[:Config.MAX_CONTEXT_CHARS]

    # Calculate weighted overall confidence
    if confidence_scores:
        weights = [
            1.5 if score >= 80 else
            1.0 if score >= 50 else
            0.5
            for score in confidence_scores
        ]

        overall_confidence = round(
            sum(s * w for s, w in zip(confidence_scores, weights))
            / sum(weights),
            2
        )
    else:
        overall_confidence = 0.0
        sum(confidence_scores) / len(confidence_scores)
        if confidence_scores
        else 0.0
    )

    # Final report
    final_prompt = f"""
    You are a professional research analyst.

    Prepare a structured research report on:

    {topic}

    Use the following evidence:

    {combined}

    Report structure:

    1. Executive Summary
    2. Introduction
    3. Key Findings
    4. Detailed Analysis
    5. Evidence from PDF (if available)
    6. Limitations and Uncertainties
    7. Conclusion

    Do not invent citations or unsupported facts.
    Distinguish evidence from interpretation.
    """

    report = call_llm(final_prompt)

    return {
        "summary": report,
        "report": report,
        "confidence_scores": confidence_scores,
        "overall_confidence": round(
            overall_confidence, 2
        )
    }


# ============================================================
# 11. GRAPH ROUTING
# ============================================================

def gather_decision(state: ResearchState) -> str:

    if state.get("replan_needed", False):
        return "Planner"

    return "Synthesizer"


def update_replan_count(state: ResearchState) -> Dict:

    return {
        "replan_count": state.get("replan_count", 0) + 1
    }


# ============================================================
# 12. GRAPH CONSTRUCTION
# ============================================================

def build_research_graph():

    builder = StateGraph(ResearchState)

    builder.add_node("Planner", planner_node)
    builder.add_node("Gatherer", gatherer_node)
    builder.add_node("ReplanCounter", update_replan_count)
    builder.add_node("Synthesizer", synthesizer_node)

    builder.set_entry_point("Planner")

    builder.add_edge("Planner", "Gatherer")

    builder.add_conditional_edges(
        "Gatherer",
        gather_decision,
        {
            "Planner": "ReplanCounter",
            "Synthesizer": "Synthesizer"
        }
    )

    builder.add_edge("ReplanCounter", "Planner")

    builder.add_edge("Synthesizer", END)

    return builder.compile()


# ============================================================
# 13. MAIN ORCHESTRATOR
# ============================================================

def run_research_agent(
    topic: str,
    pdf_path: Optional[str] = None
) -> Dict:

    pdf_text = ""

    if pdf_path:
        pdf_text = extract_pdf_text(pdf_path)

    graph = build_research_graph()

    initial_state: ResearchState = {
        "topic": topic,
        "pdf_text": pdf_text,
        "findings": [],
        "citations": [],
        "confidence_scores": [],
        "replan_count": 0,
        "attempted_replanning": False,
        "errors": []
    }

    result = graph.invoke(initial_state)

    return result


# ============================================================
# 14. EXECUTION
# ============================================================

if __name__ == "__main__":

    result = run_research_agent(
        topic="Impact of Artificial Intelligence on Healthcare",
        pdf_path="research_paper.pdf"
    )

    print("\n========== RESEARCH REPORT ==========\n")

    print(result["report"])

    print("\n========== CONFIDENCE ==========\n")

    print(
        f"Overall confidence: "
        f"{result['overall_confidence']}%"
    )

    print("\n========== CITATIONS ==========\n")

    for citation in result["citations"]:
        print(citation)

    print("\n========== ERRORS ==========\n")

    for error in result.get("errors", []):
        print(error)
