"""Agentic RAG loop: Gemini plans tool calls, this drives them.

The model decides the sequence (search -> check -> ingest -> retrieve -> answer);
this loop only executes what it asks for and feeds each result back until the
model stops requesting tools and returns prose. The final answer inherits the
citation contract in generation.SYSTEM_INSTRUCTION unchanged, so cited output
means the same thing here as in the non-agentic path.
"""
from google import genai
from google.genai import types

from generation import MODEL, SYSTEM_INSTRUCTION, validate_citations
from tools import TOOL_SCHEMAS, dispatch

MAX_ITERATIONS = 8

# Layered on top of the citation rules: how the agent should acquire evidence
# before it is allowed to answer.
AGENT_INSTRUCTION = (
    SYSTEM_INSTRUCTION
    + "\n\n"
    + """
Workflow rules:
1) You answer questions about SEC filings. The only evidence you may cite is
   passages returned by rag_retrieve. You have no filings memorized.
2) Before answering, make sure the relevant filing is indexed. Use kb_check to
   see what is available. If the filing is missing, use sec_search to find it,
   then ingest_filing to add it, then rag_retrieve.
3) Never call ingest_filing twice for the same accession number; it is slow.
4) When comparing companies, ensure every company's filing is indexed before
   retrieving.
5) Only produce a final answer after rag_retrieve has returned supporting
   passages. Cite them by their chunk_id per the citation rules above.
""".strip()
)

_client = None


def get_client():
    global _client
    if _client is None:
        _client = genai.Client()
    return _client


def _text_of(response):
    """Concatenate text parts, tolerating a response that is purely tool calls."""
    parts = []
    for candidate in response.candidates or []:
        for part in candidate.content.parts or []:
            if getattr(part, "text", None):
                parts.append(part.text)
    return "".join(parts)


def _function_calls(response):
    calls = []
    for candidate in response.candidates or []:
        for part in candidate.content.parts or []:
            if getattr(part, "function_call", None):
                calls.append(part.function_call)
    return calls


def run_agent(question, knowledge_base, verbose=False):
    """Answer a question, acquiring filings on demand. Returns a result dict."""
    client = get_client()
    tools = types.Tool(function_declarations=TOOL_SCHEMAS)
    config = types.GenerateContentConfig(
        system_instruction=AGENT_INSTRUCTION,
        tools=[tools],
        # Loop control lives here, so the model can't spray parallel calls that
        # outrun the transcript we feed back.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    trace = []

    for _ in range(MAX_ITERATIONS):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
        except Exception as e:
            # A model-call failure (quota, network, safety block) must not abort
            # mid-loop: ingested filings are already persisted, and the caller
            # needs the trace to see how far the agent got.
            return {
                "answer": f"Agent stopped: model call failed: {e}",
                "citations_valid": False,
                "trace": trace,
            }

        candidate = (response.candidates or [None])[0]
        if candidate is None:
            return {"answer": "No response from model.", "trace": trace, "chunks": []}

        # Echo the model's turn back into the transcript before answering it.
        contents.append(candidate.content)

        calls = _function_calls(response)
        if not calls:
            answer = _text_of(response)
            valid, err = validate_citations(answer, knowledge_base.chunks)
            return {
                "answer": answer,
                "citations_valid": valid,
                "citation_error": err,
                "trace": trace,
            }

        # Run every tool the model asked for this turn, in order, and return the
        # results together as the next user turn.
        tool_parts = []
        for call in calls:
            args = dict(call.args or {})
            result = dispatch(call.name, args, knowledge_base)
            trace.append({"tool": call.name, "args": args, "result_keys": sorted(result)})
            if verbose:
                print(f"  -> {call.name}({args}) => {sorted(result)}")
            tool_parts.append(
                types.Part.from_function_response(name=call.name, response=result)
            )

        contents.append(types.Content(role="user", parts=tool_parts))

    return {
        "answer": "Stopped: reached the tool-call limit without a final answer.",
        "trace": trace,
        "citations_valid": False,
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")

    from knowledge_base import KnowledgeBase

    parser = argparse.ArgumentParser(description="Ask the agentic RAG system a question.")
    parser.add_argument("question")
    parser.add_argument("--quiet", action="store_true", help="hide the tool trace")
    args = parser.parse_args()

    kb = KnowledgeBase.load()
    result = run_agent(args.question, kb, verbose=not args.quiet)

    print("\n--- Final Answer ---\n")
    print(result["answer"])
    if not result.get("citations_valid", True):
        print(f"\n[citation check: {result.get('citation_error')}]")
