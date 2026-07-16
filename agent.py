"""
Wires the pieces together into a tool-using conversational agent:

    PaperSearchEngine  ->  tools (search/summarize, keywords, compare)
    ChatGroq LLM       ->  agent (LangChain create_agent / ReAct loop)

This replaces the notebook's manual "call llm.bind_tools, inspect
response.tool_calls, invoke the matching tool by hand, build a
ToolMessage, invoke the llm again" cells (which were written that way
purely to *demonstrate* what `create_agent` does under the hood) with
the actual `create_agent` call, which already runs that loop for you.
"""

from __future__ import annotations

import os

from config import settings
from search_engine import PaperSearchEngine
from tools import build_tools


def build_llm():
    """Create the Groq chat model used both directly and by the agent."""
    from langchain_groq import ChatGroq

    api_key = settings.groq_api_key
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Export it in your shell "
            "(e.g. `export GROQ_API_KEY=...`) or put it in a .env file "
            "before running the agent."
        )

    return ChatGroq(
        model=settings.groq_model_name,
        api_key=api_key,
        temperature=settings.groq_temperature,
    )


def build_agent(engine: PaperSearchEngine, llm=None):
    """Build the tool-using agent bound to `engine`."""
    from langchain.agents import create_agent

    llm = llm or build_llm()
    tools = build_tools(engine, llm)
    agent = create_agent(model=llm, tools=tools)
    return agent, tools


def ask_agent(agent, question: str) -> str:
    """Run one turn through the agent and return the final text answer."""
    response = agent.invoke(
        {"messages": [{"role": "user", "content": question}]}
    )
    messages = response["messages"]

    # Walk backwards for the last message that actually has text content
    # (the very last message can occasionally be a tool message).
    for message in reversed(messages):
        content = getattr(message, "content", None)
        if content:
            return content
    return ""
