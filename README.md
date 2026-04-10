# Local Multi-Agent Autonomous Researcher

A fully local, privacy-first multi-agent system built with LangGraph and Ollama. This project features an Orchestrator agent that autonomously evaluates prompts and routes queries either directly to a Summarizer or to a Web Search worker for live data extraction.

## Architecture

- **Orchestrator Node** (`gemma4-fast`): Evaluates the user's terminal input to decide whether to answer directly or to generate an optimized keyword-rich query for live web searching.
- **Web Search Worker Node**: Uses `ddgs` (DuckDuckGo API) to fetch the top 5 highly relevant text snippets for current events and real-time facts securely and without hitting bot protections.
- **Summarizer Worker Node** (`llama3.2:1b`): Ingests the search snippets and constructs a concise, accurate final response.

## Prerequisites

1. Ensure [Ollama](https://ollama.com) is installed and serving models locally.
2. Ensure you have the necessary models installed.

### Installing Llama 3 (Summarizer)
To download the fast summarization model, simply run the pull command in your terminal:
```bash
ollama pull llama3.2:1b
```

### Creating the Fast Gemma 4 (Orchestrator)
To drastically speed up routing decisions, we build a customized `gemma4-fast` model that disables the base model's token-heavy "reasoning/thinking" steps.

1. Ensure you have pulled the base model first: `ollama pull gemma4:e2b`
2. Create a file named `Modelfile_GemmaFast` in your project directory with the following exact content:
   ```text
   FROM gemma4:e2b
   SYSTEM """You are an expert, direct assistant. You must provide the final answer immediately. DO NOT use <think> tags, DO NOT output internal reasoning, and DO NOT brainstorm before answering. Output only the final response."""
   ```
3. Build the lightning-fast router model by running this command:
   ```bash
   ollama create gemma4-fast -f Modelfile_GemmaFast
   ```

## Codebase Overview

### `requirements.txt` Dependencies
- `langgraph` & `langchain-core`: Foundation for creating the multi-agent state machine.
- `langchain-ollama`: Interface enabling seamless communication with our local Ollama engines.
- `ddgs` (DuckDuckGo Search): A highly reliable internet querying library used to fetch rapid text snippets and bypass anti-bot scrapers.

### `main.py` Modules & Nodes
- **`AgentState`**: A `TypedDict` module tracking data as it flows between agents (`input_text`, `search_query`, etc).
- **`orchestrator(state)`**: The routing brain. Uses `gemma4-fast` to decide if the query requires live web facts, and if so, translates natural dialogue into an optimized keyword query (e.g., `"SEARCH: UEFA scores 2026"`).
- **`web_search(state)`**: The search worker. Connects to `ddgs`, extracts the top 5 direct search engine text snippets, and injects them into the state.
- **`route_decision(state)`**: LangGraph conditional edge logic mapping the Orchestrator's decision string to the correct Graph node.
- **`summarize(state)`**: The synthesizer. Feeds your query (along with any extracted search snippets) into `llama3.2:1b` to compile an elegant, truthful answer.

## Setup & Dependencies

Install the required Python packages (e.g., LangGraph, internal DDGS integrations, LangChain Ollama):

```bash
pip install -r requirements.txt
```

## Running the App

Run the application locally via the terminal:

```bash
python main.py
```

The app will prompt you for an input. Try asking for live data like "Current US inflation rate 2026" (which triggers the Web Search node) versus abstract general knowledge questions (which bypasses the search entirely).
