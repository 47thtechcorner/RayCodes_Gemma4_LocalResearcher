import operator
from typing import TypedDict, Annotated
from ddgs import DDGS
from ddgs import DDGS
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# Initialize models
orchestrator_llm = ChatOllama(model="gemma4-fast", num_ctx=4096, temperature=0.1)
summarizer_llm = ChatOllama(model="llama3.2:1b", temperature=0.3)

# Define state
class AgentState(TypedDict):
    input_text: str
    route: str
    search_query: str
    search_result: str
    final_output: str

# Nodes
def orchestrator(state: AgentState):
    """Decides which worker to route to."""
    print("-> Orchestrator analyzing request...")
    prompt = (
        "You are a smart routing agent. Decide if the user's request requires "
        "web searching for up-to-date facts, current events, or real-time info.\n"
        "If a web search is needed, extract the core topic and generate an optimized, keyword-rich search query that will yield the exact info.\n"
        "Output exactly in this format: SEARCH: <your optimized search query>\n"
        "If no search is needed, output exactly and only \"SUMMARIZE\".\n"
        f"User request: {state['input_text']}"
    )
    
    response = orchestrator_llm.invoke([HumanMessage(content=prompt)])
    route_raw = response.content.strip()
    if route_raw.upper().startswith("SEARCH"):
        route = "SEARCH"
        query = route_raw[7:].strip().replace('"', '')
        if not query:
            query = state['input_text']
        return {"route": route, "search_query": query}
    else:
        route = "SUMMARIZE"
    return {"route": route}

from datetime import datetime

def web_search(state: AgentState):
    """Performs highly reliable web search using multi-snippets."""
    print("\n-> Worker: Web Search active...")
    query = state.get('search_query', state['input_text'])
    
    print(f"-> Searching DuckDuckGo for: {query}")
    
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
            
        if not results:
            search_result = "No web results found."
        else:
            raw_text = ""
            for i, res in enumerate(results):
                raw_text += f"[Snippet {i+1}]: {res.get('body', 'No snippet')}\n"
            search_result = raw_text
    except Exception as e:
        search_result = f"Search failed: {str(e)}"
    
    print("\n[ RAW WEB PAGE CONTENT PREVIEW ]")
    print(search_result)
    print("--------------------------\n")
    
    return {"search_result": search_result}

def summarize(state: AgentState):
    """Summarizes using llama3.2:1b."""
    print("-> Worker: Summarizer active (llama3.2:1b)...")
    today = datetime.now().strftime("%Y-%m-%d")
    if state.get("search_result"):
        prompt = f"Today is {today}. Summarize the following search results to answer the user's request. Keep it concise, but extract specific numbers/facts if present.\nUser Request: {state['input_text']}\nResults: {state['search_result']}"
    else:
        prompt = f"Today is {today}. Answer the user's request clearly and concisely based on your knowledge.\nUser Request: {state['input_text']}"
    
    response = summarizer_llm.invoke([HumanMessage(content=prompt)])
    return {"final_output": response.content}

# Edge routing logic
def route_decision(state: AgentState):
    if state["route"] == "SEARCH":
        return "web_search"
    return "summarize"

# Build Graph
workflow = StateGraph(AgentState)

workflow.add_node("orchestrator", orchestrator)
workflow.add_node("web_search", web_search)
workflow.add_node("summarize", summarize)

workflow.set_entry_point("orchestrator")
workflow.add_conditional_edges("orchestrator", route_decision, {
    "web_search": "web_search",
    "summarize": "summarize"
})
workflow.add_edge("web_search", "summarize")
workflow.add_edge("summarize", END)

app = workflow.compile()

if __name__ == "__main__":
    print("-" * 50)
    print("Local Multi-Agent System Initialized")
    print("Orchestrator Node : gemma4:e2b (num_ctx: 4096)")
    print("Worker Nodes      : Web Search, Summarizer (llama3.2:1b)")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nEnter request (or type 'quit' to exit): ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input.strip():
                continue
            
            result = app.invoke({"input_text": user_input})
            print("\n[ Final Output ]")
            print(result.get("final_output", "No output generated."))
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
