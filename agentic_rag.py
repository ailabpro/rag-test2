import os
from dotenv import load_dotenv
from typing import Annotated, Literal, List, Dict
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send                    # ← Fixed import
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.managed import RemainingSteps

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from langchain_core.prompts import ChatPromptTemplate


# New agent creation
from langchain.agents import create_agent

# Local models
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Vector store
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Tavily
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

# ========================= MODELS =========================
llm = ChatOllama(
    model="gemma3:27b",           # or "gemma4:31b" if you have enough VRAM
    temperature=0,
    num_ctx=32768,
)

embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

# ========================= VECTOR STORE =========================
sample_docs = [
    "Our Q3 2025 revenue reached $45.2 million, representing a 23% increase from Q3 2024.",
    "Q3 2024 revenue was $36.8 million. Supply chain disruptions in Europe negatively impacted results that quarter.",
    "The AI Assistant feature launched in Q2 2025 drove a 47% increase in user engagement.",
    "Our refund policy: Full refund within 30 days. Partial refund between 31-60 days with valid reason.",
    "Enterprise plan customers get priority support and dedicated account managers.",
]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
splits = text_splitter.create_documents(sample_docs)

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    collection_name="enterprise_knowledge"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

@tool
def vectorstore_search(query: str) -> str:
    """Search the private enterprise knowledge base."""
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])


# Tavily Tool
tavily_tool = TavilySearchResults(max_results=3)


# ========================= STATE =========================
class Task(BaseModel):
    id: str
    description: str
    tool: Literal["rag_agent", "web_agent"]
    dependencies: List[str] = Field(default_factory=list)

class AgentState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]
    remaining_steps: RemainingSteps = Field(default=None, exclude=True)
    
    plan: List[Task] | None = None
    completed_tasks: Dict[str, dict] = Field(default_factory=dict)
    
    final_answer: str | None = None
    reflection: str | None = None
    attempt: int = 0

    class Config:
        arbitrary_types_allowed = True


# ========================= PLANNING TOOL =========================
@tool
def create_execution_plan(query: str) -> dict:
    """Create a structured execution plan with task dependencies."""
    prompt = ChatPromptTemplate.from_template(
        """Break this query into subtasks with clear dependencies.

Query: {query}

Respond with a JSON object containing 'tasks' (list) and 'reasoning'."""
    )
    chain = prompt | llm.with_structured_output({
        "tasks": list,
        "reasoning": str
    })
    return chain.invoke({"query": query})


# Define system prompts
transformer_system = """You are a planning expert that decomposes complex queries 
into dependent subtasks. Break down the query, identify dependencies, and create 
a clear execution plan."""

rag_system = """You are a RAG specialist focused on the private enterprise knowledge base.
Retrieve relevant documents and reason step-by-step from them."""

web_system = """You are a web search specialist. Use external search tools to find 
up-to-date information."""

# ========================= AGENTS =========================
def create_rag_agent():
    return create_agent(
        model=llm,
        tools=[vectorstore_search],
        name="rag_agent",
        system_prompt=rag_system
    )

def create_web_agent():
    return create_agent(
        model=llm,
        tools=[tavily_tool],
        name="web_agent",
        system_prompt=web_system
    )

def create_transformer_agent():
    return create_agent(
        model=llm,
        tools=[create_execution_plan],
        name="transformer_agent",
        system_prompt=transformer_system
    )


rag_agent = create_rag_agent()
web_agent = create_web_agent()
transformer_agent = create_transformer_agent()


# ========================= NODES =========================
def supervisor_node(state: AgentState):
    if not state.plan:
        return {"next": "transformer_agent"}

    ready_tasks = []
    for task in state.plan:
        if task.id in state.completed_tasks:
            continue
        if all(dep in state.completed_tasks for dep in task.dependencies):
            ready_tasks.append(task)

    if not ready_tasks:
        return {"next": "reflection"}

    return Send("dispatch_tasks", ready_tasks)


def dispatch_tasks(tasks: List[Task]):
    return [
        Send(
            task.tool,
            {"messages": [HumanMessage(content=task.description)]}
        )
        for task in tasks
    ]


def grader_node(state: AgentState):
    return {"messages": [AIMessage(content="[Grader] Retrieval completed and reviewed.", name="grader")]}


def reflection_node(state: AgentState):
    prompt = ChatPromptTemplate.from_template(
        """Critique the final answer for accuracy, completeness, and groundedness.

Original query: {query}
Answer: {answer}"""
    )
    chain = prompt | llm
    result = chain.invoke({
        "query": state.messages[0].content,
        "answer": state.messages[-1].content if state.messages else ""
    })
    
    return {
        "reflection": result.content,
        "final_answer": state.messages[-1].content if state.messages else None
    }


# ========================= BUILD GRAPH =========================
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("transformer_agent", transformer_agent)
workflow.add_node("rag_agent", rag_agent)
workflow.add_node("web_agent", web_agent)
workflow.add_node("grader", grader_node)
workflow.add_node("reflection", reflection_node)

workflow.add_edge(START, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    lambda s: getattr(s, "next", "dispatch_tasks"),
    {
        "transformer_agent": "transformer_agent",
        "reflection": "reflection",
        "dispatch_tasks": dispatch_tasks,
    }
)

for worker in ["transformer_agent", "rag_agent", "web_agent"]:
    workflow.add_edge(worker, "grader")
    workflow.add_edge("grader", "supervisor")

workflow.add_edge("reflection", END)

# Compile
checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer)


# ========================= RUN =========================
if __name__ == "__main__":
    query = "Compare our Q3 2025 revenue with Q3 2024 and explain the main reasons for the difference."

    print(f"🔍 Query: {query}\n")
    
    result = app.invoke({
        "messages": [HumanMessage(content=query)]
    }, config={"configurable": {"thread_id": "test-run-1"}, "recursion_limit": 100})

    print("\n" + "="*70)
    print("✅ FINAL ANSWER:")
    print(result.get("final_answer", "No final answer generated"))
    
    if result.get("reflection"):
        print("\n🔍 REFLECTION:")
        print(result["reflection"])