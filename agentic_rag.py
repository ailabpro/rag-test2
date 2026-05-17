from typing import Annotated, Literal, List, Dict, Any
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END, Send
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.managed import RemainingSteps

# ========================= STATE =========================
class Task(BaseModel):
    id: str
    description: str
    tool: Literal["rag_agent", "web_agent"]
    dependencies: List[str] = Field(default_factory=list)
    parallel_group: int = 0

class AgentState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]
    remaining_steps: RemainingSteps = Field(default=None, exclude=True)
    
    # Planning & Execution
    plan: List[Task] | None = None
    pending_tasks: List[str] = Field(default_factory=list)
    completed_tasks: Dict[str, dict] = Field(default_factory=dict)   # task_id -> result
    
    # Final output
    final_answer: str | None = None
    reflection: str | None = None
    attempt: int = 0

    class Config:
        arbitrary_types_allowed = True


# ========================= TOOLS =========================
@tool
def create_execution_plan(query: str) -> dict:
    """Create structured plan with dependencies"""
    prompt = ChatPromptTemplate.from_template(
        """You are a planning expert. Break the query into subtasks with clear dependencies.
        
        Query: {query}
        
        Return a structured plan."""
    )
    chain = prompt | llm.with_structured_output({
        "original_query": str,
        "tasks": list,
        "reasoning": str
    })
    return chain.invoke({"query": query})


@tool
def grade_retrieval(query: str, context: str, task_id: str) -> dict:
    """Grade retrieval quality"""
    prompt = ChatPromptTemplate.from_template(
        "Grade the relevance of context for task {task_id}...\nQuery: {query}\nContext: {context}"
    )
    chain = prompt | llm.with_structured_output({"score": float, "reasoning": str, "passed": bool})
    return chain.invoke({"query": query, "context": context, "task_id": task_id})


@tool
def grade_answer(answer: str, original_query: str) -> dict:
    """Grade final answer quality"""
    prompt = ChatPromptTemplate.from_template(
        "Grade this answer for accuracy, completeness and groundedness.\nQuery: {query}\nAnswer: {answer}"
    )
    chain = prompt | llm.with_structured_output({"score": float, "reasoning": str, "passed": bool})
    return chain.invoke({"query": original_query, "answer": answer})


# ========================= WORKERS =========================
llm = ChatOpenAI(model="gpt-4o", temperature=0)

transformer_agent = create_react_agent(
    model=llm,
    tools=[create_execution_plan],
    name="transformer_agent",
    state_schema=AgentState,
)

rag_agent = create_react_agent(
    model=llm,
    tools=[vectorstore_search_tool, grade_retrieval],
    name="rag_agent",
    state_schema=AgentState,
)

web_agent = create_react_agent(
    model=llm,
    tools=[tavily_web_search_tool],
    name="web_agent",
    state_schema=AgentState,
)


# ========================= NODES =========================
def supervisor_node(state: AgentState):
    """Smart supervisor with dependency-aware dispatching"""
    if not state.plan and state.messages:
        # First time → create plan
        return {"next": "transformer_agent"}

    # Check which tasks are ready (dependencies satisfied)
    ready_tasks = []
    for task in state.plan or []:
        if task.id in state.completed_tasks:
            continue
        if all(dep in state.completed_tasks for dep in task.dependencies):
            ready_tasks.append(task)

    if not ready_tasks:
        # All tasks completed → go to reflection
        return {"next": "reflection"}

    # Dispatch ready tasks (parallel if possible)
    return Send("dispatch_tasks", ready_tasks)


def dispatch_tasks(tasks: List[Task]):
    """Fan-out parallel execution using Send"""
    return [
        Send(
            task.tool,
            {
                "messages": [AIMessage(content=task.description, name="supervisor")],
                "current_task_id": task.id   # Pass task context
            }
        )
        for task in tasks
    ]


def grader_node(state: AgentState):
    """Dedicated grader after retrieval/generation"""
    # This can be called after rag_agent or web_agent returns
    last_message = state.messages[-1].content if state.messages else ""
    return {
        "messages": [AIMessage(content=f"Grader analysis: {last_message[:200]}...", name="grader")]
    }


def reflection_node(state: AgentState):
    """Final reflection and critique"""
    prompt = ChatPromptTemplate.from_template(
        """Critique the final answer for accuracy, completeness, and groundedness.
        Suggest improvements if needed.
        
        Original Query: {query}
        Current Answer: {answer}"""
    )
    chain = prompt | llm
    result = chain.invoke({
        "query": state.messages[0].content,
        "answer": state.messages[-1].content if state.messages else ""
    })
    
    return {
        "reflection": result.content,
        "final_answer": state.messages[-1].content if state.messages else None,
        "next": "FINISH"
    }


def route_after_worker(state: AgentState):
    """Route back to supervisor after any worker finishes"""
    return "supervisor"


# ========================= BUILD GRAPH =========================
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("transformer_agent", transformer_agent)
workflow.add_node("rag_agent", rag_agent)
workflow.add_node("web_agent", web_agent)
workflow.add_node("grader", grader_node)
workflow.add_node("reflection", reflection_node)

# Entry point
workflow.add_edge(START, "supervisor")

# Supervisor can send multiple tasks in parallel
workflow.add_conditional_edges(
    "supervisor",
    lambda s: s.next if hasattr(s, 'next') and s.next else "dispatch_tasks",
    {
        "transformer_agent": "transformer_agent",
        "reflection": "reflection",
        "dispatch_tasks": dispatch_tasks,   # Parallel fan-out
    }
)

# All workers → grader → supervisor
for worker in ["transformer_agent", "rag_agent", "web_agent"]:
    workflow.add_edge(worker, "grader")
    workflow.add_edge("grader", "supervisor")

workflow.add_edge("reflection", END)

# ========================= PERSISTENCE =========================
checkpointer = MemorySaver()

app = workflow.compile(
    checkpointer=checkpointer,
    recursion_limit=120
)

# ========================= USAGE EXAMPLE =========================
def run_query(query: str, thread_id: str = "default"):
    config = {"configurable": {"thread_id": thread_id}}
    
    result = app.invoke({
        "messages": [AIMessage(content=query, name="user")]   # or HumanMessage
    }, config=config)
    
    return result