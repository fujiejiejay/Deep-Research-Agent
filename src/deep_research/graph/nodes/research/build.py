"""Build a bounded research Agent with decisions, tool actions and durable recovery entry."""
from langgraph.graph import END, START, StateGraph
from ....services.execution import Execution
from .nodes.assess_progress import assess_progress
from .nodes.extract_evidence import extract_evidence
from .nodes.plan_query import plan_query
from .nodes.read_sources import read_sources
from .nodes.search_sources import search_sources
from .nodes.agent_actions import resume_agent,prepare_read,prepare_reuse,request_help,finish_agent
from .state import ResearchState


def build_research_graph(checkpointer):
    graph = StateGraph(ResearchState,context_schema=Execution)
    nodes=(plan_query,search_sources,read_sources,extract_evidence,assess_progress,prepare_read,prepare_reuse,request_help,finish_agent,resume_agent)
    for node in nodes:graph.add_node(node.__name__,node)
    graph.add_edge(START,'resume_agent')
    graph.add_conditional_edges('resume_agent',lambda s:s['entry_node'],{n.__name__:n.__name__ for n in nodes if n!=resume_agent})
    graph.add_conditional_edges('plan_query',lambda s:s['agent_action'],{'search':'search_sources','read':'prepare_read','reuse':'prepare_reuse','ask_help':'request_help','finish':'finish_agent'})
    graph.add_edge('search_sources','read_sources');graph.add_edge('read_sources','extract_evidence')
    graph.add_edge('prepare_read','extract_evidence');graph.add_edge('prepare_reuse','extract_evidence')
    graph.add_edge('extract_evidence','assess_progress')
    graph.add_conditional_edges('assess_progress',lambda s:s['action'],{'continue':'plan_query','finish':END})
    graph.add_edge('request_help',END);graph.add_edge('finish_agent',END)
    return graph.compile(checkpointer=checkpointer)
