"""注册主图节点，定义澄清、调度、补查和交付的连线。"""

from langgraph.graph import END, START, StateGraph

from ..services.execution import Execution
from .nodes.parse_request import parse_request
from .nodes.final_review import final_review
from .nodes.plan_research import plan_research
from .nodes.review_plan import review_plan
from .nodes.publish_report import publish_report
from .nodes.recall_memory import recall_memory
from .nodes.replan_research import replan_research
from .nodes.run_research import run_research
from .nodes.schedule_tasks import schedule_tasks
from .nodes.verify_evidence import verify_evidence
from .nodes.write_report import write_report
from .state import GraphState


def build_graph(checkpointer):
    graph = StateGraph(GraphState, context_schema=Execution)
    for node in (parse_request, recall_memory, plan_research, review_plan, schedule_tasks, run_research,
                 verify_evidence, replan_research, write_report, final_review, publish_report):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "parse_request")
    graph.add_conditional_edges("parse_request", lambda state: state["action"],
                                {"recall": "recall_memory", "pause": END, "report": "write_report"})
    graph.add_edge("recall_memory", "plan_research")
    graph.add_edge("plan_research", "review_plan")
    graph.add_conditional_edges('review_plan', lambda state: state['action'],
                                {'pause': END, 'schedule': 'schedule_tasks', 'report': 'write_report'})
    # 有就绪任务时继续研究，队列停下来后统一核验。
    graph.add_conditional_edges("schedule_tasks", lambda state: state["action"],
                                {"research": "run_research", "verify": "verify_evidence", "report": "write_report"})
    graph.add_edge("run_research", "schedule_tasks")
    graph.add_edge("verify_evidence", "replan_research")
    graph.add_conditional_edges("replan_research", lambda state: state["action"],
                                {"resume": "review_plan", "report": "write_report"})
    graph.add_edge("write_report", "final_review")
    graph.add_conditional_edges("final_review", lambda state: state["action"],
                                {"publish": "publish_report", "review": "review_plan"})
    graph.add_edge("publish_report", END)
    return graph.compile(checkpointer=checkpointer)
