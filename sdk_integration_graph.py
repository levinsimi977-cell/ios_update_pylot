from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from simulated_user_agent import (
    analyze_project_context,
    detect_clarification_question,
    detect_integration_complete,
    generate_simulated_user_reply,
    get_last_ai_text,
)


RouteDecision = Literal["complete", "simulated_user", "continue_integration", "stop"]

MAX_WORKFLOW_TURNS = 15
MAX_SIMULATED_USER_TURNS = 5
MAX_FAILED_VERIFY_IOS_SDK = 2


class SdkIntegrationState(TypedDict, total=False):
    turn_index: int
    simulated_user_turns: int
    integration_complete: bool
    awaiting_user_reply: bool
    should_continue: bool
    stop_reason: Optional[str]
    last_agent_text: str
    user_input: Optional[str]
    is_first_turn: bool
    simulated_user_mode: str


@dataclass
class GraphRuntime:
    sdk_agent: Any
    sdk_agent_config: Dict[str, Any]
    simulated_user_llm: Any
    initial_prompt: str
    project_root: Path
    mcp_tools_metadata: List[Dict[str, str]]
    user_goal: str
    recorder: Any
    on_sdk_stream_chunk: Optional[Callable[[Dict[str, Any], int], None]] = None


def _count_tool_messages(messages: Sequence[BaseMessage]) -> int:
    return sum(1 for message in messages if isinstance(message, ToolMessage))



def _tool_message_text(message: BaseMessage) -> str:
    content = getattr(message, "content", "")

    if isinstance(content, str):
        return content

    return str(content)


def detect_file_based_integration(project_root: Path) -> bool:
    context = analyze_project_context(project_root)
    return bool(
        context.get("appsflyer_in_podfile")
        and context.get("appsflyer_in_swift")
    )


def count_failed_verify_ios_sdk(messages: Sequence[BaseMessage]) -> int:
    count = 0

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue

        tool_name = (getattr(message, "name", "") or "").lower()
        content = _tool_message_text(message).lower()

        path_rejected = (
            "path rejected" in content
            and "no mobile project markers found" in content
        )
        verify_tool_failure = (
            "verifyiossdk" in tool_name
            and (
                "path rejected" in content
                or "directory not found" in content
            )
        )

        if path_rejected or verify_tool_failure:
            count += 1

    return count


def _verify_failure_stop_state(
    failed_verify_count: int,
    file_based_integration: bool,
) -> Optional[Dict[str, Any]]:
    verify_failure_limit = 1 if file_based_integration else MAX_FAILED_VERIFY_IOS_SDK

    if failed_verify_count < verify_failure_limit:
        return None

    if file_based_integration:
        return {
            "integration_complete": True,
            "stop_reason": "file_integration_complete_verify_unavailable",
            "awaiting_user_reply": False,
            "should_continue": False,
        }

    return {
        "integration_complete": False,
        "stop_reason": "verify_ios_sdk_unavailable",
        "awaiting_user_reply": False,
        "should_continue": False,
    }


def build_sdk_integration_graph(runtime: GraphRuntime, checkpointer: MemorySaver):
    async def sdk_agent_node(state: SdkIntegrationState) -> Dict[str, Any]:
        turn_index = state.get("turn_index", 0) + 1
        is_first_turn = state.get("is_first_turn", False)

        if is_first_turn:
            input_messages = [HumanMessage(content=runtime.initial_prompt)]
        elif state.get("user_input"):
            input_messages = [HumanMessage(content=state["user_input"])]
        else:
            input_messages = []

        runtime.recorder.write("SDK_AGENT_TURN_STARTED", {
            "turn_index": turn_index,
            "is_first_turn": is_first_turn,
            "user_input": state.get("user_input"),
            "input_message_count": len(input_messages),
        })

        if input_messages:
            runtime.recorder.write("USER_MESSAGE_SENT_TO_AGENT", {
                "turn_index": turn_index,
                "content": input_messages[0].content,
            })

        if input_messages:
            async for chunk in runtime.sdk_agent.astream(
                {"messages": input_messages},
                config=runtime.sdk_agent_config,
                stream_mode="updates",
            ):
                if runtime.on_sdk_stream_chunk:
                    runtime.on_sdk_stream_chunk(chunk, turn_index)

        updated_messages = _get_agent_messages(runtime)

        last_agent_text = get_last_ai_text(updated_messages)
        integration_complete = detect_integration_complete(updated_messages)
        file_based_integration = detect_file_based_integration(runtime.project_root)
        failed_verify_count = count_failed_verify_ios_sdk(updated_messages)

        if not integration_complete:
            stop_state = _verify_failure_stop_state(
                failed_verify_count,
                file_based_integration,
            )
            if stop_state and stop_state.get("integration_complete"):
                integration_complete = True

        runtime.recorder.write("SDK_AGENT_TURN_FINISHED", {
            "turn_index": turn_index,
            "last_agent_text": last_agent_text,
            "integration_complete": integration_complete,
            "file_based_integration": file_based_integration,
            "failed_verify_ios_sdk_count": failed_verify_count,
            "message_count": len(updated_messages),
        })

        stop_reason = None
        if integration_complete and not detect_integration_complete(updated_messages):
            stop_reason = "file_integration_complete_verify_unavailable"

        return {
            "turn_index": turn_index,
            "is_first_turn": False,
            "user_input": None,
            "last_agent_text": last_agent_text,
            "integration_complete": integration_complete,
            "awaiting_user_reply": False,
            "should_continue": False,
            "stop_reason": stop_reason,
            "simulated_user_mode": "",
        }

    async def evaluate_node(state: SdkIntegrationState) -> Dict[str, Any]:
        turn_index = state.get("turn_index", 0)
        simulated_user_turns = state.get("simulated_user_turns", 0)
        last_agent_text = state.get("last_agent_text", "")
        integration_complete = state.get("integration_complete", False)
        messages = _get_agent_messages(runtime)
        failed_verify_count = count_failed_verify_ios_sdk(messages)
        file_based_integration = detect_file_based_integration(runtime.project_root)

        runtime.recorder.write("EVALUATE_NODE", {
            "turn_index": turn_index,
            "simulated_user_turns": simulated_user_turns,
            "integration_complete": integration_complete,
            "last_agent_text": last_agent_text,
            "failed_verify_ios_sdk_count": failed_verify_count,
            "file_based_integration": file_based_integration,
        })

        if turn_index >= MAX_WORKFLOW_TURNS:
            return {
                "integration_complete": False,
                "stop_reason": "max_workflow_turns_reached",
                "awaiting_user_reply": False,
                "should_continue": False,
            }

        if simulated_user_turns >= MAX_SIMULATED_USER_TURNS:
            if file_based_integration:
                return {
                    "integration_complete": True,
                    "stop_reason": "file_integration_complete_max_user_turns",
                    "awaiting_user_reply": False,
                    "should_continue": False,
                }
            return {
                "integration_complete": False,
                "stop_reason": "max_simulated_user_turns_reached",
                "awaiting_user_reply": False,
                "should_continue": False,
            }

        if integration_complete:
            return {
                "integration_complete": True,
                "stop_reason": state.get("stop_reason") or "sdk_verified",
                "awaiting_user_reply": False,
                "should_continue": False,
            }

        verify_stop_state = _verify_failure_stop_state(
            failed_verify_count,
            file_based_integration,
        )
        if verify_stop_state:
            runtime.recorder.write("VERIFY_FAILURE_STOP", {
                "turn_index": turn_index,
                "failed_verify_ios_sdk_count": failed_verify_count,
                "file_based_integration": file_based_integration,
                "stop_reason": verify_stop_state.get("stop_reason"),
            })
            return verify_stop_state

        if detect_clarification_question(last_agent_text):
            runtime.recorder.write("CLARIFICATION_QUESTION_DETECTED", {
                "turn_index": turn_index,
                "question": last_agent_text,
            })
            return {
                "awaiting_user_reply": True,
                "should_continue": False,
                "stop_reason": None,
                "simulated_user_mode": "answer_question",
            }

        runtime.recorder.write("CONTINUE_INTEGRATION_NEEDED", {
            "turn_index": turn_index,
            "reason": "sdk_not_verified_yet",
        })

        return {
            "awaiting_user_reply": False,
            "should_continue": True,
            "stop_reason": None,
            "simulated_user_mode": "continue_integration",
        }

    async def simulated_user_node(state: SdkIntegrationState) -> Dict[str, Any]:
        messages = _get_agent_messages(runtime)



        last_agent_text = state.get("last_agent_text", "") or get_last_ai_text(messages)
        simulated_user_turns = state.get("simulated_user_turns", 0) + 1
        mode = state.get("simulated_user_mode", "answer_question")

        project_context = analyze_project_context(runtime.project_root)

        runtime.recorder.write("SIMULATED_USER_STARTED", {
            "simulated_user_turn": simulated_user_turns,
            "mode": mode,
            "last_agent_text": last_agent_text,
            "project_context": project_context,
            "mcp_tools_metadata": runtime.mcp_tools_metadata,
            "chat_history": _serialize_messages(messages),
        })

        result = await generate_simulated_user_reply(
            llm=runtime.simulated_user_llm,
            messages=messages,
            project_context=project_context,
            mcp_tools_metadata=runtime.mcp_tools_metadata,
            user_goal=runtime.user_goal,
            last_agent_message=last_agent_text,
            mode=mode,  # type: ignore[arg-type]
        )

        reply = result["reply"]
        inputs_used = result["inputs_used"]

        runtime.recorder.write("SIMULATED_USER_INPUTS", inputs_used)
        runtime.recorder.write("SIMULATED_USER_REPLY", {
            "simulated_user_turn": simulated_user_turns,
            "mode": mode,
            "reply": reply,
            "used_project_context": bool(inputs_used.get("project_context")),
            "used_chat_history": inputs_used.get("chat_history_included", False),
            "used_mcp_tools": bool(inputs_used.get("mcp_tools_metadata")),
            "chat_history_message_count": inputs_used.get("chat_history_message_count", 0),
        })

        print(f"👤 [SIMULATED_USER_REPLY] {reply}")

        return {
            "user_input": reply,
            "simulated_user_turns": simulated_user_turns,
            "awaiting_user_reply": False,
            "should_continue": False,
            "stop_reason": None,
        }

    graph = StateGraph(SdkIntegrationState)
    graph.add_node("sdk_agent", sdk_agent_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("simulated_user", simulated_user_node)

    graph.add_edge(START, "sdk_agent")
    graph.add_edge("sdk_agent", "evaluate")

    def route_after_evaluate(state: SdkIntegrationState) -> str:
        if state.get("integration_complete"):
            decision: RouteDecision = "complete"
        elif state.get("awaiting_user_reply") or state.get("should_continue"):
            decision = "simulated_user"
        else:
            decision = "stop"

        runtime.recorder.write("ROUTE_DECISION", {
            "decision": decision,
            "turn_index": state.get("turn_index", 0),
            "integration_complete": state.get("integration_complete", False),
            "awaiting_user_reply": state.get("awaiting_user_reply", False),
            "should_continue": state.get("should_continue", False),
            "simulated_user_mode": state.get("simulated_user_mode"),
        })

        if decision == "complete":
            return "finish"
        if decision == "simulated_user":
            return "simulated_user"
        return "finish"

    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {
            "finish": END,
            "simulated_user": "simulated_user",
        },
    )

    graph.add_edge("simulated_user", "sdk_agent")

    return graph.compile(checkpointer=checkpointer)


def _get_agent_messages(runtime: GraphRuntime) -> List[BaseMessage]:
    current_state = runtime.sdk_agent.get_state(runtime.sdk_agent_config)
    return list(current_state.values.get("messages", []))


def _serialize_messages(messages: Sequence[BaseMessage]) -> List[Dict[str, str]]:
    serialized = []
    for message in messages:
        serialized.append({
            "type": getattr(message, "type", "unknown"),
            "content": str(getattr(message, "content", "")),
        })
    return serialized

