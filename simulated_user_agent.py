from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


SimulatedUserMode = Literal["answer_question", "continue_integration"]

ALLOWED_SUFFIXES = {".swift", ".plist", ".podspec", ".pbxproj"}
ALLOWED_NAMES = {"Podfile", "Package.swift"}
KEY_FILE_CANDIDATES = (
    "Podfile",
    "Package.swift",
    "basic_app/AppDelegate.swift",
    "basic_app/SceneDelegate.swift",
    "basic_app/Info.plist",
    "basic_app/afdevkey.plist",
)


def _relative_path(project_root: Path, path: Path) -> str:
    return str(path.relative_to(project_root))


def _read_file_excerpt(project_root: Path, relative_path: str, max_chars: int = 4000) -> Optional[str]:
    path = project_root / relative_path
    if not path.is_file():
        return None
    content = path.read_text(encoding="utf-8")
    if len(content) <= max_chars:
        return content
    return content[:max_chars] + "\n...[truncated]..."


def analyze_project_context(project_root: Path) -> Dict[str, Any]:
    project_root = project_root.resolve()
    files: List[str] = []
    swift_files: List[str] = []
    plist_files: List[str] = []

    for path in project_root.rglob("*"):
        if not path.is_file():
            continue

        if path.name not in ALLOWED_NAMES and path.suffix not in ALLOWED_SUFFIXES:
            continue

        relative = _relative_path(project_root, path)
        files.append(relative)

        if path.suffix == ".swift":
            swift_files.append(relative)
        elif path.suffix == ".plist":
            plist_files.append(relative)

    podfile_path = project_root / "Podfile"
    podfile_content = ""
    appsflyer_in_podfile = False
    if podfile_path.is_file():
        podfile_content = podfile_path.read_text(encoding="utf-8")
        appsflyer_in_podfile = "AppsFlyer" in podfile_content

    has_xcodeproj = any(project_root.glob("*.xcodeproj"))
    has_xcworkspace = any(project_root.glob("*.xcworkspace"))

    scene_delegate_files = [f for f in swift_files if "SceneDelegate" in Path(f).name]
    app_delegate_files = [f for f in swift_files if "AppDelegate" in Path(f).name]

    appsflyer_in_swift = False
    att_referenced = False
    for swift_file in swift_files:
        content = (project_root / swift_file).read_text(encoding="utf-8")
        if "AppsFlyer" in content:
            appsflyer_in_swift = True
        if "AppTrackingTransparency" in content or "ATTrackingManager" in content:
            att_referenced = True

    key_file_excerpts: Dict[str, str] = {}
    for candidate in KEY_FILE_CANDIDATES:
        excerpt = _read_file_excerpt(project_root, candidate)
        if excerpt:
            key_file_excerpts[candidate] = excerpt

    for swift_file in scene_delegate_files + app_delegate_files:
        if swift_file not in key_file_excerpts:
            excerpt = _read_file_excerpt(project_root, swift_file)
            if excerpt:
                key_file_excerpts[swift_file] = excerpt

    return {
        "project_root": str(project_root),
        "file_count": len(files),
        "files": files,
        "swift_files": swift_files,
        "plist_files": plist_files,
        "has_podfile": podfile_path.is_file(),
        "has_xcodeproj": has_xcodeproj,
        "has_xcworkspace": has_xcworkspace,
        "has_package_swift": (project_root / "Package.swift").is_file(),
        "dependency_manager": "cocoapods" if podfile_path.is_file() else (
            "spm" if (project_root / "Package.swift").is_file() else "unknown"
        ),
        "appsflyer_in_podfile": appsflyer_in_podfile,
        "appsflyer_in_swift": appsflyer_in_swift,
        "has_scene_delegate": bool(scene_delegate_files),
        "scene_delegate_files": scene_delegate_files,
        "has_app_delegate": bool(app_delegate_files),
        "app_delegate_files": app_delegate_files,
        "att_referenced_in_swift": att_referenced,
        "podfile_excerpt": podfile_content[:4000],
        "key_file_excerpts": key_file_excerpts,
    }


def format_mcp_tools_context(tool_metadata: Sequence[Dict[str, str]]) -> str:
    if not tool_metadata:
        return "No AppsFlyer MCP tools metadata available."

    lines = []
    for tool in tool_metadata:
        name = tool.get("name", "unknown")
        description = tool.get("description", "")
        lines.append(f"- {name}: {description}")

    return "\n".join(lines)


def serialize_messages_for_prompt(messages: Sequence[BaseMessage]) -> str:
    lines: List[str] = []

    for message in messages:
        role = message.type.upper()
        content = _message_content_to_text(message)

        if isinstance(message, AIMessage) and message.tool_calls:
            tool_details = []
            for call in message.tool_calls:
                tool_name = call.get("name", "unknown")
                tool_args = json.dumps(call.get("args", {}), ensure_ascii=False)
                tool_details.append(f"{tool_name}({tool_args})")
            tools_summary = "; ".join(tool_details)
            lines.append(f"{role} [tool_calls: {tools_summary}]:\n{content}")
            continue
        if isinstance(message, ToolMessage):
            tool_name = getattr(message, "name", "tool")
            lines.append(f"TOOL ({tool_name}):\n{content}")
            continue
        lines.append(f"{role}:\n{content}")

    return "\n\n".join(lines)

def _message_content_to_text(message: BaseMessage) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", block)))
            else:
                parts.append(str(block))
        return "\n".join(parts).strip()
    return str(content).strip()


def detect_clarification_question(content: str) -> bool:
    if not content:
        return False

    lowered = content.lower()
    question_markers = [
        "?",
        "please provide",
        "can you provide",
        "which option",
        "do you want",
        "should i",
        "would you like",
        "please confirm",
        "need to know",
        "clarification",
        "please provide your answers",
    ]

    return any(marker in lowered for marker in question_markers)


def detect_integration_complete(messages: Sequence[BaseMessage]) -> bool:
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            continue

        tool_name = getattr(message, "name", "") or ""
        if "verifyiossdk" not in tool_name.lower():
            continue

        content = _message_content_to_text(message).lower()
        success_markers = [
            '"success": true',
            '"status": "success"',
            "integration verified",
            "sdk is integrated",
            "verification passed",
            "successfully integrated",
        ]
        if any(marker in content for marker in success_markers):
            return True

    return False


def get_last_ai_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_content_to_text(message)
            if text:
                return text
    return ""


SIMULATED_USER_SYSTEM_PROMPT = """You are simulating a real iOS developer installing the AppsFlyer SDK using the AppsFlyer MCP server.

The coding assistant (IDE agent) is doing the integration work. You answer as the project owner.

You MUST base every reply on ALL of the following inputs:
1. Project context — real files, structure, Podfile/SPM, AppDelegate/SceneDelegate, existing AppsFlyer code.
2. Full IDE conversation history — including tool calls and tool outputs (integrateSdk, verifyIosSdk, file reads/writes).
3. Available AppsFlyer MCP tools — choose answers that steer the assistant to the right MCP tool and workflow.

AppsFlyer MCP workflow:
- integrateSdk → get AppsFlyer-specific integration instructions
- verifyIosSdk → verify only AFTER project files were actually edited
- The assistant also has IDE file tools: list_project_files, read_project_file, write_to_project_file

Rules:
- Platform is iOS only.
- Match answers to the actual project structure (do not guess).
- If AppsFlyer already exists in Podfile or Swift, say to update existing integration.
- Do not invent credentials; MCP already has dev key and app id configured.
- If verify is requested before files were edited, say to edit files first.
- Reply in concise, direct English as the user would type in the IDE.
- Return ONLY the reply text. No quotes, no markdown, no meta commentary.
- Never claim that you opened Xcode, rebuilt the project, recreated a workspace, renamed files, moved files, or performed any filesystem action.
- You cannot create files. You can only answer based on the actual project context and chat history.
- If the assistant asks for an action that is not reflected in the project context, say that you cannot confirm it and ask the assistant to rely on the available file tools.
- If verifyIosSdk repeatedly rejects the project path, do not suggest recreating a workspace. Tell the assistant to stop and report the verification failure.
- Never invent a new workspace name such as basic_app_new.xcworkspace unless it appears in the actual project files."""


def count_failed_verify_ios_sdk(messages: Sequence[BaseMessage]) -> int:
    count = 0

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue

        tool_name = (getattr(message, "name", "") or "").lower()
        content = _message_content_to_text(message).lower()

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


def build_verify_failure_reply(
    project_context: Dict[str, Any],
    failed_verify_count: int,
) -> Optional[str]:
    if failed_verify_count < 1:
        return None

    appsflyer_ready = (
        project_context.get("appsflyer_in_podfile")
        and project_context.get("appsflyer_in_swift")
    )

    if appsflyer_ready:
        return (
            "The AppsFlyer code changes are already in the project files. "
            "verifyIosSdk keeps rejecting the project path, so stop retrying verification "
            "and treat the SDK integration as complete based on the file changes."
        )

    return (
        "verifyIosSdk keeps failing on the project path. "
        "Stop retrying verification and finish the code integration using the file tools."
    )


async def generate_simulated_user_reply(
    llm: ChatOpenAI,
    messages: Sequence[BaseMessage],
    project_context: Dict[str, Any],
    mcp_tools_metadata: Sequence[Dict[str, str]],
    user_goal: str,
    last_agent_message: str,
    mode: SimulatedUserMode = "answer_question",
) -> Dict[str, Any]:
    failed_verify_count = count_failed_verify_ios_sdk(messages)
    deterministic_reply = build_verify_failure_reply(
        project_context,
        failed_verify_count,
    )
    if deterministic_reply:
        return {
            "reply": deterministic_reply,
            "inputs_used": {
                "project_context": project_context,
                "mcp_tools_metadata": list(mcp_tools_metadata),
                "chat_history_message_count": len(messages),
                "chat_history_included": False,
                "last_agent_message": last_agent_message,
                "mode": mode,
                "deterministic_short_circuit": "verify_ios_sdk_repeated_failure",
                "failed_verify_ios_sdk_count": failed_verify_count,
            },
        }

    if mode == "continue_integration":
        task_instruction = (
            "The SDK is not verified yet and the assistant did not ask a clarification question. "
            "Write the next user message that keeps the AppsFlyer iOS SDK installation moving forward."
        )
    else:
        task_instruction = (
            "The assistant asked a clarification question. "
            "Write the best user reply so the SDK installation can continue."
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SIMULATED_USER_SYSTEM_PROMPT),
        (
            "human",
            """User goal:
{user_goal}

Project context (JSON, refreshed from disk):
{project_context}

Available AppsFlyer MCP tools:
{mcp_tools}

Full IDE conversation history (user, assistant, tool outputs):
{chat_history}

Latest assistant message:
{last_agent_message}

Task:
{task_instruction}""",
        ),
    ])


    project_context_json = json.dumps(project_context, ensure_ascii=False, indent=2)
    mcp_tools_text = format_mcp_tools_context(mcp_tools_metadata)
    chat_history_text = serialize_messages_for_prompt(messages)

    chain = prompt | llm
    response = await chain.ainvoke({
        "user_goal": user_goal,
        "project_context": project_context_json,
        "mcp_tools": mcp_tools_text,
        "chat_history": chat_history_text,
        "last_agent_message": last_agent_message or "(no assistant text yet)",
        "task_instruction": task_instruction,
    })

    reply = _message_content_to_text(response)

    return {
        "reply": reply,
        "inputs_used": {
            "project_context": project_context,
            "mcp_tools_metadata": list(mcp_tools_metadata),
            "chat_history_message_count": len(messages),
            "chat_history_included": bool(chat_history_text.strip()),
            "last_agent_message": last_agent_message,
            "mode": mode,
        },
    }
