"""Legacy static handler replaced by simulated_user_agent.py + sdk_integration_graph.py."""

from typing import Any, List, Optional


def handle_detected_question(chat_history: List[Any]) -> Optional[str]:
    raise RuntimeError(
        "history_event_handler is deprecated. "
        "Use simulated_user_agent.generate_simulated_user_reply via sdk_integration_graph."
    )
