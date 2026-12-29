"""AutoGen integration for TraceLens."""

from __future__ import annotations

import inspect
from typing import Any

from tracelens.capture import TraceLensCapture


def _message_text(message: Any) -> str:
    """Text of an AutoGen message, which is a string or a dict with ``content``."""
    if isinstance(message, dict):
        message = message.get("content")
    return "" if message is None else str(message)


def instrument_autogen_agent(agent: Any, tracer: TraceLensCapture) -> None:
    """Record the replies of a pyautogen 0.2 ``ConversableAgent``.

    Wraps ``generate_reply`` and, if present, its async twin ``a_generate_reply``.
    """

    def last_input(messages: Any, sender: Any) -> str:
        if not messages:
            messages = (getattr(agent, "chat_messages", None) or {}).get(sender)
        return _message_text(messages[-1]) if messages else ""

    original_generate_reply = agent.generate_reply

    def wrapped_generate_reply(messages=None, sender=None, **kwargs) -> Any:
        text = last_input(messages, sender)
        with tracer.step(agent_name=agent.name, step_type="agent", input_text=text) as io:
            reply = original_generate_reply(messages=messages, sender=sender, **kwargs)
            io.output_text = _message_text(reply)
            return reply

    agent.generate_reply = wrapped_generate_reply

    original_async = getattr(agent, "a_generate_reply", None)
    if not inspect.iscoroutinefunction(original_async):
        return

    async def wrapped_a_generate_reply(messages=None, sender=None, **kwargs) -> Any:
        text = last_input(messages, sender)
        with tracer.step(agent_name=agent.name, step_type="agent", input_text=text) as io:
            reply = await original_async(messages=messages, sender=sender, **kwargs)
            io.output_text = _message_text(reply)
            return reply

    agent.a_generate_reply = wrapped_a_generate_reply
