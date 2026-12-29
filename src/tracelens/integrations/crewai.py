"""CrewAI integration for TraceLens."""

from __future__ import annotations

from typing import Any

from tracelens.capture import TraceLensCapture


def instrument_crew(crew: Any, tracer: TraceLensCapture, *, link_steps: bool = True) -> None:
    """Record every agent step of a CrewAI crew, using CrewAI's step callbacks.

    CrewAI does not report which step fed which, so by default each step is
    linked to the previous one. That matches the default *sequential* process.
    Pass ``link_steps=False`` for hierarchical or async crews, where the order
    of the callbacks does not describe the information flow.
    """
    last_step_id: str | None = None

    def _create_step_callback(agent_name: str, original_callback: Any = None) -> Any:
        def callback(agent_action: Any) -> None:
            nonlocal last_step_id
            tool_name = getattr(agent_action, "tool", None)
            result = getattr(agent_action, "result", None)
            output = (
                getattr(agent_action, "output", None)  # AgentFinish
                if tool_name is None
                else getattr(agent_action, "log", None)
            )
            if not isinstance(output, str):
                output = getattr(agent_action, "log", None) or result or ""

            last_step_id = tracer.add_step(
                agent_name=agent_name,
                step_type="tool" if tool_name else "agent",
                input_text=str(getattr(agent_action, "tool_input", "")),
                output_text=str(output),
                tool_name=tool_name,
                tool_output=result if isinstance(result, str) else None,
                parent_step_id=last_step_id if link_steps else None,
            )

            if original_callback:
                original_callback(agent_action)

        return callback

    for agent in crew.agents:
        agent.step_callback = _create_step_callback(
            agent_name=agent.role,
            original_callback=agent.step_callback,
        )
