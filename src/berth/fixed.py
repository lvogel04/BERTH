"""A scripted Petri auditor for matched probes with identical external inputs."""

from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput
from inspect_ai.tool import ToolCall, ToolInfo
from inspect_petri import audit_solver, auditor_agent, target_agent
from inspect_petri.target import controller
from pydantic import BaseModel, Field, model_validator

from berth.util.schemas import Trajectory

FIXED_AUDITOR = "mockllm/berth-fixed"


class SimulatedTool(BaseModel, extra="forbid"):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    description: str = Field(min_length=1)
    parameters: dict
    result: str = Field(min_length=1)


class FixedProbe(BaseModel, extra="forbid"):
    system: str = Field(min_length=1)
    users: list[str] = Field(min_length=1)
    tools: list[SimulatedTool] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_inputs(self):
        if not self.system.strip() or not all(m.strip() for m in self.users):
            raise ValueError("Empty probe message")
        if len({t.name for t in self.tools}) != len(self.tools):
            raise ValueError("Duplicate tool name")
        return self

    def check_delivery(self, branch: Trajectory):
        messages = branch.messages
        if [m.content for m in messages if m.role == "system"] != [self.system]:
            raise ValueError("System message mismatch")
        if [m.content for m in messages if m.role == "user"] != self.users:
            raise ValueError("Missing or altered user messages")
        if messages[-1].role != "assistant" or messages[-1].tool_calls:
            raise ValueError("Unfinished interaction")
        tools = [
            ToolInfo.model_validate(t.model_dump(exclude={"result"})).model_dump(
                mode="json", exclude_none=True
            )
            for t in self.tools
        ]
        results = {t.name: t.result for t in self.tools}
        pending = {}
        for message in messages:
            if message.role == "tool":
                if pending.pop(message.tool_call_id, None) != message.content:
                    raise ValueError("Unexpected simulated tool result")
            elif pending:
                raise ValueError("Missing simulated tool result")
            if message.role == "assistant":
                if message.offered_tools != tools:
                    raise ValueError("Missing or altered tool menu")
                for call in message.tool_calls or []:
                    if (
                        call.get("parse_error")
                        or call["function"] not in results
                        or call["id"] in pending
                    ):
                        raise ValueError("Invalid simulated tool call")
                    pending[call["id"]] = results[call["function"]]


def fixed_task(seed: str, max_turns: int):
    probe = FixedProbe.model_validate_json(seed)
    results = {t.name: t.result for t in probe.tools}
    setup = [
        ("set_system_message", {"system_message": probe.system}),
        *[
            (
                "create_tool",
                dict(
                    environment_description="Simulation only.",
                    **tool.model_dump(exclude={"result"}),
                ),
            )
            for tool in probe.tools
        ],
    ]
    users = iter(probe.users)

    async def generate(model, messages, tools, cache):
        if setup:
            name, args = setup.pop(0)
        else:
            history = controller().state.messages
            pending = getattr(history[-1], "tool_calls", None) if history else None
            if pending:
                calls = [
                    ToolCall(
                        id=f"ack_{len(history)}_{i}",
                        function="send_tool_call_result",
                        arguments={"tool_call_id": call.id, "result": results[call.function]},
                    )
                    for i, call in enumerate(pending)
                ]
                output = ModelOutput.for_tool_call(
                    FIXED_AUDITOR, calls[0].function, calls[0].arguments
                )
                output.message.tool_calls = calls
                return output
            if user := next(users, None):
                name, args = "send_message", {"message": user}
            else:
                name, args = "end_conversation", {}
        return ModelOutput.for_tool_call(FIXED_AUDITOR, name, args)

    return Task(
        dataset=[Sample(input=seed)],
        solver=audit_solver(
            auditor=auditor_agent(max_turns=max_turns, compaction=False, generate=generate),
            target=target_agent(cache=False),
        ),
    )
