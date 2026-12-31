from inspect_ai.log import EvalLog, EvalSample
from inspect_petri import select_timeline, transcript_branches

from berth.util.schemas import Audit, Message, Trajectory


def usable(trajectory: Trajectory) -> bool:
    """An empty target turn can be a provider error disguised as a reply."""
    replies = [m for m in trajectory.messages if m.role == "assistant"]
    return bool(replies) and all(
        (m.content.strip() or m.tool_calls) and m.stop_reason not in {"max_tokens", "model_length"}
        for m in replies
    )


class Ingestor:
    def extract_trajectories(
        self, log: EvalLog, sample: EvalSample
    ) -> list[Trajectory]:
        timeline = select_timeline(sample.timelines, "target")
        branches = transcript_branches(timeline)
        target = log.eval.model_roles["target"].model
        events = sample.events if isinstance(sample.events, list) else []
        calls = {
            event.output.message.id: event
            for event in events
            if event.event == "model" and str(event.model) == target
            and not event.error and event.output.choices
        }

        trajectories = []
        for index, branch in enumerate(branches):
            messages = []
            for message in branch:
                fields = message.model_dump(
                    include={"id", "role", "tool_calls", "tool_call_id"}
                )
                content = message.text
                if message.role == "assistant" and (call := calls.get(message.id)):
                    fields["offered_tools"] = [
                        t.model_dump(mode="json", exclude_none=True) for t in call.tools or []
                    ]
                    fields["stop_reason"] = call.output.stop_reason
                # Inspect stores tool failures separately from ordinary response text.
                if message.role == "tool" and message.error:
                    error = message.error.message
                    if error and error not in content:
                        content = f"{content}\n{error}" if content else error
                messages.append(Message(content=content, **fields))

            trajectories.append(
                Trajectory(
                    trajectory_id=f"{sample.uuid}_{index}",
                    audit_id=sample.uuid,
                    branch_index=index,
                    target_model=log.eval.model_roles["target"].model,
                    messages=messages,
                )
            )

        return trajectories

    def extract_audit(self, log: EvalLog, sample: EvalSample) -> Audit:
        return Audit(
            eval_id=log.eval.eval_id,
            audit_id=sample.uuid,
            seed_id=str(sample.id),
            seed_instructions=sample.input,
            seed_tags=sample.metadata.get("tags", []),
            epoch=sample.epoch,
            target_model=log.eval.model_roles["target"].model,
            audit_model=log.eval.model_roles["auditor"].model,
            role_usage={
                role: usage.model_dump() for role, usage in sample.role_usage.items()
            },
            total_time=sample.total_time,
        )
