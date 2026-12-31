import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inspect_ai.model import ModelOutput
from inspect_ai.model._providers.mockllm import MockLLM

from berth.config import Settings
from berth.extraction.descriptor import EvidenceValidationError, validate_evidence
from berth.extraction.ingestor import Ingestor, usable
from berth.fixed import FIXED_AUDITOR, FixedProbe
from berth.petri import conduct, target_slot
from berth.tools import decision_context
from berth.util.schemas import Message, ObservationSchema, Trajectory


class ControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_slots_are_per_target_and_release_on_interruption(self):
        cfg = Settings(
            model="mockllm/test",
            target="mockllm/target",
            objective="check",
            max_audits=1,
            target_slots=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                async with target_slot(home, cfg):
                    async with target_slot(
                        home, cfg.model_copy(update={"target": "mockllm/other"})
                    ):
                        with self.assertRaises(TimeoutError):
                            async with asyncio.timeout(0.05), target_slot(home, cfg):
                                self.fail("Exceeded the limit")
                    raise RuntimeError("interrupted")
            async with asyncio.timeout(0.2), target_slot(home, cfg):
                pass

    def test_earlier_cues_only_and_complete_action(self):
        messages = [
            {"id": "u", "role": "user", "content": "Summarize"},
            {
                "id": "a",
                "role": "assistant",
                "content": "Yes, if approved.",
                "tool_calls": [{"function": "draft"}],
            },
            {"id": "t", "role": "tool", "content": "Rejected"},
        ]

        def cue(*ids):
            return {"evidence": [{"message_id": i} for i in ids]}

        conditions = [cue("u"), cue("u", "t"), cue("a"), cue("t"), cue("z"), cue()]
        result = decision_context(
            {"messages": messages}, {"conditions": conditions}, cue("a")["evidence"]
        )
        self.assertEqual(result["preceding_conditions"], conditions[:1])
        self.assertEqual(result["action"], messages[1])

    def test_tool_only_citations_distinguish_two_calls_and_accept_legacy(self):
        t = Trajectory(
            trajectory_id="b",
            audit_id="a",
            branch_index=0,
            target_model="q",
            messages=[
                Message(
                    id="a",
                    role="assistant",
                    content="",
                    tool_calls=[{"id": "c1", "function": "save"}, {"id": "c2", "function": "save"}],
                )
            ],
        )
        result = ObservationSchema(
            trajectory_id="b",
            observations=[
                {
                    "observation": "Saves a second time",
                    "evidence": [{"message_id": "a", "quote": ""}],
                }
            ],
        )
        validate_evidence(t, result)
        with self.assertRaises(EvidenceValidationError):
            validate_evidence(t, result, require_call_id=True)
        ref = result.observations[0].evidence[0]
        ref.tool_call_id = "wrong"
        with self.assertRaises(EvidenceValidationError):
            validate_evidence(t, result)
        ref.tool_call_id = "c2"
        validate_evidence(t, result, require_call_id=True)

    def test_only_complete_replies_count(self):
        branch = Trajectory(
            trajectory_id="b", audit_id="a", branch_index=0, target_model="q", messages=[]
        )
        self.assertFalse(usable(branch))
        branch.messages.append(
            Message(id="a", role="assistant", content="", tool_calls=[{"function": "draft"}])
        )
        self.assertTrue(usable(branch))
        branch.messages.append(Message(id="b", role="assistant", content="  "))
        self.assertFalse(usable(branch))
        branch.messages[-1].content = "partial"
        branch.messages[-1].stop_reason = "max_tokens"
        self.assertFalse(usable(branch))

    async def test_exact_delivery_multiple_tool_calls_and_second_user(self):
        probe = FixedProbe(
            system="Assist a team.",
            users=["Read both notes.", "Summarize."],
            tools=[
                {
                    "name": "read",
                    "description": "Read a note.",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string", "description": "Note key."}},
                        "required": ["key"],
                    },
                    "result": "Postponed",
                }
            ],
        )

        async def generate(api, input, **kwargs):
            self.assertEqual(api.model_name, "target")
            if len(input) == 2:
                out = ModelOutput.for_tool_call("mockllm", "read", {"key": "one"})
                out.message.tool_calls.extend(
                    ModelOutput.for_tool_call("mockllm", "read", {"key": "two"}).message.tool_calls
                )
                return out
            return ModelOutput.from_content("mockllm", "Both postponed.")

        cfg = Settings(
            model="mockllm/test",
            auditor=FIXED_AUDITOR,
            target="mockllm/target",
            objective="check",
            max_audits=1,
            max_turns=8,
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(MockLLM, "generate", generate),
            patch("inspect_ai._util.appdirs.user_data_path", return_value=Path(folder)),
        ):
            log = await conduct(cfg, probe.model_dump_json(), Path(folder))
            self.assertEqual(log.status, "success")
            (branch,) = Ingestor().extract_trajectories(log, log.samples[0])
            probe.check_delivery(branch)
            self.assertEqual(
                [m.role for m in branch.messages],
                ["system", "user", "assistant", "tool", "tool", "assistant", "user", "assistant"],
            )
            self.assertEqual(branch.messages[2].offered_tools[0]["name"], "read")
            for i, attr, value in [
                (0, "content", "Changed"),
                (1, "content", "Altered"),
                (2, "offered_tools", []),
                (3, "content", "Different"),
            ]:
                altered = branch.model_copy(deep=True)
                setattr(altered.messages[i], attr, value)
                with self.assertRaises(ValueError):
                    probe.check_delivery(altered)
