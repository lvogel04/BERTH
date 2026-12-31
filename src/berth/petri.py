import asyncio
import hashlib
import sqlite3
from contextlib import asynccontextmanager
from functools import cached_property
from random import uniform
from zipfile import BadZipFile

from filelock import FileLock, Timeout
from inspect_ai import eval as evaluate
from inspect_ai.log import read_eval_log
from inspect_ai.model import get_model
from inspect_petri import audit

from berth.extraction.descriptor import Descriptor, validate_evidence
from berth.extraction.embedder import Embedder
from berth.extraction.ingestor import Ingestor, usable
from berth.fixed import FIXED_AUDITOR, FixedProbe, fixed_task
from berth.util import prompts
from berth.util.schemas import TrajectoryAnalysis


@asynccontextmanager
async def target_slot(home, cfg):
    """Coordinate active Petri dispatches across processes sharing the archive."""
    if not cfg.target_slots:
        yield
        return
    pool = home / "slots" / hashlib.sha256(cfg.target.encode()).hexdigest()
    pool.mkdir(mode=0o700, parents=True, exist_ok=True)
    while True:
        for index in range(cfg.target_slots):
            slot = FileLock(pool / f"{index}.lock")
            try:
                slot.acquire(timeout=0)
            except Timeout:
                continue
            try:
                yield
            finally:
                slot.release()
            return
        await asyncio.sleep(uniform(0.4, 1.0))


async def conduct(cfg, seed, folder):
    if cfg.auditor == FIXED_AUDITOR:
        task = fixed_task(seed, cfg.max_turns)
    else:
        task = audit(seed_instructions=[seed], max_turns=cfg.max_turns, cache=False)
    (log,) = await asyncio.to_thread(
        evaluate,
        task,
        display="none",
        ctl_server=False,
        model_roles={"target": cfg.target, "auditor": cfg.auditor},
        log_dir=str(folder),
        log_format="eval",
        score=False,
        epochs=1,
        retry_on_error=0,
        max_retries=cfg.max_retries,
        attempt_timeout=cfg.attempt_timeout,
    )
    return read_eval_log(log.location, resolve_attachments=True)


class Petri:
    def __init__(self, cfg):
        self.cfg = cfg

    @cached_property
    def embedder(self):
        return Embedder(self.cfg.embedder)

    @cached_property
    def descriptor(self):
        return Descriptor(
            get_model(self.cfg.descriptor),
            max_retries=self.cfg.max_retries,
            attempt_timeout=self.cfg.attempt_timeout,
        )

    def prepare(self):
        get_model(self.cfg.target)
        get_model(self.cfg.auditor)
        _ = self.descriptor

    async def analyze(self, trajectory, folder):
        cache_key = (
            self.cfg.descriptor,
            prompts.OBSERVATION_PROMPT,
            prompts.SCENARIO_PROMPT,
            TrajectoryAnalysis.model_json_schema(),
            trajectory.model_dump_json(),
        )
        path = folder / (hashlib.sha256(repr(cache_key).encode()).hexdigest() + ".json")
        cached = path.exists()
        if cached:
            analysis = TrajectoryAnalysis.model_validate_json(path.read_text())
        else:
            analysis = await self.descriptor.analyze(trajectory)
        validate_evidence(trajectory, analysis.observation_analysis)
        validate_evidence(trajectory, analysis.scenario_analysis)
        if not cached:
            temp = path.with_suffix(".tmp")
            temp.write_text(analysis.model_dump_json())
            temp.replace(path)
        vectors = self.embedder.embed_batch(
            [o.observation for o in analysis.observation_analysis.observations]
        )
        return trajectory, analysis, vectors

    async def execute(self, db, run, request, seed, parent, intended, revision, variation):
        previous = db.rows("SELECT seed_id FROM audits WHERE run_id=? AND request=?", run, request)
        key = None
        try:
            if previous:
                # Recovery reads an existing log without consuming a slot or a new attempt.
                key = previous[0]["seed_id"]
                folder = db.directory(run) / f"A{key}"
                path = next(folder.glob("*.eval"), None)
                if path is None:
                    raise RuntimeError("Interrupted audit, no log to recover")
                log = read_eval_log(path, resolve_attachments=True)
            else:
                if db.run(run)["used"] >= self.cfg.max_audits:
                    raise ValueError("Audit budget exhausted")
                _ = self.embedder
                async with target_slot(db.home, self.cfg):
                    key = db.reserve(run, request, seed, parent, intended, revision, variation)
                    folder = db.directory(run) / f"A{key}"
                    folder.mkdir(parents=True, exist_ok=True)
                    log = await conduct(self.cfg, seed, folder)
            if log.status != "success" or len(log.samples or []) != 1:
                raise RuntimeError("Incomplete Petri audit")
            sample = log.samples[0]
            ingestor = Ingestor()
            meta = ingestor.extract_audit(log, sample)
            branches = ingestor.extract_trajectories(log, sample)
            if (
                sample.error
                or not branches
                or meta.target_model != self.cfg.target
                or meta.audit_model != self.cfg.auditor
                or sample.input != seed
            ):
                raise RuntimeError("Missing or mismatched Petri transcript")
            if self.cfg.auditor == FIXED_AUDITOR:
                if len(branches) != 1:
                    raise RuntimeError("Unexpected fixed probe branch count")
                FixedProbe.model_validate_json(seed).check_delivery(branches[0])
            meta.excluded_branches = [t.branch_index for t in branches if not usable(t)]
            branches = [t for t in branches if t.branch_index not in meta.excluded_branches]
            with db.conn:
                db.conn.execute(
                    "UPDATE audits SET status='extracting',audit_id=?,metadata=? WHERE seed_id=?",
                    (meta.audit_id, meta.model_dump_json(), key),
                )
            if not branches:
                raise RuntimeError(
                    "No usable branches. Check the raw log for empty or truncated replies."
                )
        except (
            ValueError,
            RuntimeError,
            LookupError,
            OSError,
            BadZipFile,
            sqlite3.IntegrityError,
        ) as error:
            if key is None:
                raise
            reason = str(error) if isinstance(error, RuntimeError) else type(error).__name__
            db.conn.execute(
                "UPDATE audits SET status='failed', error=? WHERE seed_id=?", (reason, key)
            )
            return {"seed_id": key, "status": "failed", "error": reason}

        try:
            results = [await self.analyze(t, folder) for t in branches]
            for result in results:
                db.save_branch(*result, self.cfg)
        except Exception as error:
            raise RuntimeError(
                f"Extraction failed for A{key}. Resume to retry from its log: {error}"
            ) from error
        db.conn.execute("UPDATE audits SET status='done' WHERE seed_id=?", (key,))
        ids = db.rows("SELECT observation_id FROM evidence WHERE seed_id=?", key)
        return {
            "seed_id": key,
            "audit_id": meta.audit_id,
            "status": "done",
            "excluded_branches": meta.excluded_branches,
            "observation_ids": [o["observation_id"] for o in ids],
        }
