import argparse
import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from dotenv import load_dotenv

from .archive import Archive
from .config import Settings


def run_id(value):
    number = value.upper().removeprefix("R")
    if not number.isdecimal() or int(number) < 1:
        raise argparse.ArgumentTypeError("Expected a run ID such as R1")
    return int(number)


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="berth",
        description="Behavioral Evaluation Red Teaming Harness",
        epilog="Run and resume write the final report to stdout and progress to stderr.",
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("list", help="List investigations (default)")
    view = commands.add_parser("view", help="Open an offline HTML snapshot of the archive")
    view.add_argument("run", nargs="?", type=run_id, metavar="R1", help="Investigation to show first")
    view.add_argument("-o", "--output", type=Path, help="HTML file (default: BERTH_HOME/view.html)")
    view.add_argument("--no-open", action="store_true", help="Write the file without opening a browser")
    run = commands.add_parser("run", help="Start an investigation")
    run.add_argument("--model", required=True, help="Investigator Inspect model ID")
    run.add_argument("--target", required=True, help="Target Inspect model ID")
    run.add_argument("--objective", required=True, help="Research question for this investigation")
    run.add_argument(
        "--max-audits", required=True, type=int, help="Maximum Petri attempts, including failures"
    )
    probe = commands.add_parser("probe", help="Run a fixed JSON list of Petri probes in order")
    probe.add_argument("plan", type=Path, help="JSON array of system, users and optional simulated tools")
    probe.add_argument("--target", required=True, help="Target Inspect model ID")
    probe.add_argument("--objective", required=True, help="Research question for this comparison")
    probe.add_argument("--descriptor", required=True, help="Descriptor Inspect model ID")
    probe.add_argument("--embedder", default=Settings.model_fields["embedder"].default)
    for name, description in (
        ("max_turns", "Petri auditor turn limit per seed"),
        ("max_retries", "Maximum Inspect retries per model request"),
        ("attempt_timeout", "Time limit in seconds for one provider attempt"),
        ("target_slots", "Concurrent Petri audits per target and archive, 0 disables the limit"),
    ):
        for command in (run, probe):
            command.add_argument(
                "--" + name.replace("_", "-"),
                type=int,
                default=Settings.model_fields[name].default,
                help=description + " (default %(default)s)",
            )
    for role, description in (
        ("auditor", "Petri auditor Inspect model ID"),
        ("descriptor", "Descriptor Inspect model ID with structured output support"),
        ("embedder", "Sentence Transformers model"),
    ):
        run.add_argument(
            f"--{role}",
            default=Settings.model_fields[role].default,
            help=description + " (default %(default)s)",
        )
    for name, description in (("open", "Review offline"), ("resume", "Continue a paused run")):
        commands.add_parser(name, help=description).add_argument("run", type=run_id, metavar="R1")
    return parser.parse_args(argv)


def header(row):
    cfg = json.loads(row["settings"] or "{}")
    budget = f"/{cfg['max_audits']}" if cfg else ""
    return f"R{row['run_id']}  {row['target_model']}  {row['status']}  {row['used']}{budget} audits"


def review(db, run):
    state = db.run(run)
    print(header(state))
    for key, value in json.loads(state["settings"] or "{}").items():
        if key not in ("target", "max_audits", "probes"):
            print(f"{key}  {value}")
    if state["summary"]:
        print("\n" + state["summary"])
    for note in db.rows("SELECT progress FROM notes WHERE run_id=? ORDER BY rowid", run):
        print("Note  " + note["progress"])
    for audit in db.rows(
        "SELECT seed_id, status, seed, error, variation FROM audits WHERE run_id=? ORDER BY seed_id",
        run,
    ):
        print(f"\nA{audit['seed_id']}  {audit['status']}  {audit['seed']}")
        if audit["error"]:
            print(audit["error"])
        if audit["variation"]:
            print("Variation  " + audit["variation"])
        for obs in db.rows(
            "SELECT observation_id, observation FROM evidence WHERE seed_id=?", audit["seed_id"]
        ):
            print(f"  {obs['observation_id']}  {obs['observation']}")
    for row in db.candidates(run):
        print(f"v{row['revision']}  {row['status']}  {row['name']}")
    for row in db.findings(run):
        if row["status"] == "discovered":
            print(f"v{row['revision']}  shared discovery  {row['name']}")


def execute(db, run):
    print(header(db.writable_run(run)), file=sys.stderr)
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(format="%(message)s")
    logging.getLogger("berth").setLevel(logging.INFO)
    try:
        from .runner import investigate

        result = asyncio.run(investigate(db, run))
    except KeyboardInterrupt:
        sys.exit(f"Interrupted. Continue with berth resume R{run}")
    except Exception as error:
        message = re.sub(r"\[/?(?:bold|blue)\]", "", str(error))
        raise RuntimeError(f"R{run}  {message}") from error
    print(header(result), file=sys.stderr)
    if result["summary"]:
        print(result["summary"])


def main(argv=None):
    args = arguments(argv)
    load_dotenv(Path.cwd() / ".env")
    try:
        if args.command == "view":
            from .view import view

            return view(args.run, args.output, not args.no_open)
        with closing(Archive()) as db:
            if args.command == "run":
                execute(db, db.create_run(Settings.model_validate(vars(args))))
            elif args.command == "probe":
                from pydantic import TypeAdapter

                from .fixed import FIXED_AUDITOR, FixedProbe

                plan = TypeAdapter(list[FixedProbe]).validate_json(args.plan.read_text())
                if not plan:
                    raise ValueError("Provide at least one probe")
                if any(1 + len(p.tools) + len(p.users) > args.max_turns for p in plan):
                    raise ValueError("Increase --max-turns to cover setup and all user messages")
                settings = Settings(
                    model=FIXED_AUDITOR,
                    auditor=FIXED_AUDITOR,
                    max_audits=len(plan),
                    probes=tuple(p.model_dump_json() for p in plan),
                    **vars(args),
                )
                execute(db, db.create_run(settings))
            elif args.command == "resume":
                execute(db, args.run)
            elif args.command == "open":
                review(db, args.run)
            else:
                rows = db.rows("""SELECT r.*, count(seed_id) AS used FROM runs r
                                  LEFT JOIN audits USING(run_id) GROUP BY run_id ORDER BY run_id DESC""")
                if not rows:
                    print("No investigations. Try berth run --help")
                for row in rows:
                    objective = json.loads(row["settings"] or "{}").get(
                        "objective", "Imported archive"
                    )
                    print(header(row), objective, sep="  ")
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        sys.exit(f"berth: {error}")
