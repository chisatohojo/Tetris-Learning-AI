"""Run or adopt the Windows study, verify its records, then publish the reports."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from time import sleep

import psutil

from .phase21 import ROOT, load, save
from .q_memory import run_lock

REPORTS = [f"docs/phase{phase}-report.md" for phase in (23, 24, 25, 26)]


def command(*arguments, capture=False):
    return subprocess.run(arguments, cwd=ROOT, check=True, capture_output=capture, text=capture,
                          encoding="utf-8" if capture else None).stdout


def wait_for_coordinator(pid):
    try:
        coordinator = psutil.Process(pid)
        if "falling_blocks.q_study" not in coordinator.cmdline():
            raise ValueError(f"Process {pid} is not the study coordinator")
    except psutil.NoSuchProcess:
        return
    while coordinator.is_running():
        sleep(45)


def check_ledger(output):
    result = load(output / "analysis/done.json")
    if result["placements"] != {"short": 15_000_000, "long": 40_000_000} or result["runs"] != 30:
        raise ValueError("Incomplete or unexpected experiment ledger")
    if result["reserved_independent_seed_count_used"] != 0 or result["new_replays"] <= 0:
        raise ValueError("Unexpected replay or holdout accounting")
    selection = load(output / "long-selection.json")
    manifest = load(output / "manifest.json")
    from .q_study import location
    for factor in "ABCD":
        for seed in manifest["settings"]["roots"]:
            for long in (False, True) if factor in selection["selected"] else (False,):
                if factor == "A" and not long:
                    continue
                folder = location(output, (factor, seed), long)
                training = load(folder / "done.json")
                evaluation = load(folder / "evaluation/done.json")
                budget, updates = (5_000_000, 1_247_500) if long else (1_000_000, 247_500)
                if training["placements"] != budget or training["updates"] != updates or not evaluation["episodes"]:
                    raise ValueError(f"Incomplete training or evaluation: {factor}, {seed}, {long}")
                with (folder / "evaluation/episodes.csv").open(newline="", encoding="utf-8") as stream:
                    episodes = list(csv.DictReader(stream))
                first = manifest["protocol"]["seeds"]["final"][0]
                for point in evaluation["evaluated"]:
                    for split, settings in manifest["protocol"]["conditions"].items():
                        seeds = sorted(int(r["seed"]) for r in episodes
                                       if r["condition"] == split and int(r["placements"]) == point)
                        if seeds != list(range(first, first + settings["episodes"])):
                            raise ValueError(f"Unexpected benchmark panel: {factor}, {seed}, {point}, {split}")
                if len(episodes) != evaluation["episodes"]:
                    raise ValueError(f"Unexpected benchmark count: {factor}, {seed}, {long}")
    return result


def publish(output):
    report_files = [*REPORTS, "README.md"]
    git = lambda *args: command("git", *args, capture=True).strip()
    if git("branch", "--show-current") != "main" or git("diff", "--cached", "--name-only"):
        raise RuntimeError("Publishing requires main with an empty staged index")
    changed_readme = git("status", "--porcelain", "--", "README.md")
    if changed_readme:
        raise RuntimeError("README has unrelated edits")
    command(sys.executable, "-m", "pip", "check")
    completed = command(sys.executable, "-m", "pytest", "-q", capture=True)
    (output / "pytest.log").write_text(completed, encoding="utf-8")
    print(completed, flush=True)
    tests = re.search(r"\b(\d+) passed\b", completed)
    if not tests or int(tests[1]) < 53:
        raise RuntimeError("Required tests did not all pass")
    command(sys.executable, "-m", "falling_blocks.q_study_report", "--output", str(output), "--tests", tests[1])

    readme = ROOT / "README.md"
    with readme.open(encoding="utf-8") as stream:
        content = stream.read()
    marker = "- [Phase 2.3〜2.6 実験プロトコル](docs/phase23-26-protocol.md)"
    links = "\n".join(f"- [Phase 2.{phase - 20} 研究結果](docs/phase{phase}-report.md)"
                      for phase in (23, 24, 25, 26))
    if content.count(marker) != 1:
        raise RuntimeError("README study section was changed")
    if links not in content:
        readme.write_text(content.replace(marker, f"{marker}\n{links}"), encoding="utf-8")

    for path in REPORTS:
        data = (ROOT / path).read_text(encoding="utf-8")
        if re.search(r"(?i)([A-Z]:\\Users\\|github_pat_|ghp_[A-Za-z0-9]{20,}|^-----BEGIN .*PRIVATE KEY-----)",
                     data, re.MULTILINE):
            raise RuntimeError(f"Non-public data in {path}")
    if not (ROOT / "THIRD_PARTY_NOTICES.md").is_file():
        raise RuntimeError("Third-party notices are missing")
    command("git", "add", "--", *report_files)
    command("git", "diff", "--cached", "--check")
    staged = set(git("diff", "--cached", "--name-only").splitlines())
    if staged and not staged <= set(report_files):
        raise RuntimeError("Unexpected files in the staged index")
    if staged:
        command("git", "commit", "-m", "Report measured results for Phases 2.3 through 2.6")
    head = git("rev-parse", "HEAD")
    for attempt in range(3):
        try:
            command("git", "push", "origin", "main")
            if git("ls-remote", "origin", "refs/heads/main").split()[0] != head:
                raise RuntimeError("GitHub main does not match local main")
            break
        except (subprocess.CalledProcessError, RuntimeError, IndexError):
            if attempt == 2:
                raise
            sleep(30 * (attempt + 1))
    save(output / "delivery.json", {"commit": head, "pushed": True, "tests_passed": int(tests[1])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase23-26")
    parser.add_argument("--adopt", type=int, help="PID of an already running study coordinator")
    args = parser.parse_args()
    output = args.output.resolve()
    with run_lock(output / "delivery"):
        completed = output / "delivery.json"
        if completed.exists():
            print(load(completed), flush=True)
            return
        status = output / "delivery/status.json"
        try:
            save(status, {"state": "experiment", "adopted_pid": args.adopt})
            if args.adopt:
                wait_for_coordinator(args.adopt)
            if not (output / "analysis/done.json").exists():
                command(sys.executable, "-u", "-m", "falling_blocks.q_study", "all", "--output", str(output))
            check_ledger(output)
            save(status, {"state": "test-and-publish"})
            publish(output)
            save(status, {"state": "complete", **load(completed)})
        except Exception as error:
            save(status, {"state": "failed", "error": str(error)})
            raise


if __name__ == "__main__":
    main()
