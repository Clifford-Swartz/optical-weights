"""Overnight sweep queue: sweeps wait as YAML files in ``configs/queue/`` and run in lexicographic order.

    python -m owc.queue add <sweep.yaml> [...]          # validate + enqueue (copy) one or more sweeps
    python -m owc.queue status [--runs-dir runs]        # pending sweeps with run counts, finished sweeps
    python -m owc.queue run [--max-hours H] [--runs-dir runs] [--no-report] [--out reports]

``add`` expands the sweep (catching config errors before the night starts) and copies it to
``configs/queue/<YYYYmmdd-HHMMSS>-<n>_<stem>.yaml``, so the queue is FIFO. To jump the queue, drop a file in by
hand with a smaller name (``00_smoke.yaml``).

``run`` takes the pending files in lexicographic order and runs each through ``python -m owc.runner`` in a
subprocess (a hard crash or leaked GPU memory then ends only that sweep's process). A sweep whose runs are all
DONE or ERROR moves to ``configs/queue/done/``; errored runs are listed in the report (re-add the file, or run
the runner on it, to retry them - the runner retries ERROR runs and resumes from checkpoints). A file that does
not parse moves to ``configs/queue/failed/`` with a ``.err`` note. No new run starts after ``--max-hours``
(the run in progress finishes; it is checkpointed anyway). Killing the queue at any point is safe: the next
``run`` resumes (DONE runs are skipped, ``ckpt.pt`` / ``compiled.pt`` are resumed). Afterwards ``owc.report``
writes the morning summary unless ``--no-report``. ``configs/queue/.lock`` keeps a second queue process out.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from owc import runner
from owc.utils import REPO_ROOT

QUEUE_DIR = REPO_ROOT / "configs" / "queue"
PathLike = Union[str, Path]


def pending(queue_dir: PathLike = QUEUE_DIR) -> list:
    """Queued sweep files in run order (lexicographic by file name)."""
    q = Path(queue_dir)
    if not q.exists():
        return []
    return sorted((p for p in q.iterdir() if p.is_file() and p.suffix in (".yaml", ".yml")),
                  key=lambda p: p.name)


def add(src: PathLike, queue_dir: PathLike = QUEUE_DIR, log: Callable = print) -> Path:
    """Validate ``src`` (load + expand) and copy it into the queue with a sortable time-stamp prefix."""
    src = Path(src)
    sw = runner.load_sweep(src)
    runs = runner.expand(sw, log=lambda *a, **k: None)
    q = Path(queue_dir)
    q.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    n = 0
    while True:
        dst = q / f"{stamp}-{n}_{src.stem}.yaml"
        if not dst.exists():
            break
        n += 1
    shutil.copyfile(src, dst)
    est = [runner.estimate_seconds(r.cfg) for r in runs]
    tot = sum(e for e in est if e is not None)
    log(f"queued {src} as {dst.name}: sweep '{sw.name}', {len(runs)} runs, ~{runner._fmt_seconds(tot)} "
        f"estimated compute")
    return dst


def sweep_progress(path: PathLike, runs_dir: PathLike) -> dict:
    """Run counts of one sweep file: total, done, error, partial, running, pending."""
    sw = runner.load_sweep(path)
    runs = runner.expand(sw, log=lambda *a, **k: None)
    counts = {"name": sw.name, "total": len(runs), "done": 0, "error": 0, "partial": 0, "running": 0,
              "pending": 0, "remaining_s": 0.0}
    for r in runs:
        st = runner.run_status(Path(runs_dir) / sw.name / r.hash)
        counts[st] = counts.get(st, 0) + 1
        if st != "done":
            counts["remaining_s"] += runner.estimate_seconds(r.cfg) or 0.0
    return counts


def status(queue_dir: PathLike = QUEUE_DIR, runs_dir: PathLike = "runs", log: Callable = print) -> list:
    q = Path(queue_dir)
    rows = []
    files = pending(q)
    log(f"queue {q}: {len(files)} pending sweep file(s)")
    for f in files:
        try:
            c = sweep_progress(f, runs_dir)
            rows.append({"file": f.name, **c})
            log(f"  {f.name:<44} {c['name']:<20} {c['done']:>4}/{c['total']:<4} done  {c['error']:>3} err  "
                f"{c['partial']:>3} partial  {c['running']:>2} running  ~{runner._fmt_seconds(c['remaining_s'])} left")
        except Exception as e:
            rows.append({"file": f.name, "error": f"{type(e).__name__}: {e}"})
            log(f"  {f.name:<44} INVALID: {type(e).__name__}: {e}")
    done = sorted((q / "done").glob("*.y*ml")) if (q / "done").exists() else []
    failed = sorted((q / "failed").glob("*.y*ml")) if (q / "failed").exists() else []
    log(f"finished sweeps: {len(done)}" + (f" (latest: {done[-1].name})" if done else ""))
    if failed:
        log(f"failed (unparseable) sweep files: {', '.join(p.name for p in failed)}")
    if (q / ".lock").exists() and runner.lock_alive(q / ".lock"):
        log("a queue process is running now (configs/queue/.lock)")
    return rows


def run_sweep_file(path: PathLike, runs_dir: PathLike, max_hours: Optional[float] = None,
                   data_dir: Optional[PathLike] = None, device: Optional[str] = None) -> int:
    """Run one sweep file through the runner in a subprocess (inherits stdout/stderr). Returns its exit code."""
    cmd = [sys.executable, "-m", "owc.runner", str(path), "--runs-dir", str(Path(runs_dir).resolve())]
    if max_hours is not None:
        cmd += ["--max-hours", f"{max(max_hours, 0.0):.6f}"]
    if data_dir is not None:
        cmd += ["--data-dir", str(data_dir)]
    if device is not None:
        cmd += ["--device", device]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)


def _move(path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / path.name
    if dst.exists():
        dst = dest_dir / f"{path.stem}.{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}{path.suffix}"
    shutil.move(str(path), str(dst))
    return dst


def run_queue(queue_dir: PathLike = QUEUE_DIR, runs_dir: PathLike = "runs", max_hours: Optional[float] = None,
              report: bool = True, out_dir: PathLike = REPO_ROOT / "reports", data_dir: Optional[PathLike] = None,
              device: Optional[str] = None) -> dict:
    """Process pending sweeps until the queue is empty or the time budget is used (see module docstring)."""
    q = Path(queue_dir)
    q.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    log = runner.RunLog(runs_dir / "queue.log", tag="queue")
    lock = q / ".lock"
    if not runner.acquire_lock(lock):
        log("another queue process holds configs/queue/.lock; exiting")
        return {"finished": [], "incomplete": [], "failed": [], "locked": True}
    t_end = time.time() + max_hours * 3600 if max_hours else None
    summary: dict = {"finished": [], "incomplete": [], "failed": [], "locked": False}
    try:
        attempted: set = set()
        while True:
            files = [f for f in pending(q) if f.name not in attempted]
            if not files:
                break
            if t_end is not None and time.time() >= t_end:
                log("time budget used; remaining sweeps stay queued")
                break
            f = files[0]
            attempted.add(f.name)
            try:
                before = sweep_progress(f, runs_dir)
            except Exception as e:
                dst = _move(f, q / "failed")
                dst.with_suffix(".err").write_text(f"{_dt.datetime.now().isoformat()} {type(e).__name__}: {e}\n")
                log(f"{f.name}: invalid sweep ({type(e).__name__}: {e}) -> failed/")
                summary["failed"].append(f.name)
                continue
            remaining = None if t_end is None else max(0.0, (t_end - time.time()) / 3600)
            log(f"{f.name}: sweep '{before['name']}', {before['done']}/{before['total']} done, "
                f"~{runner._fmt_seconds(before['remaining_s'])} estimated")
            rc = run_sweep_file(f, runs_dir, remaining, data_dir=data_dir, device=device)
            after = sweep_progress(f, runs_dir)
            log(f"{f.name}: runner exit {rc}; {after['done']} done, {after['error']} errors, "
                f"{after['partial'] + after['pending']} not finished, {after['running']} running elsewhere")
            if after["done"] + after["error"] == after["total"]:
                dst = _move(f, q / "done")
                log(f"{f.name}: complete -> done/{dst.name}")
                summary["finished"].append(f.name)
            else:
                summary["incomplete"].append(f.name)
                if t_end is not None and time.time() >= t_end:
                    log("time budget used; remaining sweeps stay queued")
                    break
    finally:
        runner.release_lock(lock)
    if report:
        try:
            from owc import report as _report

            _report.main(["--runs-dir", str(runs_dir), "--out", str(out_dir)])
        except Exception as e:
            log(f"report failed: {type(e).__name__}: {e}")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m owc.queue", description=__doc__.split("\n\n")[0])
    p.add_argument("--queue-dir", default=str(QUEUE_DIR))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="validate and enqueue sweep YAML file(s)")
    a.add_argument("files", nargs="+")
    s = sub.add_parser("status", help="show pending sweeps and progress")
    s.add_argument("--runs-dir", default="runs")
    r = sub.add_parser("run", help="run pending sweeps, then write the report")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument("--max-hours", type=float, default=None)
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--out", default=str(REPO_ROOT / "reports"))
    r.add_argument("--data-dir", default=None)
    r.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.cmd == "add":
        for f in args.files:
            add(f, args.queue_dir)
        return 0
    if args.cmd == "status":
        status(args.queue_dir, args.runs_dir)
        return 0
    res = run_queue(args.queue_dir, args.runs_dir, args.max_hours, report=not args.no_report, out_dir=args.out,
                    data_dir=args.data_dir, device=args.device)
    return 2 if res.get("locked") else 0


if __name__ == "__main__":
    sys.exit(main())
