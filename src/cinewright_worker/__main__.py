"""python -m cinewright_worker --engine ENGINE [--engine-root PATH] [--once] [--stop-on-stdin-eof]

`ENGINE` is an id of the adapter table (`cinewright_worker.engines.ADAPTERS`); `--engine-root` is the folder of
the engine's installation, for engines that need one. `--wan2gp-root` is the former name of `--engine-root`.

The core starts worker processes itself and passes `CINEWRIGHT_ENROLLMENT_TOKEN` (required) and
`CINEWRIGHT_CORE_URL` (default http://127.0.0.1:8737) in the environment. It adds `--stop-on-stdin-eof`
and closes the worker's standard input to ask it to stop; without the flag, standard input is ignored.

`--engine mock` stands in for Wan2GP: it registers as engine `wan2gp` serving the Wan2GP model types
of the bundled registry, because registry bindings name only real engines. It needs no GPU and is
meant for tests and development; its outputs record engine version `mock-1` in their provenance. It scores
quality-loop candidates (#16) with `scoring.MockScorer`; other engines with the vision-language model the core configured in
`<data dir>/engines/scorer.json` (`scoring.LlamaCppScorer`), if any.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading

from cinewright_worker.client import WorkerClient
from cinewright_worker.engines import ADAPTERS
from cinewright_worker.loop import CORE_URL_ENV, DEFAULT_CORE_URL, ENROLLMENT_TOKEN_ENV, WorkerLoop
from cinewright_worker.scoring import CONFIG_NAME, LlamaCppScorer, MockScorer, Scorer


def data_dir() -> str:
    """Cinewright's data directory: `CINEWRIGHT_HOME`, else the platform default (see ARCHITECTURE.md)."""
    override = os.environ.get("CINEWRIGHT_HOME")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "Cinewright")
    xdg = os.environ.get("XDG_DATA_HOME", "")
    base = xdg if os.path.isabs(xdg) else os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "cinewright")


def watch_stdin(stop: threading.Event) -> None:
    """Set `stop` once standard input reaches end of file: the core's supervisor closes it to stop the worker.

    The supervisor's pipe moves to a private, non-inheritable descriptor and standard input becomes the null
    device. On Windows a pending read on a pipe blocks every other request on it, including the GetFileType
    call each child process makes on its inherited standard input at start, so engine subprocesses must not
    inherit the pipe. A missing or unusable standard input counts as closed.
    """
    try:
        fd = os.dup(sys.stdin.fileno())
        null = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(null, sys.stdin.fileno())
        finally:
            os.close(null)
    except (AttributeError, OSError, ValueError):
        fd = None
    threading.Thread(target=_stop_at_eof, args=(fd, stop), daemon=True, name="cinewright-stdin").start()


def _stop_at_eof(fd: int | None, stop: threading.Event) -> None:
    try:
        while fd is not None and os.read(fd, 4096):  # the raw descriptor: no buffered-reader lock at exit
            pass
    except OSError:
        pass
    logging.getLogger("cinewright_worker").info("Standard input closed; stopping.")
    stop.set()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cinewright_worker", description="Cinewright worker: pulls jobs from the core and runs them on one engine."
    )
    parser.add_argument("--engine", choices=sorted(ADAPTERS), required=True)
    parser.add_argument(
        "--engine-root",
        "--wan2gp-root",
        dest="engine_root",
        help="folder of the engine's installation (required by engines that need one, such as wan2gp)",
    )
    parser.add_argument("--once", action="store_true", help="exit after one job")
    parser.add_argument(
        "--stop-on-stdin-eof",
        action="store_true",
        help="stop when standard input reaches end of file; the core starts its worker with this and closes the input to stop it",
    )
    args = parser.parse_args(argv)
    spec = ADAPTERS[args.engine]
    if spec.needs_root and not args.engine_root:
        parser.error(f"--engine-root is required with --engine {args.engine}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Taken out of the environment so engine code and its child processes never see it.
    token = os.environ.pop(ENROLLMENT_TOKEN_ENV, "")
    if not token:
        logging.getLogger("cinewright_worker").error("%s is not set; the core passes it to the workers it starts.", ENROLLMENT_TOKEN_ENV)
        return 2

    adapter = spec.build(args.engine_root, data_dir())
    # The scorer is the quality loop's own adapter layer (#16): the mock's, or the vision-language model the core set up.
    scorer: Scorer | None
    if args.engine == "mock":
        scorer = MockScorer()
    else:
        home = data_dir()
        scorer = LlamaCppScorer.from_config(os.path.join(home, "engines", CONFIG_NAME), log_dir=os.path.join(home, "logs"))

    stop = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)
    if args.stop_on_stdin_eof:
        watch_stdin(stop)

    client = WorkerClient(os.environ.get(CORE_URL_ENV) or DEFAULT_CORE_URL)
    return WorkerLoop(adapter, client, token, stop_event=stop, once=args.once, scorer=scorer).run()


if __name__ == "__main__":
    raise SystemExit(main())
