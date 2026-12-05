"""python -m cinewright_worker --engine mock|wan2gp [--wan2gp-root PATH] [--once] [--stop-on-stdin-eof]

The core starts worker processes itself and passes `CINEWRIGHT_ENROLLMENT_TOKEN` (required) and
`CINEWRIGHT_CORE_URL` (default http://127.0.0.1:8737) in the environment. It adds `--stop-on-stdin-eof`
and closes the worker's standard input to ask it to stop; without the flag, standard input is ignored.

`--engine mock` stands in for Wan2GP: it registers as engine `wan2gp` serving the Wan2GP model types
of the bundled registry, because registry bindings name only real engines. It needs no GPU and is
meant for tests and development; its outputs record engine version `mock-1` in their provenance. It scores
quality-loop candidates (#16) with `scoring.MockScorer`; the Wan2GP worker scores none yet.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading

from cinewright_worker.client import WorkerClient
from cinewright_worker.loop import CORE_URL_ENV, DEFAULT_CORE_URL, ENROLLMENT_TOKEN_ENV, WorkerLoop
from cinewright_worker.scoring import MockScorer, Scorer

# Wan2GP model types bound in the bundled registry (src/cinewright/registry/models/*.yaml).
MOCK_STAND_IN_MODELS = (
    "z_image",
    "t2v_2_2",
    "i2v_2_2",
    "ti2v_2_2",
    "longcat_video",
    "qwen_image_edit_plus2_20B",
    "flux2_klein_4b",
    "ltx2_22B_distilled",
    "ltx2_22B_distilled_gguf_q4_k_m",
    "ltx2_22B_distilled_gguf_q6_k",
    "ltx2_22B_distilled_gguf_q8_0",
)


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
    parser.add_argument("--engine", choices=("mock", "wan2gp"), required=True)
    parser.add_argument("--wan2gp-root", help="path of the Wan2GP checkout (required with --engine wan2gp)")
    parser.add_argument("--once", action="store_true", help="exit after one job")
    parser.add_argument(
        "--stop-on-stdin-eof",
        action="store_true",
        help="stop when standard input reaches end of file; the core starts its worker with this and closes the input to stop it",
    )
    args = parser.parse_args(argv)
    if args.engine == "wan2gp" and not args.wan2gp_root:
        parser.error("--wan2gp-root is required with --engine wan2gp")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Taken out of the environment so engine code and its child processes never see it.
    token = os.environ.pop(ENROLLMENT_TOKEN_ENV, "")
    if not token:
        logging.getLogger("cinewright_worker").error("%s is not set; the core passes it to the workers it starts.", ENROLLMENT_TOKEN_ENV)
        return 2

    scorer: Scorer | None = None
    if args.engine == "wan2gp":
        from cinewright_worker.engines.wan2gp import Wan2GPAdapter

        adapter = Wan2GPAdapter(root=args.wan2gp_root, data_dir=data_dir())
    else:
        from cinewright_worker.engines.mock import MockAdapter

        adapter = MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp")
        scorer = MockScorer()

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
