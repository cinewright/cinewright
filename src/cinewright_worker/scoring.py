"""Scorers for the quality loop (#16): rate a job's candidates against its prompt, so the worker keeps the best one.

A scorer runs inside the worker process, like the engine adapter, and is standard library only on this side; a real
scorer (a local vision-language model) drives its own serving engine. The worker hands it every candidate of a job at
once, after the engine generated them all, so a scorer that loads a model loads it once per job.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

log = logging.getLogger("cinewright_worker")

CONFIG_NAME = "scorer.json"  # in <data dir>/engines/, written by the core (`Core._write_scorer_config`)


@dataclass(frozen=True)
class Candidate:
    """One generated candidate: its index in the job and its output files as (path, media type)."""

    index: int
    seed: int
    files: tuple[tuple[str, str], ...]


class ScorerError(Exception):
    """The scorer could not rate the candidates; the job fails with `code`."""

    def __init__(self, message: str, code: str = "scoring_failed") -> None:
        super().__init__(message)
        self.code = code


@runtime_checkable
class Scorer(Protocol):
    """Rates candidates against a prompt; higher is better."""

    name: str  # reported at registration (`WorkerRegistration.scorer`) and in the job's log events
    # Whether the scorer needs the GPU: the worker then has its engine free the model it holds before scoring.
    needs_gpu: bool

    def score(self, prompt: str, candidates: Sequence[Candidate]) -> list[float]:
        """One score per candidate, in their order, each from 0 (does not match the prompt) to 1 (matches it fully)."""

    def likeness(self, references: Sequence[tuple[str, str]], candidates: Sequence[tuple[str, str]]) -> list[float]:
        """One score per candidate image (path, media type), in their order, each from 0 (another subject) to 1 (the same
        subject as the reference images): a likeness check of a cast entry (#14)."""


def best(scores: Sequence[float]) -> int:
    """The index of the highest score; the earliest candidate wins a tie, so the same scores keep the same candidate."""
    if not scores:
        raise ValueError("no scores to choose from")
    return max(range(len(scores)), key=lambda index: (scores[index], -index))


class MockScorer:
    """Stands in for a vision-language model with the mock engine: a candidate's score comes from its files' bytes.

    Deterministic (the same bytes score the same) and needs no GPU; it does not look at the prompt.
    """

    name = "mock-scorer"
    needs_gpu = False

    def score(self, prompt: str, candidates: Sequence[Candidate]) -> list[float]:
        scores = []
        for candidate in candidates:
            digest = hashlib.sha256()
            for path, _media_type in candidate.files:
                with open(path, "rb") as file:
                    digest.update(file.read())
            scores.append(int.from_bytes(digest.digest()[:4], "big") / 2**32)
        return scores

    def likeness(self, references: Sequence[tuple[str, str]], candidates: Sequence[tuple[str, str]]) -> list[float]:
        """1 for a candidate with the bytes of a reference image, else a value below 0.9 from its bytes."""
        known = set()
        for path, _media_type in references:
            with open(path, "rb") as file:
                known.add(hashlib.sha256(file.read()).digest())
        scores = []
        for path, _media_type in candidates:
            with open(path, "rb") as file:
                digest = hashlib.sha256(file.read()).digest()
            scores.append(1.0 if digest in known else int.from_bytes(digest[:4], "big") / 2**32 * 0.9)
        return scores


# ---------------------------------------------------------------------- llama.cpp

IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
VIDEO_FRAMES = 3  # frames of a clip the model sees: near its start, middle and end
SERVER_START_TIMEOUT_S = 600.0  # loading the model (and the first CUDA initialisation) can take minutes
REQUEST_TIMEOUT_S = 300.0
LIKENESS_INSTRUCTION = (
    "The first {count} image(s) show one subject: a person, character, animal, product or place. "
    "Does the last image show this same subject? Judge identity only: face and build, hair, clothes, colours and "
    "markings; ignore pose, angle, framing, light and background. "
    "Answer with one digit from 0 (another subject) to 9 (unmistakably the same) and nothing else."
)
INSTRUCTION = (
    'You check whether generated media matches its prompt. Prompt: "{prompt}"\n'
    "How well do the image(s) match the prompt (subject, details, style, composition)? "
    "Answer with one digit from 0 (not at all) to 9 (perfectly) and nothing else."
)
_DURATION = re.compile(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def rating(response: dict[str, Any]) -> float:
    """A score from 0 to 1 from a chat completion: the expected rating over the digits' probabilities when the server
    returns them (finer than the one digit, so candidates rarely tie), else the digit the model answered.

    The scale is 0 to 9, one digit: Qwen's tokenizer splits numbers into digits, so the first token of "10" would read as 1.
    """
    choice = response["choices"][0]
    tokens = ((choice.get("logprobs") or {}).get("content") or [])[:1]
    if tokens:
        weights: dict[int, float] = {}
        for candidate in tokens[0].get("top_logprobs") or []:
            text = str(candidate.get("token", "")).strip()
            if len(text) == 1 and text.isdigit():
                weights[int(text)] = weights.get(int(text), 0.0) + math.exp(float(candidate["logprob"]))
        total = sum(weights.values())
        if total > 0:
            return sum(value * weight for value, weight in weights.items()) / total / 9
    text = str((choice.get("message") or {}).get("content") or "")
    match = re.fullmatch(r"\s*(\d)\D*", text)
    if match is None:
        raise ScorerError(f"The vision-language model answered {text[:80]!r} instead of a rating from 0 to 9.")
    return int(match.group(1)) / 9


class LlamaCppScorer:
    """Rates candidates with a vision-language model on llama.cpp's server (#16).

    Per job it starts `llama-server` with the model and its vision projector on a free loopback port, asks one chat
    completion per candidate (its image, or `VIDEO_FRAMES` frames of a clip taken with ffmpeg) for a rating from 0 to 9
    with the model's thinking turned off, and stops the server again, so the model holds the GPU only while it scores.
    """

    needs_gpu = True

    def __init__(
        self,
        name: str,
        server: Sequence[str],
        model: str,
        mmproj: str,
        *,
        ffmpeg: str | None = None,
        log_dir: str | None = None,
        start_timeout: float = SERVER_START_TIMEOUT_S,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    ) -> None:
        self.name = name
        self.server = list(server)
        self.model = model
        self.mmproj = mmproj
        self.ffmpeg = ffmpeg
        self.log_dir = log_dir
        self.start_timeout = start_timeout
        self._popen = popen
        # The worker's proxies point at a port nobody listens on; the server is on loopback, so no proxy at all.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def from_config(cls, path: str, log_dir: str | None = None) -> LlamaCppScorer | None:
        """The scorer the core configured in `path` (`scorer.json`), or None when there is none or it is incomplete."""
        try:
            with open(path, encoding="utf-8") as file:
                config = json.load(file)
            server, model, mmproj, name = config["server"], config["model"], config["mmproj"], config["name"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not all(isinstance(value, str) and value for value in (server, model, mmproj, name)):
            return None
        if not all(os.path.isfile(value) for value in (server, model, mmproj)):
            log.warning("The configured scorer %s misses a file; candidates cannot be scored.", name)
            return None
        ffmpeg = config.get("ffmpeg") if isinstance(config.get("ffmpeg"), str) else None
        return cls(name, [server], model, mmproj, ffmpeg=ffmpeg, log_dir=log_dir)

    def score(self, prompt: str, candidates: Sequence[Candidate]) -> list[float]:
        with tempfile.TemporaryDirectory(prefix="cinewright-score-") as work:
            images = [self._images(candidate, work) for candidate in candidates]
            text = INSTRUCTION.format(prompt=prompt.replace('"', "'"))
            return self._serve(work, lambda port: [self._ask(port, paths, text) for paths in images])

    def likeness(self, references: Sequence[tuple[str, str]], candidates: Sequence[tuple[str, str]]) -> list[float]:
        refs = [(path, media_type) for path, media_type in references if media_type in IMAGE_TYPES]
        if not refs:
            raise ScorerError("The entry has no reference image to compare with.", code="scoring_unsupported")
        if any(media_type not in IMAGE_TYPES for _, media_type in candidates):
            raise ScorerError("A likeness check rates images only.", code="scoring_unsupported")
        text = LIKENESS_INSTRUCTION.format(count=len(refs))
        with tempfile.TemporaryDirectory(prefix="cinewright-likeness-") as work:
            return self._serve(work, lambda port: [self._ask(port, [*refs, candidate], text) for candidate in candidates])

    def _serve(self, work: str, ask: Callable[[int], list[float]]) -> list[float]:
        """Run `ask` with a llama.cpp server on a free port, started for it and stopped after."""
        port = free_port()
        process = self._start(port, work)
        try:
            self._wait_ready(port, process)
            return ask(port)
        finally:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(10)

    # ------------------------------------------------------------------ internals

    def _images(self, candidate: Candidate, work: str) -> list[tuple[str, str]]:
        """The images the model sees for a candidate, as (path, media type)."""
        images = [(path, media_type) for path, media_type in candidate.files if media_type in IMAGE_TYPES]
        if images:
            return images
        videos = [path for path, media_type in candidate.files if media_type.startswith("video/")]
        if not videos:
            raise ScorerError("A candidate has neither an image nor a clip, so it cannot be scored.", code="scoring_unsupported")
        return self._frames(videos[0], os.path.join(work, f"candidate-{candidate.index + 1}"))

    def _frames(self, video: str, prefix: str) -> list[tuple[str, str]]:
        if not self.ffmpeg:
            raise ScorerError("No ffmpeg is available to take frames of the clip, so it cannot be scored.", code="scoring_unsupported")
        probe = subprocess.run(  # noqa: S603 - the pinned ffmpeg the core named, an argument list, no shell
            [self.ffmpeg, "-hide_banner", "-i", video], capture_output=True, text=True, timeout=60, check=False
        )
        match = _DURATION.search(probe.stderr)
        duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3)) if match else 0.0
        frames = []
        for index in range(VIDEO_FRAMES):
            at = duration * (index + 0.5) / VIDEO_FRAMES
            path = f"{prefix}-{index + 1}.png"
            command = [self.ffmpeg, "-v", "error", "-y", "-ss", f"{at:.3f}", "-i", video, "-frames:v", "1", path]
            subprocess.run(command, capture_output=True, timeout=60, check=False)  # noqa: S603 - as above
            if os.path.isfile(path):
                frames.append((path, "image/png"))
        if not frames:
            raise ScorerError("ffmpeg could not take a frame of the clip, so it cannot be scored.")
        return frames

    def _start(self, port: int, work: str) -> subprocess.Popen[bytes]:
        command = [
            *self.server,
            "--model", self.model,
            "--mmproj", self.mmproj,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--n-gpu-layers", "999",
            "--ctx-size", "8192",
            "--reasoning", "off",
            "--parallel", "1",
        ]  # fmt: skip
        log_path = os.path.join(self.log_dir or work, "llama-server.log")
        with open(log_path, "ab") as log_file:
            return self._popen(command, stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT)

    def _wait_ready(self, port: int, process: subprocess.Popen[bytes]) -> None:
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise ScorerError(f"llama.cpp's server stopped while loading the model (exit code {process.returncode}).")
            try:
                with self._opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as answer:
                    if answer.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        raise ScorerError(f"llama.cpp's server did not load the model within {self.start_timeout:.0f} s.")

    def _ask(self, port: int, images: Sequence[tuple[str, str]], text: str) -> float:
        content: list[dict[str, Any]] = []
        for path, media_type in images:
            with open(path, "rb") as file:
                data = base64.b64encode(file.read()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}})
        content.append({"type": "text", "text": text})
        body = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 3,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 20,
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=REQUEST_TIMEOUT_S) as answer:
                return rating(json.load(answer))
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
            raise ScorerError(f"llama.cpp's server did not rate a candidate: {exc}") from exc
