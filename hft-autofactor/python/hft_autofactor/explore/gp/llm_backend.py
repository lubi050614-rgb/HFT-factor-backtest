"""JSON completion transports for campaign planning, relay and review."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Protocol
import urllib.request


class PendingLLMResponseError(RuntimeError):
    """The relay is waiting for a human or external agent."""


def extract_json_object(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.I | re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        result = json.loads(text)
    except ValueError:
        start = text.find("{")
        if start < 0 or text.startswith("["):
            raise ValueError("expected a JSON object")
        result, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


class LLMBackend(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str, *, tag: str) -> dict: ...


def _complete_json_with_retry(raw_fn, system_prompt, user_prompt, max_retries=1):
    for attempt in range(max_retries + 1):
        try:
            return extract_json_object(raw_fn(system_prompt, user_prompt))
        except ValueError:
            if attempt == max_retries:
                raise
            user_prompt += "\nReturn ONLY valid JSON matching the requested schema."


class CodexCLIBackend:
    def __init__(self, workdir: Path | None = None, timeout_s: int = 180, codex_bin: str | None = None):
        self.workdir = workdir
        self.timeout_s = timeout_s
        self.binary = codex_bin or shutil.which("codex")
        if not self.binary:
            binary = "codex.exe" if os.name == "nt" else "codex"
            matches = (Path.home() / ".vscode/extensions").glob(f"openai.chatgpt-*/bin/*/{binary}")
            self.binary = max(matches, key=lambda p: p.stat().st_mtime, default=None)
        if not self.binary:
            raise RuntimeError("codex executable not found on PATH or in VS Code extensions")

    def _raw(self, system, user):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "response.txt"
            try:
                proc = subprocess.run([self.binary, "exec", "--sandbox", "read-only",
                    "--skip-git-repo-check", "-o", str(output), "-"], input=f"{system}\n\n{user}",
                    cwd=self.workdir, capture_output=True, encoding="utf-8", timeout=self.timeout_s)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f"cannot run codex: {exc}") from exc
            if proc.returncode:
                raise RuntimeError(f"codex exited with {proc.returncode}: {proc.stderr.strip()}")
            return output.read_text(encoding="utf-8")

    def complete_json(self, system_prompt, user_prompt, *, tag):
        return _complete_json_with_retry(self._raw, system_prompt, user_prompt)


class OpenAICompatBackend:
    def __init__(self, api_key=None, base_url=None, model=None, timeout_s=120):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    def _raw(self, system, user):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = dict(model=self.model, messages=[dict(role="system", content=system),
                                                dict(role="user", content=user)],
                    response_format={"type": "json_object"})
        request = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    def complete_json(self, system_prompt, user_prompt, *, tag):
        return _complete_json_with_retry(self._raw, system_prompt, user_prompt)


class FileRelayBackend:
    def __init__(self, relay_dir: Path):
        self.relay_dir = relay_dir

    def complete_json(self, system_prompt, user_prompt, *, tag):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag):
            raise ValueError("invalid relay tag")
        self.relay_dir.mkdir(parents=True, exist_ok=True)
        prompt = self.relay_dir / f"{tag}_prompt.md"
        response = self.relay_dir / f"{tag}_response.json"
        prompt.write_text(f"# System\n\n{system_prompt}\n\n# User\n\n{user_prompt}\n", encoding="utf-8")
        if not response.exists():
            raise PendingLLMResponseError(f"wrote prompt to {prompt}; provide JSON response at {response} and rerun")
        return extract_json_object(response.read_text(encoding="utf-8-sig"))


def build_llm_backend(kind: str, *, relay_dir: Path | None = None, workdir: Path | None = None,
                      model: str | None = None) -> LLMBackend:
    if kind == "codex":
        return CodexCLIBackend(workdir=workdir)
    if kind == "openai":
        return OpenAICompatBackend(model=model)
    if kind == "file" and relay_dir is not None:
        return FileRelayBackend(relay_dir)
    raise ValueError(f"invalid LLM backend {kind!r} or missing relay_dir")
