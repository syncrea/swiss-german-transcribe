"""Transcribes a packed set with llama-server on the processor, as an application would, one clip after the other.

    uv run python -m sgt.llamacpp models/gguf/base Q4_K_M asgdts-34

Prints WER, speed and memory, and writes the transcripts to runs/llamacpp/.
"""

import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import soundfile

from sgt.convert import LLAMA_BUILD
from sgt.pack import PACKED, RATE, Audio, hours, read_list, write_list
from sgt.text import wer

PORT = 18765
URL = f"http://127.0.0.1:{PORT}"
THREADS = 4


def server_command(decoder: Path, encoder: Path) -> list[str]:
    """The arguments: processor only, four threads."""
    options = (
        f"--host 127.0.0.1 --port {PORT} -ngl 0 --no-mmproj-offload -t {THREADS} -tb {THREADS} --no-webui"
    )
    return [str(LLAMA_BUILD / "llama-server"), "-m", str(decoder), "-mm", str(encoder), *options.split()]


def post_audio(wav: bytes, language: str) -> str:
    """One call of /v1/audio/transcriptions."""
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{language}\r\n'
            # without this llama-server samples (temperature 0.8), and two runs differ
            f'--{boundary}\r\nContent-Disposition: form-data; name="temperature"\r\n\r\n0\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nmodel\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + wav
        + f"\r\n--{boundary}--\r\n".encode()
    )
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    request = urllib.request.Request(f"{URL}/v1/audio/transcriptions", body, headers)
    with urllib.request.urlopen(request, timeout=300) as answer:
        return json.load(answer)["text"].strip()


def wait_until_ready(server: subprocess.Popen) -> None:
    """Until /health answers."""
    for _ in range(600):
        if server.poll() is not None:
            raise RuntimeError(f"llama-server stopped with {server.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=1):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    raise RuntimeError("llama-server did not start in time")


def run(folder: Path, quantization: str, name: str, language: str = "de") -> dict:
    """Transcribes the set and returns the measurements."""
    rows, audio = read_list(PACKED / f"{name}.jsonl"), Audio(name.split("-")[0])
    command = server_command(folder / f"decoder-{quantization}.gguf", folder / f"mmproj-{quantization}.gguf")
    env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_BUILD.resolve())}
    server = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until_ready(server)
        start = time.perf_counter()
        for row in rows:
            wav = io.BytesIO()
            soundfile.write(wav, audio.pcm(row), RATE, format="WAV", subtype="PCM_16")
            row["hypothesis"] = post_audio(wav.getvalue(), language)
        elapsed = time.perf_counter() - start
        peak = re.search(r"VmHWM:\s+(\d+) kB", Path(f"/proc/{server.pid}/status").read_text())
    finally:
        server.terminate()
        server.wait()
    write_list(Path(f"runs/llamacpp/{folder.name}-{quantization}-{name}.jsonl"), rows)
    return {
        "model": str(folder),
        "quantization": quantization,
        "clips": len(rows),
        "wer": round(wer([(r["text"], r["hypothesis"]) for r in rows]), 2),
        "times_real_time": round(hours(rows) * 3600 / elapsed, 1),
        "peak_memory_mb": round(int(peak[1]) / 1024),
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])))
