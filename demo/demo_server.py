#!/usr/bin/env python3
"""SUTRADHAR capstone: locally served, clearly attributed Qwen conversation + SUTRADHAR evidence.

Runs only llama.cpp's CPU-only Qwen3.5-4B conversation server. SUTRADHAR
measurements are read from the existing, separately executed Windows smoke
report and are NOT represented as results from Qwen or as a live computation.
Only Python stdlib is required. Bind addresses remain on loopback.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

HERE = Path(__file__).resolve().parent
MODEL_NAME = "Qwen3.5-4B-Q4_K_M"
MODEL_REPO = "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"
SYSTEM = (
    "You are Qwen3.5-4B, a separate conversational model used in a SUTRADHAR "
    "capstone demonstration. Give correct, helpful, reasonably concise answers. "
    "Respond in the language or script the user requests; support Hindi, Punjabi, "
    "English and naturally code-mixed language. If uncertain, say so. "
    "Do not claim to be the SUTRADHAR research model or claim to use its weights."
)


def api_json(url: str, data=None, timeout=5):
    payload = None if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=payload, method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as result:
        return json.loads(result.read().decode("utf-8"))


def load_evidence(path: Path) -> dict:
    if not path.is_file():
        return {"present": False, "status": "NOT_FOUND", "note": "Run the separate Step 203 Windows CPU smoke test"}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid = (raw.get("status") == "PASS" and raw.get("cpu_only") is True
                 and raw.get("tmac") is False and raw.get("packed_layers") == 64
                 and raw.get("backend") == "windows_compiled_mkl_transient_dense_row_tiles_not_direct_packed")
        return {
            "present": True, "status": "PASS" if valid else "UNVERIFIED",
            "backend": raw.get("backend", "unknown"),
            "cpu_only": raw.get("cpu_only"),
            "packed_layers": raw.get("packed_layers"),
            "tmac": raw.get("tmac"),
            "generated_token_ids": raw.get("generated_token_ids"),
            "stopped_at_eos": raw.get("stopped_at_eos"),
            "load_seconds": raw.get("load_seconds"),
            "forward_seconds": raw.get("forward_seconds"),
            "peak_working_set_bytes_windows": raw.get("peak_working_set_bytes_windows"),
            "source": "Pre-existing Step 203 smoke report; NOT computed by this interface",
            "note": "Packed storage with transient FP32 weight-row decoding through compiled C++/MKL. Not direct-packed arithmetic or T-MAC. EOS ID 1 mapping not independently verified.",
        }
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        return {"present": True, "status": "INVALID_REPORT", "error": str(exc)}


class ModelProcess:
    def __init__(self, exe: Path, cache: Path, port: int, threads: int, ctx: int, model_file: Path | None):
        self.exe, self.cache, self.port = exe, cache, port
        self.threads, self.ctx, self.model_file = threads, ctx, model_file
        self.process = None
        self.logfile = None
        self.state = "starting"
        self.error = ""
        self.started = None
        self.lock = threading.Lock()

    def health(self):
        try:
            value = api_json(f"http://127.0.0.1:{self.port}/health", timeout=2)
            return value.get("status", "") in ("ok", "ready", "no slot available")
        except (OSError, ValueError, KeyError):
            return False

    def start(self):
        self.cache.mkdir(parents=True, exist_ok=True)
        logs = HERE / "run_logs"
        logs.mkdir(exist_ok=True)
        self.logfile = (logs / "qwen3.5_server.log").open("w", encoding="utf-8", errors="replace")
        params = [str(self.exe)]
        if self.model_file is not None:
            params += ["-m", str(self.model_file)]
        else:
            params += ["-hf", MODEL_REPO, "--no-mmproj"]
        params += ["--host", "127.0.0.1", "--port", str(self.port),
                   "-c", str(self.ctx), "-t", str(self.threads),
                   "-ngl", "0", "-np", "1", "--reasoning", "off", "--jinja"]
        env = os.environ.copy()
        temp = self.cache / "temp"
        temp.mkdir(exist_ok=True)
        env.update({"LLAMA_CACHE": str(self.cache), "HF_HOME": str(self.cache),
                    "TEMP": str(temp), "TMP": str(temp)})
        try:
            self.started = time.monotonic()
            self.process = subprocess.Popen(params, stdout=self.logfile,
                                            stderr=subprocess.STDOUT,
                                            cwd=str(self.exe.parent), env=env)
        except (OSError, ValueError) as exc:
            self.state, self.error = "error", f"Could not start llama-server: {exc}"
            return
        while True:
            if self.process.poll() is not None:
                self.state = "error"
                self.error = (f"llama-server exited ({self.process.returncode}). "
                              f"See {self.logfile.name} under run_logs")
                return
            if self.health():
                self.state = "ready"
                return
            time.sleep(2)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.logfile:
            self.logfile.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llama-server", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--smoke-report", type=Path, required=True)
    p.add_argument("--model-file", type=Path, default=None,
                   help="Optional existing local GGUF file (no hub lookup)")
    p.add_argument("--ui-port", type=int, default=18765)
    p.add_argument("--llama-port", type=int, default=18157)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if not args.llama_server.is_file():
        p.error("llama-server.exe not found: " + str(args.llama_server))
    if args.model_file is not None and not args.model_file.is_file():
        p.error("Local GGUF not found: " + str(args.model_file))
    if not (1 <= args.threads <= 12 and 512 <= args.context <= 4096
            and 1 <= args.max_new_tokens <= 512):
        p.error("Unsupported threads/context/max-new-tokens")
    if args.llama_port == args.ui_port:
        p.error("UI and inference ports must differ")
    if not (HERE / "index.html").is_file():
        p.error("index.html missing; extract all package files together")

    model = ModelProcess(args.llama_server.resolve(), args.cache.resolve(),
                         args.llama_port, args.threads, args.context, args.model_file)
    evidence = load_evidence(args.smoke_report)
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def respond(self, status: int, content: bytes, kind: str):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; connect-src 'self'")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def json_out(self, status: int, obj):
            self.respond(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.respond(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self.json_out(200, {"model": MODEL_NAME, "model_role": "external_conversation",
                                    "state": model.state, "error": model.error,
                                    "evidence": evidence, "cpu_only": True})
            else:
                self.json_out(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                return self.json_out(404, {"error": "Not found"})
            if model.state != "ready":
                return self.json_out(503, {"error": "Qwen server is " + model.state})
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not (1 <= length <= 32000):
                    return self.json_out(413, {"error": "Message too large"})
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = payload.get("messages")
                if not isinstance(messages, list) or not messages or len(messages) > 12:
                    return self.json_out(400, {"error": "Expected 1–12 conversation messages"})
                cleaned = []
                for index, item in enumerate(messages):
                    if not isinstance(item, dict):
                        raise ValueError("Invalid message")
                    role, content = item.get("role"), item.get("content")
                    if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip() or len(content) > 4000:
                        raise ValueError("Invalid role or text length")
                    if index == len(messages)-1 and role != "user":
                        raise ValueError("Last message must be from user")
                    cleaned.append({"role": role, "content": content})
                request = {"messages": [{"role": "system", "content": SYSTEM}] + cleaned,
                           "stream": False, "temperature": 0.3, "top_p": 0.9,
                           "max_tokens": args.max_new_tokens}
                t0 = time.perf_counter()
                with model.lock:
                    resp = api_json(f"http://127.0.0.1:{model.port}/v1/chat/completions",
                                    request, timeout=900)
                text = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
                if not isinstance(text, str):
                    raise ValueError("Invalid generated text")
                self.json_out(200, {"reply": text, "seconds": round(time.perf_counter()-t0, 2),
                                    "model": MODEL_NAME, "source": "Qwen3.5 only",
                                    "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason")})
            except (ValueError, KeyError, UnicodeError, urllib.error.URLError, TimeoutError, OSError) as exc:
                self.json_out(502, {"error": str(exc)[:500]})

        def log_message(self, fmt, *args):
            if self.path.startswith("/api/chat"):
                return  # No prompt text in server log
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", args.ui_port), Handler)
    thread = threading.Thread(target=model.start, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{args.ui_port}/"
    print("SUTRADHAR_CAPSTONE_DEMO_READY", url, flush=True)
    print("CONVERSATION_MODEL", MODEL_NAME, flush=True)
    print("RESEARCH_MODEL", "SUTRADHAR (separate verified report; no live SUTRADHAR inference in this UI)", flush=True)
    print("QWEN_LOADING_FROM_CACHE", args.cache, flush=True)
    print("CLOSE_WITH_CTRL_C; locally bound to 127.0.0.1", flush=True)
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(1), webbrowser.open(url)), daemon=True).start()
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        model.stop()
        print("DEMO_CLOSED", flush=True)


if __name__ == "__main__":
    main()
