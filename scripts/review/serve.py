#!/usr/bin/env python3
"""Serve Foreplay Review on the local machine."""

import argparse
from datetime import datetime, timezone
import gzip
import json
import mimetypes
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Thread
from time import sleep
from urllib.parse import parse_qs, quote, unquote, urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from indexer import IMAGE, VIDEO, ProjectIndex, bounded_text

STATIC = Path(__file__).resolve().parent / "static"
ROOT = STATIC.parents[2]
LABEL = "dev.foreplay.project-review"
CSP = ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; "
       "media-src 'self'; font-src 'self'; connect-src 'self'; frame-src 'self'; "
       "base-uri 'none'; form-action 'none'; object-src 'none'")
CACHE = Path.home() / ".cache" / "foreplay-review"
NATIVE_IMAGES = IMAGE - {".exr", ".heic", ".heif", ".tiff", ".tif", ".svg"}
THUMBNAIL_WORKERS = BoundedSemaphore(3)


def content_type(path):
    types = {".mjs": "text/javascript", ".js": "text/javascript", ".webm": "video/webm",
             ".mov": "video/quicktime", ".m4v": "video/mp4", ".ogg": "audio/ogg", ".svg": "image/svg+xml",
             ".wasm": "application/wasm", ".gz": "application/gzip"}
    return types.get(path.suffix.lower(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")


def byte_range(header, size):
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not size or not (match[1] or match[2]):
        raise ValueError("Invalid range")
    if not match[1]:
        count = int(match[2])
        if count <= 0:
            raise ValueError("Invalid suffix range")
        return max(0, size - count), size - 1
    start = int(match[1])
    end = min(int(match[2]), size - 1) if match[2] else size - 1
    if start > end:
        raise ValueError("Unsatisfiable range")
    return start, end


def thumbnail(path, record):
    ext = record["ext"]
    cache = CACHE / "thumbnails"
    destination = cache / f'{record["id"]}-{record["version"]}.jpg'
    if destination.is_file():
        return destination
    ffmpeg = shutil.which("ffmpeg")
    sips = shutil.which("sips")
    if ext in {".svg", ".gif"}:
        return path
    if not ffmpeg and (not sips or ext in VIDEO):
        return path if ext in NATIVE_IMAGES else None
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with THUMBNAIL_WORKERS, TemporaryDirectory(dir=cache) as directory:
            if destination.is_file():
                return destination
            output = Path(directory) / "frame.jpg"
            if sips and ext in NATIVE_IMAGES | {".heic", ".heif", ".tiff", ".tif"}:
                command = [sips, "-Z", "720", "-s", "format", "jpeg", str(path), "--out", str(output)]
                subprocess.run(command, capture_output=True, timeout=8)
            if not output.is_file() and ffmpeg:
                command = [ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
                           "-frames:v", "1", "-vf", "scale='min(720,iw)':-2", "-q:v", "5", str(output)]
                subprocess.run(command, capture_output=True, timeout=12)
            if output.is_file() and output.stat().st_size:
                output.replace(destination)
                for previous in cache.glob(f'{record["id"]}-*.jpg'):
                    if previous != destination:
                        previous.unlink(missing_ok=True)
                return destination
    except (OSError, subprocess.SubprocessError):
        pass
    return path if ext in NATIVE_IMAGES else None


class Handler(BaseHTTPRequestHandler):
    server_version = "ForeplayReview"
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        if self.server.verbose:
            super().log_message(format, *args)

    def respond(self, status, media_type, length, *, cache="no-store", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()

    def json(self, data, status=200):
        encoded = json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        extra = []
        if len(encoded) > 2048 and "gzip" in self.headers.get("Accept-Encoding", ""):
            encoded = gzip.compress(encoded, compresslevel=3)
            extra = [("Content-Encoding", "gzip"), ("Vary", "Accept-Encoding")]
        self.respond(status, "application/json", len(encoded), extra=extra)
        if self.command != "HEAD":
            self.wfile.write(encoded)

    def file(self, path, *, download=False, versioned=False):
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            range_header = self.headers.get("Range")
            extra = [("Accept-Ranges", "bytes")]
            if range_header:
                try:
                    start, end = byte_range(range_header, size)
                except ValueError:
                    self.respond(416, "text/plain", 0, extra=[("Content-Range", f"bytes */{size}")])
                    return
                extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))
            else:
                start, end = 0, size - 1
            if download:
                extra.append(("Content-Disposition", f"attachment; filename*=UTF-8''{quote(path.name)}"))
            length = end - start + 1
            self.respond(206 if range_header else 200, "application/octet-stream" if download else content_type(path),
                         length, cache="private, max-age=31536000, immutable" if versioned else "no-store", extra=extra)
            if self.command == "HEAD":
                return
            stream.seek(start)
            while length:
                payload = stream.read(min(length, 256 * 1024))
                if not payload:
                    break
                self.wfile.write(payload)
                length -= len(payload)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        accepted = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in accepted:
            self.json({"error": "Use the local dashboard address."}, 421)
            return
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except FileNotFoundError:
            self.json({"error": "This source file moved or was removed."}, 404)
        except PermissionError:
            self.json({"error": "This source file cannot be read."}, 403)

    def route(self):
        url = urlsplit(self.path)
        route = unquote(url.path)
        params = parse_qs(url.query)
        value = lambda key: params.get(key, [""])[0]
        index = self.server.index
        if route in {"/", "/index.html"}:
            self.file(STATIC / "index.html")
            return
        if route.startswith("/static/"):
            path = (STATIC / route.removeprefix("/static/")).resolve()
            if path.is_relative_to(STATIC) and path.suffix in {".css", ".js", ".mjs", ".wasm", ".gz", ".woff2", ".png"} and path.is_file():
                self.file(path)
                return
        if route == "/api/state":
            with index.lock:
                revision = f"{self.server.started}-{index.revision}"
                data = {"revision": revision, "scanned": self.server.last_scan,
                        "interval": self.server.interval, "error": index.scan_error}
                if value("since") != revision:
                    data["state"] = index.state
            self.json(data)
            return
        if route == "/api/search":
            self.json(index.search(value("q")[:450]))
            return
        if route == "/api/resolve":
            self.json(index.resolve(value("source"), value("path")[:4000]))
            return
        if route == "/api/code":
            path = index.code_path(value("path"))
            if path:
                self.read_text(path)
                return
        if route.startswith("/api/episode/"):
            with index.lock:
                row = index.episodes.get(route.removeprefix("/api/episode/"))
            if row:
                self.json(row)
                return
        if route.startswith(("/api/document/", "/file/", "/thumb/")):
            key = route.rsplit("/", 1)[-1]
            found = index.document(key)
            if found:
                path, record = found
                if route.startswith("/api/document/") and record["kind"] not in {"Image", "Video", "Audio"} and record["ext"] != ".pdf":
                    self.read_text(path)
                    return
                if route.startswith("/thumb/") and record["kind"] in {"Image", "Video"}:
                    preview = thumbnail(path, record)
                    if preview:
                        self.file(preview, versioned=value("v") == record["version"])
                        return
                if route.startswith("/file/"):
                    inline = record["kind"] in {"Image", "Video", "Audio"} or record["ext"] == ".pdf"
                    self.file(path, download=not inline or value("download") == "1",
                              versioned=value("v") == record["version"])
                    return
        self.json({"error": "This item is outside the current index or has no preview."}, 404)

    def read_text(self, path):
        content, truncated = bounded_text(path, 768_000)
        self.json({"text": content, "truncated": truncated})


def refresh(server):
    while True:
        try:
            server.index.scan()
            server.last_scan = datetime.now(timezone.utc).isoformat(timespec="seconds")
        except Exception as error:
            server.index.scan_error = str(error)
            print(f"Index refresh: {error}", file=sys.stderr, flush=True)
        sleep(server.interval)


def install(args):
    if sys.platform != "darwin":
        raise SystemExit("The background installer uses macOS launchd. Run serve.py directly on other systems.")
    folder = Path.home() / "Library" / "LaunchAgents"
    folder.mkdir(parents=True, exist_ok=True)
    logs = Path.home() / "Library" / "Logs" / "ForeplayReview"
    logs.mkdir(parents=True, exist_ok=True)
    plist = folder / f"{LABEL}.plist"
    domain = f"gui/{os.getuid()}"
    python = shutil.which("python3") or sys.executable
    command = [python, "-B", str(Path(__file__).resolve()), "--root", str(args.root.resolve()),
               "--port", str(args.port), "--interval", str(args.interval)]
    for source in args.source:
        command.extend(("--source", source))
    if args.no_local_captures:
        command.append("--no-local-captures")
    subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True)
    with plist.open("wb") as stream:
        plistlib.dump({
            "Label": LABEL, "ProgramArguments": command, "WorkingDirectory": str(args.root.resolve()),
            "RunAtLoad": True, "KeepAlive": True, "ThrottleInterval": 15,
            "EnvironmentVariables": {"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"},
            "StandardOutPath": str(logs / "server.log"), "StandardErrorPath": str(logs / "server.error.log"),
        }, stream)
    subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
    print(f"Foreplay Review launches at sign-in. http://127.0.0.1:{args.port}/\n{plist}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--interval", type=float, default=8)
    parser.add_argument("--source", action="append", default=[], metavar="NAME=/PATH",
                        help="add a directory of documents or visual evidence")
    parser.add_argument("--no-local-captures", action="store_true")
    parser.add_argument("--install", action="store_true", help="register a per-user macOS LaunchAgent")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    extras = {}
    for item in args.source:
        name, separator, directory = item.partition("=")
        if not separator or not re.fullmatch(r"[\w .-]+", name) or name in {".", ".."}:
            parser.error("each --source requires NAME=/PATH")
        extras[name] = Path(directory).expanduser().resolve()
    if args.interval < 1:
        parser.error("--interval must be at least one second")
    if args.install:
        install(args)
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.index = ProjectIndex(args.root, extras.items(), local=not args.no_local_captures)
    server.started = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    server.last_scan = None
    server.interval = args.interval
    server.verbose = args.verbose
    Thread(target=refresh, args=(server,), daemon=True).start()
    print(f"Foreplay Review · http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
