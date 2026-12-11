"""Serve local listening previews with HTTP byte ranges for audio seeking."""
from __future__ import annotations

import argparse
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


def _byte_range(value: str, size: int) -> tuple[int, int]:
    """Parse one inclusive byte range, rejecting malformed or empty ranges."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", value.strip())
    if match is None or not any(match.groups()) or size <= 0:
        raise ValueError("Unsupported or unsatisfiable byte range")
    first, last = match.groups()
    if not first:
        suffix = int(last)
        if suffix <= 0:
            raise ValueError("A suffix must contain at least one byte")
        return max(0, size - suffix), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start >= size or start > end:
        raise ValueError("Unsatisfiable byte range")
    return start, end


def _confined_path(directory: Path, request_path: str) -> Path:
    """Decode the URL once and reject paths that escape the selected root."""
    decoded = unquote(urlsplit(request_path).path, errors="strict").replace("\\", "/")
    if "\x00" in decoded:
        raise ValueError("Invalid path")
    parts = [part for part in decoded.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PermissionError("Path traversal is not allowed")
    candidate = directory.joinpath(*parts).resolve()
    try:
        candidate.relative_to(directory)
    except ValueError as error:
        raise PermissionError("Path lies outside the preview directory") from error
    if candidate.is_dir():
        candidate = (candidate / "index.html").resolve()
        try:
            candidate.relative_to(directory)
        except ValueError as error:
            raise PermissionError("Index lies outside the preview directory") from error
    return candidate


def make_server(directory: Path, port: int = 8767) -> ThreadingHTTPServer:
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    if not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("Port must be between 0 and 65535")

    class PreviewHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            # Audio seeking creates repeated successful requests.
            if len(args) > 1 and str(args[1]).startswith("5"):
                super().log_message(format, *args)

        def do_GET(self):
            self._serve_file(send_body=True)

        def do_HEAD(self):
            self._serve_file(send_body=False)

        def _serve_file(self, send_body: bool):
            try:
                path = _confined_path(directory, self.path)
                stream = path.open("rb")
            except PermissionError:
                self.send_error(403, "Path is outside the preview directory")
                return
            except (UnicodeDecodeError, ValueError):
                self.send_error(400, "Invalid preview path")
                return
            except (FileNotFoundError, IsADirectoryError, OSError):
                self.send_error(404, "Preview file not found")
                return

            with stream:
                from os import fstat
                stat = fstat(stream.fileno())
                size = stat.st_size
                modified = formatdate(stat.st_mtime, usegmt=True)
                etag = f'"{stat.st_mtime_ns:x}-{size:x}"'
                range_header = self.headers.get("Range")
                if_range = self.headers.get("If-Range")
                if range_header and if_range and if_range not in (etag, modified):
                    range_header = None
                start, end, status = 0, size - 1, 200
                if range_header:
                    try:
                        start, end = _byte_range(range_header, size)
                    except ValueError:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status = 206
                mime = "audio/wav" if path.suffix.lower() == ".wav" else mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                if mime.startswith("text/") or mime == "application/json":
                    mime += "; charset=utf-8"
                length = max(0, end - start + 1)
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Last-Modified", modified)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if not send_body:
                    return
                stream.seek(start)
                remaining = length
                try:
                    while remaining:
                        chunk = stream.read(min(64 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    # Switching the listening position can cancel a media request.
                    return

    server = ThreadingHTTPServer(("127.0.0.1", port), PreviewHandler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    server = make_server(args.directory, args.port)
    print(f"Listening previews: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
