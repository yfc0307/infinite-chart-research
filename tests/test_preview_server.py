"""HTTP integration checks for seeking and confined preview access."""
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from infinite_chart.preview_server import _confined_path, make_server


class PreviewServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary_root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        cls.root = Path(cls.temporary.name)
        cls.directory = cls.root / "public"
        cls.directory.mkdir()
        cls.audio = bytes(range(256)) * 4
        (cls.directory / "preview.wav").write_bytes(cls.audio)
        (cls.directory / "index.html").write_text("<!doctype html><title>Listening</title>", encoding="utf-8")
        (cls.directory / "report.json").write_text('{"passed": true}', encoding="utf-8")
        (cls.directory / "empty.wav").write_bytes(b"")
        (cls.root / "private.txt").write_text("outside the served directory", encoding="utf-8")
        cls.server = make_server(cls.directory, 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.temporary.cleanup()

    def request(self, path="/preview.wav", *, headers=None, method="GET"):
        return urlopen(Request(self.base + path, headers=headers or {}, method=method), timeout=5)

    def test_full_file_and_head_advertise_seek_support(self):
        with self.request() as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Accept-Ranges"], "bytes")
            self.assertEqual(response.headers["Content-Type"], "audio/wav")
            self.assertEqual(int(response.headers["Content-Length"]), len(self.audio))
            self.assertNotIn("Content-Range", response.headers)
            self.assertEqual(response.read(), self.audio)
        with self.request(method="HEAD") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(int(response.headers["Content-Length"]), len(self.audio))
            self.assertEqual(response.read(), b"")

    def test_partial_open_ended_and_suffix_ranges_return_exact_bytes(self):
        for value, start, end in (("bytes=20-63", 20, 63), ("bytes=1000-", 1000, 1023),
                                  ("bytes=-32", 992, 1023), ("bytes=1000-9999", 1000, 1023),
                                  ("bytes=-9999", 0, 1023)):
            with self.subTest(range=value), self.request(headers={"Range": value}) as response:
                self.assertEqual(response.status, 206)
                self.assertEqual(response.headers["Content-Range"], f"bytes {start}-{end}/1024")
                self.assertEqual(int(response.headers["Content-Length"]), end - start + 1)
                self.assertEqual(response.read(), self.audio[start:end + 1])

    def test_invalid_and_multiple_ranges_are_rejected(self):
        for value in ("bytes=1024-", "bytes=10-2", "bytes=-0", "bytes=-", "bytes=0-1,5-6", "bytes=x-y"):
            with self.subTest(range=value), self.assertRaises(HTTPError) as raised:
                self.request(headers={"Range": value})
            error = raised.exception
            self.assertEqual(error.code, 416)
            self.assertEqual(error.headers["Content-Range"], "bytes */1024")
            self.assertEqual(error.read(), b"")
            error.close()
        with self.assertRaises(HTTPError) as raised:
            self.request("/empty.wav", headers={"Range": "bytes=0-"})
        self.assertEqual(raised.exception.code, 416)
        self.assertEqual(raised.exception.headers["Content-Range"], "bytes */0")
        raised.exception.close()

    def test_if_range_mismatch_returns_the_complete_representation(self):
        with self.request(headers={"Range": "bytes=0-7", "If-Range": '"stale"'}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.read(), self.audio)
            etag = response.headers["ETag"]
        with self.request(headers={"Range": "bytes=0-7", "If-Range": etag}) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), self.audio[:8])

    def test_html_json_and_path_confinement(self):
        with self.request("/") as response:
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers["Content-Type"])
            self.assertIn(b"Listening", response.read())
        with self.request("/report.json?cache=1") as response:
            self.assertIn("application/json", response.headers["Content-Type"])
            self.assertEqual(response.read(), b'{"passed": true}')
        for path in ("/../private.txt", "/%2e%2e/private.txt", "/%2e%2e%5cprivate.txt"):
            with self.subTest(path=path), self.assertRaises(HTTPError) as raised:
                self.request(path)
            self.assertEqual(raised.exception.code, 403)
            raised.exception.close()
        with self.assertRaises(PermissionError):
            _confined_path(self.directory.resolve(), "/../private.txt")

    def test_symlink_target_outside_the_directory_is_rejected(self):
        link = self.directory / "outside.txt"
        try:
            link.symlink_to(self.root / "private.txt")
        except OSError:
            self.skipTest("This Windows account cannot create symlinks")
        try:
            with self.assertRaises(HTTPError) as raised:
                self.request("/outside.txt")
            self.assertEqual(raised.exception.code, 403)
            raised.exception.close()
        finally:
            link.unlink()


if __name__ == "__main__":
    unittest.main()
