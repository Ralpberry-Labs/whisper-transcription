import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from stt import (  # noqa: E402
    Segment, cer, ffmpeg_chunk_commands, format_timestamp, normalize, plan_chunks,
    split_long_segments, stitch_texts, to_srt, to_vtt, wer, wrap_text,
)
import transcribe_deepgram  # noqa: E402
import transcribe_openai_api  # noqa: E402
import wer_report  # noqa: E402


class TestWER(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("Hello, World!  It's 50% OK."), "hello world it's 50 percent okay")
        self.assertEqual(normalize("“Quoted” 'word'"), "quoted word")

    def test_identical(self):
        r = wer("The cat sat.", "the cat sat")
        self.assertEqual(r.wer, 0.0)
        self.assertEqual(r.hits, 3)

    def test_counts(self):
        r = wer("the cat sat on the mat", "the cat sit on mat today")
        self.assertEqual(r.substitutions + r.deletions + r.insertions, 3)
        self.assertAlmostEqual(r.wer, 3 / 6)
        r = wer("a b c d", "a x c")
        self.assertEqual((r.substitutions, r.deletions, r.insertions), (1, 1, 0))
        r = wer("a b c", "a b z c")
        self.assertEqual((r.substitutions, r.deletions, r.insertions), (0, 0, 1))

    def test_can_exceed_one(self):
        self.assertGreater(wer("hi", "oh hi there friend").wer, 1.0)

    def test_empty_reference(self):
        self.assertEqual(wer("", "").wer, 0.0)
        self.assertEqual(wer("", "noise words").wer, 2.0)

    def test_cer(self):
        r = cer("kitten", "sitting")
        self.assertEqual(r.substitutions + r.deletions + r.insertions, 3)
        self.assertAlmostEqual(r.wer, 3 / 6)


class TestSubtitles(unittest.TestCase):
    def test_timestamps(self):
        self.assertEqual(format_timestamp(0), "00:00:00,000")
        self.assertEqual(format_timestamp(3661.5), "01:01:01,500")
        self.assertEqual(format_timestamp(59.9996, "."), "00:01:00.000")
        with self.assertRaises(ValueError):
            format_timestamp(-1)

    def test_srt_and_vtt(self):
        segs = [Segment(0.0, 2.5, "Hello there."), Segment(2.5, 4.0, "General Kenobi.", speaker="B")]
        srt = to_srt(segs)
        self.assertTrue(srt.startswith("1\n00:00:00,000 --> 00:00:02,500\nHello there.\n"))
        self.assertIn("2\n00:00:02,500 --> 00:00:04,000\n[B] General Kenobi.", srt)
        vtt = to_vtt(segs)
        self.assertTrue(vtt.startswith("WEBVTT\n"))
        self.assertIn("00:00:00.000 --> 00:00:02.500", vtt)

    def test_wrap(self):
        text = "one two three four five six seven eight nine ten eleven twelve thirteen"
        wrapped = wrap_text(text, width=30, max_lines=2)
        self.assertLessEqual(len(wrapped.split("\n")), 2)
        self.assertEqual(wrapped.replace("\n", " "), text)

    def test_split_by_words(self):
        words = [(i * 0.5, i * 0.5 + 0.4, f"word{i}") for i in range(30)]
        seg = Segment(0, 15, " ".join(w[2] for w in words), words)
        parts = split_long_segments([seg], max_chars=40, max_duration=5)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p.text) <= 40 for p in parts))
        self.assertEqual(" ".join(p.text for p in parts), seg.text)
        self.assertEqual(parts[0].start, 0)

    def test_split_without_words(self):
        seg = Segment(10, 30, "a " * 60)
        parts = split_long_segments([seg], max_chars=30, max_duration=7)
        self.assertEqual(parts[0].start, 10)
        self.assertEqual(parts[-1].end, 30)
        for a, b in zip(parts, parts[1:]):
            self.assertAlmostEqual(a.end, b.start, places=2)

    def test_short_segment_untouched(self):
        self.assertEqual(len(split_long_segments([Segment(0, 2, "short")])), 1)


class TestChunking(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(plan_chunks(25, 10, 2), [(0.0, 10.0), (8.0, 18.0), (16.0, 25.0)])
        self.assertEqual(plan_chunks(5, 10, 2), [(0.0, 5.0)])
        self.assertEqual(plan_chunks(0), [])
        with self.assertRaises(ValueError):
            plan_chunks(10, 2, 2)

    def test_ffmpeg_cmds_quote(self):
        cmds = ffmpeg_chunk_commands("my file.mp3", [(0, 10)])
        self.assertIn("'my file.mp3'", cmds[0])
        self.assertIn("-ss 0.000 -to 10.000", cmds[0])
        self.assertIn("-ar 16000", cmds[0])

    def test_stitch(self):
        a = "we will meet on Monday at the office"
        b = "at the Office, and then we go home"
        self.assertEqual(stitch_texts([a, b]), "we will meet on Monday at the office and then we go home")
        self.assertEqual(stitch_texts(["one two", "three four"]), "one two three four")


class FakeAPI(BaseHTTPRequestHandler):
    last = {}

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        url = urlparse(self.path)
        FakeAPI.last = {"path": url.path, "query": parse_qs(url.query),
                        "auth": self.headers.get("Authorization"), "ctype": self.headers.get("Content-Type"),
                        "body": data}
        if url.path == "/v1/audio/transcriptions":
            self._send({"text": "hello from openai"})
        elif url.path == "/v1/listen":
            self._send({"results": {
                "channels": [{"alternatives": [{"transcript": "hello from deepgram"}]}],
                "utterances": [{"start": 0.0, "speaker": 0, "transcript": "hello"},
                               {"start": 1.2, "speaker": 1, "transcript": "from deepgram"}],
            }})


class TestAPIClients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), FakeAPI)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        fd, cls.audio = tempfile.mkstemp(suffix=".wav")
        os.write(fd, b"RIFF fake wav")
        os.close(fd)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        os.remove(cls.audio)

    def test_openai_multipart(self):
        res = transcribe_openai_api.transcribe(self.audio, "gpt-transcribe", "k123", self.base + "/v1",
                                               language="en", prompt="Kubernetes, gRPC")
        self.assertEqual(res["text"], "hello from openai")
        last = FakeAPI.last
        self.assertEqual(last["auth"], "Bearer k123")
        self.assertTrue(last["ctype"].startswith("multipart/form-data; boundary="))
        body = last["body"]
        self.assertIn(b'name="model"\r\n\r\ngpt-transcribe', body)
        self.assertIn(b'name="language"\r\n\r\nen', body)
        self.assertIn(b'name="file"; filename="', body)
        self.assertIn(b"RIFF fake wav", body)

    def test_openai_text_format(self):
        # non-JSON formats are returned as {"text": raw}
        res = transcribe_openai_api.transcribe(self.audio, "m", "k", self.base + "/v1", response_format="text")
        self.assertIn("hello from openai", res["text"])

    def test_deepgram(self):
        res = transcribe_deepgram.transcribe(self.audio, "dg", model="nova-3", diarize=True, base_url=self.base)
        last = FakeAPI.last
        self.assertEqual(last["auth"], "Token dg")
        self.assertEqual(last["query"]["model"], ["nova-3"])
        self.assertEqual(last["query"]["diarize"], ["true"])
        self.assertEqual(last["body"], b"RIFF fake wav")
        self.assertEqual(transcribe_deepgram.to_text(res), "hello from deepgram")
        self.assertIn("Speaker 1: from deepgram", transcribe_deepgram.to_text(res, diarize=True))


class TestCLI(unittest.TestCase):
    def test_wer_report(self):
        with tempfile.TemporaryDirectory() as d:
            ref, hyp = os.path.join(d, "ref.txt"), os.path.join(d, "hyp.txt")
            open(ref, "w").write("the quick brown fox")
            open(hyp, "w").write("the quick brown box")
            buf = io.StringIO()
            with redirect_stdout(buf):
                wer_report.main([ref, hyp, "--show-errors"])
            out = buf.getvalue()
            self.assertIn("25.00%", out)
            self.assertIn("ref='fox'", out)

    def test_shell_script_syntax(self):
        r = subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", "transcribe_whispercpp.sh")])
        self.assertEqual(r.returncode, 0)

    def test_optional_scripts_import_cleanly(self):
        for name in ("transcribe_faster_whisper", "transcribe_mlx"):
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", name + ".py"), "--help"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
