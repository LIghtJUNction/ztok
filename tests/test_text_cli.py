import subprocess
import tempfile
import unittest
from pathlib import Path


class TextRoundTripTests(unittest.TestCase):
    def test_target_ratio_without_model_tokens(self):
        for encoder, decoder in (("encode", "decode"), ("c", "d")):
            for text in ("", "a", "你好🙂", "abc" * 128):
                with self.subTest(encoder=encoder, length=len(text)), tempfile.TemporaryDirectory() as tmp:
                    source = Path(tmp) / "notes.txt"
                    archive = Path(tmp) / "notes.ztok"
                    restored = Path(tmp) / "restored.txt"
                    data = text.encode("utf-8")
                    source.write_bytes(data)
                    command = ["ztok", encoder, source, archive, "--target-ratio", "30%"]
                    if text:
                        command.extend(["--prefix", text])
                    result = subprocess.run(command, capture_output=True, text=True, check=True)
                    subprocess.run(["ztok", decoder, archive, restored], capture_output=True, check=True)
                    self.assertEqual(restored.read_bytes(), data)
                    if data:
                        ratio = archive.stat().st_size / len(data)
                        status = "reached" if ratio <= 0.3 else "above target"
                        expected = f"{ratio:.2%} · target 30.00% ({status})"
                    else:
                        expected = "N/A (empty input) · target 30.00%"
                    self.assertIn(expected, result.stderr)
