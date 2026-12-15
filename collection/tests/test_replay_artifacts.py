import base64
import hashlib
import tempfile
import unittest
import zlib
from pathlib import Path
from pamm.replay_state import externalize_model, model_binary


class ReplayArtifactTest(unittest.TestCase):
    def test_sibling_jobs_share_portable_verified_model(self):
        binary = b"compiled model fixture"*100
        manifest = dict(binary_sha256=hashlib.sha256(binary).hexdigest(),
                        binary_zlib_base64=base64.b64encode(zlib.compress(binary)).decode())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b = root/"job_a", root/"job_b"
            a.mkdir()
            b.mkdir()
            first, second = externalize_model(manifest, a), externalize_model(manifest, b)
            self.assertEqual(first, second)
            self.assertEqual(len(list((root/"replay_models").iterdir())), 1)
            self.assertNotIn("binary_zlib_base64", first)
            self.assertEqual(model_binary(first, a), binary)
            self.assertEqual(model_binary(manifest), binary)
            root.rename(root.with_name(root.name+"_moved"))
            moved = root.with_name(root.name+"_moved")
            try:
                self.assertEqual(model_binary(second, moved/"job_b"), binary)
                artifact = moved/"job_b"/second["binary_artifact"]["relative_path"]
                artifact.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    model_binary(second, moved/"job_b")
            finally:
                moved.rename(root)

    def test_references_cannot_select_arbitrary_paths(self):
        manifest = dict(binary_artifact=dict(sha256="0"*64, relative_path="/etc/passwd", bytes=1))
        with self.assertRaisesRegex(ValueError, "canonical"):
            model_binary(manifest, "/tmp")
