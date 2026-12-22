"""Controller-side checkpoint checks. No torch, network, or device access."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shards


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.header = shards._header(2, {"data": "x", "model": "y"})
        self.records = []
        for rank in range(2):
            path = self.root / shards._name(rank)
            path.write_bytes(bytes([rank, 1, 2, 3]))
            self.records.append(shards._record(path, rank))
        self.manifest = dict(self.header, shards=self.records)

    def test_manifest_contract(self):
        self.assertEqual(self.header, shards._header(2, {"model": "y", "data": "x"}))
        self.assertEqual((self.header["step"], self.header["consumed_samples"]), (2, 128))
        shards._validate_manifest(self.manifest, self.header)
        for field, value in (("step", 1), ("consumed_samples", 64), ("version", 9),
                             ("world_size", 4), ("identity_sha256", "1" * 64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mismatch"):
                shards._validate_manifest({**self.manifest, field: value}, self.header)
        with self.assertRaises(ValueError):
            shards._header(2, {"nan": float("nan")})

    def test_reject_incomplete_or_ambiguous_manifest(self):
        a, b = self.records
        for records in ([a], [a, b, b], [b, a], [a, a], [a, dict(b, file="../step1.pt")],
                        [a, dict(b, bytes=0)], [a, dict(b, sha256="bad")]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                shards._validate_manifest(dict(self.header, shards=records), self.header)

    def test_each_reader_checks_only_its_own_file_and_rewinds(self):
        (self.root / shards._name(1)).unlink()
        value = shards._read_verified(self.root, self.records[0], lambda f: f.read())
        self.assertEqual(value, bytes(range(4)))
        loader = Mock()
        with self.assertRaisesRegex(ValueError, "missing"):
            shards._read_verified(self.root, self.records[1], loader)
        loader.assert_not_called()

    def test_corruption_fails_before_deserialization(self):
        loader = Mock()
        for content, msg in ((b"abcd", "SHA256"), (b"abc", "size")):
            (self.root / shards._name(1)).write_bytes(content)
            with self.assertRaisesRegex(ValueError, msg):
                shards._read_verified(self.root, self.records[1], loader)
        loader.assert_not_called()

    def test_no_overwrite_or_partial_publish(self):
        path = self.root / "manifest.json"
        with self.assertRaisesRegex(OSError, "disk full"):
            shards._write_once(path, Mock(side_effect=OSError("disk full")))
        self.assertFalse(path.exists())
        shards._write_once(path, lambda f: f.write(b"original"))
        with self.assertRaises(FileExistsError):
            shards._write_once(path, lambda f: f.write(b"new"))
        self.assertEqual(path.read_bytes(), b"original")
        self.assertEqual(len(list(self.root.iterdir())), 3)

    def test_space_sums_ranks_preserves_step1_and_refuses_existing_shard(self):
        root = self.root / "checkpoint"
        root.mkdir()
        (root / "step1.pt").write_bytes(b"evidence")
        with patch("shards.shutil.disk_usage") as probe:
            probe.return_value.free = (30 << 30) + 9
            with self.assertRaisesRegex(OSError, "30 GiB"):
                shards._reserve(root, [5, 5])
            probe.return_value.free += 1
            shards._reserve(root, [5, 5])
            (root / shards._name(1)).touch()
            with self.assertRaises(FileExistsError):
                shards._reserve(root, [5, 5])
        self.assertEqual((root / "step1.pt").read_bytes(), b"evidence")

    def test_every_parameter_step_must_be_two(self):
        state = {0: {"step": 2}, 1: {"step": 2.0}}
        shards._check_steps(state, 2)
        with self.assertRaisesRegex(ValueError, "missing"):
            shards._check_steps(state, 3)
        state[1]["step"] = 3
        with self.assertRaisesRegex(ValueError, "parameter 1"):
            shards._check_steps(state, 2)

    def test_phase_reports_local_and_peer_failures_to_all(self):
        dist = Mock()
        dist.get_world_size.return_value = 2
        peer = (None, "b")

        def gather(rows, local):
            rows[:] = [local, peer]

        dist.all_gather_object.side_effect = gather
        self.assertEqual(shards._phase(dist, "check", lambda: "a"), ["a", "b"])
        peer = ("missing shard", None)
        with self.assertRaisesRegex(RuntimeError, "rank 1: missing shard"):
            shards._phase(dist, "check", lambda: "a")
        with self.assertRaisesRegex(RuntimeError, "rank 0: ValueError: bad.*rank 1: missing"):
            shards._phase(dist, "check", Mock(side_effect=ValueError("bad")))
        self.assertEqual(dist.all_gather_object.call_count, 3)


if __name__ == "__main__":
    unittest.main()
