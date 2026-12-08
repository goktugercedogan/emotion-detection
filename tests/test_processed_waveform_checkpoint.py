"""Negative controls for restored data integrity, independent of ML dependencies."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('waveform_checkpoint', Path(__file__).parents[1]/'analysis/processed_waveform_checkpoint.py')
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)


class ProcessedCacheCheckpoint(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/'durable'
        self.local = Path(self.temp.name)/'original'
        manifest = self.root/'manifests/english_v1/manifest.csv'
        manifest.parent.mkdir(parents=True)
        with manifest.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['sample_id', 'language', 'preprocessing_version', 'exclusion_reason'])
            w.writeheader()
            for name in ['corpus:a', 'corpus:b']:
                w.writerow(dict(sample_id=name, language='en', preprocessing_version=cache.VERSION, exclusion_reason=''))
        manifest.with_name('frozen.json').write_text(json.dumps({'sha256': cache.digest(manifest)}))
        (self.local/'waveforms').mkdir(parents=True)
        self.bytes = {n: ('verified '+n).encode()*100 for n in ['corpus_a.wav', 'corpus_b.wav']}
        for name, data in self.bytes.items():
            (self.local/'waveforms'/name).write_bytes(data)

    def tearDown(self):
        self.temp.cleanup()

    def test_roundtrip_and_idempotent_backup(self):
        saved = cache.backup(self.root, self.local)
        self.assertEqual(saved, cache.backup(self.root, self.local))
        restored = Path(self.temp.name)/'restored'
        self.assertEqual(cache.restore(self.root, restored)['restored_verified_waveforms'], 2)
        for name, data in self.bytes.items():
            self.assertEqual((restored/'waveforms'/name).read_bytes(), data)

    def test_corrupt_persistent_archive_is_rejected(self):
        saved = cache.backup(self.root, self.local)
        archive = self.root/saved['archive']
        with archive.open('r+b') as f:
            f.seek(2000)
            f.write(b'corrupt')
        destination = Path(self.temp.name)/'never_created'
        with self.assertRaisesRegex(ValueError, 'archive integrity'):
            cache.restore(self.root, destination)
        self.assertFalse(destination.exists())

    def test_valid_archive_with_wrong_manifest_is_rejected(self):
        saved = cache.backup(self.root, self.local)
        sha, names = cache.expectations(self.root)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            cache.inspect_archive(self.root/saved['archive'], '0'*64, names)

    def test_unexpected_member_cannot_escape_restore_directory(self):
        bad = Path(self.temp.name)/'bad.tar'
        with tarfile.open(bad, 'w') as f:
            member = tarfile.TarInfo('../outside.wav')
            member.size = 1
            f.addfile(member, io.BytesIO(b'x'))
        sha, names = cache.expectations(self.root)
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            cache.inspect_archive(bad, sha, names, Path(self.temp.name)/'staging')
        self.assertFalse((Path(self.temp.name)/'outside.wav').exists())

    def test_unexpected_existing_audio_is_preserved(self):
        cache.backup(self.root, self.local)
        destination = Path(self.temp.name)/'restored'
        (destination/'waveforms').mkdir(parents=True)
        existing = destination/'waveforms/corpus_a.wav'
        existing.write_bytes(b'user-modified')
        with self.assertRaisesRegex(ValueError, 'Preserve unexpected'):
            cache.restore(self.root, destination)
        self.assertEqual(existing.read_bytes(), b'user-modified')
        self.assertFalse((destination/'waveforms/corpus_b.wav').exists())

    def test_symlinked_cache_directory_is_rejected(self):
        cache.backup(self.root, self.local)
        destination = Path(self.temp.name)/'restored'
        destination.mkdir()
        (destination/'waveforms').symlink_to(self.local/'waveforms', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            cache.restore(self.root, destination)


if __name__ == '__main__':
    unittest.main()
