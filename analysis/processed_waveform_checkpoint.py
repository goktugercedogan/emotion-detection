"""Verified immutable backup/restore of processed waveforms; never changes training code.

The frozen input manifest and preprocessing version must match. Only declared
regular WAV members are accepted, and every restored byte is checked before use.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import time

VERSION = 'en16k-vad6.2-margin200-v1'
META = '_processed_cache.json'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def expectations(root):
    manifest = Path(root)/'manifests/english_v1/manifest.csv'
    sha = digest(manifest)
    frozen = json.loads(manifest.with_name('frozen.json').read_text())
    if frozen['sha256'] != sha:
        raise ValueError('Frozen manifest integrity mismatch')
    with manifest.open() as f:
        rows = [r for r in csv.DictReader(f) if not r['exclusion_reason']]
    if not rows or any(r['language'] != 'en' or r['preprocessing_version'] != VERSION for r in rows):
        raise ValueError('Unexpected language/preprocessing contract')
    names = ['waveforms/'+r['sample_id'].replace(':', '_')+'.wav' for r in rows]
    if len(names) != len(set(names)) or any(len(PurePosixPath(n).parts) != 2 or str(PurePosixPath(n)) != n for n in names):
        raise ValueError('Unsafe or duplicate cache names')
    return sha, set(names)


def inspect_archive(path, manifest_sha, expected_names, sink=None):
    """Validate first; optional sink is a newly created staging directory only."""
    with tarfile.open(path, 'r:') as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)) or set(names) != expected_names | {META}:
            raise ValueError('Unexpected, missing or duplicate archive member')
        if any(not m.isfile() for m in members):
            raise ValueError('Only regular cache files are permitted')
        with archive.extractfile(META) as f:
            meta = json.load(f)
        if meta['manifest_sha256'] != manifest_sha or meta['preprocessing_version'] != VERSION:
            raise ValueError('Incompatible manifest/preprocessing')
        if set(meta['files']) != expected_names:
            raise ValueError('Cache metadata scope mismatch')
        for name in sorted(expected_names):
            parts = PurePosixPath(name).parts
            if len(parts) != 2 or parts[0] != 'waveforms' or parts[1] in {'.', '..'} or not parts[1].endswith('.wav'):
                raise ValueError('Unsafe cache path')
            info = meta['files'][name]
            if archive.getmember(name).size != info['bytes']:
                raise ValueError('Cache size mismatch')
            target = Path(sink)/name if sink else None
            if target:
                target.parent.mkdir(parents=True, exist_ok=True)
            stream = open(target, 'xb') if target else None
            h = hashlib.sha256()
            try:
                with archive.extractfile(name) as source:
                    for block in iter(lambda: source.read(1 << 20), b''):
                        h.update(block)
                        if stream:
                            stream.write(block)
            finally:
                if stream:
                    stream.close()
            if h.hexdigest() != info['sha256']:
                raise ValueError('Processed waveform integrity mismatch: '+name)
        return meta


def descriptor_path(root, sha):
    key = hashlib.sha256((sha+'|'+VERSION).encode()).hexdigest()
    return Path(root)/'cache_backups'/(key+'.json')


def backup(root, cache):
    root, cache = Path(root), Path(cache)
    if (cache/'waveforms').is_symlink():
        raise ValueError('Waveform cache directory must not be a symlink')
    sha, names = expectations(root)
    descriptor = descriptor_path(root, sha)
    if descriptor.exists():
        saved = json.loads(descriptor.read_text())
        archive = root/saved['archive']
        if digest(archive) != saved['sha256']:
            raise ValueError('Existing immutable archive integrity mismatch')
        inspect_archive(archive, sha, names)
        return saved
    total = sum((cache/n).stat().st_size for n in names)
    if shutil.disk_usage(cache).free < total+1024**3:
        raise OSError('Insufficient local archive staging space')
    meta = {'manifest_sha256': sha, 'preprocessing_version': VERSION, 'files': {}}
    with tempfile.TemporaryDirectory(prefix='ser_waveform_archive_') as temp:
        local = Path(temp)/'processed_waveforms.tar'
        with tarfile.open(local, 'w:') as archive:
            for name in sorted(names):
                p = cache/name
                if not p.is_file() or p.is_symlink():
                    raise ValueError('Expected regular processed WAV: '+str(p))
                meta['files'][name] = {'sha256': digest(p), 'bytes': p.stat().st_size}
                archive.add(p, arcname=name, recursive=False)
            payload = json.dumps(meta, sort_keys=True).encode()
            item = tarfile.TarInfo(META)
            item.size = len(payload)
            archive.addfile(item, io.BytesIO(payload))
        inspect_archive(local, sha, names)
        archive_sha = digest(local)
        target = root/'cache_backups/objects'/(archive_sha+'.tar')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with local.open('rb') as source, target.open('xb') as dest:
                shutil.copyfileobj(source, dest, 1 << 20)
                dest.flush()
                os.fsync(dest.fileno())
        if target.stat().st_size != local.stat().st_size or digest(target) != archive_sha:
            raise ValueError('Persistent archive transfer integrity mismatch')
        saved = {'archive': str(target.relative_to(root)), 'sha256': archive_sha,
                 'bytes': target.stat().st_size, 'waveforms': len(names),
                 'manifest_sha256': sha, 'preprocessing_version': VERSION,
                 'verified_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        with descriptor.open('x') as f:
            json.dump(saved, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        if json.loads(descriptor.read_text()) != saved:
            raise ValueError('Descriptor readback failed')
        return saved


def restore(root, cache):
    root, cache = Path(root), Path(cache)
    if (cache/'waveforms').is_symlink():
        raise ValueError('Waveform cache directory must not be a symlink')
    sha, names = expectations(root)
    saved = json.loads(descriptor_path(root, sha).read_text())
    archive = root/saved['archive']
    if archive.stat().st_size != saved['bytes']:
        raise ValueError('Persistent archive integrity mismatch')
    cache.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache.parent).free < 2*saved['bytes']+1024**3:
        raise OSError('Insufficient local archive and extraction staging space')
    with tempfile.TemporaryDirectory(prefix='.ser_restore_', dir=cache.parent) as temp:
        # Stream the single Drive object locally before seeking through thousands
        # of members; individual remote range reads would waste the next GPU lease.
        local_archive = Path(temp)/'processed_waveforms.tar'
        with archive.open('rb') as source, local_archive.open('xb') as dest:
            shutil.copyfileobj(source, dest, 1 << 20)
        if local_archive.stat().st_size != saved['bytes'] or digest(local_archive) != saved['sha256']:
            raise ValueError('Persistent archive integrity mismatch')
        extracted = Path(temp)/'extracted'
        meta = inspect_archive(local_archive, sha, names, extracted)
        # Verify all existing targets before moving any staged file.
        for name in names:
            target = cache/name
            if target.exists() and (target.is_symlink() or digest(target) != meta['files'][name]['sha256']):
                raise ValueError('Preserve unexpected existing cache file: '+str(target))
        for name in names:
            target = cache/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.rename(extracted/name, target)
    return {'restored_verified_waveforms': len(names), 'manifest_sha256': sha,
            'preprocessing_version': VERSION, 'archive_sha256': saved['sha256']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['backup', 'restore'])
    p.add_argument('--root', default='/content/drive/MyDrive/GPT_SER_PROJECT')
    p.add_argument('--cache', default='/content/ser_cache')
    a = p.parse_args()
    result = (backup if a.action == 'backup' else restore)(a.root, a.cache)
    print(json.dumps(result, indent=2), flush=True)
