"""Verified local/public cache handling for the V2 notebook."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import uuid

from assets import download, safe_extract, sha256, _member_name, _under

BUNDLE_NAME = 'birdcv_artifacts_v2.zip'


def signature(code, profile):
    """Bind cached results to the integrated source and experiment configuration."""
    digest = hashlib.sha256()
    for file in sorted(Path(code).glob('birdcv/*.py')) + [Path(code)/'v2_experiments.py', Path(code)/'v2_runner.py']:
        digest.update(file.name.encode()+b'\0'+(file.read_text(encoding='utf-8').rstrip()+'\n').encode())
    digest.update(json.dumps(profile, sort_keys=True, separators=(',',':')).encode())
    return digest.hexdigest()


def verify(directory, expected_signature):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 2 or manifest.get('signature') != expected_signature:
        raise ValueError('The V2 cache belongs to a different implementation/configuration.')
    required={'models/best.pt','models/model.npz','experiment.json','test/test_metrics.csv',
              'test/test_per_image.csv','test/test_protocol.json','validation/validation.csv',
              'validation/predictions_validation.jsonl'}
    required.update(f'test/predictions_{c}.jsonl' for c in ['clean','blur_mild','blur_strong','low_light_mild','low_light_strong'])
    files=manifest.get('files',{})
    if not required.issubset(files) or len(files)>10000:
        raise ValueError('Incomplete V2 result manifest.')
    for relative, checksum in files.items():
        if _member_name(relative)!=relative:
            raise ValueError('Invalid manifest path.')
        path=_under(directory.joinpath(*PurePosixPath(relative).parts),directory)
        if not path.is_file() or sha256(path)!=checksum:
            raise ValueError('Cache checksum mismatch: '+relative)
    return manifest


def obtain(root, work, expected_sha, expected_signature, public_url=''):
    root,work=Path(root),Path(work)
    destination=work/'artifacts_v2'
    if destination.exists():
        try:
            verify(destination,expected_signature)
            print('Using verified V2 cache.',flush=True)
            return destination
        except (OSError,ValueError,KeyError,TypeError):
            print('Existing V2 cache needs replacement.',flush=True)
    archive=root/BUNDLE_NAME
    if archive.is_file():
        if sha256(archive)!=expected_sha:
            raise ValueError('The local result ZIP does not match ARTIFACT_SHA256. Keep the notebook and its bundle together.')
    elif public_url:
        archive=work/'downloads'/BUNDLE_NAME
        print('Downloading the frozen V2 models and predictions...',flush=True)
        download(public_url,archive,expected_sha)
    else:
        raise RuntimeError('Demo cache unavailable. Place birdcv_artifacts_v2.zip beside the notebook or set ARTIFACT_URL to its public download URL. A private GitHub repository cannot be downloaded anonymously. Full training is only started with RETRAIN=True.')
    stage=_under(work/('.v2-stage-'+uuid.uuid4().hex),work)
    stage.mkdir(parents=True)
    try:
        safe_extract(archive,stage)
        verify(stage,expected_signature)
        if destination.exists():
            destination.rename(work/('artifacts_v2_previous_'+uuid.uuid4().hex))
        os.replace(stage,destination)
    finally:
        if stage.exists():shutil.rmtree(stage)
    print('Verified V2 bundle ready; full training skipped.',flush=True)
    return destination
