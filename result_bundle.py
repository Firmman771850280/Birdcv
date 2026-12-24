"""Check experiment compatibility and verify downloaded models/results."""

from pathlib import Path, PurePosixPath
import ast
import hashlib
import json
import os
import shutil
import uuid
import zipfile

from assets import download, safe_extract, sha256, _checksum, _member_name, _under

BUNDLE_NAME = "birdcv_artifacts_v3.zip"
EXPERIMENT_FILES = (
    "birdcv/data.py",
    "birdcv/hog.py",
    "birdcv/hog_training.py",
    "birdcv/deep.py",
    "birdcv/metrics.py",
    "experiment.py",
)


def semantic_tree(node):
    """Use a Python-version-neutral AST representation without source positions or docstrings."""
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name == "type_params" and not value:
                continue  # Introduced in Python 3.12.
            if name == "body" and isinstance(
                node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                if (
                    value
                    and isinstance(value[0], ast.Expr)
                    and isinstance(value[0].value, ast.Constant)
                ):
                    if isinstance(value[0].value.value, str):
                        value = value[1:]
            fields.append((name, semantic_tree(value)))
        return (type(node).__name__, fields)
    if isinstance(node, list):
        return [semantic_tree(item) for item in node]
    if isinstance(node, (bytes, complex)):
        return repr(node)
    if node is Ellipsis:
        return "Ellipsis"
    return node


def signature(code, profile):
    """Bind results to executable training/inference/evaluation logic and its configuration."""
    digest = hashlib.sha256()
    for name in EXPERIMENT_FILES:
        tree = semantic_tree(ast.parse((Path(code) / name).read_text(encoding="utf-8")))
        digest.update(name.encode() + b"\0" + json.dumps(tree, separators=(",", ":")).encode())
    digest.update(json.dumps(profile, sort_keys=True, separators=(',', ':')).encode())
    return digest.hexdigest()


def verify(directory, expected_signature):
    """Check experiment compatibility and the hashes of the recorded files."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 3 or manifest.get('signature') != expected_signature:
        raise ValueError(
            'The result cache belongs to a different experiment. Use its matching notebook or regenerate affected results.'
        )
    required = {
        'models/best.pt',
        'models/model.npz',
        'training/yolo_30.csv',
        'test/test_metrics.csv',
        'test/test_per_image.csv',
        'test/test_protocol.json',
        'validation/validation.csv',
        'validation/predictions_validation.jsonl',
    }
    required.update(
        f'test/predictions_{c}.jsonl'
        for c in ['clean', 'blur_mild', 'blur_strong', 'low_light_mild', 'low_light_strong']
    )
    files = manifest.get('files', {})
    if not required.issubset(files) or len(files) > 10000:
        raise ValueError('Incomplete result manifest.')
    for relative, checksum in files.items():
        if _member_name(relative) != relative:
            raise ValueError('Invalid manifest path.')
        path = _under(directory.joinpath(*PurePosixPath(relative).parts), directory)
        if not path.is_file() or sha256(path) != checksum:
            raise ValueError('Cache checksum mismatch: ' + relative)
    return manifest


def obtain(root, work, expected_sha, expected_signature, public_url=''):
    """Locate or install the checksum-pinned result bundle for the demonstration."""
    root, work = Path(root), Path(work)
    expected_sha = _checksum(expected_sha)
    destination = work / "results" / expected_sha
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            verify(destination, expected_signature)
            print('Using verified result cache.', flush=True)
            return destination
        except (OSError, ValueError, KeyError, TypeError):
            print('Existing result cache needs replacement.', flush=True)
    archive = root / BUNDLE_NAME
    if archive.is_file():
        if sha256(archive) != expected_sha:
            raise ValueError(
                'The local result ZIP does not match ARTIFACT_SHA256. Keep the notebook and its bundle together.'
            )
    elif public_url:
        archive = work / 'downloads' / f'{expected_sha[:12]}-{BUNDLE_NAME}'
        print('Downloading the frozen models and predictions...', flush=True)
        download(public_url, archive, expected_sha)
    else:
        raise RuntimeError(
            f'Demo cache unavailable. Place {BUNDLE_NAME} beside the notebook or configure ARTIFACT_URL.'
        )
    stage = _under(destination.parent / ('.extract-' + uuid.uuid4().hex), work)
    stage.mkdir(parents=True)
    try:
        # Verify the complete extraction before it becomes visible as a reusable cache.
        safe_extract(archive, stage)
        verify(stage, expected_signature)
        if destination.exists():
            try:
                verify(destination, expected_signature)
                return destination
            except (OSError, ValueError, KeyError, TypeError):
                try:
                    destination.rename(destination.parent / ("previous-" + uuid.uuid4().hex))
                except FileNotFoundError:
                    pass
        try:
            os.replace(stage, destination)
        except OSError:
            # A simultaneous extraction may already have installed the same archive.
            verify(destination, expected_signature)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print('Verified packed models and results.', flush=True)
    return destination


def export_bundle(directory, destination, profile, code_signature):
    """Export models and numeric records. Training scratch files stay local."""
    directory, destination = Path(directory), Path(destination)
    files = [directory / name for name in ("models/best.pt", "models/model.npz")]
    for section in ("training", "validation", "test"):
        files.extend(
            sorted(
                p
                for p in (directory / section).iterdir()
                if p.is_file() and p.suffix in {".csv", ".json", ".jsonl"}
            )
        )
    manifest = {
        "schema": 3,
        "signature": code_signature,
        "profile": profile,
        "files": {p.relative_to(directory).as_posix(): sha256(p) for p in files},
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify(directory, code_signature)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in [manifest_path, *files]:
            archive.write(path, path.relative_to(directory).as_posix())
    return {
        "name": destination.name,
        "sha256": sha256(destination),
        "bytes": destination.stat().st_size,
        "experiment_signature": code_signature,
    }
