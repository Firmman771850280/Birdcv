"""Protect the fast demo against missing, stale and incomplete result packages."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import shutil
import unittest
import uuid
import zipfile

from assets import safe_extract
from v2_assets import obtain, verify


@contextmanager
def TemporaryDirectory():
    # Normal directory permissions also work in restricted Windows workers.
    parent=Path.cwd().resolve();folder=parent/('.birdcv-test-'+uuid.uuid4().hex)
    folder.mkdir()
    try:yield str(folder)
    finally:
        if folder.resolve().parent!=parent:raise ValueError('Test cleanup left its working directory')
        shutil.rmtree(folder)


class CacheChecks(unittest.TestCase):
    def test_missing_bundle_fails_without_training(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);work=root/'runtime';work.mkdir()
            with self.assertRaisesRegex(RuntimeError,'Full training is only started with RETRAIN=True'):
                obtain(root,work,'a'*64,'b'*64)
            self.assertFalse((work/'artifacts_v2').exists())

    def test_zip_checksum_must_match_notebook(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);work=root/'runtime';work.mkdir()
            (root/'birdcv_artifacts_v2.zip').write_bytes(b'incomplete download')
            with self.assertRaisesRegex(ValueError,'does not match ARTIFACT_SHA256'):
                obtain(root,work,'a'*64,'b'*64)
            self.assertFalse((work/'artifacts_v2').exists())

    def test_archive_cannot_escape_destination(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);archive=root/'bad.zip'
            with zipfile.ZipFile(archive,'w') as stream:stream.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(archive,root/'unpacked')
            self.assertFalse((root/'escape.txt').exists())

    def test_old_configuration_is_not_reused(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'manifest.json').write_text(json.dumps({'schema':2,'signature':'old'}))
            with self.assertRaisesRegex(ValueError,'different implementation/configuration'):
                verify(root,'new')

    def test_modified_predictions_are_rejected(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            names=['models/best.pt','models/model.npz','experiment.json','test/test_metrics.csv',
                   'test/test_per_image.csv','test/test_protocol.json','validation/validation.csv',
                   'validation/predictions_validation.jsonl']
            names += ['test/predictions_'+condition+'.jsonl' for condition in
                      ['clean','blur_mild','blur_strong','low_light_mild','low_light_strong']]
            files={}
            for name in names:
                file=root/name;file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(b'original')
                files[name]=hashlib.sha256(file.read_bytes()).hexdigest()
            (root/'manifest.json').write_text(json.dumps({'schema':2,'signature':'known','files':files}))
            verify(root,'known')
            (root/'test/predictions_clean.jsonl').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Cache checksum mismatch'):
                verify(root,'known')


if __name__=='__main__':unittest.main()
