import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


SOURCE = (Path(__file__).resolve().parents[1] / 'scripts' / 'download_model.sh').read_text()
PAYLOAD = b'GGUF test weights\n'
FILES = dict(re.findall(r'^(\w+_FILE)="([^"]+)"$', SOURCE, re.M))
# Targets whose file has a published SHA-256 in download_model.sh.
VERIFIED = {
    '27b': ['DENSE_FILE'],
    'qwen36-vision': ['VISION_FILE'],
    'qwen38-vision': ['DENSE_VISION_FILE'],
}
# Targets without a published hash: downloaded, with a warning, not verified.
UNVERIFIED = {
    'q2-imatrix': ['Q2_FILE'],
    'q2-q4-imatrix': ['Q2_Q4_FILE'],
    'kat-coder': ['KAT_FILE'],
    'swift': ['SWIFT_FILE'],
    'swift-iq3': ['SWIFT_FAST_FILE'],
    'mtp': ['MTP_FILE'],
}
NO_LINK = {'qwen36-vision', 'qwen38-vision', 'mtp'}


class DownloadModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='p36 download ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for name in ('mkdir', 'mv', 'ln', 'dirname', 'wc', 'cat'):
            path = shutil.which(name)
            if path:
                (self.bin / name).symlink_to(path)
        hash_tool = next((name for name in ('sha256sum', 'shasum') if shutil.which(name)), None)
        if hash_tool is None:
            self.skipTest('requires sha256sum or shasum')
        (self.bin / hash_tool).symlink_to(shutil.which(hash_tool))
        self.script = self.root / 'download_model.sh'
        # Exercise real hashing and file operations without multi-GB fixtures.
        source = re.sub(r'expected_bytes=\d+', f'expected_bytes={len(PAYLOAD)}', SOURCE)
        source = re.sub(r'expected_sha=[0-9a-f]{64}',
                        f'expected_sha={hashlib.sha256(PAYLOAD).hexdigest()}', source)
        self.script.write_text(source)
        curl = self.bin / 'curl'
        curl.write_text(f'#!{sys.executable}\n' + '''import os
from pathlib import Path
import sys
args = sys.argv[1:]
assert args[args.index('-C') + 1] == '-'
out = Path(args[args.index('-o') + 1])
with open(os.environ['CURL_LOG'], 'a') as log:
    log.write(args[-1] + '\\n')
payload = b'GGUF test weights\\n'
mode = os.environ.get('CURL_MODE')
if mode == 'interrupt':
    out.write_bytes(payload[:5])
    sys.exit(18)
if mode == 'short':
    payload = payload[:-1]
if mode == 'corrupt':
    payload = b'X' + payload[1:]
offset = out.stat().st_size if out.exists() else 0
with out.open('ab') as dst:
    dst.write(payload[offset:])
''')
        curl.chmod(0o755)
        self.out = self.root / 'weights'
        self.out.mkdir()
        self.log = self.root / 'curl.log'
        self.env = dict(os.environ, PATH=str(self.bin), HOME=str(self.root),
                        HF_TOKEN='', P36_GGUF_DIR=str(self.out), CURL_LOG=str(self.log))
        self.env.pop('CURL_MODE', None)
        self.link = self.root / 'p36moe.gguf'

    def run_model(self, target='27b', *options):
        return subprocess.run(['/bin/sh', str(self.script), target, *options],
                              env=self.env, capture_output=True, text=True)

    def assert_rejected(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.link.is_symlink())

    def test_verified_targets_and_existing_files(self):
        for target, keys in VERIFIED.items():
            with self.subTest(target=target):
                for path in self.out.iterdir():
                    path.unlink()
                self.link.unlink(missing_ok=True)
                result = self.run_model(target, '--token', 'test-token')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('Verifying SHA-256:'), 1)
                for key in keys:
                    self.assertEqual((self.out / FILES[key]).read_bytes(), PAYLOAD)
                if target in NO_LINK:
                    self.assertFalse(self.link.is_symlink())
                else:
                    self.assertEqual(self.link.resolve(), self.out / FILES[keys[0]])
                if 'vision' in target:
                    repo = ('unsloth/Qwen3.6-35B-A3B-GGUF' if target == 'qwen36-vision'
                            else 'unsloth/Qwen3.8-27B-GGUF')
                    self.assertEqual(self.log.read_text().splitlines()[-1],
                                     f'https://huggingface.co/{repo}/resolve/main/mmproj-F16.gguf')
                calls = self.log.read_text()
                result = self.run_model(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('Verifying SHA-256:'), 1)
                self.assertEqual(self.log.read_text(), calls)

    def test_directory_targets_skip_q8_ple(self):
        hf = self.bin / 'hf'
        hf.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CURL_LOG"\n')
        hf.chmod(0o755)
        skip = '--exclude ple/ple_ngram_q8_0.gguf'
        for target in re.findall(r'^    ([a-z0-9-]+)\)\n        HF_DIR_MODE=1$', SOURCE, re.M):
            with self.subTest(target=target):
                preview = self.run_model(target, '--dry-run')
                self.log.unlink(missing_ok=True)
                result = self.run_model(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                for text in (preview.stdout, self.log.read_text()):
                    self.assertEqual(skip in text, target.startswith('qwen4-bcq'), text)

    def test_unverified_targets_warn_and_download(self):
        for target, keys in UNVERIFIED.items():
            with self.subTest(target=target):
                for path in self.out.iterdir():
                    path.unlink()
                self.link.unlink(missing_ok=True)
                result = self.run_model(target, '--token', 'test-token')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('not verified', result.stderr)
                for key in keys:
                    self.assertEqual((self.out / FILES[key]).read_bytes(), PAYLOAD)
                if target in NO_LINK:
                    self.assertFalse(self.link.is_symlink())
                else:
                    self.assertEqual(self.link.resolve(), self.out / FILES[keys[0]])

    def test_empty_existing_unverified_file_rejected(self):
        (self.out / FILES['Q2_FILE']).write_bytes(b'')
        result = self.run_model('q2-imatrix')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Empty file', result.stderr)

    def test_bad_existing_files(self):
        out = self.out / FILES['DENSE_FILE']
        for content, message in ((b'', 'Incorrect file size'),
                                 (PAYLOAD[:-1], 'Incorrect file size'),
                                 (b'X' + PAYLOAD[1:], 'Checksum mismatch')):
            with self.subTest(content=content):
                out.write_bytes(content)
                self.assert_rejected(self.run_model(), message)
                self.assertEqual(out.read_bytes(), content)
                self.assertFalse(self.log.exists())

    def test_bad_downloads_stay_partial(self):
        out = self.out / FILES['DENSE_FILE']
        part = Path(str(out) + '.part')
        for mode, message in (('short', 'Incorrect file size'),
                              ('corrupt', 'Checksum mismatch')):
            with self.subTest(mode=mode):
                part.unlink(missing_ok=True)
                self.env['CURL_MODE'] = mode
                self.assert_rejected(self.run_model(), message)
                self.assertTrue(part.exists())
                self.assertFalse(out.exists())

    def test_interrupted_download_resumes(self):
        out = self.out / FILES['DENSE_FILE']
        part = Path(str(out) + '.part')
        self.env['CURL_MODE'] = 'interrupt'
        self.assertEqual(self.run_model().returncode, 18)
        self.assertEqual(part.read_bytes(), PAYLOAD[:5])
        self.assertFalse(out.exists())
        self.assertFalse(self.link.is_symlink())
        del self.env['CURL_MODE']
        result = self.run_model()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(out.read_bytes(), PAYLOAD)
        self.assertFalse(part.exists())

    def test_corrupt_download_preserves_model_link(self):
        (self.out / FILES['DENSE_FILE']).write_bytes(b'X' + PAYLOAD[1:])
        self.link.symlink_to('previous.gguf')
        result = self.run_model('27b')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Checksum mismatch', result.stderr)
        self.assertEqual(os.readlink(self.link), 'previous.gguf')
        self.assertFalse(self.log.exists())

    def test_aria2_sidecar_blocks_download(self):
        (self.out / (FILES['DENSE_FILE'] + '.aria2')).touch()
        self.assert_rejected(self.run_model(), 'incomplete aria2 download')
        self.assertFalse(self.log.exists())

    def test_shasum_fallback_and_missing_hash_tool(self):
        (self.bin / 'sha256sum').unlink(missing_ok=True)
        shasum = shutil.which('shasum')
        if shasum:
            if not (self.bin / 'shasum').exists():
                (self.bin / 'shasum').symlink_to(shasum)
            result = self.run_model()
            self.assertEqual(result.returncode, 0, result.stderr)
            (self.bin / 'shasum').unlink()
            self.link.unlink()
            self.log.unlink()
        self.assert_rejected(self.run_model(), 'requires sha256sum or shasum')
        self.assertFalse(self.log.exists())

    def test_help_lists_flagship_targets(self):
        result = self.run_model('--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        for target in (
            'qwen4-bcq',
            'qwen4-bcq-unbound',
            'qwen4-bcq-swift',
            'qwen4-bcq-thinkingcap',
            'qwen4-bcq-fable',
            'inkling2-bcq',
            'muse-glimmer-bcq',
            'inkling2-miniplus-r2',
            '--dry-run',
        ):
            with self.subTest(target=target):
                self.assertIn(target, result.stdout)

    def test_flagship_dry_run_without_hf(self):
        cases = {
            'qwen4-bcq': ('Trecto/Qwen4-35B-A3B-BCQ-M', 'v4', 'Qwen4-35B-A3B-BCQ-M'),
            'qwen4-bcq-unbound': ('Trecto/Qwen4-35B-A3B-Unbound-BCQ', 'v3.0', 'Qwen4-35B-A3B-Unbound-BCQ'),
            'qwen4-bcq-swift': ('Trecto/Swift-Qwen4-35B-A3B-BCQ', 'v3.0', 'Swift-Qwen4-35B-A3B-BCQ'),
            'qwen4-bcq-thinkingcap': ('Trecto/ThinkingCap-Qwen4-35B-A3B-BCQ', 'v3.0', 'ThinkingCap-Qwen4-35B-A3B-BCQ'),
            'qwen4-bcq-fable': ('Trecto/Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ', 'v3.0', 'Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ'),
            'inkling2-bcq': ('Trecto/Inkling-2-Mini-BCQ', None, 'Inkling-2-Mini-BCQ'),
            'muse-glimmer-bcq': ('Trecto/Muse-Glimmer-1.5-30B-BCQ', None, 'Muse-Glimmer-1.5-30B-BCQ'),
            'inkling2-miniplus-r2': ('Trecto/Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF', None, 'Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF'),
        }
        for target, (repo, rev, subdir) in cases.items():
            with self.subTest(target=target):
                result = self.run_model(target, '--dry-run')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(repo, result.stdout)
                self.assertIn(str(self.out / subdir), result.stdout)
                if rev:
                    self.assertIn(f'--revision {rev}', result.stdout)
                else:
                    self.assertNotIn('--revision', result.stdout)
                self.assertFalse(self.log.exists())
                self.assertFalse(self.link.is_symlink())

    def test_curl_dry_run_skips_transfer_and_link(self):
        result = self.run_model('27b', '--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Would download:', result.stdout)
        self.assertIn(FILES['DENSE_FILE'], result.stdout)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.link.is_symlink())

    def test_flagship_missing_hf_cli_prints_install_hint(self):
        result = self.run_model('qwen4-bcq')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install -U huggingface_hub', result.stderr)
        self.assertIn('Trecto/Qwen4-35B-A3B-BCQ-M', result.stderr)

    def test_flagship_hf_and_huggingface_cli_invocation(self):
        hf_log = self.root / 'hf.log'
        env = dict(self.env, HF_LOG=str(hf_log))
        for cli_name in ('hf', 'huggingface-cli'):
            with self.subTest(cli=cli_name):
                hf_log.unlink(missing_ok=True)
                cli = self.bin / cli_name
                cli.write_text(f'#!{sys.executable}\n' + '''import os, sys
with open(os.environ['HF_LOG'], 'a') as f:
    f.write(os.path.basename(sys.argv[0]) + ' ' + ' '.join(sys.argv[1:]) + '\\n')
''')
                cli.chmod(0o755)
                res = subprocess.run(
                    ['/bin/sh', str(self.script), 'qwen4-bcq', '--token', 'tok123'],
                    env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn('ple_ngram.bin', res.stdout)
                self.assertFalse(self.link.is_symlink())
                logged = hf_log.read_text().strip()
                self.assertIn(f'{cli_name} download Trecto/Qwen4-35B-A3B-BCQ-M', logged)
                self.assertIn('--revision v4', logged)
                self.assertIn('--token tok123', logged)
                self.assertIn(str(self.out / 'Qwen4-35B-A3B-BCQ-M'), logged)
                cli.unlink()


if __name__ == '__main__':
    unittest.main()
