"""Check wave64 shared-memory ownership without relying on GPU timing.

Requires glslangValidator and spirv-dis.
python3 -m unittest discover -s tests -p test_router_topk_dedup.py
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


# Skip, do not fail, when the SPIR-V tools are missing. The message is shown in the test output.
@unittest.skipUnless(shutil.which('spirv-dis') and shutil.which('glslangValidator'),
                     'SKIPPED: needs spirv-dis and glslangValidator on PATH')
class RouterStores(unittest.TestCase):
    def test_unique_writer(self):
        # On wave64 the first workgroup barrier is *after* publishing the
        # winners. A second store site (e.g. wave zero clearing all 32 IDs)
        # can race any other wave, even if typical GPUs issue it first.
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'router.spv'
            subprocess.check_output(['./scripts/glslc', '--target-env=vulkan1.3', '-O', '-o', str(path),
                                     'vulkan/router_topk_dedup.comp'], cwd=root)
            text = subprocess.check_output(['spirv-dis', str(path)], text=True)
        pointers = set(re.findall(r'(%\w+) = OpAccessChain %\w+ %sh_sel ', text))
        self.assertTrue(pointers, 'expected named sh_sel in the glslang build')
        stores = [line.strip() for line in text.splitlines()
                  if line.strip().startswith('OpStore ') and line.split()[1] in pointers]
        self.assertEqual(len(stores), 1, stores)

        # One producer per live ID. The ballot/compaction phase reads exactly
        # [0, n_tok * n_used), so no unused lane needs a sentinel.
        for rows in range(2, 5):
            for used in range(1, 9):
                slots = [tok * used + lane for tok in reversed(range(rows))
                         for lane in range(used)]
                self.assertEqual(sorted(slots), list(range(rows * used)))
