"""dm/ios/tools/ios_metal.py takes the device SDK from DM_APPLE_SDK: iphoneos by default, appletvos for the Apple TV, whose metallibs record their own platform (Platform TVOS in the header)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
TOOLS = REPO / 'dm/ios/tools'
SHOW = 'import json, ios_metal; print(json.dumps([ios_metal.SDK, ios_metal.METAL, ios_metal.METALLIB, ios_metal.RECORD]))'


def ios_metal(sdk, code=SHOW):
    env = {k: v for k, v in os.environ.items() if k != 'DM_APPLE_SDK'}
    if sdk is not None: env['DM_APPLE_SDK'] = sdk
    return subprocess.run([sys.executable, '-c', code], cwd=TOOLS, env=env, capture_output=True, text=True)


class AppleSdk(unittest.TestCase):
    def test_iphoneos_by_default(self):
        sdk, metal, metallib, record = json.loads(ios_metal(None).stdout)
        self.assertEqual(sdk, 'iphoneos')
        self.assertEqual(metal[:4], ['xcrun', '-sdk', 'iphoneos', 'metal'])
        self.assertIn('-mios-version-min=18.0', metal)
        self.assertEqual(metallib, ['xcrun', '-sdk', 'iphoneos', 'metallib'])

    def test_appletvos(self):
        sdk, metal, metallib, record = json.loads(ios_metal('appletvos').stdout)
        self.assertEqual(sdk, 'appletvos')
        self.assertEqual(metal[:4], ['xcrun', '-sdk', 'appletvos', 'metal'])
        self.assertIn('-mtvos-version-min=26.0', metal)
        self.assertNotIn('-mios-version-min=18.0', metal)
        for flag in ('-fmetal-math-mode=relaxed', '-fpreserve-invariance', '-fwrapv', '-O1'): self.assertIn(flag, metal)
        self.assertEqual(metallib, ['xcrun', '-sdk', 'appletvos', 'metallib'])
        self.assertIn('appletvos', record)   # the per-shader cache keys and chain.metal tell the two devices apart

    def test_unknown_sdk_stops(self):
        r = ios_metal('watchos')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('DM_APPLE_SDK', r.stderr)

    def test_compiles_a_tvos_library(self):
        if subprocess.run(['xcrun', '-sdk', 'appletvos', 'metal', '--version'], capture_output=True).returncode: self.skipTest('no tvOS SDK or Metal toolchain')
        with tempfile.TemporaryDirectory() as d:
            src, air, lib = (Path(d) / n for n in ('k.metal', 'k.air', 'k.metallib'))
            src.write_text('#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] *= 2.0f; }\n')
            r = ios_metal('appletvos', f'import ios_metal; ios_metal.compile({str(src)!r}, {str(air)!r}, {str(lib)!r})')
            self.assertEqual(r.returncode, 0, r.stderr)
            head = subprocess.run(['xcrun', '-sdk', 'appletvos', 'metal-objdump', '--metallib', '--private-headers', str(lib)], capture_output=True, text=True).stdout
            self.assertIn('Platform: TVOS', head)
            self.assertIn('PlatformMajor: 26', head)


if __name__ == '__main__':
    unittest.main()
