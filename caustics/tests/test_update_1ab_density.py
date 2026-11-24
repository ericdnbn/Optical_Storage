"""Real preprocessing CLI integration: floor is saved and inversion changes flux."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


class TestDensityFloor(unittest.TestCase):
    def test_inversion_and_floor_change_actual_density(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            input_path=folder/'source.png'
            pixels=np.zeros((32,32),dtype='uint8')
            pixels[:,16:]=255
            Image.fromarray(pixels,'L').save(input_path)
            for floor in (.001,.06):
                out=folder/f'floor_{floor}'
                cmd=[sys.executable,str(ROOT/'prepare_target.py'),str(input_path),
                    '--output',str(out),'--size','32','--floor',str(floor),
                    '--invert','--fit','stretch','--width-mm','63.5','--height-mm','88.9']
                result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr+'\n'+result.stdout)
                raw=(out/'density.txt').read_text().split()
                self.assertEqual(int(raw[0]),32)
                a=np.array([float(v) for v in raw[1:]]).reshape(32,32)
                self.assertAlmostEqual(float(a.min()),floor,places=6)
                self.assertAlmostEqual(float(a.max()),1+floor,places=6)
            low=(folder/'floor_0.001'/'density.txt').read_text()
            high=(folder/'floor_0.06'/'density.txt').read_text()
            self.assertNotEqual(low,high)


if __name__=='__main__':
    unittest.main()
