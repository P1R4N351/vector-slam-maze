import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2, 'optional panorama extra')
class TestSurvey(unittest.TestCase):
    def test_two_stations(self):
        import numpy as np
        from vector_slam_maze.panorama import survey
        from vector_slam_maze.panorama_fixture import Room
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'scan'
            r = survey(Room(),out,12,120,35)
            self.assertEqual(r['horizon_coverage'],[1,1])
            self.assertEqual(len(r['frames']),24)
            np.testing.assert_allclose(r['measured_move_xy_mm'],[98.298,68.829],atol=.01)
            cloud = np.loadtxt(out/'landmarks.ply',skiprows=11)[:,:3]
            errors = np.min(abs(np.c_[abs(cloud[:,0])-950,abs(cloud[:,1])-720,
                                      cloud[:,2],cloud[:,2]-500]),axis=1)
            self.assertGreater(len(errors),200)
            self.assertLess(np.median(errors),5)

    def test_short_move_preserves_first_station(self):
        from vector_slam_maze.panorama import survey
        from vector_slam_maze.panorama_fixture import Room
        class Slipping(Room):
            def drive(self,distance):
                super().drive(distance/2)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'scan'
            with self.assertRaisesRegex(RuntimeError,'translation'):
                survey(Slipping(),out,12,100,-90)
            state = json.loads((out/'manifest.json').read_text())
            self.assertFalse(state['complete'])
            self.assertTrue((out/'station-00.png').exists())
            self.assertEqual(len(state['frames']),12)
