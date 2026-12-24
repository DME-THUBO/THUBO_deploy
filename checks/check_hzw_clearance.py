"""Offline I35 clearance regression checks. No hardware or policy evaluation."""

from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'HARDWARE'))
import hzw_clearance as guard
from hzw_reference import NEUTRAL_JOINTS


def _mesh_corners(mesh, quat):
    """Get body-aligned extrema independently from the PHH binary STL."""
    data = mesh.read_bytes()
    triangles = np.frombuffer(data, offset=84, dtype=[
        ('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')
    ])
    points = triangles['vertices'].reshape(-1, 3).astype(float)
    w, x, y, z = quat / np.linalg.norm(quat)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    points = points @ (np.eye(3) + 2*w*skew + 2*skew@skew).T
    return np.array([points.min(axis=0), points.max(axis=0)])


class ClearanceTests(unittest.TestCase):
    def test_phh_geometry(self):
        root = ROOT / 'MODEL_I35_FOOT88'
        xml = ET.parse(root / 'thubo_i35.xml')
        meshes = {}
        for mesh in xml.findall('asset/mesh'):
            np.testing.assert_allclose(np.fromstring(mesh.get('scale'), sep=' '), [.001] * 3)
            meshes[mesh.get('name')] = root / 'meshes' / mesh.get('file')
        bodies = list(xml.iter('body'))
        self.assertEqual(len(bodies), 13)
        for i, body in enumerate(bodies):
            if i:
                self.assertIn(body, list(bodies[guard._PARENTS[i-1]]))
                np.testing.assert_allclose(np.fromstring(body.get('pos'), sep=' ')*1000,
                                           guard._OFFSETS[i-1])
                joint = body.find('joint')
                np.testing.assert_allclose(np.fromstring(joint.get('axis'), sep=' '),
                                           np.eye(3)[guard._AXES[i-1]])
                lo, hi = np.fromstring(joint.get('range'), sep=' ')
                self.assertGreaterEqual(guard._LO[i-1], lo)
                self.assertLessEqual(guard._HI[i-1], hi)
            for geom in body.findall('geom'):
                xyz = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')*1000
                if geom.get('mesh'):
                    quat = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
                    if geom.get('mesh') in ('L6_integrated_frame','R6_integrated_frame'):
                        # Cover every whole triangle, not just its individual vertices.
                        np.testing.assert_allclose(quat,[1,0,0,0])
                        triangles=np.fromfile(meshes[geom.get('mesh')],offset=84,
                            dtype='3f4,(3,3)f4,u2')['f1'].astype(float)+xyz
                        mask = guard._BODY == i
                        dist = abs(triangles[:,None,:,:]-guard._CENTERS[mask][None,:,None,:])
                        self.assertTrue((dist<=guard._DIMS[mask][None,:,None,:]).all((2,3)).any(1).all())
                        continue
                    bounds = _mesh_corners(meshes[geom.get('mesh')], quat) + xyz
                elif geom.get('type')=='cylinder':
                    r,h=np.fromstring(geom.get('size'),sep=' ')*1000
                    size=np.array([r,r,h])
                    bounds=np.array([xyz-size,xyz+size])
                else:
                    self.assertEqual(geom.get('type'), 'box')
                    size = np.fromstring(geom.get('size'), sep=' ')*1000
                    bounds = np.array([xyz-size, xyz+size])
                mask = guard._BODY == i
                distance = np.abs(bounds[None, :, :] - guard._CENTERS[mask, None, :])
                fits = np.all(distance <= guard._DIMS[mask, None, :] + 1.e-7, axis=(1, 2))
                self.assertTrue(fits.any(), geom.get('name'))

    def test_zero_to_neutral_and_back(self):
        q = np.zeros(12)
        n = NEUTRAL_JOINTS
        rounded = np.rint(n * 4096 / (2*np.pi)) * (2*np.pi/4096)
        self.assertFalse(guard.unsafe_path((q, n), (n, q)))
        self.assertFalse(guard.unsafe_path((q.tolist(), rounded.tolist())))

    @staticmethod
    def inward(degrees):
        q = np.zeros(12)
        # Cancel hip roll at the ankle to keep both soles parallel.
        q[[1, 7, 5, 11]] = np.deg2rad([-degrees, degrees, degrees, -degrees])
        return q

    def test_sole_margin_and_interference(self):
        # 110 mm hip spacing minus 88 mm foot width. The hip-roll to
        # ankle-roll distance is 350 mm on each side in the straight pose.
        for angle in (1.5, 1.7, 2.1):
            gap = 22 - 700 * np.sin(np.deg2rad(angle))
            q = self.inward(angle)
            self.assertEqual(guard.unsafe_path((q, q)), gap <= 2.)

    def test_clear_endpoints_with_blocked_midpoint(self):
        a, b = self.inward(2.), self.inward(2.)
        a[[2, 8, 4, 10]] = np.deg2rad([26, -26, -26, 26])
        b[[2, 8, 4, 10]] = np.deg2rad([-26, 26, 26, -26])
        self.assertFalse(guard.unsafe_path((a, a), (b, b)))
        self.assertTrue(guard.unsafe_path((a, b)))

    def test_invalid_and_out_of_range(self):
        z = np.zeros(12)
        self.assertTrue(guard.unsafe_path())
        for bad in (None, [0]*11, [0]*13, z + np.nan, z + np.inf,
                    z.astype(complex), z.astype(str), z - .001, z + 1.7):
            self.assertTrue(guard.unsafe_path((z, bad)))


if __name__ == '__main__':
    unittest.main()
