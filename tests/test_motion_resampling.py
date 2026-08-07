import unittest

import numpy as np

from motion.preprocessing import resample_array, yaw_to_quat_xyzw


class MotionResamplingTest(unittest.TestCase):
    def test_120hz_to_50hz_duration_and_count(self):
        signal = np.arange(121, dtype=np.float32)
        resampled = resample_array(signal, 1.0 / 120.0, 50.0, unwrap=False)
        self.assertEqual(resampled.shape[0], 51)
        self.assertAlmostEqual(float(resampled[-1]), 120.0, places=5)

    def test_angular_wrap_is_unwrapped(self):
        signal = np.deg2rad(np.array([170.0, 179.0, -179.0, -170.0], dtype=np.float32))
        resampled = resample_array(signal, 1.0, 2.0, unwrap=True)
        diffs = np.diff(resampled)
        self.assertLess(float(np.max(np.abs(diffs))), np.pi / 2.0)

    def test_quaternion_normalized(self):
        quat = yaw_to_quat_xyzw(np.linspace(-4.0, 4.0, 15, dtype=np.float32))
        self.assertTrue(np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-6))
