import unittest

import numpy as np

from motion.preprocessing import rotate_xy


class MotionInvarianceTest(unittest.TestCase):
    def test_global_xy_translation_does_not_change_relative_path(self):
        position = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 3.1]], dtype=np.float32)
        shifted = position + np.array([100.0, -50.0, 0.0], dtype=np.float32)
        self.assertTrue(np.allclose(position[:, :2] - position[0, :2], shifted[:, :2] - shifted[0, :2]))

    def test_global_heading_rotation_preserves_local_velocity(self):
        velocity = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        yaw_offset = np.array([np.pi / 2.0], dtype=np.float32)
        rotated_world = rotate_xy(velocity, yaw_offset)
        local = rotate_xy(rotated_world, -yaw_offset)
        self.assertTrue(np.allclose(local, velocity, atol=1e-6))
