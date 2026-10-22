import math
import unittest
from uarm_control import decode_delta, map_target


class UArmControlTests(unittest.TestCase):
    def test_reference_packet_and_no_jump_anchor(self):
        delta = decode_delta(b'{"delta_deg": [2,3,4,5,6,7], "gripper_close_percent": 90}')
        actual = (0.2, -1.0, 1.0, -0.5, 0.4, 0.1)
        self.assertEqual(map_target(actual, delta, delta), actual)
        target = map_target(actual, delta, tuple(x + 1 for x in delta))
        for i, (q, p) in enumerate(zip(target, actual)):
            self.assertAlmostEqual(q-p, math.radians(1) * (1 if i == 5 else -1))

    def test_reject_invalid_and_unbounded_angles(self):
        for packet in (b'{}', b'[]', b'{"delta_deg": [0]}',
                       b'{"delta_deg": [0,0,0,0,0,NaN]}',
                       b'{"delta_deg": [0,0,0,0,0,true]}',
                       b'{"delta_deg": [0,0,0,0,0,31], "unbounded":true}'):
            with self.subTest(packet=packet), self.assertRaises((ValueError, KeyError, TypeError)):
                decode_delta(packet)


if __name__ == '__main__':
    unittest.main()
