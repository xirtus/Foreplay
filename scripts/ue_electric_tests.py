# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic negative controls for local ecology measurements."""
from collections import Counter
import struct
import unittest
import zlib

from ue_electric_instances import LOCAL, MATRIX, check, pack
from ue_electric_terrain import N, SIDE, compact_point, decoded, encoded, seams


class Electric(unittest.TestCase):
    def test_native_matrix_requires_trailer_and_affine_column(self):
        identity = [float(i % 5 == 0) for i in range(16)]
        header = struct.pack("<ii", MATRIX.size, 1)
        trailer = struct.pack("<ii", 4, 0)
        good = header + MATRIX.pack(*identity) + trailer
        n, data = pack(good)
        self.assertEqual(n, 1)
        self.assertEqual(LOCAL.size, 30)
        check(data, n)
        with self.assertRaises(ValueError):
            check(data, n + 1)
        identity[3] = 0.4
        for bad in (good[:-1], good + good, header + MATRIX.pack(*identity) + trailer):
            with self.assertRaises(ValueError):
                pack(bad)

    def test_invalid_point_flags(self):
        unit = struct.pack("<iB10d", 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1)
        self.assertTrue(compact_point(unit)["unit_scale"])
        for data in (unit[:-1], unit[:4] + bytes([1]) + unit[5:], bytes(85)):
            with self.assertRaises(ValueError):
                compact_point(data)

    def test_elevation_extent_and_seams(self):
        field = bytes([0, 128]) * N
        packed = encoded(field)
        self.assertEqual(decoded(packed), field)
        for invalid in (packed + bytes(1), packed[:-1], zlib.compress(field[:20])):
            with self.assertRaises(ValueError):
                decoded(invalid)
        top = [2] * SIDE
        grid = {(0, 0): (top,) * 4, (127, 0): (top,) * 4}
        counts = Counter()
        seams({1: grid}, counts)
        self.assertEqual(counts["seam_pairs"], SIDE)
        self.assertEqual(counts["unique_samples"], 255 * 128)
        grid[127, 0] = top, top, [1] + top[1:], top
        with self.assertRaises(ValueError):
            seams({1: grid}, Counter())


if __name__ == "__main__":
    unittest.main()
