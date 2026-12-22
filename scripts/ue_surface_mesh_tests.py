# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic local mount, graph and deformation integrity checks."""
import math
import struct
import unittest

from ue_surface_mesh import UCB, VERTEX, Unsupported, albedo_inputs, payload, resolve, validate_mesh
from ue_surface_spline import deform, frame
from ue_surface_audio import pcm, unshuffle


def triangle():
    out = bytearray(struct.pack("<8s6I", b"FPUE5MSH", 3, 3, 1, 0, 17, 3))
    for x, y in [(0, 0), (1, 0), (0, 1)]:
        out.extend(VERTEX.pack(x, y, 0, 0, 0, 1, x, y))
    out.extend(struct.pack("<3I", 0, 1, 2))
    return out


class MountedSurface(unittest.TestCase):
    def test_wave_split_planes_and_wrap(self):
        # Absolute first frame, stereo deltas +2/-3 then -3/+4.
        split=bytes([255,1,130,125,125,132,127,128,0,0,0,0])
        expected=struct.pack("<6h",32767,-32767,-32767,32766,32766,-32766)
        self.assertEqual(unshuffle(split,2),expected)
        data=struct.pack("<4sI8sIHHIIHH4sI",b"RIFF",36+len(split),b"WAVEfmt ",16,65535,2,
                         48000,192000,4,16,b"data",len(split))+split
        self.assertEqual(pcm(data),(65535,48000,2,expected))
        for bad in [data[:-1],data[:22]+b"\x03"+data[23:],data[:40]+b"\xff"*4+data[44:]]:
            with self.assertRaises(Unsupported):
                pcm(bad)
        with self.assertRaises(Unsupported):
            unshuffle(split[:-2],2)

    def test_content_id_selects_requested_lod(self):
        def block(digest):
            return UCB + bytes(20) + struct.pack(">Q", 65) + digest + bytes(13)
        data = block(b"x"*20) + block(b"y"*20)
        self.assertEqual(payload(data, b"y"*20), data[65:])
        with self.assertRaises(Unsupported):
            payload(data[:-1], b"y"*20)

    def test_integrity(self):
        data = triangle()
        row = {"vertices": 3, "triangles": 1, "materials": [17]}
        self.assertEqual(validate_mesh(data, row), 1)
        for n in [0, 8, 12, 16, 20, 24, 28, 32, len(data)-4]:
            corrupt = data[:]
            corrupt[n:n+4] = bytes([255])*4
            with self.assertRaises(Unsupported):
                validate_mesh(corrupt, row)

    def test_material_routes(self):
        row = {"inputs": [[2,0,1,"BaseColor"], [3,0,1,"Normal"], [4,0,2,"aux"]],
               "reroutes": [[5,4]]}
        self.assertEqual(albedo_inputs(row), {2,4,5})
        records = {1: {"parent": 2, "roughness": 0.1},
                   2: {"parent": 0, "texture": 4, "roughness": 0.3}}
        self.assertEqual(resolve(records, 1), {"texture": 4, "roughness": 0.1})
        records[2]["parent"] = 1
        with self.assertRaises(Unsupported):
            resolve(records, 1)

    def test_curve_and_index_layout(self):
        data = triangle()
        straight = dict(StartPos=[0,0,0], EndPos=[1,0,0],
                        StartTangent=[1,0,0], EndTangent=[1,0,0])
        bounds = [[0,0,0],[1,1,0]]
        self.assertEqual(deform(data, straight, bounds), (data, bounds))
        bend = dict(straight, EndPos=[1,1,0], EndTangent=[0,1,0])
        center, forward, *_ = frame(bend, 0.5)
        self.assertEqual(center, [0.625, 0.375, 0.])
        self.assertAlmostEqual(forward[0], math.sqrt(0.5))
        warped, volume = deform(data, bend, bounds)
        self.assertEqual(warped[:32], data[:32])
        self.assertEqual(warped[-12:], data[-12:])
        self.assertEqual(VERTEX.unpack_from(warped,64)[:3], (1,1,0))
        self.assertEqual(volume[1], [1,1,0])
        with self.assertRaises(Unsupported):
            frame(dict(straight, StartTangent=[0,0,0]), 0.)


if __name__ == "__main__":
    unittest.main()
