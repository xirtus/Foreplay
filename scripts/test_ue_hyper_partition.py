# SPDX-License-Identifier: GPL-3.0-only
"""Proxy ownership and seam tests independent of any local project."""
import struct
import unittest
from itertools import permutations

import ue_hyper_terrain as land

ORIGIN=(-5.,7.,41.)
SCALE=(2.,3.,0.5)


def tile(i,j,width=3,height=3,scale=SCALE,offset=0.,z=ORIGIN[2]):
    head=land.HEAD.pack(land.MAGIC,ORIGIN[0]+SCALE[0]*i+offset,ORIGIN[1]+SCALE[1]*j,z,
                        *scale,width,height)
    return head+b"".join(struct.pack("<H",(0xfffb+x+i+17*(y+j)) & 0xffff)
                            for y in range(height) for x in range(width))


class LandscapePartition(unittest.TestCase):
    def test_four_way_seam_has_stable_orientation_and_no_cracks(self):
        pieces=[tile(i,j) for i in (0,2) for j in (0,2)]
        for layout in permutations(pieces):
            data,duplicates=land.assemble(ORIGIN,SCALE,layout)
            self.assertEqual(duplicates,4*9-25)
            self.assertEqual(data,tile(0,0,5,5))

    def test_seams_must_match_both_bytes(self):
        for byte in (0,1):
            bad=bytearray(tile(2,0))
            bad[land.HEAD.size+6+byte]^=0x01
            with self.assertRaisesRegex(ValueError, "border"):
                land.assemble(ORIGIN,SCALE,[tile(0,0),bad])

    def test_vertices_alone_cannot_prove_full_quad_coverage(self):
        for pieces in (
            [tile(0,0),tile(3,0)],
            [tile(0,0),tile(0,4)],
            [tile(0,0),tile(2,2)],
            [tile(0,0,2,2)]*2,
            [tile(0,0),tile(1,0,2,3)],
            [tile(0,0),tile(0,1)],
        ):
            with self.assertRaises(ValueError):
                land.assemble(ORIGIN,SCALE,pieces)
        self.assertEqual(land.assemble(ORIGIN,SCALE,[tile(0,0,2,2),tile(1,0,2,2)]),
                         (tile(0,0,3,2),2))

    def test_reject_wrong_basis_and_incomplete_mips(self):
        for data in (tile(-1,0),tile(0,0,scale=(2.,4.,0.5)),tile(0,0,offset=0.16),
                     tile(0,0,z=42.),tile(0,0)[:-1],tile(0,0)+b"\0",tile(0,0,offset=float("inf"))):
            with self.assertRaises(ValueError):
                land.assemble(ORIGIN,SCALE,[data])
        with self.assertRaises(ValueError):
            land.assemble((float("inf"),0,0),SCALE,[tile(0,0)])
        with self.assertRaises(ValueError):
            land.texel(0,63,0)
