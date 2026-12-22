#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""In-memory negative checks on the local movement profile."""
import unittest
from unittest.mock import patch

from ue_city_properties import Unsupported
import ue_voyager_ladder as ladder


class MountedLadder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ladder.load()

    def test_bad_spacing(self):
        actor = ladder.one(o for o in self.data[ladder.LADDER]["objects"]
                           if o["name"]=="Default__BP_Ladder_C")
        prop = ladder.one(p for p in actor["properties"] if p["name"]=="RungSpacing")
        with patch.dict(prop, value=20):
            with self.assertRaisesRegex(Unsupported, "rung spacing"):
                ladder.convert(self.data)

    def test_bad_axis(self):
        ctx = self.data[ladder.CONTROL]
        modifier = ladder.one(o for o in ctx["objects"] if o["id"]==3)
        with patch.dict(modifier, **{"class":"unrecognized"}):
            with self.assertRaisesRegex(Unsupported, "axis modifier"):
                ladder.controls(ctx)

    def test_broken_threshold_edge(self):
        action = self.data[ladder.ACTION]
        graph = ladder.nodes(action, "UpdateLadderIdle")
        node = ladder.one(o for o in graph.values() if ladder.read_var(o)=="SlideMinHeight")
        with patch.dict(ladder.pin(node,"SlideMinHeight"), links=[]):
            with self.assertRaisesRegex(ValueError,"missing ladder edge"):
                ladder.convert(self.data)


if __name__ == "__main__":
    unittest.main()
