#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The private roll settings must resolve from the same verified graph."""
import unittest
from unittest.mock import patch

from ue_city_properties import Unsupported
from ue_gameplay_rules import nodes, pin
import ue_hyper_roll as roll


class RollTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packages = roll.load()

    def reject(self, package, name, index, arg, message, **overrides):
        graph = nodes(self.packages[package], name)
        with patch.dict(pin(graph[index], arg), **overrides):
            with self.assertRaisesRegex(Unsupported, message):
                roll.build(self.packages)

    def test_camera(self):
        self.reject(roll.SHARED, "Is Dodge Enabled", 524, "B", "camera exclusion",
                    default="NewEnumerator1")

    def test_clip(self):
        self.reject(roll.MOVER, "Initialize Dodge", 311, "Montage To Play", "montage selection",
                    default_object=0)

    def test_deadzone(self):
        self.reject(roll.MOVER, "Calculate Dodge Direction", 960, "B", "timing or direction",
                    default="0")

    def test_disconnected(self):
        gate = nodes(self.packages[roll.MOVER], "Dodging")[722]
        with patch.dict(pin(gate, "Condition"), links=[]):
            with self.assertRaises(ValueError):
                roll.build(self.packages)


if __name__ == "__main__":
    unittest.main()
