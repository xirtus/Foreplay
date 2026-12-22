#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reject corrupt movement fixtures before generating a private archive."""
import unittest
from unittest.mock import patch
from ue_city_properties import Unsupported
from ue_gameplay_rules import nodes, pin
import ue_hyper_slide as slide


class SlideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packages = slide.load()

    def reject(self, key, name, index, arg, msg, **kwargs):
        node = nodes(self.packages[key], name)[index]
        with patch.dict(pin(node, arg), **kwargs):
            with self.assertRaisesRegex(Unsupported, msg):
                slide.build(self.packages)

    def test_enter(self):
        self.reject(slide.ENTRY, "Evaluate", 14, "TagToFind", "stance tag", default="Invalid")

    def test_exit(self):
        self.reject(slide.EXIT, "Evaluate", 20, "NextMode", "destination", default="Invalid")

    def test_debit(self):
        self.reject(slide.MOVER, "OnMovementModeChanged", 974, "B", "debit", default="1")

    def test_slope(self):
        self.reject(slide.MODE, "GenerateWalkMove", 48, "B", "polarity", default="1")

    def test_boost(self):
        self.reject(slide.MODE, "EventGraph", 83, "InitialBoost", "boost", default="true")

    def test_broken_speed_binding(self):
        node = nodes(self.packages[slide.MODE], "GenerateWalkMove")[51]
        sender = pin(node, "Option 1")
        with patch.dict(sender, links=[]):
            with self.assertRaises(ValueError):
                slide.build(self.packages)


if __name__=="__main__":
    unittest.main()
