#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mutation checks using local movement settings, with no project writes."""
import json
import unittest
from unittest.mock import patch

from ue_city_properties import Unsupported
from ue_gameplay_rules import pin
import ue_voyager_courier as movement


class Profile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = movement.load()
        cls.curve = json.loads((movement.VAULT/"gameplay/courier.json").read_bytes())["curve"]

    def node(self, method, function):
        graph = movement.nodes(self.data[movement.ACTOR], method)
        return next(o for o in graph.values() if movement.function(o) == function)

    def test_sprint_gate(self):
        value = pin(self.node("CanSprint", "Less_DoubleDouble"), "B")
        with patch.dict(value, default="120"):
            with self.assertRaisesRegex(Unsupported, "sprint cone"):
                movement.build(self.data, self.curve)

    def test_broken_range(self):
        value = pin(self.node("CalculateMaxSpeed", "MapRangeClamped"), "InRangeA")
        with patch.dict(value, default="-1"):
            with self.assertRaisesRegex(Unsupported, "gait intervals"):
                movement.build(self.data, self.curve)

    def test_changed_polarity(self):
        context = self.data[movement.CONTROL]
        mod = next(o for o in context["objects"] if o["class"]=="InputModifierNegate"
                   and o["id"]==3)
        with patch.dict(mod, **{"class":"Invalid"}):
            with self.assertRaisesRegex(Unsupported, "axis polarity"):
                movement.build(self.data, self.curve)

    def test_flat_input_interval(self):
        curve = self.curve.copy()
        curve[2] = curve[1]
        with self.assertRaisesRegex(Unsupported, "curve order"):
            movement.build(self.data, curve)


if __name__ == "__main__":
    unittest.main()
