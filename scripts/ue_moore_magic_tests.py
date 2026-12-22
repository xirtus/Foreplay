#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Negative controls on the private property mount. No disk writes."""
import unittest
from unittest.mock import patch

from ue_city_properties import Unsupported
import ue_moore_magic as magic


class MountedRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.packages = magic.load()

    def test_controls(self):
        keys = magic.controls(self.packages[magic.INPUT])
        self.assertIn("RightMouseButton", keys["left"])
        self.assertIn("LeftMouseButton", keys["right"])
        self.assertIn("Q", keys["right"])
        self.assertIn("P", keys["book"])
        self.assertIn("F", keys["favorites"])

    def test_missing_return_edge(self):
        package = self.packages[magic.MANAGER]
        graph = magic.nodes(package, "DoesSpellRequireCharging")
        switch = magic.one(o for o in graph.values() if o["class"] == "K2Node_SwitchEnum")
        out = magic.linked(graph, switch, "NewEnumerator3")
        with patch.dict(magic.pin(out, "execute"), links=[]):
            with self.assertRaisesRegex(Unsupported, "broken pin"):
                magic.charge_policy(package)

    def test_incorrect_numeric_gate(self):
        controller = self.packages[magic.CONTROLLER]
        graph = magic.nodes(controller, "HasEnoughPowerForSpell")
        cost = magic.one(o for o in graph.values() if magic.function(o) == "LessEqual_IntInt")
        source = magic.linked(graph, cost, "A")
        field = magic.one(p for p in source["pins"] if p["name"].startswith("Cost_"))
        with patch.dict(field, name="Other"):
            with self.assertRaisesRegex(Unsupported, "unexpected source field"):
                magic.check_gates(controller)

    def test_broken_skill_and_starting_links(self):
        for name, error in [("WorldSkills", "skill link"), ("StartingSpells", "starting links")]:
            rows = magic.one(t["rows"] for t in self.tables if t["path"].endswith(
                "/" + name + "DataTable.uasset"))
            edited = dict(rows)
            if name == "WorldSkills":
                edited.pop(magic.one(k for k,r in rows.items() if magic.fields(r)["Name"]=="Healing"))
            else:
                edited["duplicate"] = next(iter(rows.values()))
            with patch.dict(rows, edited, clear=True):
                with self.assertRaisesRegex(Unsupported, error):
                    magic.convert(self.tables, self.packages)


if __name__ == "__main__":
    unittest.main()
