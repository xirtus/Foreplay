#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Negative tests for the installed movement-only profile, no fixture mutations."""
import unittest
from unittest.mock import patch

from ue_city_properties import Unsupported
import ue_lyra_objectives as lyra


class Profile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = lyra.load()

    def test_reversed_population_selection(self):
        graph = lyra.nodes(self.data[lyra.SCORE], "EventGraph")
        setter = lyra.one(o for o in graph.values() if o["class"] == "K2Node_VariableSet"
                          and lyra.values(lyra.values(o)["VariableReference"])["MemberName"]=="TargetScore")
        choice = lyra.linked(graph, setter, "TargetScore")
        check = lyra.linked(graph, choice, "bPickA")
        names = lyra.values(check)["FunctionReference"]["properties"]
        with patch.dict(lyra.one(p for p in names if p["name"]=="MemberName"), value="Less_IntInt"):
            with self.assertRaisesRegex(Unsupported, "population comparison"):
                lyra.score_rules(self.data[lyra.SCORE])

    def test_wrong_grant(self):
        package = self.data[lyra.AWARDS]
        actions = lyra.primary(package)["GrantedGameplayAbilities"]
        action = lyra.one(x for x in actions if lyra.values(x).get("InputTag",{}).get("tag") == "InputTag.Jump")
        item = lyra.one(p for p in action["properties"] if p["name"]=="Ability")
        with patch.dict(item, value=0):
            with self.assertRaisesRegex(Unsupported, "bad import"):
                lyra.inputs(self.data)

    def test_missing_team(self):
        teams = self.data[lyra.TEAMS]
        default = lyra.one(o for o in teams["objects"] if o["name"].startswith("Default__"))
        item = lyra.one(p for p in default["properties"] if p["name"]=="TeamsToCreate")
        with patch.dict(item, value=[]):
            with self.assertRaisesRegex(Unsupported, "team ids"):
                lyra.roster(self.data)


if __name__ == "__main__":
    unittest.main()
