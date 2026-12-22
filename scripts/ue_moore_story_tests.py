#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Corrupt one private gameplay link at a time in memory."""
import unittest
from unittest.mock import patch
import ue_moore_story as story
from ue_city_properties import Unsupported


class SourceGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.packages, cls.maps = story.load()

    def test_timer_requires_success(self):
        graph = story.nodes(self.packages[story.HARVEST], "EventGraph")
        insert = story.one(o for o in graph.values() if story.function(o) == "Add Item to Inventory")
        gate = story.linked(graph, insert, "then")
        with patch.dict(story.pin(gate, "else"), links=story.pin(gate, "then")["links"]):
            with self.assertRaises(Unsupported):
                story.check_graphs(self.packages)

    def test_repeat_timer(self):
        graph = story.nodes(self.packages[story.HARVEST], "EventGraph")
        timer = story.one(o for o in graph.values() if story.function(o) == "K2_SetTimerDelegate")
        with patch.dict(story.pin(timer, "bLooping"), default="true"):
            with self.assertRaises(Unsupported):
                story.check_graphs(self.packages)

    def test_inherited_timer(self):
        route = story.route(self.tables,self.packages,"","quest003")
        self.assertEqual(route["turn_in"]["seconds"],5)

    def test_missing_fruit(self):
        level = self.maps["SmallWorld_MH"]
        apple = next(o for o in level["objects"] if o["class"] == story.APPLE+"_C")
        with patch.dict(apple, {"class": "Missing"}):
            with self.assertRaises(Unsupported):
                story.prepare(self.tables,self.packages,self.maps)

    def test_misdirected_escort(self):
        objectives = self.tables["WorldQuestObjectivesDataTable"]
        field = story.one(p for p in objectives["questobjective010"]["properties"] if p["name"].startswith("NPCID_"))
        with patch.dict(field, value="invalid"):
            with self.assertRaises(Unsupported):
                story.route(self.tables,self.packages,"","quest003")


if __name__=="__main__":
    unittest.main()
