#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""In-memory negative controls for the Hyper falling catch profile."""
from unittest import TestCase, main
from unittest.mock import patch

from ue_city_properties import Unsupported
from ue_gameplay_rules import nodes, one, pin
import ue_hyper_catch as grab


class CatchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = grab.load()

    def test_trigger_without_reciprocal_edge(self):
        graph = nodes(self.data[grab.MOVER], "Jump / Traverse")
        with patch.dict(pin(graph[734],"execute"), links=[]):
            with self.assertRaisesRegex(Unsupported, "broken pin"):
                grab.build(self.data)

    def test_oversize_radius(self):
        graph = nodes(self.data[grab.MOVER], "GetTraversalCheckInputs")
        radius = one(p for p in graph[707]["pins"] if "_TraceRadius_" in p["name"])
        with patch.dict(radius, default="1000"):
            with self.assertRaisesRegex(Unsupported, "trace dimensions"):
                grab.build(self.data)

    def test_broken_source_hit(self):
        graph = nodes(self.data["logic"],"TryTraversalAction")
        with patch.dict(pin(graph[153],"InitialHitResult"),links=[]):
            with self.assertRaises(ValueError):
                grab.build(self.data)


if __name__ == "__main__":
    main()
