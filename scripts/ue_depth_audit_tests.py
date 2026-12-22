"""Isolated tests for offline graph joins and file accounting."""
import sqlite3
import unittest
from ue_depth_audit import census
from ue_depth_audit_graphs import topology, graph_summary


def props(**kw):
    return {"properties": [{"name": k, "value": v} for k, v in kw.items()]}


def obj(i, kind, **kw):
    return {"id": i, "class": kind, **props(**kw)}


def summarize(*nodes, pins=(), edges=()):
    return graph_summary({"objects": nodes, "pin_links": pins, "pcg_edges": edges})


class DepthTests(unittest.TestCase):
    def test_topology(self):
        t = topology([(1, 2), (1, 2), (1, 3), (2, 1), (4, 5)], {1, 6})
        self.assertEqual(t, dict(branch_nodes=1, contains_cycle=1, connected_nodes=5,
                                 distinct_pairs=4, reachable_from_explicit_entry=3))

    def test_k2(self):
        a = obj(1, "K2Node_Event")
        b = obj(2, "K2Node_CallFunction")
        a["pins"] = b["pins"] = [{"id": 1, "category": "exec"}, {"id": 2, "category": "bool"}]
        t = summarize(a, b, pins=[(1, 1, 2, 1), (1, 2, 2, 2), (1, 1, 2, 2)])
        self.assertEqual(t["flow_roles"], {"event->call": 1})
        self.assertEqual(t["k2"]["reachable_from_explicit_entry"], 2)
        for key in ("mixed_pin_links", "flow_pin_links", "data_pin_links"):
            self.assertEqual(t["k2"][key], 1)
        with self.assertRaises(ValueError):
            summarize(a, a)

    def test_behavior(self):
        t = summarize(obj(1, "BehaviorTree", RootNode=2),
                      obj(2, "BTComposite_Sequence", Children=[props(ChildTask=3), props(ChildTask=-1)]),
                      obj(3, "Task", ParentNode=2), obj(4, "EnvQueryOption", Tests=[5, 7]),
                      obj(5, "EnvQueryTest_Distance"))
        self.assertEqual(t["bt"]["parent_backlink"], 1)
        self.assertEqual(t["bt"]["unresolved_child"], 1)
        self.assertEqual(t["eqs_tests"]["Distance"], 1)
        self.assertEqual(t["eqs"]["Tests_unresolved"], 1)

    def test_pcg(self):
        t = summarize(obj(1, "PCGGraph", InputNode=2), obj(2, "PCGGraphInputNode"),
                      obj(3, "PCGNode", SettingsInterface=4), obj(4, "SurfaceSampler"),
                      obj(5, "PCGNode", SettingsInterface=-1),
                      edges=[(2, 10, 11, 3, 12), (3, 13, 14, 5, 15)])
        self.assertEqual(t["pcg_stages"], {"boundary->sample": 1, "sample->external_or_missing": 1})
        self.assertEqual(t["pcg"]["reachable_from_explicit_entry"], 3)

    def test_census(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""CREATE TABLE files(path,kind,size,status);CREATE TABLE edges(kind);
            INSERT INTO files VALUES('a.UMAP','map',12,'tables_verified'),('b','other',1,'digest_only');""")
        r = dict(file_groups={"map": 1, "other": 1}, tree=dict(files=2, bytes=13),
                 package_imports={}, mounted_packages=1)
        self.assertEqual(census(db, r)["by_extension"][".umap"]["bytes"], 12)
        db.execute("UPDATE files SET status='error'")
        with self.assertRaises(ValueError):
            census(db, r)


if __name__ == "__main__":
    unittest.main()
