"""Exercise graph and code counters with entirely synthetic inputs."""
import hashlib
from pathlib import Path
from contextlib import closing
import sqlite3
import tempfile
import unittest

from ue_rewrite_inventory import code_metrics, dependencies, pcg_topology, routes, source_metrics


class TechniqueTests(unittest.TestCase):
    def test_ownership_is_not_a_wire(self):
        package = {
            "imports": [["", "Class", 0, name] for name in
                        ("PCGGraph", "PCGNode", "PCGPin", "PCGEdge", "PCGDensityFilterSettings")],
            "exports": [[-1,0,0,""], [-2,0,1,""], [-3,0,2,""], [-4,0,3,""],
                        [-5,0,2,""], [-3,0,1,""]],
        }
        row = pcg_topology(package)
        self.assertEqual(row["PCGPin"], 2)
        self.assertEqual(row["PCGNode/PCGPin"], 1)
        self.assertEqual(row["PCGPin/PCGEdge"], 1)
        self.assertEqual(row["PCGNode/settings"], 1)
        package["exports"][1][2] = 77
        with self.assertRaises(ValueError):
            pcg_topology(package)

    def test_chain_requires_connected_nodes_with_owned_settings(self):
        objects = []
        for i, label in enumerate(("AttributeNoise", "DensityFilter", "TransformPoints",
                                   "StaticMeshSpawner"), 1):
            objects += [dict(id=i, outer=0, **{"class":"PCGNode"},
                             properties=[dict(name="SettingsInterface", value=i+10)]),
                        {"id":i+10, "outer":i, "class":f"PCG{label}Settings"}]
        objects.extend({"id":i, "class":"PCGEdge"} for i in range(21,25))
        wires = [[1,0,0,2,21],[2,0,0,3,22],[3,0,0,4,23],[1,0,0,2,24]]
        row = routes(objects, wires)
        self.assertEqual(row["noise_density_transform_spawn"], 1)
        self.assertEqual(row["reciprocal_edges"], 4)
        self.assertEqual(routes(objects, wires[:2])["noise_density_transform_spawn"], 0)
        objects[3]["outer"] = 0
        self.assertEqual(routes(objects, wires)["noise_density_transform"], 0)
        with self.assertRaises(ValueError):
            routes(objects, wires + [wires[0]])

    def test_local_edges_only_and_cycles(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE files (id, class);
                CREATE TABLE edges (src, dst, kind);
                INSERT INTO files VALUES(1,'Material'),(2,'Material'),(3,'MaterialFunction'),
                  (4,'Texture2D'),(5,'Unknown');
                INSERT INTO edges VALUES(1,3,'import'),(2,3,'import'),(3,4,'import'),
                  (4,1,'import'),(2,5,'name_candidate');
            """)
            mat = dependencies(db)["Material"]
        self.assertEqual(mat["direct_classes"], {"MaterialFunction":1})
        self.assertEqual((mat["shared_targets"], mat["downstream"]), (1,2))

    def test_source_markers_ignore_comments_and_literals(self):
        row = code_metrics('UFUNCTION(BlueprintCallable) void A(); // ParallelFor()\n'
                           'const char* p="LineTraceSingleByChannel"; SetTimer();', True)
        self.assertEqual(row["UFUNCTION"], 1)
        self.assertEqual(row["timers"], 1)
        self.assertEqual(row["worker_tasks"] + row["spatial_queries"], 0)

    def test_source_digest_gate(self):
        with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
            root = Path(folder).resolve()
            db.execute("CREATE TABLE files(path, sha256, kind)")
            db.execute("INSERT INTO files VALUES ('test.cpp',?,'code')",
                       (hashlib.sha256(b"").digest(),))
            (root/"test.cpp").write_bytes(b"")
            self.assertEqual(source_metrics(db, root)["files"], 1)
            (root/"test.cpp").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                source_metrics(db, root)


if __name__ == "__main__":
    unittest.main()
