"""No project archive needed. Run with PYTHONPATH=scripts."""
import hashlib
import json
from pathlib import Path
import sqlite3
import unittest

from ue_hyper_residency import MODULES, DEST, check, sources, summarize


class Evidence(unittest.TestCase):
    def test_nested_scope_and_separate_functions(self):
        result = summarize("instances",[(Path("demo.cpp"),"""
            void Unit::A(){ if (Ready()) { AddInstance(t); } GetInstanceTransform(); }
            bool Unit::B() const { return GetInstanceTransform(t); /* AddInstance(t); */ }
            void Unit::C(){ Log("GetInstanceTransform()"); AddInstance(x); }
        """)])
        self.assertEqual(result["files"]["qualified_definitions"],3)
        self.assertEqual(result["method_markers"]["batch"],2)
        self.assertEqual(result["method_markers"]["transform"],2)
        self.assertEqual(result["within_method"]["transform+batch"],1)
        self.assertNotIn("Unit",json.dumps(result))

    def test_unsafe_paths_and_changed_sources(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("create table files(path,sha256,size,kind)")
        plugin = MODULES["loading"]
        prefix = "Plugins/"+plugin+"/Source/"
        db.execute("insert into files values ('Other/Code.cpp',0,0,'code')")
        self.assertEqual(list(sources(db,DEST,plugin)),[])
        db.execute("insert into files values (?,0,0,'code')",(prefix+"../x.cpp",))
        with self.assertRaisesRegex(ValueError,"unsafe"):
            list(sources(db,DEST,plugin))
        # Point a synthetic digest check at this test module, never live source.
        from ue_rewrite_inventory import checked_file
        with self.assertRaisesRegex(ValueError,"changed"):
            checked_file(DEST,Path(__file__).name,hashlib.sha256(b"old").digest())

    def test_offline_rejects_missing_negative_control(self):
        gpu=json.loads((DEST/"gpu.json").read_text())
        data=json.loads((DEST/"evidence.json").read_text())
        check(data,data["database_sha256"],gpu)
        for key in ("wrong_winding_delta","fallback_delta","min_plot","validation_failures"):
            with self.assertRaisesRegex(ValueError,"GPU"):
                check(data,data["database_sha256"],dict(gpu,**{key:0}))


if __name__=="__main__":
    unittest.main()
