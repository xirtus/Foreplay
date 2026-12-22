"""Run with python3 -B scripts/ue_toolchain_tests.py. No UE installation required."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import ue_toolchain as t
import ue_toolchain_houdini as h


class ToolchainTests(unittest.TestCase):
    def test_config_safety_profiles_and_arrays(self):
        result = t.config("""[First DeviceProfile]
+CVars=r.ShadowQuality=3
+CVars=r.PrivateCredential=12345
[Second DeviceProfile]
BaseProfileName=First
+AxisConfig=(AxisKeyName="sample",AxisProperties=(DeadZone=0.25,bInvert=False))
-Old=Hidden
[OnlineService]
bEnable=12345
""")
        self.assertEqual(result["profiles"], [[4, 1]])
        self.assertEqual(result["settings"][0][-1], {"r.ShadowQuality":3})
        self.assertEqual(result["settings"][3][-1], {"DeadZone":[.25],"bInvert":[False]})
        self.assertEqual(result["settings"][4][2],"remove")
        for marker in ["sample","Hidden","12345","Credential","First"]:
            self.assertNotIn(marker,json.dumps(result))

    def test_scoped_build_guards_and_closed_vocabularies(self):
        raw = """if (Target.bBuildEditor) {
PrivateDependencyModuleNames.Add("DoNotSave");
}
PublicDependencyModuleNames.Add("Other");
bExcludeEngineTestModules = true;
"""
        facts = t.compiled(raw,"csharp")
        self.assertEqual([d[-1] for d in facts["dependencies"]],[[1],[]])
        self.assertNotIn("DoNotSave",json.dumps(facts))
        xml = b'<BuildGraph><Node Name="A"/><Node Name="B" Requires="A;missing"/></BuildGraph>'
        self.assertEqual(t.build_xml(xml)["edges"],[[0,1,"Requires"]])
        self.assertEqual(t.build_xml(xml)["external_or_dynamic"],1)
        with self.assertRaises(ValueError):
            t.build_xml(b'<!DOCTYPE a [<!ENTITY b "data">]><a/>')

    def test_legacy_syntax_and_inert_scripts(self):
        data=t.python_facts("def f():\n print 'not retained'\n pressButton()\nf()\nraise Exception()")
        self.assertEqual(data["parser"],"ast_without_print")
        self.assertEqual(data["calls"][0][2],"hda_trigger")
        self.assertEqual(data["calls"][1][1],1)
        self.assertNotIn("not retained",json.dumps(data))
        shader=t.compiled("// RWBuffer\n[numthreads(8, 8, 1)] Texture2D input;","shader")
        self.assertEqual(shader["threads"],[[8,8,1]])
        self.assertEqual(dict(shader["resources"]),{"Texture2D":1})

    def test_routing_dots_parent_ports_and_cycles(self):
        result=h.network([
            (b"f/a",b"init",b"type = start"),
            (b"f/b",b"init",b"type = end"),
            (b"f/d",b"networkdotinit",b'{"input":"a 1 1"}'),
            (b"f/e",b"networkdotinit",b'{"input":"(d) 0 1"}'),
            (b"f/f",b"networkdotinit",b'{"input":"(f) 0 1"}'),
            (b"f/b",b"def",b'inputs\n{\n0 (e) 0 1\n1 (3) 0 1\n2 (f) 0 1\n3 "" 0 1\n}\n'),
            (b"f/b",b"parm",b"nearpoint(1, 2) data"),
        ])
        self.assertEqual(result["counts"]["unresolved"],1)
        self.assertEqual(result["counts"]["empty"],1)
        self.assertEqual(result["operations"]["sampling"],1)
        self.assertIn(["start","end",1,0,1],result["supplementary_edges"])
        self.assertIn(["$input","end",3,1,1],result["supplementary_edges"])
        with self.assertRaises(ValueError):
            list(h.records(b"broken"))

    def test_offline_roundtrip_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve()
            project = base/"project"
            project.mkdir()
            (project/"demo.uproject").write_text('{"Modules":[{"Name":"Sky","Type":"Runtime"}]}')
            (project/"demo.ini").write_text("[Settings]\n+CVars=r.Density=5\n")
            folder=base/"code"
            receipt=base/"code-index.json"
            db=t.idx.sqlite3.connect(":memory:")
            t.idx.index_project(db,project,None,"demo")
            t.idx.publish(db,folder,receipt)
            db.close()
            def run(arg):
                with patch.object(sys,"argv",["script","demo",arg]),patch.object(t.idx,"locations",return_value=(folder,receipt)),contextlib.redirect_stdout(io.StringIO()):
                    t.main()
            run(str(project))
            with self.assertRaises(ValueError):
                run(str(project))
            project.rename(base/"unavailable")
            run("--verify")
            public=base/"toolchain.json"
            self.assertEqual(json.loads(public.read_bytes())["selected"],2)
            public.write_text("{}")
            with self.assertRaises(ValueError):
                run("--verify")
            with self.assertRaises(ValueError):
                t.summary({}, {1:("file","config",4,None)})


if __name__=="__main__":
    unittest.main()
