# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic UE tag boundaries and non-inference tests. Requires no original package."""
from collections import Counter, defaultdict
import json
import struct
import unittest

from ue_city_properties import Reader, Unsupported
from ue_surface_nodes import (SurfaceDecoder, native_levels, settings, unpack_input, vfx_links,
                              route_refs, inputs, EXCLUDED)
from ue_surface_recipes import ancestors, composition, distribution


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.decoder=SurfaceDecoder(dict(ue5=1018,names=["None","Desktop"],
            imports=[["","",0,"MaterialExpressionMultiply"],["","",0,"Texture2D"]],
            exports=[[-1,0,0,"a"],[-2,0,0,"b"]]))

    @staticmethod
    def expression(src=1,output=3,name=0,mask=1):
        return struct.pack("<9i",src,output,name,0,mask,1,0,1,0)

    def test_native_input_selectors_and_typed_color(self):
        wire=unpack_input(Reader(self.expression()),"ExpressionInput",self.decoder)
        self.assertEqual(wire["socket"],[1,3,11,False])
        for size in (4,16):
            data=Reader(self.expression()+struct.pack("<i",1)+bytes(size))
            item=unpack_input(data,"ColorMaterialInput",self.decoder)
            self.assertEqual(data.remaining(),0)
            self.assertEqual(item,{"socket":[1,3,11,True]})

    def test_corrupt_and_non_expression_references_rejected(self):
        for raw in (self.expression(2),self.expression(-1),self.expression(3),
                    self.expression(mask=3),self.expression(name=9),self.expression(output=-1),
                    self.expression()[:-1]):
            with self.assertRaises(Unsupported):
                unpack_input(Reader(raw),"ExpressionInput",self.decoder)
        sentinel=unpack_input(Reader(self.expression(0,-1)),"ExpressionInput",self.decoder)
        self.assertEqual(sentinel["socket"][:2],[0,-1])

    def test_typed_array_and_nested_input_names_are_redacted(self):
        wire={"socket":[1,0,0,False]}
        rows=[{"name":"Inputs","value":[wire,wire]},
              {"name":"vendor-label","value":{"properties":[{"name":"vendor-port","value":wire}]}}]
        links=inputs(rows,5,Counter())
        self.assertEqual(len(links),3)
        self.assertEqual(links[-1][3],"aux")
        self.assertNotIn("vendor",json.dumps(links))

    def test_lod_overrides_and_interval(self):
        c=Reader(struct.pack("<ifiiif",0,0.4,1,1,0,0.75))
        levels=native_levels(self.decoder,c,"PerPlatformFloat")
        self.assertEqual(c.remaining(),0)
        fields=settings([{"name":"ScreenSize","value":levels},
            {"name":"CullDistance","value":{"properties":[{"name":"Min","value":250}]}}],"StaticMesh")
        self.assertEqual(fields[-2:],[["ScreenSize.Desktop",0.75],["CullDistanceMin",250]])
        with self.assertRaises(Unsupported):
            native_levels(self.decoder,Reader(struct.pack("<iii",0,17,1)),"PerQualityLevelInt")

    def test_geometry_and_labels_never_become_settings(self):
        rows=[{"name":"Location","value":[1,2,3]},{"name":"Code","value":"opaque"},
              {"name":"URL","value":"private"},{"name":"BoxElems","value":[[1,2]]},
              {"name":"CollisionTraceFlag","value":"ECollisionTraceFlag::CTF_UseSimpleAsComplex"}]
        self.assertEqual(settings(rows,"BodySetup"),[["BoxElemsCount",1],["CollisionTraceFlag","CTF_UseSimpleAsComplex"]])
        self.assertTrue(EXCLUDED.search("Content/Weapons/Art.uasset"))
        self.assertFalse(EXCLUDED.search("Content/Greenery/Fern.uasset"))

    def test_vfx_link_requires_matching_guids_and_both_directions(self):
        a={"id":5,"class":"NiagaraNodeOp","pins":[{"id":"a","direction":1,"links":[[7,"b"]]}]}
        b={"id":7,"class":"NiagaraNodeOp","pins":[{"id":"b","direction":0,"links":[[5,"a"]]}]}
        c=Counter()
        self.assertEqual(vfx_links([a,b],c),[[5,0,7,0]])
        self.assertEqual(c["unpaired_pin_refs"],0)
        b["pins"][0]["links"]=[]
        self.assertEqual(vfx_links([a,b],c),[])
        self.assertEqual(c["unpaired_pin_refs"],1)

    def test_named_route_requires_both_identities(self):
        a={"id":1,"class":"MaterialExpressionNamedRerouteDeclaration",
           "properties":[{"name":"VariableGuid","value":"A"}]}
        b={"id":2,"class":"MaterialExpressionNamedRerouteUsage",
           "properties":[{"name":"Declaration","value":1},{"name":"DeclarationGuid","value":"A"}]}
        row={"objects":[a,b]}
        c=Counter()
        self.assertEqual(route_refs(row,{1,2},c),[[1,2]])
        b["properties"][1]["value"]="B"
        self.assertEqual(route_refs(row,{1,2},c),[])
        self.assertEqual(c["unresolved_reroute"],1)

    def test_only_connected_flow_counts_for_sampling(self):
        kinds={1:"MaterialExpressionTime",2:"MaterialExpressionTextureSample",
               3:"MaterialExpressionAdd",4:"MaterialEditorOnlyData"}
        def wire(src,dst,port):
            return [src,0,dst,port,0,0,False]
        row={"inputs":[wire(1,3,"A"),wire(2,3,"B"),wire(3,4,"Normal")],"reroutes":[],"wires":[]}
        result=defaultdict(Counter)
        composition(row,kinds,result)
        self.assertEqual(result["upstream_families"]["Normal.flow"],1)
        self.assertEqual(result["sample_ancestors"]["Normal.flow"],0)
        row["inputs"].append(wire(1,2,"Coordinates"))
        composition(row,kinds,result)
        self.assertEqual(result["sample_ancestors"]["Normal.flow"],1)
        self.assertEqual(ancestors({1:{2},2:{3},3:{2}},1),{1,2,3})

    def test_distributions_use_nearest_rank_with_repeated_values(self):
        self.assertEqual(distribution(Counter({1:4,2:2,5:4})),{"n":10,"p10":1,"p50":2,"p90":5})


if __name__=="__main__":
    unittest.main()
