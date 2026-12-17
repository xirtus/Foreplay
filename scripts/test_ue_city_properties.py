# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic ABI fixtures only. No editor or Marketplace content required."""
import base64
import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest

import ue_city_properties as ue
import ue_hyper_quest as quest


def pack(fmt, *items):
    return struct.pack("<" + fmt, *items)


def text(s):
    return pack("i", len(s)+1) + s.encode() + b"\0"


def name(i):
    return pack("ii", i, 0)


def decoder(version=1010):
    return ue.Decoder({"ue5": version, "names": [
        "None", "RelativeLocation", "StructProperty", "Vector", "BoolProperty",
        "Switch", "ArrayProperty", "ObjectProperty", "Exec"], "imports": [0], "exports": [0, 0]})


def package():
    """Uncooked editor layout. Keep property stream distinct from native bytes."""
    h = bytearray(800)
    names = ["None", "RelativeLocation", "StructProperty", "Vector", "Class", "Package",
             "/Script/Engine", "SceneComponent", "PrivateRoot"]
    struct.pack_into("<I7i", h, 0, 0x9e2a83c1, -8, 0, 522, 1010, 0, 0, len(h))
    struct.pack_into("<7i", h, 32, 0, 0, len(names), 192, 0, 0, 0)
    struct.pack_into("<7i", h, 60, 0, 0, 1, 488, 1, 448, 600)
    struct.pack_into("<i", h, 148, 640)
    names_blob = b"".join(text(s)+bytes(4) for s in names)
    h[192:192+len(names_blob)] = names_blob
    struct.pack_into("<7i", h, 448, 6, 0, 4, 0, 0, 7, 0)
    tag = name(1)+name(2)+pack("ii", 24, 0)+name(3)+bytes(17)+pack("3d", 2, 4, -8)+name(0)
    extra = b"unrelated private binary"
    struct.pack_into("<7iqq", h, 488, -1, 0, 0, 0, 8, 0, 0, len(tag)+len(extra), len(h))
    struct.pack_into("<qq", h, 488+96, 0, len(tag))
    registry = pack("i", 1)+text("PrivateRoot")+text("SceneComponent")+pack("i", 1)+text("Role")+text("Test")
    h[640:648+len(registry)] = pack("q", 648+len(registry))+registry
    return bytes(h)+tag+extra


def obj(i, cls, **kwargs):
    return {"id": i, "class": cls, "properties": [{"name": k, "value": v} for k, v in kwargs.items()]}


class PropertyTest(unittest.TestCase):
    def test_collection_count_required_and_skips_are_explicit(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "plugin"
            source.mkdir()
            dest, receipt = folder / "archive", folder / "receipt.json"
            with self.assertRaisesRegex(ValueError, "expected"):
                ue.archive(source, dest, receipt, collection=True)
            row = ue.archive(source, dest, receipt, 0, collection=True)
            self.assertEqual(row["skip"], "no_packages")
            self.assertFalse(any(source.iterdir()))
            self.assertFalse(any(dest.iterdir()))
            with self.assertRaisesRegex(ValueError, "Skipped"):
                ue.verify(dest, row)

    def test_native_boundary_archive_and_privacy(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "input"
            root.mkdir()
            (root / "Test.uproject").touch()
            (root / "Content").mkdir()
            path = root / "Content/PrivateRoot.uasset"
            path.write_bytes(package())
            dest, receipt = Path(work) / "private", Path(work) / "receipt.json"
            with self.assertRaisesRegex(ValueError, "outside"):
                ue.archive(root, root / "private", receipt, 1)
            report = ue.archive(root, dest, receipt, 1)
            self.assertEqual(report["counts"]["total"]["explicit_transform_channels"], 1)
            self.assertEqual(report["counts"]["total"]["registry_tags"], 1)
            self.assertNotIn("PrivateRoot", receipt.read_text())
            self.assertEqual(ue.verify(dest, json.loads(receipt.read_text())), 1)
            altered = json.loads(receipt.read_text())
            altered["counts"]["total"]["pin_link_refs"] = 1
            with self.assertRaisesRegex(ValueError, "stream"):
                ue.verify(dest, altered)
            data = gzip.decompress((dest / "properties.jsonl.gz").read_bytes())
            self.assertNotIn(b"unrelated private binary", data)
            self.assertEqual(json.loads(data)["objects"][0]["properties"][0]["value"], [2, 4, -8])
            self.assertEqual((dest / "properties.jsonl.gz").stat().st_mode & 0o077, 0)
            with self.assertRaises(ValueError):
                ue.archive(root, dest, receipt, 2)
            report["uncompressed_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "stream"):
                ue.enrich(root, dest, receipt, report)

    def test_versioned_boolean_and_nested_reference_array(self):
        raw = (b"\0"+name(5)+name(4)+pack("iiB", 0, 0, 16)
               +name(1)+name(6)+pack("i", 1)+name(7)+pack("iiB", 0, 12, 0)
               +pack("iii", 2, 1, -1)+name(0))
        fields = ue.properties(decoder(1018), ue.Reader(raw))
        self.assertIs(fields[0]["value"], True)
        self.assertEqual(fields[1]["value"], [1, -1])
        with self.assertRaises(ue.Unsupported):
            ue.properties(decoder(1018), ue.Reader(raw[:-1]))

    def test_rejects_bad_reference_and_keeps_next_boundary(self):
        raw = name(1)+name(7)+pack("iiBi", 4, 0, 0, 77)+name(5)+name(4)+pack("iiBB", 0, 0, 1, 0)+name(0)
        fields = ue.properties(decoder(), ue.Reader(raw))
        self.assertEqual(fields[0]["opaque"], "reference")
        self.assertTrue(fields[1]["value"])

    def test_registry_offset_and_lengths(self):
        damaged = bytearray(package()[:800])
        struct.pack_into("<q", damaged, 640, 799)
        with self.assertRaises(ue.Unsupported):
            ue.registry(damaged, 192, 1010)
        with self.assertRaises(ue.Unsupported):
            ue.Reader(pack("i", -2)+b'x\0xx').string()

    def test_registry_before_dependency_flags(self):
        raw = bytearray(256)
        body = pack("i", 1)+text("Actor")+text("Class")+pack("i", 0)
        raw[200:200+len(body)] = body
        struct.pack_into("<iq4i", raw, 128-28, 200, 0, 0, 0, -1, 200+len(body))
        self.assertEqual(ue.registry(raw, 128, 0, 518)[0]["object"], "Actor")
        with self.assertRaises(ue.Unsupported):
            ue.registry(raw, 128, 0, 521)

    def test_sparse_transform_retains_only_authored_channels(self):
        d = decoder()
        d.names[1] = "Translation"
        raw = name(1)+name(2)+pack("ii", 24, 0)+name(3)+bytes(17)+pack("3d", 2, 4, -8)+name(0)
        c = ue.Reader(raw)
        channels = d.value(c, "StructProperty", [["Transform", []]], 0)
        self.assertEqual(ue.values(channels), {"Translation": (2, 4, -8)})
        self.assertEqual(c.remaining(), 0)

    def test_actor_descriptor_uses_versioned_bounds(self):
        versions = {ue.MAIN: 110, ue.SEASON: 10, ue.FORT: 121, ue.RELEASE: 42}
        data = pack("i", 4)
        for key, v in versions.items():
            data += pack("4Ii", *(int(key[i:i+8], 16) for i in range(0, 32, 8)), v)
        data += pack("i", 0)+text("None")*2+text("/Script/Engine")+text("Actor")
        data += bytes(16)+pack("i6d", 1, 1, 2, 3, 4, 5, 6)
        desc = ue.actor_desc(base64.b64encode(data))
        self.assertEqual(desc["bounds"], (1, 2, 3, 4, 5, 6))
        self.assertNotIn("actor_transform", desc)
        with self.assertRaises(ue.Unsupported):
            ue.actor_desc(base64.b64encode(data[:-2]))

    def test_pcg_edges_follow_owner_and_direction(self):
        a, b = obj(1, "PCGNode", OutputPins=[3]), obj(2, "PCGNode", InputPins=[4])
        p, q = obj(3, "PCGPin", Node=1, Edges=[5]), obj(4, "PCGPin", Node=2, Edges=[5])
        e = obj(5, "PCGEdge", InputPin=3, OutputPin=4)
        self.assertEqual(ue.graph([a, b, p, q, e])["pcg_edges"], [[1, 3, 4, 2, 5]])
        q["properties"].pop()
        self.assertFalse(ue.graph([a, b, p, q, e])["pcg_edges"])

    def test_blueprint_edges_require_reverse_guid(self):
        a, b = obj(1, "K2Node"), obj(2, "K2Node")
        a["pins"] = [dict(id="from", links=[[2, "to"]], direction=1)]
        b["pins"] = [dict(id="to", links=[[1, "from"]], direction=0)]
        self.assertEqual(ue.graph([a, b])["pin_links"], [[1, "from", 2, "to"]])
        b["pins"][0]["links"].clear()
        self.assertFalse(ue.graph([a, b])["pin_links"])

    def test_string_table_reference(self):
        raw = pack("IB", 0, 11)+name(5)+text("Key")
        c = ue.Reader(raw)
        self.assertEqual(decoder().text(c), {"string_table": "Switch", "key": "Key"})
        self.assertEqual(c.remaining(), 0)
        with self.assertRaises(ue.Unsupported):
            decoder().text(ue.Reader(raw[:-1]))

    def test_nested_formatted_labels(self):
        atom = pack("IBi", 0, 255, 1)+text("leaf")
        ordered = pack("IB", 0, 2)+atom+pack("iBq", 1, 0, -6)
        named = pack("IB", 0, 1)+atom+pack("i", 1)+text("slot")+bytes([4])+ordered
        c = ue.Reader(named)
        result = decoder().value(c, "TextProperty", [], 0)
        self.assertEqual(c.remaining(), 0)
        self.assertEqual(result["arguments"][0][2]["arguments"], [[0, 0, -6]])
        with self.assertRaises(ue.Unsupported):
            decoder().text(ue.Reader(named[:-1]))
        with self.assertRaises(ue.Unsupported):
            decoder().text(ue.Reader(pack("IB", 0, 2)*12+atom))

    def test_binary_pin_identity_and_map_terminal(self):
        d = decoder()
        d.versions = {ue.MAIN: 50, ue.RELEASE: 36}
        owner = pack("i4I", 1, 1, 2, 3, 4)
        empty_text = pack("IBi", 0, 255, 0)
        terminal = name(8)+name(0)+pack("4i", 0, 1, 0, 0)
        raw = (pack("iii", 0, 1, 0)+owner*2+name(8)+empty_text+pack("i", -1)
               +text("tiny")+bytes([1])+name(8)+name(0)+pack("iB", 0, 3)+terminal
               +bytes(12)+name(0)+bytes(16)+bytes(12)+text("value")+bytes(8)
               +empty_text+pack("4i", 0, 0, 1, 1)+bytes(20))
        c = ue.Reader(raw)
        pin = d.pins(c, 1, map_types=True)[0]
        self.assertEqual(pin["default"], "value")
        self.assertTrue(pin["terminal"]["const"])
        self.assertEqual(c.remaining(), 0)
        with self.assertRaisesRegex(ue.Unsupported, "identity"):
            d.pins(ue.Reader(raw), 2, map_types=True)
        with self.assertRaises(ue.Unsupported):
            d.pins(ue.Reader(raw[:-1]), 1, map_types=True)

    def test_pre_fname_pin_and_annotated_text(self):
        d = decoder(0)
        d.versions = {ue.EDITOR: 17, ue.BLUEPRINTS: 9}
        owner = pack("i4I", 1, 1, 2, 3, 4)
        empty = pack("IB", 0, 255)
        raw = (pack("iii", 0, 1, 0)+owner*2+text("Entry")+empty+text("tip")
               +bytes([1])+text("int")+text("")+pack("iiii", 0, 0, 0, 1)
               +bytes(12)+name(0)+bytes(16)+pack("i", 1)+bytes(12)
               +empty+pack("4i", 0, 0, 1, 1)+bytes(20))
        c = ue.Reader(raw)
        pin, = d.pins(c, 1)
        self.assertEqual((pin["name"], pin["container"], pin["wrapper"]), ("Entry", 1, False))
        self.assertEqual(c.remaining(), 0)
        d.versions[ue.FORT] = 260
        c = ue.Reader(pack("IB", 0, 0)+text("scope")+text("id")+text("label")+text("notes"))
        self.assertEqual(d.text(c), ["scope", "id", "label"])
        self.assertEqual(c.remaining(), 0)

    def test_tag_query_is_declarative_and_bounds_checked(self):
        # All descendants of slot 0, none of slot 1 and exact slot 2.
        token = bytes([0, 1, 5, 3, 2, 1, 0, 3, 1, 1, 7, 1, 2])
        def payload(stream):
            return ue.Reader(pack("ii", 0, 3)+name(1)+name(5)+name(8)
                             +pack("i", len(stream))+stream+text("")+text(""))
        d = decoder()
        query = d.tag_query(payload(token))
        self.assertEqual(query, {"condition": {"all": [
            {"all": [{"has": "RelativeLocation"}]}, {"none": [{"has": "Switch"}]},
            {"any": [{"exact": "Exec"}]}]}})
        with self.assertRaisesRegex(ue.Unsupported, "query_tag"):
            d.tag_query(payload(token[:-1]+b"\x09"))
        with self.assertRaisesRegex(ue.Unsupported, "query_tail"):
            d.tag_query(payload(token+b"\x00"))

    def test_tagged_query_and_numeric_graph_label(self):
        d = decoder(1018)
        d.names.extend(["TagName", "NameProperty", "TagDictionary", "GameplayTag",
                        "QueryTokenStream", "ByteProperty"])
        def typ(n, count=0):
            return name(n)+pack("i", count)
        def entry(key, kind, payload):
            return name(key)+kind+pack("iB", len(payload), 0)+payload
        tag = entry(9, typ(10), name(8))+name(0)
        dictionary = entry(11, typ(6, 1)+typ(2, 1)+typ(12), pack("i", 1)+tag)
        stream = entry(13, typ(6, 1)+typ(14), pack("i5B", 5, 0, 1, 1, 1, 0))
        raw = dictionary+stream+name(0)
        self.assertEqual(d.tagged_query(ue.Reader(raw), 1),
                         {"condition": {"any": [{"has": "Exec"}]}})
        with self.assertRaises(ue.Unsupported):
            d.tagged_query(ue.Reader(raw[:-1]), 1)
        value = d.text(ue.Reader(pack("IBBfii", 0, 4, 2, 0.25, 0, 0)))
        self.assertEqual(value, {"number": 0.25, "percent": False, "culture": ""})
        self.assertTrue(ue.blueprint_node("GameplayTagsK2Node_SwitchGameplayTag"))

    def test_tag_audit_counts_aliases_without_leaking_names(self):
        data = {"tags": ["Place.Town Hall"], "redirects": [
            ["Market", "Lobby"], ["Lobby", "place"], ["Other", "Not Found"]]}
        result = quest.tags_report(data)
        self.assertEqual(result["resolved"], 2)
        self.assertEqual(result["missing_destinations"], 1)
        self.assertEqual(result["with_implicit_parents"], 2)
        self.assertNotIn("Not Found", json.dumps(result))
        data["redirects"].append(["Not Found", "Other"])
        with self.assertRaisesRegex(ue.Unsupported, "redirect_cycle"):
            quest.tags_report(data)

    def test_box_delegates_and_excluded_channels(self):
        d = decoder(1018)
        def structure(kind, raw):
            return d.value(ue.Reader(raw), "StructProperty", [[kind, []]], 0)
        self.assertEqual(structure("Box", pack("6dB", -10, -9, 0, 1, 2, 3, 1))["max"], (1, 2, 3))
        self.assertFalse(structure("Box2f", pack("4fB", 9, 2, 1, 4, 0))["valid"])
        with self.assertRaisesRegex(ue.Unsupported, "box"):
            structure("Box2f", pack("4fB", 9, 2, 1, 4, 1))
        self.assertEqual(structure("DeprecateSlateVector2D", pack("2f", 1, 2)), (1, 2))
        with self.assertRaisesRegex(ue.Unsupported, "curve_payload_omitted"):
            structure("MovieSceneFloatChannel", b"not retained")
        raw = pack("ii", 1, -1)+name(8)
        self.assertEqual(d.value(ue.Reader(raw), "MulticastSparseDelegateProperty", [], 0),
                         [{"object": -1, "function": "Exec"}])
        with self.assertRaisesRegex(ue.Unsupported, "reference"):
            d.value(ue.Reader(pack("i", -4)+name(8)), "DelegateProperty", [], 0)

    def test_effect_variable_has_declaration_only(self):
        d = decoder(1018)
        d.versions[ue.NIAGARA] = 64
        raw = name(8)+name(0)+pack("i", 8)+b"contents"
        c = ue.Reader(raw)
        result = d.value(c, "StructProperty", [["NiagaraVariable", []]], 0)
        self.assertEqual(result, {"symbol": "Exec", "properties": [], "omitted_bytes": 8})
        self.assertEqual(c.remaining(), 0)
        with self.assertRaises(ue.Unsupported):
            d.value(ue.Reader(raw[:-1]), "StructProperty", [["NiagaraVariable", []]], 0)

    def test_legacy_commonui_map_requires_matching_outer(self):
        d = decoder(1008)
        d.names.extend(["GamepadInputOverrides", "MapProperty", "NameProperty"])
        body = pack("ii", 0, 1)+name(8)+name(0)
        data = (name(9)+name(10)+pack("ii", len(body), 0)+name(11)+name(2)+bytes(1)
                +body+name(0))
        for module in ("/Script/Other", "/Script/CommonUI"):
            field, = d.properties(ue.Reader(data), schema=(module, "CommonInputActionDataBase"))
            if module == "/Script/CommonUI":
                self.assertTrue(field["schema_type"])
                self.assertEqual(field["value"], [["Exec", {"properties": []}]])
            else:
                self.assertEqual(field["opaque"], "native")

    def test_instanced_struct_and_native_tags(self):
        d = decoder()
        raw = b"\xab"*4+bytes(1)+pack("ii", -1, 8)+name(0)
        self.assertEqual(d.instance(ue.Reader(raw), 1),
                         {"script_struct": -1, "size": 8, "properties": []})
        c = ue.Reader(pack("i", 2)+name(5)+name(8))
        self.assertEqual(d.value(c, "StructProperty", [["GameplayTagContainer", []]], 1),
                         {"tags": ["Switch", "Exec"]})

    def test_vault_keys_and_legacy_layout(self):
        for key in ("hyper-gamedev-suite", "moores-rpg", "lyra-starter-game", "voyager-fps"):
            vault, receipt = ue.destinations(key)
            self.assertEqual(vault.parts[-2:], (key, "properties"))
            self.assertEqual(receipt.parts[-2:], (key, "property-index.json"))
        with self.assertRaises(ValueError):
            ue.destinations("../unsafe")
        d = decoder(0)
        d.pkg["legacy_ver"] = -7
        d.header(bytes(20)+pack("ii", 0, 400)+text("")+bytes(12))
        self.assertEqual(d.versions, {})
        self.assertEqual([ue.export_stride(v) for v in [0,1004,1006,1010,1018]],
                         [104,108,96,112,112])

    def test_table_rule_threshold_is_nominated_not_always_maximum(self):
        rows = {
            "l": {"fields": dict(BuildingToken="A", LevelToken="base", F0Grammar="+",
                                MinWidthWorstCase=4, CornerSize=1, WallContribution=2)},
            "h": {"fields": dict(BuildingToken="A", LevelToken="eave", F0Grammar="*",
                                MinWidthWorstCase=7, CornerSize=1, WallContribution=5)},
            "s": {"fields": dict(BuildingToken="A", WorstLevelToken="base", MinWidth=4)}}
        stats = ue.facade_evidence([{"rows": rows}])
        self.assertEqual(stats["two_corners_plus_wall"], 2)
        self.assertEqual(stats["style_matches_named_level"], 1)
        self.assertEqual(stats["style_equals_level_max"], 0)

    def test_omitted_defaults_never_replace_opaque_override(self):
        row = {"properties": [{"name": "Unknown", "opaque": "native"},
                              {"name": "Count", "value": 0}]}
        ue.fill_defaults({"a": row}, {"Count": ("Count", 2), "Height": ("Height", 7),
                                      "Unknown": ("Unknown", 3)})
        self.assertEqual(row["fields"], {"Count": 0, "Height": 7})
        self.assertEqual(row["inherited"], ["Height"])


if __name__ == "__main__":
    unittest.main()
