#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read editor packages from a local UE project. Keep decoded records private.

Mirrors the wire contracts of FObjectExport (ObjectResource.cpp),
FPropertyTag (PropertyTag.cpp), UStruct::SerializeVersionedTaggedProperties
(Class.cpp), FWorldPartitionActorDesc::Serialize (WorldPartitionActorDesc.cpp),
and UEdGraphPin::Serialize (EdGraphPin.cpp) in UE 5.9. Never scan for guessed
floats or resynchronize on strings. Native tails and unsupported types are
counted explicitly. The property archive is data, not an executable graph.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
import struct
import sys
import tempfile

from ue_city_deep import package_group, read_package
from ue_city_inventory import project_files

REPO = Path(__file__).resolve().parents[1]


def destinations(key, collection=False):
    """Use a separate ignored vault and aggregate receipt for each project."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", key):
        raise ValueError("Use a project key made of lowercase letters, numbers, underscores or dashes")
    vault = "city-sample-5.9" if key == "city-sample" else key
    receipt = (REPO / "docs/ports/rewrite-source-audit/properties" / (key+".json")
               if collection else REPO / "docs/ports" / key / "property-index.json")
    return REPO / "port_mounts/port-archives" / vault / "properties", receipt

PRIVATE, PUBLIC = destinations("city-sample")
# ObjectVersion.h and the corresponding custom version .inl files.
MAIN = "697DD581E64F41ABAA4A51ECBEB7B628"
SEASON = "5B4C06B724634AF8805BBF70CDF5D0DD"
FORT = "601D1886AC644F84AA16D3DE0DEAC7D6"
RELEASE = "D89B5E4224BD4D468412ACA8DF641779"
RELEASE4 = "9C54D522A8264FBE9421074661B482D0"
EDITOR = "E4B068EDF49442E9A231DA0B2E46BB41"
FRAMEWORK = "CFFC743F43B04480939114DF171D2073"
BLUEPRINTS = "B0D832E41F894F0DACCF7EB736FD4AA2"
NIAGARA = "FCF57AFA50764283B9A9E658FFA02D32"
MAX_EXPORT = 16 << 20
CAP = 16384
NUMBERS = {"DoubleProperty": "d", "FloatProperty": "f", "IntProperty": "i",
           "UInt32Property": "I", "UInt16Property": "H", "Int16Property": "h",
           "Int8Property": "b", "Int64Property": "q", "UInt64Property": "Q"}
REFERENCES = {"ObjectProperty", "ClassProperty", "WeakObjectProperty", "InterfaceProperty"}
# TTransformStructOpsTypeTraits (Property.cpp) lacks WithSerializer. A
# property transform uses tagged Rotation / Translation / Scale3D fields
# with omitted defaults. Only native actor descriptors use ten raw doubles.
VECTORS = {"Vector": 3, "Rotator": 3, "Vector2D": 2, "Vector4": 4,
           "Quat": 4, "Plane": 4}
TRANSFORMS = {"RelativeLocation", "RelativeRotation", "RelativeScale3D", "Transform",
              "ActorTransform", "ComponentToWorld", "WorldTransform", "InstanceTransform"}
SYSTEMS = ("MassTraffic", "MassCrowd", "MassEntity", "ZoneGraph", "PointCloud",
           "RuleProcessor", "WorldPartition", "PCG", "Blueprint", "CitySampleMassCrowd",
           "GameplayAbility", "GameplayEffect", "GameplayCue", "AbilitySystem", "GameplayTag",
           "AttributeSet", "BehaviorTree", "StateTree", "EnhancedInput", "InputAction",
           "Quest", "Inventory", "Interaction", "EventTrigger", "TagMapper", "Dialogue")


class Unsupported(ValueError):
    pass


def require(ok, message="boundary"):
    if not ok:
        raise Unsupported(message)


class Reader:
    def __init__(self, data, start=0, stop=None):
        self.data, self.pos = data, start
        self.stop = len(data) if stop is None else stop
        require(0 <= start <= self.stop <= len(data))

    def remaining(self):
        return self.stop - self.pos

    def take(self, n):
        start = self.pos
        require(0 <= n <= self.remaining())
        self.pos += n
        return start

    def sub(self, n):
        return Reader(self.data, self.take(n), self.pos)

    def unpack(self, fmt):
        return struct.unpack_from("<" + fmt, self.data, self.take(struct.calcsize("<" + fmt)))

    def i(self):
        return struct.unpack_from("<i", self.data, self.take(4))[0]

    def byte(self):
        return self.data[self.take(1)]

    def flag(self):
        n = self.i()
        require(n in (0, 1), "boolean")
        return bool(n)

    def count(self, minimum=1):
        n = self.i()
        require(0 <= n <= CAP and n * minimum <= self.remaining(), "count")
        return n

    def guid(self):
        return "%08X%08X%08X%08X" % self.unpack("4I")

    def string(self):
        n = self.i()
        if not n:
            return ""
        width = 1 if n > 0 else 2
        require(abs(n) <= 4 << 20, "string_limit")
        p = self.take(abs(n) * width)
        require(self.data[self.pos-width:self.pos] == b"\x00" * width, "termination")
        try:
            return self.data[p:self.pos-width].decode("latin1" if n > 0 else "utf-16le")
        except UnicodeError as exc:
            raise Unsupported("encoding") from exc

    def utf8(self):
        n = self.i()
        require(0 <= n <= 4 << 20, "utf8_length")
        start = self.take(n)
        try:
            return self.data[start:self.pos].decode("utf8")
        except UnicodeError as exc:
            raise Unsupported("encoding") from exc

    def versions(self):
        n = self.count(20)
        keys = {self.guid(): self.i() for _ in range(n)}
        require(len(keys) == n, "custom_versions")
        return keys

    def floats(self, fmt):
        values = self.unpack(fmt)
        require(all(map(math.isfinite, values)), "nonfinite")
        return values


def actor_desc(encoded):
    """Decode a versioned descriptor prefix. Never infer transforms from bounds."""
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise Unsupported("descriptor_encoding") from exc
    c = Reader(data)
    versions = c.versions()
    main, season, fort, release = (versions.get(k, -1) for k in (MAIN, SEASON, FORT, RELEASE))
    require(main >= 0 and release >= 0, "descriptor_version")
    require(fort < 88 or not c.flag(), "class_descriptor")

    def path():
        return [c.string(), c.string()] if main >= 88 else [c.string()]

    row = {"versions": versions}
    if season >= 5:
        row["base"] = path()
    row["native"] = path()
    row["guid"] = c.guid()
    if season >= 11:
        q = c.floats("10d")
        require(abs(sum(a*a for a in q[:4]) - 1.) < 0.0001, "descriptor_rotation")
        row["relative_transform" if fort >= 177 else "actor_transform"] = q
    if release < 28:
        row["bounds"] = c.floats("6f")
    elif fort < 156:
        if fort < 96 or c.flag():
            row["bounds"] = c.floats("6d")
    elif fort < 177:
        for name in ("runtime_box", "editor_box"):
            box = c.floats("6d")
            valid = c.byte()
            require(valid <= 1, "box")
            if valid:
                require(all(a <= b for a, b in zip(box, box[3:])), "box")
                row[name] = box
    if "bounds" in row:
        require(all(x >= 0 for x in row["bounds"][3:]), "bounds")
    row["native_tail_bytes"] = c.remaining()
    return row


def registry(header, name_offset, version, ue4=522):
    # FPackageFileSummary tail for empty chunk lists. The dependency offset
    # must coincide *exactly* with the end of all asset-tag records.
    tail = 28 + (4 if version >= 1001 else 0) + (8 if version >= 1002 else 0)
    tail += 4 if version >= 1009 else 0
    summary = Reader(header, name_offset-tail, name_offset)
    offset = summary.i()
    summary.take(12)
    require(summary.i() == 0, "chunk_ids")
    require(name_offset < offset < len(header), "registry_offset")
    c = Reader(header, offset)
    if ue4 >= 521:  # VER_UE4_ASSETREGISTRY_DEPENDENCYFLAGS
        end, = c.unpack("q")
    else:
        # Earlier editor packages end directly at the preload table.
        summary.i()
        end = summary.i()
    require(c.pos <= end <= len(header), "registry_end")
    c.stop = end
    rows = []
    for _ in range(c.count(12)):
        path, cls = c.string(), c.string()
        tags = [[c.string(), c.string()] for _ in range(c.count(8))]
        row = {"object": path, "class": cls, "tags": tags}
        for k, v in tags:
            if k == "ActorMetaData":
                try:
                    row["descriptor"] = actor_desc(v)
                except Unsupported as exc:
                    row["descriptor_error"] = str(exc)
        rows.append(row)
    require(not c.remaining(), "registry_tail")
    return rows


class Decoder:
    def __init__(self, pkg):
        self.pkg = pkg
        self.version = pkg["ue5"]
        self.names = pkg["names"]
        self.low, self.high = -len(pkg["imports"]), len(pkg["exports"])
        self.budget = CAP
        self.soft = []
        self.versions = {}

    def name(self, c):
        idx, number = c.unpack("ii")
        require(0 <= idx < len(self.names) and number >= 0, "name")
        s = self.names[idx]
        return s if not number else f"{s}_{number-1}"

    def ref(self, c):
        n = c.i()
        require(self.low <= n <= self.high, "reference")
        return n

    def typename(self, c, depth=0):
        require(depth < 12, "type_depth")
        name, n = self.name(c), c.i()
        require(0 <= n <= 16, "type_arity")
        return [name, [self.typename(c, depth+1) for _ in range(n)]]

    def tag(self, c):
        name = self.name(c)
        if name == "None":
            return None
        row = {"name": name}
        if self.version >= 1012:
            kind, args = self.typename(c)
            size, flags = c.i(), c.byte()
            require(not flags & ~63, "flags")
            index = c.i() if flags & 1 else 0
        else:
            kind = self.name(c)
            size, index = c.unpack("ii")
            args, flags = [], 0
            if kind == "StructProperty":
                args.append([self.name(c), []])
                row["struct_guid"] = c.guid()
            elif kind == "BoolProperty":
                b = c.byte()
                require(b <= 1, "boolean")
                flags = b << 4
            elif kind in {"ByteProperty", "EnumProperty", "ArrayProperty",
                          "SetProperty", "MapProperty"}:
                args.append([self.name(c), []])
                if kind == "MapProperty":
                    args.append([self.name(c), []])
            has_guid = c.byte()
            require(has_guid <= 1, "guid")
            flags |= has_guid << 1
            if self.version == 1011:
                flags |= 4
        require(kind.endswith("Property") and size >= 0 and index >= 0, "tag")
        if index:
            row["index"] = index
        if flags & 2:
            row["guid"] = c.guid()
        if flags & 4:
            ext = c.byte()
            require(not ext & ~6, "property_extensions")
            if ext & 2:
                row["override"] = [c.byte(), c.flag()]
            if ext & 4:
                row["external"] = c.flag()
        if flags:
            row["flags"] = flags
        if args:
            row["params"] = args
        row.update(type=kind, size=size)
        return row

    def properties(self, c, depth=0, *, schema=None):
        require(depth < 16, "nesting")
        entries = []
        while True:
            row = self.tag(c)
            if row is None:
                return entries
            self.budget -= 1
            require(self.budget >= 0, "budget")
            body = c.sub(row["size"])
            row["offset"] = body.pos
            kind = row["type"]
            # CommonUITypes.h, FCommonInputActionDataBase::GamepadInputOverrides.
            # Legacy map tags carry only the broad value type. Supply it only
            # for this exact imported struct and this direct row field.
            if (self.version < 1012 and schema == ("/Script/CommonUI", "CommonInputActionDataBase")
                    and row["name"] == "GamepadInputOverrides" and kind == "MapProperty"
                    and row.get("params") == [["NameProperty", []], ["StructProperty", []]]):
                row["params"][1][1] = [["CommonInputTypeInfo", []]]
                row["schema_type"] = True
            flags = row.get("flags", 0)
            try:
                require(not flags & 32, "skipped")
                require(row["name"].casefold() not in {
                    "code", "customhlsl", "scriptbytecode", "bytecode", "shadercode",
                    "expressionsource", "querytokenstream", "script", "codebody"}, "code_omitted")
                if kind == "BoolProperty":
                    value = bool(flags & 16)
                else:
                    value = self.value(body, kind, row.get("params", []), depth+1)
                require(not body.remaining(), "value_tail")
                row["value"] = value
            except Unsupported as exc:
                row["opaque"] = str(exc)
            entries.append(row)

    def tag_query(self, c):
        # FGameplayTagQuery::Serialize / FQueryEvaluator::EvalExpr,
        # GameplayTagContainer.cpp. Store declarative operands only.
        require(c.i() == 0, "query_version")
        tags = [self.name(c) for _ in range(c.count(8))]
        tokens = c.sub(c.count())
        c.string()
        c.string()
        return self.query_tree(tokens, tags)

    def tagged_query(self, c, depth):
        # FGameplayTagQuery has a separate native serializer, but in an
        # editor FStructProperty the dictionary and stream are tagged fields.
        tags, tokens, version = [], Reader(b""), 0
        seen = set()
        while (field := self.tag(c)) is not None:
            key = field["name"]
            require(key not in seen, "duplicate_query_field")
            seen.add(key)
            data = c.sub(field["size"])
            if key == "TagDictionary" and field["type"] == "ArrayProperty":
                args = field.get("params", [])
                require(len(args) == 1 and args[0][0] == "StructProperty", "query_dictionary")
                if self.version >= 1012:
                    require(args[0][1] and args[0][1][0][0] == "GameplayTag", "query_dictionary")
                entries = self.value(data, field["type"], args, depth+1)
                require(all(isinstance(e, dict) and e.get("tag") for e in entries), "query_tag")
                tags = [e["tag"] for e in entries]
            elif key == "QueryTokenStream" and field["type"] == "ArrayProperty":
                require(field.get("params") == [["ByteProperty", []]], "query_bytes")
                tokens = data.sub(data.count())
            elif key == "TokenStreamVersion" and field["type"] == "IntProperty":
                version = data.i()
            elif key in ("AutoDescription", "UserDescription") and field["type"] == "StrProperty":
                data.string()
            else:
                raise Unsupported("query_field")
            require(not data.remaining(), "query_field_tail")
        require(version == 0 or (version == -1 and not tokens.remaining()), "query_version")
        return self.query_tree(tokens, tags)

    @staticmethod
    def query_tree(tokens, tags):
        if not tokens.remaining():
            return {"condition": None}
        require(tokens.byte() == 0, "query_version")
        root = tokens.byte()
        require(root <= 1, "query_root")

        def expression(level):
            require(level <= 32, "query_depth")
            op, n = tokens.byte(), tokens.byte()
            require(1 <= op <= 8, "query_operation")
            mode = ("any", "all", "none")[(op-1) % 3]
            if 4 <= op <= 6:
                return {mode: [expression(level+1) for _ in range(n)]}
            refs = [tokens.byte() for _ in range(n)]
            require(all(i < len(tags) for i in refs), "query_tag")
            return {mode: [{"exact" if op >= 7 else "has": tags[i]} for i in refs]}

        tree = expression(0) if root else None
        require(not tokens.remaining(), "query_tail")
        return {"condition": tree}

    def instance(self, c, depth):
        # FInstancedStruct::Serialize, StructUtils/InstancedStruct.cpp.
        if self.versions.get("E21E1CAAAF47425E89BF6AD44C44A8BB", -1) < 0:
            if c.remaining() >= 4 and c.data[c.pos:c.pos+4] == b"\xab"*4:
                c.take(4)
            require(c.byte() == 0, "instance_version")
        kind = self.ref(c)
        data = c.sub(c.i())
        entry = {"script_struct": kind, "size": data.remaining()}
        if data.remaining():
            try:
                fields = self.properties(data, depth)
                require(not data.remaining(), "instance_tail")
                entry["properties"] = fields
            except Unsupported as exc:
                entry["opaque_struct"] = str(exc)
        return entry

    def value(self, c, kind, args, depth):
        require(depth < 16, "nesting")
        if kind in NUMBERS:
            return c.floats(NUMBERS[kind])[0]
        if kind in REFERENCES:
            return self.ref(c)
        # PropertyDelegate.cpp and PropertyMulticastDelegate.cpp. Signed
        # object references and names only. A dynamic argument payload is
        # rejected by the enclosing exact-length check.
        if kind in ("DelegateProperty", "MulticastDelegateProperty",
                    "MulticastInlineDelegateProperty", "MulticastSparseDelegateProperty"):
            count = 1 if kind == "DelegateProperty" else c.count(12)
            return [{"object": self.ref(c), "function": self.name(c)} for _ in range(count)]
        if kind == "ByteProperty" and (not args or args[0][0] == "None"):
            return c.byte()
        if kind in ("NameProperty", "EnumProperty", "ByteProperty"):
            return self.name(c)
        if kind == "BoolProperty":
            b = c.byte()
            require(b <= 1, "boolean")
            return bool(b)
        if kind == "StrProperty":
            return c.string()
        if kind == "TextProperty":
            return self.text(c)
        if kind in ("SoftObjectProperty", "SoftClassProperty"):
            if self.version >= 1008:
                i = c.i()
                require(0 <= i < len(self.soft), "soft_index")
                return self.soft[i]
            return [self.name(c), c.string()]
        if kind == "StructProperty" and args:
            t = args[0][0]
            if t in ("MovieSceneFloatChannel", "MovieSceneDoubleChannel", "RichCurveKey"):
                raise Unsupported("curve_payload_omitted")
            if t in ("NiagaraVariable", "NiagaraVariableBase"):
                # FNiagaraVariableBase::Serialize and FNiagaraVariable::Serialize
                # (NiagaraModule.cpp). Keep only the typed declaration.
                require(self.versions.get(NIAGARA, -1) >= 64, "legacy_variable")
                variable = {"symbol": self.name(c), "properties": self.properties(c, depth)}
                if t == "NiagaraVariable":
                    variable["omitted_bytes"] = c.i()
                    c.take(variable["omitted_bytes"])
                return variable
            if t == "EdGraphPinType":
                return self.pin_type(c)
            if t == "DeprecateSlateVector2D":  # SlateVector2.cpp
                return c.floats("2f")
            if t in ("Box", "Box2D", "Box2f", "Box2d", "Box3f", "Box3d"):
                # TBox::Serialize and TBox2::Serialize (Box.h, Box2D.h)
                dim = 2 if t.startswith("Box2") else 3
                single = t.endswith("f") or (t in ("Box", "Box2D") and self.version < 1004)
                coords = c.floats(str(2*dim) + ("f" if single else "d"))
                valid = c.byte()
                require(valid <= 1, "box")
                require(not valid or all(a <= b for a,b in zip(coords[:dim], coords[dim:])), "box")
                return {"min": coords[:dim], "max": coords[dim:], "valid": bool(valid)}
            if t == "Guid":
                return c.guid()
            if t == "GameplayTag":
                fields = self.properties(c, depth)
                if not fields:
                    return {"tag": None}
                require(len(fields) == 1 and fields[0]["name"] == "TagName"
                        and fields[0]["type"] == "NameProperty" and "value" in fields[0], "tag_name")
                return {"tag": fields[0]["value"]}
            if t == "GameplayTagContainer":
                return {"tags": [self.name(c) for _ in range(c.count(8))]}
            if t == "GameplayTagQuery":
                return self.tagged_query(c, depth)
            if t == "InstancedStruct":
                return self.instance(c, depth)
            if t in ("SoftObjectPath", "SoftClassPath"):
                return self.value(c, "SoftObjectProperty", [], depth+1)
            if t in VECTORS:
                return c.floats(str(VECTORS[t]) + ("d" if self.version >= 1004 else "f"))
            if t in ("Vector3f", "Vector3d", "Vector2f", "Vector2d", "Vector4f",
                     "Vector4d", "Quat4d", "Quat4f", "Rotator3f", "Rotator3d"):
                return c.floats(t[-2:])
            if t in {"LinearColor", "IntPoint", "IntVector", "Color"}:
                return c.floats({"LinearColor": "4f", "IntPoint": "2i",
                                 "IntVector": "3i", "Color": "4B"}[t])
            return {"properties": self.properties(c, depth)}
        if kind in ("ArrayProperty", "SetProperty", "MapProperty") and args:
            if kind != "ArrayProperty":
                require(c.i() == 0, "container_removals")
            n = c.count(0)
            element = args[0]
            require(element[0] != "ByteProperty" or n <= 256, "binary_array")
            if kind == "ArrayProperty" and element[0] == "StructProperty" and self.version < 1012:
                tag = self.tag(c)
                require(tag and tag["type"] == "StructProperty", "struct_array")
                element = ["StructProperty", tag["params"]]
            require(n <= self.budget, "budget")
            self.budget -= n
            if kind == "MapProperty":
                require(len(args) == 2, "map")
                return [[self.value(c, *arg, depth+1) for arg in args] for _ in range(n)]
            return [self.value(c, *element, depth+1) for _ in range(n)]
        raise Unsupported("native")

    def header(self, header):
        legacy = self.pkg["legacy_ver"]
        c = Reader(header, 48 if legacy <= -9 else (24 if legacy <= -8 else 20))
        self.versions = c.versions()
        if self.pkg["legacy_ver"] > -9:
            c.take(4)
        c.string()
        c.take(12)
        self.soft = []
        if self.version >= 1008:
            n, off = c.unpack("ii")
            require(0 <= n <= 200000, "path_table")
            if n:
                paths = Reader(header, off)
                subpath = paths.utf8 if self.versions.get(FORT, -1) >= 192 else paths.string
                self.soft = [[self.name(paths), self.name(paths), subpath()] for _ in range(n)]

    def text(self, c, depth=0):
        # FTextHistory_NamedFormat/OrderedFormat::Serialize (TextHistory.cpp)
        # and FFormatArgumentValue (Text.cpp). Preserve data, never format it.
        require(depth < 12, "text_depth")
        flags, history = c.unpack("IB")
        if history == 255:
            if not self.version and self.versions.get(EDITOR, -1) < 32:
                return ""
            return c.string() if c.flag() else ""
        if history == 0:
            fields = [c.string(), c.string(), c.string()]
            if self.versions.get(FORT, -1) >= 260:
                c.string()  # AddDevNotesToFText, translator notes omitted
            return fields
        if history in (1, 2):
            fmt = self.text(c, depth+1)
            args = []
            for i in range(c.count(5)):
                key = c.string() if history == 1 else i
                kind = c.byte()
                require(kind < 6, "text_argument")
                value = (self.text(c, depth+1) if kind == 4
                         else c.floats("qQfdxQ"[kind])[0])
                args.append([key, kind, value])
            return {"format": fmt, "arguments": args, "named": history == 1}
        if history in (4, 5):
            # FTextHistory_FormatNumber::Serialize. Explicit formatting
            # option records are versioned separately and remain opaque.
            kind = c.byte()
            require(kind < 4, "text_number")
            number = c.floats("qQfd"[kind])[0]
            require(not c.flag(), "text_number_options")
            return {"number": number, "percent": history == 5, "culture": c.string()}
        if history == 11:
            # FTextHistory_StringTableEntry::Serialize (TextHistory.cpp).
            # Preserve the table address and lookup key without resolving text.
            return {"string_table": self.name(c), "key": c.string()}
        raise Unsupported("text_history")

    def pin_ref(self, c):
        if c.flag():
            return None
        node = self.ref(c)
        require(node > 0, "pin_node")
        return [node, c.guid()]

    def pin_type(self, c, *, map_types=True):
        framework = self.versions.get(FRAMEWORK, -1)
        named = self.version or framework >= 31
        wrapper = self.version or self.versions.get(RELEASE4, -1) >= 32
        row = {}
        row["category"] = self.name(c) if named else c.string()
        row["subcategory"] = self.name(c) if named else c.string()
        row["object"] = self.ref(c)
        packed = self.version or framework >= 26
        advanced = self.versions.get(BLUEPRINTS, -1) >= 6
        row["container"] = c.byte() if packed else (3 if advanced and c.flag() else 0)
        require(row["container"] <= 3, "pin_container")
        if row["container"] == 3:
            if not map_types:
                raise Unsupported("map_pin")
            row["terminal"] = {"category": self.name(c), "subcategory": self.name(c),
                               "object": self.ref(c), "const": c.flag(),
                               "weak": c.flag(), "wrapper": c.flag()}
        if not packed:
            is_set = advanced and c.flag()
            is_array = c.flag()
            require(is_array + is_set + (row["container"] == 3) <= 1, "pin_container")
            row["container"] = 1 if is_array else 2 if is_set else row["container"]
        row["reference"], row["weak"] = c.flag(), c.flag()
        row["member"] = [self.ref(c), self.name(c), c.guid()]
        row["const"], row["wrapper"] = c.flag(), c.flag() if wrapper else False
        if self.versions.get(RELEASE, -1) >= 36:
            row["single_precision"] = c.flag()
        return row

    def pins(self, c, owner, *, map_types=False):
        framework = self.versions.get(FRAMEWORK, -1)
        named = self.version or framework >= 31
        # UObject's optional object GUID precedes UEdGraphNode::Pins.
        if c.flag():
            c.guid()
        records = []
        for _ in range(c.count(4)):
            ref = self.pin_ref(c)
            if not ref:
                continue
            require(ref == [self.ref(c), c.guid()] and ref[0] == owner, "pin_identity")
            row = {"id": ref[1], "name": self.name(c) if named else c.string(),
                   "label": self.text(c)}
            if self.versions.get(MAIN, -1) >= 50:
                row["source_index"] = c.i()
            row["tooltip"] = c.string()
            row["direction"] = c.byte()
            require(row["direction"] <= 1, "pin_direction")
            row.update(self.pin_type(c, map_types=map_types))
            row["default"] = c.string()
            row["autodefault"] = c.string()
            row["default_object"] = self.ref(c)
            row["default_text"] = self.text(c)
            for field in ("links", "children"):
                row[field] = [self.pin_ref(c) for _ in range(c.count(4))]
            row["parent"] = self.pin_ref(c)
            row["through"] = self.pin_ref(c)
            row["persistent"] = c.guid()
            row["flags"] = c.unpack("I")[0]
            records.append(row)
        require(len({p["id"] for p in records}) == len(records), "duplicate_pin")
        return records


def export_stride(v):
    return 104 + 4 * (v >= 1003) - 16 * (v >= 1005) + 4 * (v >= 1006) + 16 * (v >= 1010)


def object_class(pkg, index):
    if index < 0:
        return pkg["imports"][-index-1][3]
    if index > 0:
        return pkg["exports"][index-1][3]
    return "Class"


def properties(dec, c, *, point_data=False):
    # A single PCG point can have many nested attributes and a transform.
    # Keep the byte cap, nesting cap and per-array element limit unchanged.
    dec.budget = 16 * CAP if point_data else CAP
    if dec.version >= 1011:
        control = c.byte()
        require(control in (0, 2), "class_extensions")
        if control:
            c.byte()
    return dec.properties(c)

# Omit native payloads and mesh, texture, sound and animation asset bodies.
# Actors/components may reference a model by signed object index only.
ART = {"FontFace", "StaticMesh", "SkeletalMesh", "GeometryCollection", "SoundWave", "Texture2D",
       "TextureCube", "Texture2DArray", "AnimSequence", "LandscapeHeightfieldCollisionComponent",
       "StaticMeshDescription", "MeshDescription", "SkeletalMeshDescription", "Model",
       "StaticMeshEditorData", "SkeletalMeshEditorData", "NaniteAssemblyData"}
NODES = ("AnimGraphNode", "EdGraphNode", "PCGEditorGraphNode", "AnimStateNode",
         "AnimStateEntryNode", "AnimStateTransitionNode", "AnimStateAliasNode",
         "AnimStateConduitNode", "EnvironmentQueryGraphNode", "SoundCueGraphNode",
         "BehaviorTreeGraphNode")


def blueprint_node(kind):
    # Native derived classes can carry a module prefix, e.g. GameplayTagsK2Node_...
    return kind.startswith("K2Node") or "K2Node_" in kind


def decode_export(file, h, dec, index):
    pkg = dec.pkg
    cls, _, outer, name = pkg["exports"][index-1]
    kind = object_class(pkg, cls)
    row = {"id": index, "class": kind, "name": name, "outer": outer}
    version = dec.version
    pos = pkg["summary"]["export_offset"] + (index-1) * export_stride(version)
    try:
        head = Reader(h, pos, pos+export_stride(version))
        require(head.i() == cls, "stride")
        head.take(12)
        row["name"] = dec.name(head)
        head.take(4)
        size, start = head.unpack("qq")
        row["serial_bytes"] = size
        require(size >= 0 and len(h) <= start <= pkg["file_size"]-size, "serial_range")
        if kind in ART:
            row["status"] = "art_omitted"
            return row
        begin, end = (0, size)
        if version >= 1010:
            begin, end = struct.unpack_from("<qq", h, pos+96)
            require(0 <= begin <= end <= size, "script_range")
        if begin == end:
            row["status"] = "no_script"
            return row
        require(0 < end-begin <= MAX_EXPORT, "export_limit")
        node = (blueprint_node(kind) or kind.startswith(NODES)) and not kind.startswith("AnimGraphNodeBinding")
        n = (size if node and size <= MAX_EXPORT else end)-begin
        file.seek(start+begin)
        body = file.read(n)
        require(len(body) == n, "truncated")
        c = Reader(body, 0, end-begin)
        tags = properties(dec, c, point_data=kind == "PCGPointData")
        require(version < 1010 or not c.remaining(), "script_tail")
        row.update(status="tagged", properties=tags, property_offset=start+begin,
                   property_bytes=c.pos, other_bytes=size-c.pos)
        if node:
            c.stop = len(body)
            try:
                row["pins"] = dec.pins(c, index, map_types=True)
                row["pin_tail_bytes"] = c.remaining()
            except Unsupported as exc:
                row["pin_error"] = str(exc)
    except Unsupported as exc:
        row["status"] = str(exc)
    return row


def values(row):
    return {p["name"]: p["value"] for p in row.get("properties", ()) if "value" in p}


def graph(objects):
    # UE PCG's InputPin member can point to an upstream output. Orient
    # edges using both node arrays and verify both back-references.
    by_id = {o["id"]: o for o in objects}
    ports = {}
    pins = {}
    for o in objects:
        i = o["id"]
        for p in o.get("pins", ()):
            pins[(i, p["id"])] = p
        if o["class"].startswith("PCG"):
            props = values(o)
            for side in ("InputPins", "OutputPins"):
                seq = props.get(side)
                if isinstance(seq, list):
                    for k in seq:
                        if type(k) is int and by_id.get(k, {}).get("class") == "PCGPin":
                            port = values(by_id[k])
                            if port.get("Node") == i:
                                ports[k] = (i, side, port)
    links, routes = [], []
    for key, pin in pins.items():
        if pin["direction"] != 1:
            continue
        for dst in pin["links"]:
            if dst:
                target = pins.get(tuple(dst))
                if target and not target["direction"] and list(key) in target["links"]:
                    links.append([*key, *dst])
    for edge in objects:
        if edge["class"] != "PCGEdge":
            continue
        p = values(edge)
        a, b = p.get("InputPin"), p.get("OutputPin")
        if type(a) is not int or type(b) is not int or a not in ports or b not in ports:
            continue
        if ports[a][1] == "InputPins":
            a, b = b, a
        i, j = ports[a], ports[b]
        if i[1] != "OutputPins" or j[1] != "InputPins":
            continue
        if all(isinstance(port.get("Edges"), list) and edge["id"] in port["Edges"]
               for port in (i[2], j[2])):
            routes.append([i[0], a, b, j[0], edge["id"]])
    return {"pin_links": links, "pcg_edges": routes}


def decode(path, rel):
    status, pkg = read_package(path, path.stat().st_size)
    row = {"path": rel.as_posix(), "group": package_group(rel), "status": status}
    if not pkg:
        return row
    v = pkg["ue5"]
    summary = pkg["summary"]
    row.update(version=v, exports=summary["export_count"], primary=pkg["primary_class"])
    if v and not 1000 <= v <= 1018 or pkg["ue4"] < 510 or summary["header_bytes"] > 32 << 20:
        row["status"] = "unsupported_summary"
        return row
    with path.open("rb") as f:
        header = f.read(summary["header_bytes"])
        try:
            row["assets"] = registry(header, summary["name_offset"], v, pkg["ue4"])
        except Unsupported as exc:
            row["registry_error"] = str(exc)
        d = Decoder(pkg)
        try:
            d.header(header)
        except Unsupported as exc:
            row["status"] = "bad_header_" + str(exc)
            return row
        objects = [decode_export(f, header, d, i+1) for i in range(summary["export_count"])]
    row["objects"] = objects
    row.update(graph(objects))
    # Signed FPackageIndex values resolve within this record. Negative values
    # refer to the one-based import number, positive values to export IDs.
    row["imports"] = pkg["imports"]
    evidence = "\n".join([str(rel), *(x[3] for x in pkg["imports"]),
                          *(o["class"] for o in objects)]).casefold()
    markers = {key for key in SYSTEMS if key.casefold() in evidence}
    if "__ExternalActors__" in rel.parts:
        markers.add("WorldPartition")
    if any(word in str(rel).lower() for word in ("building", "facade", "roof", "cityblock")):
        markers.add("building_path")
    row["markers"] = sorted(markers)
    return row


def nested(value):
    if isinstance(value, dict):
        for p in value.get("properties", ()):
            yield p
            yield from nested(p.get("value"))
    elif isinstance(value, list):
        for item in value:
            yield from nested(item)


def measure(row, counters):
    bucket = Counter(packages=1, exports=row.get("exports", 0))
    counters["packages"][row["status"]] += 1
    counters["versions"][str(row.get("version", "unknown"))] += 1
    if "assets" in row:
        bucket["registry_packages"] += 1
    if "registry_error" in row:
        counters["registry_errors"][row["registry_error"]] += 1
    for asset in row.get("assets", []):
        bucket["registry_objects"] += 1
        bucket["registry_tags"] += len(asset["tags"])
        for key, value in asset["tags"]:
            if key == "NativeParentClass":
                for role in ("GameplayAbility", "GameplayEffect", "GameplayCueNotify", "AttributeSet"):
                    if role in value:
                        bucket["registry_native_parent_" + role] += 1
        if "descriptor_error" in asset:
            counters["descriptor_errors"][asset["descriptor_error"]] += 1
        if "descriptor" in asset:
            d = asset["descriptor"]
            bucket["actor_guids"] += 1
            bucket["actor_bounds"] += int("bounds" in d or "runtime_box" in d)
            bucket["actor_transforms"] += int("actor_transform" in d or "relative_transform" in d)
    bucket["reciprocal_pin_edges"] = len(row.get("pin_links", ()))
    bucket["verified_pcg_edges"] = len(row.get("pcg_edges", ()))
    objects = row.get("objects", ())
    for o in objects:
        status = o["status"]
        counters["exports"][status] += 1
        if o["class"].startswith("PCG") and o["class"].endswith("Settings"):
            bucket["pcg_settings"] += 1
        if o["class"] == "PCGGraph":
            bucket["pcg_graphs"] += 1
        if o["class"] == "PCGEdge":
            bucket["pcg_edge_exports"] += 1
        if o["class"] == "PCGPin":
            bucket["pcg_pin_exports"] += 1
        if blueprint_node(o["class"]):
            bucket["k2_nodes"] += 1
            bucket["k2_nodes_with_pin_table"] += int("pins" in o)
        if o["class"].startswith("BehaviorTreeGraphNode"):
            bucket["behavior_tree_nodes"] += 1
            bucket["behavior_tree_pin_tables"] += int("pins" in o)
        if "pin_error" in o:
            counters["pin_errors"][o["pin_error"]] += 1
        for pin in o.get("pins", ()):
            bucket["typed_pins"] += 1
            bucket["pin_link_refs"] += len(pin["links"])
        if status != "tagged":
            continue
        root = values(o).get("RootComponent")
        if type(root) is int and 0 < root <= len(objects) and objects[root-1]["outer"] == o["id"]:
            bucket["owned_root_components"] += 1
            channels = values(objects[root-1])
            for key in ("RelativeLocation", "RelativeRotation", "RelativeScale3D"):
                if isinstance(channels.get(key), tuple):
                    bucket["root_" + key] += 1
        bucket["tagged_exports"] += 1
        bucket["tagged_bytes"] += o["property_bytes"]
        bucket["other_export_bytes"] += o["other_bytes"]
        for p in nested(o):
            bucket["properties"] += 1
            if "opaque" in p:
                counters["opaque_values"][p["opaque"]] += 1
                bucket["opaque_properties"] += 1
                if p["opaque"] == "curve_payload_omitted":
                    bucket["excluded_curve_properties"] += 1
                    if o["class"] == "MovieSceneControlRigParameterSection":
                        channel = p["name"] if p["name"] in ("Translation", "Scale", "Rotation") else "Other"
                        bucket["control_rig_" + channel] += 1
                continue
            bucket["decoded_properties"] += 1
            if p["type"] in NUMBERS:
                bucket["numeric_scalars"] += 1
            if p["type"].endswith("DelegateProperty"):
                bucket["delegate_properties"] += 1
                bucket["bound_delegate_references"] += sum(
                    bool(entry["object"] and entry["function"] != "None") for entry in p["value"])
            if p["type"] == "StructProperty" and p.get("params"):
                label = p["params"][0][0]
                if label in ("GameplayTag", "GameplayTagContainer", "GameplayTagQuery", "InstancedStruct",
                             "EdGraphPinType", "DeprecateSlateVector2D", "Box", "Box2f",
                             "NiagaraVariable", "NiagaraVariableBase"):
                    bucket[label] += 1
                if label == "Box" and p["value"]["valid"]:
                    if o["class"] == "BodySetup" and p["name"] == "ElemBox":
                        bucket["body_element_bounds"] += 1
                    if p["name"] == "BuiltInstanceBounds":
                        bucket["built_instance_bounds"] += 1
            if p["name"] in TRANSFORMS and isinstance(p["value"], tuple):
                bucket["explicit_transform_channels"] += 1
            if (p["type"] == "StructProperty" and p.get("params")
                    and p["params"][0][0] in ("Transform", "Transform3f", "Transform3d")):
                bucket["tagged_transforms"] += 1
            if p["name"] == "DataLayerAssets":
                bucket["data_layer_arrays"] += 1
            if p["name"] == "MemberName" and p["type"] == "NameProperty":
                bucket["member_names"] += 1
    counters["total"].update(bucket)
    counters["by_group:" + row["group"]].update(bucket)
    for key in row.get("markers", ()):
        counters["marker:" + key].update(bucket)


def guard_outputs(root, dest, receipt):
    if any(p.resolve().is_relative_to(root.resolve()) for p in (dest, receipt)):
        raise ValueError("Archive and receipt must be outside the source directory")


def archive(root, dest, receipt, expected=None, *, collection=False):
    root = root.resolve()
    guard_outputs(root, dest, receipt)
    if collection and (expected is None or expected < 0 or not root.is_dir()):
        raise ValueError("Collection requires a directory and an independent --expected count")
    if not collection and (not (root / "Content").is_dir() or len(list(root.glob("*.uproject"))) != 1):
        raise ValueError("Expected an assembled Unreal project")
    files = sorted(p for p in project_files(root) if p.suffix.lower() in (".umap", ".uasset"))
    if (not files and not collection) or (expected is not None and len(files) != expected):
        raise ValueError(f"Package count {len(files)} does not match request")
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if not files:
        report = {"schema": "foreplay.ue-properties/1", "skip": "no_packages",
                  "counts": {"total": {"packages": 0}}}
        with tempfile.NamedTemporaryFile(mode="w", dir=receipt.parent, delete=False) as out:
            json.dump(report, out, indent=2, sort_keys=True)
            out.write("\n")
        os.replace(out.name, receipt)
        return report
    counters = defaultdict(Counter)
    digest = hashlib.sha256()
    target = dest / "properties.jsonl.gz"
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as out:
        tmp = Path(out.name)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=out, compresslevel=1, mtime=0) as stream:
                for i, path in enumerate(files, 1):
                    row = decode(path, path.relative_to(root))
                    measure(row, counters)
                    line = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
                    digest.update(line)
                    stream.write(line)
                    if i % 10000 == 0:
                        print(f"{i}/{len(files)} packages", file=sys.stderr, flush=True)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    report = {"schema": "foreplay.ue-properties/1", "counts": counters,
              "uncompressed_sha256": digest.hexdigest(),
              "private_bytes": target.stat().st_size,
              "limits": ["Counts cover editor package records, not runtime execution.",
                         "Markers overlap and reflect class/import/path evidence.",
                         "Native tails and art bodies are excluded from property decoding.",
                         "Transform channels are explicit overrides, not resolved world placement.",
                         "PCG edges require matching pin ownership and bilateral edge references.",
                         "Pin links require matching endpoint GUIDs and reciprocal direction."]}
    return enrich(root, dest, receipt, report)


def table_rows(path, obj):
    """Mirror UDataTable::LoadStructData for versioned name / row pairs."""
    pkg = read_package(path, path.stat().st_size)[1]
    require(pkg is not None, "table_header")
    d = Decoder(pkg)
    schema = None
    index = values(obj).get("RowStruct")
    if type(index) is int and d.low <= index < 0:
        _, kind, outer, symbol = pkg["imports"][-index-1]
        if kind == "ScriptStruct" and d.low <= outer < 0:
            schema = pkg["imports"][-outer-1][3], symbol
    with path.open("rb") as src:
        d.header(src.read(pkg["total_header_size"]))
        require(obj["other_bytes"] <= MAX_EXPORT, "table_limit")
        src.seek(obj["property_offset"] + obj["property_bytes"])
        data = src.read(obj["other_bytes"])
    c = Reader(data)
    if c.flag():
        c.guid()
    records = {}
    for _ in range(c.count(16)):
        d.budget = CAP
        key = d.name(c)
        require(key not in records, "duplicate_row")
        records[key] = {"properties": d.properties(c, schema=schema)}
    require(not c.remaining(), "table_tail")
    return records


def schema_defaults(obj):
    fields = {}
    for item in values(obj).get("VariablesDescriptions", []):
        data = values(item)
        key = data.get("VarName")
        text = data.get("DefaultValue")
        if not key or text is None:
            continue
        cat = data.get("Category")
        try:
            if cat == "int":
                default = int(text)
            elif cat == "real":
                default = float(text)
                if not math.isfinite(default):
                    continue
            elif cat == "bool" and text.lower() in ("true", "false"):
                default = text.lower() == "true"
            elif cat in ("string", "name"):
                default = text
            else:
                continue
        except ValueError:
            continue
        fields[key] = (data.get("FriendlyName", key), default)
    return fields


def fill_defaults(records, fields):
    for row in records.values():
        # A present but opaque override cannot inherit a default.
        explicit = {p["name"] for p in row["properties"]}
        provided = values(row)
        row["inherited"] = [key for key in fields if key not in explicit]
        row["fields"] = {label: provided.get(key, default)
                         for key, (label, default) in fields.items()
                         if key in provided or key not in explicit}


def facade_evidence(tables):
    result = Counter()
    levels, styles = defaultdict(list), []
    for table in tables:
        for row in table.get("rows", {}).values():
            fields = {k.lower(): v for k, v in row.get("fields", {}).items()}
            if {"buildingtoken", "leveltoken", "f0grammar", "minwidthworstcase",
                "wallcontribution", "cornersize"} <= fields.keys():
                value = fields["minwidthworstcase"]
                levels[fields["buildingtoken"]].append((fields["leveltoken"], value))
                result["level_rows"] += 1
                if math.isclose(value, 2 * fields["cornersize"] + fields["wallcontribution"]):
                    result["two_corners_plus_wall"] += 1
                for mark, tag in (("+", "plus"), ("*", "star"), ("{", "braces"), ("<", "angles")):
                    result["grammar_with_" + tag] += int(mark in fields["f0grammar"])
            if {"buildingtoken", "minwidth", "worstleveltoken"} <= fields.keys():
                styles.append(fields)
    for row in styles:
        result["style_rows"] += 1
        options = levels.get(row["buildingtoken"], [])
        if options:
            result["styles_joined"] += 1
            result["style_equals_level_max"] += int(row["minwidth"] == max(x[1] for x in options))
            result["style_matches_named_level"] += int((row["worstleveltoken"], row["minwidth"]) in options)
    return result


def map_pin_tables(path, row):
    """Second pass for FEdGraphTerminalType, preserving immutable primary rows."""
    failed = [o for o in row["objects"] if o.get("pin_error") == "map_pin"]
    if not failed:
        return None
    pkg = read_package(path, path.stat().st_size)[1]
    require(pkg is not None, "pin_header")
    d = Decoder(pkg)
    tables = {}
    with path.open("rb") as src:
        d.header(src.read(pkg["total_header_size"]))
        for obj in failed:
            start = obj["property_offset"] + obj["property_bytes"]
            n = obj["other_bytes"]
            if n > MAX_EXPORT:
                continue
            src.seek(start)
            c = Reader(src.read(n))
            try:
                pins = d.pins(c, obj["id"], map_types=True)
            except Unsupported:
                continue
            tables[str(obj["id"])] = pins
            obj["pins"] = pins
    if not tables:
        return None
    previous = {tuple(link) for link in row["pin_links"]}
    links = [link for link in graph(row["objects"])["pin_links"] if tuple(link) not in previous]
    return {"path": row["path"], "tables": tables, "additional_pin_links": links}


def sidecar(dest, name, content):
    data = json.dumps(content, separators=(",", ":"), allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as out:
        out.write(gzip.compress(data, compresslevel=3, mtime=0))
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, dest / name)
    return hashlib.sha256(data).hexdigest()


def verify(dest, report):
    """Verify streams and reconstruct all retained links without the original project."""
    if report.get("skip"):
        raise ValueError("Skipped collection has no package evidence to verify")
    totals = report["counts"]["total"]
    supplemental = {}
    for name in ("tables", "map_pins", "legacy"):
        with gzip.open(dest / (name + ".json.gz"), "rb") as src:
            data = src.read()
        if hashlib.sha256(data).hexdigest() != report[name + "_sha256"]:
            raise ValueError("Private sidecar differs from receipt")
        obj = json.loads(data)
        if name == "tables" and (len(obj) != report["table_counts"].get("tables", 0)
                or facade_evidence(obj) != report["building_checks"]):
            raise ValueError("Table evidence differs from receipt")
        if name == "legacy" and len(obj) != report["legacy_recovery"]["packages"]:
            raise ValueError("Legacy evidence differs from receipt")
        if name == "map_pins":
            supplemental = {row["path"]: row for row in obj}
            require(len(supplemental) == len(obj), "duplicate_map_pin_patch")
    digest = hashlib.sha256()
    counts = Counter()
    extra = Counter()
    records = 0
    with gzip.open(dest / "properties.jsonl.gz", "rb") as src:
        for line in src:
            digest.update(line)
            records += 1
            if not any(x in line for x in (b'"pins":[', b'"pin_error":"map_pin"',
                                          b'"pin_links":[[', b'"pcg_edges":[[',
                                          b'"class":"PCGEdge"')):
                continue
            row = json.loads(line)
            before = graph(row["objects"])
            if any(row[k] != v for k, v in before.items()):
                raise ValueError("Pin reciprocity or ownership differs")
            counts["typed_pins"] += sum(len(o.get("pins", ())) for o in row["objects"])
            counts["pin_link_refs"] += sum(len(p["links"]) for o in row["objects"]
                                            for p in o.get("pins", ()))
            counts["verified_pcg_edges"] += len(before["pcg_edges"])
            counts["reciprocal_pin_edges"] += len(before["pin_links"])
            patch = supplemental.pop(row["path"], None)
            if patch:
                for key, pins in patch["tables"].items():
                    vertex = row["objects"][int(key)-1]
                    require(str(vertex["id"]) == key and vertex.get("pin_error") == "map_pin",
                            "invalid_map_pin_patch")
                    vertex["pins"] = pins
                    extra["extra_tables"] += 1
                    extra["extra_pins"] += len(pins)
                seen = {tuple(link) for link in before["pin_links"]}
                new = [v for v in graph(row["objects"])["pin_links"] if tuple(v) not in seen]
                require(new == patch["additional_pin_links"], "map_link_mismatch")
                extra["extra_links"] += len(new)
    if (digest.hexdigest() != report["uncompressed_sha256"] or records != totals["packages"]
            or any(totals.get(k, 0) != counts[k] for k in
                   ("typed_pins", "pin_link_refs", "verified_pcg_edges", "reciprocal_pin_edges"))
            or supplemental or extra != report["map_pin_recovery"]):
        raise ValueError("Private package stream does not match receipt")
    return records


def enrich(root, dest, receipt, report):
    """Verify the private stream, then read table bodies only for tagged tables."""
    guard_outputs(root, dest, receipt)
    digest = hashlib.sha256()
    schemas, tables, recovered, legacy = defaultdict(list), [], [], []
    counts, pins = Counter(), Counter()
    with gzip.open(dest / "properties.jsonl.gz", "rb") as stream:
        for line in stream:
            digest.update(line)
            counts["records_checked"] += 1
            # Avoid reparsing unrelated records during verification.
            if b'"bad_header_count"' in line and b'"version":0' in line:
                old = json.loads(line)
                path = (root / old["path"]).resolve()
                require(path.is_relative_to(root), "legacy_path")
                repaired = decode(path, Path(old["path"]))
                if repaired["status"] == "tables_verified":
                    legacy.append(repaired)
            maps = b'"pin_error":"map_pin"' in line
            if not maps and b'"class":"DataTable"' not in line and b'"class":"UserDefinedStructEditorData"' not in line:
                continue
            row = json.loads(line)
            if maps:
                path = (root / row["path"]).resolve()
                require(path.is_relative_to(root), "pin_path")
                extra = map_pin_tables(path, row)
                if extra:
                    recovered.append(extra)
                    pins["extra_tables"] += len(extra["tables"])
                    pins["extra_pins"] += sum(map(len, extra["tables"].values()))
                    pins["extra_links"] += len(extra["additional_pin_links"])
            for obj in row.get("objects", []):
                if obj["class"] == "UserDefinedStructEditorData":
                    schemas[Path(row["path"]).stem].append(schema_defaults(obj))
                if obj["class"] != "DataTable":
                    continue
                entry = {"path": row["path"], "export": obj["id"]}
                tables.append(entry)
                index = values(obj).get("RowStruct", 0)
                if type(index) is int and -len(row["imports"]) <= index < 0:
                    entry["schema"] = row["imports"][-index-1][3]
                try:
                    require(obj["status"] == "tagged", "unavailable")
                    path = (root / row["path"]).resolve()
                    require(path.is_relative_to(root), "table_path")
                    entry["rows"] = table_rows(path, obj)
                except Unsupported as exc:
                    entry["opaque"] = str(exc)
    if (digest.hexdigest() != report["uncompressed_sha256"]
            or counts["records_checked"] != report["counts"]["total"]["packages"]):
        raise ValueError("Private package stream does not match receipt")
    for t in tables:
        counts["tables"] += 1
        if "rows" not in t:
            counts["opaque_tables"] += 1
            continue
        rows = t["rows"]
        counts["rows"] += len(rows)
        for r in rows.values():
            for tag in nested(r):
                counts["opaque_tags" if "opaque" in tag else "decoded_tags"] += 1
        options = schemas.get(t.get("schema"), [])
        if len(options) == 1 and options[0]:
            fill_defaults(rows, options[0])
            counts["tables_with_schema"] += 1
            counts["defaults_restored"] += sum(len(r["inherited"]) for r in rows.values())
    report["table_counts"] = counts
    report["building_checks"] = facade_evidence(tables)
    report["map_pin_recovery"] = pins
    report["tables_sha256"] = sidecar(dest, "tables.json.gz", tables)
    report["map_pins_sha256"] = sidecar(dest, "map_pins.json.gz", recovered)
    report["legacy_sha256"] = sidecar(dest, "legacy.json.gz", legacy)
    supplement = defaultdict(Counter)
    for item in legacy:
        measure(item, supplement)
    report["legacy_recovery"] = {"packages": len(legacy), "exports": supplement["exports"],
                                 "decoded_properties": supplement["total"]["decoded_properties"]}
    with tempfile.NamedTemporaryFile(mode="w", dir=receipt.parent, delete=False) as out:
        json.dump(report, out, indent=2, sort_keys=True)
        out.write("\n")
    os.replace(out.name, receipt)
    return report


COLLECTIONS = ("athena", "crowdsim", "director", "electric-dreams-env", "flock", "fluid-flux",
               "maut", "npc-eyes", "ocean-animals", "ocean-monster", "stamina")


def collection_report(check=False):
    """Reconcile the offline property receipts against the separate package inventory."""
    import sqlite3
    counts = Counter()
    sources = {}
    summary = {"schema": "foreplay.collection-properties/1", "sources": sources,
               "totals": counts,
               "limits": ["All package counts checked against the private reference indices.",
                          "Integrity checks cover the streams and sidecars. Pin and PCG edges "
                          "are reconstructed offline and compared with the archived edges.",
                          "Counts describe serialized editor data. Runtime behavior, native "
                          "tails, omitted art and opaque values are outside this verification."]}
    for key in COLLECTIONS:
        vault, receipt = destinations(key, True)
        db = vault.parent / "reference/index.sqlite"
        conn = sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)
        try:
            expected, = conn.execute("SELECT count(*) FROM files WHERE lower(path) LIKE '%.uasset' "
                                     "OR lower(path) LIKE '%.umap'").fetchone()
        finally:
            conn.close()
        data = receipt.read_bytes()
        report = json.loads(data)
        total = report["counts"]["total"]
        require(expected == total["packages"], "inventory_count")
        entry = {"receipt_sha256": hashlib.sha256(data).hexdigest(), "packages": expected}
        sources[key] = entry
        if not expected:
            require(report.get("skip") == "no_packages", "skip_reason")
            entry["status"] = "skipped_no_packages"
            counts["skipped_collections"] += 1
            continue
        require(verify(vault, report) == expected, "stream_count")
        entry["status"] = "verified"
        counts["verified_collections"] += 1
        for metric in ("registry_packages", "tagged_exports", "decoded_properties",
                       "opaque_properties", "numeric_scalars", "tagged_transforms",
                       "explicit_transform_channels", "k2_nodes", "k2_nodes_with_pin_table",
                       "typed_pins", "pin_link_refs", "reciprocal_pin_edges", "pcg_graphs",
                       "pcg_settings", "pcg_edge_exports", "verified_pcg_edges"):
            entry[metric] = total.get(metric, 0)
        entry["table_rows"] = report["table_counts"].get("rows", 0)
        counts.update({k: v for k, v in entry.items() if isinstance(v, int)})
    path = REPO / "docs/ports/rewrite-source-audit/property-index.json"
    if check:
        require(json.loads(path.read_text()) == summary, "collection_report_mismatch")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            json.dump(summary, out, indent=2, sort_keys=True)
            out.write("\n")
        os.replace(out.name, path)
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, nargs="?")
    cli.add_argument("--key", default="city-sample", help="project key for per-project archive and receipt")
    cli.add_argument("--private", type=Path)
    cli.add_argument("--receipt", type=Path)
    cli.add_argument("--expected", type=int)
    cli.add_argument("--collection", action="store_true",
                     help="plugin/content root with an independent --expected package count")
    cli.add_argument("--collection-report", action="store_true",
                     help="recheck all additional vaults and publish or verify aggregate counts")
    cli.add_argument("--tables-only", action="store_true", help="verify an existing stream and rebuild table sidecar")
    cli.add_argument("--verify", action="store_true", help="check private streams without a source project")
    args = cli.parse_args()
    private, receipt = destinations(args.key, args.collection)
    args.private = args.private or private
    args.receipt = args.receipt or receipt
    if args.collection_report:
        print(collection_report(check=args.verify))
    elif args.verify:
        print("Verified package records:", verify(args.private, json.loads(args.receipt.read_text())))
    elif args.root is None:
        cli.error("root is required for extraction")
    elif args.tables_only:
        print(enrich(args.root.resolve(), args.private, args.receipt,
                     json.loads(args.receipt.read_text()))["table_counts"])
    else:
        result = archive(args.root, args.private, args.receipt, args.expected, collection=args.collection)
        print(result.get("skip", result["counts"]["total"]))
