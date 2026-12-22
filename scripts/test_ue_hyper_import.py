# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic import boundaries. No vendor cleanup, install or runtime required."""
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ue_animation_contracts import MotionDecoder,vector_track
import ue_city_properties as ue
import ue_hyper_map as chart
import ue_hyper_world as world
import ue_hyper_terrain as land


def decoder():
    return MotionDecoder({"names":["None","Mobile","Sample"],"imports":[],"exports":[],"ue5":1018})


class MotionFields(unittest.TestCase):
    def test_platform_rate_and_limits(self):
        d=decoder()
        data=struct.pack("<8i",0,30000,1001,1,1,0,24,1)
        self.assertEqual(d.platform_rate(ue.Reader(data)),dict(default=(30000,1001),overrides={"Mobile":(24,1)}))
        for cut in range(len(data)):
            with self.assertRaises(ue.Unsupported):
                d.platform_rate(ue.Reader(data[:cut]))
        for raw in [struct.pack("<3i",1,32,0),struct.pack("<3i",5,30,1),struct.pack("<4i",0,30,1,-1),
                    struct.pack("<4i",0,30,1,2)+data[16:]*2]:
            with self.assertRaises(ue.Unsupported):
                d.platform_rate(ue.Reader(raw))
        self.assertEqual(d.platform_rate(ue.Reader(struct.pack("<3i",1,24,1)))["default"],(24,1))

    def test_attribute_key_pairs_and_path_version(self):
        d=decoder()
        d.soft=[["Engine","Integer",""]]
        data=struct.pack("<i2fi4i",2,0.,1.,0,0,0,0,0)
        attr=lambda b:d.value(ue.Reader(b),"StructProperty",[["AttributeCurve",[]]],1)
        self.assertEqual(attr(data)["keys"],2)
        for raw in [data[:-1],struct.pack("<i2f",2,1.,0.)+data[12:],struct.pack("<i2f",2,0.,float("nan"))+data[12:]]:
            with self.assertRaises(ue.Unsupported):
                attr(raw)
        d.version=1007
        self.assertEqual(d.value(ue.Reader(struct.pack("<5i",1,0,2,3,0)),"SoftObjectProperty",[],0),
                         ["Mobile","Sample_2",""])

    def test_curve_remap_reads_only_declared_records(self):
        d=decoder()
        data=struct.pack("<8i",0,0,1,2,0,1,0,3)+struct.pack("<i",0)
        self.assertEqual(d.remap(ue.Reader(data),1)["assignment_count"],1)
        with self.assertRaises(ue.Unsupported):
            d.remap(ue.Reader(data[:24]+struct.pack("<i",9)+data[28:]),1)
        with self.assertRaises(ue.Unsupported):
            vector_track(ue.Reader(struct.pack("<3f",1.,2.,float("inf"))),1,3)

    def test_property_bag_bounds(self):
        d=decoder()
        d.versions["134A157ED5E249A38D4E843C98FE9E31"]=5
        data=struct.pack("<5i",1,0,8,0,0)
        self.assertEqual(d.parameters(ue.Reader(data),1)["declarations"],0)
        for raw in (data[:-1],data[:8]+struct.pack("<3i",4,0,0)):
            with self.assertRaises(ue.Unsupported):
                d.parameters(ue.Reader(raw),1)


class LevelRecords(unittest.TestCase):
    def test_actor_list_has_explicit_outer_and_no_aliased_owners(self):
        rows=[{"outer":7},{"outer":7},{"outer":9}]
        stream=lambda *ids:struct.pack("<ii"+"i"*len(ids),0,len(ids),*ids)
        self.assertEqual(world.ordered_actors(stream(2,-1,0,1),rows,7,[0]),[2,1])
        for data in (stream(3),stream(1,1),stream(-2),stream(4),stream(1)[:-1],struct.pack("<ii",1,0)):
            with self.assertRaises(ValueError):
                world.ordered_actors(data,rows,7,[0])
        with self.assertRaises(ValueError):
            world.packname({"imports":[("","X",-1,"")]},-1)
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            with self.assertRaises(ValueError):
                world.read_checked(base,{"path":"../outside"})

    def test_instance_bulk_format_and_translation(self):
        mat=[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,34.,24.,-31.,1.]
        for size,t in [(64,"f"),(128,"d")]:
            def save(row):
                return b"abcd"+struct.pack("<ii16"+t,size,1,*row)
            stream=save(mat)
            self.assertEqual(world.decode_instances(stream,1),[mat])
            for raw in (stream[:-1],save(mat[:-1]+[2.]),save([float("nan")]+mat[1:]),stream+stream):
                with self.assertRaises(ValueError):
                    world.decode_instances(raw,1)
            with self.assertRaises(ValueError):
                world.decode_instances(stream,2)

    def test_numbered_names_do_not_collapse_external_actors(self):
        rows=[["","BP_Teleport_Location_C",-2,"position"]]
        table={"import_offset":8,"export_offset":48,"import_count":1}
        data=struct.pack("<32xi12x",51)
        data=data[:24]+struct.pack("<i",-2)+data[28:]
        self.assertEqual(chart.imported(data,table,rows,-1),"position_50")
        for raw,idx in ((data,-2),(data,0),(data[:-1],-1),(bytes(len(data)),-1)):
            with self.assertRaises(ValueError):
                chart.imported(raw,table,rows,idx)


class GroundRecords(unittest.TestCase):
    def test_delta_stripes_and_wrapping_components(self):
        w=h=256
        delta=bytes([255,3,128,127])*w*h
        out=land.bgra_delta(delta,w,h)
        for j in (0,1,126,127,128,129,255):
            self.assertEqual(out[j*w*4:j*w*4+4],bytes((v*(1+j%128))%256 for v in delta[:4]))
        for data,x,y in ((b"",1,0),(delta[:-1],w,h),(delta,2048,32)):
            with self.assertRaises(ValueError):
                land.bgra_delta(data,x,y)

    def test_mip_edges_and_dimensions(self):
        self.assertEqual([land.texel(i,63,126)for i in (0,62,63,64,126)],[0,62,64,65,127])
        data=land.HEAD.pack(land.MAGIC,2.,3.,4.,1.,1.,0.2,2,2)+b"\0"*8
        self.assertEqual(land.verify(data),(2,2))
        for raw in (data[:-1],data+b"\0",b"Q"+data[1:],data[:8]+struct.pack("<d",float("inf"))+data[16:]):
            with self.assertRaises(ValueError):
                land.verify(raw)
