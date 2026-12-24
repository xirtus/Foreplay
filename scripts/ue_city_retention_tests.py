# SPDX-License-Identifier: GPL-3.0-only
"""Negative controls. Synthetic data only."""
import sqlite3
import struct
import unittest
import zlib

from ue_city_retention_codec import TAG, immutable, unpack
from ue_city_retention_clouds import project, read, token
from ue_city_retention_instances import ENTRY, AFFINE, project as placement
from ue_city_retention_lanes import HEAD, MAGIC, LANE, EDGE, ZONE, POINT, verify
from ue_city_retention_rules import grammar


class Retention(unittest.TestCase):
    def test_sqlite_is_query_only_and_corruption_fails(self):
        db=sqlite3.connect(":memory:")
        db.execute("CREATE TABLE sample (key INTEGER)")
        data=db.serialize()
        db.close()
        blob=zlib.compress(data)
        header=b"x"+TAG+struct.pack("<QBQQQQ",131072,3,len(blob),len(data),len(blob),len(data))
        encoded=header+blob+bytes(20)
        local=immutable(unpack(encoded))
        self.assertEqual(local.execute("pragma trusted_schema").fetchone(),(0,))
        with self.assertRaises(sqlite3.OperationalError):
            local.execute("INSERT INTO sample VALUES (1)")
        local.close()
        for bad in (encoded[:-1],header+blob[:-1]+bytes(21),encoded+TAG):
            with self.assertRaises((ValueError,zlib.error)):
                unpack(bad)

    def test_join_cannot_have_holes_or_duplicate_assignments(self):
        db=sqlite3.connect(":memory:")
        db.executescript("""
        CREATE TABLE Vertex(ObjectId,x,y,z,nx,ny,nz,nw,u,v,sx,sy,sz);
        CREATE TABLE AttributeKeys(Name);
        CREATE TABLE AttributeValues(Value);
        CREATE TABLE VertexToAttribute(vertex_id,key_id,value_id);
        INSERT INTO Vertex VALUES(1,0,0,0,0,0,0,1,0,0,1,1,1);
        INSERT INTO AttributeKeys VALUES('Type');
        INSERT INTO AttributeValues VALUES('/mock/path');
        """)
        with self.assertRaises(ValueError):
            project(db)
        db.execute("INSERT INTO VertexToAttribute VALUES(1,1,1)")
        n,_,columns,dictionary=read(project(db))
        self.assertEqual((n,dictionary[columns["Type"][0]-1]),(1,token("/mock/path")))
        self.assertNotIn("path",str(dictionary))
        db.execute("INSERT INTO VertexToAttribute VALUES(1,1,1)")
        with self.assertRaises(ValueError):
            project(db)
        db.close()

    def test_transform_stream(self):
        m=[float(i%5==0) for i in range(16)]
        m[0]=-1.
        m[12:15]=[3.,4.,5.]
        raw=struct.pack("<II",128,1)+ENTRY.pack(*m)+struct.pack("<IIf",4,1,2.)
        n,packed,attrs=placement(raw)
        self.assertEqual((n,bytes(attrs)),(1,struct.pack("<f",2.)))
        self.assertEqual(AFFINE.unpack(packed),(-1.,0.,0.,0.,1.,0.,0.,0.,1.,3.,4.,5.))
        for bad in (raw[:-1],raw+raw,raw[:32]+struct.pack("<d",1.)+raw[40:]):
            with self.assertRaises(ValueError):
                placement(bad)

    def test_lane_destination_and_progression(self):
        def graph(destination=0,progress=1.):
            p=[0.]*9
            return zlib.compress(HEAD.pack(MAGIC,1,1,2,2,1)+ZONE.pack(0,1,0,1,2)
               +LANE.pack(400,2,0,2,0,2,0,0,1)
               +EDGE.pack(destination,1,0)+EDGE.pack(0,0,0)
               +POINT.pack(*p,0.)+POINT.pack(*p,progress)+bytes(24))
        self.assertEqual(verify(graph())["bilateral_lane_pairs"],1)
        for invalid in (graph(2),graph(progress=-1.),graph()[:-1]):
            with self.assertRaises(ValueError):
                verify(invalid)

    def test_grammar(self):
        self.assertEqual(grammar("A|(B)*|A")[0],grammar("A|(B)*|A")[-1])
        for invalid in ("A|(B]*","A|B+","A|[B"):
            with self.assertRaises(ValueError):
                grammar(invalid)


if __name__=="__main__":
    unittest.main()
