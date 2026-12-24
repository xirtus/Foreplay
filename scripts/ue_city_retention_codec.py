#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Independent offline RuleProcessor database unpacker.

Mirrors FArchive::SerializeCompressedNew in Core/Private/Serialization/Archive.cpp
and UPointCloudImpl::Serialize in PointCloud/Private/PointCloudImpl.cpp.
The observed v2 compressor ID 3 encodes zlib blocks.
No third-party library, vendor code or embedded SQL is loaded.
"""

import math
import sqlite3
import struct
import zlib

from ue_port_archive import require

TAG=bytes.fromhex("c1832a9e22222222")


def unpack(data):
    start=data.find(TAG)
    require(start>0 and data.find(TAG,start+1)<0,"ambiguous database")
    stride,method,packed,size=struct.unpack_from("<QBQQ",data,start+8)
    require(stride==131072 and method==3 and 4096<=size<=700_000_000,"database frame")
    count=math.ceil(size/stride)
    end=start+33+count*16
    pos=end
    require(end+packed+20<=len(data),"short payload")
    result=bytearray(size)
    for j in range(count):
        n,m=struct.unpack_from("<QQ",data,start+33+16*j)
        require(0<n<=262144 and m==min(stride,size-stride*j) and pos+n<=end+packed,"chunk table")
        decoder=zlib.decompressobj()
        plain=decoder.decompress(memoryview(data)[pos:pos+n],m+1)
        require(len(plain)==m and decoder.eof and not decoder.unused_data,"zlib extent")
        result[j*stride:j*stride+m]=plain
        pos+=n
    require(pos==end+packed,"compressed length")
    require(len(result)==size and result.startswith(b"SQLite format 3\0"),"bad database")
    # WholeDbHash is memoized and does not authenticate this envelope.
    # Require the package SHA-256 before unpacking, then check SQLite separately.
    return result


def immutable(payload):
    db=sqlite3.connect(":memory:")
    db.deserialize(payload)
    db.execute("pragma trusted_schema=off")
    db.execute("pragma query_only=on")
    db.execute("pragma temp_store=memory")
    db.execute("pragma cell_size_check=on")
    require(db.execute("pragma trusted_schema").fetchone()==(0,) and
            db.execute("pragma query_only").fetchone()==(1,),"need trusted schema off and query only")
    return db


