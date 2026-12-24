# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic, independent fixtures for the editor channel ABI."""
from collections import Counter
import json
import struct
import unittest

from ue_motion_tracks import Decoder, FORT, SEQ, Unsupported, channel, rich, verify


def pack(fmt, *args):
    return struct.pack("<"+fmt, *args)


def data(times=(0, 12, 24), double=False, show=True, stride=None):
    scalar = "d" if double else "f"
    payload = b"".join(pack(scalar+"4fB3xBB2x", x, 1, -1, 0, 0, 3, 2, 1) for x in range(len(times)))
    return (pack("BBii", 4, 4, 4, len(times))+pack(str(len(times))+"i", *times)
            +pack("ii", stride or (32 if double else 28), len(times))+payload
            +pack(scalar+"iii", 0., 1, 24, 1)+(bytes(4) if show else b""))


class Motion(unittest.TestCase):
    def test_float_and_double_rate_and_modes(self):
        for double, kind in ((False, "MovieSceneFloatChannel"), (True, "MovieSceneDoubleChannel")):
            for show in (False, True):
                x, rate = channel(data(double=double, show=show), kind, {SEQ: 12, FORT: 53 if show else 52})
                self.assertEqual(rate, (24, 1))
                self.assertEqual(x["summed_span_us"], 1000000)
                self.assertEqual(x["changing_pairs"], 2)
                for key in ("keys", "weight_both", "interp_cubic", "cubic_keys_nonzero_slope", "tangent_user"):
                    self.assertEqual(x[key], 3)
                self.assertEqual(x["varying"], 1)

    def test_missing_keys_and_duplicate_ticks(self):
        def read(times):
            return channel(data(times=times), "MovieSceneFloatChannel", {FORT: 53})[0]
        self.assertEqual(read(())["empty"], 1)
        self.assertEqual(read((10,))["single"], 1)
        self.assertEqual(read((1, 1, 4))["duplicate_time_pairs"], 1)

    def test_malformed_input_does_not_contribute(self):
        def broken(offset, fmt, value):
            buf = bytearray(data())
            struct.pack_into("<"+fmt, buf, offset, value)
            return buf
        for raw in (data()[:-1], data()+b"!", data(stride=26), data((0, 10, 9)),
                    broken(26, "i", 2), broken(30, "f", float("nan")), broken(54, "B", 8)):
            with self.assertRaises(Unsupported):
                channel(raw, "MovieSceneFloatChannel", {FORT: 53})
        with self.assertRaisesRegex(Unsupported, "legacy"):
            channel(data(), "MovieSceneFloatChannel", {SEQ: 11})

    def test_rich_curve_units_are_distinct(self):
        d = Decoder({"ue5":1018, "names":[], "imports":[], "exports":[]})
        blob = pack("i", 2)+b"".join(pack("BBB6f", 0, 3, 0, t, 5., 0., 0., 0., 0.) for t in (1.,2.))
        x = rich(blob,d)
        self.assertEqual(x["flat"],1)
        self.assertEqual(x["interp_linear"],2)
        self.assertNotIn("summed_span_us", x)
        with self.assertRaises(Unsupported):
            rich(blob[:-1],d)

    def test_offline_reconciliation_detects_changed_key_count(self):
        x, _ = channel(data(), "MovieSceneFloatChannel", {FORT: 53})
        report = {"property_sha256":"digest","counts":{"packages":1,"candidate_fields":1},
                  "groups":{"rig_rotation":x},"keyed_tick_rates":{"24/1":1},"unsupported":{}}
        index = {"uncompressed_sha256":"digest","counts":{"total":{"packages":1}}}
        verify(json.loads(json.dumps(report)),index)
        x["keys"] += 1
        with self.assertRaises(Unsupported):
            verify(report,index)


if __name__ == "__main__":
    unittest.main()
