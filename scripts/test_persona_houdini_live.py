import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import persona_houdini_live as live


class HoudiniParameter:
    current = 25.0

    def eval(self):
        return self.current

    def evalAtFrame(self, frame):
        return 25.0 * (frame - 100)


def read_string(packet, offset):
    end = packet.index(b"\0", offset)
    return packet[offset:end].decode("ascii"), (end + 4) & ~3


def read_packet(packet):
    if packet.startswith(b"#bundle\0"):
        assert struct.unpack_from(">Q", packet, 8)[0] == 1
        curs = 16
        values = {}
        while curs < len(packet):
            size = struct.unpack_from(">I", packet, curs)[0]
            values.update(read_packet(packet[curs + 4 : curs + 4 + size]))
            curs += 4 + size
        return values
    address, offset = read_string(packet, 0)
    tag, offset = read_string(packet, offset)
    assert tag == ",f"
    return {address: struct.unpack_from(">f", packet, offset)[0]}


class BridgeTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.map_path = self.root / "Houdini Face Map.json"
        self.parameter = HoudiniParameter()
        self.ui_callbacks = []
        self.playbar_callbacks = []
        self.hou = SimpleNamespace(
            fps=lambda: 24,
            isUIAvailable=lambda: True,
            parm=lambda path: self.parameter if path == "/obj/controls/blink" else None,
            playbarEvent=SimpleNamespace(FrameChanged="frame_changed"),
            ui=SimpleNamespace(
                addEventLoopCallback=self.ui_callbacks.append,
                removeEventLoopCallback=self.ui_callbacks.remove,
                eventLoopCallbacks=lambda: list(self.ui_callbacks),
            ),
            playbar=SimpleNamespace(
                addEventCallback=self.playbar_callbacks.append,
                removeEventCallback=self.playbar_callbacks.remove,
                eventCallbacks=lambda: list(self.playbar_callbacks),
            ),
        )
        self.hou_module = patch.dict(sys.modules, {"hou": self.hou})
        self.hou_module.start()
        self.addCleanup(self.hou_module.stop)
        self.channels = {
            "face/blink_both": {"parameter": "/obj/controls/blink", "input": [0, 100], "output": [1, 0]},
            "body/waist": {"parameter": "/obj/controls/blink", "input": [0, 100], "output": [-1, 1]},
        }
        self.map_path.write_text(json.dumps({"schema": live.MAP_SCHEMA, "channels": self.channels}))

    def test_connect_map_calibrates_live_osc_and_releases_callbacks(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.bind(("127.0.0.1", 0))
            udp.settimeout(1)
            with patch.object(live.time, "monotonic", side_effect=[0.0, 0.015, 0.02, 0.04]):
                disconnect = live.connect_map(self.map_path, udp.getsockname()[1], "person123")
                self.ui_callbacks[0]()
                self.assertEqual(read_packet(udp.recv(4096)), {
                    "/persona/person123/face/blink_both": 0.75,
                    "/persona/person123/body/waist": -0.5,
                })
                self.parameter.current = 150.0
                self.ui_callbacks[0]()
                self.playbar_callbacks[0]("frame_changed", 109)
                self.assertEqual(read_packet(udp.recv(4096)), {
                    "/persona/person123/face/blink_both": 0.0,
                    "/persona/person123/body/waist": 1.0,
                })
                self.ui_callbacks[0]()
                udp.settimeout(0.05)
                with self.assertRaises(TimeoutError):
                    udp.recv(4096)
                disconnect()
                disconnect()
                self.assertFalse(self.ui_callbacks)
                self.assertFalse(self.playbar_callbacks)

    def test_bake_and_replay_selected_character_from_an_ordinary_python_process(self):
        output = self.root / "Take.json"
        live.bake(live.load_map(self.map_path), 100, 102, output)
        take = json.loads(output.read_text())
        self.assertEqual(take["first_frame"], 100)
        self.assertEqual(take["fps"], 24)
        self.assertEqual(take["samples"], [
            {"face/blink_both": 1.0, "body/waist": -1.0},
            {"face/blink_both": 0.75, "body/waist": -0.5},
            {"face/blink_both": 0.5, "body/waist": 0.0},
        ])
        with self.assertRaises(FileExistsError):
            live.bake(self.channels, 100, 102, output)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.bind(("127.0.0.1", 0))
            udp.settimeout(1)
            subprocess.run([
                sys.executable, live.__file__, "--replay", str(output),
                "--port", str(udp.getsockname()[1]), "--target", "selected777",
            ], check=True, timeout=3)
            self.assertEqual([read_packet(udp.recv(4096)) for _ in range(3)], [
                {f"/persona/selected777/{channel}": value for channel, value in frame.items()}
                for frame in take["samples"]
            ])

    def test_invalid_inputs_fail_before_callbacks_output_or_partial_osc(self):
        with self.assertRaisesRegex(ValueError, "nonzero input span"):
            live.connect({
                "face/blink_both": {"parameter": "/obj/controls/blink", "input": [0, 0], "output": [0, 1]},
            })
        with self.assertRaisesRegex(ValueError, "Missing Houdini parameters"):
            live.connect({"face/blink_both": "/obj/controls/missing"})
        self.assertFalse(self.ui_callbacks)
        output = self.root / "Invalid Take.json"
        with self.assertRaisesRegex(ValueError, "integer frames"):
            live.bake(self.channels, 102, 100, output)
        self.assertFalse(output.exists())
        output.write_text(json.dumps({
            "schema": live.TAKE_SCHEMA,
            "fps": 24,
            "samples": [{"face/blink_both": 1.0}, {"body/waist": 0.5}],
        }))
        with patch.object(live.socket, "socket") as socket_factory:
            with self.assertRaisesRegex(ValueError, "same controls"):
                live.replay(output)
            socket_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
