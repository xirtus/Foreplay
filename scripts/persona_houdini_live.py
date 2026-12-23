"""Send Houdini parameters to the selected Foreplay Sandbox person over OSC."""

import argparse
from dataclasses import dataclass
import json
import math
import re
import socket
import struct
import time

MAP_SCHEMA = "persona.houdini.control-map/1"
TAKE_SCHEMA = "persona.houdini.control-take/1"
MAX_SAMPLES = 10_000
MAX_CONTROLS = 64
PORT = 17470
_CONTROL = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)+")
_TARGET = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Channel:
    parameter: str
    scale: tuple[float, float, float, float] | None = None

    def value(self, value):
        if self.scale is None:
            return value
        first, last, out_first, out_last = self.scale
        unit = max(0.0, min(1.0, (value - first) / (last - first)))
        return (1.0 - unit) * out_first + unit * out_last


def _channels(mapping):
    if not isinstance(mapping, dict) or not 1 <= len(mapping) <= MAX_CONTROLS:
        raise ValueError(f"Map between 1 and {MAX_CONTROLS} Houdini parameters")
    channels = {}
    for name, channel in mapping.items():
        if not isinstance(name, str) or not _CONTROL.fullmatch(name):
            raise ValueError(f"Invalid Persona control {name!r}")
        if isinstance(channel, str):
            channel = {"parameter": channel}
        if not isinstance(channel, dict) or set(channel) - {"parameter", "input", "output"}:
            raise ValueError(f"Invalid mapping for {name}")
        parameter = channel.get("parameter")
        if not isinstance(parameter, str) or not parameter.startswith("/") or parameter == "/":
            raise ValueError(f"{name} needs an absolute Houdini parameter path")
        scale = None
        if "input" in channel or "output" in channel:
            source = channel.get("input")
            output = channel.get("output")
            if not all(
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and all(type(number) in (int, float) and math.isfinite(number) for number in pair)
                for pair in (source, output)
            ):
                raise ValueError(f"{name} needs finite input and output pairs")
            first, last = source
            if first == last or not math.isfinite(last - first):
                raise ValueError(f"{name} needs a finite, nonzero input span")
            scale = (*source, *output)
        channels[name] = Channel(parameter, scale)
    return channels


def load_map(path):
    """Read a reusable control map and validate every entry."""
    with open(path, encoding="utf-8") as file:
        document = json.load(file)
    if not isinstance(document, dict) or document.get("schema") != MAP_SCHEMA:
        raise ValueError(f"Expected a {MAP_SCHEMA} document")
    mapping = document.get("channels")
    _channels(mapping)
    return mapping


def osc_string(value):
    encoded = value.encode("ascii") + b"\0"
    return encoded + b"\0" * (-len(encoded) % 4)


def message(control, value, target="active"):
    if not _CONTROL.fullmatch(control) or not _TARGET.fullmatch(target):
        raise ValueError(f"Invalid Persona OSC address for {target!r}, {control!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{control} requires a finite number")
    return osc_string(f"/persona/{target}/{control}") + osc_string(",f") + struct.pack(">f", value)


def _packet(controls, target):
    packets = [message(key, value, target) for key, value in controls.items()]
    if not packets:
        return None
    if len(packets) == 1:
        packet = packets[0]
    else:
        packet = b"#bundle\0" + struct.pack(">Q", 1)
        packet += b"".join(struct.pack(">I", len(part)) + part for part in packets)
    if len(packet) > 4096:
        raise ValueError("Send at most 4096 bytes of OSC controls in one update")
    return packet


def send(controls, port=PORT, target="active"):
    """Send a single OSC message or an immediate bundle to localhost."""
    packet = _packet(controls, target)
    if packet is None:
        return
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.sendto(packet, ("127.0.0.1", port))


def _resolve(hou, mapping):
    channels = _channels(mapping)
    missing = [channel.parameter for channel in channels.values() if hou.parm(channel.parameter) is None]
    if missing:
        raise ValueError("Missing Houdini parameters: " + ", ".join(missing))
    return channels


def connect(parameter_paths, port=PORT, target="active"):
    """Watch Houdini parameters and return a function that removes this connection.

    Map Persona control names to absolute Houdini parameter paths or calibrated
    entries with parameter, input and output fields. Use persona_inspect for ranges.
    """
    import hou

    if not hou.isUIAvailable():
        raise RuntimeError("Interactive parameter watching requires the Houdini UI")
    mapping = _resolve(hou, parameter_paths)
    _packet(dict.fromkeys(mapping, 0.0), target)

    last = {}
    last_poll = -math.inf

    def sample():
        nonlocal last_poll
        now = time.monotonic()
        if now - last_poll < 1.0 / 60.0:
            return
        last_poll = now
        values = {}
        for key, channel in mapping.items():
            parm = hou.parm(channel.parameter)
            if parm is not None:
                value = float(parm.eval())
                if math.isfinite(value):
                    value = channel.value(value)
                    if abs(last.get(key, math.inf) - value) > 1e-5:
                        values[key] = value
        if values:
            send(values, port, target)
            last.update(values)

    def on_frame(event, _frame):
        if event == hou.playbarEvent.FrameChanged:
            sample()

    def disconnect():
        if sample in hou.ui.eventLoopCallbacks():
            hou.ui.removeEventLoopCallback(sample)
        if on_frame in hou.playbar.eventCallbacks():
            hou.playbar.removeEventCallback(on_frame)

    hou.ui.addEventLoopCallback(sample)
    hou.playbar.addEventCallback(on_frame)
    return disconnect


def connect_map(path, port=PORT, target="active"):
    return connect(load_map(path), port, target)


def bake(parameter_paths, first_frame, last_frame, output):
    """Sample every inclusive integer frame without changing Houdini's playhead."""
    import hou

    mapping = _resolve(hou, parameter_paths)
    if type(first_frame) is not int or type(last_frame) is not int or not 1 <= last_frame - first_frame + 1 <= MAX_SAMPLES:
        raise ValueError(f"Bake between 1 and {MAX_SAMPLES} integer frames")
    fps = float(hou.fps())
    if not math.isfinite(fps) or not 0.01 <= fps <= 1_000:
        raise ValueError("Expected a frame rate between 0.01 and 1000 FPS")
    parameters = {key: hou.parm(channel.parameter) for key, channel in mapping.items()}
    frames = []
    for frame in range(first_frame, last_frame + 1):
        values = {}
        for key, channel in mapping.items():
            raw = float(parameters[key].evalAtFrame(frame))
            if not math.isfinite(raw):
                raise ValueError(f"{key} is not finite at frame {frame}")
            values[key] = channel.value(raw)
        _packet(values, "active")
        frames.append(values)
    document = {"schema": TAKE_SCHEMA, "fps": fps, "first_frame": first_frame, "samples": frames}
    encoded = json.dumps(document, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
    with open(output, "x", encoding="utf-8") as file:
        file.write(encoded)


def replay(path, port=PORT, target="active"):
    """Preview a baked take at its authored rate over OSC."""
    with open(path, encoding="utf-8") as file:
        document = json.load(file)
    if not isinstance(document, dict) or document.get("schema") != TAKE_SCHEMA:
        raise ValueError(f"Expected a {TAKE_SCHEMA} document")
    fps = document.get("fps")
    samples = document.get("samples")
    if type(fps) not in (float, int) or not math.isfinite(fps) or not 0.01 <= fps <= 1_000:
        raise ValueError("Expected a frame rate between 0.01 and 1000 FPS")
    if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f"Expected between 1 and {MAX_SAMPLES} samples")
    packets = []
    channels = None
    for values in samples:
        if (
            not isinstance(values, dict)
            or not 1 <= len(values) <= MAX_CONTROLS
            or any(type(value) not in (int, float) for value in values.values())
        ):
            raise ValueError("Each sample needs numeric Persona controls")
        if channels is None:
            channels = values.keys()
        if values.keys() != channels:
            raise ValueError("Every sample must contain the same controls")
        packets.append(_packet(values, target))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        start = time.monotonic()
        for index, packet in enumerate(packets):
            remaining = start + index / fps - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
            udp.sendto(packet, ("127.0.0.1", port))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", nargs="?")
    parser.add_argument("value", nargs="?", type=float)
    parser.add_argument("--replay", metavar="TAKE")
    parser.add_argument("--target", default="active")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if args.replay:
        if args.control is not None or args.value is not None:
            parser.error("--replay takes the place of a control and value")
        replay(args.replay, args.port, args.target)
    elif args.control is not None and args.value is not None:
        send({args.control: args.value}, args.port, args.target)
    else:
        parser.error("Provide a control and value, or --replay TAKE")


if __name__ == "__main__":
    main()
