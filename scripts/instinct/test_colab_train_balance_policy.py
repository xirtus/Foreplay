# SPDX-License-Identifier: MPL-2.0
"""Offline unit tests for scripts/instinct/colab_train_balance_policy.py."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_train_balance_policy as ctb


def _zero_params() -> dict[str, list[float]]:
    return {
        "mean": [0.0] * ctb.IN_DIM,
        "scale": [1.0] * ctb.IN_DIM,
        "w1": [0.0] * (ctb.H1_DIM * ctb.IN_DIM),
        "b1": [0.0] * ctb.H1_DIM,
        "w2": [0.0] * (ctb.H2_DIM * ctb.H1_DIM),
        "b2": [0.0] * ctb.H2_DIM,
        "w3": [0.0] * (ctb.OUT_DIM * ctb.H2_DIM),
        "b3": [0.0] * ctb.OUT_DIM,
    }


class BalancePolicyFormatTests(unittest.TestCase):
    def test_header_and_exact_byte_length(self) -> None:
        params = _zero_params()
        sources = "synthetic:unit_test"
        metadata = '{"k":"v"}'
        blob = ctb.pack_fpbal001(**params, sources=sources, metadata=metadata)

        expected_len = ctb.expected_fpbal001_bytes(len(sources.encode("utf-8")), len(metadata.encode("utf-8")))
        self.assertEqual(len(blob), expected_len)
        self.assertEqual(blob[:8], b"FPBAL001")

        version, in_dim, h1, h2, out_dim = struct.unpack_from("<5I", blob, 8)
        self.assertEqual((version, in_dim, h1, h2, out_dim), (1, 14, 64, 64, 5))

        unpacked = ctb.unpack_fpbal001(blob)
        self.assertEqual(unpacked["sources"], sources)
        self.assertEqual(unpacked["metadata"], metadata)
        self.assertEqual(len(unpacked["w1"]), 64 * 14)
        self.assertEqual(len(unpacked["b1"]), 64)
        self.assertEqual(len(unpacked["w2"]), 64 * 64)
        self.assertEqual(len(unpacked["b2"]), 64)
        self.assertEqual(len(unpacked["w3"]), 5 * 64)
        self.assertEqual(len(unpacked["b3"]), 5)

    def test_zero_variance_guard(self) -> None:
        params = _zero_params()
        params["scale"] = [0.0, 1e-6, 9.99e-4, 1e-3, 0.25] + [2.0] * (ctb.IN_DIM - 5)
        blob = ctb.pack_fpbal001(**params)
        unpacked = ctb.unpack_fpbal001(blob)

        self.assertEqual(unpacked["scale"][0], 1.0)
        self.assertEqual(unpacked["scale"][1], 1.0)
        self.assertEqual(unpacked["scale"][2], 1.0)
        self.assertAlmostEqual(unpacked["scale"][3], 1e-3, places=6)
        self.assertAlmostEqual(unpacked["scale"][4], 0.25, places=6)

        # Negative std must be rejected.
        bad = dict(params)
        bad["scale"] = [-0.1] + [1.0] * (ctb.IN_DIM - 1)
        with self.assertRaises(ValueError):
            ctb.pack_fpbal001(**bad)

    def test_nan_and_inf_rejection(self) -> None:
        for field in ("mean", "scale", "w1", "b1", "w2", "b2", "w3", "b3"):
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                params = _zero_params()
                params[field] = list(params[field])
                params[field][0] = bad_val
                with self.assertRaises(ValueError, msg=f"{field} accepted {bad_val}"):
                    ctb.pack_fpbal001(**params)

    def test_shape_mismatch_and_truncation_rejected(self) -> None:
        params = _zero_params()
        params["w1"] = params["w1"][:-1]
        with self.assertRaises(ValueError):
            ctb.pack_fpbal001(**params)

        good = ctb.pack_fpbal001(**_zero_params())
        with self.assertRaises(ValueError):
            ctb.unpack_fpbal001(good[:-4])
        with self.assertRaises(ValueError):
            ctb.unpack_fpbal001(good + b"\x00\x00\x00\x00")
        with self.assertRaises(ValueError):
            ctb.unpack_fpbal001(b"FPBAL999" + good[8:])

    def test_predict_math_matches_rust_spec(self) -> None:
        params = _zero_params()
        # Zero head yields exact zero residual and unit step duration scale.
        zero_out = ctb.predict_stdlib(ctb.unpack_fpbal001(ctb.pack_fpbal001(**params)), [1.0] * ctb.IN_DIM)
        self.assertEqual(zero_out, [0.0, 0.0, 0.0, 0.0, 1.0])

        # Verify output squashing formula, clamping [-10, 10], SiLU, and row-major layout.
        params["mean"][0] = 1.0
        params["scale"][0] = 0.5
        params["w1"][0] = 0.25  # row 0, col 0 -> neuron h1[0]
        params["w2"][0] = 0.50  # row 0, col 0 -> neuron h2[0]
        params["w3"][0 * ctb.H2_DIM + 0] = 1.0   # o0
        params["w3"][2 * ctb.H2_DIM + 0] = -1.0  # o2
        params["w3"][4 * ctb.H2_DIM + 0] = 0.5   # o4
        params["b3"] = [0.1, -0.2, 0.3, -0.4, 0.2]

        model = ctb.unpack_fpbal001(ctb.pack_fpbal001(**params))
        x = [100.0] + [0.0] * (ctb.IN_DIM - 1)  # (100 - 1) / 0.5 = 198 -> clamped to 10.0
        got = ctb.predict_stdlib(model, x)

        z1 = 0.25 * 10.0
        h1_0 = z1 / (1.0 + math.exp(-z1))
        z2 = 0.50 * h1_0
        h2_0 = z2 / (1.0 + math.exp(-z2))
        o0 = h2_0 + 0.1
        o1 = -0.2
        o2 = -h2_0 + 0.3
        o3 = -0.4
        o4 = 0.5 * h2_0 + 0.2
        expected = [
            math.tanh(o0) * 0.25,
            math.tanh(o1) * 0.25,
            math.tanh(o2) * 2.0,
            math.tanh(o3) * 2.0,
            1.0 + 0.5 * math.tanh(o4),
        ]
        for a, b in zip(got, expected):
            self.assertAlmostEqual(a, b, places=6)

    def test_dry_run_unit_test_flag(self) -> None:
        rc = ctb.main(["--dry-run-unit-test"])
        self.assertEqual(rc, 0)

    def test_norm_stats_zero_variance_guard(self) -> None:
        samples = [[3.0] + [float(i)] * (ctb.IN_DIM - 1) for i in range(5)]
        mean, scale = ctb.compute_norm_stats_stdlib(samples)
        self.assertAlmostEqual(mean[0], 3.0, places=6)
        self.assertEqual(scale[0], 1.0)
        self.assertGreater(scale[1], 1.0)

    def test_stance_lane_offset_constants_and_behavior(self) -> None:
        self.assertAlmostEqual(ctb.STANCE_HALF_WIDTH_M, 0.12, places=6)
        self.assertAlmostEqual(ctb.STANCE_LANE_LATERAL_RATIO, 0.55, places=6)

        # Minimal 1-env scalar tensor shim to execute both rollout paths without torch.
        class _Scalar:
            def __init__(self, val):
                self.val = val
                self.shape = (1,)
                self.device = "cpu"
                self.dtype = type(val)

            def _v(self, other):
                return other.val if isinstance(other, _Scalar) else other

            def __add__(self, o): return _Scalar(self.val + self._v(o))
            def __radd__(self, o): return _Scalar(self._v(o) + self.val)
            def __sub__(self, o): return _Scalar(self.val - self._v(o))
            def __rsub__(self, o): return _Scalar(self._v(o) - self.val)
            def __mul__(self, o): return _Scalar(self.val * self._v(o))
            def __rmul__(self, o): return _Scalar(self._v(o) * self.val)
            def __truediv__(self, o): return _Scalar(self.val / self._v(o))
            def __rtruediv__(self, o): return _Scalar(self._v(o) / self.val)
            def __pow__(self, o): return _Scalar(self.val ** self._v(o))
            def __neg__(self): return _Scalar(-self.val)
            def __lt__(self, o): return _Scalar(self.val < self._v(o))
            def __le__(self, o): return _Scalar(self.val <= self._v(o))
            def __gt__(self, o): return _Scalar(self.val > self._v(o))
            def __ge__(self, o): return _Scalar(self.val >= self._v(o))
            def __eq__(self, o): return _Scalar(self.val == self._v(o))
            def __ne__(self, o): return _Scalar(self.val != self._v(o))
            def __and__(self, o): return _Scalar(bool(self.val) and bool(self._v(o)))
            def __or__(self, o): return _Scalar(bool(self.val) or bool(self._v(o)))
            def __invert__(self): return _Scalar(not bool(self.val))
            def __getitem__(self, idx): return _Scalar(self.val[idx] if isinstance(self.val, list) else self.val)
            def __bool__(self): return bool(self.val)
            def clone(self): return _Scalar(self.val)
            def to(self, dtype): return _Scalar(float(self.val) if dtype is float else self.val)
            def any(self): return _Scalar(bool(self.val))
            def float(self): return _Scalar(float(self.val))
            def mean(self): return _Scalar(float(self.val))
            def item(self): return self.val

        class _NoGrad:
            def __enter__(self): return None
            def __exit__(self, *args): return False

        class _FakeTorch:
            int64 = int
            bool = bool
            @staticmethod
            def no_grad(): return _NoGrad()
            @staticmethod
            def zeros(n, dtype=float, device=None): return _Scalar(0.0 if n == () else (False if dtype is bool else 0.0))
            @staticmethod
            def ones(n, dtype=float, device=None): return _Scalar(True if dtype is bool else 1.0)
            @staticmethod
            def full(shape, val, dtype=float, device=None): return _Scalar(val)
            @staticmethod
            def zeros_like(x): return _Scalar(0 if isinstance(x.val, int) and not isinstance(x.val, bool) else 0.0)
            @staticmethod
            def ones_like(x): return _Scalar(1.0)
            @staticmethod
            def full_like(x, val): return _Scalar(val)
            @staticmethod
            def clamp(x, min=None, max=None):
                v = x.val
                lo = min.val if isinstance(min, _Scalar) else min
                hi = max.val if isinstance(max, _Scalar) else max
                if lo is not None and v < lo: v = lo
                if hi is not None and v > hi: v = hi
                return _Scalar(v)
            @staticmethod
            def sqrt(x): return _Scalar(math.sqrt(x.val))
            @staticmethod
            def sin(x): return _Scalar(math.sin(x.val))
            @staticmethod
            def abs(x): return _Scalar(abs(x.val))
            @staticmethod
            def minimum(a, b): return _Scalar(min(a.val, b.val))
            @staticmethod
            def maximum(a, b): return _Scalar(max(a.val, b.val))
            @staticmethod
            def where(cond, a, b): return _Scalar(a.val if cond.val else b.val)
            @staticmethod
            def sigmoid(x):
                v = max(-60.0, min(60.0, x.val))
                return _Scalar(1.0 / (1.0 + math.exp(-v)))
            @staticmethod
            def relu(x): return _Scalar(max(0.0, x.val))
            @staticmethod
            def stack(xs, dim=1): return _Scalar([t.val for t in xs])

        class _RowScalar(_Scalar):
            def __getitem__(self, idx):
                if isinstance(idx, tuple) and idx[0] == slice(None):
                    return _Scalar(self.val[0][idx[1]])
                return super().__getitem__(idx)

        def _capture_reach_x(rollout_fn, vx0: float, vz0: float, res_dx: float = 0.0) -> list[float]:
            captured: list[float] = []
            real_clamp_vec2 = ctb._clamp_vec2_norm

            def _spy_clamp(torch_mod, dx, dz, max_norm):
                if isinstance(max_norm, (int, float)) and abs(max_norm - ctb.MAX_STEP_REACH_M) < 1e-9:
                    captured.append(dx.val)
                return real_clamp_vec2(torch_mod, dx, dz, max_norm)

            class _ConstRowModel:
                def __call__(self, feats, mean, scale):
                    return _RowScalar([[res_dx, 0.0, 0.0, 0.0, 1.0]])

            sc = {
                "mu": _Scalar(0.85),
                "slope_x": _Scalar(0.0),
                "slope_z": _Scalar(0.0),
                "step_h": _Scalar(0.0),
                "vx0": _Scalar(vx0),
                "vz0": _Scalar(vz0),
                "ang_vx0": _Scalar(0.0),
                "ang_vz0": _Scalar(0.0),
            }
            ctb._clamp_vec2_norm = _spy_clamp
            try:
                rollout_fn(_FakeTorch, sc, _ConstRowModel(), _Scalar(0.0), _Scalar(1.0), steps=1)
            finally:
                ctb._clamp_vec2_norm = real_clamp_vec2
            return captured

        # Forward shove with slight +x drift (xi_x > 0 -> left foot closer, right foot
        # trails so pick_left=False -> side = -1 -> offset = -0.12 m).
        # Compare res_dx=0.0 vs res_dx=+0.05 to verify offset is applied after res_dx.
        fwd_0 = _capture_reach_x(ctb._evaluate_discrete, 0.05, 1.8, res_dx=0.0)
        fwd_5 = _capture_reach_x(ctb._evaluate_discrete, 0.05, 1.8, res_dx=0.05)
        self.assertEqual(len(fwd_0), 1)
        self.assertAlmostEqual(fwd_5[0] - fwd_0[0], 0.05, places=6)
        omega0 = math.sqrt(ctb.GRAVITY / ctb.COM_HEIGHT_M)
        xi_x = 0.05 / omega0
        xi_z = 1.8 / omega0
        dist = math.hypot(xi_x, xi_z)
        dir_x, dir_z = xi_x / dist, xi_z / dist
        overshoot = ctb.STEP_OVERSHOOT_BASE_M + (0.05 * dir_x + 1.8 * dir_z) * ctb.STEP_OVERSHOOT_VEL_GAIN_S
        expected_reach_x = (xi_x + dir_x * overshoot - ctb.STANCE_HALF_WIDTH_M) - (-ctb.STANCE_HALF_WIDTH_M)
        self.assertAlmostEqual(fwd_0[0], expected_reach_x, places=6)

        # Pure lateral shove (lateral > 0.55 * (lateral + forward)): NO stance-lane offset.
        lat_0 = _capture_reach_x(ctb._evaluate_discrete, 1.8, 0.0, res_dx=0.0)
        self.assertEqual(len(lat_0), 1)
        xi_x_lat = 1.8 / omega0
        overshoot_lat = ctb.STEP_OVERSHOOT_BASE_M + 1.8 * ctb.STEP_OVERSHOOT_VEL_GAIN_S
        expected_lat_reach_x = (xi_x_lat + overshoot_lat) - (-ctb.STANCE_HALF_WIDTH_M)
        self.assertAlmostEqual(lat_0[0], expected_lat_reach_x, places=6)

        # Differentiable rollout applies the matching soft lateral stance-lane offset.
        diff_fwd_0 = _capture_reach_x(ctb._rollout_differentiable, 0.05, 1.8, res_dx=0.0)
        diff_fwd_5 = _capture_reach_x(ctb._rollout_differentiable, 0.05, 1.8, res_dx=0.05)
        self.assertEqual(len(diff_fwd_0), 1)
        self.assertAlmostEqual(diff_fwd_5[0] - diff_fwd_0[0], 0.05, places=6)
        dl_sq = (ctb.STANCE_HALF_WIDTH_M - xi_x) ** 2 + xi_z ** 2
        dr_sq = (-ctb.STANCE_HALF_WIDTH_M - xi_x) ** 2 + xi_z ** 2
        w_left = 1.0 / (1.0 + math.exp(-(dl_sq - dr_sq) / 0.02))
        cand_start_x = w_left * ctb.STANCE_HALF_WIDTH_M + (1.0 - w_left) * (-ctb.STANCE_HALF_WIDTH_M)
        side = 2.0 * w_left - 1.0
        expected_diff_fwd = (xi_x + dir_x * overshoot + side * ctb.STANCE_HALF_WIDTH_M) - cand_start_x
        self.assertAlmostEqual(diff_fwd_0[0], expected_diff_fwd, places=6)

        diff_lat_0 = _capture_reach_x(ctb._rollout_differentiable, 1.8, 0.0, res_dx=0.0)
        self.assertEqual(len(diff_lat_0), 1)
        dl_sq_l = (ctb.STANCE_HALF_WIDTH_M - xi_x_lat) ** 2
        dr_sq_l = (-ctb.STANCE_HALF_WIDTH_M - xi_x_lat) ** 2
        w_left_l = 1.0 / (1.0 + math.exp(-(dl_sq_l - dr_sq_l) / 0.02))
        cand_start_x_l = w_left_l * ctb.STANCE_HALF_WIDTH_M + (1.0 - w_left_l) * (-ctb.STANCE_HALF_WIDTH_M)
        expected_diff_lat = (xi_x_lat + overshoot_lat) - cand_start_x_l
        self.assertAlmostEqual(diff_lat_0[0], expected_diff_lat, places=6)

    def test_torch_rollout_smoke_if_installed(self) -> None:
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("torch not installed in local environment")
        torch_mod, nn_mod, _ = ctb._import_torch()
        sc = ctb._sample_scenarios(torch_mod, 16, 42, torch_mod.device("cpu"))
        model = ctb.build_policy_module(nn_mod)
        loss, _ = ctb._rollout_differentiable(
            torch_mod,
            sc,
            model,
            torch_mod.zeros(ctb.IN_DIM),
            torch_mod.ones(ctb.IN_DIM),
            steps=10,
        )
        loss.backward()
        self.assertTrue(math.isfinite(float(loss.item())))


if __name__ == "__main__":
    unittest.main()
