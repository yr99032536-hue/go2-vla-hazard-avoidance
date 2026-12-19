"""Exercise follower configuration without opening a serial port."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from soarm_nbv.jetson_tools import zmq_arm_follower as follower


class FollowerConfigTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="팔로워 설정 ")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "joint ranges.json"
        self.data = {str(i): {"range_min": 100, "range_max": 3900} for i in range(1, 7)}

    def read(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return follower.load_ranges(self.path)

    def test_missing_configuration_prevents_startup(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            follower.main()

    def test_numeric_and_named_keys(self):
        self.data["gripper"] = dict(self.data.pop("6"), id=6)
        ranges = self.read()
        self.assertEqual(follower.deg_to_tick(1, 0, ranges), 2000)
        self.assertEqual(follower.deg_to_tick(6, 100, ranges), 3900)

    def test_invalid_ranges_fail_before_connecting(self):
        for invalid in (0, 100, 4096, True, "3150"):
            self.data["2"]["range_max"] = invalid
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.read()

    def test_missing_or_duplicate_motor(self):
        del self.data["3"]
        with self.assertRaises(ValueError):
            self.read()
        self.data["elbow"] = dict(self.data["4"], id=4)
        with self.assertRaises(ValueError):
            self.read()

    def test_neutral_pose_report_does_not_patch_driver(self):
        sdk = Mock(COMM_SUCCESS=0)
        sdk.PacketHandler.return_value.write1ByteTxRx.return_value = (0, 0)
        sdk.PacketHandler.return_value.read2ByteTxRx.return_value = (2050, 0, 0)
        with patch.dict("sys.modules", {"scservo_sdk": sdk}), patch("builtins.input", return_value=""), \
                patch.dict(os.environ, FOLLOWER_PORT="mock", FOLLOWER_ZERO_REPORT=str(self.path)):
            from soarm_nbv.jetson_tools import calibrate_follower_v2
            calibrate_follower_v2.main()
            sdk.PortHandler.return_value.closePort.assert_called_once()
            report = json.loads(self.path.read_text())
            self.assertEqual(report["zero_offsets_ticks"], dict.fromkeys(self.data, 2))
            with self.assertRaises(ValueError):
                follower.load_ranges(self.path)
