"""Check launch paths without starting ROS, Isaac Sim or a robot."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LaunchPathTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Go2 경로 ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "clone with spaces"
        self.scripts = self.repo / "framework/scripts"
        self.scripts.mkdir(parents=True)
        self.launcher = self.scripts / "run_binary_tree_vision_demo.sh"
        for name in (self.launcher.name, "vision_paths.sh"):
            shutil.copy(ROOT / "framework/scripts" / name, self.scripts)
        self.env = {
            "HOME": str(self.base),
            "PATH": os.environ["PATH"],
            "BINARY_TREE_VLA_ARM_POLICY": "1",
            "ROS_HUMBLE_SETUP": str(self.base / "fake ROS/setup.bash"),
        }

    def check(self):
        return subprocess.run(
            ["bash", str(self.launcher), "--check"], cwd=self.base,
            env=self.env, text=True, capture_output=True,
        )

    def test_missing_dependencies_listed_without_launching(self):
        result = self.check()
        self.assertEqual(result.returncode, 2)
        self.assertIn("model_12999.pt", result.stderr)
        self.assertIn("pretrained_model/config.json", result.stderr)
        self.assertIn(str(self.repo / "framework/install/setup.bash"), result.stderr)
        self.assertFalse((self.repo / "data").exists())

    def test_override_paths_are_preserved(self):
        models = self.base / "외부 robot models"
        isaac = self.base / "Isaac Sim"
        self.env.update(
            ROBOT_MODELS_ROOT=str(models), ISAAC_ENV=str(isaac),
            GO2_POLICY_PATH=str(self.base / "external model.pt"),
            LEROBOT_PYTHON=str(self.base / "arm python"),
        )
        for path in (
            Path(self.env["ROS_HUMBLE_SETUP"]),
            self.repo / "framework/install/setup.bash",
            models / "src/sim/go2_soarm.py",
            models / "src/sim/generate_binary_tree_hazard_map.py",
            models / "src/sim/verify_go2_policy_abi.py",
            models / "src/sim/run_active_slam_binary_tree_ros2.sh",
            models / "assets/urdf/so101_7motor_reversed/go2_with_so101_7motor_reversed.urdf",
            Path(self.env["GO2_POLICY_PATH"]),
            models / "checkpoints/go2_flat/model_12999.pt",
            models / "soarm_nbv/smolvla_hazard_policy_runner.py",
            models / "checkpoints/hazard/pretrained_model/config.json",
            isaac / "bin/python", Path(self.env["LEROBOT_PYTHON"]),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("exit 99\n")
            path.chmod(0o700)
        (isaac / "lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib").mkdir(parents=True)
        (self.repo / "framework/install_isaac311/go2_active_slam_interfaces/lib/python3.11/site-packages").mkdir(parents=True)
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("paths OK", result.stdout)

    def test_conversion_arguments_survive_spaces(self):
        python = self.base / "mock python"
        python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        python.chmod(0o700)
        self.env["LEROBOT_PYTHON"] = str(python)
        script = ROOT / "robot_models/soarm_nbv/convert_nbv_dataset.sh"
        result = subprocess.run(
            ["bash", str(script), "data in", "local/test", "data out"],
            cwd=self.base, env=self.env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(result.stdout.splitlines(), [
            str(script.with_name("convert_to_lerobot.py")), "--src", "data in",
            "--repo-id", "local/test", "--out-dir", "data out",
        ])
