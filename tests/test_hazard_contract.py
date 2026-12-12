"""Offline checks for the eight-output policy. No ROS or simulator required."""

import unittest

import numpy as np

from soarm_nbv.hazard_vla_contract import (
    classify_policy_decision,
    compose_hazard_action,
    decode_hazard_action,
    split_hazard_action,
    stable_final_decision,
)


class HazardContractTest(unittest.TestCase):
    def test_decision_is_separate_from_seven_joints(self):
        joints = np.arange(7, dtype=np.float32)
        action = compose_hazard_action(joints, -1)
        self.assertEqual(action.shape, (8,))
        decoded, decision = split_hazard_action(action.tobytes())
        np.testing.assert_array_equal(decoded, joints)
        self.assertEqual(decision, -1)

    def test_thresholds_are_inclusive(self):
        for value, expected in [(-0.5, -1), (-0.49, 0), (0.49, 0), (0.5, 1)]:
            with self.subTest(value=value):
                self.assertEqual(classify_policy_decision(value), expected)

    def test_only_the_last_three_matching_decisions_count(self):
        for sign in (-1, 1):
            sample = 0.9 * sign
            self.assertEqual(stable_final_decision([sample] * 2), 0)
            self.assertEqual(stable_final_decision([sample] * 3), sign)
            self.assertEqual(stable_final_decision([sample] * 3 + [0.0]), 0)
            self.assertEqual(stable_final_decision([sample, -sample, sample]), 0)

    def test_reject_invalid_actions(self):
        for action in (np.zeros(7, dtype=np.float32), bytes(28), np.full(8, np.nan, dtype=np.float32)):
            with self.assertRaises(ValueError):
                decode_hazard_action(action)
        with self.assertRaises(TypeError):
            decode_hazard_action(np.zeros(8, dtype=np.float64))
