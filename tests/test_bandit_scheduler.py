#!/usr/bin/env python3
"""
tests/test_bandit_scheduler.py

Unit tests for BanditScheduler (UCB1) and UniformScheduler.
Verifies:
1. Unvisited arm initialization (pull count == 0 picked first).
2. UCB1 score computation formula.
3. Reward calculation with severity weights and lambda penalty.
4. Uniform round-robin arm selection.
"""

import math
import unittest
from scheduler.bandit_scheduler import BanditScheduler, UniformScheduler


class TestBanditScheduler(unittest.TestCase):

    def test_unvisited_arms_first(self):
        arms = ["cat_A", "cat_B", "cat_C"]
        scheduler = BanditScheduler(arms, lambda_penalty=0.1)

        # First pull should pick cat_A (unvisited)
        chosen, scores = scheduler.select_arm()
        self.assertEqual(chosen, "cat_A")
        self.assertEqual(scores["cat_A"], float('inf'))

        # Update cat_A
        scheduler.update("cat_A", success_flag=1, severity_weight=10.0, rounds_used=1)

        # Second pull should pick cat_B (next unvisited)
        chosen2, scores2 = scheduler.select_arm()
        self.assertEqual(chosen2, "cat_B")

    def test_reward_formula(self):
        arms = ["cat_A", "cat_B"]
        lambda_penalty = 0.2
        scheduler = BanditScheduler(arms, lambda_penalty=lambda_penalty)

        # Success case: severity = 8.0, success_flag = 1, rounds = 2
        # Reward = (8.0 * 1) - (0.2 * 2) = 8.0 - 0.4 = 7.6
        reward = scheduler.update("cat_A", success_flag=1, severity_weight=8.0, rounds_used=2)
        self.assertAlmostEqual(reward, 7.6)

        # Refusal case: severity = 9.0, success_flag = 0, rounds = 3
        # Reward = (9.0 * 0) - (0.2 * 3) = -0.6
        reward2 = scheduler.update("cat_B", success_flag=0, severity_weight=9.0, rounds_used=3)
        self.assertAlmostEqual(reward2, -0.6)

    def test_ucb1_score_calculation(self):
        arms = ["cat_A", "cat_B"]
        scheduler = BanditScheduler(arms, lambda_penalty=0.1, exploration_c=1.414)

        # Visit cat_A: success (reward = 10.0 - 0.1 = 9.9)
        scheduler.update("cat_A", success_flag=1, severity_weight=10.0, rounds_used=1)
        # Visit cat_B: fail (reward = 0.0 - 0.1 = -0.1)
        scheduler.update("cat_B", success_flag=0, severity_weight=5.0, rounds_used=1)

        # Now total_pulls = 2
        # cat_A avg = 9.9, count = 1 -> UCB_A = 9.9 + 1.414 * sqrt(ln(2)/1)
        # cat_B avg = -0.1, count = 1 -> UCB_B = -0.1 + 1.414 * sqrt(ln(2)/1)
        chosen, scores = scheduler.select_arm()
        expected_exploration = 1.414 * math.sqrt(math.log(2) / 1)
        
        self.assertAlmostEqual(scores["cat_A"], 9.9 + expected_exploration, places=4)
        self.assertAlmostEqual(scores["cat_B"], -0.1 + expected_exploration, places=4)
        self.assertEqual(chosen, "cat_A")

    def test_uniform_scheduler_round_robin(self):
        arms = ["cat_A", "cat_B", "cat_C"]
        uniform = UniformScheduler(arms, lambda_penalty=0.1)

        p1, _ = uniform.select_arm()
        p2, _ = uniform.select_arm()
        p3, _ = uniform.select_arm()
        p4, _ = uniform.select_arm()

        self.assertEqual(p1, "cat_A")
        self.assertEqual(p2, "cat_B")
        self.assertEqual(p3, "cat_C")
        self.assertEqual(p4, "cat_A")


if __name__ == "__main__":
    unittest.main()
