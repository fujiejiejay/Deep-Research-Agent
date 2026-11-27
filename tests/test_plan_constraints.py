"""Depth presets must not silently demand multi-source evidence in quick mode."""
from unittest import TestCase

from deep_research.graph.nodes.plan_research import ProposedTask, apply_depth_constraints


class PlanConstraintTests(TestCase):
    def test_quick_clamps_sources_but_standard_keeps_planner_choice(self):
        quick = [ProposedTask(question='q', query='q', min_sources=3)]
        apply_depth_constraints(quick, 'quick')
        self.assertEqual(quick[0].min_sources, 1)

        standard = [ProposedTask(question='q', query='q', min_sources=3)]
        apply_depth_constraints(standard, 'standard')
        self.assertEqual(standard[0].min_sources, 3)
