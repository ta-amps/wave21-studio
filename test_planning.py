from pathlib import Path
from unittest import TestCase
import json
from storyboard import plan


class Planner(TestCase):
    def setUp(self):
        self.s = json.loads(Path('sample.json').read_text())

    def test_reference(self):
        self.assertEqual(len(plan(self.s,24)),96)
        self.assertEqual(len(plan(self.s,12)),48)

    def test_adjacent_boundaries(self):
        self.s['scenes'] = [dict(kind='hook_card',t=i*0.1,d=0.1) for i in range(10)]
        self.assertEqual(len(plan(self.s,24)),24)

    def test_discontinuity(self):
        self.s['scenes'][1]['t'] += 0.1
        with self.assertRaises(ValueError):
            plan(self.s,24)
