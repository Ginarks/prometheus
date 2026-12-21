from core.swarm import Agent, Swarm
import unittest

class TestSwarmIntegration(unittest.TestCase):
    def setUp(self):
        self.agent_a = Agent(id="A", persona="Assistant A")
        self.agent_b = Agent(id="B", persona="Assistant B")
        self.swarm = Swarm(agents=[self.agent_a, self.agent_b], active_id="A")

    def test_initial_active_agent(self):
        self.assertEqual(self.swarm.active_id, "A")
        self.assertEqual(self.swarm.active_agent(), self.agent_a)

    def test_handoff_success(self):
        target = self.swarm.handoff("B")
        self.assertEqual(target, self.agent_b)
        self.assertEqual(self.swarm.active_id, "B")
        self.assertEqual(self.swarm.active_agent(), self.agent_b)

    def test_handoff_invalid_id(self):
        with self.assertRaises(ValueError) as cm:
            self.swarm.handoff("C")
        self.assertIn("Target agent C not found", str(cm.exception))

    def test_active_agent_invalid_state(self):
        self.swarm.active_id = "C"
        with self.assertRaises(ValueError) as cm:
            self.swarm.active_agent()
        self.assertIn("Agent with id C not found", str(cm.exception))

if __name__ == "__main__":
    unittest.main()