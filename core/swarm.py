from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class Agent:
    id: str
    persona: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)

    def update_state(self, new_state: Dict[str, Any]):
        self.state.update(new_state)

    def to_dict(self) -> Dict[str, Any]:
        """Convert agent to a JSON-serializable dictionary."""
        from dataclasses import asdict
        return asdict(self)

@dataclass
class Swarm:
    agents: Dict[str, Agent] = field(default_factory=dict)
    active_id: Optional[str] = None

    def __post_init__(self):
        # Handle case where agents might be passed as a list in __init__
        if isinstance(self.agents, list):
            agent_list = self.agents
            self.agents = {a.id: a for a in agent_list}

    def add_agent(self, agent: Agent):
        self.agents[agent.id] = agent

    def active_agent(self) -> Agent:
        if self.active_id not in self.agents:
            raise ValueError(f"Agent with id {self.active_id} not found")
        return self.agents[self.active_id]

    def handoff(self, target_id: str) -> Agent:
        if target_id not in self.agents:
            raise ValueError(f"Target agent {target_id} not found")
        self.active_id = target_id
        return self.active_agent()

    def reconcile_branches(self, agent_id: str, branch_histories: List[List[Dict[str, Any]]]):
        """
        Merges divergent agent state histories by identifying the common ancestor 
        and applying a linear reconciliation of divergent events.
        """
        if agent_id not in self.agents:
            return

        agent = self.agents[agent_id]
        base_history = agent.history
        
        if not branch_histories:
            return

        # Find common prefix across all branches and base_history
        common_len = 0
        min_len = min(len(h) for h in branch_histories + [base_history])
        
        for i in range(min_len):
            current_event = base_history[i]
            if all(h[i] == current_event for h in branch_histories):
                common_len += 1
            else:
                break

        reconciled_history = base_history[:common_len]
        # Use content-based deduplication for dicts (since they are not hashable)
        seen_events = []
        
        def is_duplicate(event):
            return any(event == e for e in seen_events)

        for event in reconciled_history:
            seen_events.append(event)

        for branch in branch_histories:
            for event in branch[common_len:]:
                if not is_duplicate(event):
                    reconciled_history.append(event)
                    seen_events.append(event)

        agent.history = reconciled_history