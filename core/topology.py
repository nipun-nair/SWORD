"""
Workflow topology representation and search operations.
Topology is a DAG where nodes are agents and edges define message flow.
"""
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
import copy
import random
import json

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    # Minimal DAG implementation fallback

from sword.core.agents import GeneralAgent, AgentConfig


@dataclass
class TopologyConfig:
    max_agents: int = 8
    min_agents: int = 2
    max_edges_per_node: int = 4
    allow_cycles: bool = False  # Must be False for valid workflow


class WorkflowTopology:
    """
    Represents a multi-agent workflow as a DAG.

    Nodes: Agents (GeneralAgent instances)
    Edges: Directed data flow between agents

    The topology is learnable and can be mutated during optimization.
    """

    def __init__(self, config: Optional[TopologyConfig] = None):
        self.config = config or TopologyConfig()
        self.agents: Dict[str, GeneralAgent] = {}
        self.edges: List[Tuple[str, str]] = []  # (source, target)
        self.entry_points: List[str] = []  # Agents that receive raw task input
        self.exit_points: List[str] = []   # Agents whose outputs are final
        self._agent_counter = 0

    def add_agent(self, agent: GeneralAgent, is_entry: bool = False, is_exit: bool = False) -> str:
        """Add an agent to the topology."""
        if len(self.agents) >= self.config.max_agents:
            raise ValueError(f"Max agents ({self.config.max_agents}) reached")

        name = agent.config.name
        if name in self.agents:
            # Auto-rename
            name = f"{name}_{self._agent_counter}"
            self._agent_counter += 1
            agent.config.name = name

        self.agents[name] = agent
        if is_entry:
            self.entry_points.append(name)
        if is_exit:
            self.exit_points.append(name)
        return name

    def remove_agent(self, name: str):
        """Remove an agent and its edges."""
        if name in self.agents:
            del self.agents[name]
        self.edges = [(s, t) for s, t in self.edges if s != name and t != name]
        self.entry_points = [e for e in self.entry_points if e != name]
        self.exit_points = [e for e in self.exit_points if e != name]

    def add_edge(self, source: str, target: str) -> bool:
        """Add a directed edge. Returns False if invalid."""
        if source not in self.agents or target not in self.agents:
            return False
        if (source, target) in self.edges:
            return False
        if source == target:
            return False

        # Check cycle
        if not self.config.allow_cycles:
            temp_edges = self.edges + [(source, target)]
            if self._has_cycle(temp_edges):
                return False

        # Check max in-degree
        in_count = sum(1 for s, t in self.edges if t == target)
        if in_count >= self.config.max_edges_per_node:
            return False

        self.edges.append((source, target))
        return True

    def remove_edge(self, source: str, target: str):
        """Remove an edge."""
        if (source, target) in self.edges:
            self.edges.remove((source, target))

    def _has_cycle(self, edges: List[Tuple[str, str]]) -> bool:
        """Check if edges form a cycle using DFS."""
        adj = {}
        for s, t in edges:
            adj.setdefault(s, []).append(t)

        visited = set()
        rec_stack = set()

        def dfs(node):
            visited.add(node)
            rec_stack.add(node)
            for neighbor in adj.get(node, []):
                if neighbor not in visited:
                    if dfs(neighbor):
                        return True
                elif neighbor in rec_stack:
                    return True
            rec_stack.remove(node)
            return False

        for node in list(self.agents.keys()):
            if node not in visited:
                if dfs(node):
                    return True
        return False

    def get_upstream(self, agent_name: str) -> List[str]:
        """Get agents that feed into this agent."""
        return [s for s, t in self.edges if t == agent_name]

    def get_downstream(self, agent_name: str) -> List[str]:
        """Get agents that this agent feeds into."""
        return [t for s, t in self.edges if s == agent_name]

    def get_execution_order(self) -> List[str]:
        """Topological sort for execution."""
        if HAS_NETWORKX:
            G = nx.DiGraph()
            for name in self.agents:
                G.add_node(name)
            for s, t in self.edges:
                G.add_edge(s, t)
            try:
                return list(nx.topological_sort(G))
            except nx.NetworkXUnfeasible:
                raise ValueError("Cycle detected in topology")
        else:
            # Kahn's algorithm
            in_degree = {name: 0 for name in self.agents}
            adj = {name: [] for name in self.agents}
            for s, t in self.edges:
                in_degree[t] += 1
                adj[s].append(t)

            queue = [n for n, d in in_degree.items() if d == 0]
            order = []
            while queue:
                node = queue.pop(0)
                order.append(node)
                for neighbor in adj[node]:
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        queue.append(neighbor)

            if len(order) != len(self.agents):
                raise ValueError("Cycle detected in topology")
            return order

    def ensure_data_flow(self) -> "WorkflowTopology":
        """
        Guarantee task_input flows from entry to exit so that evaluation
        measures prediction quality, not structural accidents.

        Three invariants enforced without removing existing edges:
          1. Entry agent has at least one outgoing edge.
          2. Exit agent has at least one incoming edge.
          3. A reachable path exists from every entry to every exit.

        Called after random initialization and after every mutation.
        """
        if not self.agents:
            return self
        agents = list(self.agents.keys())

        # Invariant 1: entry must have at least one outgoing edge
        for entry in self.entry_points:
            if not any(s == entry for s, t in self.edges):
                for t in [a for a in agents if a != entry]:
                    if self.add_edge(entry, t):
                        break  # one edge is enough

        # Invariant 2: exit must have at least one incoming edge
        for exit_ in self.exit_points:
            if not any(t == exit_ for s, t in self.edges):
                for s in [a for a in reversed(agents) if a != exit_]:
                    if self.add_edge(s, exit_):
                        break

        # Invariant 3: a path must exist from each entry to each exit
        for entry in self.entry_points:
            for exit_ in self.exit_points:
                if not self._path_exists(entry, exit_):
                    # Try direct edge first
                    if not self.add_edge(entry, exit_):
                        # Route through an intermediate agent
                        for mid in [a for a in agents if a != entry and a != exit_]:
                            self.add_edge(entry, mid)
                            if self.add_edge(mid, exit_):
                                break
        return self

    def _path_exists(self, src: str, dst: str) -> bool:
        """BFS: returns True if dst is reachable from src via current edges."""
        adj = {}
        for s, t in self.edges:
            adj.setdefault(s, []).append(t)
        visited, queue = set(), [src]
        while queue:
            node = queue.pop(0)
            if node == dst:
                return True
            if node in visited:
                continue
            visited.add(node)
            queue.extend(adj.get(node, []))
        return False

    def execute(self, task_input: Dict[str, Any], task_context: str) -> Dict[str, Any]:
        """
        Execute the workflow on task input.

        Args:
            task_input: Raw input data for the task
            task_context: Task description

        Returns:
            Dictionary of final outputs from exit agents
        """
        execution_order = self.get_execution_order()
        agent_outputs: Dict[str, Dict[str, Any]] = {}

        for agent_name in execution_order:
            agent = self.agents[agent_name]
            upstream = self.get_upstream(agent_name)

            # Build inputs
            if agent_name in self.entry_points:
                # Entry agents get task input + upstream outputs
                inputs = {"task_input": task_input}
                for up in upstream:
                    inputs[up] = agent_outputs.get(up, {})
            else:
                inputs = {}
                for up in upstream:
                    inputs[up] = agent_outputs.get(up, {})

            # Run agent
            outputs = agent.run(inputs, task_context)
            agent_outputs[agent_name] = outputs

        # Collect final outputs
        final_outputs = {}
        for exit_name in self.exit_points:
            if exit_name in agent_outputs:
                final_outputs[exit_name] = agent_outputs[exit_name]

        # Fallback: if exit_points misconfigured or produced nothing,
        # return all agent outputs so extract_prediction always has
        # something to parse. Prevents structural bugs causing score=0.0.
        if not final_outputs:
            final_outputs = agent_outputs

        return final_outputs

    def mutate(self, agent_factory, mutation_type: Optional[str] = None) -> "WorkflowTopology":
        """
        Create a mutated copy of this topology.

        Mutations:
        - 'add_agent': Add a new random agent
        - 'remove_agent': Remove a random non-critical agent
        - 'add_edge': Add a random valid edge
        - 'remove_edge': Remove a random edge
        - 'rewire': Remove an edge and add a new one
        - 'change_role': Change an agent's role
        """
        new_topo = self.clone()

        if mutation_type is None:
            options = ["add_agent", "remove_agent", "add_edge", "remove_edge", "rewire"]
            if len(new_topo.agents) >= new_topo.config.max_agents:
                options.remove("add_agent")
            if len(new_topo.agents) <= new_topo.config.min_agents:
                options.remove("remove_agent")
            if not new_topo.edges:
                options = [o for o in options if o not in ["remove_edge", "rewire"]]
            mutation_type = random.choice(options)

        if mutation_type == "add_agent":
            role = random.choice(agent_factory.AVAILABLE_ROLES)
            name = f"agent_{len(new_topo.agents)}"
            agent = agent_factory.create(name, role)
            new_topo.add_agent(agent)
            # Connect to existing graph
            if new_topo.agents:
                existing = list(new_topo.agents.keys())
                if random.random() < 0.5 and existing:
                    source = random.choice(existing)
                    new_topo.add_edge(source, name)
                if random.random() < 0.5 and existing:
                    target = random.choice(existing)
                    new_topo.add_edge(name, target)

        elif mutation_type == "remove_agent":
            removable = [n for n in new_topo.agents 
                        if n not in new_topo.entry_points and n not in new_topo.exit_points]
            if removable:
                to_remove = random.choice(removable)
                new_topo.remove_agent(to_remove)

        elif mutation_type == "add_edge":
            candidates = []
            for s in new_topo.agents:
                for t in new_topo.agents:
                    if s != t and (s, t) not in new_topo.edges:
                        candidates.append((s, t))
            if candidates:
                s, t = random.choice(candidates)
                new_topo.add_edge(s, t)

        elif mutation_type == "remove_edge":
            if new_topo.edges:
                to_remove = random.choice(new_topo.edges)
                new_topo.remove_edge(*to_remove)

        elif mutation_type == "rewire":
            if new_topo.edges:
                old_edge = random.choice(new_topo.edges)
                new_topo.remove_edge(*old_edge)
                candidates = []
                for s in new_topo.agents:
                    for t in new_topo.agents:
                        if s != t and (s, t) not in new_topo.edges:
                            candidates.append((s, t))
                if candidates:
                    s, t = random.choice(candidates)
                    new_topo.add_edge(s, t)

        return new_topo

    def ensure_data_flow_after_mutate(self) -> "WorkflowTopology":
        self.ensure_data_flow()
        return self

    def clone(self) -> "WorkflowTopology":
        """Deep copy of topology."""
        new_topo = WorkflowTopology(self.config)
        for name, agent in self.agents.items():
            new_topo.agents[name] = agent.clone()
        new_topo.edges = list(self.edges)
        new_topo.entry_points = list(self.entry_points)
        new_topo.exit_points = list(self.exit_points)
        new_topo._agent_counter = self._agent_counter
        return new_topo

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agents": {
                name: {
                    "role": agent.config.role,
                    "system_prompt": agent.config.system_prompt,
                }
                for name, agent in self.agents.items()
            },
            "edges": self.edges,
            "entry_points": self.entry_points,
            "exit_points": self.exit_points,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], agent_factory) -> "WorkflowTopology":
        topo = cls()
        for name, agent_data in data["agents"].items():
            agent = agent_factory.create(
                name, 
                agent_data["role"], 
                system_prompt=agent_data.get("system_prompt", "")
            )
            topo.add_agent(agent)
        topo.edges = [tuple(e) for e in data["edges"]]
        topo.entry_points = data.get("entry_points", [])
        topo.exit_points = data.get("exit_points", [])
        return topo

    def describe(self) -> str:
        lines = ["WorkflowTopology:"]
        lines.append(f"  Agents: {list(self.agents.keys())}")
        lines.append(f"  Edges: {self.edges}")
        lines.append(f"  Entry: {self.entry_points}")
        lines.append(f"  Exit: {self.exit_points}")
        return "\n".join(lines)
