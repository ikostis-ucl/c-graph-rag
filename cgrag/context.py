"""Context serialization (Sec. 3.1): the selection of cgrag.beam_model written as the context c, one breadth-first
tree per query entity node of V_Q (tree_context), each selected step one line (step_line)."""
from collections import deque

from .graph import node_name, readable


def step_line(graph, nodes, edges, name):
    """The line of a step of cgrag.beam_model written from nodes[0] (without its indentation): the relations of
    each edge, "<- " before those of an edge taken against its direction, joined by " & " across the nameless nodes
    passed through, then ": " and the name of the node reached, name(nodes[-1])."""
    parts = []
    for u, e in zip(nodes, edges):
        label = "; ".join(dict.fromkeys(readable(r) for r in graph.relations[e]))
        parts.append(label if int(graph.head[e]) == int(u) else f"<- {label}")
    return " & ".join(parts) + ": " + name(nodes[-1])


def tree_context(graph, terminals, steps, order):
    """The selection of cgrag.beam_model written as one breadth-first tree per query entity node, from the selected
    steps.

    steps: (nodes, edges) of each selected step, from one end to the other; order: a number per step, higher first
    (the highest pi_p of a kept path that ends with the step). Each query entity node i has a root line, its text s_i.
    The steps are walked breadth first from V_Q together, in the order of V_Q: a step that reaches a node not yet
    reached hangs under the node it leaves, and the steps of the node reached hang under it, one level more indented;
    any other step is written under its end that is reached first, without the steps beyond. Each step is one line
    (step_line) and is written once; a node reached by more than one step is named on each of their lines. Sibling
    lines are in decreasing order, then in the order given. Every step must be reachable from V_Q through the steps.
    Nameless nodes of V_Q are written #k, numbered in order of first appearance.
    """
    alias = {}

    def name(v):
        text = graph.node_text[v]
        return node_name(text) if text else alias.setdefault(v, f"#{len(alias) + 1}")

    roots = list(dict.fromkeys(int(t) for t in terminals))
    first = lambda k: (-order[k], k)   # noqa: E731
    at = {}
    for k, (nodes, _) in enumerate(steps):
        at.setdefault(int(nodes[0]), []).append(k)
        at.setdefault(int(nodes[-1]), []).append(k)
    depth, seen, tree = {r: 0 for r in roots}, [], {}   # tree: step -> the node it hangs under
    todo = deque(roots)
    while todo:
        v = todo.popleft()
        seen.append(v)
        for k in sorted(at.get(v, []), key=first):
            a, b = int(steps[k][0][0]), int(steps[k][0][-1])
            w = b if a == v else a
            if w not in depth:
                depth[w] = depth[v] + 1
                tree[k] = v
                todo.append(w)
    pos = {v: i for i, v in enumerate(seen)}
    under = {}
    for k, (nodes, _) in enumerate(steps):
        a, b = int(nodes[0]), int(nodes[-1])
        u = tree[k] if k in tree else (a if (depth[a], pos[a]) <= (depth[b], pos[b]) else b)
        under.setdefault(u, []).append(k)
    lines = []

    def write(v, d):
        for k in sorted(under.get(v, []), key=first):
            nodes, edges = steps[k]
            if int(nodes[0]) != v:
                nodes, edges = nodes[::-1], edges[::-1]
            lines.append("  " * d + step_line(graph, nodes, edges, name))
            if tree.get(k) == v:
                write(int(nodes[-1]), d + 1)

    for r in roots:
        lines.append(name(r))
        write(r, 1)
    return "\n".join(lines)
