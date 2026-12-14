"""Nameless nodes, an implementation detail of Stage 1 that the paper leaves out: a scored path text never ends at
one.

A nameless node (unnamed in nodes.csv, a CWQ CVT node) has the empty text, so the text of a path that ends at one
says only half of what the node joins: "character Claire Littleton" for Claire Littleton <- character - (nameless),
with nothing of the actor that the same nameless node holds. So a path that would end at a nameless node outside V_Q
is not scored: it is carried on through that node, by each of its edges to a node off the path, and those paths are
scored instead ("character Claire Littleton. actor Emilie de Ravin"), again while the end is nameless and the path
is shorter than L (cgrag.beam_search). A path of L edges that ends at a nameless node, or one whose nameless end has
no edge to a node off the path, is dropped: it ends at no answer (the answers are named). Each edge of a path still
counts as one of its edges, for L and for its length.
"""


def passing(g, terminals):
    """bool per node: nameless and outside V_Q, the nodes a scored text goes through."""
    out = g.unnamed.copy()
    out[[int(t) for t in terminals]] = False
    return out
