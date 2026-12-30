"""
Jimbo's network, and how a factory becomes its input.

    entities --preprocess_features_for_gnn--> node features [N, FEATURE_DIM] (+ write_task_block: stage and goal)
    entities --create_*_hypergraph-->          incidence matrices [N, hyperedges] (grid + functional, stacked)
    FactorioHGNN: 2 hypergraph convolutions -> attention pooling -> LSTM cell -> four Q-heads, one after another:
        action (9, 10 with connect) -> item (53, conditioned on the action) -> cell (289, per cell: see FactorioHGNN.get_map_q)
        -> rotation (4, conditioned on the chosen cell)
"""
import math
from typing import List, Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mappings import (MACHINE_NAME_MAP, STATUS_MAP, MINING_TARGET_MAP, RECIPE_MAP, ITEM_MAP, CONNECT, GRID_CELLS,
                      GRID, VIEW_RADIUS)

# Size of each one-hot block (index 0 of each means "none / not reported", see mappings.py)
N_MACHINE_TYPES = max(MACHINE_NAME_MAP.values()) + 1
N_STATUS_TYPES = max(STATUS_MAP.values()) + 1
N_MINING_TARGETS = max(MINING_TARGET_MAP.values()) + 1
N_RECIPES = max(RECIPE_MAP.values()) + 1
N_ITEM_TYPES = max(ITEM_MAP.values()) + 1
N_ACTIONS = CONNECT  # all of them but connect, it's the last one. A network with that one has one output more (can_connect)
N_ROTATIONS = 4 + 1  # 0 = no rotation reported, 1..4 = the four directions

# Per node: 8 continuous values, then the one-hot blocks in this order (175), then the task block (58, 233 in
# total). The player node uses the item block for its inventory; buildings leave it empty.
# continuous: x, y, energy, is_crafting, log products_finished, log fuel, log input, log output
# (player node: x, y, -, log10(1 + hand crafts queued), the rest 0)
# task block (stages.py, the SAME on every node, see write_task_block): stage one-hot (4 stages, "all done" shares the
# last slot: then the progress is 1 and there's no next item. So stage 4 didn't change the input's size, and weights from
# before it still load),
# progress of the stage (0..1), the next missing item one-hot (slot 0 = none)
N_CONTINUOUS_FEATURES = 8
N_STAGE_SLOTS = 4  # stages.N_STAGES (asserted in environment.py, which knows both)
ENTITY_FEATURE_DIM = (
        N_CONTINUOUS_FEATURES +
        N_MACHINE_TYPES +
        N_STATUS_TYPES +
        N_MINING_TARGETS +
        N_RECIPES +
        N_ITEM_TYPES +
        N_ROTATIONS
)
TASK_DIM = N_STAGE_SLOTS + 1 + N_ITEM_TYPES
FEATURE_DIM = ENTITY_FEATURE_DIM + TASK_DIM

# How many tiles the cell head sees when it scores a cell: that cell and (view - 1) / 2 tiles in every direction
# (Config.CELL_VIEW, FactorioHGNN.set_cell_view). Bigger ones would leave gaps with only two convolutions
CELL_VIEWS = (5, 7, 9)
OLD_CELL_VIEW = 5  # weights that don't say which one they were trained with are from before Dec 25 2026

# Which relations the network gets to see (Config.RELATIONS, pick_relations). Weights remember the place in this list, so a new
# one goes at the end
RELATIONS = ("both", "squares", "connections", "none")


def create_grid_hypergraph(entities: List[Any], grid_size: int = 4) -> torch.Tensor:
    """
    Spatial hypergraph: one hyperedge per grid_size x grid_size square, containing every node in it.
    Returns H: (num_nodes, num_hyperedges). Entities may be dicts or objects with .x/.y.
    """
    grid: Dict[tuple, list] = {}

    for i, e in enumerate(entities):
        x = e.x if hasattr(e, 'x') else e.get('x', 0)
        y = e.y if hasattr(e, 'y') else e.get('y', 0)

        cell_x = math.floor(x) // grid_size  # floor, like everywhere else (int() rounds -10.5 to -10)
        cell_y = math.floor(y) // grid_size
        cell_id = (cell_x, cell_y)

        if cell_id not in grid:
            grid[cell_id] = []
        grid[cell_id].append(i)

    num_nodes = len(entities)
    num_hyperedges = len(grid)

    if num_nodes == 0 or num_hyperedges == 0:
        return torch.zeros((num_nodes, max(1, num_hyperedges)))

    cell_to_edge_id = {cell_id: i for i, cell_id in enumerate(grid.keys())}
    H = torch.zeros((num_nodes, num_hyperedges))
    out = H.numpy()  # H's own memory, just quicker to write to (see preprocess_features_for_gnn)

    for cell_id, node_indices in grid.items():
        edge_id = cell_to_edge_id[cell_id]
        for i in node_indices:
            out[i, edge_id] = 1.0

    return H

def create_functional_hypergraph(raw_entities: List[Dict[str, Any]],
                                 edges: List[Dict[str, Any]],
                                 total_nodes: int) -> torch.Tensor:
    """
    Functional hypergraph: one hyperedge per connection Edging.py found (belt/inserter/pipe/power...), containing
    its two ends. Ends are matched to nodes by world position (raw_entities are nodes 0..len-1).
    Returns H: (total_nodes, max(1, number of edges)).
    """
    num_edges = len(edges)
    H = torch.zeros((total_nodes, max(1, num_edges)))

    if num_edges == 0:
        return H

    coord_to_idx = {}
    for i, ent in enumerate(raw_entities):
        x = ent.get('x') if isinstance(ent, dict) else getattr(ent, 'x', 0)
        y = ent.get('y') if isinstance(ent, dict) else getattr(ent, 'y', 0)
        coord_to_idx[(round(float(x), 1), round(float(y), 1))] = i

    for i, edge in enumerate(edges):
        src_key = (round(float(edge['from_x']), 1), round(float(edge['from_y']), 1))
        dst_key = (round(float(edge['to_x']), 1), round(float(edge['to_y']), 1))

        u = coord_to_idx.get(src_key)
        v = coord_to_idx.get(dst_key)

        if u is not None and v is not None:
            H[u, i] = 1.0
            H[v, i] = 1.0

    return H


def preprocess_features_for_gnn(feature_list: List[Dict[str, Any]],
                                player_info: Optional[Dict[str, Any]] = None) -> torch.Tensor:
    """
    Feature dicts (features.transform_entities) -> node feature tensor [N (+1 player node), FEATURE_DIM].
    Counts are log10(1 + n), so "3 vs 0 coal" matters as much as "300 vs 30". A value the game didn't report
    goes into slot 0 of its block ("none"), never into a real category.
    """
    num_entities = len(feature_list)
    total_nodes = num_entities + (1 if player_info else 0)
    output_tensor = torch.zeros((total_nodes, FEATURE_DIM))
    # The tensor's own memory as a numpy array: what's written to `out` is in the tensor. Setting a single number costs torch
    # ~25x what it costs numpy, and that's 13 numbers per node, on every step of every actor
    out = output_tensor.numpy()

    for i, features in enumerate(feature_list):
        # Continuous
        out[i, 0] = features.get('x') or 0.0
        out[i, 1] = features.get('y') or 0.0
        out[i, 2] = float(features.get('energy') or 0.0)
        out[i, 3] = float(features.get('is_crafting') or 0.0)
        out[i, 4] = math.log10(1.0 + float(features.get('products_finished') or 0.0))
        # Machine contents: without these the agent cannot tell an empty furnace from a full one
        out[i, 5] = math.log10(1.0 + float(features.get('fuel_count') or 0.0))
        out[i, 6] = math.log10(1.0 + float(features.get('input_count') or 0.0))
        out[i, 7] = math.log10(1.0 + float(features.get('output_count') or 0.0))

        # One-hot blocks. "Not reported" (None) is slot 0. It used to be the LAST slot of each block, which is a
        # real category there (status 16 = not_plugged_in, mining 5 = crude-oil, recipe 51 = chemical-science-pack),
        # so e.g. every machine without a recipe looked like it was making chemical science >_<
        current_idx = N_CONTINUOUS_FEATURES

        out[i, current_idx + (features.get('machine') or 0)] = 1.0
        current_idx += N_MACHINE_TYPES

        out[i, current_idx + (features.get('status') or 0)] = 1.0
        current_idx += N_STATUS_TYPES

        out[i, current_idx + (features.get('mining_target') or 0)] = 1.0
        current_idx += N_MINING_TARGETS

        out[i, current_idx + (features.get('recipe') or 0)] = 1.0
        current_idx += N_RECIPES

        current_idx += N_ITEM_TYPES  # the item block is the player's inventory, empty for buildings

        rotation_val = features.get('rotation')
        rot_idx = (rotation_val + 1) if rotation_val is not None else 0
        out[i, current_idx + rot_idx] = 1.0

    # The player is the last node: position, hand crafting queue, inventory (log counts in the item block)
    if player_info:
        p_idx = num_entities
        out[p_idx, 0] = player_info.get('x', 0.0)
        out[p_idx, 1] = player_info.get('y', 0.0)
        # The machines' is_crafting slot: is the player crafting, and how much (log so a queue of 5 drills
        # with their gears doesn't dwarf the rest)
        out[p_idx, 3] = math.log10(1.0 + float(player_info.get('crafting', 0) or 0))

        item_start_idx = (N_CONTINUOUS_FEATURES +
                          N_MACHINE_TYPES +
                          N_STATUS_TYPES +
                          N_MINING_TARGETS +
                          N_RECIPES)

        inventory = player_info.get('inventory', {})
        for item_id, count in inventory.items():
            if 0 < item_id < N_ITEM_TYPES:
                out[p_idx, item_start_idx + item_id] = math.log10(1.0 + float(count))

    return output_tensor


def write_task_block(node_features: torch.Tensor, stage: int, progress: float, goal_item_id: int) -> None:
    """
    Writes where he is in the stages (stages.py) into the task block of EVERY node, in place: the stage, how far
    along it he is, and the next missing item. Every node and not only the player's: it's a fact about the
    episode, not about a place, and the player's row gets averaged with whatever stands around him in the first
    hypergraph conv. Not calling this leaves the block at zero (Config.STAGE_FEATURES = False, the ablation).
    """
    if node_features.shape[0] == 0:
        return
    start = ENTITY_FEATURE_DIM
    node_features[:, start:] = 0.0
    node_features[:, start + min(max(int(stage), 0), N_STAGE_SLOTS - 1)] = 1.0
    node_features[:, start + N_STAGE_SLOTS] = float(progress)
    goal = int(goal_item_id) if 0 < int(goal_item_id) < N_ITEM_TYPES else 0
    node_features[:, start + N_STAGE_SLOTS + 1 + goal] = 1.0


def pick_relations(H_squares, H_connections, relations="both"):
    """
    The incidence matrix the network gets, out of the two kinds of relations: the squares (create_grid_hypergraph: who is near
    whom) and the connections (create_functional_hypergraph: who is connected to whom). RQ1 of the thesis: which of them does he
    need? "none" is one hyperedge with nobody in it, then only the skip connection is left of every convolution, and each
    machine is described by itself alone. (The tile head sees the same tiles around a tile in every variant, but the machines
    on them as they come out of the convolutions, see cells_of_nodes.)
    """
    if relations == "both":
        return torch.cat([H_squares, H_connections], dim=1)
    if relations == "squares":
        return H_squares
    if relations == "connections":
        return H_connections.clone()  # the environment keeps the original for the next steps
    if relations == "none":
        return torch.zeros((H_squares.shape[0], 1))
    raise ValueError(f"RELATIONS has to be one of {RELATIONS}, not {relations!r}")


def hypergraph_adjacency(H):
    """
    Node-to-node mixing matrix of a hypergraph conv: A = D_v^-1 H D_e^-1 H^T, i.e. "average over my hyperedges of
    the average of their nodes" (degree-normalised, done elementwise instead of with dense diagonal matrices).
    H: (N, E) -> (N, N), or a padded batch (B, N, E) -> (B, N, N). None for a graph without nodes or hyperedges.
    It depends only on H, so compute it once and hand it to every conv layer (and to the target net): it used to
    be recomputed per layer per net, 4x per update, and it's the most expensive matmul in there (N*N*E per graph).
    """
    if H.dim() not in (2, 3):
        raise ValueError("Incidence matrix H must be 2D or 3D.")
    N, E = H.shape[-2], H.shape[-1]
    if E == 0 or N == 0:
        return None
    # d_e_inv: (..., E), d_v_inv: (..., N)
    d_e_inv = torch.pow(H.sum(dim=-2) + 1e-6, -1.0)
    d_v_inv = torch.pow(H.sum(dim=-1) + 1e-6, -1.0)

    # Elementwise broadcast: (..., N, 1) * (..., N, E) * (..., 1, E) -> (..., N, E)
    H_norm = d_v_inv.unsqueeze(-1) * H * d_e_inv.unsqueeze(-2)
    if H.dim() == 2:
        return H_norm @ H.transpose(0, 1)  # (N, N)
    return torch.bmm(H_norm, H.transpose(1, 2))  # (B, N, N)


def hypergraph_adjacency_sparse(g, node, edge, G, N, E, pairs=None):
    """
    hypergraph_adjacency of a padded batch (G, N, N), built from the incidence list (graph, node, hyperedge) of all
    graphs instead of from the dense (G, N, E) H: it only touches pairs of nodes that share a hyperedge, so it
    costs (sum of hyperedge sizes squared) instead of N*N*E per graph, and the dense H (G*N*E floats, ~300 MB
    for 6 sequences of a big factory) never exists. Same values as the dense version (same degrees, same
    products), only the order in which a pair's shared hyperedges are summed can differ (float rounding).
    g, node, edge: long tensors on the target device, one entry per non-zero of H (no duplicates).
    pairs: sum of hyperedge sizes squared, if the caller knows it (dqn_update.pack_batch). Then the CPU doesn't have to wait
    for the GPU in here.
    """
    dev = g.device
    if N == 0 or E == 0:
        return None
    A = torch.zeros(G, N, N, device=dev)
    if len(g) == 0:
        return A
    one = torch.ones_like(g)
    ge, gn = g * E + edge, g * N + node
    deg_e = torch.zeros(G * E, dtype=torch.long, device=dev).scatter_add_(0, ge, one)  # nodes per hyperedge
    deg_v = torch.zeros(G * N, dtype=torch.long, device=dev).scatter_add_(0, gn, one)  # hyperedges per node
    d_e_inv = torch.pow(deg_e.to(A.dtype) + 1e-6, -1.0)
    d_v_inv = torch.pow(deg_v.to(A.dtype) + 1e-6, -1.0)

    # Every incidence (i, e) is paired with every incidence (j, e) of the same hyperedge -> A[i, j] += 1/d_i * 1/d_e
    key, order = torch.sort(ge, stable=True)             # grouped by hyperedge
    ns = node[order]
    size = deg_e[key]                                    # size of the hyperedge each incidence is in
    start = (torch.cumsum(deg_e, 0) - deg_e)[key]        # where that hyperedge's group starts in `order`
    P = int(size.sum()) if pairs is None else int(pairs)
    first = torch.repeat_interleave(torch.arange(len(key), device=dev), size, output_size=P)
    k = torch.arange(P, device=dev) - (torch.cumsum(size, 0) - size)[first]
    gi, i, j = key[first] // E, ns[first], ns[start[first] + k]
    val = d_v_inv[gi * N + i] * d_e_inv[key[first]]
    return A.view(-1).index_add_(0, (gi * N + i) * N + j, val).view(G, N, N)


class HypergraphConv(nn.Module):
    """
    Hypergraph convolution: every node gets the average of its hyperedges, each hyperedge being the average of its
    nodes (see hypergraph_adjacency).

    out = (average over the node's hyperedges) @ weight + x @ self_weight

    The second term is a skip connection. Without it, nodes that share exactly the same hyperedges
    (e.g. two unconnected furnaces in one grid square) got identical embeddings, so nothing downstream
    could tell an empty furnace from a full one. It is part of every RQ1 variant on purpose.
    """

    def __init__(self, in_features, out_features):
        super(HypergraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)
        self.self_weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.self_weight)

    def forward(self, x, H, A=None):
        """A: hypergraph_adjacency(H) if you already have it (then H isn't looked at)."""
        if A is None and H is not None:
            A = hypergraph_adjacency(H)
        return self._aggregate(x, A) + x @ self.self_weight

    def _aggregate(self, x, A):
        if A is None:  # no nodes or no hyperedges
            return torch.zeros((*x.shape[:-1], self.out_features), device=x.device)
        x_w = x @ self.weight  # (N, out) or (B, N, out)
        return A @ x_w if A.dim() == 2 else torch.bmm(A, x_w)


class GlobalAttention(nn.Module):
    """Attention pooling: one vector per graph, a learned weighted sum over its nodes (padding masked out)."""
    def __init__(self, in_features):
        super(GlobalAttention, self).__init__()
        self.attn_gate = nn.Linear(in_features, in_features)
        self.attn_score = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        is_batched = x.dim() == 3
        if not is_batched:
            if x.shape[0] == 0:
                return torch.zeros(self.attn_gate.in_features, device=x.device)
            x = x.unsqueeze(0)

        z = torch.tanh(self.attn_gate(x))
        scores = self.attn_score(z)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            scores = scores.masked_fill(~mask_expanded, float('-inf'))

        weights = F.softmax(scores, dim=1)
        g = torch.sum(weights * x, dim=1)

        if not is_batched:
            return g.squeeze(0)
        return g


class FactorioHGNN(nn.Module):
    """
    Graph encoder + LSTM + autoregressive Q-heads. Each head after the first gets embeddings of the earlier
    choices (cond_dim each), so "which cell" can depend on "build an inserter" vs "build a drill".

    The cell head is PER CELL (since Dec 2026): every node's embedding is put on the view cell it stands on, the
    [h, action, item] vector is added to every cell, and two 3x3 convolutions score each cell from what is on it
    and around it (cell_view tiles). It used to be an MLP from the pooled vector h alone to 289 outputs, so "the cell
    next to that drill" had to be squeezed through one 256-d vector. Probed on run 20261214_234326_linux's weights:
    the furnace cell landed on the same 2 tiles wherever the drill stood (heatmaps 0.97-0.99 alike as the drill
    moved), and in a supervised test a per-cell head learned the placement after 32k examples where the old head
    was at 30% after 320k.
    RQ1: the convolutions mix space too, so the receptive field is kept small and the head is the SAME in every
    representation variant: only the hypergraph(s) the encoder gets differ.
    The rotation head comes last and sees the chosen cell's features, so the facing can depend on what's around it
    (select_action picks the cell first anyway, to mask rotations that don't fit there).
    """
    def __init__(self,
                 in_features: int = FEATURE_DIM,
                 hidden_dim: int = 256,
                 lstm_hidden_dim: int = 256,
                 n_actions: int = N_ACTIONS,
                 n_items: int = N_ITEM_TYPES,
                 cond_dim: int = 32,
                 cell_channels: int = 64,
                 cell_view: int = 9,
                 relations: str = "both",
                 supply: bool = False):
        super().__init__()
        if relations not in RELATIONS:
            raise ValueError(f"RELATIONS has to be one of {RELATIONS}, not {relations!r}")

        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.n_actions = n_actions
        self.n_items = n_items
        self.cell_channels = cell_channels

        self.hgc1 = HypergraphConv(in_features, hidden_dim)
        self.hgc2 = HypergraphConv(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

        self.attention_pool = GlobalAttention(hidden_dim)
        self.lstm = nn.LSTMCell(input_size=hidden_dim, hidden_size=lstm_hidden_dim)

        # Action & item conditioning embeddings
        self.act_embed = nn.Embedding(n_actions, cond_dim)
        self.item_embed = nn.Embedding(n_items, cond_dim)

        self.action_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim // 2), nn.ReLU(),
            nn.Linear(lstm_hidden_dim // 2, n_actions)
        )
        self.item_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + cond_dim, lstm_hidden_dim // 2), nn.ReLU(),
            nn.Linear(lstm_hidden_dim // 2, n_items)
        )
        # Per-cell head (get_map_q): nodes -> their cell, [h, action, item] -> every cell, + the cell's own
        # position (2 channels, so cells at the view's edge can be told apart), then 2 convs (cell_view tiles in view)
        self.node_to_cell = nn.Linear(hidden_dim, cell_channels)
        self.cond_to_cell = nn.Linear(lstm_hidden_dim + 2 * cond_dim, cell_channels)
        self.cell_conv = nn.Sequential(
            nn.Conv2d(cell_channels + 2, cell_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(cell_channels, cell_channels, 3, padding=1), nn.ReLU(),
        )
        self.cell_out = nn.Conv2d(cell_channels, 1, 1)
        self.register_buffer('cell_view', torch.tensor(int(cell_view)))  # goes along with the weights
        self.set_cell_view(cell_view)
        self.register_buffer('relations', torch.tensor(RELATIONS.index(relations)))  # so does this. In words: self.sees
        if supply:  # and this, but only if it's on: without it the files look like they always did
            self.register_buffer('supply', torch.tensor(1))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, GRID), torch.linspace(-1, 1, GRID), indexing='ij')
        self.register_buffer('cell_pos', torch.stack([xx, yy]), persistent=False)  # (2, GRID, GRID)
        self.rotation_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + 2 * cond_dim + cell_channels, lstm_hidden_dim // 2), nn.ReLU(),
            nn.Linear(lstm_hidden_dim // 2, 4)
        )

    def set_cell_view(self, tiles):
        """
        How many tiles the cell head sees around each cell (CELL_VIEWS). The second convolution looks at 3x3 places that
        lie 1, 2 or 3 tiles apart, and each of them already knows its own neighbours from the first one: 5x5, 7x7 or 9x9
        without gaps, with the same number of weights and (nearly) the same speed.
        """
        tiles = int(tiles)
        if tiles not in CELL_VIEWS:
            raise ValueError(f"CELL_VIEW has to be one of {CELL_VIEWS}, not {tiles}")
        apart = (tiles - 3) // 2
        self.cell_conv[2].dilation = self.cell_conv[2].padding = (apart, apart)
        self.cell_view.fill_(tiles)

    @property
    def can_connect(self):
        """Was it trained with the action connect (Config.CONNECT_ACTION)? Then it needs masks and an environment with it."""
        return self.n_actions > CONNECT

    @property
    def has_supply(self):
        """Was it trained with Config.SUPPLY? Otherwise it has never seen a chest or a drill that feeds one."""
        return 'supply' in self._buffers

    @property
    def sees(self):
        """Which relations these weights were trained with (RELATIONS). The graph has to be built with the same ones."""
        return RELATIONS[int(self.relations)]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """
        The view comes with the weights: they'd still fit with another one, but he'd play nonsense. So old files (without
        a note of it) keep playing as they were trained, whatever the settings say. The same goes for the relations, only
        that the environment builds the graph: whoever loads weights to play them tells it (tools/play.py), and
        train_dqn.check_relations notices if nobody did.
        """
        view = state_dict.setdefault(prefix + 'cell_view', torch.tensor(OLD_CELL_VIEW))
        self.set_cell_view(view)
        state_dict.setdefault(prefix + 'relations', torch.tensor(0))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def encode(self, x, H, hidden_state=None, mask=None):
        """
        One step: graph -> pooled vector -> LSTM, plus the graph's cell grid for the cell head.
        Returns (h, (h, c), grid); a missing hidden state starts at zero.
        """
        batch_size = x.shape[0] if x.dim() == 3 else 1
        device = x.device

        if hidden_state is None:
            hidden_state = (
                torch.zeros(batch_size, self.lstm_hidden_dim, device=device),
                torch.zeros(batch_size, self.lstm_hidden_dim, device=device)
            )

        if x.dim() == 2 and x.shape[0] == 0:
            g = torch.zeros(batch_size, self.hidden_dim, device=device)
            grid = torch.zeros(batch_size, self.cell_channels, GRID, GRID, device=device)
        else:
            g, grid = self.embed_graphs(x, H, mask=mask)

        h_n, c_n = self.lstm(g, hidden_state)
        return h_n, (h_n, c_n), grid

    def embed_graphs(self, x, H, mask=None, A=None, n_grid=None):
        """
        The non-recurrent part: node features + incidence matrix -> one pooled vector per graph, and the
        graph's nodes on the view grid (cells_of_nodes) for the cell head.
        x: (N, F) or (B, N, F), H: (N, E) or (B, N, E), mask: (B, N) for padded batches.
        A: hypergraph_adjacency(H), if the caller already has it (the learner computes it once for both nets).
        n_grid: only the first n_grid graphs get a cell grid (the learner's warm-up states don't need one).
        Returns (g (B, hidden), grid (B or n_grid, cell_channels, GRID, GRID)).
        The sequence learner embeds every graph of every sequence in ONE batched call with this,
        then runs only the LSTM over the sequences (dqn_update.unroll).
        """
        if A is None and H is not None:
            A = hypergraph_adjacency(H)  # once for both layers
        x_emb = self.relu(self.hgc1(x, H, A=A))
        x_emb = self.relu(self.hgc2(x_emb, H, A=A))
        g = self.attention_pool(x_emb, mask=mask)
        if g.dim() == 1:
            g = g.unsqueeze(0)
        if n_grid is not None:
            x, x_emb, mask = x[:n_grid], x_emb[:n_grid], None if mask is None else mask[:n_grid]
        return g, self.cells_of_nodes(x, x_emb, mask)

    def cells_of_nodes(self, x, x_emb, mask=None):
        """
        Every node's embedding (projected to cell_channels) on the view cell it stands on, summed per cell:
        (B, cell_channels, GRID, GRID). The cell comes from the node's own x/y features (features.normalize_coord:
        -1 .. 1 across the view, 2 / (GRID - 1) per tile). Nodes outside the view (ore patch centres far away)
        and padding are left out.
        """
        if x.dim() == 2:
            x, x_emb = x.unsqueeze(0), x_emb.unsqueeze(0)
            mask = None if mask is None else mask.unsqueeze(0)
        B, N, _ = x.shape
        gx = torch.round((x[..., 0].float() + 1.0) * VIEW_RADIUS).long()
        gy = torch.round((x[..., 1].float() + 1.0) * VIEW_RADIUS).long()
        inside = (gx >= 0) & (gx < GRID) & (gy >= 0) & (gy < GRID)
        if mask is not None:
            inside = inside & mask
        v = self.node_to_cell(x_emb) * inside.unsqueeze(-1).to(x_emb.dtype)
        idx = (torch.arange(B, device=x.device).unsqueeze(1) * GRID_CELLS
               + gy.clamp(0, GRID - 1) * GRID + gx.clamp(0, GRID - 1))
        grid = torch.zeros(B * GRID_CELLS, self.cell_channels, device=x.device, dtype=v.dtype)
        grid = grid.index_add(0, idx.reshape(-1), v.reshape(B * N, -1))
        return grid.view(B, GRID, GRID, -1).permute(0, 3, 1, 2)

    def get_action_q(self, h_n):
        return self.action_head(h_n)

    def get_item_q(self, h_n, act_idx):
        a_emb = self.act_embed(act_idx)
        return self.item_head(torch.cat([h_n, a_emb], dim=-1))

    def get_map_q(self, h_n, act_idx, item_idx, grid):
        """
        Q of every cell for this action + item: (q_map (B, 289), cell features (B, cell_channels, 289)).
        grid: embed_graphs' cell grid of the same states. The cell features go to get_rot_q.
        """
        cond = torch.cat([h_n, self.act_embed(act_idx), self.item_embed(item_idx)], dim=-1)
        z = grid + self.cond_to_cell(cond)[:, :, None, None]
        z = torch.cat([z, self.cell_pos.expand(z.shape[0], -1, -1, -1)], dim=1)
        feats = self.cell_conv(z)
        q_map = self.cell_out(feats).view(-1, GRID_CELLS)
        return q_map, feats.view(feats.shape[0], self.cell_channels, GRID_CELLS)

    def get_rot_q(self, h_n, act_idx, item_idx, cell_feats, cell_idx):
        """Q of the 4 rotations on the chosen cell (cell_idx (B,), cell_feats from get_map_q)."""
        at_cell = cell_feats[torch.arange(cell_feats.shape[0], device=cell_feats.device), :, cell_idx]
        cond = torch.cat([h_n, self.act_embed(act_idx), self.item_embed(item_idx), at_cell], dim=-1)
        return self.rotation_head(cond)

    def forward(self, x, H, hidden_state=None, mask=None, act_idx=None, item_idx=None):
        """All heads at once, greedy where act_idx / item_idx aren't given (no masking: see train_dqn.select_action)."""
        h_n, next_hidden, grid = self.encode(x, H, hidden_state, mask)
        q_act = self.get_action_q(h_n)

        if act_idx is None:
            act_idx = q_act.argmax(dim=-1)
        q_item = self.get_item_q(h_n, act_idx)

        if item_idx is None:
            item_idx = q_item.argmax(dim=-1)
        q_map, feats = self.get_map_q(h_n, act_idx, item_idx, grid)
        q_rot = self.get_rot_q(h_n, act_idx, item_idx, feats, q_map.argmax(dim=-1))
        return q_act, q_item, q_rot, q_map, next_hidden
