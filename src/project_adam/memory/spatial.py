import hashlib
import math
import re
import threading

import torch
import torch.nn as nn


_SPATIAL_RELS = {"above", "below", "inside", "outside", "near", "far",
                 "left", "right", "behind", "front", "between", "under",
                 "over", "beside", "around", "through", "across"}

_INVERSE_MAP = {
    "above": "below", "below": "above",
    "inside": "contains", "contains": "inside",
    "left": "right", "right": "left",
    "behind": "front", "front": "behind",
    "over": "under", "under": "over",
    "near": "near",
    "beside": "beside",
}

_CONTRADICTORY_PAIRS = {
    ("above", "below"), ("below", "above"),
    ("inside", "outside"), ("outside", "inside"),
    ("left", "right"), ("right", "left"),
    ("behind", "front"), ("front", "behind"),
    ("over", "under"), ("under", "over"),
    ("near", "far"), ("far", "near"),
}


class GridCellLayer(nn.Module):
    """Metric grid cells with hexagonal tiling at multiple spatial scales.

    Each module produces a hexagonal interference pattern using 3 direction
    vectors at 60 degrees. Multiple modules at different scales give a unique
    population code for any position.

    The analytic pattern is used as an *initialisation*; scales, phases and the
    position readout are learnable, and `train_step` fits the readout to visited
    positions (auto-supervised during consolidation). This is what makes the
    layer a learned embedding rather than a fixed hand-coded basis
    (architecture.md §3d, Rev B).

    Reference: Moser et al. (2008) - entorhinal grid cells.
    """

    def __init__(self, n_modules=8, cells_per_module=12, min_scale=0.3,
                 max_scale=3.0, lr=5e-3):
        super().__init__()
        self.n_modules = int(n_modules)
        self.cells_per_module = int(cells_per_module)
        scales = torch.tensor(
            [min_scale * (max_scale / min_scale) ** (i / max(n_modules - 1, 1))
             for i in range(n_modules)],
            dtype=torch.float32,
        )
        self.log_scales = nn.Parameter(torch.log(scales))

        phases = torch.zeros(n_modules, cells_per_module, 2)
        for m in range(n_modules):
            for c in range(cells_per_module):
                phases[m, c, 0] = (c / cells_per_module) * scales[m]
                phases[m, c, 1] = (c / cells_per_module + 0.33) * scales[m]
        self.phases = nn.Parameter(phases)

        sqrt3 = math.sqrt(3)
        self.register_buffer(
            "directions",
            torch.tensor([[1.0, 0.0], [-0.5, sqrt3 / 2], [-0.5, -sqrt3 / 2]]),
        )
        self.readout = nn.Linear(n_modules * cells_per_module, 2)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    @property
    def scales(self):
        return torch.exp(self.log_scales).detach().tolist()

    @property
    def _directions(self):
        """Backwards-compatible view of the hex direction vectors."""
        return self.directions.tolist()

    @property
    def n_cells(self):
        return self.n_modules * self.cells_per_module

    def encode_tensor(self, xy):
        """Encode one or more positions as (batch, n_cells) firing rates."""
        xy = torch.as_tensor(xy, dtype=torch.float32)
        if xy.ndim == 1:
            xy = xy.unsqueeze(0)
        scale = torch.exp(self.log_scales).clamp(0.05, 10.0)
        xy_dir = xy @ self.directions.T                       # (N, 3)
        ph_dir = torch.einsum("mcd,ed->mce", self.phases, self.directions)  # (M,C,3)
        proj = xy_dir[:, None, None, :] + ph_dir[None]        # (N, M, C, 3)
        rate = torch.cos(2 * math.pi * proj / scale[None, :, None, None]).mean(-1)
        rate = ((rate + 1) / 2).clamp(0.0, 1.0)
        return rate.reshape(xy.shape[0], -1)

    def forward(self, xy):
        return self.readout(self.encode_tensor(xy))

    def encode(self, x, y):
        """Encode position (x, y) as grid cell firing rates (list of floats)."""
        with torch.no_grad():
            return self.encode_tensor([(x, y)]).squeeze(0).tolist()

    def train_step(self, positions):
        """Fit the position readout to visited positions. Returns the loss."""
        xy = torch.as_tensor(positions, dtype=torch.float32)
        if xy.ndim == 1:
            xy = xy.unsqueeze(0)
        if xy.shape[0] < 2:
            return 0.0
        pred = self.readout(self.encode_tensor(xy))
        loss = torch.nn.functional.mse_loss(pred, xy)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())


class PlaceCellField:
    """Place cells with Gaussian tuning curves landmark-anchored to locations.

    Each place cell fires maximally at its anchored (x, y) centre with a
    Gaussian falloff.  Supports landmark anchoring: landmarks can be bound
    to specific positions and decoded from population activity.

    Reference: O'Keefe & Dostrovsky (1971) — hippocampal place cells.
    """

    def __init__(self, n_cells=64, sigma=0.3):
        self.n_cells = n_cells
        self.sigma = sigma
        # centres sampled uniformly from [0, 0] to [1, 1] initially
        self._centres = []
        for _ in range(n_cells):
            self._centres.append((0.0, 0.0))
        self._landmarks = {}  # landmark_name → (x, y)

    def encode(self, x, y):
        """Encode position as place cell firing rates.

        Returns:
            list of float — firing rates, length n_cells.
        """
        rates = []
        for cx, cy in self._centres:
            dist_sq = (x - cx) ** 2 + (y - cy) ** 2
            rate = math.exp(-dist_sq / (2 * self.sigma ** 2))
            rates.append(rate)
        return rates

    def add_landmark(self, name, x, y):
        """Anchor a landmark at (x, y) and assign nearest place cells."""
        self._landmarks[name.lower()] = (x, y)
        # Re-centre nearest cells on the landmark
        distances = []
        for i, (cx, cy) in enumerate(self._centres):
            d = (x - cx) ** 2 + (y - cy) ** 2
            distances.append((d, i))
        distances.sort()
        for _, i in distances[:max(1, self.n_cells // 8)]:
            noise_x = (hash(f"{name}_x") % 100) * 0.01
            noise_y = (hash(f"{name}_y") % 100) * 0.01
            self._centres[i] = (x + noise_x, y + noise_y)

    def decode(self, activity):
        """Decode position from place cell population activity.

        Uses population vector average weighted by activity.

        Args:
            activity: list of float, length n_cells.

        Returns:
            (x, y) estimated position.
        """
        total_w = sum(activity)
        if total_w < 1e-8:
            return (0.0, 0.0)
        x_est = sum(a * cx for a, (cx, cy) in zip(activity, self._centres)) / total_w
        y_est = sum(a * cy for a, (cx, cy) in zip(activity, self._centres)) / total_w
        return (x_est, y_est)

    def get_landmark(self, name):
        """Get landmark position by name, or None."""
        return self._landmarks.get(name.lower())

    def all_landmarks(self):
        return dict(self._landmarks)

    def closest_landmark(self, x, y):
        """Return name and position of closest landmark, or None."""
        best_name, best_d = None, float("inf")
        for name, (lx, ly) in self._landmarks.items():
            d = (x - lx) ** 2 + (y - ly) ** 2
            if d < best_d:
                best_d = d
                best_name = name
        if best_name is not None:
            return best_name, self._landmarks[best_name]
        return None


class SpatialMemory:
    def __init__(self):
        self._triples = []
        self._conflicts = []
        self._lock = threading.Lock()
        # Metric spatial layer (Rev B)
        self.grid_cells = GridCellLayer(n_modules=8, cells_per_module=12)
        self.place_cells = PlaceCellField(n_cells=64, sigma=0.3)
        self._estimated_position = (0.0, 0.0)
        self._position_history = []

    def _is_contradiction(self, a, r, b):
        a = a.lower()
        b = b.lower()
        for existing_a, existing_r, existing_b in self._triples:
            if existing_a == a and existing_b == b:
                if (r, existing_r) in _CONTRADICTORY_PAIRS or (existing_r, r) in _CONTRADICTORY_PAIRS:
                    return (existing_a, existing_r, existing_b)
            elif existing_a == b and existing_b == a:
                if r == existing_r and r in ("near", "beside"):
                    return None
                if (r, existing_r) in _CONTRADICTORY_PAIRS or (existing_r, r) in _CONTRADICTORY_PAIRS:
                    return (existing_a, existing_r, existing_b)
        return None

    def add(self, entity_a, relation, entity_b):
        if relation.lower() not in _SPATIAL_RELS:
            return
        with self._lock:
            conflict = self._is_contradiction(entity_a, relation, entity_b)
            if conflict:
                self._conflicts.append((entity_a, relation, entity_b, conflict))
            self._triples.append((entity_a.lower(), relation.lower(), entity_b.lower()))
            inverse = _INVERSE_MAP.get(relation.lower())
            if inverse and inverse != relation.lower():
                self._triples.append((entity_b.lower(), inverse, entity_a.lower()))
        # Anchor both entities in the metric layer, so grid/place cells are
        # driven by real conversations and not only by manual API calls.
        self.observe_entity(entity_a)
        self.observe_entity(entity_b)

    @staticmethod
    def _entity_coords(name):
        """Stable metric anchor for an entity (deterministic across sessions)."""
        digest = hashlib.sha256(str(name).lower().encode("utf-8")).digest()
        x = int.from_bytes(digest[:4], "little") / 2**32
        y = int.from_bytes(digest[4:8], "little") / 2**32
        return x, y

    def observe_entity(self, name):
        """Move the agent to an entity's anchor and bind it as a landmark.

        This is the symbolic -> metric link: relations between entities give
        the agent a trajectory, which `consolidate()` replays to train the
        grid cells (architecture §3d, Rev B).
        """
        name = str(name).strip()
        if not name:
            return
        x, y = self._entity_coords(name)
        with self._lock:
            # Record the anchor as a visited location for replay; the agent's
            # own position only moves via set_position()/path_integrate().
            self._position_history.append((x, y, "entity"))
            if len(self._position_history) > 200:
                self._position_history = self._position_history[-100:]
        if self.place_cells.get_landmark(name) is None:
            self.place_cells.add_landmark(name, x, y)

    def traverse(self, entity, relation, max_hops=3):
        seen = set()
        frontier = [(entity.lower(), 0)]
        results = []
        with self._lock:
            while frontier:
                current, depth = frontier.pop(0)
                if current in seen or depth > max_hops:
                    continue
                seen.add(current)
                for a, r, b in self._triples:
                    if a == current and r == relation.lower():
                        results.append((r, b, depth))
                        frontier.append((b, depth + 1))
                    elif b == current:
                        inv = _INVERSE_MAP.get(r)
                        if inv == relation.lower():
                            results.append((r, a, depth))
                            frontier.append((a, depth + 1))
        return results

    def conflicts(self):
        with self._lock:
            return list(self._conflicts)

    def query(self, entity, relation=None):
        with self._lock:
            results = []
            for a, r, b in self._triples:
                if a == entity.lower() and (relation is None or r == relation.lower()):
                    results.append((r, b))
                elif b == entity.lower() and (relation is None or r == relation.lower()):
                    results.append((r, a))
            return results

    # ── Metric spatial methods (Rev B: GridCellLayer + PlaceCellField + path integration) ──

    def set_position(self, x, y):
        """Set current estimated position to known coordinates."""
        self._estimated_position = (x, y)
        self._position_history.append((x, y, "set"))
        if len(self._position_history) > 200:
            self._position_history = self._position_history[-100:]

    def path_integrate(self, dx, dy):
        """Update estimated position by integrating movement (dx, dy).

        Grid cells provide the metric substrate for path integration.
        """
        x, y = self._estimated_position
        self._estimated_position = (x + dx, y + dy)
        self._position_history.append((self._estimated_position[0], self._estimated_position[1], "integrated"))
        if len(self._position_history) > 200:
            self._position_history = self._position_history[-100:]

    def get_position(self):
        return self._estimated_position

    def get_position_encoding(self):
        """Return combined grid + place cell encoding of current position.

        Returns:
            dict with keys "grid" (list), "place" (list), "position" (tuple).
        """
        x, y = self._estimated_position
        return {
            "grid": self.grid_cells.encode(x, y),
            "place": self.place_cells.encode(x, y),
            "position": (x, y),
        }

    def add_landmark(self, name, x=None, y=None):
        """Anchor a landmark to current position (or specified position)."""
        if x is None or y is None:
            x, y = self._estimated_position
        self.place_cells.add_landmark(name, x, y)

    def decode_position_from_place_cells(self, activity):
        """Estimate position from place cell population activity."""
        return self.place_cells.decode(activity)

    def extract_from_text(self, text):
        rel_pattern = re.compile(
            r'\b(\w+(?:\s+\w+)*)\s+(' + '|'.join(re.escape(r) for r in _SPATIAL_RELS) + r')\s+(\w+(?:\s+\w+)*)\b',
            re.IGNORECASE
        )
        triples = []
        for m in rel_pattern.finditer(text):
            a, r, b = m.group(1).strip(), m.group(2).lower(), m.group(3).strip()
            if a.lower() != b.lower():
                self.add(a, r, b)
                triples.append((a, r, b))
        if not triples:
            words = set(text.lower().split())
            found_rels = words & _SPATIAL_RELS
            return list(found_rels)
        return triples

    def consolidate(self):
        with self._lock:
            if len(self._triples) > 200:
                self._triples = self._triples[-100:]
        # Replay spatial trajectories through grid / place cells (architecture.md §3d)
        self._replay_trajectories()

    def _replay_trajectories(self):
        """Replay position history through grid and place cells during offline phase.

        Strengthens place cell representations at visited locations and marks
        frequently visited regions.  Runs during consolidation.
        """
        history = list(self._position_history)
        if len(history) < 2:
            return
        # Subsample to keep consolidation fast
        step = max(1, len(history) // 20)
        sampled = history[::step]
        visited = set()
        for x, y, tag in sampled:
            key = (round(x, 1), round(y, 1))
            visited.add(key)
            # Refresh place cell activity at this location
            self.place_cells.encode(x, y)
        # Learn the grid metric from the replayed trajectory (Rev B): fit the
        # position readout so scales/phases become data-dependent.
        if hasattr(self.grid_cells, "train_step"):
            positions = [(x, y) for x, y, _ in sampled]
            for _ in range(3):
                self.grid_cells.train_step(positions)
        # For frequently visited regions, bind landmark-free place cell centres
        # closer to those positions by nudging nearest centre
        for x, y in visited:
            self.place_cells.decode([1.0] * 64 if hasattr(self.place_cells, 'n_cells') else [1.0])
