# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from capymoa.base import Clusterer, ClusteringResult
from capymoa.core import Instance
from capymoa.stream import Schema


def _safe_inv(matrix: np.ndarray) -> np.ndarray:
    """Invert a square matrix with a pure-NumPy Gauss-Jordan fallback."""
    try:
        return np.linalg.inv(matrix)
    except (np.linalg.LinAlgError, ValueError):
        n = len(matrix)
        aug = np.hstack([matrix.astype(np.float64).copy(), np.eye(n, dtype=np.float64)])
        for i in range(n):
            pivot_row = i + int(np.argmax(np.abs(aug[i:, i])))
            if abs(aug[pivot_row, i]) < 1e-15:
                raise ValueError("Singular matrix cannot be inverted.")
            if pivot_row != i:
                aug[[i, pivot_row]] = aug[[pivot_row, i]]
            aug[i] /= aug[i, i]
            for k in range(n):
                if k != i:
                    aug[k] -= aug[k, i] * aug[i]
        return aug[:, n:]


def _mahalanobis_distance(a: np.ndarray, b: np.ndarray, inv_cov: np.ndarray) -> float:
    """Compute the Mahalanobis distance between two 1D NumPy vectors."""
    diff = a - b
    return float(np.sqrt(np.maximum(0.0, diff @ inv_cov @ diff)))


def _per_group_mahalanobis_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute pooled-covariance Mahalanobis distance between two prototype matrices."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        return float("inf")
    if len(a_arr) == 0 or len(b_arr) == 0 or a_arr.shape[1] != b_arr.shape[1]:
        return float("inf")

    mean_diff = np.mean(a_arr, axis=0) - np.mean(b_arr, axis=0)
    cov_a = np.cov(a_arr, rowvar=False, ddof=0)
    cov_b = np.cov(b_arr, rowvar=False, ddof=0)
    if np.ndim(cov_a) == 0:
        cov_a = np.array([[float(cov_a)]], dtype=np.float64)
        cov_b = np.array([[float(cov_b)]], dtype=np.float64)
    total = float(len(a_arr) + len(b_arr))
    cov_total = cov_a * (len(a_arr) / total) + cov_b * (len(b_arr) / total)
    try:
        inv_cov = _safe_inv(cov_total)
    except ValueError:
        inv_cov = np.linalg.pinv(cov_total)
    return float(np.sqrt(np.maximum(0.0, mean_diff @ inv_cov @ mean_diff)))


class _Edge:
    """Undirected topological edge connecting two GNG units."""

    __slots__ = ("age", "p0", "p1")

    def __init__(self, p0: _Unit, p1: _Unit, age: int = 0) -> None:
        self.p0 = p0
        self.p1 = p1
        self.age = age


class _Unit:
    """Neuron/prototype unit in a Growing Neural Gas graph."""

    __slots__ = ("error", "id", "neighbors", "slot", "w")

    def __init__(self, unit_id: int, w: np.ndarray, slot: int = 0) -> None:
        self.id = unit_id
        self.w = np.array(w, dtype=np.float64)
        self.error = 0.0
        self.neighbors: list[_Edge] = []
        self.slot = slot

    def add_neighbor(self, other: _Unit) -> None:
        edge = _Edge(self, other)
        self.neighbors.append(edge)
        other.neighbors.append(edge)

    def search_edge(self, other: _Unit) -> _Edge | None:
        for edge in self.neighbors:
            if edge.p1 is other or edge.p0 is other:
                return edge
        return None

    def update_ages(self) -> None:
        for edge in self.neighbors:
            edge.age += 1

    def purge_edges(self, max_age: int) -> None:
        i = 0
        while i < len(self.neighbors):
            edge = self.neighbors[i]
            if edge.age >= max_age:
                self.neighbors.pop(i)
                other = edge.p1 if edge.p0 is self else edge.p0
                if edge in other.neighbors:
                    other.neighbors.remove(edge)
            else:
                i += 1

    def remove_neighbor(self, other: _Unit) -> None:
        self.neighbors = [
            e for e in self.neighbors if not (e.p0 is other or e.p1 is other)
        ]
        other.neighbors = [
            e for e in other.neighbors if not (e.p0 is self or e.p1 is self)
        ]

    def get_neighborhood(self) -> list[_Unit]:
        return [e.p0 if e.p0 is not self else e.p1 for e in self.neighbors]


class GNG(Clusterer):
    """Growing Neural Gas (Fritzke, 1995) incremental topology clusterer.

    Growing Neural Gas [#0]_ learns an undirected topological graph of prototype
    units that adapts incrementally to the data distribution, inserting new
    units in regions of highest accumulated error and pruning aged edges and
    isolated units.

    >>> from capymoa.cluster import GNG
    >>> from capymoa.cluster.evaluate import ClusteringEvaluator
    >>> from capymoa.datasets import ElectricityTiny
    >>>
    >>> stream = ElectricityTiny()
    >>> clusterer = GNG(schema=stream.get_schema(), lambda_=5, max_age=50)
    >>> evaluator = ClusteringEvaluator(update_interval=50)
    >>> for _ in range(100):
    ...     inst = stream.next_instance()
    ...     clusterer.train(inst)
    ...     evaluator.update(clusterer)
    >>> clusterer.n_clusters >= 2
    True

    .. [#0] Fritzke, B. (1995). A growing neural gas network learns topologies.
             Advances in Neural Information Processing Systems 7 (NIPS 1994),
             pp. 625-632.
    """

    def __init__(
        self,
        schema: Schema | None = None,
        eps_b: float = 0.2,
        eps_n: float = 0.006,
        max_age: int = 200,
        lambda_: int = 5,
        alpha: float = 0.5,
        d: float = 0.995,
        max_nodes: int | None = None,
        dist_metric: str = "euclidean",
        inv_cov: np.ndarray | None = None,
        distance_func: Callable[[np.ndarray, np.ndarray], float] | None = None,
        random_seed: int | None = None,
    ) -> None:
        """Initialize a Growing Neural Gas (GNG) clusterer.

        :param schema: Optional stream schema; if ``None``, ``GNG`` can still be
            used directly with :meth:`learn_array`.
        :param eps_b: Learning rate for moving the winning unit towards the input.
        :param eps_n: Learning rate for moving direct neighbors of the winning unit.
        :param max_age: Maximum edge age before pruning.
        :param lambda_: Number of samples between new unit insertions.
        :param alpha: Error reduction factor applied to ``q`` and ``f`` on insertion.
        :param d: Global multiplicative error decay factor applied each step.
        :param max_nodes: Optional maximum number of prototype units.
        :param dist_metric: Distance metric (``"euclidean"`` or ``"mahalanobis"``).
        :param inv_cov: Optional precision matrix for Mahalanobis distance.
        :param distance_func: Optional custom distance callable ``(a, b) -> float``.
        :param random_seed: Optional random seed for CapyMOA ``Clusterer`` compatibility.
        """
        if schema is not None:
            super().__init__(schema=schema, random_seed=random_seed)
        else:
            self.schema = None  # type: ignore[assignment]
            self._init_seed(random_seed)

        self.eps_b = eps_b
        self.eps_n = eps_n
        self.max_age = max_age
        self.lambda_ = lambda_
        self.alpha = alpha
        self.d = d
        self.max_nodes = max_nodes
        self.dist_metric = dist_metric
        self.inv_cov = inv_cov
        self.distance_func = distance_func

        self._units: list[_Unit] = []
        self._W: np.ndarray = np.empty((64, 0), dtype=np.float64)
        self._errs: np.ndarray = np.empty(64, dtype=np.float64)
        self._next_id: int = 0
        self.n_samples_seen: int = 0
        self.n_prototypes_created: int = 0

    def __str__(self) -> str:
        """Return the clusterer display name."""
        return "GNG"

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore GNG state and rebind unit weight views to the contiguous ``_W`` buffer."""
        self.__dict__.update(state)
        for i, u in enumerate(self._units):
            u.slot = i
            u.w = self._W[i]

    def train(self, instance: Instance) -> None:
        """Update the GNG topology with a single CapyMOA instance.

        :param instance: Input instance from the data stream.
        """
        self.learn_array(instance.x)

    def implements_micro_clusters(self) -> bool:
        """Return whether GNG exposes micro-clusters (prototypes)."""
        return True

    def implements_macro_clusters(self) -> bool:
        """Return whether GNG produces macro-clusters."""
        return False

    def _get_micro_clusters_centers(self) -> list[np.ndarray]:
        n_u = len(self._units)
        return [self._W[i].copy() for i in range(n_u)]

    def _get_micro_clusters_radii(self) -> list[float]:
        return [0.0] * len(self._units)

    def _get_micro_clusters_weights(self) -> list[float]:
        return [1.0] * len(self._units)

    def _get_clusters_centers(self) -> list[np.ndarray]:
        return []

    def _get_clusters_radii(self) -> list[float]:
        return []

    def _get_clusters_weights(self) -> list[float]:
        return []

    def get_micro_clustering_result(self) -> ClusteringResult:
        """Return current GNG prototypes as a :class:`~capymoa.base.ClusteringResult`."""
        return ClusteringResult(
            centers=self._get_micro_clusters_centers(),
            weights=self._get_micro_clusters_weights(),
            radii=self._get_micro_clusters_radii(),
            ids=[u.id for u in self._units],
        )

    def get_clustering_result(self) -> ClusteringResult:
        """Return empty macro-clustering result (GNG produces micro-clusters)."""
        return ClusteringResult(centers=[], weights=[], radii=[], ids=[])

    def _ensure_cap(self, n_req: int, dim: int) -> None:
        n_cur = len(self._units)
        if n_cur == 0 or self._W.shape[1] == 0:
            cap = max(64, n_req * 2)
            self._W = np.empty((cap, dim), dtype=np.float64)
            self._errs = np.empty(cap, dtype=np.float64)
        elif dim != self._W.shape[1]:
            cap = max(self._W.shape[0], n_req * 2, 64)
            new_w = np.zeros((cap, dim), dtype=np.float64)
            copy_dim = min(dim, self._W.shape[1])
            new_w[:n_cur, :copy_dim] = self._W[:n_cur, :copy_dim]
            self._W = new_w
            if n_req > self._errs.shape[0]:
                new_e = np.empty(cap, dtype=np.float64)
                new_e[:n_cur] = self._errs[:n_cur]
                self._errs = new_e
            for i, u in enumerate(self._units):
                u.w = self._W[i]
        elif n_req > self._W.shape[0]:
            cap = max(self._W.shape[0] * 2, n_req)
            new_w = np.empty((cap, dim), dtype=np.float64)
            new_w[:n_cur] = self._W[:n_cur]
            self._W = new_w
            new_e = np.empty(cap, dtype=np.float64)
            new_e[:n_cur] = self._errs[:n_cur]
            self._errs = new_e
            for i, u in enumerate(self._units):
                u.w = self._W[i]

    def _new_unit(self, w: np.ndarray, slot: int = 0) -> _Unit:
        unit = _Unit(self._next_id, w, slot=slot)
        self._next_id += 1
        return unit

    def _dist(self, w1: np.ndarray, w2: np.ndarray) -> float:
        if self.distance_func is not None:
            return float(self.distance_func(w1, w2))
        if self.dist_metric.lower() == "euclidean" or self.inv_cov is None:
            diff = w1 - w2
            return float(np.sqrt(np.maximum(0.0, np.dot(diff, diff))))
        return _mahalanobis_distance(w1, w2, self.inv_cov)

    def learn_array(self, pattern: np.ndarray | Sequence[float]) -> GNG:
        """Update the GNG topology with a 1D numeric vector.

        :param pattern: 1D numeric feature vector.
        :return: Self for chaining.
        """
        self.n_samples_seen += 1
        vec = np.asarray(pattern, dtype=np.float64)
        n_u = len(self._units)
        dim = vec.shape[0]
        if n_u < 2:
            if n_u == 1 and np.array_equal(self._units[0].w, vec):
                return self
            self._ensure_cap(n_u + 1, dim)
            unit = self._new_unit(vec, slot=n_u)
            self._W[n_u] = unit.w
            unit.w = self._W[n_u]
            self._errs[n_u] = 0.0
            self._units.append(unit)
            return self

        is_eucl = self.dist_metric.lower() == "euclidean" or self.inv_cov is None
        can_vec = (
            n_u > 16
            and self.distance_func is None
            and dim == self._W.shape[1]
            and (is_eucl or isinstance(self.inv_cov, np.ndarray))
        )

        if not can_vec:
            d0 = self._dist(self._units[0].w, vec)
            d1 = self._dist(self._units[1].w, vec)
            if d0 <= d1:
                first, second = self._units[0], self._units[1]
                d_first, d_second = d0, d1
            else:
                first, second = self._units[1], self._units[0]
                d_first, d_second = d1, d0

            for j in range(2, n_u):
                dj = self._dist(self._units[j].w, vec)
                if dj < d_first:
                    second = first
                    d_second = d_first
                    first = self._units[j]
                    d_first = dj
                elif dj < d_second:
                    second = self._units[j]
                    d_second = dj
        else:
            diffs = self._W[:n_u] - vec
            if is_eucl or self.inv_cov is None:
                dsq_approx = np.einsum("ij,ij->i", diffs, diffs)
            else:
                dsq_approx = np.einsum("ij,ij->i", diffs @ self.inv_cov, diffs)

            second_dsq = float(np.partition(dsq_approx, 1)[1])
            tol = max(1e-9, abs(second_dsq) * 1e-9)
            cand_idx = np.flatnonzero(dsq_approx <= second_dsq + tol)
            if len(cand_idx) < 2:
                cand_idx = np.argsort(dsq_approx, kind="mergesort")[:4]

            i0, i1 = int(cand_idx[0]), int(cand_idx[1])
            d0 = self._dist(self._units[i0].w, vec)
            d1 = self._dist(self._units[i1].w, vec)
            if d0 <= d1:
                first, second = self._units[i0], self._units[i1]
                d_first, d_second = d0, d1
            else:
                first, second = self._units[i1], self._units[i0]
                d_first, d_second = d1, d0

            for k in range(2, len(cand_idx)):
                idx_k = int(cand_idx[k])
                dj = self._dist(self._units[idx_k].w, vec)
                if dj < d_first:
                    second = first
                    d_second = d_first
                    first = self._units[idx_k]
                    d_first = dj
                elif dj < d_second:
                    second = self._units[idx_k]
                    d_second = dj

        s1, s2 = first, second

        # 1. Increment age of all edges emanating from s1
        s1.update_ages()

        # 2. Accumulate local error in s1
        self._errs[s1.slot] += d_first

        # 3. Move s1 and its direct topological neighbors
        s1.w += self.eps_b * (vec - s1.w)
        for neighbor in s1.get_neighborhood():
            neighbor.w += self.eps_n * (vec - neighbor.w)

        # 4. Connect s1 and s2 (or reset age to 0)
        edge = s1.search_edge(s2)
        if edge is None:
            s1.add_neighbor(s2)
        else:
            edge.age = 0

        # 5 & 6. Purge expired edges on s1 and compact isolated units lazily
        if any(e.age >= self.max_age for e in s1.neighbors):
            s1.purge_edges(self.max_age)
            keep_idx = [i for i, u in enumerate(self._units) if u.neighbors]
            if len(keep_idx) != n_u:
                n_keep = len(keep_idx)
                self._W[:n_keep] = self._W[keep_idx]
                self._errs[:n_keep] = self._errs[keep_idx]
                self._units = [self._units[i] for i in keep_idx]
                for i, u in enumerate(self._units):
                    u.slot = i
                    u.w = self._W[i]
                n_u = n_keep

        # 7. Insert a new unit every lambda_ samples
        if (
            self.n_samples_seen % self.lambda_ == 0
            and n_u > 0
            and (self.max_nodes is None or n_u < self.max_nodes)
        ):
            q_idx = int(np.argmax(self._errs[:n_u]))
            q = self._units[q_idx]
            nbrs = q.get_neighborhood()
            if nbrs:
                f = nbrs[0]
                f_err = self._errs[f.slot]
                for nb in nbrs[1:]:
                    nb_err = self._errs[nb.slot]
                    if nb_err > f_err:
                        f = nb
                        f_err = nb_err
                r_w = 0.5 * (q.w + f.w)
                self._ensure_cap(n_u + 1, dim)
                r = self._new_unit(r_w, slot=n_u)
                r.add_neighbor(q)
                r.add_neighbor(f)
                q.remove_neighbor(f)

                self._errs[q.slot] *= self.alpha
                self._errs[f.slot] *= self.alpha
                self._W[n_u] = r.w
                r.w = self._W[n_u]
                self._errs[n_u] = self._errs[q.slot]
                self._units.append(r)
                n_u += 1
                self.n_prototypes_created += 1

        # 8. Decay all error variables
        self._errs[:n_u] *= self.d

        return self

    @property
    def n_clusters(self) -> int:
        """Return the number of active prototype units."""
        return len(self._units)

    @property
    def prototypes_array(self) -> np.ndarray:
        """Dense 2D numpy.ndarray of current unit weight vectors."""
        n_u = len(self._units)
        if n_u == 0:
            dim = self._W.shape[1]
            return np.zeros((0, dim), dtype=np.float64)
        return self._W[:n_u].copy()

    def clone(self) -> GNG:
        """Return a deep copy preserving the graph topology and contiguous buffers."""
        new_gng = GNG(
            schema=self.schema,
            eps_b=self.eps_b,
            eps_n=self.eps_n,
            max_age=self.max_age,
            lambda_=self.lambda_,
            alpha=self.alpha,
            d=self.d,
            max_nodes=self.max_nodes,
            dist_metric=self.dist_metric,
            inv_cov=self.inv_cov.copy() if self.inv_cov is not None else None,
            distance_func=self.distance_func,
            random_seed=self.random_seed,
        )
        new_gng._next_id = self._next_id
        new_gng.n_samples_seen = self.n_samples_seen
        new_gng.n_prototypes_created = self.n_prototypes_created

        unit_map: dict[_Unit, _Unit] = {}
        n_u = len(self._units)
        if n_u > 0:
            dim = self._W.shape[1]
            new_gng._ensure_cap(n_u, dim)
            new_gng._W[:n_u] = self._W[:n_u]
            new_gng._errs[:n_u] = self._errs[:n_u]
        for i, u in enumerate(self._units):
            u.error = float(self._errs[i])
            new_u = _Unit(u.id, new_gng._W[i], slot=i)
            new_u.w = new_gng._W[i]
            new_u.error = u.error
            unit_map[u] = new_u
            new_gng._units.append(new_u)

        edge_map: dict[_Edge, _Edge] = {}
        for u in self._units:
            for e in u.neighbors:
                if e not in edge_map:
                    new_p0 = unit_map.get(e.p0)
                    new_p1 = unit_map.get(e.p1)
                    if new_p0 is not None and new_p1 is not None:
                        edge_map[e] = _Edge(new_p0, new_p1, age=e.age)

        for u in self._units:
            new_u = unit_map[u]
            for e in u.neighbors:
                new_e = edge_map.get(e)
                if new_e is not None:
                    new_u.neighbors.append(new_e)

        return new_gng
