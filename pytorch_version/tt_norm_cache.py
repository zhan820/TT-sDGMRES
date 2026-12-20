"""Cycle-local norm reuse for immutable solver basis vectors.

This is not a persistent gauge flag on mutable TT objects. A changed core,
shape, storage, or ordinary in-place tensor update invalidates an entry.
Do not mutate inputs through .data/foreign storage while using the cache.
The solver clears it at each restart; no TT cores are copied into the cache.
"""

import tt_core as _core


class TTNormCache:
    def __init__(self):
        self._entries = {}

    @staticmethod
    def _fingerprint(vector):
        return tuple((id(g), g.data_ptr(), tuple(g.shape), g._version)
                     for g in vector.cores)

    def clear(self):
        self._entries.clear()

    def get(self, vector):
        fingerprint = self._fingerprint(vector)
        entry = self._entries.get(id(vector))
        if entry is not None and entry[0] is vector and entry[1] == fingerprint:
            return entry[2]
        norm = _core.ttn_norm(vector)
        self._entries[id(vector)] = (vector, fingerprint, norm)
        return norm

    def remember_right_canonical(self, vector):
        """Solver-only: immediately after right-canonical round/first-core scaling.

        General callers must use get(). The all-zero TT is also handled.
        """
        norm = _core._stable_norm(vector.cores[0])
        self._entries[id(vector)] = (vector, self._fingerprint(vector), norm)
        return norm
