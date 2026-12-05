"""Bounded in-process reuse of immutable, authorized source-derived indexes."""

from collections import OrderedDict
from threading import Lock


class IndexCache:
    def __init__(self, *, capacity=4, max_chunks=4096, max_characters=2 * 1024 * 1024):
        if any(type(n) is not int or n < 1 for n in (capacity, max_chunks, max_characters)):
            raise ValueError("invalid index cache limits")
        self.capacity = capacity
        self.max_chunks = max_chunks
        self.max_characters = max_characters
        self._entries = OrderedDict()
        self._lock = Lock()
        self._builders = tuple(Lock() for _ in range(16))

    def get(self, key: tuple, build):
        # A stripe serializes identical builds without holding the cache lock over encoding.
        with self._builders[hash(key) % len(self._builders)]:
            with self._lock:
                cached = self._entries.get(key)
                if cached is not None:
                    self._entries.move_to_end(key)
                    return cached[0], dict(cached[1])
            index, manifest = build()
            chunks = getattr(index, "chunks", ())
            count = len(chunks)
            characters = sum(len(c.text) + len(c.context) for c in chunks)
            if count <= self.max_chunks and characters <= self.max_characters:
                with self._lock:
                    self._entries[key] = (index, dict(manifest), count, characters)
                    while (len(self._entries) > self.capacity
                           or sum(e[2] for e in self._entries.values()) > self.max_chunks
                           or sum(e[3] for e in self._entries.values()) > self.max_characters):
                        self._entries.popitem(last=False)
            return index, dict(manifest)
