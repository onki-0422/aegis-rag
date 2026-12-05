"""Block Python internet sockets and host lookups for every test."""

import socket

import pytest


@pytest.fixture(autouse=True)
def deny_network(monkeypatch, request):
    allow_loopback = request.node.get_closest_marker("loopback_socketpair") is not None
    original_getaddrinfo = socket.getaddrinfo

    def denied(*args, **kwargs):
        raise AssertionError("network disabled during offline tests")

    class OfflineSocket(socket.socket):
        def __init__(self, family=socket.AF_INET, *args, **kwargs):
            if not allow_loopback and family in (socket.AF_INET, socket.AF_INET6):
                denied()
            super().__init__(family, *args, **kwargs)

        @staticmethod
        def _loopback(address):
            if not isinstance(address, tuple) or address[0] not in (
                "127.0.0.1",
                "::1",
            ):
                denied()

        def connect(self, address):
            self._loopback(address)
            return super().connect(address)

        def connect_ex(self, address):
            self._loopback(address)
            return super().connect_ex(address)

        def sendto(self, data, *args):
            self._loopback(args[-1])
            return super().sendto(data, *args)

    monkeypatch.setattr(socket, "socket", OfflineSocket)
    def loopback_getaddrinfo(host, *args, **kwargs):
        if allow_loopback and host in ("127.0.0.1", "::1"):
            return original_getaddrinfo(host, *args, **kwargs)
        denied()

    monkeypatch.setattr(socket, "getaddrinfo", loopback_getaddrinfo)
    for name in (
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "getnameinfo",
    ):
        monkeypatch.setattr(socket, name, denied)
