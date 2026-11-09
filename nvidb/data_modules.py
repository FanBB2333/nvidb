import logging
from typing import List, Literal, Optional
from dataclasses import dataclass, asdict, field

from .config import _read_yaml, normalize_gpu_indices


@dataclass
class ServerInfo:
    host: str
    port: int
    username: str
    description: Optional[str] = None
    identityfile: Optional[str] = None
    password: str = field(repr=False, default=None)
    auth: Literal['password', 'key', 'auto'] = 'auto'
    proxyjump: Optional[str] = None
    # Only these GPU indices are nvidb's to watch and schedule onto; None
    # means the whole host.
    gpu_ids: Optional[List[int]] = None

    def __post_init__(self):
        self.gpu_ids = normalize_gpu_indices(self.gpu_ids)
        if self.description is None:
            self.description = f'{self.username}@{self.host}:{self.port}'

# List of ServerInfo
class ServerListInfo:
    _deprecated_warnings_emitted = set()

    def __init__(self):
        self.servers = []

    def add_server(self, server_info):
        self.servers.append(server_info)

    def __iter__(self):
        return iter(self.servers)

    def __len__(self):
        return len(self.servers)

    def __getitem__(self, index):
        return self.servers[index]

    def __repr__(self):
        return f'ServerList({self.servers})'

    def to_dict(self):
        servers = []
        for server in self.servers:
            data = asdict(server)
            data["hostname"] = data.pop("host", None)
            data["nickname"] = data.pop("description", None)
            servers.append({key: value for key, value in data.items() if value is not None})
        return servers

    def __str__(self):
        return '\n'.join([f"{idx}: {server.description}" for idx, server in enumerate(self.servers)])

    @classmethod
    def _warn_deprecated_key(cls, old_key: str, new_key: str):
        token = (old_key, new_key)
        if token in cls._deprecated_warnings_emitted:
            return
        cls._deprecated_warnings_emitted.add(token)
        logging.warning("Config key `%s` is deprecated; please use `%s` instead.", old_key, new_key)

    @classmethod
    def _normalize_server_dict(cls, server: dict) -> dict:
        server = dict(server or {})
        # config.yml spells these `hostname`/`nickname` while ServerInfo keeps
        # the older names; the new spelling wins when a server has both.
        for old_key, new_key in (("host", "hostname"), ("description", "nickname")):
            value = server.pop(new_key, None)
            if old_key in server:
                cls._warn_deprecated_key(old_key, new_key)
            if value is not None:
                server[old_key] = value
        return server

    @classmethod
    def from_dict(cls, server_list):
        instance = cls()
        for server in server_list:
            instance.add_server(ServerInfo(**cls._normalize_server_dict(server)))
        return instance

    @classmethod
    def from_yaml(cls, file):
        # A config written with no servers may hold `servers:` (None).
        return cls.from_dict(_read_yaml(file, strict=True).get('servers') or [])
