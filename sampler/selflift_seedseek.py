"""SelfLift's per-window command and process-local, ordered receipt store."""
import hashlib
import hmac
import json
import secrets
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import folder_paths
import torch
from comfy_api.latest import io
from comfy_execution.graph_utils import is_link

from . import seedseek
from .nodes import CATEGORY

ENGINE_ID = "MiniMaxH3SelfLiftSeedSeekSampler"
CAPTURE_ID = "MiniMaxOneSelfLiftSeedSeekCapture"
RESTORE_ID = "MiniMaxOneSelfLiftSeedSeekRestore"
STATE = io.Custom("SELFLIFT_SEEDSEEK_STATE")
_MAX_SEED = (1 << 53) - 1
_MAX_SEGMENTS = 12
_secret = secrets.token_bytes(32)
_entries = {}
_store = None


def _seed(value):
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        raise ValueError("SelfLift SeedSeek seed must be a non-negative safe JavaScript integer.")
    return value


def _object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate SelfLift SeedSeek field: {name}")
        result[name] = value
    return result


@dataclass(frozen=True)
class Command:
    action: str
    locks: tuple
    segment: int = 0
    seed: int = 0
    token: str = ""
    draft: str = ""


def parse(text):
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("Invalid SelfLift SeedSeek command string.")
    try:
        value = json.loads(text, object_pairs_hook=_object)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid SelfLift SeedSeek JSON command.") from exc
    if not isinstance(value, dict) or value.get("action") not in ("preview", "lock", "export"):
        raise ValueError("SelfLift SeedSeek action must be preview, lock, or export.")
    action = value["action"]
    fields = {"action", "locks"}
    if action != "export":
        fields.update(("segment", "seed", "token"))
    if action == "lock":
        fields.add("draft")
    if value.keys() != fields or not isinstance(value["locks"], list) or len(value["locks"]) > _MAX_SEGMENTS:
        raise ValueError(f"Invalid SelfLift SeedSeek fields for {action}.")
    locks = []
    for entry in value["locks"]:
        if not isinstance(entry, dict) or entry.keys() != {"seed", "token"}:
            raise ValueError("Each SelfLift SeedSeek lock must contain seed and token.")
        seedseek.validate_token(entry["token"])
        locks.append((_seed(entry["seed"]), entry["token"]))
    if action != "export":
        number = value["segment"]
        if type(number) is not int or not 1 <= number <= _MAX_SEGMENTS or len(locks) != number - 1:
            raise ValueError("SelfLift SeedSeek requires exactly segment-1 predecessor locks in order.")
        _seed(value["seed"])
        seedseek.validate_token(value["token"])
        if action == "lock":
            seedseek.validate_token(value["draft"])
    tokens = [token for _, token in locks] + [value[name] for name in ("token", "draft") if name in value]
    if len(set(tokens)) != len(tokens):
        raise ValueError("SelfLift SeedSeek receipt tokens must be distinct.")
    return Command(**dict(value, locks=tuple(locks)))


def upstream_signature(hidden, names):
    """Snapshot linked settings, independent of sink/output/preview pruning."""
    prompt = getattr(hidden, "dynprompt", None)
    if prompt is None:  # Direct Python expansion (no Comfy prompt).
        return None
    source = prompt.get_node(hidden.unique_id)["inputs"]
    seen = {}

    def visit(link):
        node_id, _ = link
        if node_id in seen:
            return
        if not prompt.has_node(node_id):
            raise ValueError("SelfLift SeedSeek sampling settings have a pruned upstream link.")
        node = prompt.get_node(node_id)
        inputs = node["inputs"]
        seen[node_id] = [node["class_type"], inputs]
        for value in inputs.values():
            if is_link(value):
                visit(value)

    roots = {name: source[name] for name in names if is_link(source.get(name))}
    for link in roots.values():
        visit(link)
    return [roots, seen]


@dataclass(frozen=True)
class Receipt:
    kind: str
    key: str
    segment: int
    seed: int
    token: str
    parents: tuple


def _ticket(receipt):
    # Only an approved expansion can mint a capture/restore ticket. In
    # particular, a caller cannot mint a lock by wiring an arbitrary LATENT.
    body = json.dumps(vars(receipt), separators=(",", ":"))
    mac = hmac.new(_secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    return mac + body


def _unticket(ticket):
    mac, body = ticket[:64], ticket[64:]
    expected = hmac.new(_secret, body.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac.encode("utf-8"), expected.encode("ascii")):
        raise ValueError("Invalid SelfLift SeedSeek receipt ticket.")
    info = json.loads(body)
    return Receipt(**dict(info, parents=tuple(map(tuple, info["parents"]))))


def _prune():
    now = time.monotonic()
    for token, (_, path, expiry) in list(_entries.items()):
        if now >= expiry:
            seedseek._unlink(path)
            del _entries[token]


def _find(receipt):
    entry = _entries.get(receipt.token)
    if entry is None or not entry[1].is_file():
        raise ValueError("SelfLift SeedSeek receipt is missing or expired; audition again.")
    saved, path, _ = entry
    if saved.kind != receipt.kind or saved.segment != receipt.segment or saved.parents != receipt.parents:
        raise ValueError("SelfLift SeedSeek receipt has the wrong stage, order, or predecessor prefix.")
    if saved.seed != receipt.seed:
        raise ValueError("SelfLift SeedSeek receipt seed does not match.")
    if saved.key != receipt.key:
        raise ValueError("SelfLift SeedSeek receipt is incompatible with this plan or sampling settings.")
    if path.parent != _store or path.resolve() != path:
        raise ValueError("Invalid SelfLift SeedSeek receipt path.")
    return path


def _prefix(key, locks):
    return [Receipt("lock", key, index + 1, seed, token, locks[:index])
            for index, (seed, token) in enumerate(locks)]


def _fresh(token):
    if token in _entries:
        raise ValueError("SelfLift SeedSeek capture token already exists; request a new token.")


def authorize(command, key, total):
    """Validate all receipts before any sampler/finisher can be scheduled."""
    if command.segment > total or (command.action == "export" and len(command.locks) != total):
        raise ValueError("SelfLift SeedSeek segment/lock count does not match the plan.")
    locks = _prefix(key, command.locks)
    capture = draft = None
    with seedseek._lock:
        _prune()
        for lock in locks:
            _find(lock)
        if command.action != "export":
            _fresh(command.token)
            fields = (key, command.segment, command.seed)
            if command.action == "lock":
                draft = Receipt("preview", *fields, command.draft, command.locks)
                _find(draft)
            capture = Receipt(command.action, *fields, command.token, command.locks)
    return ([_ticket(lock) for lock in locks], _ticket(capture) if capture else None,
            _ticket(draft) if draft else None)


def _save(receipt, payload):
    global _store
    with seedseek._lock:
        _prune()
        for parent in _prefix(receipt.key, receipt.parents):
            _find(parent)
        _fresh(receipt.token)
        temp = Path(folder_paths.get_temp_directory()).resolve()
        temp.mkdir(parents=True, exist_ok=True)
        if _store is None or _store.parent != temp or not _store.exists():
            _store = Path(tempfile.mkdtemp(prefix="minimax_selflift_seedseek_", dir=temp))
        if _store.resolve() != _store:
            raise ValueError("SelfLift SeedSeek receipt store must not be a redirected path.")
        path = _store / f"{uuid4().hex}.pt"
        try:
            with path.open("xb") as file:
                torch.save(seedseek._codec().encode(payload), file)
        except BaseException:
            seedseek._unlink(path)
            raise
        _entries[receipt.token] = (receipt, path, time.monotonic() + seedseek.TTL_SECONDS)


def _load(receipt):
    with seedseek._lock:
        _prune()
        for parent in _prefix(receipt.key, receipt.parents):
            _find(parent)
        with _find(receipt).open("rb") as file:
            return seedseek._codec().decode(torch.load(file, weights_only=True, map_location="cpu"))


class Capture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=CAPTURE_ID, category=CATEGORY, is_dev_only=True,
                         inputs=[io.String.Input("ticket", force_input=True), io.Latent.Input("latent"),
                                 STATE.Input("state", optional=True)], outputs=[io.Latent.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, ticket, latent, state=None):
        receipt = _unticket(ticket)
        seedseek._check_av(latent)
        if receipt.kind == "preview":
            if state is None:
                raise ValueError("SelfLift SeedSeek preview did not produce resume state.")
            _save(receipt, state)
        elif receipt.kind == "lock" and state is None:
            _save(receipt, latent)
        else:
            raise ValueError("Invalid SelfLift SeedSeek capture stage.")
        return io.NodeOutput(latent)


class Restore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=RESTORE_ID, category=CATEGORY, is_dev_only=True,
                         inputs=[io.String.Input("ticket", force_input=True)],
                         outputs=[io.Latent.Output(), STATE.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, ticket):
        receipt = _unticket(ticket)
        payload = _load(receipt)
        if receipt.kind == "preview":
            return io.NodeOutput(None, payload)
        seedseek._check_av(payload)
        return io.NodeOutput(payload, None)


def reachable(graph, outputs):
    """Keep exactly the internal nodes that the branch's outputs can reach."""
    keep = {}
    todo = list(outputs)
    while todo:
        edge = todo.pop()
        if is_link(edge) and edge[0] in graph and edge[0] not in keep:
            node = keep[edge[0]] = graph[edge[0]]
            todo.extend(node["inputs"].values())
    return keep


NODE_CLASS_MAPPINGS = {CAPTURE_ID: Capture, RESTORE_ID: Restore}
