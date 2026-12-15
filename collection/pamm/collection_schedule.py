"""Pure budget/split rules for resumable v1.1 collection scheduling."""
from dataclasses import dataclass, field
from itertools import combinations
import json
import os
from pathlib import Path
from .preference_labels import canonical_record, preference

TARGETS = ("G", "F", "C", "S")
ENV_GOALS = {4: 25, 5: 15, 6: 10}
ENV_BUDGET = 60
OBJECT_BUDGET = 20
AUGMENTATION = {"object": (4, 12), "robot": (4, 12), "both": (2, 6)}
ALL_PAIRS = {tuple(sorted(pair)) for pair in combinations(TARGETS, 2)}


def qualified(outcome, target):
    return (outcome.get("success") is True and outcome.get("normal_behavior") is True
            and not outcome.get('behavior_evidence', {}).get('rejected')
            and outcome.get("posterior") == preference(target) and outcome.get("ambiguous") is False)


def needs_execution_review(outcome):
    if outcome.get("status") in ("failed", "blocked") or type(outcome.get("success")) is not bool:
        return True
    return (outcome.get('end_reason') == 'execution_error' and not
            (outcome.get('execution_reviewed') is True and
             bool(str(outcome.get('execution_reviewer') or '').strip())))


def needs_review(outcome):
    if needs_execution_review(outcome):
        return True
    if outcome.get("success") is not True:
        return False
    if outcome.get("normal_behavior") is False:
        return False
    if outcome.get("normal_behavior") is not True:
        return True
    if outcome.get("ambiguous") is True and outcome.get("posterior_reason") != "calibration_required":
        return not outcome.get("posterior_reviewed", False)
    return outcome.get("ambiguous") is not False or outcome.get("posterior") not in TARGETS


@dataclass
class LayoutTrials:
    """One object layout, with the same perturbation IDs for every target."""
    trials: dict = field(default_factory=dict)
    retired: dict | None = None

    def __post_init__(self):
        self.trials = canonical_record(self.trials)

    def next_trial(self):
        if self.retired:
            return None
        for target in TARGETS:
            for perturbation in range(3):
                key = f"{target}:{perturbation}"
                if key not in self.trials:
                    if target != "G" and self.g_rejected():
                        return None
                    return target, perturbation
        return None

    def record(self, target, perturbation, outcome):
        target, outcome = preference(target), canonical_record(outcome)
        if self.next_trial() != (target, perturbation):
            raise ValueError("Out-of-order or duplicate trial")
        self.trials[f"{target}:{perturbation}"] = dict(outcome)

    def g_rejected(self):
        rows = [self.trials.get(f"G:{i}") for i in range(3)]
        return all(row is not None and not needs_execution_review(row) for row in rows) and not any(
            row.get("success") is True for row in rows)

    def qualified_preferences(self):
        if self.retired:
            return set()
        return {target for target in TARGETS if
                sum(qualified(self.trials.get(f"{target}:{i}", {}), target) for i in range(3)) >= 2}

    def pairs(self):
        return {tuple(sorted(pair)) for pair in combinations(self.qualified_preferences(), 2)}

    def may_augment(self):
        return self.next_trial() is None and len(self.qualified_preferences()) >= 2


@dataclass
class EnvironmentTrials:
    layouts: list = field(default_factory=list)

    def missing_pairs(self):
        covered = set().union(*(layout.pairs() for layout in self.layouts))
        return ALL_PAIRS - covered

    def stop_reason(self):
        if self.layouts and self.layouts[-1].next_trial() is not None:
            return None
        if len(self.layouts) >= 3 and all(layout.g_rejected() for layout in self.layouts[:3]):
            return "first_three_layouts_failed_G"
        if not self.missing_pairs():
            return "all_six_pairs_covered"
        if len(self.layouts) >= OBJECT_BUDGET:
            return "object_budget_exhausted"
        return None

    def add_layout(self):
        if self.stop_reason() or (self.layouts and self.layouts[-1].next_trial() is not None):
            raise ValueError("Cannot start another layout")
        self.layouts.append(LayoutTrials())
        return self.layouts[-1]


@dataclass
class AugmentationTrials:
    target: str
    outcomes: dict = field(default_factory=lambda: {k: [] for k in AUGMENTATION})

    def __post_init__(self):
        self.target = preference(self.target)
        self.outcomes = canonical_record(self.outcomes)
        if self.target not in TARGETS:
            raise ValueError("Invalid target")

    def accepted(self, kind):
        return sum(qualified(row, self.target) for row in self.outcomes[kind])

    def remaining(self, kind):
        goal, budget = AUGMENTATION[kind]
        return max(0, goal-self.accepted(kind)), max(0, budget-len(self.outcomes[kind]))

    def record(self, kind, outcome):
        outcome = canonical_record(outcome)
        need, attempts = self.remaining(kind)
        if not need or not attempts:
            raise ValueError("Augmentation quota or attempt budget reached")
        self.outcomes[kind].append(dict(outcome))
        return outcome.get("posterior") if not outcome.get("ambiguous", True) else "base_bc"


@dataclass
class EnvironmentBudget:
    n_tidy: int
    attempted: list = field(default_factory=list)
    accepted: list = field(default_factory=list)

    def __post_init__(self):
        if self.n_tidy not in ENV_GOALS:
            raise ValueError("Invalid difficulty")

    def admit_candidate(self, env_seed):
        if self.done() or env_seed in self.attempted:
            raise ValueError("Candidate budget reached or duplicate environment seed")
        self.attempted.append(env_seed)

    def record_qualified(self, env_seed, layout_id):
        if env_seed not in self.attempted:
            raise ValueError("Unattempted environment")
        if layout_id not in self.accepted:
            self.accepted.append(layout_id)

    def done(self):
        return len(self.attempted) >= ENV_BUDGET or len(self.accepted) >= ENV_GOALS[self.n_tidy]


def freeze_splits(qualified_rooms, reserved_train=()):
    """Greedily share test rooms; exclude every reserved room across strata."""
    sets = {n: set(rooms) for n, rooms in qualified_rooms.items()}
    reserved_train = set(reserved_train)
    active = {n: rooms-reserved_train for n, rooms in sets.items() if len(rooms-reserved_train) >= 5}
    test = set()
    # Prefer rooms qualified in the most difficulties. Deterministic identity tie.
    union = set().union(*active.values()) if active else set()
    while any(len(rooms & test) < 5 for rooms in active.values()):
        needed = [rooms for rooms in active.values() if len(rooms & test) < 5]
        candidate = min(union-test, key=lambda room: (-sum(room in rooms for rooms in needed), str(room)))
        test.add(candidate)
    result = {}
    for n, rooms in sets.items():
        if n not in active:
            result[n] = dict(status="suspended_fewer_than_five", train=[], test=[], shortfall=ENV_GOALS[n]-len(rooms))
        else:
            reserved = sorted(rooms & test, key=str)
            train = sorted(rooms-test, key=str)
            train_shortfall = max(0, ENV_GOALS[n]-5-len(train))
            result[n] = dict(status="frozen", train=train, test=reserved[:5],
                             test_reserve=reserved[5:], shortfall=train_shortfall,
                             train_shortfall=train_shortfall)
    return result


def atomic_manifest(path, value):
    """Replace the schedule under the writer lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("x") as stream:
        def encode(obj):
            if hasattr(obj, "tolist"):
                return obj.tolist()
            if isinstance(obj, Path):
                return str(obj)
            raise TypeError(f"Unsupported manifest value: {type(obj).__name__}")
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=encode)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_split_request(request):
    """Augmentations must carry the frozen global room decision, not just a label."""
    from .collection_contract import manifest_digest
    manifest = request.get("split_manifest")
    if not manifest or request.get("split_manifest_sha256") != manifest_digest(manifest):
        raise ValueError("Missing or changed frozen split manifest")
    split, room = request.get("split"), request.get("room_identity")
    if split not in ("train", "test") or manifest.get("rooms", {}).get(room) != split:
        raise ValueError("Room split disagrees with frozen global assignment")
    difficulty = manifest.get("difficulties", {}).get(str(request["n_tidy"]), {})
    if difficulty.get("status") != "frozen" or room not in difficulty.get(split, []):
        raise ValueError("Room is not admitted to this difficulty and split")
