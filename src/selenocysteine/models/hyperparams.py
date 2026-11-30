"""Hyperparameter search spaces and the `name(key=value, ...)` model syntax.

Each CYPModel declares `search_space`, a dict from constructor argument to a
Float, Int or Categorical. The same dict serves two purposes:

* tuning: `grid(space, n)` lists a grid for grid search, `suggest(trial, space)`
  draws one point from an Optuna trial;
* the CLI: `parse_model_spec("ridge(loss=huber, alpha=10)")` uses it to turn
  the strings after `=` into the right types and to reject invalid choices.

Search ranges say where tuning looks; a value given by hand may fall outside
them. Choices are strict. `ridge[loss=huber]` is accepted too, since square
brackets need no shell quoting while parentheses do.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from selenocysteine.models.base import CYPModel


def _special(raw: str, specials: tuple) -> tuple[bool, Any]:
    """Match `raw` against values like None or "auto" that a numeric parameter also takes."""
    for value in specials:
        if raw == str(value):
            return True, value
    return False, None


@dataclass(frozen=True)
class Float:
    low: float
    high: float
    log: bool = False
    specials: tuple = ()

    def coerce(self, raw: str) -> Any:
        hit, value = _special(raw, self.specials)
        return value if hit else float(raw)

    def grid(self, n: int) -> list[float]:
        if n == 1:
            return [math.sqrt(self.low * self.high) if self.log else (self.low + self.high) / 2]
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high)
            values = [math.exp(lo + (hi - lo) * i / (n - 1)) for i in range(n)]
        else:
            values = [self.low + (self.high - self.low) * i / (n - 1) for i in range(n)]
        return [float(f"{v:.6g}") for v in values]  # 0.001, not 0.0010000000000000002

    def suggest(self, trial, name: str) -> float:
        return trial.suggest_float(name, self.low, self.high, log=self.log)


@dataclass(frozen=True)
class Int:
    low: int
    high: int
    log: bool = False
    specials: tuple = ()

    def coerce(self, raw: str) -> Any:
        hit, value = _special(raw, self.specials)
        if hit:
            return value
        number = float(raw)
        if not number.is_integer():
            raise ValueError(f"expected an integer, got {raw!r}")
        return int(number)

    def grid(self, n: int) -> list[int]:
        return sorted({round(v) for v in Float(self.low, self.high, self.log).grid(n)})

    def suggest(self, trial, name: str) -> int:
        return trial.suggest_int(name, self.low, self.high, log=self.log)


@dataclass(frozen=True)
class Categorical:
    choices: tuple
    # Extra spellings accepted on the command line, e.g. {"hinge": "epsilon_insensitive"}; never searched.
    aliases: dict = field(default_factory=dict, hash=False)

    def coerce(self, raw: str) -> Any:
        if raw in self.aliases:
            return self.aliases[raw]
        for choice in self.choices:
            if raw == str(choice):
                return choice
        raise ValueError(f"expected one of {list(self.choices)}, got {raw!r}")

    def grid(self, n: int) -> list:
        return list(self.choices)

    def suggest(self, trial, name: str) -> Any:
        return trial.suggest_categorical(name, list(self.choices))


Param = Float | Int | Categorical


def grid(space: dict[str, Param], n: int = 3) -> Iterator[dict[str, Any]]:
    """Every combination of `n` values per numeric parameter and every choice of each categorical one."""
    names = list(space)
    for values in itertools.product(*(space[k].grid(n) for k in names)):
        yield dict(zip(names, values))


def suggest(trial, space: dict[str, Param]) -> dict[str, Any]:
    """Draw one set of keyword arguments from an Optuna trial."""
    return {name: param.suggest(trial, name) for name, param in space.items()}


@dataclass(frozen=True)
class ModelSpec:
    """A registered model class plus the keyword arguments it was named with.

    Calling a spec builds the model; keyword arguments given at call time
    (e.g. the evaluator's per-seed `random_state`) override the spec's.
    """

    cls: type[CYPModel]
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        if not self.params:
            return self.cls.name
        return f"{self.cls.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"

    def accepts(self, argument: str) -> bool:
        return argument in inspect.signature(self.cls.__init__).parameters

    def __call__(self, **overrides: Any) -> CYPModel:
        return self.cls(**{**self.params, **overrides})


_SPEC = re.compile(r"^\s*([A-Za-z_][\w]*)\s*(?:[(\[](.*)[)\]])?\s*$", re.S)


def _coerce(cls: type[CYPModel], key: str, raw: str) -> Any:
    if key in cls.search_space:
        try:
            return cls.search_space[key].coerce(raw)
        except ValueError as exc:
            raise ValueError(f"{cls.name}: bad value for {key}: {exc}") from None
    # Not tunable (n_jobs, device, ...): read Python literals, else keep the string.
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def parse_model_spec(text: str) -> ModelSpec:
    """Parse `name`, `name(key=value, ...)` or `name[key=value, ...]` into a ModelSpec."""
    from selenocysteine.models import REGISTRY

    match = _SPEC.match(text)
    if match is None:
        raise ValueError(f"Can't parse model {text!r}; expected name or name(key=value, ...)")
    name, body = match.group(1), match.group(2)
    if name not in REGISTRY:
        raise ValueError(f"Unknown model: {name!r}. Available: {list(REGISTRY)}")
    cls = REGISTRY[name]
    allowed = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
    params: dict[str, Any] = {}
    for item in filter(None, (part.strip() for part in (body or "").split(","))):
        key, eq, raw = (s.strip() for s in item.partition("="))
        if not eq or not key:
            raise ValueError(f"{name}: expected key=value, got {item!r}")
        if key not in allowed:
            raise ValueError(f"{name}: unknown argument {key!r}. Accepted: {allowed}")
        params[key] = _coerce(cls, key, raw.strip("'\""))
    return ModelSpec(cls, params)


def build_model(spec: str, params: dict[str, Any] | None = None) -> CYPModel:
    """Build a model from `name(key=value, ...)`; `params` override the spec's own arguments."""
    return parse_model_spec(spec)(**(params or {}))
