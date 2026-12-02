"""`se models`: the models `se run --model` accepts, and what each one takes.

    se models list            every registered model, one line each
    se models show tabpfn     one model in full: description, every constructor argument
                              with its type and default, and the range tuning searches

Reads the registry and the classes' signatures only: no model is built, so nothing
heavy (torch, tabpfn) is imported. Foundation models live under `se fm list`.
"""

import argparse
import difflib
import inspect
import sys
import types
import typing
from typing import Any

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from selenocysteine.models import REGISTRY, CYPModel
from selenocysteine.models.hyperparams import Categorical, Float, Int, Param

console = Console()


def _doc(obj: Any) -> str:
    return inspect.cleandoc(obj.__doc__ or "")


def _summary(cls: type[CYPModel]) -> str:
    """First line of the model's module docstring, which says what it is; the class's own first line as fallback."""
    for doc in (_doc(sys.modules[cls.__module__]), _doc(cls)):
        if doc:
            return doc.splitlines()[0].rstrip(".")
    return ""


def _arguments(cls: type[CYPModel]) -> list[inspect.Parameter]:
    return [p for name, p in inspect.signature(cls.__init__).parameters.items() if name != "self"]


def _type_name(tp: Any) -> str:
    """A type as you would write it: `int | 'auto'`, not `Union[int, Literal['auto']]`."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        return " | ".join(_type_name(a) for a in args)
    if origin is typing.Literal:
        return " | ".join(repr(a) for a in args)
    if tp is type(None):
        return "None"
    if isinstance(tp, type) and not args:
        return tp.__name__
    return inspect.formatannotation(tp).replace("typing.", "")


def _annotation(param: inspect.Parameter) -> str:
    if param.annotation is inspect.Parameter.empty:
        return ""
    if isinstance(param.annotation, str):
        return param.annotation
    return _type_name(param.annotation)


def _range(param: Param) -> str:
    """How tuning searches a parameter, e.g. `4 to 32, log` or `regression | huber`."""
    if isinstance(param, Categorical):
        text = " | ".join(str(c) for c in param.choices)
        if param.aliases:
            text += f"  (also {', '.join(f'{a}={v}' for a, v in param.aliases.items())})"
        return text
    if isinstance(param, (Float, Int)):
        text = f"{param.low:g} to {param.high:g}" + (", log" if param.log else "")
        if param.specials:
            text += f"; or {', '.join(str(s) for s in param.specials)}"
        return text
    return repr(param)


def _find(name: str) -> type[CYPModel]:
    lowered = {key.lower(): cls for key, cls in REGISTRY.items()}
    if name.lower() in lowered:
        return lowered[name.lower()]
    close = difflib.get_close_matches(name.lower(), list(lowered), n=3)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    sys.exit(f"se models: unknown model {name!r}.{hint} Available: {', '.join(REGISTRY)}")


def _list(args: argparse.Namespace) -> None:
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", pad_edge=False)
    table.add_column("Model", style="bold", no_wrap=True)
    table.add_column("Description")
    table.add_column("Tunable", overflow="fold")
    for name, cls in REGISTRY.items():
        table.add_row(name, escape(_summary(cls)), escape(", ".join(cls.search_space)) or "[dim]-[/]")
    console.print(table)
    console.print("[dim]`se models show <model>` for its arguments; " + escape("`se run --model 'name[key=value]'`")
                  + " to set them. Foundation models: `se fm list`.[/]")


def _show(args: argparse.Namespace) -> None:
    cls = _find(args.model)
    console.print(f"[bold]{cls.name}[/]  [dim]{cls.__module__}.{cls.__qualname__}[/]")
    console.print()
    for doc in (_doc(sys.modules[cls.__module__]), _doc(cls)):
        if doc:
            console.print(escape(doc))
            console.print()

    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", pad_edge=False, title="Arguments", title_justify="left")
    table.add_column("Argument", style="bold", no_wrap=True)
    table.add_column("Type", overflow="fold")
    table.add_column("Default", overflow="fold")
    table.add_column("Tuning range", overflow="fold")
    for param in _arguments(cls):
        default = "[dim]required[/]" if param.default is inspect.Parameter.empty else escape(repr(param.default))
        space = cls.search_space.get(param.name)
        table.add_row(param.name, escape(_annotation(param)), default, escape(_range(space)) if space else "[dim]not tuned[/]")
    console.print(table)

    example = ",".join(f"{k}={v.grid(1)[0]}" for k, v in list(cls.search_space.items())[:2])
    console.print(f"[dim]Set arguments with[/] {escape(f'se run --model {cls.name}[{example}]')}" if example
                  else f"[dim]Use with[/] se run --model {cls.name}")


def build_parser(prog: str = "se models") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="The models `se run --model` accepts, and their arguments.")
    commands = parser.add_subparsers(dest="command", metavar="{list,show}")

    listing = commands.add_parser("list", help="List every registered model")
    listing.set_defaults(run=_list)

    show = commands.add_parser("show", help="Show one model: description, arguments, defaults and tuning ranges")
    show.add_argument("model", help=f"Model name: {', '.join(REGISTRY)}")
    show.set_defaults(run=_show)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the `se models` CLI; a bare `se models` lists."""
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv or ["list"])
    args.run(args)


if __name__ == "__main__":
    main()
