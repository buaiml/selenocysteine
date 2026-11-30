"""One module per dataset, each defining that dataset alone. Empty until you add one.

This package ships empty on purpose: the framework carries no challenge, and a challenge is a
few modules dropped in here. The CYP Inhibition challenge the project was built against is on
the `example/cyp` branch, which is the worked example to copy from.

`datasets.registry()` imports everything here and collects each `SPEC`. To add a dataset, add a
module exporting a `DatasetSpec` named `SPEC`; nothing outside it changes. See `dataset_spec.py`
for the fields, and docs/ADDING_DATA.md for the walk-through.

Three shapes, by how much code a dataset needs:

  module     one file, for a dataset that is a URL and a head pattern (`train.py`, `tdc_hlm.py`).
  package    a directory whose `__init__.py` exports SPEC, for a dataset that brings its own fetch or reshape
             code: that code lives beside the spec, and is private to it. Discovery stops at the SPEC and does
             not treat the implementation files as datasets.
  group      a directory with no SPEC, which just holds related datasets. Discovery recurses.

Exactly one dataset declares `scored=True`: the one a run is scored on. Without it, every command
that needs target columns says so rather than guessing.
"""
