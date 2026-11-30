"""The challenge the test suite runs against.

The shipped `dataset_defs` package is empty, so the suite brings its own: a scored dataset and
its blinded split, discovered through `$DATASET_DEFS` exactly as a real challenge's would be
(`tests/conftest.py` sets it). Nothing here is fetched -- every test that needs rows writes them
itself -- so the specs carry the columns and names the tests assert on, and a fetch step that
says where it is if anything ever calls it.

The targets are the CYP Inhibition challenge's, which is what the suite was written against and
what the example/cyp branch still carries.
"""
