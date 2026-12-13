"""Rebuild Experiment A supplementary tables from frozen test decisions."""
from functools import partial

from .. import sensitivity

write_tables = partial(sensitivity.write_tables, experiment="A")
main = partial(sensitivity.main, "A")


if __name__ == "__main__":
    main()
