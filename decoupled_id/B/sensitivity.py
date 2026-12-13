"""Rebuild Experiment B supplementary tables from frozen test decisions."""
from functools import partial

from .. import sensitivity

write_tables = partial(sensitivity.write_tables, experiment="B")
main = partial(sensitivity.main, "B")


if __name__ == "__main__":
    main()
