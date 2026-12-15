import dataclasses
import os
import sys

import run_training
import train_speedfix_source


ORIGINAL_CONFIG = run_training.make_config


def make_config(*args, **kwargs):
    configuration = ORIGINAL_CONFIG(*args, **kwargs)
    return dataclasses.replace(
        configuration,
        save_interval=int(os.environ.get("REAL_ROBOT_SAVE_INTERVAL", "5000")),
    )


if __name__ == "__main__":
    sys.modules["train"] = train_speedfix_source
    run_training.make_config = make_config
    run_training.main()
