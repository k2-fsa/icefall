"""ZAPFORMER_DIAG_LOGS=0 disables the recipe's random diagnostic logging."""

import os
import random

DIAG_LOGS_ENABLED = (
    os.environ.get("ZAPFORMER_DIAG_LOGS", "1").strip().lower()
    not in ("0", "false", "no", "off")
)


def diag_log_gate(probability: float) -> bool:
    # draw always, so the random stream does not depend on the switch
    return DIAG_LOGS_ENABLED and random.random() < probability
