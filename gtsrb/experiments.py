"""The 14 experiments from the proposal (each run with 3 seeds)."""
from dataclasses import dataclass

from .degradations import NAMES

SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Experiment:
    id: str
    description: str
    research_question: str
    train_degradations: tuple = ()  # degradations seen in training (each image w.p. 0.5)
    dropout: bool = True
    batchnorm: bool = True
    weight_decay: bool = True


def _build():
    exps = [Experiment("E0", "Clean images (baseline)", "RQ1")]
    for i, name in enumerate(NAMES):  # E1-E4
        exps.append(Experiment(f"E{1 + i}", f"Clean + {name}", "RQ2", (name,)))
    for i, held_out in enumerate(NAMES):  # E5-E8: leave one out
        rest = tuple(n for n in NAMES if n != held_out)
        exps.append(Experiment(f"E{5 + i}", f"Clean + all but {held_out}", "RQ2", rest))
    exps.append(Experiment("E9", "Clean + all 4 degradations (upper bound)", "RQ2", NAMES))
    exps += [
        Experiment("E10", "Baseline without dropout", "RQ3", dropout=False),
        Experiment("E11", "Baseline without batch norm", "RQ3", batchnorm=False),
        Experiment("E12", "Baseline without weight decay", "RQ3", weight_decay=False),
        Experiment("E13", "Baseline without dropout, batch norm, weight decay", "RQ3",
                   dropout=False, batchnorm=False, weight_decay=False),
    ]
    return {e.id: e for e in exps}


EXPERIMENTS = _build()

# leave-one-out model (E5-E8) -> degradation it never saw, and the model trained directly on it
HELD_OUT = {f"E{5 + i}": name for i, name in enumerate(NAMES)}
DIRECT = {name: f"E{1 + i}" for i, name in enumerate(NAMES)}

# order to run in: baseline first, then everything RQ2 needs, then the ablations
RUN_ORDER = ["E0", "E1", "E2", "E3", "E4", "E9", "E5", "E6", "E7", "E8", "E10", "E11", "E12", "E13"]
