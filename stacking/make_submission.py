"""Write work/submission.csv. Usage: python make_submission.py [stack|blend]
(run stack.py or blend.py first)."""

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import DATA, OUT, ROOT

src = sys.argv[1] if len(sys.argv) > 1 else "stack"
ids = pd.read_csv(DATA / "test.csv", usecols=["id"]).id
r = rankdata(np.load(OUT / ("stack_test_score.npy" if src == "stack" else "blend_test_rank.npy")))
score = (r - r.min()) / (r.max() - r.min())  # AUC only depends on the ranking
sub = pd.DataFrame({"id": ids, "is_fraud": score})
sub.to_csv(ROOT / "submission.csv", index=False)
print(sub.shape, sub.head(3), sep="\n")
