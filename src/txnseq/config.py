from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "results"
TRANS_SHA256 = "111c70dc6626411d1d6547245c318b507e0c2892093f092d579468b71619bd3e"

HORIZON = 90                      # days ahead that each question looks
CONTEXT = 96                      # transactions the model can see
MIN_HISTORY = 20                  # transactions needed before an account is scored
PRETRAIN_END = "1997-06-30"       # the sequence model never trains on anything later
TRAIN = ("1994-01-31", "1997-03-31")   # month-end scoring dates; the last outcome window ends 1997-06-29
VALID = ("1997-06-30", "1997-09-30")   # last outcome window ends 1997-12-29
TEST = ("1997-12-31", "1998-09-30")    # last outcome window ends 1998-12-29
TASKS = ["overdraft", "card", "loan"]

DIM, LAYERS, HEADS, DROPOUT = 96, 3, 4, 0.1
PRETRAIN_EPOCHS, FINETUNE_EPOCHS = 12, 3
SEEDS = [1, 2, 3]
