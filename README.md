# Transaction Sequence Model

Can a small transformer that reads a customer's bank transactions in order predict what happens next better than hand-made features?
It is tested on three questions about the next 90 days: will the account go below zero, get its first card, or take its first loan?

- `src/txnseq/data.py`: checks the file, codes each transaction, builds month-end scoring rows and labels
- `src/txnseq/model.py`: PyTorch transformer, pretrained by guessing the next transaction, then fine-tuned on the three questions
- `src/txnseq/features.py`, `baseline.py`: hand-made features with logistic regression and boosted trees
- `src/txnseq/evaluate.py`: average precision, with ranges that resample whole customers

Run (about an hour on a two-core laptop, no GPU):

    pip install -r requirements.txt
    python run.py
    pytest

## Data

Real, anonymized accounts from a Czech bank, 1993 to 1998, released for the PKDD'99 Discovery Challenge.
The files are not in this folder. Put `trans.asc`, `loan.asc`, `card.asc` and `disp.asc` in `data/raw/`; public copies are easy to find, for example github.com/ldaniel/R_Bank_Berka.
`run.py` stops if `trans.asc` is not the same file.

The data has no fraud labels, so this project says nothing about fraud detection.
