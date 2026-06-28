"""Near-exact official overlay test (free, legit, low-risk; NOT a prior bet).
V18 already overlays EXACT test<->labeled duplicates with gold. This tests the NEAR-exact
extension: test rows that differ from a same-company labeled row only by year/punctuation/
spacing. (1) VALIDATE reliability: among labeled rows, do same-company near-exact pairs
(normalized char-ngram cosine >= thr) share promise/evidence labels? (2) COUNT: how many
TEST rows have a same-company near-exact labeled match that is NOT already exact.
Run: python -m esg.near_exact_overlay"""
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from esg.data_utils import load_labeled, load_split
from esg.make_submission import norm_text


def norm(t):
    t = unicodedata.normalize("NFKC", str(t))
    return re.sub(r"\s+", "", re.sub(r"[^\w一-鿿]", "", t)).lower()


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    Ln = [norm(x) for x in df["data"]]
    Tn = [norm(x) for x in te["data"]]
    Lc = df["company"].astype(str).to_numpy()
    Tc = te["company"].astype(str).to_numpy()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    X = vec.fit_transform(Ln + Tn)
    XL, XT = X[:len(df)], X[len(df):]

    # (1) reliability on labeled: nearest OTHER same-company labeled row
    SL = (XL @ XL.T).toarray().astype(np.float32)
    np.fill_diagonal(SL, -1)
    same = Lc[:, None] == Lc[None, :]
    SL[~same] = -1
    nn = SL.argmax(1); nnsim = SL.max(1)
    gp = df["promise_status"].to_numpy(); ge = df["evidence_status"].to_numpy()
    for thr in (0.90, 0.95, 0.97):
        m = nnsim >= thr
        if m.sum():
            pa = (gp[m] == gp[nn[m]]).mean()
            ea = (ge[m] == ge[nn[m]]).mean()
            print(f"labeled near-exact pairs sim>={thr}: n={int(m.sum())}  promise-agree={pa:.1%}  evidence-agree={ea:.1%}")
        else:
            print(f"labeled near-exact pairs sim>={thr}: n=0")

    # (2) test rows with a same-company near-exact labeled match, NOT already exact
    exact_labeled = set(norm_text(x) for x in df["data"])
    ST = (XT @ XL.T).toarray().astype(np.float32)
    sm = Tc[:, None] == Lc[None, :]
    ST[~sm] = -1
    tnn = ST.argmax(1); tsim = ST.max(1)
    already_exact = np.array([norm_text(x) in exact_labeled for x in te["data"]])
    print()
    for thr in (0.90, 0.95, 0.97, 0.99):
        cand = (tsim >= thr) & (~already_exact)
        print(f"TEST near-exact (sim>={thr}, same company, NOT exact-dup): {int(cand.sum())} rows")
    print(f"\n(exact dups already overlaid in V18: {int(already_exact.sum())})")


if __name__ == "__main__":
    main()
