"""Fast smoke test: exercise the full distill path once (1 config, 1 fold, 1 seed,
1 epoch) to catch runtime bugs before the long run. Run: python -m esg._smoke_distill"""
import numpy as np

import esg.build_distill as bd
from esg.build_v13 import BASE_EV, BASE_PR, build_pred, parts
from esg.build_v18_committee import committee_flip, load_lab
from esg.data_utils import load_labeled, load_split
from esg.encoder_lib import class_weights
from esg.exp_evno import feat_score

bd.EPOCHS = 1


def main():
    df = load_labeled().reset_index(drop=True)
    te = load_split("test")
    fold = np.load(f"runs/{bd.BLEND[0]}.npz")["fold"]
    P = parts(df, "oof"); fsc = feat_score(df["data"])
    son, hai = load_lab("llm_fewshot_oof_sonnet.json"), load_lab("llm_fewshot_oof_haiku.json")
    v12 = build_pred(df["id"], P, fsc, BASE_EV, BASE_PR).reset_index(drop=True)
    v18, _, _ = committee_flip(v12, df["id"].tolist(), P[4], P[6], son, hai, do_pro=False, do_ev=True)
    v18 = v18.reset_index(drop=True)
    ev_soft, q_soft = bd.teacher_dists(df, "oof", v18["evidence_status"].tolist(),
                                       v12["evidence_quality"].tolist())
    print("teacher ev dist sums ok:", np.allclose(ev_soft.sum(1), 1, atol=1e-4),
          "argmax==v18:", (bd.np.array(bd.EV_CLASSES)[ev_soft.argmax(1)]
                           == v18["evidence_status"].to_numpy()).mean())
    print("teacher q dist sums ok:", np.allclose(q_soft.sum(1), 1, atol=1e-4),
          "argmax==v12:", (bd.np.array(bd.Q_CLASSES)[q_soft.argmax(1)]
                           == v12["evidence_quality"].to_numpy()).mean())
    ev_y = np.array([bd.EV_CLASSES.index(x) for x in df["evidence_status"]])
    q_y = np.array([bd.Q_CLASSES.index(x) for x in df["evidence_quality"]])
    texts = df["data"].tolist()
    tr = np.where(fold != 0)[0]; va = np.where(fold == 0)[0]
    ev_w = class_weights(ev_y[tr], len(bd.EV_CLASSES))
    q_w = class_weights(q_y[tr], len(bd.Q_CLASSES))
    model, tok = bd.train_student([texts[i] for i in tr], ev_y[tr], q_y[tr],
                                  ev_soft[tr], q_soft[tr], ev_w, q_w, 0.5, 1.5, 42)
    ep, qp = bd.predict(model, tok, [texts[i] for i in va])
    tep, tqp = bd.predict(model, tok, te["data"].tolist()[:64])
    print(f"OK ev_oof {ep.shape} sum1={np.allclose(ep.sum(1),1,atol=1e-3)} "
          f"q_oof {qp.shape} te {tep.shape}/{tqp.shape}")
    print("SMOKE PASS")


if __name__ == "__main__":
    main()
