"""How well does 'max future year mentioned vs report year' predict the timeline label?"""
import re

import pandas as pd

from esg.data_utils import load_labeled

YEAR = re.compile(r"(20[2-6]\d)")
ROC_YEAR = re.compile(r"(1[1-4]\d)\s*年")  # ROC calendar (e.g. 114年 = 2025)


def report_year(url: str) -> int:
    m = YEAR.search(str(url))
    return int(m.group(1)) if m else 2024


def years_in(text: str) -> list:
    ys = [int(y) for y in YEAR.findall(text)]
    ys += [int(y) + 1911 for y in ROC_YEAR.findall(text)]
    return [y for y in ys if 2015 <= y <= 2070]


def rule_label(text: str, ry: int):
    ys = years_in(text)
    future = [y for y in ys if y > ry]
    if not future:
        return None
    h = max(future) - ry
    if h <= 2:
        return "within_2_years"
    if h <= 5:
        return "between_2_and_5_years"
    return "more_than_5_years"


def main():
    df = load_labeled()
    yes = df[df.promise_status == "Yes"].copy()
    yes["ry"] = yes.pdf_url.map(report_year)
    yes["rule"] = [rule_label(t, r) for t, r in zip(yes["data"], yes["ry"])]

    print("rows with promise=Yes:", len(yes))
    print("rule fires on:", yes["rule"].notna().sum())
    fired = yes[yes["rule"].notna()]
    ct = pd.crosstab(fired["verification_timeline"], fired["rule"])
    print("\ntruth (rows) x rule (cols):")
    print(ct)
    acc = (fired["rule"] == fired["verification_timeline"]).mean()
    print(f"\nrule accuracy where it fires: {acc:.3f}")

    for cls in ["within_2_years", "more_than_5_years", "between_2_and_5_years"]:
        sub = yes[yes.verification_timeline == cls]
        hit = (sub["rule"] == cls).sum()
        print(f"{cls}: {hit}/{len(sub)} captured by rule")

    print("\n-- where rule says within_2_years, truth distribution:")
    print(fired[fired["rule"] == "within_2_years"].verification_timeline.value_counts().to_dict())


if __name__ == "__main__":
    main()
