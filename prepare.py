"""Prepare split-safe overrides to Dellinger's pinned Phase 1 feature checkpoint."""
import ast
import gc
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
PHASE1 = Path(os.environ.get("HOME_CREDIT_PHASE1", HERE))
DATA = Path(os.environ.get("HOME_CREDIT_DATA", PHASE1 / "data"))
CACHE = HERE / ".cache"
OUT = HERE / "results"
NB = PHASE1 / "phase1_baseline.ipynb"
SEEDS = [11, 23, 37, 51, 71]
ID = "SK_ID_CURR"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def cell(i):
    return "".join(json.loads(NB.read_text(encoding="utf8"))["cells"][i]["source"])


def literal(i, name):
    for node in ast.walk(ast.parse(cell(i))):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def split(y, seed):
    train, rest = train_test_split(np.arange(len(y)), test_size=.4, stratify=y, random_state=seed)
    valid, test = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed)
    assert np.array_equal(np.sort(np.r_[train, valid, test]), np.arange(len(y)))
    return train, valid, test


def safe_name(s):
    return re.sub(r'[\[\]{}":,]', '_', s.replace(" ", "_"))


class SafeDivide(ast.NodeTransformer):
    """Replace each upstream division with the same division after zero masking."""
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            return ast.copy_location(ast.Call(ast.Name("divide", ast.Load()), [node.left, node.right], []), node)
        return node


def prepare():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA / "application_train.csv", usecols=[ID, "TARGET"])
    ids = raw[ID]
    seeds = {s: ids.iloc[split(raw.TARGET.to_numpy(), s)[0]] for s in SEEDS}
    for s in SEEDS:
        part = np.empty(len(raw), dtype="U5")
        for lab, ix in zip(["train", "valid", "test"], split(raw.TARGET.to_numpy(), s)):
            part[ix] = lab
        raw.assign(partition=part).to_csv(OUT / f"partition_{s}.csv.gz", index=False)

    counts = []
    def divide(a, b):
        if isinstance(b, pd.Series):
            counts.append(dict(table=table, expression=stage["expression"], denominator=b.name,
                               rows=len(b), zero=int((b == 0).sum()), missing=int(b.isna().sum())))
            b = b.mask(b == 0)
        return a / b

    # Keep original feature names and recipes; record the source expression for each division.
    stage = {"expression": ""}
    def logged_divide(a,b,expr):
        stage["expression"] = expr
        return divide(a,b)
    class LoggedDivide(SafeDivide):
        def visit_BinOp(self,node):
            expr = ast.unparse(node)
            result = super().visit_BinOp(node)
            if isinstance(result, ast.Call) and isinstance(result.func,ast.Name) and result.func.id == "divide":
                result.args.append(ast.Constant(expr))
            return result

    ns = dict(np=np, pd=pd, gc=gc, divide=logged_divide)
    for i in [8,10,11,13,15,16,18,19,21,23,25]:
        tree = ast.fix_missing_locations(LoggedDivide().visit(ast.parse(cell(i))))
        exec(compile(tree, f"phase1_cell_{i}", "exec"), ns)
    specs = [
        ("bureau","BUREAU","bureau",literal(13,"bureau_cat_feats")),
        ("previous_application","PREV_APP","previous_application",literal(19,"cat_feats")),
        ("POS_CASH_balance","POS_CASH","pos_cash_balance",["NAME_CONTRACT_STATUS"]),
        ("installments_payments","INSTALL_PAY","installments_payments",[]),
        ("credit_card_balance","CREDIT_CARD","credit_card_balance",["NAME_CONTRACT_STATUS"]),
    ]
    vocab, corrections = [], {s:{} for s in SEEDS}
    for table, suffix, fname, cats in specs:
        print("Preparing", table, flush=True)
        tab = pd.read_csv(DATA / (table+".csv"))
        if table=="previous_application":
            tab = ns["preprocess_previous_application"](tab)
        elif cats:
            tab = ns["replace_XNA_XAP"](tab)
        for cat in cats:
            original = pd.Categorical(tab[cat])
            for s, tr_ids in seeds.items():
                # One pass per field; compare the actual sorted codebooks.
                levels = sorted(tab.loc[tab[ID].isin(tr_ids),cat].dropna().unique())
                unseen = set(original.categories)-set(levels)
                vocab.append(dict(seed=s, table=table,field=cat, train_levels=len(levels),excluded=str(sorted(unseen))))
                if unseen:
                    codes = pd.Categorical(tab[cat].where(tab[cat].isin(levels)), categories=levels).codes
                    agg = pd.Series(codes).groupby(tab[ID]).mean()
                    corrections[s][f"{cat}_MEAN_({suffix})"] = ids.map(agg).to_numpy(dtype="float32")
        # No labels enter these per-applicant computations. Keep only the ratio-dependent columns.
        eng = ns["engineer_"+fname+"_features"](ids.to_frame(),tab)
        keep = [c for c in eng if any(k in c for k in ["RATIO_","PCTG_PAYMENT","DIFF_AMT_TOTAL_RECEIVABLE_AMT_PAYMENT_TOTAL_CURRENT"])]
        safe = eng[keep].astype("float32")
        safe.columns = [safe_name(c) for c in keep]
        safe.to_pickle(CACHE / f"safe_{suffix}.pkl")
        del eng, safe, tab
        gc.collect()
    # STATUS order affects three bureau_balance aggregates. Prove it on linked history rows.
    table="bureau_balance"
    link=pd.read_csv(DATA/"bureau.csv",usecols=[ID,"SK_ID_BUREAU"]).set_index("SK_ID_BUREAU")[ID]
    membership={s:set() for s in SEEDS}
    pool=set()
    for chunk in pd.read_csv(DATA/"bureau_balance.csv",usecols=["STATUS","SK_ID_BUREAU"],chunksize=1000000):
        borrower=chunk.SK_ID_BUREAU.map(link)
        pool.update(chunk.loc[borrower.notna(),"STATUS"].dropna().unique())
        for s,tr_ids in seeds.items():
            membership[s].update(chunk.loc[borrower.isin(tr_ids),"STATUS"].dropna().unique())
    for s,levels in membership.items():
        assert pool==levels, "Rebuild bureau balance status summaries under the split's codebook"
        vocab.append(dict(seed=s,table=table,field="STATUS",train_levels=len(levels),excluded="[]"))
        pd.DataFrame(corrections[s],index=raw.index).to_pickle(CACHE/f"ordinal_{s}.pkl")
    # Audit main-table ratios as well, including 0/0 (which is already NaN in the checkpoint).
    table="application"
    main=pd.read_csv(DATA/"application_train.csv")
    clean,_=ns["preprocess_main"](main, main.drop(columns="TARGET").iloc[:0])
    ns["engineer_main_features"](clean)
    pd.DataFrame(counts).to_csv(OUT/"zero_denominators.csv", index=False)
    pd.DataFrame(vocab).to_csv(OUT/"history_codebooks.csv", index=False)
    print("Prepared all split and ratio overrides.",flush=True)


if __name__=="__main__":
    prepare()

