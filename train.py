"""Fit four matched LightGBM audit variants on the five prespecified splits."""
import argparse
import ast
import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from prepare import CACHE, DATA, HERE, ID, OUT, PHASE1, SEEDS, cell, literal, split

if (PHASE1 / "runtime_packages").exists():
    sys.path.insert(0, str(PHASE1 / "runtime_packages"))
import lightgbm as lgb

VARIANTS = ["published_style", "crossfit", "safe_ratios", "no_gender"]
# Fixed before testing. Shared across all variants and seeds.
PARAMS = dict(objective="binary", metric="auc", learning_rate=.06, num_leaves=31,
              max_depth=5, min_data_in_leaf=400, min_gain_to_split=.007,
              feature_fraction=.3, lambda_l1=8, lambda_l2=22, max_bin=255,
              num_threads=8, seed=8, force_col_wise=True, deterministic=True, verbosity=-1)
ROUNDS = 500


def threshold(y, score):
    order = np.argsort(-score, kind="stable")
    positives = np.cumsum(y[order], dtype=np.int64)
    negatives = np.arange(1,len(y)+1) - positives
    ends = np.r_[score[order][:-1]!=score[order][1:], True]
    # Maximize TP/P - FP/N exactly. Descending order implements highest-threshold ties.
    utility = (positives * negatives[-1] - negatives * positives[-1])[ends]
    if utility.max() <= 0:
        return np.nextafter(score.max(), np.inf)
    return score[order][ends][np.argmax(utility)]


def encoded_values(codes, labels, fit, apply):
    positive = codes[fit] >= 0
    keys = codes[fit][positive]
    size = int(codes.max())+1
    count = np.bincount(keys,minlength=size)
    total = np.bincount(keys, weights=labels[fit][positive], minlength=size)
    prior = labels[fit].mean()
    weight = expit(count-1)
    lookup = np.full(size+1, prior)
    seen = np.flatnonzero(count)
    lookup[seen] = (1-weight[seen])*prior + weight[seen]*total[seen]/count[seen]
    return lookup[codes[apply]]


def encode(base, cats, y, train, seed, crossfit):
    all_rows = np.arange(len(y))
    folds = [(train[a],train[b]) for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(train,y[train])]
    for col, codes in cats.items():
        vals = encoded_values(codes,y,train,all_rows)
        if crossfit:
            for a,b in folds:
                vals[b] = encoded_values(codes,y,a,b)
        base[:,col] = vals


def refresh_groups(matrix, index, raw, tr):
    for keys, specs in literal(11,"aggregation_recipes"):
        group = raw.iloc[tr].groupby(keys)
        ix = pd.MultiIndex.from_frame(raw[keys]) if len(keys)>1 else raw[keys[0]]
        for field, op in specs:
            col = "_".join(keys+[op.upper(),field])
            value = group[field].agg(op).reindex(ix).to_numpy()
            matrix[:,index[col]] = value
            if op in ["mean","median","max","min"]:
                diff=raw[field].to_numpy()-value
                matrix[:,index[col+"_DIFF"]] = diff
                matrix[:,index[col+"_ABS_DIFF"]] = np.abs(diff)


def mask_external(test_x, names, raw):
    index={c:i for i,c in enumerate(names)}
    ext=raw[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].copy()
    ext["EXT_SOURCE_1"]=np.nan
    test_x[:,index["EXT_SOURCE_1"]]=np.nan
    for c in names:
        if c.endswith(("EXT_SOURCE_1_DIFF","EXT_SOURCE_1_ABS_DIFF")):
            test_x[:,index[c]]=np.nan
    for agg in ["min","max","sum","median","mean"]:
        test_x[:,index["EXT_SOURCES_"+agg.upper()]]=getattr(ext,agg)(axis=1)
    for c in ["EXT_SOURCES_WEIGHTED_SUM","EXT_SOURCES_WEIGHTED_AVG","EXT_SOURCES_PROD"]:
        test_x[:,index[c]]=np.nan


def run(seeds, resume=True):
    paths=sorted((PHASE1/"runs").glob("*/features.pkl"))
    if not paths:
        raise FileNotFoundError("Run run_phase1.py --preprocess to build features.pkl.")
    raw=pd.read_csv(DATA/"application_train.csv")
    ids=raw[ID].to_numpy()
    y=raw.TARGET.to_numpy(dtype="int8")
    with paths[-1].open("rb") as f:
        bundle=pickle.load(f)
    assert np.array_equal(ids,bundle["train_IDs"]) and np.array_equal(y,bundle["y_train"])
    frame=bundle["X_train"]
    del bundle
    names=list(frame.columns)
    index={name:i for i,name in enumerate(names)}
    cats={}
    original=np.empty(frame.shape,dtype="float32",order="F")
    for i,name in enumerate(names):
        if isinstance(frame[name].dtype,pd.CategoricalDtype):
            cats[i]=frame[name].cat.codes.to_numpy(copy=True)
        else:
            original[:,i]=frame[name].to_numpy(dtype="float32")
    del frame
    gc.collect()
    # Reuse the original main-table cleaning rules before refitting reference statistics.
    ns=dict(pd=pd,np=np)
    for i in (8,10):
        exec(cell(i),ns)
    clean,_=ns["preprocess_main"](raw,raw.drop(columns="TARGET").iloc[:0])
    clean=clean.reset_index(drop=True)
    gender=[c for c in names if "CODE_GENDER" in c]
    pd.DataFrame({"removed":gender}).to_csv(OUT/"gender_features.csv",index=False)
    age=pd.cut(-raw.DAYS_BIRTH/365.25,[0,30,45,60,np.inf],right=False,
               labels=["<30","30-44","45-59","60+"])
    attributes=pd.DataFrame({ID:ids,"TARGET":y,"gender":raw.CODE_GENDER,"age":age,
                             "ext_observed":raw.EXT_SOURCE_1.notna()})
    model_dir=HERE/"models"
    model_dir.mkdir(exist_ok=True)
    for seed in seeds:
        tr,va,te=split(y,seed)
        for variant in VARIANTS:
            tag=f"{seed}_{variant}"
            marker=OUT/f"fit_{tag}.json"
            if resume and marker.exists():
                print("Using completed",tag,flush=True)
                continue
            print("Preparing fit",tag,flush=True)
            mat=original.copy(order="F")
            encode(mat,cats,y,tr,seed,variant!="published_style")
            keep=np.ones(len(names),dtype=bool)
            if variant!="published_style":
                refresh_groups(mat,index,clean,tr)
                ordinals=pd.read_pickle(CACHE/f"ordinal_{seed}.pkl")
                for c in ordinals:
                    if c in index:
                        mat[:,index[c]]=ordinals[c]
                # Use the published fixed schema. Treat categories absent from training
                # as unknown; preserve NaN for applicants without history in that table.
                vocab=pd.read_csv(OUT/"history_codebooks.csv")
                for record in vocab.loc[vocab.seed==seed].itertuples():
                    for level in ast.literal_eval(record.excluded):
                        suffix={"bureau":"BUREAU","previous_application":"PREV_APP"}[record.table]
                        flag=f"{record.field}_{level}_({suffix})".replace(" ","_")
                        if flag in index:
                            column=mat[:,index[flag]]
                            assert not np.any(column[tr]>0)
                            column[column>0]=0
            if variant in ["safe_ratios","no_gender"]:
                for suffix in ["BUREAU","PREV_APP","POS_CASH","INSTALL_PAY","CREDIT_CARD"]:
                    safe=pd.read_pickle(CACHE/f"safe_{suffix}.pkl")
                    for c in safe:
                        if c in index:
                            mat[:,index[c]]=safe[c]
                for i in range(len(names)):
                    column=mat[:,i]
                    column[np.isinf(column)]=np.nan
            if variant=="no_gender":
                keep[[index[c] for c in gender]]=False
            features=[c for c,k in zip(names,keep) if k]
            positions=np.flatnonzero(keep)
            def rows(ix):
                return np.ascontiguousarray(mat[np.ix_(ix,positions)])
            train_x=rows(tr)
            dataset=lgb.Dataset(train_x,label=y[tr],feature_name=features,params=PARAMS)
            model=lgb.train(PARAMS,dataset,num_boost_round=ROUNDS)
            del dataset,train_x
            score_va=model.predict(rows(va),num_threads=8)
            cut=float(threshold(y[va],score_va))
            xt=rows(te)
            scores=model.predict(xt,num_threads=8)
            scores_out=attributes.iloc[te].copy()
            scores_out["score"]=scores
            if variant=="safe_ratios":
                if seed==SEEDS[0]:
                    # Native TreeSHAP uses this fitted tree ensemble's training path counts as background.
                    neg=scores_out.loc[scores_out.TARGET==0].sort_values(["score",ID])
                    below=neg.loc[neg.score<cut].sort_values(["score",ID],ascending=[False,True]).iloc[0]
                    above=neg.loc[neg.score>=cut].iloc[0]
                    chosen=[below[ID],above[ID]]
                    row_ix=[int(np.flatnonzero(ids[te]==v)[0]) for v in chosen]
                    contrib=model.predict(xt[row_ix],pred_contrib=True,num_threads=8)
                    assert np.allclose(expit(contrib.sum(axis=1)),scores[row_ix])
                    cases=pd.DataFrame(contrib,columns=features+["base_log_odds"])
                    cases.insert(0,ID,chosen)
                    cases.insert(1,"score",scores[row_ix])
                    cases.insert(2,"threshold_log_odds",logit(cut))
                    cases.to_csv(OUT/"case_shap.csv",index=False)
                    trace_ix=int(np.flatnonzero(raw.iloc[te].EXT_SOURCE_1.notna() & (mat[te,index["COUNT_BUREAU_LOANS_(BUREAU)"]]>0) & (mat[te,index["MONTHS_BALANCE_SIZE_BY_LOAN_MEAN_(BUREAU_BALANCE)"]]>0))[0])
                    trace=dict(zip(features,xt[trace_ix].astype(float)))
                    trace.update(SK_ID_CURR=int(ids[te[trace_ix]]),score=float(scores[trace_ix]),threshold=cut)
                    pd.Series(trace).to_csv(OUT/"trace_features.csv",header=["value"])
                mask_external(xt,features,raw.iloc[te])
                masked=model.predict(xt,num_threads=8)
                absent=~scores_out.ext_observed.to_numpy()
                assert np.allclose(masked[absent],scores[absent],rtol=0,atol=1e-12)
                scores_out["masked_score"]=masked
            scores_out.to_csv(OUT/f"test_{tag}.csv.gz",index=False,compression={"method":"gzip","compresslevel":1})
            pd.DataFrame({ID:ids[va],"TARGET":y[va],"score":score_va}).to_csv(
                OUT/f"valid_{tag}.csv.gz",index=False,compression={"method":"gzip","compresslevel":1})
            model.save_model(str(model_dir/f"{tag}.txt"))
            metadata=dict(seed=seed,variant=variant,threshold=cut,n_train=len(tr),n_valid=len(va),
                          n_test=len(te),features=len(features),rounds=ROUNDS,params=PARAMS,
                          train_positive=int(y[tr].sum()),valid_positive=int(y[va].sum()),test_positive=int(y[te].sum()))
            tmp=marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(metadata,indent=2))
            tmp.replace(marker)
            del mat,model,xt
            gc.collect()
            print("Completed",tag,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS,choices=SEEDS)
    parser.add_argument("--refit",action="store_true")
    args=parser.parse_args()
    run(args.seeds,resume=not args.refit)

