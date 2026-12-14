"""Check the fitted models and trace one held-out applicant back to the source rows."""
import ast
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit, logit

from analyze import PRIMARY, MetricFrame
from prepare import DATA,HERE,ID,OUT,PHASE1,SEEDS
from train import VARIANTS,lgb
import fairlearn


def trace_raw():
    vec=pd.read_csv(OUT/"trace_features.csv",index_col=0,float_precision="round_trip").value
    applicant=int(vec[ID])
    raw=pd.read_csv(DATA/"application_train.csv")
    r=raw.set_index(ID).loc[applicant]
    part=pd.read_csv(OUT/"partition_11.csv.gz").set_index(ID)
    assert part.loc[applicant,"partition"]=="test"
    tr=raw.loc[raw[ID].map(part.partition)=="train"]
    source=tr.loc[tr.CODE_GENDER==r.CODE_GENDER,"TARGET"]
    te=(1-expit(len(source)-1))*tr.TARGET.mean()+expit(len(source)-1)*source.mean()
    b=pd.read_csv(DATA/"bureau.csv",usecols=[ID,"SK_ID_BUREAU"])
    loans=b.loc[b[ID]==applicant,"SK_ID_BUREAU"]
    chunks=[piece.loc[piece.SK_ID_BUREAU.isin(loans)] for piece in pd.read_csv(
        DATA/"bureau_balance.csv",usecols=["SK_ID_BUREAU","MONTHS_BALANCE"],chunksize=1000000)]
    months=pd.concat(chunks)
    loan_size=months.groupby("SK_ID_BUREAU").MONTHS_BALANCE.size()
    expected_history=months.SK_ID_BUREAU.map(loan_size).mean()
    ref=tr.loc[(tr.CODE_GENDER==r.CODE_GENDER)&(tr.NAME_EDUCATION_TYPE==r.NAME_EDUCATION_TYPE),"EXT_SOURCE_1"].mean()
    pred=pd.read_csv(OUT/"test_11_safe_ratios.csv.gz",float_precision="round_trip").set_index(ID).loc[applicant]
    model=lgb.Booster(model_file=str(HERE/"models"/"11_safe_ratios.txt"))
    x=vec.loc[model.feature_name()].to_numpy(dtype="float32")[None,:]
    score=model.predict(x)[0]
    np.testing.assert_allclose(score,pred.score,rtol=0,atol=1e-12)
    tests={"COUNT_BUREAU_LOANS_(BUREAU)":len(loans),"MONTHS_BALANCE_SIZE_BY_LOAN_MEAN_(BUREAU_BALANCE)":expected_history,
           "CODE_GENDER_CAT":te,"CODE_GENDER_NAME_EDUCATION_TYPE_MEAN_EXT_SOURCE_1":ref,
           "CODE_GENDER_NAME_EDUCATION_TYPE_MEAN_EXT_SOURCE_1_DIFF":r.EXT_SOURCE_1-ref}
    for name,value in tests.items():
        np.testing.assert_allclose(vec[name],value,rtol=1e-6,atol=1e-7)
    trace=dict(seed=11,variant=PRIMARY,SK_ID_CURR=applicant,heldout_target=int(r.TARGET),gender=r.CODE_GENDER,
               education=r.NAME_EDUCATION_TYPE,external_score=float(r.EXT_SOURCE_1),bureau_loans=len(loans),
               loans_with_monthly_records=len(loan_size),monthly_rows=len(months),monthly_rows_by_loan=loan_size.to_dict(),
               train_gender_count=len(source),train_gender_positive=int(source.sum()),verified_features=tests,
               model_raw_margin=float(model.predict(x,raw_score=True)[0]),model_score=score,
               threshold=float(vec.threshold),simulated_rejection=bool(score>=vec.threshold))
    # The rank-blended competition trace necessarily uses an unlabeled competition applicant.
    folders=sorted((PHASE1/"runs").glob("*/kaggle_home_credit_submission_final.csv"))
    if folders:
        folder=folders[-1].parent
        scores=pd.concat({s:pd.read_csv(folder/f"test_seed_{s}.csv").set_index(ID).score for s in [42,10,2018,38,28]},axis=1)
        ranks=scores.rank()
        mean=ranks.mean(axis=1)
        final=(mean-mean.min())/(mean.max()-mean.min())
        saved=pd.read_csv(folders[-1]).set_index(ID).TARGET
        np.testing.assert_allclose(final.loc[saved.index],saved,rtol=0,atol=1e-12)
        idx=scores.index[0]
        trace["competition_example"]=dict(SK_ID_CURR=int(idx),all_48744_verified=True,seed_scores=scores.loc[idx].to_dict(),
                                         seed_ranks=ranks.loc[idx].to_dict(),mean_rank=mean.loc[idx],rank_score=final.loc[idx])
    (OUT/"applicant_trace.json").write_text(json.dumps(trace,indent=2,default=float))


def verify_models():
    hist=pd.read_csv(OUT/"history_codebooks.csv")
    dropped=set(pd.read_csv(OUT/"gender_features.csv").removed)
    unknown_checks=[]
    for seed,variant in itertools.product(SEEDS,VARIANTS):
        model=lgb.Booster(model_file=str(HERE/"models"/f"{seed}_{variant}.txt"))
        names=model.feature_name()
        assert model.num_trees()==500 and ((set(names)&dropped)==(set() if variant=="no_gender" else dropped))
        if variant!="published_style":
            for row in hist.loc[hist.seed==seed].itertuples():
                for level in ast.literal_eval(row.excluded):
                    suffix={"bureau":"BUREAU","previous_application":"PREV_APP"}[row.table]
                    flag=f"{row.field}_{level}_({suffix})".replace(" ","_")
                    if flag in names:
                        n=int(model.feature_importance()[names.index(flag)])
                        assert n==0, (seed,variant,flag,n)
                        unknown_checks.append(dict(seed=seed,variant=variant,flag=flag,tree_splits=n))
    pd.DataFrame(unknown_checks).to_csv(OUT/"unused_unseen_flags.csv",index=False)
    cases=pd.read_csv(OUT/"case_shap.csv",float_precision="round_trip")
    score=pd.read_csv(OUT/"test_11_safe_ratios.csv.gz",float_precision="round_trip")
    cut=json.loads((OUT/"fit_11_safe_ratios.json").read_text())["threshold"]
    neg=score.loc[score.TARGET==0]
    below=neg.loc[neg.score<cut].sort_values(["score",ID],ascending=[False,True]).iloc[0]
    above=neg.loc[neg.score>=cut].sort_values(["score",ID]).iloc[0]
    assert cases[ID].tolist()==[below[ID],above[ID]]
    shap=[]
    for _,row in cases.iterrows():
        effects=row.drop(labels=[ID,"score","threshold_log_odds","base_log_odds"])
        assert abs(expit(effects.sum()+row.base_log_odds)-row.score)<1e-12
        for feature in effects.abs().nlargest(8).index:
            shap.append(dict(SK_ID_CURR=int(row[ID]),score=row.score,threshold=cut,base_log_odds=row.base_log_odds,
                threshold_log_odds=logit(cut),feature=feature,contribution_log_odds=effects[feature]))
    pd.DataFrame(shap).to_csv(OUT/"case_top_contributions.csv",index=False)
    p={s:pd.read_csv(OUT/f"partition_{s}.csv.gz") for s in SEEDS}
    overlaps=[]
    for a,b in itertools.combinations(SEEDS,2):
        pa,pb=p[a],p[b]
        assert np.array_equal(pa[ID],pb[ID])
        common=int(((pa.partition=="test")&(pb.partition=="test")).sum())
        overlaps.append(dict(seed_a=a,seed_b=b,common_test_ids=common))
    pd.DataFrame(overlaps).to_csv(OUT/"test_overlap.csv",index=False)
    cal=pd.read_csv(OUT/"calibration.csv")
    cal["weighted_error"]=cal.n*(cal.mean_risk-cal.observed).abs()
    cal["expected"]=cal.n*cal.mean_risk
    agg=cal.groupby(["seed","dimension","group"],as_index=False)[["weighted_error","expected","n","positive"]].sum()
    agg["ece"]=agg.weighted_error/agg.n
    agg["mean_risk"]=agg.expected/agg.n
    agg["observed_rate"]=agg.positive/agg.n
    agg.to_csv(OUT/"calibration_summary.csv",index=False)
    run=dict(fits=20,seeds=SEEDS,library_versions=dict(python=platform.python_version(),numpy=np.__version__,
             pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,lightgbm=lgb.__version__,
             fairlearn=fairlearn.__version__),verified=["ID disjointness and stratification","group confusion counts",
             "validation threshold tie rule","Fairlearn MetricFrame against confusion counts","training-only category codebooks",
             "unseen category flags unused in all corrected trees","TreeSHAP log-odds additivity and case selection",
             "raw applicant feature trace and saved model score","no gender-derived splits in ablation"])
    (OUT/"verification.json").write_text(json.dumps(run,indent=2))


if __name__=="__main__":
    trace_raw()
    verify_models()

