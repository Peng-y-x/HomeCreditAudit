"""Regenerate all held-out audit tables and figures from the saved scores."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

from prepare import HERE, ID, OUT, SEEDS, split
from train import VARIANTS, threshold

from fairlearn.metrics import MetricFrame

GROUPS={"gender":["F","M","XNA"],"age":["<30","30-44","45-59","60+"],
        "ext_observed":[True,False]}
COMPARISONS=[("gender","M","F"),("age","<30","45-59"),("age","30-44","45-59"),
             ("age","60+","45-59")]
RATES=["fpr","fnr","approval"]
PRIMARY="safe_ratios"


def div(a,b):
    return a/b if b else np.nan


def counts(y,p):
    return dict(zip(["tn","fp","fn","tp"],confusion_matrix(y,p,labels=[0,1]).ravel()))


def rates(d):
    tn,fp,fn,tp=(d[k] for k in ["tn","fp","fn","tp"])
    n=tn+fp+fn+tp
    return dict(n=n,negative=tn+fp,positive=tp+fn,approved=tn+fn,prevalence=div(tp+fn,n),
                fpr=div(fp,tn+fp),fnr=div(fn,tp+fn),approval=div(tn+fn,n),
                accuracy=div(tp+tn,n),precision=div(tp,tp+fp))


def rows_by_group(df):
    yield "overall","all",df
    for dim,groups in GROUPS.items():
        for group in groups:
            yield dim,str(group),df.loc[df[dim]==group]


def metric_rows(df,cut):
    records=[]
    for dim,group,g in rows_by_group(df):
        y=g.TARGET.to_numpy()
        d=counts(y,g.score.to_numpy()>=cut) if len(g) else dict.fromkeys(["tn","fp","fn","tp"],0)
        records.append(dict(dimension=dim,group=group,**d,**rates(d),
                            auc=roc_auc_score(y,g.score) if len(np.unique(y))==2 else np.nan,
                            brier=brier_score_loss(y,g.score,labels=[0,1]) if len(y) else np.nan))
    # Independently reconstruct each reported group rate from a real Fairlearn MetricFrame.
    metrics={k:(lambda y,p,metric=k: rates(counts(y,p))[metric]) for k in RATES}
    for dim in ["gender","age"]:
        mf=MetricFrame(metrics=metrics,y_true=df.TARGET,y_pred=df.score>=cut,sensitive_features=df[dim])
        direct=pd.DataFrame([r for r in records if r["dimension"]==dim]).set_index("group")
        np.testing.assert_allclose(direct.loc[mf.by_group.index,RATES],mf.by_group[RATES].astype(float),equal_nan=True)
    return records


def gaps(metrics):
    by={(r["dimension"],r["group"]):r for r in metrics}
    return [dict(dimension=dim,group=g,reference=ref,
                 **{m:100*(by[dim,g][m]-by[dim,ref][m]) for m in RATES})
            for dim,g,ref in COMPARISONS]


def boot(df,cut):
    # The joint multinomial is exactly the cell counts of n applicant draws with replacement.
    tab=df.assign(rejected=df.score>=cut).groupby(["gender","age","TARGET","rejected"]).size().reset_index(name="n")
    orig=tab.n.to_numpy()
    samples=np.random.default_rng(11000).multinomial(len(df),orig/len(df),size=1000)
    def get(dim,group,weights):
        select=tab[dim]==group
        y=tab.TARGET.to_numpy()
        p=tab.rejected.to_numpy()
        cells={(i,j):weights[:,select & (y==i) & (p==j)].sum(axis=1) for i in (0,1) for j in (False,True)}
        tn,fp,fn,tp=[cells[k] for k in [(0,False),(0,True),(1,False),(1,True)]]
        return dict(fpr=fp/(fp+tn),fnr=fn/(fn+tp),approval=(tn+fn)/(tn+fp+fn+tp))
    result=[]
    for dim,g,ref in COMPARISONS:
        for metric in RATES:
            obs=100*(get(dim,g,orig[None,:])[metric]-get(dim,ref,orig[None,:])[metric])[0]
            vals=100*(get(dim,g,samples)[metric]-get(dim,ref,samples)[metric])
            lo,hi=np.quantile(vals,[.025,.975])
            result.append(dict(dimension=dim,group=g,reference=ref,metric=metric,
                               point_pp=obs,lo_pp=lo,hi_pp=hi,replicates=len(vals)))
    return result


def calibration(df,valid):
    edges=np.unique(np.quantile(valid,np.arange(1,10)/10))
    edges=np.r_[-np.inf,edges,np.inf]
    bins=pd.cut(df.score,edges,labels=False,include_lowest=True)
    records=[]
    for dim,name,g in rows_by_group(df.assign(bin=bins)):
        for i in range(len(edges)-1):
            sub=g.loc[g.bin==i]
            records.append(dict(dimension=dim,group=name,bin=i+1,left=edges[i],right=edges[i+1],n=len(sub),
                                positive=int(sub.TARGET.sum()),mean_risk=sub.score.mean(),observed=sub.TARGET.mean()))
    return records


def sensitivity(df,valid,cut):
    lo,hi=np.quantile(valid,[.05,.95])
    points=np.unique(np.r_[np.linspace(lo,hi,41),cut])
    out=[]
    for t in points:
        group_rows=[]
        for dim,name,sub in rows_by_group(df):
            if dim not in ["gender","age"] or name=="XNA":
                continue
            d=counts(sub.TARGET,sub.score>=t)
            group_rows.append(dict(dimension=dim,group=name,**rates(d)))
        out.extend(dict(threshold=t,selected=bool(t==cut),**r) for r in gaps(group_rows))
    return out


def review(df):
    k=len(df)//10
    selected=df.sort_values(["score",ID],ascending=[False,True]).iloc[:k]
    hit=int(selected.TARGET.sum())
    return dict(k=k,n=len(df),positive=int(df.TARGET.sum()),hits=hit,precision=hit/k,
                recall=hit/df.TARGET.sum(),lift=(hit/k)/df.TARGET.mean())


def masking(df,cut):
    eligible=df.ext_observed & df.TARGET.eq(0) & df.score.lt(cut)
    crossing=eligible & df.masked_score.ge(cut)
    for dim,group,g in rows_by_group(df):
        den=int(eligible.loc[g.index].sum())
        num=int(crossing.loc[g.index].sum())
        yield dict(dimension=dim,group=group,crossed=num,eligible=den,rate=div(num,den))


def matched_volume(seeds):
    """Supplementary comparison, fixing validation review volume across the two models."""
    rows=[]
    for seed in seeds:
        target=None
        for variant in [PRIMARY,"no_gender"]:
            tag=f"{seed}_{variant}"
            v=pd.read_csv(OUT/f"valid_{tag}.csv.gz",float_precision="round_trip")
            t=pd.read_csv(OUT/f"test_{tag}.csv.gz",float_precision="round_trip")
            if target is None:
                cut=json.loads((OUT/f"fit_{tag}.json").read_text())["threshold"]
                target=int((v.score>=cut).sum())
            else:
                # Choose the feasible validation count closest to the reference workload.
                cutoffs,frequency=np.unique(v.score,return_counts=True)
                cutoffs=np.r_[np.nextafter(cutoffs[-1],np.inf),cutoffs[::-1]]
                totals=np.r_[0,np.cumsum(frequency[::-1])]
                cut=cutoffs[np.argmin(abs(totals-target))]
            r=metric_rows(t,cut)
            gp=gaps(r)
            gender_rates={row["group"]:row["fpr"] for row in r if row["dimension"]=="gender"}
            rows.append(dict(seed=seed,variant=variant,threshold=cut,validation_target=target,
                             validation_rejected=int((v.score>=cut).sum()),test_approval=r[0]["approval"],
                             test_fpr=r[0]["fpr"],test_fnr=r[0]["fnr"],gender_fpr_gap_pp=gp[0]["fpr"],
                             fpr_F=gender_rates["F"],fpr_M=gender_rates["M"],
                             under30_fpr_gap_pp=gp[1]["fpr"]))
    pd.DataFrame(rows).to_csv(OUT/"matched_validation_volume.csv",index=False)


def analyze(seeds=SEEDS):
    out={n:[] for n in ["metrics","gaps_pp","capacity","masking","calibration","sensitivity_pp","bootstrap_pp","splits"]}
    for seed in seeds:
        part=pd.read_csv(OUT/f"partition_{seed}.csv.gz")
        assert part[ID].is_unique
        for subset,ix in zip(["train","valid","test"],split(part.TARGET.to_numpy(),seed)):
            assert set(part.iloc[ix][ID])==set(part.loc[part.partition==subset,ID])
        for variant in VARIANTS:
            tag=f"{seed}_{variant}"
            meta=json.loads((OUT/f"fit_{tag}.json").read_text())
            header=dict(seed=seed,variant=variant)
            out["splits"].append({k:v for k,v in meta.items() if k!="params"})
            df=pd.read_csv(OUT/f"test_{tag}.csv.gz",float_precision="round_trip")
            valid=pd.read_csv(OUT/f"valid_{tag}.csv.gz",float_precision="round_trip")
            for g,role in [(valid,"valid"),(df,"test")]:
                check=part.loc[part.partition==role].set_index(ID).TARGET.sort_index()
                pd.testing.assert_series_equal(g.set_index(ID).TARGET.sort_index(),check)
                assert g.score.between(0,1).all()
            cut=meta["threshold"]
            assert cut==threshold(valid.TARGET.to_numpy(),valid.score.to_numpy())
            rows=metric_rows(df,cut)
            outputs=dict(metrics=rows,gaps_pp=gaps(rows),capacity=[review(df)])
            if variant==PRIMARY:
                assert df.masked_score.between(0,1).all()
                outputs.update(masking=list(masking(df,cut)),calibration=calibration(df,valid.score),
                               sensitivity_pp=sensitivity(df,valid.score,cut))
                if seed==SEEDS[0]:
                    outputs["bootstrap_pp"]=boot(df,cut)
            for name,items in outputs.items():
                out[name].extend(dict(**header,**r) for r in items)
        print("Verified held-out scores and calculated outcomes for",seed,flush=True)
    for name,items in out.items():
        pd.DataFrame(items).to_csv(OUT/(name+".csv"),index=False)
    m=pd.DataFrame(out["metrics"])
    gap=pd.DataFrame(out["gaps_pp"])
    m.groupby(["variant","dimension","group"])[RATES+["auc","brier"]].agg(["mean","min","max"]).to_csv(OUT/"five_split_summary.csv")
    pairs=[]
    for left,right in zip(VARIANTS,VARIANTS[1:]):
        for source,keys,measures,units in [(m,["seed","dimension","group"],["auc","fpr","fnr","approval"],"group"),
                                           (gap,["seed","dimension","group","reference"],RATES,"gap")]:
            a=source.loc[source.variant==left].set_index(keys)
            b=source.loc[source.variant==right].set_index(keys)
            for metric in measures:
                delta=b[metric]-a[metric]
                if units=="group" and metric!="auc":
                    delta=100*delta
                for row in delta.rename("change").reset_index().to_dict("records"):
                    pairs.append(dict(before=left,after=right,kind=units,metric=metric,unit="AUC" if metric=="auc" else "pp",**row))
    pd.DataFrame(pairs).to_csv(OUT/"paired_changes.csv",index=False)
    matched_volume(seeds)
    plot(out)


def plot(out):
    dest=HERE/"figures"
    dest.mkdir(exist_ok=True)
    colors=["#087b77","#bc551f","#395e9c","#805b94"]
    plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,
                         "savefig.bbox":"tight","figure.dpi":130})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(dest/(name+".png"),dpi=210)
        plt.close(fig)
    gap=pd.DataFrame(out["gaps_pp"])
    fig,ax=plt.subplots(figsize=(7.6,3.7))
    names=[]
    for k,(dim,g,ref) in enumerate(COMPARISONS):
        names.append(f"{g} minus {ref}")
        for j,(variant,col) in enumerate([(PRIMARY,colors[0]),("no_gender",colors[1])]):
            vals=gap.loc[(gap.variant==variant)&(gap.dimension==dim)&(gap.group==g),"fpr"]
            pos=k+(j-.5)*.25
            ax.scatter(pos+np.linspace(-.045,.045,len(vals)),vals,s=23,color=col,alpha=.5)
            ax.plot([pos-.08,pos+.08],[vals.mean()]*2,lw=3,color=col,label=(["All inputs","Gender inputs removed"][j] if k==0 else None))
    ax.axhline(0,color=".55",lw=.8)
    ax.set(xticks=range(4),xticklabels=names,ylabel="False-positive rate gap (pp)",title="Simulated rejection among applicants without recorded difficulty")
    ax.legend();save(fig,"fpr_gaps")
    sens=pd.DataFrame(out["sensitivity_pp"])
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    for ax,(dim,g,ref) in zip(axes,[COMPARISONS[0],COMPARISONS[1]]):
        data=sens.loc[(sens.dimension==dim)&(sens.group==g)]
        for i,(seed,rows) in enumerate(data.groupby("seed")):
            ax.plot(rows.threshold,rows.fpr,color=colors[0],alpha=.55,lw=1.2)
            dot=rows.loc[rows.selected]
            ax.scatter(dot.threshold,dot.fpr,color=colors[1],s=25,label="Selected threshold" if i==0 else None)
        ax.axhline(0,color=".55",lw=.8)
        ax.set(title=f"{g} minus {ref}",xlabel="Common risk threshold");ax.legend(fontsize=8)
    axes[0].set_ylabel("False-positive rate gap (pp)")
    save(fig,"threshold_sensitivity")
    cal=pd.DataFrame(out["calibration"])
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True,sharey=True)
    for ax,dim in zip(axes,["gender","age"]):
        for i,g in enumerate(GROUPS[dim]):
            if g=="XNA":continue
            a=cal.loc[(cal.seed==SEEDS[0])&(cal.dimension==dim)&(cal.group==g)&(cal.n>0)]
            ax.plot(a.mean_risk,a.observed,"o-",ms=3.5,color=colors[i],label=g)
        ax.plot([0,.4],[0,.4],"--",color=".45",lw=1,label="Perfect calibration")
        ax.set(xlabel="Mean risk score",title="Recorded gender" if dim=="gender" else "Age in years");ax.legend(fontsize=8)
    axes[0].set_ylabel("Observed difficulty rate")
    fig.suptitle("Reliability by validation-score decile · first held-out split")
    save(fig,"calibration")
    stress=pd.DataFrame(out["masking"])
    fig,ax=plt.subplots(figsize=(7.4,3.4))
    labels=["all","F","M","<30","30-44","45-59","60+"]
    values=stress.groupby("group").rate.agg(["mean","min","max"]).loc[labels]*100
    ax.bar(labels,values["mean"],color=[colors[0]]+[colors[2]]*2+[colors[3]]*4,width=.65)
    ax.errorbar(np.arange(len(labels)),values["mean"],yerr=[values["mean"]-values["min"],values["max"]-values["mean"]],fmt="none",ecolor="#252525",capsize=3)
    ax.set(ylabel="Crossed into rejection (%)",title="Withholding an observed external score from initially approved negatives")
    save(fig,"masking")


if __name__=="__main__":
    analyze()

