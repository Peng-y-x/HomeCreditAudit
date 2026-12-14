"""Draw the three presentation PNGs from aggregate audit tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
out = root / "figures"
out.mkdir(exist_ok=True)
metrics = pd.read_csv(root / "group_metrics.csv")
stress = pd.read_csv(root / "masking.csv")
group = metrics.groupby(["variant", "group"])[["auc", "approval", "fpr", "fnr"]].mean()
m = group.loc["safe_ratios"]
a = group.loc["no_gender"]
age=['<30','30-44','45-59','60+']
ages=['Under 30','30–44','45–59','60+']
teal='#00786E'
ink='#142F45'
orange='#BD501C'
muted='#4A6275'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,'xtick.color':muted,'ytick.color':ink})
def chart(title,subtitle,groups,values,colors,legend,limit,step,name,note):
    fig=plt.figure(figsize=(12.8,6.9),dpi=150,facecolor='white')
    fig.text(.04,.922,title,fontsize=23,weight='bold',va='top')
    fig.text(.04,.84,subtitle,fontsize=14,va='top',color=muted)
    ax=fig.add_axes([.166,.165,.76,.49 if len(values)>1 else .55])
    y=np.arange(len(groups))
    ax.set_yticks(y,groups,fontsize=15,fontweight='normal')
    ax.set_xlim(0,limit)
    ax.set_xticks(np.arange(0,limit+.01,step))
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.tick_params(length=0,pad=10,axis='both')
    ax.tick_params(axis='x',labelsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#DAE4EA',lw=.9)
    ax.set_ylim(len(groups)-.5,-.5)
    if len(values)==2:
        for i,key in enumerate(legend):
            fig.text(.166+.335*i,.723,'■',color=colors[i],fontsize=17)
            fig.text(.19+.335*i,.724,key,fontsize=14)
    for j,series in enumerate(values):
        positions=y+(j-.5)*.335 if len(values)==2 else y
        vals=np.asarray(series)*100
        ax.barh(positions,vals,height=.285 if len(values)==2 else .52,color=colors[j])
        for pos,v in zip(positions,vals):
            ax.text(v+limit*.012,pos,f'{v:.2f}%',ha='left',va='center',fontsize=14,weight='bold')
    fig.text(.04,.037,note,fontsize=11.5,color=muted)
    fig.savefig(out/name,dpi=165,facecolor='white')
    plt.close(fig)
chart('The gender gap narrowed as the female error rate rose',
      'Simulated rejection among applicants with no recorded repayment difficulty, by recorded gender.',
      ['Female (F)','Male (M)'],[m.loc[['F','M'],'fpr'],a.loc[['F','M'],'fpr']],[teal,orange],
      ['Primary model','44 gender inputs removed'],45,10,'gender_comparison.png',
      'Each model uses its own validation-selected threshold. Rates are means across five held-out splits.')
chart('Younger applicants faced more false rejections',
      'False rejection is measured among recorded negatives. Missed difficulty is measured among recorded positives.',
      ages,[m.loc[age,'fpr'],m.loc[age,'fnr']],[teal,orange],['False rejection (FPR)','Missed difficulty (FNR)'],
      65,10,'age_tradeoff.png','Primary model, mean of five held-out splits. Within each split, all ages face the same threshold.')
s=stress.groupby('group').rate.mean()
chart('Removing one external score changed simulated decisions',
      'Share switching from approval to rejection after masking an observed EXT_SOURCE_1 score.',
      ['All eligible']+ages,[s.loc[['all']+age]],[[ink,teal,teal,teal,teal]],[],16,4,'missing_score.png',
      'Eligible cases were initially approved, had an observed score and had no recorded difficulty. Five-split means.')
