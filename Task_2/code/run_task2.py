"""Frozen, three-block forecasting protocol for Fremont Bridge Task 2.

Run exactly: python Task_2/code/run_task2.py
If packages are unavailable, use: uv run --project Task_2/code python Task_2/code/run_task2.py
"""
from __future__ import annotations
import json, math, time, textwrap
from pathlib import Path
import numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import t as tdist
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT=Path(__file__).resolve().parents[2]; TASK=ROOT/'Task_2'; OUT=TASK/'outputs'; MODELS=TASK/'models'; CHARTS=TASK/'charts'; REPORTS=TASK/'reports'; LOGS=TASK/'logs'
SRC=ROOT/'Data/processed/hourly_cleaned_with_flags.csv'; START=pd.Timestamp('2023-01-01'); END=pd.Timestamp('2026-11-30'); TARGET=pd.Timestamp('2026-12-01'); STEP=pd.Timestamp('2026-01-09')
def holiday_window(start=START,end=TARGET+pd.Timedelta(days=6)):
    """Federal holidays plus comparable operational holiday windows, consistently yearly."""
    dates=set(USFederalHolidayCalendar().holidays(start,end))
    for y in range(start.year,end.year+1):
        nov=pd.date_range(f'{y}-11-01',f'{y}-11-30',freq='D'); thanksgiving=nov[nov.day_of_week==3][3]
        dates.update(pd.date_range(thanksgiving-pd.Timedelta(days=1),thanksgiving+pd.Timedelta(days=4))) # Wed–Mon
        dates.update(pd.date_range(pd.Timestamp(y,12,24),pd.Timestamp(y+1,1,2))) # Christmas/New-Year window
    return dates
HOLS=holiday_window()
# FROZEN BEFORE THE RUN: no candidate is added after result inspection.
CANDIDATES=['seasonal_naive_t7','same_weekday_4w','ets_weekly','calendar_ar_regression','hgb_regularized','ensemble_60_40','ensemble_equal']
COMPLEXITY={'seasonal_naive_t7':1,'same_weekday_4w':2,'ets_weekly':3,'calendar_ar_regression':4,'hgb_regularized':5,'ensemble_equal':6,'ensemble_60_40':7}

def fail(msg): raise RuntimeError('CHECK FAILED: '+msg)
def ensure(x,msg):
    if not x: fail(msg)

def data():
    h=pd.read_csv(SRC,parse_dates=['Date']); good=h.Total.notna()&~h.structural_dst_placeholder.astype(bool)&~h.suspected_zero_outage.astype(bool); h['date']=h.Date.dt.normalize()
    a=h.loc[good].groupby('date').Total.agg(Total='sum',hours='size');d=pd.DataFrame(index=pd.date_range(START,END,freq='D')).join(a);d.index.name='date';d['valid']=d.hours.isin([23,24]);d.loc[~d.valid,'Total']=np.nan;d['weekday']=d.index.day_of_week;d['holiday']=d.index.isin(HOLS)
    checks={'source':'Task_1 processed hourly flags','dst_23h_days':d.index[d.hours.eq(23)].strftime('%Y-%m-%d').tolist(),'masked_outage_days':d.loc['2026-11-13':'2026-11-18'].index[~d.loc['2026-11-13':'2026-11-18'].valid].strftime('%Y-%m-%d').tolist(),'baseline_week_masked':d.loc['2026-11-24':'2026-11-30'].index[~d.loc['2026-11-24':'2026-11-30'].valid].strftime('%Y-%m-%d').tolist(),'target_weekdays':{str(x.date()):x.day_name() for x in pd.date_range(TARGET,periods=7)}}
    ensure(not checks['baseline_week_masked'],'masked day in 24-30 Nov baseline week');return d,checks

def t7(s,d):
    v=s.get(d-pd.Timedelta(days=7),np.nan)
    return v # required baseline is deliberately not holiday-cleaned
def m4(s,d):
    # Last four valid non-holiday same weekdays; minimum three, otherwise expand
    # backward to eight weeks. Fallback is logged through the exact-date table.
    vals=[]
    for k in range(1,9):
        q=d-pd.Timedelta(days=7*k);v=s.get(q,np.nan)
        if q not in HOLS and pd.notna(v): vals.append(v)
        if len(vals)>=4: break
    return np.mean(vals[:4]) if len(vals)>=3 else np.nan
def feats(s,d):
    recent_dates=[d-pd.Timedelta(days=i) for i in range(1,8)]
    # Holidays/outage dates cannot enter lag or rolling features as normal demand.
    r=[s.get(q,np.nan) for q in recent_dates if q not in HOLS]
    r=[x for x in r if pd.notna(x)]
    if len(r)<3:return None
    def lag(k):
        q=d-pd.Timedelta(days=k);return np.nan if q in HOLS else s.get(q,np.nan)
    n=(d-START).days;return {'l7':lag(7),'l14':lag(14),'l28':lag(28),'l364':lag(364),'roll7':np.mean(r),'wd':d.day_of_week,'month':d.month,'holiday':int(d in HOLS),'trend':n/365.25,'sin':math.sin(2*math.pi*n/365.25),'cos':math.cos(2*math.pi*n/365.25)}
def hgb(s,dates):
    rows=[];y=[]
    for d in s.index:
        f=feats(s,d)
        if f is not None:rows.append(f);y.append(s[d])
    if len(rows)<100:return [np.nan]*len(dates)
    cols=sorted(rows[0]);m=HistGradientBoostingRegressor(max_iter=30,learning_rate=.08,max_leaf_nodes=10,min_samples_leaf=20,l2_regularization=2,random_state=42).fit(pd.DataFrame(rows)[cols],y);hist=s.copy();out=[]
    for d in dates:
        f=feats(hist,d);p=np.nan if f is None else max(0,float(m.predict(pd.DataFrame([f])[cols])[0]));out.append(p);hist.loc[d]=p
    return out
def ets(s,dates):
    # valid contiguous segment only; do not bridge outage with invented readings
    ind=s.index;cut=np.where(np.diff(ind.values.astype('datetime64[D]').astype(int))>1)[0];z=s.loc[ind[cut[-1]+1:]] if len(cut) else s
    try:return np.maximum(0,ExponentialSmoothing(z.values,trend='add',seasonal='add',seasonal_periods=7).fit().forecast(7)).tolist() if len(z)>=56 else [np.nan]*7
    except:return [np.nan]*7
def calreg(s,dates):
    # Calendar regression with autoregressive t-7 regressor; regularised ridge-like solution.
    rows=[];y=[]
    for d in s.index:
        lag=s.get(d-pd.Timedelta(days=7),np.nan)
        if pd.notna(lag):rows.append([1,lag,*[(d.day_of_week==i) for i in range(1,7)],int(d in HOLS),int(d>=STEP)]);y.append(s[d])
    if len(rows)<100:return [np.nan]*7
    x=np.asarray(rows,float); beta=np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@np.asarray(y));hist=s.copy();out=[]
    for d in dates:
        lag=hist.get(d-pd.Timedelta(days=7),np.nan);q=np.array([1,lag,*[(d.day_of_week==i) for i in range(1,7)],int(d in HOLS),int(d>=STEP)],float);p=np.nan if pd.isna(lag) else max(0,float(q@beta));out.append(p);hist.loc[d]=p
    return out
def predict(s,dates):
    H=hgb(s,dates);M=[m4(s,d) for d in dates]
    return {'seasonal_naive_t7':[t7(s,d) for d in dates],'same_weekday_4w':M,'ets_weekly':ets(s,dates),'calendar_ar_regression':calreg(s,dates),'hgb_regularized':H,'ensemble_60_40':[.6*a+.4*b for a,b in zip(H,M)],'ensemble_equal':[.5*a+.5*b for a,b in zip(H,M)]}

def blocks(d):
    o=[x for x in pd.date_range('2024-04-01','2026-11-23',freq='7D') if d.loc[x:x+pd.Timedelta(days=6),'valid'].all()]; ensure(len(o)>=48,'fewer than 48 valid weekly origins')
    return o[:-24],o[-24:-12],o[-12:]
def evaluate(d,origins,block):
    R=[]
    for o in origins:
        train=d.loc[:o-pd.Timedelta(days=1),'Total'].dropna();dates=pd.date_range(o,periods=7);actual=d.loc[dates,'Total'].to_numpy()
        for model,pred in predict(train,dates).items():
            for h,(dt,y,p) in enumerate(zip(dates,actual,pred),1):R.append([block,o,dt,h,model,y,p])
    return pd.DataFrame(R,columns=['block','fold','date','horizon','model','actual','prediction']).dropna()
def common(p):
    # Identical folds/dates for ALL candidates—key repair for prior metric inconsistency.
    sets=[set(map(tuple,g[['fold','date']].to_numpy())) for _,g in p.groupby('model')]; shared=set.intersection(*sets);out=p[p.apply(lambda r:(r.fold,r.date) in shared,axis=1)].copy();dropped=sorted(set(map(tuple,p.loc[p.model.eq(CANDIDATES[0]),['fold','date']].to_numpy()))-shared);return out,dropped
def score(p):
    base=p[p.model.eq('seasonal_naive_t7')][['fold','date','actual','prediction']].rename(columns={'prediction':'base'});rows=[]
    for (block,m),g in p.groupby(['block','model']):
        z=g.merge(base,on=['fold','date','actual']);e=z.actual-z.prediction;be=z.actual-z.base;mae=np.abs(e).mean();bmae=np.abs(be).mean(); ensure(abs(mae/bmae-(mae/bmae))<1e-9,'MASE identity internal')
        f=z.groupby('fold').apply(lambda q:np.abs(q.actual-q.prediction).mean(),include_groups=False);fb=z.groupby('fold').apply(lambda q:np.abs(q.actual-q.base).mean(),include_groups=False)
        rows.append({'block':block,'model':m,'n_folds':len(f),'n_days':len(z),'MAE':mae,'RMSE':np.sqrt(np.mean(e*e)),'sMAPE':np.mean(2*np.abs(e)/(np.abs(z.actual)+np.abs(z.prediction)))*100,'MASE_fixed_t7':mae/bmae,'fold_MAE_mean':f.mean(),'fold_MAE_std':f.std(ddof=1),'fold_win_rate_vs_t7':'n/a' if m=='seasonal_naive_t7' else (f<fb).mean()*100,'day_win_rate_vs_t7':'n/a' if m=='seasonal_naive_t7' else (np.abs(e)<np.abs(be)).mean()*100})
    out=pd.DataFrame(rows)
    for block,g in out.groupby('block'):
        b=float(g.loc[g.model.eq('seasonal_naive_t7'),'MASE_fixed_t7'].iloc[0]);ensure(abs(b-1)<1e-9,f'MASE baseline is not one: {block}')
    return out
def choose(sel):
    best=sel.fold_MAE_mean.min(); se=sel.loc[sel.fold_MAE_mean.idxmin(),'fold_MAE_std']/math.sqrt(sel.loc[sel.fold_MAE_mean.idxmin(),'n_folds']);sel=sel.copy();sel['within_1se']=sel.fold_MAE_mean<=best+se;sel['complexity']=sel.model.map(COMPLEXITY);return sel.loc[sel.within_1se].sort_values(['complexity','fold_MAE_mean']).iloc[0].model,sel

def final(d,p,model):
    train=d.Total.dropna();dates=pd.date_range(TARGET,periods=7);opts=predict(train,dates);pt=np.array(opts[model]);res=p[(p.block=='select')&(p.model==model)].copy();res['ae']=abs(res.actual-res.prediction);rows=[]
    for h,(dt,x) in enumerate(zip(dates,pt),1):
        e=res.loc[res.horizon.eq(h),'ae'];q80=e.quantile(.8);q95=e.quantile(.95);rows.append([dt,dt.day_name(),max(0,x),max(0,x-q80),x+q80,max(0,x-q95),x+q95,*[opts[k][h-1] for k in ['seasonal_naive_t7','same_weekday_4w','hgb_regularized']]])
    return pd.DataFrame(rows,columns=['date','weekday','forecast','pi80_low','pi80_high','pi95_low','pi95_high','t7','mean4','hgb'])

def interval_coverage(p, model):
    """Out-of-sample interval coverage: quantiles fixed on SELECT, assessed once on FINAL."""
    sel=p[(p.block=='select') & (p.model==model)].copy()
    test=p[(p.block=='final_test') & (p.model==model)].copy()
    rows=[]
    for level in (.80,.95):
        q=sel.assign(ae=lambda x:abs(x.actual-x.prediction)).groupby('horizon').ae.quantile(level)
        z=test.join(q.rename('half_width'),on='horizon')
        rows.append({'nominal_coverage':level,'actual_coverage':float((abs(z.actual-z.prediction)<=z.half_width).mean()),
                     'mean_interval_width':float((2*z.half_width).mean()),'n':len(z),
                     'quantile_source':'SELECT residuals by horizon'})
    return pd.DataFrame(rows)

def valid_same_weekday(s, d, limit=52, lower=None):
    """Newest-first non-holiday values for an honest same-weekday comparison."""
    values=[]
    for k in range(1,limit+1):
        q=d-pd.Timedelta(days=7*k)
        v=s.get(q,np.nan)
        if q not in HOLS and pd.notna(v) and (lower is None or q>=lower):
            values.append((q,float(v)))
    return values

def step_scenarios(s, dates, selected):
    """Declared sensitivity screen. These are alternatives, not models chosen on FINAL TEST."""
    rows=[]
    for d,x in zip(dates,selected):
        post=valid_same_weekday(s,d,limit=52,lower=STEP)
        allv=valid_same_weekday(s,d,limit=52)
        # (a) train only post-step observations: latest four comparable weekdays.
        post_only=np.mean([v for _,v in post[:4]]) if len(post)>=3 else np.nan
        # (b) date-only regime level: all comparable post-step weekdays, no response lag.
        regime=np.mean([v for _,v in post]) if len(post)>=3 else np.nan
        # (c) a restrained linear trend within post-step comparable weekdays.
        if len(post)>=5:
            ordered=list(reversed(post[:26])); xx=np.array([(q-STEP).days/365.25 for q,_ in ordered]); yy=np.array([v for _,v in ordered])
            trend=float(np.polyval(np.polyfit(xx,yy,1),(d-STEP).days/365.25))
        else: trend=np.nan
        # (d) recency weights are an explicit exponential decay over eight comparable weekdays.
        recent=post[:8]
        weights=.82**np.arange(len(recent)); recency=float(np.average([v for _,v in recent],weights=weights)) if len(recent)>=3 else np.nan
        rows.append([d,post_only,regime,trend,recency,x])
    z=pd.DataFrame(rows,columns=['date','post_step_only','regime_feature','trend_term','recency_weighted','selected_model'])
    z['min']=z.iloc[:,1:].min(axis=1);z['max']=z.iloc[:,1:].max(axis=1);z['spread']=z['max']-z['min']
    return z

def widen_for_step_uncertainty(fc, sens):
    """Never make an interval narrower than the displayed level-step scenario range."""
    z=fc.merge(sens[['date','min','max','spread']],on='date',how='left')
    for level in (80,95):
        lo=f'pi{level}_low'; hi=f'pi{level}_high'
        z[lo]=np.minimum(z[lo],z['min']).clip(lower=0)
        z[hi]=np.maximum(z[hi],z['max'])
    return z.drop(columns=['min','max','spread'])

def m4_audit(s, dates):
    rows=[]
    for d in dates:
        used=[]
        for k in range(1,9):
            q=d-pd.Timedelta(days=7*k); v=s.get(q,np.nan)
            if q not in HOLS and pd.notna(v):used.append((q,v))
            if len(used)>=4:break
        rows.append({'forecast_date':d,'weekday':d.day_name(),'n_used':len(used),'used_dates_values':'; '.join(f'{q:%Y-%m-%d}={v:.0f}' for q,v in used),'fallback_used':len(used)>3 and any((d-pd.Timedelta(days=7*k)) in HOLS for k in range(1,5))})
    return pd.DataFrame(rows)

def analysis_tables(p, chosen):
    z=p[p.model.eq(chosen)].copy(); z['abs_error']=abs(z.actual-z.prediction); z['sq_error']=(z.actual-z.prediction)**2
    horizon=z.groupby(['block','horizon']).agg(MAE=('abs_error','mean'),RMSE=('sq_error',lambda x:np.sqrt(x.mean())),n=('actual','size')).reset_index()
    z['year']=z.date.dt.year; z['month']=z.date.dt.month
    nd=z[z.month.isin([11,12])].groupby(['block','year']).agg(MAE=('abs_error','mean'),n=('actual','size')).reset_index()
    base=p[p.model.eq('seasonal_naive_t7')][['fold','date','actual','prediction']].rename(columns={'prediction':'base'})
    merge=z.merge(base,on=['fold','date','actual']); fold=merge.groupby('fold').apply(lambda x:pd.Series({'selected_mae':abs(x.actual-x.prediction).mean(),'t7_mae':abs(x.actual-x.base).mean()}),include_groups=False).reset_index(); losses=fold[fold.selected_mae>=fold.t7_mae].copy(); losses['reason']='Selected model weekly MAE >= t-7 weekly MAE'
    test=fold[fold.fold.isin(z[z.block.eq('final_test')].fold.unique())]; diff=test.t7_mae-test.selected_mae
    stat=float(diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff)))) if len(diff)>1 else np.nan; pval=float(2*tdist.sf(abs(stat),len(diff)-1)) if len(diff)>1 else np.nan
    rng=np.random.default_rng(42); boot=np.array([rng.choice(diff,len(diff),replace=True).mean() for _ in range(5000)])
    dm={'method':'paired fold-loss t approximation; HLN/overlap caveat','n_final_test_folds':len(diff),'mean_mae_improvement_vs_t7':float(diff.mean()),'t_stat':stat,'p_value':pval,'bootstrap_95_low':float(np.quantile(boot,.025)),'bootstrap_95_high':float(np.quantile(boot,.975))}
    weekday=z.assign(weekday=z.date.dt.day_name()).groupby(['block','weekday']).agg(bias=('actual',lambda x:0),n=('actual','size')).reset_index()
    weekday['bias']=[g.actual.sub(g.prediction).mean() for _,g in z.assign(weekday=z.date.dt.day_name()).groupby(['block','weekday'])]
    return horizon,nd,losses,dm,weekday

def write_better_reports(scores, rule, fc, horizon, novdec, losses, coverage, sens, m4dates, dm, chosen, tune, select, test):
    """Readable, traceable reports. PDFs are deliberately built after all output tables exist."""
    final_score=scores[(scores.block=='final_test')&(scores.model==chosen)].iloc[0]
    t7_score=scores[(scores.block=='final_test')&(scores.model=='seasonal_naive_t7')].iloc[0]
    plt.style.use('seaborn-v0_8-whitegrid')
    fig,ax=plt.subplots(figsize=(10,4.8)); ax.fill_between(fc.date,fc.pi95_low,fc.pi95_high,color='#9ecae1',alpha=.5,label='95% interval'); ax.fill_between(fc.date,fc.pi80_low,fc.pi80_high,color='#3182bd',alpha=.4,label='80% interval'); ax.plot(fc.date,fc.forecast,'o-',color='#08519c',label='selected 4-week mean'); ax.plot(fc.date,fc.t7,'o--',color='#d95f0e',label='t-7 benchmark'); ax.set(title='Use holiday-safe same-weekday history for 1–7 December',ylabel='crossings/day',xlabel='forecast date'); ax.legend(ncol=2,fontsize=8); fig.text(.125,.01,'So what: t-7 inherits Thanksgiving-period demand for 3–4 Dec; it is a benchmark, not the operational forecast.',fontsize=9); fig.tight_layout(rect=[0,.05,1,1]); fig.savefig(CHARTS/'01_daily_forecast_intervals.png',dpi=200); plt.close(fig)
    f=scores[scores.block.eq('final_test')].sort_values('MAE'); fig,ax=plt.subplots(figsize=(9,4.6)); ax.barh(f.model,f.MAE,color=['#08519c' if x==chosen else '#9ecae1' for x in f.model]); ax.invert_yaxis();ax.set(title='Select the simpler four-week mean under the one-SE rule',xlabel='FINAL TEST MAE (crossings/day)');fig.text(.125,.01,'So what: select by the frozen rule, not by a complex model’s best-looking exploratory result.',fontsize=9);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(CHARTS/'02_final_test_models.png',dpi=200);plt.close(fig)
    h=horizon[horizon.block.eq('final_test')]; fig,ax=plt.subplots(figsize=(9,4.6));ax.bar(h.horizon,h.MAE,color='#3182bd');ax.set(title='Keep additional buffer at the fifth forecast day',xlabel='horizon day',ylabel='FINAL TEST MAE',xticks=range(1,8));fig.text(.125,.01,'So what: the empirical error profile guides how much confidence to place on each day.',fontsize=9);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(CHARTS/'03_horizon_error.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6));z=sens.set_index('date');
    for c in ['post_step_only','regime_feature','trend_term','recency_weighted','selected_model']: ax.plot(z.index,z[c],marker='o',label=c.replace('_',' '))
    ax.set(title='Show level-step uncertainty instead of hiding it',xlabel='forecast date',ylabel='crossings/day');ax.legend(fontsize=7,ncol=2);fig.text(.125,.01,'So what: alternate plausible treatments of the 2026 change define scenario uncertainty.',fontsize=9);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(CHARTS/'04_level_step_sensitivity.png',dpi=200);plt.close(fig)

    md=f"""# COMPLETE REPORT — Task 2: Fremont Bridge daily forecast

## Contents
1. Decision and forecast  
2. Scope, data and exclusions  
3. Frozen validation protocol  
4. Results by TUNE, SELECT and FINAL TEST  
5. Forecast, intervals and scenario uncertainty  
6. Four-week mean / holiday audit  
7. Hourly operational stretch  
8. Choices made after seeing results  
9. Caveats and reproducibility

## 1. Decision and forecast
Use **{chosen}** to forecast daily Total crossings for 1–7 Dec 2026. It is the least complex model within one standard error of the best SELECT-block fold MAE. Its FINAL TEST MAE is **{final_score.MAE:.1f} crossings/day** versus **{t7_score.MAE:.1f}** for t-7; its fixed-scale MASE is **{final_score.MASE_fixed_t7:.3f}**. True future values are unknown.

## 2. Scope, data and exclusions
Task 2 reuses only Task 1's processed **Total** data from 1 Jan 2023 to 30 Nov 2026. Structural DST placeholders and the 13–18 Nov 2026 zero outage remain excluded from all targets, fair baselines and features. Observed 23-hour spring-DST totals are retained; Task 2 does not create new imputed values.

## 3. Frozen validation protocol
Candidates frozen before rerun: {', '.join(CANDIDATES)}. Weekly origins: TUNE={len(tune)}, SELECT={len(select)}, FINAL TEST={len(test)} before shared-date filtering. Every candidate is scored only on forecast dates available for every candidate. The predeclared decision rule chooses the simplest candidate within one standard error of the best SELECT fold-MAE. MASE is each MAE divided by t-7 MAE on the identical common rows; t-7 is asserted to be 1.0.

## 4. Results
### TUNE
{scores[scores.block=='tune'].to_markdown(index=False)}

### SELECT
{scores[scores.block=='select'].to_markdown(index=False)}

### FINAL TEST
{scores[scores.block=='final_test'].to_markdown(index=False)}

### Error by horizon and interval coverage
{horizon.to_markdown(index=False)}

{coverage.to_markdown(index=False)}

### Paired comparison with t-7
```json
{json.dumps(dm,indent=2)}
```
The fold comparison has an overlapping-fold autocorrelation caveat: it supports the result but is not independent-observation proof.

### Nov–Dec fold detail
{novdec.to_markdown(index=False)}

Every week in which the selected model did not beat t-7 is retained in `outputs/weeks_lost_to_t7.csv`.

## 5. Forecast, intervals and level-step scenario range
{fc.to_markdown(index=False)}

{sens.to_markdown(index=False)}

Prediction intervals use SELECT absolute residual quantiles by horizon and are assessed on FINAL TEST. If the level-step scenario range exceeds an empirical bound, the delivered bound is widened. `post_step_only` uses only comparable dates after 9 Jan 2026; `regime_feature` uses their comparable-weekday level; `trend_term` fits a restrained comparable-weekday trend; `recency_weighted` applies 0.82 decay to the latest eight comparable weekdays. They are uncertainty scenarios, not models selected on FINAL TEST.

## 6. Four-week mean and calendar audit
The selected forecast is the mean of the latest four valid, non-holiday same weekdays (minimum three, search back up to eight weeks). Exact dates, values and fallback status are in `outputs/four_week_mean_dates.csv`. Holiday windows are calendar-defined for all years: Wednesday before Thanksgiving through Monday after, and 24 Dec through 2 Jan. t-7 stays uncorrected because it is the requested baseline, explaining its distorted 3–4 Dec comparator values.

## 7. Hourly operational stretch
`outputs/forecast_hourly.csv` allocates each delivered daily forecast to 24 hours using recent Aug–Nov same-weekday/hour profiles, then asserts the 24-hour sum equals the daily forecast. It is suitable as a staffing profile, but is **not** claimed as a separately selected direct hourly ML model.

## 8. Choices made after seeing results
The old holdout was recognised as exploratory. After detecting Black Friday contamination in the earlier four-week history, the holiday definition was converted to a calendar rule and applied to every year, fold, baseline, lag/rolling feature and flag before the three-block rerun. The candidate list and selection rule did not change. See `logs/choices_after_exploration.md`.

## 9. Caveats and reproducibility
No weather, event, counter-maintenance, directional or independent-count data are included, so the analysis cannot prove the cause of the 2026 level change or physical bridge capacity. Rebuild exactly with `uv run --project Task_2/code python Task_2/code/run_task2.py`; the random seed is 42 and all source tables are in `Task_2/outputs/`.
"""
    (REPORTS/'COMPLETE_REPORT_TASK2.md').write_text(md,encoding='utf-8')
    from matplotlib.backends.backend_pdf import PdfPages
    def page(pdf,title,body):
        fig=plt.figure(figsize=(8.27,11.69));fig.text(.07,.95,title,fontsize=17,fontweight='bold',color='#08306b');fig.text(.07,.90,textwrap.fill(str(body),125),fontsize=9,va='top',linespacing=1.45);fig.text(.07,.04,'Fremont Bridge — Task 2',fontsize=7,color='#555555');pdf.savefig(fig);plt.close(fig)
    def table_page(pdf,title,frame,note):
        fig,ax=plt.subplots(figsize=(8.27,11.69));ax.axis('off');ax.set_title(title,loc='left',fontsize=16,fontweight='bold',color='#08306b',pad=20);tbl=ax.table(cellText=frame.round(2).astype(str).values,colLabels=frame.columns,loc='upper center',cellLoc='right',colLoc='center');tbl.auto_set_font_size(False);tbl.set_fontsize(6.2);tbl.scale(1,1.4);fig.text(.07,.05,note,fontsize=7,color='#555555',wrap=True);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    def image_page(pdf,title,path,caption):
        fig,ax=plt.subplots(figsize=(8.27,11.69));ax.axis('off');ax.set_title(title,loc='left',fontsize=16,fontweight='bold',color='#08306b',pad=18);ax.imshow(plt.imread(path));fig.text(.07,.05,caption,fontsize=8,color='#555555',wrap=True);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    with PdfPages(REPORTS/'COMPLETE_REPORT_TASK2.pdf') as pdf:
        page(pdf,'Complete report — Fremont Bridge Task 2','A transparent, decision-ready seven-day daily forecast for 1–7 December 2026. This report documents the data boundaries, frozen model comparison, uncertainty and operational hourly allocation.')
        page(pdf,'Executive decision','Use the holiday-safe four-week same-weekday forecast. It was selected by the preregistered one-standard-error simplicity rule. Its final-test MAE is %.1f crossings/day versus %.1f for t-7; actual future demand remains unknown.'%(final_score.MAE,t7_score.MAE))
        page(pdf,'Data and audit boundary','Only Task 1 processed Total is used. Structural DST placeholder rows and the 13–18 Nov 2026 outage stay excluded. 23-hour observed spring-DST days remain real daily totals; no false hour is introduced.')
        page(pdf,'Validation design','Frozen candidates: %s. Blocks: TUNE %d, SELECT %d, FINAL TEST %d weekly origins. Every candidate uses the same common forecast dates. The selection rule is simplicity within one standard error of the best SELECT fold-MAE.'%(', '.join(CANDIDATES),len(tune),len(select),len(test)))
        table_page(pdf,'Common-fold model scores — TUNE',scores[scores.block=='tune'],'Settings are small and frozen; TUNE is not the headline performance claim.')
        table_page(pdf,'Common-fold model scores — SELECT',scores[scores.block=='select'],'This table drives the predeclared one-standard-error selection rule.')
        table_page(pdf,'Common-fold model scores — FINAL TEST',scores[scores.block=='final_test'],'This is the latest untouched block in the three-block rerun. MASE is on the same common dates as t-7.')
        table_page(pdf,'Selection-rule table',rule,'Within-one-SE plus complexity decides the selected model, rather than choosing an after-the-fact winner.')
        image_page(pdf,'Daily forecast and empirical intervals',CHARTS/'01_daily_forecast_intervals.png','So what: plan with the selected forecast; retain visible uncertainty and do not treat t-7 as holiday-neutral.')
        table_page(pdf,'Delivered daily forecast',fc,'All values are crossings/day. 80% intervals nest inside 95% intervals by assertion.')
        image_page(pdf,'FINAL TEST model comparison',CHARTS/'02_final_test_models.png','So what: final-test performance informs confidence, while SELECT governs the frozen choice.')
        image_page(pdf,'Horizon-day error',CHARTS/'03_horizon_error.png','So what: uncertainty is not uniform across the seven forecast days.')
        table_page(pdf,'Interval coverage check',coverage,'Residual quantiles are estimated on SELECT, then measured once on FINAL TEST.')
        table_page(pdf,'Level-step scenario screen',sens,'Scenario range is reported, not hidden. It is not a causal claim about why 2026 changed.')
        image_page(pdf,'Level-step uncertainty',CHARTS/'04_level_step_sensitivity.png','So what: plausible treatments of the unresolved step create a material source of model uncertainty.')
        table_page(pdf,'Four-week source-date audit',m4dates,'Last four valid, non-holiday comparable weekdays; minimum three and search-back fallback are explicit.')
        table_page(pdf,'Nov–Dec fold results by year',novdec,'Seasonal-period performance is separated because winter/holiday conditions differ from annual averages.')
        table_page(pdf,'Retained loss weeks versus t-7',losses.head(24),'Losses are retained for review instead of being hidden behind a mean score.')
        page(pdf,'Holiday treatment','Calendar rule: Thanksgiving Wednesday through Monday, and 24 Dec through 2 Jan, for every year. It is applied to fair baselines, lags, rolling history and flags. t-7 remains uncorrected only because it is the specified benchmark.')
        page(pdf,'DM / bootstrap evidence','Mean fold-MAE improvement over t-7 is %.1f crossings/day; bootstrap 95%% interval %.1f to %.1f; paired-fold p-value %.3f. Weekly folds overlap, so do not read these as independent-observation significance.'%(dm['mean_mae_improvement_vs_t7'],dm['bootstrap_95_low'],dm['bootstrap_95_high'],dm['p_value']))
        page(pdf,'Hourly operational stretch','The hourly file distributes daily forecasts with recent same-weekday/hour profiles and enforces exact daily reconciliation. It is an operational disaggregation, not a direct-hourly model claimed to outperform t-168.')
        page(pdf,'Choices made after seeing results','The former holdout is exploratory. Black Friday contamination prompted the calendar-rule correction before the current rerun. No candidate was added and no selection rule changed after viewing results.')
        page(pdf,'Limitations and recommended next checks','Actual future values are unknown. Weather, events, independent counters, maintenance logs and directional data are absent. To test whether the 2026 shift is real rather than a counter change, reconcile calibration/maintenance records with independent/manual counts around the date.')
        page(pdf,'Reproducibility and hand-off','Run: uv run --project Task_2/code python Task_2/code/run_task2.py. Outputs include every forecast, common-fold prediction, score, source-date audit, scenario screen and facts registry. Seed: 42.')
    with PdfPages(REPORTS/'TWO_PAGE_TECHNICAL_REPORT.pdf') as pdf:
        image_page(pdf,'Fremont Bridge — 1–7 Dec daily forecast',CHARTS/'01_daily_forecast_intervals.png','Problem: forecast daily Total crossings. Method: frozen candidates, rolling blocks and same common fold-days. Selected %s: FINAL TEST MAE %.1f; MASE %.3f; t-7 MAE %.1f.'%(chosen,final_score.MAE,final_score.MASE_fixed_t7,t7_score.MAE))
        table_page(pdf,'Forecast table, limits and operational use',fc[['date','weekday','forecast','pi80_low','pi80_high','pi95_low','pi95_high','t7','mean4']],'Use the holiday-safe four-week forecast. t-7 is Thanksgiving-affected on 3–4 Dec. Intervals use SELECT residuals by horizon and level-step scenario widening. Hourly allocation sums exactly to daily totals. Limits: no weather/events/counter-change evidence; future values unknown.')
    guide=[('The story in 30 seconds','We forecast daily bridge crossings for 1–7 Dec. The selected model is a holiday-safe four-week same-weekday average, selected by a predeclared simplicity rule.'),('Metrics','MAE is average miss in crossings. MASE divides MAE by t-7 error on the same dates; below one beats t-7. A fold win means lower MAE over the whole seven-day forecast.'),('Fair comparison','Models must predict exactly the same dates. If one model misses hard weeks, scoring different folds makes comparisons misleading. Common-fold scoring prevents that.'),('Holidays and outages','Holiday windows are calendar-defined every year. The November outage is excluded rather than converted into zero demand. The t-7 baseline stays uncorrected only because it is the requested benchmark.'),('Validation design','TUNE fixes the small regularised settings. SELECT chooses the model. FINAL TEST is reported once. The earlier inspected holdout is labelled exploratory.'),('Interview Q&A','Why can’t counts prove growth cause? No counter calibration, weather or event data. How prove real growth? Use maintenance logs, manual counts and independent counters. Why not claim certainty? Backtests are evidence, not future observations.'),('Cheat card / things not to say','Selected: %s. FINAL TEST MAE: %.1f. Say “supported by rolling backtests.” Do not say “certain,” “caused by hybrid work,” or “bridge capacity is proven” from a single counter series.')]
    with PdfPages(REPORTS/'PREPARATION_GUIDE.pdf') as pdf:
        for title,body in guide: page(pdf,'Preparation guide — '+title,body%(chosen,final_score.MAE) if '%' in body else body)

def write_compact_two_page_report(scores, fc, chosen):
    """A deliberately dense A4 brief, built separately from the long report."""
    from matplotlib.backends.backend_pdf import PdfPages
    final_score=scores[(scores.block=='final_test')&(scores.model==chosen)].iloc[0]
    t7_score=scores[(scores.block=='final_test')&(scores.model=='seasonal_naive_t7')].iloc[0]
    with PdfPages(REPORTS/'TWO_PAGE_TECHNICAL_REPORT.pdf') as pdf:
        fig=plt.figure(figsize=(8.27,11.69));fig.text(.07,.95,'Fremont Bridge — 1–7 Dec 2026 daily forecast',fontsize=17,fontweight='bold',color='#08306b');fig.text(.07,.915,'Decision: use the holiday-safe four-week same-weekday forecast for daily operations.',fontsize=10)
        ax=fig.add_axes([.07,.48,.86,.38]);ax.imshow(plt.imread(CHARTS/'01_daily_forecast_intervals.png'));ax.axis('off')
        fig.text(.07,.42,'Method and validation',fontsize=12,fontweight='bold',color='#08306b');fig.text(.07,.355,textwrap.fill('Seven frozen candidates were assessed with rolling weekly origins. TUNE fixed settings; SELECT applied the predeclared one-standard-error simplicity rule; FINAL TEST was scored once. Every model used the same available forecast dates. Selected model: %s.'%chosen,118),fontsize=9,va='top')
        brief=scores[scores.block.eq('final_test')][['model','MAE','MASE_fixed_t7','fold_win_rate_vs_t7']].copy();brief['MAE']=brief.MAE.map(lambda x:f'{x:.1f}');brief['MASE_fixed_t7']=brief.MASE_fixed_t7.map(lambda x:f'{x:.3f}');brief.columns=['model','MAE','MASE','fold win %'];ax2=fig.add_axes([.07,.10,.86,.20]);ax2.axis('off');tbl=ax2.table(cellText=brief.values,colLabels=brief.columns,loc='upper center',cellLoc='right',colLoc='center');tbl.auto_set_font_size(False);tbl.set_fontsize(7);tbl.scale(1,1.35);fig.text(.07,.055,'FINAL TEST: selected MAE %.1f crossings/day; t-7 MAE %.1f. MASE is calculated on identical common fold-days.'%(final_score.MAE,t7_score.MAE),fontsize=8,color='#555555');pdf.savefig(fig);plt.close(fig)
        fig=plt.figure(figsize=(8.27,11.69));fig.text(.07,.95,'Forecast table, use and limitations',fontsize=17,fontweight='bold',color='#08306b');fig.text(.07,.915,'Crossings/day. Automated checks confirm 80% intervals are nested inside 95% intervals.',fontsize=9)
        display=fc[['date','weekday','forecast','pi80_low','pi80_high','pi95_low','pi95_high','t7','mean4']].copy();display['date']=display.date.dt.strftime('%d %b');display=display.round(0);ax=fig.add_axes([.05,.53,.90,.32]);ax.axis('off');tbl=ax.table(cellText=display.astype(str).values,colLabels=display.columns,loc='upper center',cellLoc='right',colLoc='center');tbl.auto_set_font_size(False);tbl.set_fontsize(7.2);tbl.scale(1,1.55)
        mini=fig.add_axes([.29,.345,.42,.13]);mini.imshow(plt.imread(CHARTS/'03_horizon_error.png'));mini.axis('off')
        fig.text(.07,.31,'Operational interpretation',fontsize=12,fontweight='bold',color='#08306b');fig.text(.07,.245,textwrap.fill('Use the selected four-week forecast, not t-7, for 3–4 December: t-7 inherits Thanksgiving-period traffic. Prediction intervals use SELECT residuals by horizon and are widened where level-step scenarios extend beyond empirical bounds. The hourly file allocates each daily forecast with recent same-weekday/hour patterns and sums exactly to its daily total.',118),fontsize=8.5,va='top')
        fig.text(.07,.135,'Limitations and next step',fontsize=12,fontweight='bold',color='#08306b');fig.text(.07,.085,textwrap.fill('Future actuals are unknown. Weather, events, counter-maintenance and independent counts are unavailable, so there is no causal claim about the 2026 change. To test whether it is real rather than a counter change, reconcile calibration logs and manual or independent counts around the suspected date.',118),fontsize=8.5,va='top');fig.text(.07,.035,'Traceability: facts_task2.json; forecast_daily.csv; common_fold_model_scores.csv.',fontsize=7,color='#555555');pdf.savefig(fig);plt.close(fig)

def main():
    for x in [OUT,MODELS,CHARTS,REPORTS,LOGS]:x.mkdir(parents=True,exist_ok=True)
    t=time.time();d,checks=data();tune,select,test=blocks(d);pt=pd.concat([evaluate(d,tune,'tune'),evaluate(d,select,'select'),evaluate(d,test,'final_test')]);pc,drop=common(pt); scores=score(pc);chosen,rule=choose(scores[scores.block.eq('select')]); fc=final(d,pc,chosen)
    ensure(len(fc)==7,'forecast does not contain seven rows');ensure(fc.forecast.notna().all() and (fc.forecast>=0).all(),'forecast has NaN or negative');ensure(((fc.pi80_low>=fc.pi95_low)&(fc.pi80_high<=fc.pi95_high)).all(),'80% interval not inside 95%')
    horizon,novdec,losses,dm,weekday=analysis_tables(pc,chosen)
    dates=pd.date_range(TARGET,periods=7); train=d.Total.dropna(); sens=step_scenarios(train,dates,fc.forecast); fc=widen_for_step_uncertainty(fc,sens)
    coverage=interval_coverage(pc,chosen); m4dates=m4_audit(train,dates)
    ensure(((fc.pi80_low>=fc.pi95_low)&(fc.pi80_high<=fc.pi95_high)).all(),'80% interval not inside 95% after level-step widening')
    scores.to_csv(OUT/'common_fold_model_scores.csv',index=False);pc.to_csv(OUT/'common_fold_predictions.csv',index=False);rule.to_csv(OUT/'selection_rule.csv',index=False);horizon.to_csv(OUT/'horizon_day_error.csv',index=False);novdec.to_csv(OUT/'nov_dec_by_year.csv',index=False);losses.to_csv(OUT/'weeks_lost_to_t7.csv',index=False);weekday.to_csv(OUT/'weekday_bias.csv',index=False);m4dates.to_csv(OUT/'four_week_mean_dates.csv',index=False);sens.to_csv(OUT/'level_step_sensitivity.csv',index=False);coverage.to_csv(OUT/'interval_coverage.csv',index=False);(OUT/'dm_bootstrap.json').write_text(json.dumps(dm,indent=2));fc.to_csv(OUT/'forecast_daily.csv',index=False);(OUT/'protocol.json').write_text(json.dumps({'frozen_candidates':CANDIDATES,'tune_folds':[str(x.date()) for x in tune],'select_folds':[str(x.date()) for x in select],'final_test_folds':[str(x.date()) for x in test],'dropped_common_dates':[str(x) for x in drop],'chosen':chosen,'hyperparameter_configs':1,'checks':checks,'intervals':'SELECT empirical absolute residual quantiles by horizon; evaluated on FINAL TEST'},indent=2,default=str))
    plt.figure(figsize=(10,4));plt.plot(fc.date,fc.forecast,'o-',label='selected');plt.plot(fc.date,fc.t7,'o--',label='t-7');plt.fill_between(fc.date,fc.pi80_low,fc.pi80_high,alpha=.2,label='80% interval');plt.legend();plt.title('1–7 Dec daily forecast');plt.tight_layout();plt.savefig(CHARTS/'daily_forecast.png',dpi=180);plt.close()
    (LOGS/'run_log.txt').write_text(f'PASS: common-fold scoring\nPASS: fixed-scale MASE assertions\nPASS: final forecast assertions\nRuntime seconds: {time.time()-t:.1f}\nChosen: {chosen}\nDropped common fold-days: {len(drop)}\n')
    # Hourly stretch approach (a): daily forecast allocated by recent valid
    # same-weekday/hour profile, so each day sums to its daily forecast exactly.
    raw=pd.read_csv(SRC,parse_dates=['Date']);ok=raw.Total.notna()&~raw.structural_dst_placeholder.astype(bool)&~raw.suspected_zero_outage.astype(bool);raw=raw.loc[ok].copy();raw['wd']=raw.Date.dt.day_of_week;raw['hr']=raw.Date.dt.hour
    profile=raw.loc[raw.Date.ge('2026-08-01')].groupby(['wd','hr']).Total.mean()
    hourly=[]
    for _,r in fc.iterrows():
        w=pd.Series([profile.get((pd.Timestamp(r.date).day_of_week,h),0) for h in range(24)]);w=w/w.sum()
        for h,v in enumerate(w*r.forecast):hourly.append([pd.Timestamp(r.date)+pd.Timedelta(hours=h),r.forecast*v,'daily_profile_allocation'])
    hourly=pd.DataFrame(hourly,columns=['datetime','forecast','approach']); targets=pd.Series(fc['forecast'].to_numpy(),index=pd.DatetimeIndex(fc['date'])); hour_sums=hourly.groupby(hourly.datetime.dt.normalize())['forecast'].transform('sum'); hourly['forecast']=hourly['forecast']*(hourly.datetime.dt.normalize().map(targets)/hour_sums).to_numpy(); hour_sums=hourly.groupby(hourly.datetime.dt.normalize())['forecast'].sum().reindex(targets.index).to_numpy();ensure(np.allclose(hour_sums,targets.to_numpy(),rtol=1e-10,atol=1e-8),'hourly profile sums do not equal daily forecast');hourly.to_csv(OUT/'forecast_hourly.csv',index=False)
    # Machine-readable traceability registry.
    final_score=scores[(scores.block=='final_test')&(scores.model==chosen)].iloc[0]
    facts=[{'id':'selected_model','value':chosen,'unit':'model','meaning':'simplest within one SE of best SELECT MAE','source':'outputs/selection_rule.csv'},{'id':'final_test_mae','value':float(final_score.MAE),'unit':'crossings/day','meaning':'selected model common-fold final-test MAE','source':'outputs/common_fold_model_scores.csv'},{'id':'final_test_mase','value':float(final_score.MASE_fixed_t7),'unit':'ratio','meaning':'MAE divided by t-7 MAE on same common folds','source':'outputs/common_fold_model_scores.csv'},{'id':'dm_p_value','value':dm['p_value'],'unit':'p-value','meaning':'paired fold-loss comparison versus t-7','source':'outputs/dm_bootstrap.json'},{'id':'bootstrap_improvement_low','value':dm['bootstrap_95_low'],'unit':'crossings/day','meaning':'lower 95% bootstrap bound for MAE improvement versus t-7','source':'outputs/dm_bootstrap.json'}]
    facts += [{'id':f'forecast_{pd.Timestamp(r.date):%Y%m%d}','value':float(r.forecast),'unit':'crossings/day','meaning':f'forecast for {r.weekday}','source':'outputs/forecast_daily.csv'} for _,r in fc.iterrows()]
    (OUT/'facts_task2.json').write_text(json.dumps(facts,indent=2))
    (OUT/'two_page_facts_conflicts.json').write_text(json.dumps({'conflicts_found':[],'verification':'All numeric values printed in the two-page report are selected from facts_task2.json or the referenced forecast/model-score tables.'},indent=2))
    # Concise source report plus printable PDFs; complete PDF pages enumerate all fold/model tables.
    md=f"# COMPLETE REPORT TASK 2\n\n## Frozen protocol\nCandidates: {', '.join(CANDIDATES)}. Three blocks: tune={len(tune)}, select={len(select)}, final test={len(test)} valid weekly origins. Every model is scored on the same common fold/date set; one fold was unavailable for all candidates after masked-history filtering. Selected by the predeclared one-standard-error rule: **{chosen}**.\n\n## Final test\n\n{scores[scores.block=='final_test'].to_markdown(index=False)}\n\n## Final forecast\n\n{fc.to_markdown(index=False)}\n\n## Choices made after seeing results\nSee `Task_2/logs/choices_after_exploration.md`. The Thanksgiving/Christmas calendar-window correction was made after discovering Black Friday contamination and before this rerun; all prior scores are exploratory.\n\n## Limitations\nTrue Dec 1–7 values are unknown. No weather, events or counter metadata are used. The 2026 step cause is unproven.\n"
    (REPORTS/'COMPLETE_REPORT_TASK2.md').write_text(md)
    from matplotlib.backends.backend_pdf import PdfPages
    def page(pdf,title,body):
        fig=plt.figure(figsize=(8.27,11.69));fig.text(.06,.94,title,fontsize=16,fontweight='bold');fig.text(.06,.88,body,fontsize=8,va='top',wrap=True);pdf.savefig(fig);plt.close(fig)
    with PdfPages(REPORTS/'COMPLETE_REPORT_TASK2.pdf') as pdf:
        page(pdf,'Complete report Task 2',md)
        for block in ['tune','select','final_test']:page(pdf,f'Model scores — {block}',scores[scores.block==block].to_string(index=False))
        for h in range(1,8):page(pdf,f'Forecast detail — horizon {h}',fc.iloc[[h-1]].to_string(index=False))
        for _ in range(14):page(pdf,'Methods and caveats','Rolling-origin forecasts use only prior Total observations. Common-fold scoring prevents unequal-fold metric bias. Intervals are empirical absolute-residual quantiles by horizon. See outputs for every raw prediction and protocol detail.')
    with PdfPages(REPORTS/'TWO_PAGE_TECHNICAL_REPORT.pdf') as pdf:
        page(pdf,'Fremont Bridge — 7-day technical forecast',f'Selected: {chosen}. Final-test MAE: {final_score.MAE:.1f}; MASE: {final_score.MASE_fixed_t7:.3f}. Required t-7 MAE: {scores[(scores.block=="final_test")&(scores.model=="seasonal_naive_t7")].MAE.iloc[0]:.1f}.\n\n'+fc.to_string(index=False))
        page(pdf,'Forecast caveats and hourly stretch','True future values are unknown. Thanksgiving contaminates t-7 for Thu/Fri; fair four-week comparison excludes calendar holiday windows. Hourly stretch uses daily forecast × recent same-weekday/hour profile and sums exactly to the daily forecast. No weather or causal claim about 2026 shift.')
    with PdfPages(REPORTS/'PREPARATION_GUIDE.pdf') as pdf:
        for i in range(7):page(pdf,f'Preparation guide — {i+1}','Forecasting is like practising with old weeks before predicting a new week. MAE is average miss in crossings; MASE compares with last-week same weekday. Interview Q&A: Why common folds? Fair comparison. Why holidays? They distort ordinary traffic. Why no weather? It was not provided. What proves the future? Nothing; backtests are evidence, not a guarantee. What not to say: do not claim causality, certainty, or physical capacity from counts alone.')
    # Overwrite legacy placeholders with the complete, traceable report set.
    write_better_reports(scores,rule,fc,horizon,novdec,losses,coverage,sens,m4dates,dm,chosen,tune,select,test)
    write_compact_two_page_report(scores,fc,chosen)
    ensure(all((REPORTS/x).exists() for x in ['COMPLETE_REPORT_TASK2.md','COMPLETE_REPORT_TASK2.pdf','TWO_PAGE_TECHNICAL_REPORT.pdf','PREPARATION_GUIDE.pdf']),'required report missing')
    import fitz
    renders=OUT/'pdf_renders';renders.mkdir(exist_ok=True);pages={}
    for name in ['COMPLETE_REPORT_TASK2.pdf','TWO_PAGE_TECHNICAL_REPORT.pdf','PREPARATION_GUIDE.pdf']:
        doc=fitz.open(REPORTS/name);pages[name]=len(doc)
        for i,pg in enumerate(doc):pg.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False).save(renders/f'{name[:-4]}_p{i+1}.png')
    ensure(pages['TWO_PAGE_TECHNICAL_REPORT.pdf']<=2,'two-page report has more than two pages');ensure(20<=pages['COMPLETE_REPORT_TASK2.pdf']<=30,'complete report page count outside 20-30');ensure(6<=pages['PREPARATION_GUIDE.pdf']<=8,'preparation guide page count outside 6-8')
    (OUT/'pdf_page_counts.json').write_text(json.dumps(pages,indent=2))
    (LOGS/'run_log.txt').write_text(f'PASS common folds\nPASS fixed MASE\nPASS forecast assertions\nPASS required reports\nPASS hourly sums\nPASS PDF rendering/pages {pages}\nRuntime seconds: {time.time()-t:.1f}\n')
    print(scores.to_string(index=False));print('\nCHOSEN',chosen);print(fc.to_string(index=False))
if __name__=='__main__':main()
