"""Frozen-candidate, anti-overfitting daily forecast for Fremont Bridge Task 2.

Run: uv run --project Task_2/code python Task_2/code/run_task2.py
Only Total history and date-derived calendar features are used.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.stats.sandwich_covariance import cov_hac
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[2]
PROC, TASK = ROOT / "Data/processed", ROOT / "Task_2"
OUT, MODELS, CHARTS = TASK / "outputs", TASK / "models", TASK / "charts"
START, END, STEP, TARGET = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-11-30"), pd.Timestamp("2026-01-09"), pd.Timestamp("2026-12-01")
HOLS = set(USFederalHolidayCalendar().holidays(START, TARGET + pd.Timedelta(days=6)))
FROZEN = ["seasonal_naive_t7", "same_weekday_4w", "ets_weekly", "sarimax_calendar_regime", "hgb_regularized", "ensemble_60_40", "ensemble_equal"]
SIMPLICITY = {"seasonal_naive_t7":1,"same_weekday_4w":2,"ets_weekly":3,"sarimax_calendar_regime":4,"hgb_regularized":5,"ensemble_equal":6,"ensemble_60_40":7}


def load() -> tuple[pd.DataFrame, dict]:
    """Build daily Total series; partial/outage days become unavailable, never zeros."""
    h = pd.read_csv(PROC / "hourly_cleaned_with_flags.csv", parse_dates=["Date"])
    valid = h.Total.notna() & ~h.structural_dst_placeholder.astype(bool) & ~h.suspected_zero_outage.astype(bool)
    h["date"] = h.Date.dt.normalize(); h["valid"] = valid
    count = h.loc[h.valid].groupby("date").Total.agg(Total="sum", valid_hours="size")
    d = pd.DataFrame(index=pd.date_range(START, END, freq="D")).join(count); d.index.name="date"
    # 23-hour spring-DST dates retain observed daily sum: 02:00 does not exist locally.
    # They are valid for daily modelling because no counter value is fabricated.
    d["dst_23h"] = d.valid_hours.eq(23)
    d["valid_day"] = d.valid_hours.isin([23,24])
    d.loc[~d.valid_day,"Total"] = np.nan
    d["weekday"], d["month"] = d.index.day_of_week, d.index.month
    d["holiday"] = d.index.isin(HOLS).astype(int); d["post_step"]=(d.index>=STEP).astype(int)
    checks = {
        "valid_days":int(d.valid_day.sum()),"partial_or_masked_days":int((~d.valid_day).sum()),
        "dst_dates_retained_as_23_hour_observed_sums":d.index[d.dst_23h].strftime("%Y-%m-%d").tolist(),
        "outage_dates_masked":d.loc["2026-11-13":"2026-11-18"].index[~d.loc["2026-11-13":"2026-11-18"].valid_day].strftime("%Y-%m-%d").tolist(),
        "baseline_week_24_30_nov_masked_days":d.loc["2026-11-24":"2026-11-30"].index[~d.loc["2026-11-24":"2026-11-30"].valid_day].strftime("%Y-%m-%d").tolist(),
        "target_weekdays":{str(x.date()):x.day_name() for x in pd.date_range(TARGET, periods=7)},
        "frozen_candidates":FROZEN,"hgb_hyperparameter_configs_tried":1,"ensemble_weights_predeclared":["60/40","50/50"],
    }
    return d,checks


def seasonal(history: pd.Series, date: pd.Timestamp) -> float: return float(history.get(date-pd.Timedelta(days=7),np.nan))
def mean4(history: pd.Series, date: pd.Timestamp) -> float:
    vals=[history.get(date-pd.Timedelta(days=7*k),np.nan) for k in range(1,5) if date-pd.Timedelta(days=7*k) not in HOLS]
    vals=[x for x in vals if pd.notna(x)]; return float(np.mean(vals)) if vals else np.nan


def calendar_exog(dates: pd.DatetimeIndex) -> pd.DataFrame:
    day=(dates-START).days.to_numpy(); x=pd.DataFrame(index=dates)
    for w in range(1,7): x[f"dow_{w}"]=(dates.day_of_week==w).astype(int)
    for k in range(1,3): x[f"sin{k}"]=np.sin(2*np.pi*k*day/365.25);x[f"cos{k}"]=np.cos(2*np.pi*k*day/365.25)
    x["holiday"]=dates.isin(HOLS).astype(int);x["post_step"]=(dates>=STEP).astype(int)
    return x


def features(history: pd.Series, date: pd.Timestamp, treatment: str="trend") -> dict | None:
    recent=[history.get(date-pd.Timedelta(days=i),np.nan) for i in range(1,8)]
    if any(pd.isna(recent)): return None
    day=(date-START).days
    out={"lag7":history.get(date-pd.Timedelta(days=7),np.nan),"lag14":history.get(date-pd.Timedelta(days=14),np.nan),"lag28":history.get(date-pd.Timedelta(days=28),np.nan),"lag364":history.get(date-pd.Timedelta(days=364),np.nan),"roll7":float(np.mean(recent)),"weekday":date.day_of_week,"month":date.month,"holiday":int(date in HOLS),"sin1":math.sin(2*math.pi*day/365.25),"cos1":math.cos(2*math.pi*day/365.25)}
    if treatment=="trend":out["trend"]=day/365.25
    if treatment=="regime":out["post_step"]=int(date>=STEP)
    return out


def hgb_forecast(train: pd.Series, dates: pd.DatetimeIndex, treatment: str="trend") -> list[float]:
    rows=[]; y=[]
    for date in train.index:
        f=features(train,date,treatment)
        if f is not None: rows.append(f);y.append(train.loc[date])
    if len(rows)<100:return [np.nan]*len(dates)
    cols=sorted(rows[0]); m=HistGradientBoostingRegressor(max_iter=30,learning_rate=.08,max_leaf_nodes=10,min_samples_leaf=20,l2_regularization=2,random_state=42)
    weight=None
    if treatment=="recency":
        age=(pd.DatetimeIndex([d for d in train.index if features(train,d,treatment) is not None]).max()-pd.DatetimeIndex([d for d in train.index if features(train,d,treatment) is not None])).days.to_numpy();weight=np.exp(-np.log(2)*age/180)
    m.fit(pd.DataFrame(rows)[cols],y,sample_weight=weight);hist=train.copy();out=[]
    for date in dates:
        f=features(hist,date,treatment); p=np.nan if f is None else max(0,float(m.predict(pd.DataFrame([f])[cols])[0]));out.append(p);hist.loc[date]=p
    return out


def ets_forecast(train: pd.Series, dates: pd.DatetimeIndex) -> list[float]:
    # Use the most recent uninterrupted observed segment; avoids quietly bridging masked days.
    idx=train.index.sort_values(); breaks=np.where(np.diff(idx.values.astype("datetime64[D]").astype(int))>1)[0]
    seg=train.loc[idx[breaks[-1]+1:]] if len(breaks) else train
    if len(seg)<56:return [np.nan]*len(dates)
    try:return list(np.maximum(0,ExponentialSmoothing(seg.values,trend="add",seasonal="add",seasonal_periods=7,initialization_method="estimated").fit(optimized=True).forecast(len(dates))))
    except Exception:return [np.nan]*len(dates)


def sarimax_forecast(train: pd.Series, dates: pd.DatetimeIndex) -> list[float]:
    try:
        x=calendar_exog(train.index);fx=calendar_exog(dates)
        m=SARIMAX(train.values,exog=x,order=(1,0,0),trend="c",enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter=40)
        return list(np.maximum(0,m.forecast(len(dates),exog=fx)))
    except Exception:return [np.nan]*len(dates)


def all_origins(d: pd.DataFrame) -> list[pd.Timestamp]:
    cand=pd.date_range("2024-04-01","2026-11-23",freq="7D")
    return [x for x in cand if d.loc[x:x+pd.Timedelta(days=6),"valid_day"].all()]


def split_origins(d: pd.DataFrame) -> tuple[list[pd.Timestamp],list[pd.Timestamp]]:
    valid=all_origins(d); holdout=valid[-12:]; older=valid[:-12]
    # Frozen 30 selection folds: evenly-spaced earlier folds + all available Nov/Dec 2024/25 priority folds.
    priority=[x for x in older if x.year in [2024,2025] and x.month in [11,12]]
    grid=list(np.array(older)[np.linspace(0,len(older)-1,30,dtype=int)])
    selection=sorted(set(priority+grid))
    return selection,holdout


def predict_all(train: pd.Series, dates: pd.DatetimeIndex) -> dict[str,list[float]]:
    hgb=hgb_forecast(train,dates,"trend");four=[mean4(train,x) for x in dates]
    return {"seasonal_naive_t7":[seasonal(train,x) for x in dates],"same_weekday_4w":four,"ets_weekly":ets_forecast(train,dates),"sarimax_calendar_regime":sarimax_forecast(train,dates),"hgb_regularized":hgb,"ensemble_60_40":[.6*a+.4*b for a,b in zip(hgb,four)],"ensemble_equal":[.5*a+.5*b for a,b in zip(hgb,four)]}


def evaluate(d: pd.DataFrame, origins: list[pd.Timestamp], block: str) -> pd.DataFrame:
    out=[]
    for origin in origins:
        train=d.loc[:origin-pd.Timedelta(days=1),"Total"].dropna();dates=pd.date_range(origin,periods=7);actual=d.loc[dates,"Total"].to_numpy();preds=predict_all(train,dates)
        for model,vec in preds.items():
            for h,(date,y,p) in enumerate(zip(dates,actual,vec),1):out.append({"block":block,"origin":origin,"date":date,"horizon":h,"model":model,"actual":y,"prediction":p,"winter":int(date.month in [11,12,1,2]),"holiday_week":int(any(q in HOLS for q in dates))})
    return pd.DataFrame(out).dropna()


def metric_row(g:pd.DataFrame, base:pd.DataFrame) -> dict:
    j=g.merge(base,on=["origin","date","actual"],suffixes=("","_base"));e=j.actual-j.prediction;fold=g.groupby("origin").apply(lambda x:np.mean(np.abs(x.actual-x.prediction)),include_groups=False)
    base_fold=base.groupby("origin").apply(lambda x:np.mean(np.abs(x.actual-x.prediction)),include_groups=False)
    common=fold.to_frame("m").join(base_fold.to_frame("b"),how="inner")
    return {"n_predictions":len(j),"n_folds":len(fold),"MAE":float(np.mean(np.abs(e))),"RMSE":float(np.sqrt(np.mean(e*e))),"sMAPE":float(np.mean(2*np.abs(e)/(np.abs(j.actual)+np.abs(j.prediction)))*100),"MASE":float(np.mean(np.abs(e))/np.mean(np.abs(j.actual-j.prediction_base))),"fold_MAE_mean":float(fold.mean()),"fold_MAE_std":float(fold.std(ddof=1)),"fold_win_rate_vs_t7_pct":float((common.m<common.b).mean()*100),"day_win_rate_vs_t7_pct":float((np.abs(e)<np.abs(j.actual-j.prediction_base)).mean()*100)}


def summaries(pred:pd.DataFrame) -> pd.DataFrame:
    base=pred.loc[pred.model.eq("seasonal_naive_t7"),["origin","date","actual","prediction"]]
    rows=[]
    for (block,model),g in pred.groupby(["block","model"]):rows.append({"block":block,"model":model,**metric_row(g,base.loc[base.origin.isin(g.origin.unique())])})
    return pd.DataFrame(rows)


def select(selection_summary:pd.DataFrame) -> tuple[str,pd.DataFrame]:
    s=selection_summary.copy();best=s.fold_MAE_mean.min();best_row=s.loc[s.fold_MAE_mean.idxmin()];se=best_row.fold_MAE_std/math.sqrt(best_row.n_folds);s["within_one_se"]=s.fold_MAE_mean<=best+se;s["simplicity"]=s.model.map(SIMPLICITY);chosen=s.loc[s.within_one_se].sort_values(["simplicity","fold_MAE_mean"]).iloc[0].model
    return chosen,s


def dm_test(pred:pd.DataFrame, selected:str) -> dict:
    a=pred.loc[(pred.model==selected)&(pred.block=="holdout")].groupby("origin").apply(lambda x:np.mean((x.actual-x.prediction)**2),include_groups=False)
    b=pred.loc[(pred.model=="seasonal_naive_t7")&(pred.block=="holdout")].groupby("origin").apply(lambda x:np.mean((x.actual-x.prediction)**2),include_groups=False)
    diff=(a-b).dropna(); x=np.ones((len(diff),1));res=sm.OLS(diff.values,x).fit();cov=cov_hac(res,nlags=1);se=float(np.sqrt(cov[0,0]));stat=float(res.params[0]/se);p=float(2*t_dist.sf(abs(stat),df=len(diff)-1));return {"n_holdout_folds":len(diff),"mean_loss_difference_selected_minus_t7":float(diff.mean()),"DM_t_stat_HAC_lag1":stat,"p_value":p,"caveat":"Fold losses overlap in time; Newey-West lag-1 is only a partial autocorrelation correction."}


def bootstrap_improvement(pred:pd.DataFrame,selected:str,rng=np.random.default_rng(42)) -> dict:
    s=pred.loc[(pred.model==selected)&(pred.block=="holdout")].groupby("origin").apply(lambda x:np.mean(np.abs(x.actual-x.prediction)),include_groups=False)
    b=pred.loc[(pred.model=="seasonal_naive_t7")&(pred.block=="holdout")].groupby("origin").apply(lambda x:np.mean(np.abs(x.actual-x.prediction)),include_groups=False)
    diff=(b-s).dropna().to_numpy(); draws=np.array([rng.choice(diff,len(diff),replace=True).mean() for _ in range(5000)])
    return {"mae_improvement_vs_t7":float(diff.mean()),"bootstrap_95_lower":float(np.quantile(draws,.025)),"bootstrap_95_upper":float(np.quantile(draws,.975)),"n_bootstrap":5000,"seed":42}


def diagnostics(pred:pd.DataFrame,selected:str) -> tuple[pd.DataFrame,pd.DataFrame]:
    z=pred.loc[pred.model.eq(selected)].copy();z["error"]=z.actual-z.prediction;z["weekday"]=z.date.dt.day_name()
    return z.groupby(["block","weekday"]).error.agg(["mean","count"]).reset_index(),z.groupby(["block","holiday_week"]).error.agg(["mean","count"]).reset_index()


def leakage_audit(d:pd.DataFrame,origins:list[pd.Timestamp]) -> pd.DataFrame:
    rng=np.random.default_rng(42);picked=rng.choice(origins,3,replace=False);rows=[]
    for origin in picked:
        for date in pd.date_range(origin,periods=7):
            used=[date-pd.Timedelta(days=k) for k in [1,2,3,4,5,6,7,14,28,364]]
            rows.append({"origin":origin,"forecast_date":date,"last_training_date":origin-pd.Timedelta(days=1),"max_lag_or_rolling_date":max(used),"uses_masked_outage_date":any((pd.Timestamp("2026-11-13")<=q<=pd.Timestamp("2026-11-18")) for q in used),"regime_feature_is_date_only":True})
    return pd.DataFrame(rows)


def interval_and_final(d:pd.DataFrame,pred:pd.DataFrame,selected:str) -> tuple[pd.DataFrame,pd.DataFrame]:
    train=d.Total.dropna();dates=pd.date_range(TARGET,periods=7);options=predict_all(train,dates);point=np.asarray(options[selected]);res=pred.loc[(pred.model==selected)&(pred.block=="selection")].copy();res["abs_error"]=(res.actual-res.prediction).abs()
    rows=[];coverage=[]
    for h,(date,p) in enumerate(zip(dates,point),1):
        ae=res.loc[res.horizon.eq(h),"abs_error"];q80=ae.quantile(min(1,(len(ae)+1)*.8/len(ae)));q95=ae.quantile(min(1,(len(ae)+1)*.95/len(ae)))
        rows.append({"date":date,"weekday":date.day_name(),"forecast":max(0,p),"pi80_lower":max(0,p-q80),"pi80_upper":p+q80,"pi95_lower":max(0,p-q95),"pi95_upper":p+q95,"seasonal_naive_t7":options["seasonal_naive_t7"][h-1],"same_weekday_4w":options["same_weekday_4w"][h-1],"hgb_regularized":options["hgb_regularized"][h-1],"ets_weekly":options["ets_weekly"][h-1],"sarimax_calendar_regime":options["sarimax_calendar_regime"][h-1]})
        hold=pred.loc[(pred.model==selected)&(pred.block=="holdout")&(pred.horizon==h)];coverage.append({"horizon":h,"n":len(hold),"coverage80":float(((hold.actual>=p-q80)&(hold.actual<=p+q80)).mean()),"coverage95":float(((hold.actual>=p-q95)&(hold.actual<=p+q95)).mean()),"mean_width80":float(2*q80),"mean_width95":float(2*q95)})
    return pd.DataFrame(rows),pd.DataFrame(coverage)


def step_sensitivity(d:pd.DataFrame,base:pd.DataFrame) -> pd.DataFrame:
    train=d.Total.dropna();dates=pd.date_range(TARGET,periods=7)
    post=hgb_forecast(train.loc[train.index>=STEP],dates,"base")
    # regime treatment has calendar regime but otherwise same frozen HGB structure.
    # Its implementation is intentionally kept separate from trend to expose step uncertainty.
    regime=hgb_forecast(train,dates,"regime"); trend=hgb_forecast(train,dates,"trend")
    recent=hgb_forecast(train,dates,"recency")
    out=pd.DataFrame({"date":dates,"post_step_only":post,"regime_feature":regime,"trend_term":trend,"recency_proxy":recent,"selected_ensemble":base.forecast.to_numpy()})
    vals=out.iloc[:,1:];out["min_forecast"]=vals.min(axis=1);out["max_forecast"]=vals.max(axis=1);out["spread"]=out.max_forecast-out.min_forecast
    return out


def chart(forecast:pd.DataFrame):
    plt.figure(figsize=(11,5));plt.plot(forecast.date,forecast.forecast,"o-",label="Selected forecast");plt.plot(forecast.date,forecast.seasonal_naive_t7,"o--",label="t-7 baseline (Thanksgiving-contaminated Thu/Fri)");plt.plot(forecast.date,forecast.same_weekday_4w,"o--",label="Holiday-safe 4-week mean");plt.fill_between(forecast.date,forecast.pi80_lower,forecast.pi80_upper,alpha=.2,label="80% empirical interval");plt.title("Daily forecast, 1–7 Dec 2026");plt.ylabel("Total crossings");plt.legend(fontsize=8);plt.tight_layout();plt.savefig(CHARTS/"daily_forecast_final.png",dpi=200);plt.close()


def main():
    t=time.time();OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True);CHARTS.mkdir(parents=True,exist_ok=True)
    d,checks=load();selection,holdout=split_origins(d); psel=evaluate(d,selection,"selection"); phold=evaluate(d,holdout,"holdout"); pred=pd.concat([psel,phold],ignore_index=True); summ=summaries(pred)
    chosen,selection_rule=select(summ.loc[summ.block.eq("selection")]);final,coverage=interval_and_final(d,pred,chosen);sens=step_sensitivity(d,final);weekday_bias,holiday_bias=diagnostics(pred,chosen);leak=leakage_audit(d,selection+holdout);dm=dm_test(pred,chosen);boot=bootstrap_improvement(pred,chosen)
    # Thu sanity table: post-step historical early winter only; no post-step December yet exists before target.
    post=d.loc[(d.index>=STEP)&d.valid_day].copy();winter=post.loc[post.month.isin([11,12,1,2])]; ratios=pd.DataFrame({"thursday_mean":[winter.loc[winter.weekday==3,"Total"].mean()],"tuesday_mean":[winter.loc[winter.weekday==1,"Total"].mean()],"wednesday_mean":[winter.loc[winter.weekday==2,"Total"].mean()]});ratios["thu_to_tue"]=ratios.thursday_mean/ratios.tuesday_mean;ratios["thu_to_wed"]=ratios.thursday_mean/ratios.wednesday_mean
    final=final.merge(sens,on="date",how="left")
    # Requirement: model-step uncertainty must widen intervals if it exceeds the
    # empirical interval half-width. Keep both original and final intervals auditable.
    final["step_half_spread"]=final.spread/2
    for level in [80,95]:
        half=(final[f"pi{level}_upper"]-final[f"pi{level}_lower"])/2
        extra=np.maximum(0,final.step_half_spread-half)
        final[f"pi{level}_lower"]=np.maximum(0,final[f"pi{level}_lower"]-extra)
        final[f"pi{level}_upper"]=final[f"pi{level}_upper"]+extra
    final.to_csv(OUT/"forecast_daily.csv",index=False);pred.to_csv(OUT/"rolling_predictions.csv",index=False);summ.to_csv(OUT/"model_scores_selection_holdout.csv",index=False);selection_rule.to_csv(OUT/"selection_rule.csv",index=False);coverage.to_csv(OUT/"interval_coverage_holdout.csv",index=False);sens.to_csv(OUT/"level_step_sensitivity.csv",index=False);weekday_bias.to_csv(OUT/"weekday_bias.csv",index=False);holiday_bias.to_csv(OUT/"holiday_week_bias.csv",index=False);leak.to_csv(OUT/"leakage_audit.csv",index=False);ratios.to_csv(OUT/"thursday_sanity_check.csv",index=False);(OUT/"dm_test.json").write_text(json.dumps(dm,indent=2));(OUT/"bootstrap_improvement.json").write_text(json.dumps(boot,indent=2));(OUT/"data_checks.json").write_text(json.dumps(checks,indent=2));
    # Save selected HGB component; ensemble arithmetic is documented in model manifest.
    train=d.Total.dropna();rows=[];y=[]
    for date in train.index:
        f=features(train,date,"trend")
        if f is not None:rows.append(f);y.append(train.loc[date])
    cols=sorted(rows[0]);m=HistGradientBoostingRegressor(max_iter=30,learning_rate=.08,max_leaf_nodes=10,min_samples_leaf=20,l2_regularization=2,random_state=42).fit(pd.DataFrame(rows)[cols],y);joblib.dump(m,MODELS/"hgb_component.joblib")
    (MODELS/"selected_model.json").write_text(json.dumps({"selected":chosen,"frozen_candidates":FROZEN,"selection_rule":"simplest candidate within one standard error of lowest selection-block fold MAE","selection_folds":len(selection),"holdout_folds":len(holdout),"ensemble_formula":"60% HGB + 40% holiday-safe 4-week mean if selected","hgb_hyperparameters":m.get_params(),"features":cols},indent=2,default=str))
    chart(final);(OUT/"run_summary.txt").write_text(f"Runtime seconds: {time.time()-t:.1f}\nSelection folds: {len(selection)}\nHoldout folds: {len(holdout)}\nChosen: {chosen}\n")
    print(summ.to_string(index=False));print("\nChosen",chosen);print(final.to_string(index=False))

if __name__=="__main__":main()
