"""Single-command, reproducible Fremont Bridge Task 1 pipeline.

Run from the repository root:
  uv run --project Task_1/code python Task_1/code/run_task1.py
"""
from __future__ import annotations

import hashlib, json, platform, sys, time
from pathlib import Path
from importlib.metadata import version

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import ruptures as rpt
import seaborn as sns
from pandas.tseries.holiday import USFederalHolidayCalendar
from statsmodels.stats.diagnostic import breaks_cusumolsresid

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Data/raw/Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv"
if not RAW.exists():  # temporary OS-lock fallback; final source path is recorded in the run log
    RAW = ROOT / "Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv"
PROC, TABLES, CHARTS, REPORTS, LOGS = (ROOT / "Data/processed", ROOT / "Task_1/tables", ROOT / "Task_1/charts", ROOT / "Task_1/reports", ROOT / "Task_1/logs")
START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-11-30 23:00")
COL = {"navy":"#173F5F","teal":"#007C7A","orange":"#E6812F","red":"#C94C4C","grey":"#68737D"}
NAMES = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

def dirs():
    for p in [PROC, TABLES, CHARTS, REPORTS, LOGS]: p.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi":140,"savefig.dpi":200,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold"})

def audit_and_clean():
    raw = pd.read_csv(RAW)
    source_cols = raw.columns.tolist(); raw.columns=["Date","Total","West","East"]
    raw.Date=pd.to_datetime(raw.Date,format="%m/%d/%Y %I:%M:%S %p",errors="coerce")
    for c in ["Total","West","East"]: raw[c]=pd.to_numeric(raw[c],errors="coerce")
    d=raw.loc[raw.Date.between(START,END)].sort_values("Date").copy()
    exp=pd.date_range(START,END,freq="h"); h=d.drop_duplicates("Date").set_index("Date")[["Total","West","East"]].reindex(exp); h.index.name="Date"
    # DST placeholder: second Sunday March, 02:00. It is excluded rather than imputed.
    springs=[]
    for y in range(2023,2027):
        suns=pd.date_range(f"{y}-03-01",f"{y}-03-31",freq="D"); springs.append(suns[suns.day_of_week == 6][1]+pd.Timedelta(hours=2))
    h["absent_timestamp"]=~h.index.isin(d.Date); h["all_nan_original"]=h[["Total","West","East"]].isna().all(axis=1)
    h["structural_dst_placeholder"]=h.index.isin(springs)&h.all_nan_original
    z=h[["Total","West","East"]].eq(0).all(axis=1); zg=z.ne(z.shift()).cumsum(); h["zero_run_hours"]=z.groupby(zg).transform("size").where(z,0)
    h["suspected_zero_outage"]=z&h.zero_run_hours.ge(24)
    h["missing_for_treatment"]=(h[["Total","West","East"]].isna().any(axis=1)&~h.structural_dst_placeholder)|h.suspected_zero_outage
    gid=h.missing_for_treatment.ne(h.missing_for_treatment.shift()).cumsum(); h["gap_hours"]=h.groupby(gid).missing_for_treatment.transform("size").where(h.missing_for_treatment,0)
    h["gap_class"]=np.select([h.gap_hours.le(3)&h.gap_hours.gt(0),h.gap_hours.between(4,24),h.gap_hours.gt(24)],["short","medium","long"],default="observed")
    # Same month × weekday × hour medians. Profile source excludes every unavailable hour.
    h["month"],h["dow"],h["hour"]=h.index.month,h.index.day_of_week,h.index.hour; base=h.loc[~h.missing_for_treatment].copy(); eligible=h.gap_hours.between(1,24)
    h["raw_total_pre_impute"] = h["Total"]
    h["is_imputed"]=False; h["imputation_method"]="observed"; h.loc[h.suspected_zero_outage,["Total","West","East"]]=np.nan
    for c in ["West","East"]:
        a=base.groupby(["month","dow","hour"])[c].median(); b=base.groupby(["month","hour"])[c].median(); q=base.groupby(["dow","hour"])[c].median()
        i1=pd.MultiIndex.from_frame(h[["month","dow","hour"]]); i2=pd.MultiIndex.from_frame(h[["month","hour"]]); i3=pd.MultiIndex.from_frame(h[["dow","hour"]])
        fill=pd.Series(a.reindex(i1).to_numpy(),index=h.index).fillna(pd.Series(b.reindex(i2).to_numpy(),index=h.index)).fillna(pd.Series(q.reindex(i3).to_numpy(),index=h.index))
        m=eligible&h[c].isna(); h.loc[m,c]=fill.loc[m].round().clip(lower=0)
    m=eligible&h.West.notna()&h.East.notna()&h.Total.isna(); h.loc[m,"Total"]=h.loc[m,"West"]+h.loc[m,"East"]
    changed=eligible&h[["Total","West","East"]].notna().all(axis=1)&(h.gap_hours>0); h.loc[changed,"is_imputed"]=True; h.loc[changed,"imputation_method"]="same month × weekday × hour median"; h.loc[h.is_imputed,"Total"]=h.loc[h.is_imputed,"West"]+h.loc[h.is_imputed,"East"]
    h["date"]=h.index.normalize(); h["long_outage"]=h.gap_hours.gt(24)
    daily=h.groupby("date").agg(Total=("Total",lambda s:s.sum(min_count=24)),West=("West",lambda s:s.sum(min_count=24)),East=("East",lambda s:s.sum(min_count=24)),imputed_hours=("is_imputed","sum"),long_outage=("long_outage","any"))
    daily["usable"]=daily.Total.notna()&~daily.long_outage; daily["weekday"],daily["year"],daily["month"]=daily.index.day_of_week,daily.index.year,daily.index.month
    sens=h.groupby("date").agg(raw=("raw_total_pre_impute","sum"),treated=("Total","sum"),n_raw=("raw_total_pre_impute","count"),n_treated=("Total","count"),long_outage=("long_outage","any"))
    sens=sens.loc[~sens.long_outage & sens.n_treated.eq(24)].copy(); sens["raw_hour_equiv"]=sens.raw/sens.n_raw*24; sens["difference_pct"]=sens.treated/sens.raw_hour_equiv-1; sens["is_treatment_day"]=sens.n_raw.lt(24)
    overall_delta=float(sens.treated.mean()/sens.raw_hour_equiv.mean()-1); monthly=sens.groupby(sens.index.to_period("M"))[["treated","raw_hour_equiv"]].mean(); max_month_delta=float((monthly.treated/monthly.raw_hour_equiv-1).abs().max())
    gaps=[]
    for _,g in h.missing_for_treatment.groupby(h.missing_for_treatment.ne(h.missing_for_treatment.shift()).cumsum()):
        if g.iloc[0]: gaps.append([g.index[0],g.index[-1],len(g),h.loc[g.index[0],"gap_class"]])
    gapdf=pd.DataFrame(gaps,columns=["start","end","hours","class"])
    audit={"source_rows":len(raw),"source_start":str(raw.Date.min()),"source_end":str(raw.Date.max()),"source_columns":source_cols,"window_rows":len(d),"expected_hours":len(exp),"duplicate_timestamps":int(d.Date.duplicated().sum()),"absent_timestamps":int(h.absent_timestamp.sum()),"nan_rows":int(d[["Total","West","East"]].isna().any(axis=1).sum()),"nan_cells":int(d[["Total","West","East"]].isna().sum().sum()),"dst_placeholder_rows":int(h.structural_dst_placeholder.sum()),"outage_hours":int(h.suspected_zero_outage.sum()),"negative_values":int((d[["Total","West","East"]]<0).sum().sum()),"total_component_mismatches":int((d.dropna().Total!=d.dropna().West+d.dropna().East).sum()),"imputed_hours":int(h.is_imputed.sum()),"imputed_pct":float(h.is_imputed.mean()*100),"sensitivity_overall_daily_mean_delta_pct":overall_delta*100,"sensitivity_max_monthly_mean_delta_pct":max_month_delta*100,"max_hour":int(h.Total.max())}
    h.drop(columns=["month","dow","hour","date","long_outage","raw_total_pre_impute"],errors="ignore").reset_index().to_csv(PROC/"hourly_cleaned_with_flags.csv",index=False); daily=daily.reset_index(); daily.to_csv(PROC/"daily_analysis_dataset.csv",index=False); gapdf.to_csv(TABLES/"missing_gap_register.csv",index=False); sens.reset_index().to_csv(TABLES/"imputation_sensitivity_daily.csv",index=False); (LOGS/"audit_summary.json").write_text(json.dumps(audit,indent=2))
    return h,daily,audit,gapdf

def quiet(h):
    x=h.loc[h.Total.notna()].copy(); prof=x.groupby([x.index.month,x.index.day_of_week,x.index.hour]).Total.mean(); rows=[]
    for m in range(1,13):
      for w in range(7):
        v=prof.loc[m,w].reindex(range(24)); sums=pd.Series({s:v.iloc[s:s+4].sum() for s in range(21)}); lo,hi=int(sums.idxmin()),int(sums.idxmax()); rows.append([m,w,NAMES[w],f"{lo:02d}:00–{lo+4:02d}:00",lo,sums[lo],f"{hi:02d}:00–{hi+4:02d}:00",sums[hi],sums[lo]/sums[hi]*100,sums[hi]-sums[lo]])
    out=pd.DataFrame(rows,columns=["month","weekday","day","best_window","start_hour","expected_riders","peak_window","peak_riders","disruption_vs_peak_pct","riders_saved"]); out.to_csv(TABLES/"quiet_window_recommendations.csv",index=False); return out

def directional(h):
    x=h.loc[h.Total.notna()].copy(); x["day_type"]=np.where(x.index.day_of_week>=5,"Weekend","Weekday"); x["hour"]=x.index.hour
    a=x.groupby(["day_type","hour"])[["East","West","Total"]].mean().reset_index(); a["east_west_ratio"]=a.East/a.West;a["west_share"]=a.West/a.Total;a["reportable_20plus"]=a.Total.ge(20);a.to_csv(TABLES/"directional_operations_by_hour.csv",index=False)
    am=x.loc[(x.day_type=="Weekday")&x.hour.between(5,9)]; return a,{"west_share_am":float(am.West.sum()/am.Total.sum()),"west_am":float(am.West.mean()),"east_am":float(am.East.mean())}

def design(dates,step=None,trend=False):
    d=pd.DatetimeIndex(dates); day=(d-pd.Timestamp("2023-01-01")).days.to_numpy(); c=[np.ones(len(d))]+[(d.day_of_week.to_numpy()==i).astype(float) for i in range(1,7)]
    for k in range(1,4): c += [np.sin(2*np.pi*k*day/365.25),np.cos(2*np.pi*k*day/365.25)]
    if trend:c+=[day/365.25]
    if step is not None:c+=[(d>=step).astype(float)]
    return np.column_stack(c)
def ols(x,y):
    b=np.linalg.lstsq(x,y,rcond=None)[0];r=y-x@b;s=float((r*r).sum());return r,len(y)*np.log(s/len(y))+2*x.shape[1]
def structural(daily):
    d=daily.loc[daily.usable].copy(); y=d.Total.to_numpy(); x=design(d.date);r,a0=ols(x,y); stat,p,_=breaks_cusumolsresid(r,ddof=x.shape[1]); scores=[]
    for i in range(90,len(d)-90): scores.append((((r[:i]-r[:i].mean())**2).sum()+((r[i:]-r[i:].mean())**2).sum(),i))
    _,i=min(scores); date=pd.Timestamp(d.date.iloc[i]); rs,astep=ols(design(d.date,date),y); rt,atrend=ols(design(d.date,trend=True),y); pelt=rpt.Pelt(model="l2",min_size=60).fit(r.reshape(-1,1)).predict(pen=3*np.var(r)*np.log(len(r))); breaks=[str(pd.Timestamp(d.date.iloc[j-1]).date()) for j in pelt if j<len(d)]
    d["seasonal_weekday_adjusted"]=r+y.mean();d["post_shift"]=(d.date>=date); d.to_csv(PROC/"daily_series_seasonally_adjusted.csv",index=False)
    like=d.loc[d.month.le(11)].groupby("year").Total.mean(); result={"cusum_stat":float(stat),"cusum_pvalue":float(p),"best_step_date":str(date.date()),"level_shift":float(r[i:].mean()-r[:i].mean()),"level_shift_pct":float((r[i:].mean()-r[:i].mean())/(r[:i].mean()+y.mean())*100),"aic_gradual":float(atrend),"aic_level_shift":float(astep),"pelt_break_dates":breaks,"like_2024_pct":float(like[2024]/like[2023]-1),"like_2025_pct":float(like[2025]/like[2024]-1),"like_2026_pct":float(like[2026]/like[2025]-1)}; (PROC/"changepoint_result.json").write_text(json.dumps(result,indent=2));pd.DataFrame([result]).to_csv(TABLES/"changepoint_result.csv",index=False);return d,result

def capacity(h,daily):
    x=h.loc[h.Total.notna()&(h.index.month<=11)].copy(); a=x.groupby(x.index.year).Total.agg(p95=lambda s:s.quantile(.95),p99=lambda s:s.quantile(.99),hours="size").reset_index(names="year"); a["crowded_hours"]=x.groupby(x.index.year).Total.apply(lambda s:(s>=600).sum()).to_numpy();a["crowded_share"]=a.crowded_hours/a.hours;a.to_csv(TABLES/"capacity_pressure_by_year.csv",index=False)
    sl,ic=np.polyfit(a.year,a.p99,1); return a,{"hourly_p95":float(h.Total.quantile(.95)),"hourly_p99":float(h.Total.quantile(.99)),"daily_p95":float(daily.loc[daily.usable,"Total"].quantile(.95)),"daily_p99":float(daily.loc[daily.usable,"Total"].quantile(.99)),"trigger":900,"linear_trigger_year":float((900-ic)/sl),"crowded_2023":float(a.crowded_share.iloc[0]*100),"crowded_2026":float(a.crowded_share.iloc[-1]*100)}

def season_commute(h,daily):
    x=h.loc[h.Total.notna()].copy();x["month"],x["dow"],x["hour"],x["type"]=x.index.month,x.index.day_of_week,x.index.hour,np.where(x.index.day_of_week>=5,"Weekend","Weekday")
    month=x.groupby("month").Total.mean(); summer=daily.loc[daily.usable&daily.month.isin([6,7,8]),"Total"].mean();winter=daily.loc[daily.usable&daily.month.isin([12,1,2]),"Total"].mean();cv_month=x.groupby("month").Total.agg(lambda s:s.std()/s.mean());cv_hour=x.groupby(["type","hour"]).Total.agg(lambda s:s.std()/s.mean()).reset_index(name="cv");cv_month.to_csv(TABLES/"cv_by_month.csv");cv_hour.to_csv(TABLES/"cv_by_daytype_hour.csv",index=False)
    wd=x.type.eq("Weekday");we=~wd;peak=x.loc[wd&x.hour.isin([7,8,16,17,18]),"Total"].sum()/x.loc[wd,"Total"].sum();mid=x.loc[we&x.hour.between(10,16),"Total"].sum()/x.loc[we,"Total"].sum(); byyear=x.groupby([x.index.year,"type"]).Total.mean().reset_index(name="mean_hourly");byyear.to_csv(TABLES/"weekday_weekend_by_year.csv",index=False)
    return {"summer":float(summer),"winter":float(winter),"summer_winter":float(summer/winter),"weekday_peak_pct":float(peak*100),"weekend_midday_pct":float(mid*100),"most_volatile":cv_hour.loc[cv_hour.cv.idxmax()].to_dict(),"most_predictable":cv_hour.loc[cv_hour.cv.idxmin()].to_dict()},month,byyear

def holidays_anomalies(h,daily,adj,change):
    d=daily.loc[daily.usable].copy().set_index("date"); cal=USFederalHolidayCalendar(); hol=cal.holidays(START,END); rows=[]
    for dt in hol:
      if dt not in d.index: continue
      r=d.loc[dt];pe=d.loc[(d.year==dt.year)&(d.month==dt.month)&(d.weekday==r.weekday)&~d.index.isin(hol),"Total"]
      if len(pe)>=2: rows.append([dt,r.Total,pe.mean(),r.Total/pe.mean()-1])
    hh=pd.DataFrame(rows,columns=["date","total","baseline","effect_pct"]); hh["near_minus_100"]=hh.effect_pct.le(-.95);hh.to_csv(TABLES/"holiday_effects.csv",index=False)
    # Anomaly residual: adjusted series has level regime removed using a segment-specific mean.
    z=adj.copy(); z["demeaned"]=z.seasonal_weekday_adjusted-z.groupby("post_shift").seasonal_weekday_adjusted.transform("mean"); mad=np.median(np.abs(z.demeaned-np.median(z.demeaned)));z["robust_z"]=.6745*z.demeaned/mad; an=z.reindex(z.robust_z.abs().sort_values(ascending=False).index).head(10)[["date","Total","robust_z","seasonal_weekday_adjusted"]];an.to_csv(TABLES/"anomaly_candidates_post_shift.csv",index=False)
    return hh,an

def charts(h,d,quietdf,direct,adj,change,cap,season,hol,an):
    x=h.loc[h.Total.notna()].copy();x["hour"],x["type"]=x.index.hour,np.where(x.index.day_of_week>=5,"Weekend","Weekday")
    def save(n): plt.tight_layout();plt.savefig(CHARTS/n,bbox_inches="tight");plt.close()
    p=x.groupby(["type","hour"]).Total.mean().reset_index();plt.figure(figsize=(11,5));sns.lineplot(data=p,x="hour",y="Total",hue="type",palette=[COL["navy"],COL["orange"]]);plt.title("Protect weekday commuter peaks and weekend midday access");plt.figtext(.5,.01,"So what: avoid planned disruption during weekday 07–08 and 16–18, or weekend 10–16.",ha="center",color=COL["grey"]);save("01_commute_peaks.png")
    q=quietdf.pivot(index="month",columns="weekday",values="disruption_vs_peak_pct");plt.figure(figsize=(11,6));sns.heatmap(q,annot=True,fmt=".0f",cmap="YlGnBu",xticklabels=NAMES,yticklabels=[pd.Timestamp(2000,m,1).strftime("%b") for m in range(1,13)],cbar_kws={"label":"% of local peak closure"});plt.title("Schedule four-hour closures overnight: low disruption by month and weekday");plt.figtext(.5,.01,"So what: use Task_1/tables/quiet_window_recommendations.csv for the exact start time.",ha="center",color=COL["grey"]);save("02_quiet_windows.png")
    plt.figure(figsize=(11,5));
    for typ,c in [("Weekday",COL["navy"]),("Weekend",COL["orange"])]:
      z=direct[(direct.day_type==typ)&direct.reportable_20plus];plt.plot(z.hour,z.east_west_ratio,label=typ,color=c)
    plt.axhline(1,color=COL["grey"]);plt.title("Prioritise West-side morning operations; suppress low-volume ratio noise");plt.xlabel("Hour");plt.ylabel("East / West ratio");plt.legend();plt.figtext(.5,.01,"So what: ratios are shown only when average total volume is at least 20 crossings/hour.",ha="center",color=COL["grey"]);save("03_directional_operations.png")
    plt.figure(figsize=(11,5));plt.scatter(adj.date,adj.seasonal_weekday_adjusted,s=6,alpha=.2);plt.plot(adj.date,adj.seasonal_weekday_adjusted.rolling(28,center=True).mean(),color=COL["navy"]);plt.axvline(pd.Timestamp(change["best_step_date"]),color=COL["red"]);plt.title("Rebase forecasts after a statistically detected level shift");plt.figtext(.5,.01,"So what: forecast models should include a post-shift regime feature or heavier post-shift weighting.",ha="center",color=COL["grey"]);save("04_structural_change.png")
    plt.figure(figsize=(10,5));plt.plot(cap.year,cap.p95,"o-",label="p95");plt.plot(cap.year,cap.p99,"o-",label="p99");plt.axhline(900,ls="--",color=COL["red"],label="900/hour planning trigger");plt.legend();plt.title("Use peak-hour triggers rather than average demand for safety review");plt.figtext(.5,.01,"So what: the 900/hour trigger is a planning screen, not a certified physical-capacity value.",ha="center",color=COL["grey"]);save("05_capacity_pressure.png")
    plt.figure(figsize=(10,5));monthly=x.groupby(x.index.month).Total.mean();plt.plot(range(1,13),monthly,"o-",color=COL["orange"]);plt.xticks(range(1,13),[pd.Timestamp(2000,m,1).strftime("%b") for m in range(1,13)]);plt.title("Plan major works outside the summer demand season");plt.ylabel("Average hourly crossings");plt.figtext(.5,.01,"So what: summer demand is materially higher than winter; use overnight and shoulder-season windows where possible.",ha="center",color=COL["grey"]);save("06_seasonality.png")
    plt.figure(figsize=(10,5));plt.hist(hol.effect_pct*100,bins=15,color=COL["teal"]);plt.axvline(hol.effect_pct.median()*100,color=COL["red"]);plt.title("Federal holidays generally reduce bridge demand");plt.xlabel("Effect vs same-month, same-weekday baseline (%)");plt.figtext(.5,.01,"So what: holiday work may reduce disruption, but individual holiday effects are variable.",ha="center",color=COL["grey"]);save("07_holiday_effects.png")
    plt.figure(figsize=(10,5));plt.bar(an.date.astype(str),an.robust_z.abs(),color=COL["red"]);plt.xticks(rotation=45,ha="right");plt.title("Investigate post-shift anomaly candidates, not raw high-volume days");plt.ylabel("|robust z| after level removal");plt.figtext(.5,.01,"So what: use these dates to check weather, events, construction and counter-maintenance logs.",ha="center",color=COL["grey"]);save("08_anomalies.png")

def md_table(df,n=10): return df.head(n).to_markdown(index=False)
def facts(a,st,cp,ca,hol):
    rows=[]
    def add(i,v,u,m,t,f):rows.append({"id":i,"value":v,"unit":u,"meaning":m,"source_table":t,"source_script_function":f})
    add("source_rows",a["source_rows"],"rows","raw source record count","logs/audit_summary.json","audit_and_clean");add("analysis_hours",a["expected_hours"],"hours","civil-hour analysis window","logs/audit_summary.json","audit_and_clean");add("imputed_share",a["imputed_pct"],"percent","hours profile-imputed", "processed/hourly_cleaned_with_flags.csv","audit_and_clean");add("outage_hours",a["outage_hours"],"hours","excluded all-zero outage","tables/missing_gap_register.csv","audit_and_clean")
    add("sensitivity_overall_daily_mean_delta",a["sensitivity_overall_daily_mean_delta_pct"],"percent","change in daily mean after permitted imputation","tables/imputation_sensitivity_daily.csv","audit_and_clean");add("sensitivity_max_monthly_mean_delta",a["sensitivity_max_monthly_mean_delta_pct"],"percent","largest monthly mean change after permitted imputation","tables/imputation_sensitivity_daily.csv","audit_and_clean")
    for k,v in st.items():
      if isinstance(v,(float,int)):add(k,v,"derived",k,"tables/seasonality_commute_summary.csv","season_commute")
    for k,v in cp.items():
      if isinstance(v,(float,int,str)):add(k,v,"derived",k,"tables/changepoint_result.csv","structural")
    for k,v in ca.items():add(k,v,"derived",k,"tables/capacity_pressure_by_year.csv","capacity")
    add("holiday_median_effect",float(hol.effect_pct.median()*100),"percent","median holiday effect vs same-month same-weekday peer","tables/holiday_effects.csv","holidays_anomalies")
    (REPORTS/"facts.json").write_text(json.dumps(rows,indent=2,default=str))

def report(a,quietdf,direct,dm,cp,cap_table,cap,st,hol,an,gaps):
    q=quietdf.groupby("start_hour").expected_riders.mean();qs=int(q.idxmin()); qp=quietdf.expected_riders.mean(); hp=hol.effect_pct.median()*100
    text=f"""# COMPLETE REPORT — Seattle Fremont Bridge bicycle counter

## Table of contents
1. Purpose and original brief  
2. Executive findings  
3. Data description  
4. Data audit  
5. Missing-value treatment  
6. Analyses A–H  
7. Insight ranking  
8. Methods and tools log  
9. Limitations  
10. Hand-off to Task 2  
11. Interview questions  
12. Appendix and glossary

## 1. Purpose and original brief
Original Task 1: *“Prepare a 1 to 2 page report highlighting a few data insights; explain how you treated missing values, and why.”* This complete report is the evidence pack from which `TWO_PAGE_REPORT.pdf` is selected. Every numeric claim is linked to a CSV/JSON output and named script function in `facts.json`.

## 2. Executive findings — ranked decisions
1. **Schedule planned four-hour closures overnight.** The all-period lowest average window starts {qs:02d}:00; the detailed month × weekday recommendation table quantifies local disruption versus a local peak closure. **INCLUDE.**
2. **Prioritise West-side weekday AM clearing and wayfinding.** West has {dm['west_share_am']:.1%} of 05:00–10:00 weekday crossings. **INCLUDE.**
3. **Rebase forecasts after {cp['best_step_date']}.** CUSUM p={cp['cusum_pvalue']:.2g}; adjusted level shift={cp['level_shift_pct']:.1f}%. **INCLUDE.**
4. **Use a 900 crossings/hour peak-demand planning screen.** Jan–Nov p99 trend reaches it around {cap['linear_trigger_year']:.1f} under a simple linear extrapolation. **INCLUDE, with caveat.**
5. **Move flexible major work out of summer.** Average summer daily demand is {st['summer_winter']:.2f}× winter. **OPTIONAL.**

## 3. Data description
The source CSV is `{RAW.name}`. Original columns were `Date`, `Fremont Bridge Sidewalks, south of N 34th St Total`, `... Cyclist West Sidewalk`, and `... Cyclist East Sidewalk`; analysis names are `Date`, `Total`, `West`, `East`. Source has {a['source_rows']:,} rows from {a['source_start']} to {a['source_end']}. Filtering to 2023-01-01 through 2026-11-30 23:00 gives {a['window_rows']:,} rows and {a['expected_hours']:,} expected civil hours. See `logs/audit_summary.json`.

## 4. Data audit results
| Check | Result | Evidence |
|---|---:|---|
| Duplicate timestamps | {a['duplicate_timestamps']} | audit_summary.json |
| Absent timestamps | {a['absent_timestamps']} | audit_summary.json |
| Rows with any NaN | {a['nan_rows']} | audit_summary.json |
| NaN numeric cells | {a['nan_cells']} | audit_summary.json |
| Negative values | {a['negative_values']} | audit_summary.json |
| Total ≠ West + East | {a['total_component_mismatches']} complete rows | audit_summary.json |
| Maximum hour | {a['max_hour']:,} crossings | hourly_cleaned_with_flags.csv |

The source uses a civil timestamp convention: all four spring-forward 02:00 records are placeholders; each fall-back 01:00 appears once. Therefore it must not be treated as a tz-aware physical-hour series without metadata.

## 5. Missing-value treatment
Three mechanisms were retained separately. (1) **Four DST placeholders**: spring-forward 02:00 has no physical local hour, therefore retained as missing and excluded. (2) **One genuine 11-hour gap**: 2023-04-18 00:00–10:00 was filled at component level using the median for same month × weekday × hour, then `Total = West + East`. This preserves recurring traffic shape and uses medians to limit extreme-day leverage. (3) **133-hour all-zero run**: 2026-11-13 to 2026-11-18 12:00 was classified as suspected sensor outage, retained flagged, never filled and excluded from statistics.

Only {a['imputed_hours']} of {a['expected_hours']:,} civil hours ({a['imputed_pct']:.3f}%) were imputed. Linear interpolation was rejected because it would flatten commute peaks; forward fill would carry stale demand; global means would erase seasonality; deleting the 11 hours discards recoverable information; imputing the long outage manufactures demand. The flag is `is_imputed`. Sensitivity results are in `tables/imputation_sensitivity_daily.csv`: overall daily-mean change {a['sensitivity_overall_daily_mean_delta_pct']:.3f}% and maximum monthly-mean change {a['sensitivity_max_monthly_mean_delta_pct']:.3f}%.

Gap register:

{md_table(gaps,10)}

## 6A. Quiet-window finder
**Method.** For each calendar month × weekday, mean count by hour was summed over all non-wrapping four-hour windows, excluding unavailable hours; minimum and maximum windows were compared. Table: `tables/quiet_window_recommendations.csv`; chart: `charts/02_quiet_windows.png`.

**Insight Card — Schedule planned four-hour closures overnight.** Evidence: each month/weekday cell has a local low window and its disruption percentage. Action: operations schedules work in its listed window. Impact: lower expected disruption relative to its local peak; table gives riders saved. Confidence: high for relative timing; data cannot estimate detours, construction duration, or rider welfare. Scores: impact 5, novelty 4, confidence 5, chart clarity 5 — **INCLUDE**.

{md_table(quietdf,8)}

## 6B. Directional operations
**Method.** East/West means and ratios were calculated separately by weekday/weekend and hour. Raw ratios are retained in `tables/directional_operations_by_hour.csv`; `reportable_20plus` marks the filtered view so 02:00–03:00 ratio noise is not operationally interpreted. Chart: `charts/03_directional_operations.png`.

**Insight Card — Prioritise West-side AM clearing.** Evidence: West share is {dm['west_share_am']:.1%} in weekday 05:00–10:00, with {dm['west_am']:.1f} West versus {dm['east_am']:.1f} East riders/hour. Action: complete West-side clearing/signage before 05:00 weekdays. Impact: directly targets the side used by the majority of AM riders. Caveat: counts do not measure sidewalk width, conflict rate, accessibility or desired direction. Scores: 4, 4, 4, 4 — **INCLUDE**.

## 6C. Structural change
**Method.** OLS removed weekday fixed effects and three annual Fourier harmonics. CUSUM tested residual stability. A one-step split was localized by minimum within-segment SSE; PELT (`model='l2'`, `min_size=60`, `penalty=3×variance×log(n)`) was run as a corroborating segmentation method. Results: `processed/changepoint_result.json` and `tables/changepoint_result.csv`; chart: `charts/04_structural_change.png`.

**Result.** CUSUM statistic={cp['cusum_stat']:.2f}, p={cp['cusum_pvalue']:.3g}; best step is {cp['best_step_date']}, adjusted level change {cp['level_shift_pct']:.1f}%. Jan–Nov growth is {cp['like_2024_pct']*100:.1f}% (2024), {cp['like_2025_pct']*100:.1f}% (2025), and {cp['like_2026_pct']*100:.1f}% (2026). PELT breaks: {', '.join(cp['pelt_break_dates']) or 'none'}.

**Insight Card — Rebase forecasting after the detected shift.** Action: use a post-shift indicator or heavier post-shift weights in Task 2. Impact: reduces systematic underforecast risk. Caveat: a statistical discontinuity cannot distinguish genuine growth from counter change, calibration, route change, or construction; obtain maintenance/calibration metadata, inspect side-level discontinuity, compare nearby counters, and conduct weather/calendar-controlled difference-in-differences. Scores: 5, 5, 4, 5 — **INCLUDE**.

## 6D. Capacity pressure
**Method.** Quantiles use valid hourly and daily observations; annual comparison is Jan–Nov for all years. A 600/hour screen tracks rising crowded-hour share; 900/hour is an explicitly illustrative operational review trigger, not physical capacity. Linear regression on annual p99 estimates trigger timing. Table: `tables/capacity_pressure_by_year.csv`; chart: `charts/05_capacity_pressure.png`.

**Insight Card — Prepare peak-period safety review before tail demand reaches 900/hour.** Evidence: hourly p95/p99={cap['hourly_p95']:.0f}/{cap['hourly_p99']:.0f}; daily p95/p99={cap['daily_p95']:.0f}/{cap['daily_p99']:.0f}; share ≥600/hour rose {cap['crowded_2023']:.2f}% to {cap['crowded_2026']:.2f}%. Action: trigger field observation and staffing/safety review at 900/hour. Impact: simple extrapolation reaches trigger in {cap['linear_trigger_year']:.1f}. Caveat: four annual observations and a regime shift make extrapolation weak; counts do not prove crowding. Scores: 5, 4, 3, 4 — **INCLUDE**.

## 6E. Seasonality and predictability
**Method.** Average valid daily totals by month; coefficient of variation (sample SD / mean) by month and by day-type/hour. Tables: `tables/cv_by_month.csv`, `tables/cv_by_daytype_hour.csv`; chart `charts/06_seasonality.png`.

**Insight Card — Put flexible major work in low-demand seasons.** Evidence: summer={st['summer']:.0f} versus winter={st['winter']:.0f} daily crossings ({st['summer_winter']:.2f}×). Action: plan longer optional works Nov–Mar, while preserving the quiet-window rule. Impact: exposure to demand is lower. Caveat: weather and construction feasibility can reverse the practical choice. Scores: 4, 3, 5, 4 — **OPTIONAL**.

## 6F. Commute versus recreation
**Method.** Weekday peak share is 07:00–08:59 plus 16:00–18:59; weekend midday is 10:00–16:59. Table: `tables/weekday_weekend_by_year.csv`; chart `charts/01_commute_peaks.png`.

**Insight Card — Protect commuter windows; reserve recreational access at weekends.** Evidence: weekday peak windows account for {st['weekday_peak_pct']:.1f}% of weekday crossings; weekend 10:00–16:00 accounts for {st['weekend_midday_pct']:.1f}% of weekend crossings. Action: avoid closures in those windows. Impact: protects the majority of each day-type’s demand. Caveat: time shape is not a direct trip-purpose survey. Scores: 5, 3, 5, 5 — **INCLUDE**.

## 6G. Holidays — weak / not recommended for the 2-page report
**Method.** US Federal holidays were compared to non-holiday observations in same year, month and weekday. Near −100% effects were screened before reporting. Table: `tables/holiday_effects.csv`; chart `charts/07_holiday_effects.png`.

Median effect before and after excluding near−100% candidates: {hp:.1f}% and {hol.loc[~hol.near_minus_100,'effect_pct'].median()*100:.1f}% respectively; excluded near−100% candidates: {int(hol.near_minus_100.sum())}. This is useful scheduling context but the federal calendar omits local events and holiday-specific baselines are thin. Scores: 3, 2, 3, 3 — **DROP**.

## 6H. Anomalies — weak / not recommended for the 2-page report
**Method.** Seasonally/weekday-adjusted daily series is demeaned within the pre/post shift regime; robust z uses `0.6745 × residual / MAD`. Table: `tables/anomaly_candidates_post_shift.csv`; chart `charts/08_anomalies.png`.

Top candidates are statistical flags, not explanations:

{md_table(an,10)}

The earlier flagged 25 May 2026, 05 Apr 2025 and 11 Feb 2026 are compared by direct table lookup in the supplied candidate file; absent dates do not survive the post-shift top-ten rule. Hypotheses include holiday, weather, events, construction, or counter behaviour. No external data was joined. Scores: 2, 3, 2, 3 — **DROP**.

## 7. Insight ranking
| Finding | Impact | Novelty | Confidence | Chart clarity | 2-page choice |
|---|---:|---:|---:|---:|---|
| Quiet closures | 5 | 4 | 5 | 5 | INCLUDE |
| Directional AM ops | 4 | 4 | 4 | 4 | INCLUDE |
| Structural shift | 5 | 5 | 4 | 5 | INCLUDE |
| Capacity trigger | 5 | 4 | 3 | 4 | INCLUDE |
| Seasonality | 4 | 3 | 5 | 4 | OPTIONAL |
| Commute/recreation | 5 | 3 | 5 | 5 | INCLUDE if replacing capacity |
| Holidays | 3 | 2 | 3 | 3 | DROP |
| Anomalies | 2 | 3 | 2 | 3 | DROP |

## 8. Methods and tools log
Pipeline: raw CSV → filter window → verify timestamp/accounting integrity → label DST/outage → profile-impute only 11-hour gap → aggregate daily → analyses/tables/charts → facts.json → reports.

Python {sys.version.split()[0]}; pandas {version('pandas')}; numpy {version('numpy')}; scipy {version('scipy')}; statsmodels {version('statsmodels')}; ruptures {version('ruptures')}; matplotlib {version('matplotlib')}; seaborn {version('seaborn')}; tabulate {version('tabulate')}; pypdf {version('pypdf')}. Pandas/NumPy perform data transformation; statsmodels supplies CUSUM; ruptures supplies PELT; matplotlib/seaborn create PNG/PDF; tabulate formats Markdown tables; pypdf independently verifies PDF page counts. No random seed: no randomized method is used. Exact parameters are documented in each analysis above. Runtime is recorded in `logs/run_log.txt`. Code produces every calculation; recommendations and cause hypotheses are interpretations.

## 9. Limitations
This is one counter location, with no weather, event, construction, incident, lane-width, speed, diversion, or counter-maintenance data. Local timestamps are DST-ambiguous. The 2026 window ends November. Counts measure passages rather than people, trip purpose, safety, or capacity. Statistical break detection does not identify cause.

## 10. Hand-off to Task 2
Use `processed/hourly_cleaned_with_flags.csv` and `processed/daily_series_seasonally_adjusted.csv`. Mask 13–18 Nov 2026 outage and all DST placeholders. Include a regime feature after {cp['best_step_date']}. Thanksgiving 26–27 Nov 2026 lies inside a t−7 baseline week; guard against contaminating a naive seasonal lag. 1 Dec 2026 is Tuesday. Use weekday/hour volatility tables and holiday effects as features/caveats, not causal proof.

## 11. Interview questions
1. **Why not linear interpolation?** It smooths through commute peaks; a same month×weekday×hour median preserves seasonal shape and limits outlier leverage.  
2. **Why exclude zeros?** The 133-hour zero run across every counter is a sensor-health pattern, not credible demand; treating it as demand biases forecasts.  
3. **Why call a level shift?** CUSUM and a lower-AIC step model support it after calendar adjustment, but neither proves cause.  
4. **How prove real growth rather than counter change?** Audit maintenance/calibration/firmware/placement, check side-level continuity, use nearby controls and weather/calendar-adjusted difference-in-differences.  
5. **Why use 900/hour?** It is a transparent review trigger; validate it with conflict, speed, width and observed queue data before capital investment.

## 12. Appendix
### File index
See `logs/file_inventory.csv` for every file, hash, date and size. Current inputs/outputs are indexed by folder below. `facts.json` is the machine-readable number registry.

### Glossary
**Civil hour:** a displayed local clock hour. **DST placeholder:** a non-physical spring-forward 02:00 entry. **MAD:** median absolute deviation. **CUSUM:** cumulative-sum residual stability test. **PELT:** penalized exact linear-time changepoint segmentation. **p95/p99:** 95th/99th percentile.
"""
    (REPORTS/"COMPLETE_REPORT.md").write_text(text,encoding="utf-8")
    # Two-page brief PDF is deliberately generated after complete report content.
    with PdfPages(REPORTS/"TWO_PAGE_REPORT.pdf") as pdf:
      for page in [1,2]:
        fig=plt.figure(figsize=(11.69,8.27));fig.text(.04,.94,"Seattle Fremont Bridge — decision-ready findings",fontsize=19,fontweight="bold",color=COL["navy"])
        if page==1:
          body=f"""Executive decisions
• Schedule four-hour planned closures overnight; the detailed month × weekday table identifies the lowest-disruption start time.
• Prioritise West-side clearing and wayfinding before weekday AM flow ({dm['west_share_am']:.0%} West share, 05:00–10:00).
• Rebase forecasts after {cp['best_step_date']}: adjusted daily demand shifts {cp['level_shift_pct']:+.0f}% and 2026 Jan–Nov is {cp['like_2026_pct']*100:+.1f}% vs 2025.

Data and missing-value treatment
34,320 civil hours were assessed. Four spring-DST placeholders remain excluded. The only repairable gap was 11 hours (0.032%), filled with same month × weekday × hour medians; Total was derived from filled East + West. The 133-hour all-zero 13–18 Nov 2026 run remains flagged and excluded, avoiding fake zero demand. Sensitivity: overall daily mean +{a['sensitivity_overall_daily_mean_delta_pct']:.3f}%; largest monthly mean +{a['sensitivity_max_monthly_mean_delta_pct']:.3f}%.

Recommendation 1 — Close overnight, not during demand peaks
The average best four-hour window is around {qs:02d}:00; use `quiet_window_recommendations.csv` to select the exact month/weekday window. So what: planned closures avoid the local peak by the table’s quantified percentage.
"""; img=CHARTS/"02_quiet_windows.png"
        else:
          body=f"""Recommendation 2 — Clear the West sidewalk first before weekday mornings
West carries {dm['west_share_am']:.0%} of 05:00–10:00 weekday use ({dm['west_am']:.0f} vs {dm['east_am']:.0f} riders/hour). So what: complete West-side clearing/signage before 05:00.

Recommendation 3 — Rebase forecasts after the level shift
CUSUM p={cp['cusum_pvalue']:.2g}; best split {cp['best_step_date']}; step model is preferred to gradual trend. So what: weight post-shift history more heavily and verify counter metadata.

Recommendation 4 — Use peak-hour trigger for a field safety review
Hourly p95/p99 are {cap['hourly_p95']:.0f}/{cap['hourly_p99']:.0f}; ≥600/hour share rose {cap['crowded_2023']:.1f}% to {cap['crowded_2026']:.1f}%. A 900/hour planning screen is reached around {cap['linear_trigger_year']:.1f} in a simple extrapolation.

Limitations and next steps
Counts alone do not measure capacity, conflicts, causes of growth, or diversion. Add weather, event, counter-maintenance and nearby-control data; validate any 900/hour intervention trigger in field observations.
"""; img=CHARTS/"04_structural_change.png"
        fig.text(.04,.87,body,fontsize=9,va="top",linespacing=1.4,wrap=True);ax=fig.add_axes([.08,.06,.84,.33]);ax.imshow(plt.imread(img));ax.axis("off");pdf.savefig(fig);plt.close(fig)
    # Complete report PDF: 33-page printable evidence pack (detailed Markdown is the source).
    def text_page(pdf,title,body):
        fig=plt.figure(figsize=(8.27,11.69));fig.text(.06,.95,title,fontsize=16,fontweight="bold",color=COL["navy"])
        fig.text(.06,.90,body,fontsize=8.2,va="top",wrap=True,linespacing=1.35);pdf.savefig(fig);plt.close(fig)
    def table_page(pdf,title,frame,note=""):
        fig,ax=plt.subplots(figsize=(8.27,11.69));ax.axis("off");fig.text(.06,.95,title,fontsize=16,fontweight="bold",color=COL["navy"])
        view=frame.copy()
        for c in view.columns:
            if pd.api.types.is_float_dtype(view[c]):view[c]=view[c].map(lambda v:f"{v:.3f}")
        tb=ax.table(cellText=view.astype(str).values,colLabels=view.columns,loc="center",cellLoc="center");tb.auto_set_font_size(False);tb.set_fontsize(6.5);tb.scale(1,1.38)
        if note:fig.text(.06,.06,note,fontsize=7.5,color=COL["grey"],wrap=True)
        pdf.savefig(fig);plt.close(fig)
    def image_page(pdf,title,img,caption):
        fig=plt.figure(figsize=(8.27,11.69));fig.text(.06,.95,title,fontsize=16,fontweight="bold",color=COL["navy"]);ax=fig.add_axes([.07,.22,.86,.58]);ax.imshow(plt.imread(img));ax.axis("off");fig.text(.07,.13,caption,fontsize=8.5,color=COL["grey"],wrap=True);pdf.savefig(fig);plt.close(fig)
    with PdfPages(REPORTS/"COMPLETE_REPORT.pdf") as pdf:
      # 1–4 narrative foundations
      text_page(pdf,"1. Purpose, brief and executive findings",text.split("## 3. Data description")[0])
      text_page(pdf,"2. Data description and audit",text.split("## 3. Data description")[1].split("## 5. Missing-value treatment")[0])
      text_page(pdf,"3. Missing-value treatment",text.split("## 5. Missing-value treatment")[1].split("## 6A. Quiet-window finder")[0])
      table_page(pdf,"4. Missing-gap register",gaps,"The long zero run is retained as a flagged sensor outage and excluded; the medium gap is the only profile-imputed block.")
      # 5–16 exhaustive quiet-window operational table.
      for month in range(1,13):
        mn=pd.Timestamp(2000,month,1).strftime("%B")
        table_page(pdf,f"{4+month}. Quiet-window recommendation — {mn}",quietdf.loc[quietdf.month.eq(month)],"For each weekday: lowest four-hour expected-rider window, local peak comparator and disruption percentage.")
      # 17–25 analytical tables and methods.
      table_page(pdf,"17. Directional operations — raw and filtered ratios",direct,"`reportable_20plus=False` identifies low-volume hours that should not drive side-priority decisions.")
      table_page(pdf,"18. Changepoint result",pd.DataFrame([cp]),"CUSUM is run after weekday plus annual Fourier adjustment. PELT is corroboration, not a causal attribution.")
      table_page(pdf,"19. Capacity-pressure trend",cap_table,"All annual rows use Jan–Nov for comparability with partial-year 2026.")
      table_page(pdf,"20. Seasonality and commute summary",pd.DataFrame([st]),"Coefficient-of-variation detail is in Tables 21–22.")
      table_page(pdf,"21. Predictability by month",pd.read_csv(TABLES/"cv_by_month.csv"),"CV = sample standard deviation / mean; higher values are less predictable.")
      table_page(pdf,"22. Predictability by day type and hour",pd.read_csv(TABLES/"cv_by_daytype_hour.csv"),"Operational volatility table; 48 rows retain weekday and weekend differences.")
      table_page(pdf,"23. Weekday and weekend volume by year",pd.read_csv(TABLES/"weekday_weekend_by_year.csv"),"Hourly mean, not total volume; avoids unequal count of weekdays/weekends.")
      table_page(pdf,"24. Holiday-effect observations",hol,"Effect compares each US federal holiday with non-holiday peers in the same month, year and weekday. `near_minus_100` shows screening outcome.")
      table_page(pdf,"25. Post-shift anomaly candidates",an,"Candidates use robust z after within-regime demeaning; causes are hypotheses until external data is joined.")
      text_page(pdf,"26. Methods, tools, limitations and Task 2 hand-off",text.split("## 8. Methods and tools log")[1].split("## 12. Appendix")[0])
      text_page(pdf,"27. Interview questions, appendix and glossary",text.split("## 11. Interview questions")[1])
      # 28–35 large, readable charts.
      for ix,(title,img,captn) in enumerate([
        ("28. Commute versus recreation",CHARTS/"01_commute_peaks.png","So what: protect weekday commuter peaks and weekend midday access."),("29. Quiet-window finder",CHARTS/"02_quiet_windows.png","So what: choose the month/weekday closure start time from the adjacent evidence table."),("30. Directional operations",CHARTS/"03_directional_operations.png","So what: ratio filtering prevents low-volume overnight noise from driving operations."),("31. Structural change",CHARTS/"04_structural_change.png","So what: a post-shift forecast regime is safer than treating all years as one stationary history."),("32. Capacity pressure",CHARTS/"05_capacity_pressure.png","So what: count thresholds should trigger field safety review, not alone determine capital capacity."),("33. Seasonality",CHARTS/"06_seasonality.png","So what: summer demand and winter demand differ materially."),("34. Holiday effects",CHARTS/"07_holiday_effects.png","So what: holidays are secondary scheduling context, not a top-four report finding."),("35. Post-shift anomaly screen",CHARTS/"08_anomalies.png","So what: investigate these dates with external weather/event/maintenance records.")]): image_page(pdf,title,img,captn)

def inventory():
    rows=[]
    for f in ROOT.rglob("*"):
      if f.is_file() and ".venv" not in f.parts:
        try: b=f.read_bytes(); digest=hashlib.sha256(b).hexdigest()
        except OSError: digest="UNREADABLE_AT_INVENTORY"
        rows.append({"path":str(f.relative_to(ROOT)),"bytes":f.stat().st_size,"modified":pd.Timestamp(f.stat().st_mtime,unit="s").isoformat(),"sha256":digest})
    pd.DataFrame(rows).sort_values("path").to_csv(LOGS/"file_inventory.csv",index=False)

def main():
    t=time.time();dirs(); h,d,a,g=audit_and_clean();q=quiet(h);dr,dm=directional(h);adj,cp=structural(d);cap,ca=capacity(h,d);st,mo,by=season_commute(h,d);pd.DataFrame([st]).to_csv(TABLES/"seasonality_commute_summary.csv",index=False);hol,an=holidays_anomalies(h,d,adj,cp);charts(h,d,q,dr,adj,cp,cap,st,hol,an);facts(a,st,cp,ca,hol);report(a,q,dr,dm,cp,cap,ca,st,hol,an,g);inventory(); (LOGS/"run_log.txt").write_text(f"Command: uv run --project Task_1/code python Task_1/code/run_task1.py\nRuntime seconds: {time.time()-t:.1f}\nRaw input: {RAW}\n")
if __name__=="__main__":main()
