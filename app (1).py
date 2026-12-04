import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Bunawan Tricycle Passenger Demand", page_icon="🚲", layout="wide")
st.title("🚲 Tricycle Passenger Demand Dashboard")
st.caption("Data Mining Tricycle Passenger Demand Patterns Across Selected Areas of Bunawan, Agusan del Sur Using K-Means Clustering")

AREAS = ["San Andres", "Kalingayan", "Consuelo", "Mambalili", "Bunawan Brook", "San Teodoro", "Libertad", "Poblacion", "San Marcos", "Hagnaya", "Nueva Era"]
PERIODS = ["Morning", "Afternoon", "Evening"]
COLS = ["Observation ID", "Date of Observation", "Selected Area", "Time Period", "Observation Interval", "Passenger Count", "Number of Tricycle Trips"]
NUM = ["Passenger Count", "Number of Tricycle Trips"]

@st.cache_data
def demo_data():
    rng = np.random.default_rng(24)
    factors = dict(zip(AREAS, [1.10,.85,1.00,1.15,.90,.80,.95,1.35,.88,.78,.92]))
    time_factors = {"Morning":1.10, "Afternoon":1.25, "Evening":.90}
    rows=[]
    start=pd.Timestamp("2026-10-01")
    for i in range(330):
        area=AREAS[i % len(AREAS)]
        period=rng.choice(PERIODS,p=[.35,.38,.27])
        trips=max(1,int(rng.poisson(5*factors[area]*time_factors[period])))
        passengers=max(0,int(rng.poisson(2*trips*factors[area])))
        rows.append([f"DEMO-{i+1:03d}",(start+pd.Timedelta(days=int(rng.integers(42)))).date(),area,period,
                     rng.choice(["15 minutes","30 minutes","1 hour"]),passengers,trips])
    return pd.DataFrame(rows,columns=COLS)

with st.sidebar:
    st.header("Dataset")
    file=st.file_uploader("Upload actual observation data (CSV)",type=["csv"])
    st.caption("If no file is uploaded, artificial demo data is shown for testing only.")
    k_choice=st.slider("Number of clusters (K)",2,8,3)

try:
    raw=pd.read_csv(file) if file else demo_data()
    raw.columns=[str(c).strip() for c in raw.columns]
except Exception as e:
    st.error(f"Cannot read CSV: {e}"); st.stop()

missing=[c for c in COLS if c not in raw.columns]
if missing:
    st.error("Missing CSV columns: "+", ".join(missing)); st.info("See README.md for the required CSV format."); st.stop()

missing_report=pd.DataFrame({"Column":raw.columns,"Missing Values":[int(raw[c].isna().sum()) for c in raw.columns],
                             "Missing (%)":[round(raw[c].isna().mean()*100,2) for c in raw.columns]})
duplicates=int(raw.duplicated().sum())
df=raw.copy()
df["Date of Observation"]=pd.to_datetime(df["Date of Observation"],errors="coerce")
for c in NUM: df[c]=pd.to_numeric(df[c],errors="coerce")
for c in ["Selected Area","Time Period","Observation Interval"]: df[c]=df[c].astype("string").str.strip()
lookup={a.casefold():a for a in AREAS}
df["Selected Area"]=df["Selected Area"].map(lambda x: lookup.get(str(x).strip().casefold(),str(x).strip()))
clean=df.dropna(subset=COLS).copy()
clean=clean[(clean["Passenger Count"]>=0)&(clean["Number of Tricycle Trips"]>=0)&clean["Selected Area"].isin(AREAS)&clean["Time Period"].isin(PERIODS)]
if clean.empty:
    st.error("No valid records remain. Check dates, counts, area names, and time periods."); st.stop()

scaled=StandardScaler().fit_transform(clean[NUM].astype(float))
max_k=min(8,len(clean)-1,clean[NUM].drop_duplicates().shape[0])
eval_rows=[]
if max_k>=2:
    for k in range(2,max_k+1):
        km=KMeans(n_clusters=k,random_state=42,n_init=10)
        labels=km.fit_predict(scaled)
        score=silhouette_score(scaled,labels) if len(set(labels))>1 else np.nan
        eval_rows.append({"K":k,"Inertia":km.inertia_,"Silhouette Score":score})
    evaluation=pd.DataFrame(eval_rows)
    selected_k=min(k_choice,max_k)
    model=KMeans(n_clusters=selected_k,random_state=42,n_init=10)
    clean["Cluster"]=model.fit_predict(scaled)
    sil=silhouette_score(scaled,clean["Cluster"]) if clean["Cluster"].nunique()>1 else np.nan
else:
    evaluation=pd.DataFrame(columns=["K","Inertia","Silhouette Score"]); selected_k=1; sil=np.nan; clean["Cluster"]=0

with st.sidebar:
    st.divider(); st.header("Filters")
    areas=st.multiselect("Selected Area",AREAS,default=AREAS)
    periods=st.multiselect("Time Period",PERIODS,default=PERIODS)
    clusters=st.multiselect("Cluster",sorted(clean["Cluster"].unique()),default=sorted(clean["Cluster"].unique()))
    dmin,dmax=clean["Date of Observation"].min().date(),clean["Date of Observation"].max().date()
    dates=st.date_input("Date range",value=(dmin,dmax),min_value=dmin,max_value=dmax)
if isinstance(dates,(tuple,list)) and len(dates)==2: d1,d2=dates
else: d1=d2=dates
view=clean[clean["Selected Area"].isin(areas)&clean["Time Period"].isin(periods)&clean["Cluster"].isin(clusters)&clean["Date of Observation"].dt.date.between(d1,d2)]
if view.empty: st.warning("No records match the selected filters."); st.stop()
if file: st.success(f"Loaded {len(clean)} valid observation records.")
else: st.warning("DEMONSTRATION DATA ONLY — artificial records for testing, not actual research findings.")

tabs=st.tabs(["1. Data Exploration","2. Data Mining Analysis","3. Interactive Visualization","4. Interpretation & Insights","5. Decision Support","6. Reporting"])

with tabs[0]:
    st.subheader("Dataset Overview")
    a,b,c,d=st.columns(4)
    a.metric("Observations",f"{len(view):,}"); b.metric("Total passengers",f"{int(view['Passenger Count'].sum()):,}")
    c.metric("Total trips",f"{int(view['Number of Tricycle Trips'].sum()):,}"); d.metric("Areas",view["Selected Area"].nunique())
    st.subheader("Summary Statistics"); st.dataframe(view[NUM].describe().round(2),use_container_width=True)
    l,r=st.columns(2)
    l.plotly_chart(px.histogram(view,x="Passenger Count",nbins=20,title="Passenger Count Distribution"),use_container_width=True)
    r.plotly_chart(px.histogram(view,x="Number of Tricycle Trips",nbins=20,title="Tricycle Trips Distribution"),use_container_width=True)
    trend=view.groupby(view["Date of Observation"].dt.date)["Passenger Count"].sum().reset_index(); trend.columns=["Date","Passenger Count"]
    st.plotly_chart(px.line(trend,x="Date",y="Passenger Count",markers=True,title="Passenger Demand Trend"),use_container_width=True)
    st.write(f"Original records: {len(raw)} | Duplicate rows: {duplicates} | Valid records after cleaning: {len(clean)}")
    st.subheader("Missing-Value Analysis"); st.dataframe(missing_report,use_container_width=True,hide_index=True)

with tabs[1]:
    st.subheader("K-Means Clustering")
    st.write("K-Means groups observation intervals using Passenger Count and Number of Tricycle Trips. Area and time period are retained for filtering and interpretation.")
    st.metric("Selected K",selected_k)
    if not evaluation.empty:
        l,r=st.columns(2)
        l.plotly_chart(px.line(evaluation,x="K",y="Inertia",markers=True,title="Elbow Method"),use_container_width=True)
        r.plotly_chart(px.line(evaluation,x="K",y="Silhouette Score",markers=True,title="Silhouette Score"),use_container_width=True)
        st.dataframe(evaluation.round(4),use_container_width=True,hide_index=True)
        st.metric("Selected K Silhouette Score",f"{sil:.3f}" if pd.notna(sil) else "Unavailable")
        st.caption("Use both metrics to justify K. The slider allows comparison; it does not automatically select the best K.")
    profiles=clean.groupby("Cluster",as_index=False).agg(Observations=("Observation ID","count"),Average_Passengers=("Passenger Count","mean"),Average_Trips=("Number of Tricycle Trips","mean"),Total_Passengers=("Passenger Count","sum"))
    profiles[["Average_Passengers","Average_Trips"]]=profiles[["Average_Passengers","Average_Trips"]].round(2)
    st.subheader("Cluster Profiles"); st.dataframe(profiles,use_container_width=True,hide_index=True)
    st.plotly_chart(px.scatter(clean,x="Passenger Count",y="Number of Tricycle Trips",color=clean["Cluster"].astype(str),hover_data=["Observation ID","Selected Area","Time Period"],title="K-Means Observation Groups",labels={"color":"Cluster"}),use_container_width=True)

with tabs[2]:
    st.subheader("Interactive Comparisons and Drill-Down")
    summary=view.groupby("Selected Area",as_index=False).agg(Passengers=("Passenger Count","sum"),Trips=("Number of Tricycle Trips","sum"))
    st.plotly_chart(px.bar(summary,x="Selected Area",y="Passengers",text_auto=True,title="Passenger Count Across Selected Areas"),use_container_width=True)
    bytime=view.groupby(["Selected Area","Time Period"],as_index=False)["Passenger Count"].sum()
    st.plotly_chart(px.bar(bytime,x="Selected Area",y="Passenger Count",color="Time Period",barmode="group",title="Passenger Activity by Area and Time Period"),use_container_width=True)
    area=st.selectbox("Drill down to area",AREAS); detail=view[view["Selected Area"]==area]
    if detail.empty: st.info("No observations for this area with the current filters.")
    else:
        st.write(f"{area}: {len(detail)} observations, {int(detail['Passenger Count'].sum())} passengers, {int(detail['Number of Tricycle Trips'].sum())} trips.")
        st.dataframe(detail[COLS+["Cluster"]],use_container_width=True,hide_index=True)

with tabs[3]:
    st.subheader("Interpretation and Insights")
    avgp, avgt=clean["Passenger Count"].mean(),clean["Number of Tricycle Trips"].mean()
    cp=clean.groupby("Cluster").agg(Observations=("Observation ID","count"),Passengers=("Passenger Count","mean"),Trips=("Number of Tricycle Trips","mean")).reset_index()
    for _,row in cp.iterrows():
        if row.Passengers>=avgp and row.Trips>=avgt: meaning="higher-than-average passenger and trip activity"
        elif row.Passengers<avgp and row.Trips<avgt: meaning="lower-than-average passenger and trip activity"
        elif row.Passengers>=avgp: meaning="higher passenger count but lower trip count than average"
        else: meaning="lower passenger count but higher trip count than average"
        st.markdown(f"**Cluster {int(row.Cluster)}:** {int(row.Observations)} records; average {row.Passengers:.2f} passengers and {row.Trips:.2f} trips — {meaning}.")
    am=clean.groupby("Selected Area")["Passenger Count"].mean().sort_values(ascending=False)
    tm=clean.groupby("Time Period")["Passenger Count"].mean().sort_values(ascending=False)
    st.write(f"Highest average passenger count by area: **{am.index[0]}** ({am.iloc[0]:.2f}).")
    st.write(f"Highest average passenger count by time period: **{tm.index[0]}** ({tm.iloc[0]:.2f}).")
    st.caption("Descriptive patterns only; these are not forecasts and depend on the actual uploaded observations.")

with tabs[4]:
    st.subheader("Decision Support")
    st.write("Use these indicators as supporting information for discussions among drivers, operators, barangay officials, and the Municipal Government of Bunawan.")
    ast=clean.groupby("Selected Area",as_index=False).agg(Average_Passengers=("Passenger Count","mean"),Average_Trips=("Number of Tricycle Trips","mean"),Observation_Count=("Observation ID","count")).sort_values("Average_Passengers",ascending=False)
    high,low=ast.iloc[0],ast.iloc[-1]; tm=clean.groupby("Time Period")["Passenger Count"].mean().sort_values(ascending=False)
    st.markdown(f"- **Higher observed demand to monitor:** {high['Selected Area']} (average {high['Average_Passengers']:.2f} passengers per observation). Review whether trip availability during busy intervals is adequate.")
    st.markdown(f"- **Lower observed demand:** {low['Selected Area']} (average {low['Average_Passengers']:.2f}). Review observation coverage and local service needs before changing service.")
    st.markdown(f"- **Time period to monitor:** {tm.index[0]} has the highest average passenger count ({tm.iloc[0]:.2f}). Additional observations can help confirm this pattern.")
    st.markdown("- **Possible action:** Share area, time-period, and cluster summaries with local stakeholders to support transportation-planning discussions. Validate proposed actions with further observations.")
    st.dataframe(ast.round(2),use_container_width=True,hide_index=True)

with tabs[5]:
    st.subheader("Downloadable Reports")
    report=view.groupby("Selected Area",as_index=False).agg(Observation_Count=("Observation ID","count"),Total_Passengers=("Passenger Count","sum"),Total_Trips=("Number of Tricycle Trips","sum"),Average_Passengers=("Passenger Count","mean"))
    report["Average_Passengers"]=report["Average_Passengers"].round(2)
    st.dataframe(report,use_container_width=True,hide_index=True)
    st.download_button("Download filtered observations",view[COLS+["Cluster"]].to_csv(index=False).encode(),"filtered_observations.csv","text/csv")
    st.download_button("Download cluster profiles",profiles.to_csv(index=False).encode(),"cluster_profiles.csv","text/csv")
    st.download_button("Download K-Means evaluation",evaluation.to_csv(index=False).encode(),"kmeans_evaluation.csv","text/csv")
    st.download_button("Download area summary",report.to_csv(index=False).encode(),"selected_area_summary.csv","text/csv")

st.divider()
st.caption("Capstone dashboard prototype. Replace demonstration records with verified primary observation data before reporting findings.")
