# Bunawan Tricycle Passenger Demand Dashboard

**Research title:** Data Mining Tricycle Passenger Demand Patterns Across Selected Areas of Bunawan, Agusan del Sur Using K-Means Clustering

## Selected areas
San Andres, Kalingayan, Consuelo, Mambalili, Bunawan Brook, San Teodoro, Libertad, Poblacion, San Marcos, Hagnaya, and Nueva Era.

## Six dashboard modules
1. **Data Exploration:** dataset overview, summary statistics, trends, distributions, and missing-value analysis.
2. **Data Mining Analysis:** K-Means clustering on Passenger Count and Number of Tricycle Trips, cluster profiles, Elbow Method, and Silhouette Score.
3. **Interactive Visualization:** filters for selected area, date range, time period, and cluster; comparisons and drill-down.
4. **Interpretation and Insights:** explanations of cluster characteristics and area/time-period patterns.
5. **Decision Support:** observed-demand indicators and possible management actions for local planning discussions.
6. **Reporting:** downloadable filtered observations, cluster profiles, model evaluation, and area summaries.

## Required CSV headers
`Observation ID`, `Date of Observation`, `Selected Area`, `Time Period`, `Observation Interval`, `Passenger Count`, `Number of Tricycle Trips`

Use the selected-area spellings above. Time Period must be Morning, Afternoon, or Evening. Passenger Count and Number of Tricycle Trips must be numeric and non-negative.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`
4. Run `streamlit run app.py`
5. Open the local URL shown in the terminal (usually http://localhost:8501).

## Upload to GitHub
1. Extract this ZIP.
2. In your repository, choose **Add file → Upload files**.
3. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, and optionally `sample_dataset.csv` directly into the repository root.
4. Commit the files to the `main` branch. Do not upload only the ZIP file.

## Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io/ and sign in with GitHub.
2. Create/deploy an app and select your repository.
3. Choose branch `main`.
4. Set **Main file path** to `app.py` if it is in the repository root.
5. Click **Deploy**.

## Research data warning
If no CSV is uploaded, artificial demonstration records are generated to test the interface. They are **not actual field observations from Bunawan** and must not be reported as research findings. Upload verified primary observation records before interpreting results.

K-Means is an unsupervised clustering method, not a forecasting model. Use the Elbow Method and Silhouette Score to support the chosen number of clusters. Findings are descriptive and should be interpreted with the study's sampling limitations.
