# LinkedIn Post Draft

I built a DFW Flight Trajectory Predictor: an interactive aerospace AI dashboard
that replays a DFW arrival flight and predicts where the aircraft will be five
minutes into the future.

The app compares a basic constant-motion predictor against an AI model, then
shows the predicted path, uncertainty cone, validation metrics, and a clearly
labeled synthetic route-drift anomaly test.

Why I built it:

- I wanted a project that combines aerospace engineering, flight operations,
  machine learning, and deployable software.
- I wanted the result to be more than a notebook: a recruiter can open the app,
  move through a flight replay, and immediately understand what the model is
  doing.
- I wanted to keep the data story honest. V1 uses a synthetic DFW arrivals
  fallback dataset so the full product works without private credentials, and
  the pipeline is structured for future OpenSky ADS-B data.

Tech stack:

- Python
- pandas / NumPy
- scikit-learn
- Plotly
- Streamlit
- Docker

Current result on the fallback dataset:

- Five-minute trajectory prediction
- Baseline vs AI model comparison
- Dark radar-style replay dashboard
- Uncertainty visualization
- Synthetic route-drift anomaly scoring

Next step: replace the fallback replay dataset with curated OpenSky historical
ADS-B arrivals into DFW.

Project: [GitHub link here]
Live app: [Streamlit Cloud link here]
