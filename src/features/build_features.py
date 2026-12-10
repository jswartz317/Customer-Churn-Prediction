import pandas as pd

def add_domain_features(df):
    out = df.copy()
    spend = pd.to_numeric(out["Total Spend"], errors="coerce").fillna(0.0)
    tenure = pd.to_numeric(out["Tenure"], errors="coerce").fillna(0.0)
    usage = pd.to_numeric(out["Usage Frequency"], errors="coerce").fillna(0.0)
    calls = pd.to_numeric(out["Support Calls"], errors="coerce").fillna(0.0)
    out["spend_per_tenure"] = spend / (tenure + 1.0)
    out["spend_per_usage"] = spend / (usage + 1.0)
    out["calls_per_tenure"] = calls / (tenure + 1.0)
    out["calls_per_spend"] = calls / (spend + 1.0)
    return out
