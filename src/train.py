"""
train.py - trains a RandomForestRegressor on data/zomato_sample.csv
Creates artifacts/ model.pkl and artifacts/scaler.pkl
Run: python src/train.py
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT/"data"/"zomato_sample.csv")

X = data[["votes","reviews","rating","has_online_order","has_table_booking"]]
y = data["approx_cost_for_two"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# save artifacts
art = ROOT/"artifacts"
art.mkdir(exist_ok=True)
with open(art/"model.pkl","wb") as f:
    pickle.dump(model,f)
with open(art/"scaler.pkl","wb") as f:
    pickle.dump(scaler,f)

print("Training complete. Artifacts saved to", art)
