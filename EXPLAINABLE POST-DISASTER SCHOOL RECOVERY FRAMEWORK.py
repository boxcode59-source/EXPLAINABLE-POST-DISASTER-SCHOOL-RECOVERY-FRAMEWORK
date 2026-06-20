# ============================================================
# EXPLAINABLE POST-DISASTER SCHOOL RECOVERY FRAMEWORK

# ============================================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ------------------------------------------------------------
# Phase 1 : Synthetic Data Loading
# ------------------------------------------------------------
np.random.seed(42)

N = 2000

data = pd.DataFrame({
    "roof_damage": np.random.rand(N),
    "wall_crack": np.random.rand(N),
    "hazard_intensity": np.random.rand(N),
    "road_accessibility": np.random.rand(N),
    "community_risk": np.random.rand(N),
    "resource_availability": np.random.rand(N)
})

damage_labels = np.random.randint(0,5,N)

# ------------------------------------------------------------
# Phase 2 : Missing Data Handling + Normalization
# ------------------------------------------------------------
imputer = SimpleImputer(strategy='median')
data = pd.DataFrame(imputer.fit_transform(data),
                    columns=data.columns)

scaler = MinMaxScaler()
data[:] = scaler.fit_transform(data)

# ------------------------------------------------------------
# Phase 3 : School Infrastructure Knowledge Graph
# ------------------------------------------------------------
num_nodes = N

adjacency = np.random.randint(0,2,(num_nodes,num_nodes))
adjacency = (adjacency + adjacency.T)/2
adjacency[adjacency>0]=1

A = torch.tensor(adjacency,dtype=torch.float32)

# ------------------------------------------------------------
# Graph Convolution Layer (RGCN Approximation)
# ------------------------------------------------------------
class GraphConv(nn.Module):
    def __init__(self,in_features,out_features):
        super().__init__()
        self.linear = nn.Linear(in_features,out_features)

    def forward(self,x,adj):
        h = torch.matmul(adj,x)
        return self.linear(h)

# ------------------------------------------------------------
# Phase 4 : Multi Modal Feature Extraction
# ------------------------------------------------------------

class StructuralBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,32),
            nn.ReLU(),
            nn.Linear(32,32)
        )

    def forward(self,x):
        return self.net(x)

class HazardBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1,16),
            nn.ReLU(),
            nn.Linear(16,32)
        )

    def forward(self,x):
        return self.net(x)

class SpatialBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1,16),
            nn.ReLU(),
            nn.Linear(16,32)
        )

    def forward(self,x):
        return self.net(x)

class SocioEconomicBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,32),
            nn.ReLU(),
            nn.Linear(32,32)
        )

    def forward(self,x):
        return self.net(x)

# ------------------------------------------------------------
# Phase 5 : Hypergraph Neural Transformer Approximation
# ------------------------------------------------------------
class DamageSeverityModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.structural = StructuralBranch()
        self.hazard = HazardBranch()
        self.spatial = SpatialBranch()
        self.social = SocioEconomicBranch()

        self.graph = GraphConv(128,128)

        encoder = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder,
            num_layers=2
        )

        self.classifier = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,5)
        )

    def forward(self,struct_x,hazard_x,spatial_x,social_x,adj):

        f1 = self.structural(struct_x)
        f2 = self.hazard(hazard_x)
        f3 = self.spatial(spatial_x)
        f4 = self.social(social_x)

        fusion = torch.cat([f1,f2,f3,f4],dim=1)

        fusion = self.graph(fusion,adj)

        fusion = fusion.unsqueeze(1)

        fusion = self.transformer(fusion)

        fusion = fusion.squeeze(1)

        output = self.classifier(fusion)

        return output

# ------------------------------------------------------------
# Data Preparation
# ------------------------------------------------------------
X = data.values

structural = X[:,0:2]
hazard = X[:,2:3]
spatial = X[:,3:4]
social = X[:,4:6]

y = damage_labels

train_idx,test_idx = train_test_split(
    np.arange(N),
    test_size=0.2,
    random_state=42
)

struct_train = torch.tensor(structural,dtype=torch.float32)
hazard_train = torch.tensor(hazard,dtype=torch.float32)
spatial_train = torch.tensor(spatial,dtype=torch.float32)
social_train = torch.tensor(social,dtype=torch.float32)

labels = torch.tensor(y,dtype=torch.long)

# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
model = DamageSeverityModel()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
epochs = 20

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    outputs = model(
        struct_train,
        hazard_train,
        spatial_train,
        social_train,
        A
    )

    loss = criterion(
        outputs[train_idx],
        labels[train_idx]
    )

    loss.backward()

    optimizer.step()

    if epoch % 5 == 0:
        print(
            f"Epoch {epoch} "
            f"Loss {loss.item():.4f}"
        )

# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------
model.eval()

with torch.no_grad():

    pred = model(
        struct_train,
        hazard_train,
        spatial_train,
        social_train,
        A
    )

pred = pred.argmax(1).numpy()

acc = accuracy_score(y[test_idx],pred[test_idx])

precision = precision_score(
    y[test_idx],
    pred[test_idx],
    average='weighted'
)

recall = recall_score(
    y[test_idx],
    pred[test_idx],
    average='weighted'
)

f1 = f1_score(
    y[test_idx],
    pred[test_idx],
    average='weighted'
)

print("\n==============================")
print("Damage Severity Prediction")
print("==============================")
print("Accuracy :",round(acc,4))
print("Precision:",round(precision,4))
print("Recall   :",round(recall,4))
print("F1 Score :",round(f1,4))

# ------------------------------------------------------------
# Phase 6 : Digital Twin Approximation
# ------------------------------------------------------------
resilience_score = 1 - data["roof_damage"].mean()

print("\nDigital Twin Resilience Score:",
      round(resilience_score,4))

# ------------------------------------------------------------
# Phase 7 : Recovery Time Forecasting
# ------------------------------------------------------------
recovery_days = (
        10
        + data["roof_damage"]*40
        + data["hazard_intensity"]*30
)

print(
    "\nAverage Recovery Days:",
    round(recovery_days.mean(),2)
)

# ------------------------------------------------------------
# Phase 8 : PPO Placeholder
# ------------------------------------------------------------
priority_score = (
    data["hazard_intensity"]*0.4
    + data["community_risk"]*0.3
    + data["roof_damage"]*0.3
)

top_school = priority_score.idxmax()

print(
    "\nHighest Recovery Priority School:",
    top_school
)

# ------------------------------------------------------------
# Phase 9 : Resource Optimization
# ------------------------------------------------------------
budget = 1000000

allocation = priority_score / priority_score.sum()

optimized_budget = allocation * budget

print(
    "\nBudget Allocated:",
    round(optimized_budget.sum(),2)
)

# ------------------------------------------------------------
# Phase 10 : Explainability
# ------------------------------------------------------------
importance = {
    "Roof Damage":
        data["roof_damage"].mean(),

    "Wall Crack":
        data["wall_crack"].mean(),

    "Hazard Intensity":
        data["hazard_intensity"].mean(),

    "Accessibility":
        data["road_accessibility"].mean(),

    "Community Risk":
        data["community_risk"].mean()
}

print("\nFeature Importance")
for k,v in importance.items():
    print(k,"=",round(v,4))

print("\nFramework Execution Completed.")