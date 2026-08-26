import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

# --- CARTELLA JSON NEURONI ---
json_folder = Path(r"C:\Users\utente\Desktop\progetti_html\__nodejs__\WormBrain\Data-Extract\json")
fig = go.Figure()

# --- CARICA NEURONI E CREA MAPPA POSIZIONI ---
neurons = {}  # cell_name -> dati segmenti e posizione media
max_neurons = 15  # Limite per test veloce
count = 0

for file_path in json_folder.glob("*.json"):
    if count >= max_neurons:
        break

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    segments = data.get("segments", [])
    
    xs, ys, zs = [], [], []
    for seg in segments:
        if "proximal" in seg and "distal" in seg:
            xs.extend([seg["proximal"]["x"], seg["distal"]["x"]])
            ys.extend([seg["proximal"]["y"], seg["distal"]["y"]])
            zs.extend([seg["proximal"]["z"], seg["distal"]["z"]])
            
            # disegna segmenti
            fig.add_trace(go.Scatter3d(
                x=[seg["proximal"]["x"], seg["distal"]["x"]],
                y=[seg["proximal"]["y"], seg["distal"]["y"]],
                z=[seg["proximal"]["z"], seg["distal"]["z"]],
                mode="lines",
                line=dict(width=3),
                name=data["cell"],
                showlegend=False
            ))
    
    if xs and ys and zs:
        avg_pos = {"x": sum(xs)/len(xs), "y": sum(ys)/len(ys), "z": sum(zs)/len(zs)}
        neurons[data["cell"]] = {"segments": segments, "pos": avg_pos}

    count += 1

print(f"Caricati {len(neurons)} neuroni (limitati a {max_neurons})")

# --- CARICA SINAPSI DAL CSV ---
csv_path = Path(r"C:\Users\utente\Desktop\progetti_html\__nodejs__\WormBrain\Data-Extract\sinapsi-list.csv")
df = pd.read_csv(csv_path)

# --- DISEGNA SINAPSI ---
for _, row in df.iterrows():
    src_name = row["Source"].strip()
    tgt_name = row["Target"].strip()
    
    if src_name in neurons and tgt_name in neurons:
        src = neurons[src_name]["pos"]
        tgt = neurons[tgt_name]["pos"]
        fig.add_trace(go.Scatter3d(
            x=[src["x"], tgt["x"]],
            y=[src["y"], tgt["y"]],
            z=[src["z"], tgt["z"]],
            mode="lines",
            line=dict(width=row["Weight"], color="red" if row["Type"]=="chemical" else "blue"),
            showlegend=False
        ))

# --- LAYOUT 3D ---
fig.update_layout(
    scene=dict(
        xaxis_title='X',
        yaxis_title='Y',
        zaxis_title='Z',
        aspectmode='data'
    ),
    title=f"C. elegans Neuron Morphology + Sinapsi (solo {max_neurons} neuroni)",
    showlegend=False
)

fig.show()