import json
from pathlib import Path
import plotly.graph_objects as go

# --- CARTELLA JSON NEURONI ---
json_folder = Path(r"C:\Users\utente\Desktop\progetti_html\__nodejs__\WormBrain\Data-Extract\json")
fig = go.Figure()

# --- COLORI PER TIPO ---
type_colors = {}  # mappa type -> colore
palette = [
    "red", "green", "blue", "orange", "purple", "brown", "pink", "cyan", "magenta", "yellow"
]
color_index = 0
i=1
for file_path in json_folder.glob("*.json"):
    print(f"Neuron Loaded {i}/302")
    i+=1
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    neuron_type = data.get("type", "Unknown")
    
    # assegna un colore al tipo se non esiste già
    if neuron_type not in type_colors:
        type_colors[neuron_type] = palette[color_index % len(palette)]
        color_index += 1
    
    color = type_colors[neuron_type]
    segments = data.get("segments", [])
    
    for seg in segments:
        prox = seg.get("proximal")
        dist = seg.get("distal")
        if prox and dist:
            fig.add_trace(go.Scatter3d(
                x=[prox["x"], dist["x"]],
                y=[prox["y"], dist["y"]],
                z=[prox["z"], dist["z"]],
                mode="lines",
                line=dict(width=3, color=color),
                name=neuron_type,
                showlegend=False
            ))

fig.update_layout(
    scene=dict(
        xaxis_title='X',
        yaxis_title='Y',
        zaxis_title='Z',
        aspectmode='data'
    ),
    title="C. elegans Neuron Morphology (colori per tipo)",
    showlegend=True
)

fig.show()