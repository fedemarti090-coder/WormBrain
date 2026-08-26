import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection



data = pd.read_csv(r"C:\Users\utente\Desktop\progetti_html\__nodejs__\WormBrain\Data-Extract\neural-network\sinapsi-list.csv")

neuron_name = ['I1L', 'I1R', 'I2L', 'I2R', 'I3', 'I4', 'I5', 'I6', 'M1', 'M2L', 'M2R', 'M3L', 'M3R', 'M4', 'M5', 'MCL', 'MCR', 'MI', 'NSML', 'NSMR', 'ADFL', 'ADFR', 'ADLL', 'ADLR', 'ASEL', 'ASER', 'ASGL', 'ASGR', 'ASHL', 'ASHR', 'ASIL', 'ASIR', 'ASJL', 'ASJR', 'ASKL', 'ASKR', 'AWAL', 'AWAR', 'AWBL', 'AWBR', 'AWCL', 'AWCR', 'AFDL', 'AFDR', 'IL1DL', 'IL1DR', 'IL1L', 'IL1R', 'IL1VL', 'IL1VR', 'IL2DL', 'IL2DR', 'IL2L', 'IL2R', 'IL2VL', 'IL2VR', 'OLQDL', 'OLQDR', 'OLQVL', 'OLQVR', 'OLLL', 'OLLR', 'CEPDL', 'CEPDR', 'CEPVL', 'CEPVR', 'ALML', 'ALMR', 'AVM', 'PVM', 'ALNL', 'ALNR', 'PLNL', 'PLNR', 'FLPL', 'FLPR', 'BDUL', 'BDUR', 'SDQL', 'SDQR', 'PVDL', 'PVDR', 'BAGL', 'BAGR', 'URXL', 'URXR', 'URYDL', 'URYDR', 'URYVL', 'URYVR', 'AQR', 'PQR', 'AUAL', 'AUAR', 'ADEL', 'ADER', 'PDEL', 'PDER', 'PHAL', 'PHAR', 'PHBL', 'PHBR', 'PHCL', 'PHCR', 'AIAL', 'AIAR', 'AIBL', 'AIBR', 'AIYL', 'AIYR', 'AIZL', 'AIZR', 'ADAL', 'ADAR', 'AIML', 'AIMR', 'AINL', 'AINR', 'ALA', 'RIAL', 'RIAR', 'RIBL', 'RIBR', 'RICL', 'RICR', 'RIFL', 'RIFR', 'RIGL', 'RIGR', 'RIH', 'RIR', 'RIS', 'RMFL', 'RMFR', 'RMGL', 'RMGR', 'URBL', 'URBR', 'RIPL', 'RIPR', 'AVFL', 'AVFR', 'AVG', 'AVHL', 'AVHR', 'AVJL', 'AVJR', 'AVKL', 'AVKR', 'AVL', 'DVA', 'DVB', 'DVC', 'PVNL', 'PVNR', 'PVPL', 'PVPR', 'PVQL', 'PVQR', 'PVR', 'PVT', 'PVWL', 'PVWR', 'RID', 'PVCL', 'PVCR', 'AVAL', 'AVAR', 'AVBL', 'AVBR', 'AVDL', 'AVDR', 'AVEL', 'AVER', 'LUAL', 'LUAR', 'RIML', 'RIMR', 'RMDDL', 'RMDDR', 'RMDL', 'RMDR', 'RMDVL', 'RMDVR', 'RMED', 'RMEL', 'RMER', 'RMEV', 'RMHL', 'RMHR', 'RIVL', 'RIVR', 'URADL', 'URADR', 'URAVL', 'URAVR', 'SAADL', 'SAADR', 'SAAVL', 'SAAVR', 'SABD', 'SABVL', 'SABVR', 'SIADL', 'SIADR', 'SIAVL', 'SIAVR', 'SIBDL', 'SIBDR', 'SIBVL', 'SIBVR', 'SMBDL', 'SMBDR', 'SMBVL', 'SMBVR', 'SMDDL', 'SMDDR', 'SMDVL', 'SMDVR', 'DA01', 'DA02', 'DA03', 'DA04', 'DA05', 'DA06', 'DA07', 'DA08', 'DA09', 'PDA', 'DB01', 'DB02', 'DB03', 'DB04', 'DB05', 'DB06', 'DB07', 'AS01', 'AS02', 'AS03', 'AS04', 'AS05', 'AS06', 'AS07', 'AS08', 'AS09', 'AS10', 'AS11', 'PDB', 'DD01', 'DD02', 'DD03', 'DD04', 'DD05', 'DD06', 'VA01', 'VA02', 'VA03', 'VA04', 'VA05', 'VA06', 'VA07', 'VA08', 'VA09', 'VA10', 'VA11', 'VA12', 'VB01', 'VB02', 'VB03', 'VB04', 'VB05', 'VB06', 'VB07', 'VB08', 'VB09', 'VB10', 'VB11', 'VD01', 'VD02', 'VD03', 'VD04', 'VD05', 'VD06', 'VD07', 'VD08', 'VD09', 'VD10', 'VD11', 'VD12', 'VD13', 'HSNL', 'HSNR', 'VC01', 'VC02', 'VC03', 'VC04', 'VC05', 'VC06', 'pm1d', 'pm1vl', 'pm1vr', 'pm2d', 'pm2vl', 'pm2vr', 'pm3d', 'pm3vl', 'pm3vr', 'pm4d', 'pm4vl', 'pm4vr', 'pm5d', 'pm5vl', 'pm5vr', 'pm6d', 'pm6vl', 'pm6vr', 'pm7d', 'pm7vl', 'pm7vr', 'pm8', 'mc1dl', 'mc1dr', 'mc1v', 'mc2dl', 'mc2dr', 'mc2v', 'mc3dl', 'mc3dr', 'mc3v', 'PLML', 'PLMR', 'dBWML1', 'dBWML2', 'dBWML3', 'dBWML4', 'dBWML5', 'dBWML6', 'dBWML7', 'dBWML8', 'dBWML9', 'dBWML10', 'dBWML11', 'dBWML12', 'dBWML13', 'dBWML14', 'dBWML15', 'dBWML16', 'dBWML17', 'dBWML18', 'dBWML19', 'dBWML20', 'dBWML21', 'dBWML22', 'dBWML23', 'dBWML24', 'dBWMR1', 'dBWMR2', 'dBWMR3', 'dBWMR4', 'dBWMR5', 'dBWMR6', 'dBWMR7', 'dBWMR8', 'dBWMR9', 'dBWMR10', 'dBWMR11', 'dBWMR12', 'dBWMR13', 'dBWMR14', 'dBWMR15', 'dBWMR16', 'dBWMR17', 'dBWMR18', 'dBWMR19', 'dBWMR20', 'dBWMR21', 'dBWMR22', 'dBWMR23', 'dBWMR24', 'vBWML1', 'vBWML2', 'vBWML3', 'vBWML4', 'vBWML5', 'vBWML6', 'vBWML7', 'vBWML8', 'vBWML9', 'vBWML10', 'vBWML11', 'vBWML12', 'vBWML13', 'vBWML14', 'vBWML15', 'vBWML16', 'vBWML17', 'vBWML18', 'vBWML19', 'vBWML20', 'vBWML21', 'vBWML22', 'vBWML23', 'vBWMR1', 'vBWMR2', 'vBWMR3', 'vBWMR4', 'vBWMR5', 'vBWMR6', 'vBWMR7', 'vBWMR8', 'vBWMR9', 'vBWMR10', 'vBWMR11', 'vBWMR12', 'vBWMR13', 'vBWMR14', 'vBWMR15', 'vBWMR16', 'vBWMR17', 'vBWMR18', 'vBWMR19', 'vBWMR20', 'vBWMR21', 'vBWMR22', 'vBWMR23', 'vBWMR24', 'hyp', 'intL', 'intR', 'sph', 'anal', 'um2aL', 'um2aR', 'um1aL', 'um1aR', 'um1pL', 'um1pR', 'um2pL', 'um2pR', 'vm2aL', 'vm2aR', 'vm1aL', 'vm1aR', 'vm1pL', 'vm1pR', 'vm2pL', 'vm2pR', 'intestine']

N = len(neuron_name)

# Matrice di connessione
Network = np.zeros((N, N), dtype=int)
neuron_index = {name: i for i, name in enumerate(neuron_name)}

for _, row in data.iterrows():
    source = row["Source"].strip()
    target = row["Target"].strip()
    weight = int(row["Weight"])
    i = neuron_index[source]
    j = neuron_index[target]
    Network[i, j] = weight

# ------------------- POSIZIONI GRIGLIA -------------------
grid_size = int(np.ceil(np.sqrt(N)))
positions = {}
for idx, neuron in enumerate(neuron_name):
    row = idx // grid_size
    col = idx % grid_size
    positions[neuron] = (col, -row)
    



type_colors = {
  "Interneuron": [
    "red",
    [
      "ADAL",
      "ADAR",
      "AIAL",
      "AIAR",
      "AIBL",
      "AIBR",
      "AIML",
      "AIMR",
      "AINL",
      "AINR",
      "AIYL",
      "AIYR",
      "AIZL",
      "AIZR",
      "AVAL",
      "AVAR",
      "AVBL",
      "AVBR",
      "AVDL",
      "AVDR",
      "AVEL",
      "AVER",
      "AVFL",
      "AVFR",
      "AVG",
      "AVHL",
      "AVHR",
      "AVJL",
      "AVJR",
      "AVKL",
      "AVKR",
      "BDUL",
      "BDUR",
      "DVA",
      "DVC",
      "I1L",
      "I1R",
      "I2L",
      "I2R",
      "I3",
      "I4",
      "I5",
      "I6",
      "LUAL",
      "LUAR",
      "MI",
      "PVCL",
      "PVCR",
      "PVNL",
      "PVNR",
      "PVPL",
      "PVPR",
      "PVQL",
      "PVQR",
      "PVT",
      "PVWL",
      "PVWR",
      "RIAL",
      "RIAR",
      "RIBL",
      "RIBR",
      "RICL",
      "RICR",
      "RID",
      "RIFL",
      "RIFR",
      "RIGL",
      "RIGR",
      "RIH",
      "RIPL",
      "RIPR",
      "RIR",
      "RIS",
      "RIVL",
      "RIVR",
      "SAADL",
      "SAADR",
      "SAAVL",
      "SAAVR",
      "SABD",
      "SABVL",
      "SABVR",
      "SDQL",
      "SDQR",
      "SIADL",
      "SIADR",
      "SIAVL",
      "SIAVR",
      "SIBDL",
      "SIBDR",
      "SIBVL",
      "SIBVR",
      "URBL",
      "URBR",
      "URXL",
      "URXR"
    ]
  ],
  "SensoryNeuron": [
    "green",
    [
      "ADEL",
      "ADER",
      "ADFL",
      "ADFR",
      "ADLL",
      "ADLR",
      "AFDL",
      "AFDR",
      "ALML",
      "ALMR",
      "AQR",
      "ASEL",
      "ASER",
      "ASGL",
      "ASGR",
      "ASHL",
      "ASHR",
      "ASIL",
      "ASIR",
      "ASJL",
      "ASJR",
      "ASKL",
      "ASKR",
      "AVM",
      "AWAL",
      "AWAR",
      "AWBL",
      "AWBR",
      "AWCL",
      "AWCR",
      "BAGL",
      "BAGR",
      "CEPDL",
      "CEPDR",
      "CEPVL",
      "CEPVR",
      "FLPL",
      "FLPR",
      "IL2DL",
      "IL2DR",
      "IL2L",
      "IL2R",
      "IL2VL",
      "IL2VR",
      "OLLL",
      "OLLR",
      "PDEL",
      "PDER",
      "PHAL",
      "PHAR",
      "PHBL",
      "PHBR",
      "PHCL",
      "PHCR",
      "PLML",
      "PLMR",
      "PQR",
      "PVDL",
      "PVDR",
      "PVM",
      "PVR"
    ]
  ],
  "NeurUnkFunc": [
    "blue",
    [
      "ALA",
      "ALNL",
      "ALNR",
      "AUAL",
      "AUAR",
      "CANL",
      "CANR",
      "PLNL",
      "PLNR",
      "URYDL",
      "URYDR",
      "URYVL",
      "URYVR"
    ]
  ],
  "Motor Neuron": [
    "orange",
    [
      "AS1",
      "AS10",
      "AS11",
      "AS2",
      "AS3",
      "AS4",
      "AS5",
      "AS6",
      "AS7",
      "AS8",
      "AS9",
      "DA1",
      "DA2",
      "DA3",
      "DA4",
      "DA5",
      "DA6",
      "DA7",
      "DA8",
      "DA9",
      "DB1",
      "DB2",
      "DB3",
      "DB4",
      "DB5",
      "DB6",
      "DB7",
      "DD1",
      "DD2",
      "DD3",
      "DD4",
      "DD5",
      "DD6",
      "DVB",
      "HSNL",
      "HSNR",
      "M1",
      "M2L",
      "M2R",
      "M3L",
      "M3R",
      "M4",
      "M5",
      "PDA",
      "PDB",
      "RIML",
      "RIMR",
      "RMDDL",
      "RMDDR",
      "RMDL",
      "RMDR",
      "RMDVL",
      "RMDVR",
      "RMED",
      "RMEL",
      "RMER",
      "RMEV",
      "RMFL",
      "RMFR",
      "RMGL",
      "RMGR",
      "RMHL",
      "RMHR",
      "SMBDL",
      "SMBDR",
      "SMBVL",
      "SMBVR",
      "SMDDL",
      "SMDDR",
      "SMDVL",
      "SMDVR",
      "URADL",
      "URADR",
      "URAVL",
      "URAVR",
      "VA1",
      "VA10",
      "VA11",
      "VA12",
      "VA2",
      "VA3",
      "VA4",
      "VA5",
      "VA6",
      "VA7",
      "VA8",
      "VA9",
      "VB1",
      "VB10",
      "VB11",
      "VB2",
      "VB3",
      "VB4",
      "VB5",
      "VB6",
      "VB7",
      "VB8",
      "VB9",
      "VC1",
      "VC2",
      "VC3",
      "VC4",
      "VC5",
      "VC6",
      "VD1",
      "VD10",
      "VD11",
      "VD12",
      "VD13",
      "VD2",
      "VD3",
      "VD4",
      "VD5",
      "VD6",
      "VD7",
      "VD8",
      "VD9"
    ]
  ],
  "PolymodalNeuron": [
    "purple",
    [
      "AVL",
      "IL1DL",
      "IL1DR",
      "IL1L",
      "IL1R",
      "IL1VL",
      "IL1VR",
      "MCL",
      "MCR",
      "NSML",
      "NSMR",
      "OLQDL",
      "OLQDR",
      "OLQVL",
      "OLQVR"
    ]
  ]
}

neuron_colors = {}
for t, (color, neurons) in type_colors.items():
    for n in neurons:
        neuron_colors[n] = color

fig, ax = plt.subplots(figsize=(12,12))

for i, source in enumerate(neuron_name):
    for j, target in enumerate(neuron_name):
        if Network[i, j] != 0:
            x_start, y_start = positions[source]
            x_end, y_end = positions[target]
            ax.plot([x_start, x_end], [y_start, y_end], color='gray', alpha=0.3)
i = 0
for neuron, (x, y) in positions.items():
    color = neuron_colors.get(neuron, "black")

    ax.plot(x, y, 'o', color=color, markersize=8)
ax.set_aspect('equal')
ax.axis('off')
plt.title("Neuron Network")
plt.show()