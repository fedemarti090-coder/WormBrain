from lxml import etree
import json
from pathlib import Path
import re

# Cartella contenente i file .morph.xml
folder = Path(r"C:\Users\utente\Desktop\progetti_html\__nodejs__\WormBrain\Data\new\CElegansNeuroML\CElegans\generatedMorphML")

# Cartella dove salvare i JSON
json_folder = Path(r"C:\Users\utente\Desktop\progetti_html\__nodejs__\WormBrain\Data-Extract\json")
json_folder.mkdir(exist_ok=True)

# Namespace definiti nel file XML
ns = {
    "m": "http://morphml.org/morphml/schema",
    "meta": "http://morphml.org/metadata/schema"
}

id = 0
for file_path in folder.glob("*.morph.xml"):
    try:
        tree = etree.parse(str(file_path))
        root = tree.getroot()

        # ---- CELL ----
        cell_elem = root.find("m:cells/m:cell", namespaces=ns)
        if cell_elem is None:
            print(f"Nessuna cella trovata in {file_path.name}, salto questo file.")
            continue

        # Nome della cella
        cell_name = cell_elem.get("name", file_path.stem)

        # Tipo di neurone dal testo dentro <meta:notes>
        notes_elem = cell_elem.find("meta:notes", namespaces=ns)
        neuron_type = notes_elem.text.strip() if notes_elem is not None else "Unknown"

        # Pulizia del nome per salvare il file
        safe_name = re.sub(r'[<>:"/\\|?*]', '_', cell_name)

        # ---- SEGMENTS ----
        segments = []
        for seg in cell_elem.findall("m:segments/m:segment", namespaces=ns):
            seg_dict = {
                "id": seg.get("id"),
                "name": seg.get("name"),
                "parent": seg.get("parent"),
                "cable": seg.get("cable")
            }
            prox = seg.find("m:proximal", namespaces=ns)
            if prox is not None:
                seg_dict["proximal"] = {k: float(prox.get(k)) for k in ["x", "y", "z", "diameter"]}
            dist = seg.find("m:distal", namespaces=ns)
            if dist is not None:
                seg_dict["distal"] = {k: float(dist.get(k)) for k in ["x", "y", "z", "diameter"]}
            segments.append(seg_dict)

        # ---- CABLES ----
        cables = []
        for cable in cell_elem.findall("m:cables/m:cable", namespaces=ns):
            cable_dict = {
                "id": cable.get("id"),
                "name": cable.get("name"),
                "groups": [g.text for g in cable.findall("meta:group", namespaces=ns)]
            }
            cables.append(cable_dict)

        # ---- RISULTATO FINALE ----
        result = {
            "cell": cell_name,
            "type": neuron_type,
            "segments": segments,
            "cables": cables
        }

        # Salva JSON su disco
        output_file = json_folder / f"{safe_name}.json"
        id += 1
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"JSON salvato in: {output_file}")

    except Exception as e:
        print(f"⚠ Errore con {file_path.name}: {e}")

print(f"Tot neuroni: {id}")