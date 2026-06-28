import os
import re
import pandas as pd
from typing import Optional, Tuple
from roi_analyzer import ROIResult


def parse_water_al(base_name: str) -> Tuple[Optional[float], Optional[float]]:
    name = os.path.basename(base_name)

    water = None
    for pattern in [
        r'water[\s_\(]+(\d+(?:\.\d+)?)', 
        r'water(\d+(?:\.\d+)?)',            
    ]:
        m = re.search(pattern, name, re.IGNORECASE)
        if m:
            water = float(m.group(1))
            break

    al = None
    for pattern in [
        r'(?<![a-zA-Z])AL[\s_\(]+(\d+(?:\.\d+)?)',  
        r'(\d+(?:\.\d+)?)\s*AL(?![a-zA-Z])',          
        r'(?<![a-zA-Z])AL(\d+(?:\.\d+)?)',           
    ]:
        m = re.search(pattern, name, re.IGNORECASE)
        if m:
            al = float(m.group(1))
            break

    return water, al


def save_to_excel(base_name: str, result: ROIResult) -> str:
    water_val, al_val = parse_water_al(base_name)

    st_he = (result.mean_wl_he + result.mean_wr_he) / 2.0
    st_le = (result.mean_wl_le + result.mean_wr_le) / 2.0

    df = pd.DataFrame([{
        "Water Left HE":  result.mean_wl_he,
        "Water Right HE": result.mean_wr_he,
        "Water Left LE":  result.mean_wl_le,
        "Water Right LE": result.mean_wr_le,
        "ST HE":          st_he,
        "ST LE":          st_le,
        "Aluminum HE":    result.mean_al_he,
        "Aluminum LE":    result.mean_al_le,
        "Water":          water_val,
        "AL":             al_val,
    }])

    file_name = base_name + "_results.xlsx"
    with pd.ExcelWriter(file_name, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)

    return file_name