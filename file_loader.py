
import os
import numpy as np
import pandas as pd


def load_raw_file(file_path: str):
    """
    Parse a raw dual-energy scan file.

    Returns
    -------
    img_he    : np.ndarray (float32)
    img_le    : np.ndarray (float32)
    base_name : str   – file path without extension
    """

    with open(file_path, "r", encoding="utf-8") as f:
        header_line = None
        for i, line in enumerate(f):
            if line.strip().startswith("Frame"):
                header_line = i
                break

    if header_line is None:
        raise ValueError("Frame header not found in file.")

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        engine="python",
        skiprows=header_line,
    )

    df["HighData_dec"] = df["HighData"].apply(lambda x: int(x, 16))
    df["LowData_dec"]  = df["LowData"].apply(lambda x: int(x, 16))

    high_data = np.array(df["HighData_dec"])
    low_data  = np.array(df["LowData_dec"])

    rows = int(len(high_data) / 192)

    img_he = high_data.reshape(rows, 192)[190:700, :]
    img_le = low_data.reshape(rows,  192)[190:700, :]

    base_name = os.path.splitext(file_path)[0]
    np.savetxt(base_name + "_HE.txt", img_he, delimiter=",", fmt="%.0f")
    np.savetxt(base_name + "_LE.txt", img_le, delimiter=",", fmt="%.0f")

    return (
        img_he.astype(np.float32),
        img_le.astype(np.float32),
        base_name,
    )
