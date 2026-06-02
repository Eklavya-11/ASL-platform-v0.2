# SignLanguage MVP v0.2: System Architecture & Schemas

This document provides a detailed overview of the multi-lingual sign-to-sign and spoken-to-sign translation architecture.

---

## 📐 Multi-Lingual Sign-to-Sign Architecture

To support scaling to multiple spoken and sign languages (ASL, BSL, ISL, CSL, LSF), all translation data is stored as first-class translation pairs in a single database schema.

```mermaid
graph TD
    %% Collection Phase
    bsl_script[bsl_collect_data.py] -->|run_collection| CoreCollect[collect_pairs.py]
    isl_script[isl_collect_data.py] -->|run_collection| CoreCollect
    csl_script[csl_collect_data.py] -->|run_collection| CoreCollect
    lsf_script[lsf_collect_data.py] -->|run_collection| CoreCollect

    CoreCollect -->|Save Metadata| CSV[translation_dataset.csv]
    CoreCollect -->|Save Coordinates| NPY[Datasets/landmarks/pair_uuid.npy]
```

---

## 📊 Dataset Specifications

### 1. Master Metadata Table: `Datasets/translation_dataset.csv`
Every translation pair recorded is stored as a row in this table.

| Column | Type | Description |
| :--- | :--- | :--- |
| `pair_id` | UUID (string) | Unique identifier for the translation pair. |
| `pair_type` | string | Either `spoken_to_sign`, `sign_to_spoken`, or `sign_to_sign`. |
| `source_language` | string | Language code or sign dialect (e.g. `English`, `Hindi`, `ASL`, `BSL`, `ISL`). |
| `target_language` | string | Language code or sign dialect (e.g. `BSL`, `French`, `LSF`). |
| `source_data` | string | Text representation (spoken sentence or sign gloss label). |
| `target_data` | string | Text representation (spoken sentence or sign gloss label). |
| `source_landmarks_file` | string (path) | Relative file path to the source `.npy` landmarks array (empty if source is text). |
| `target_landmarks_file` | string (path) | Relative file path to the target `.npy` landmarks array (empty if target is text). |

### 2. Time-Series Landmark File: `Datasets/landmarks/{pair_id}_{source/target}.npy`
Sign recordings are stored as NumPy binary files.
- **Data Shape**: `(N, 21, 3)` where $N$ is the number of captured video frames (default 40), 21 represents the keypoint joints, and 3 represents the 3D spatial coordinate vectors `[x, y, z]`.
- **Coordinate System**: MediaPipe image coordinates normalized between `[0.0, 1.0]` relative to frame resolution.

---

## 🦴 Stickman Joint Kinematics

The React client's guide panel dynamically animates a full-body stickman figure and connects it to the orange hand skeleton.

### Joint Node Positions:
1. **Head ($H$)**: A circle centered at $(200, 70 + Nod)$ with a radius of $16$ pixels.
   - For nodding signs (YES/NO), the nod oscillates dynamically: $Nod = 5 \cdot \sin(\text{frameIndex} \cdot 0.5)$
2. **Collarbone ($C$)**: Located at $(200, 110 + Nod \cdot 0.5)$.
3. **Neck**: Line segment connecting $(H_x, H_y + 16)$ to $C$.
4. **Shoulders ($S_{left}, S_{right}$)**: Spaced horizontally from collarbone:
   - $S_{left} = (150, 110)$
   - $S_{right} = (250, 110)$
5. **Spine**: Line segment from $C$ to Pelvis $P = (200, 185)$.
6. **Hips ($H_{left}, H_{right}$)**: Horizontal line from $(170, 185)$ to $(230, 185)$.
7. **Left Arm (Inactive)**: Fixed shoulder-to-elbow-to-wrist links hanging naturally:
   - Left Elbow $E_{left} = (135, 165)$
   - Left Wrist $W_{left} = (130, 220)$
8. **Right Arm (Active)**: Elbow position computed dynamically relative to the moving hand wrist $W_{right} = (\text{wrist}_x, \text{wrist}_y)$:
   - Right Elbow $E_{right} = \left(\frac{250 + W_{right,x}}{2} + 15, \frac{110 + W_{right,y}}{2} + 20\right)$
   - Connected via shoulder-to-elbow and elbow-to-wrist lines.
