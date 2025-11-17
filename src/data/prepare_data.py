"""prepare_data.py
Utilities to scan directories and produce a stable list of subject file entries.
"""
import os
import re
import glob
from typing import List, Dict, Tuple




def build_subject_entries(data_root: str) -> List[Dict[str, str]]:
    """Scan data directories and return a list of entries.


    Each entry is a dict: {"subj": ..., "pkl": ..., "mat": ..., "ply": ...}
    """
    raw_dir = os.path.join(data_root, 'raw')
    hrtf_dir = os.path.join(data_root, 'hrtf')
    mesh_dir = os.path.join(data_root, 'mesh')


    pkl_files = glob.glob(os.path.join(raw_dir, "pp*_original_labeled.pkl"))


    entries = []
    for f in pkl_files:
        m = re.search(r'(pp\d+)_original_labeled\.pkl', os.path.basename(f))
        if not m:
            continue
        subj = m.group(1)
        pkl_path = os.path.join(raw_dir, f"{subj}_original_labeled.pkl")
        mat_path = os.path.join(hrtf_dir, f"{subj}_HRIRs_median.mat")
        ply_path = os.path.join(mesh_dir, f"{subj}_original_labeled.ply")
        if os.path.exists(pkl_path) and os.path.exists(mat_path) and os.path.exists(ply_path):
            entries.append({'subj': subj, 'pkl': pkl_path, 'mat': mat_path, 'ply': ply_path})
        else:
            print(f"⚠️ Missing files for {subj}, skipping.")


    entries = sorted(entries, key=lambda e: e['subj'])
    print(f"✅ Found {len(entries)} complete subjects: {[e['subj'] for e in entries]}")
    return entries