rm -rf data/raw_trajectories && mkdir -p data/raw_trajectories
git clone --depth 1 https://github.com/abduallahmohamed/Social-STGCNN.git data/raw_trajectories/eth_ucy &&
git clone --depth 1 https://github.com/ykotseruba/JAAD.git data/raw_trajectories/jaad &&

python3 - << 'EOF'
import pathlib, xml.etree.ElementTree as ET
import numpy as np

work_dir = pathlib.Path("data/raw_trajectories")
trajectories = []
TARGET_FPS = 2.5

def make_record(source: str, agent_id: str, frames: np.ndarray, coords: np.ndarray, native_fps: float):
    order = np.argsort(frames)
    frames = frames[order]
    coords = coords[order]

    uniq_frames, uniq_idx = np.unique(frames, return_index=True)
    frames = uniq_frames
    coords = coords[uniq_idx]
    if len(frames) < 20:
        return None

    dt = np.zeros(len(frames), dtype=np.float32)
    dt[1:] = (frames[1:] - frames[:-1]).astype(np.float32) / native_fps

    # Split tracks at gaps > 4.0s and retain the longest contiguous track
    breaks = np.where(dt > 4.0)[0]
    if len(breaks) > 0:
        splits = np.split(np.arange(len(frames)), breaks)
        longest = max(splits, key=len)
        if len(longest) < 20:
            return None
        frames = frames[longest]
        coords = coords[longest]
        dt = np.zeros(len(frames), dtype=np.float32)
        dt[1:] = (frames[1:] - frames[:-1]).astype(np.float32) / native_fps

    pos_x = coords[:, 0].astype(np.float32)
    pos_y = coords[:, 1].astype(np.float32)

    vx = np.zeros_like(pos_x)
    vy = np.zeros_like(pos_y)
    ax = np.zeros_like(pos_x)
    ay = np.zeros_like(pos_y)

    safe_dt = np.where(dt[1:] > 1e-6, dt[1:], 1.0 / TARGET_FPS)
    vx[1:] = (pos_x[1:] - pos_x[:-1]) / safe_dt
    vy[1:] = (pos_y[1:] - pos_y[:-1]) / safe_dt
    ax[1:] = (vx[1:] - vx[:-1]) / safe_dt
    ay[1:] = (vy[1:] - vy[:-1]) / safe_dt

    return {
        "source": source,
        "agent_id": agent_id,
        "pos": np.stack([pos_x, pos_y], axis=-1).astype(np.float32),
        "motion": np.stack([pos_x, pos_y, vx, vy, ax, ay], axis=-1).astype(np.float32),
        "dt": dt,
    }

# 1. Parse ETH/UCY (columns: frame_id, ped_id, x, y; frame_id steps by 10 at 25 Hz = 2.5 FPS)
eth_root = work_dir / "eth_ucy" / "datasets"
eth_count = 0
for scene in ["eth", "hotel", "univ", "zara1", "zara2"]:
    scene_dir = eth_root / scene
    if not scene_dir.exists():
        continue
    agent_rows = {}
    for txt_file in sorted(scene_dir.rglob("*.txt")):
        data = np.loadtxt(txt_file)
        if data.ndim == 1:
            data = data[None, :]
        for row in data:
            f_id, p_id, x, y = int(row[0]), int(row[1]), float(row[2]), float(row[3])
            key = f"{txt_file.stem}_{p_id}"
            agent_rows.setdefault(key, []).append((f_id, x, y))

    for key, pts in agent_rows.items():
        arr = np.asarray(pts, dtype=np.float64)
        rec = make_record(
            source=scene.upper(),
            agent_id=f"{scene.upper()}_{key}",
            frames=arr[:, 0].astype(np.int64),
            coords=arr[:, 1:3],
            native_fps=25.0,
        )
        if rec is not None:
            trajectories.append(rec)
            eth_count += 1

# 2. Parse JAAD 2.0 XML annotations (30 FPS subsampled every 12 frames = 2.5 FPS, normalized by W/H)
jaad_ann_dir = work_dir / "jaad" / "annotations"
jaad_count = 0
for xml_file in sorted(jaad_ann_dir.glob("*.xml")):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    vid_id = xml_file.stem
    size_el = root.find("./meta/task/original_size")
    width = float(size_el.find("width").text) if size_el is not None else 1920.0
    height = float(size_el.find("height").text) if size_el is not None else 1080.0

    for track in root.findall("./track"):
        if track.get("label") not in ("pedestrian", "ped"):
            continue
        pts = []
        ped_id = None
        for box in track.findall("./box"):
            if box.get("outside") == "1":
                continue
            frame = int(box.get("frame"))
            if frame % 12 != 0:
                continue
            x1, y1 = float(box.get("xtl")), float(box.get("ytl"))
            x2, y2 = float(box.get("xbr")), float(box.get("ybr"))
            cx = 0.5 * (x1 + x2) / width
            cy = 0.5 * (y1 + y2) / height
            if ped_id is None:
                id_attr = box.find("./attribute[@name='id']")
                ped_id = id_attr.text.strip() if (id_attr is not None and id_attr.text) else track.get("id")
            pts.append((frame, cx, cy))

        if len(pts) >= 20:
            arr = np.asarray(pts, dtype=np.float64)
            rec = make_record(
                source="JAAD",
                agent_id=f"JAAD_{vid_id}_{ped_id}",
                frames=arr[:, 0].astype(np.int64),
                coords=arr[:, 1:3],
                native_fps=30.0,
            )
            if rec is not None:
                trajectories.append(rec)
                jaad_count += 1

out_npz = pathlib.Path("data/eth_ucy_jaad.npz")
np.savez_compressed(out_npz, trajectories=np.asarray(trajectories, dtype=object))
print(f"Saved {out_npz} ({out_npz.stat().st_size:,} bytes): {eth_count} ETH/UCY agents + {jaad_count} JAAD agents = {len(trajectories)} total trajectories.")
EOF


