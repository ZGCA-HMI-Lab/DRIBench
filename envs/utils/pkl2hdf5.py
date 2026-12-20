import h5py, pickle
import numpy as np
import os
import cv2
from collections.abc import Mapping, Sequence
import shutil
from .images_to_video import images_to_video


def images_encoding(imgs):
    encode_data = []
    padded_data = []
    max_len = 0
    for i in range(len(imgs)):
        success, encoded_image = cv2.imencode(".jpg", imgs[i])
        jpeg_data = encoded_image.tobytes()
        encode_data.append(jpeg_data)
        max_len = max(max_len, len(jpeg_data))
    # padding
    for i in range(len(imgs)):
        padded_data.append(encode_data[i].ljust(max_len, b"\0"))
    return encode_data, max_len


def parse_dict_structure(data):
    if isinstance(data, dict):
        parsed = {}
        for key, value in data.items():
            if isinstance(value, dict):
                parsed[key] = parse_dict_structure(value)
            elif isinstance(value, np.ndarray):
                parsed[key] = []
            else:
                parsed[key] = []
        return parsed
    else:
        return []


def append_data_to_structure(data_structure, data):
    for key in data_structure:
        if key in data:
            if isinstance(data_structure[key], list):
                # 如果是叶子节点，直接追加数据
                data_structure[key].append(data[key])
            elif isinstance(data_structure[key], dict):
                # 如果是嵌套字典，递归处理
                append_data_to_structure(data_structure[key], data[key])


def load_pkl_file(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    return data


def create_hdf5_from_dict(hdf5_group, data_dict):
    for key, value in data_dict.items():
        if isinstance(value, dict):
            subgroup = hdf5_group.create_group(key)
            create_hdf5_from_dict(subgroup, value)
        elif isinstance(value, list):
            value = np.array(value)
            if "rgb" in key:
                encode_data, max_len = images_encoding(value)
                hdf5_group.create_dataset(key, data=encode_data, dtype=f"S{max_len}")
            else:
                hdf5_group.create_dataset(key, data=value)
        else:
            return
            try:
                hdf5_group.create_dataset(key, data=str(value))
                print("Not np array")
            except Exception as e:
                print(f"Error storing value for key '{key}': {e}")


def pkl_files_to_hdf5_and_video(
    pkl_files,
    hdf5_path,
    video_path,
    video_cameras=None,
    robot_data_cameras=None,
):
    data_list = parse_dict_structure(load_pkl_file(pkl_files[0]))
    for pkl_file_path in pkl_files:
        pkl_file = load_pkl_file(pkl_file_path)
        append_data_to_structure(data_list, pkl_file)

    default_camera = "south_head_camera"
    if default_camera not in data_list["observation"]:
        raise KeyError("south_head_camera RGB data was not collected")
    images_to_video(
        np.array(data_list["observation"][default_camera]["rgb"]),
        out_path=video_path,
    )

    # Keep DRIBench's original episodeN.mp4 (head camera) for compatibility,
    # and optionally export named views from the same synchronized samples.
    if video_cameras:
        video_root, video_ext = os.path.splitext(video_path)
        for output_name, camera_name in video_cameras.items():
            camera_data = data_list["observation"].get(camera_name)
            if camera_data is None or "rgb" not in camera_data:
                raise KeyError(f"RGB data for video camera '{camera_name}' was not collected")
            named_video_path = f"{video_root}_{output_name}{video_ext}"
            images_to_video(np.array(camera_data["rgb"]), out_path=named_video_path)

    with h5py.File(hdf5_path, "w") as f:
        create_hdf5_from_dict(f, data_list)

    # Optionally emit one self-contained HDF5 per physical robot.  Each split
    # contains that robot's dual-arm targets/states/end poses and only its own
    # onboard cameras, while the combined DRIBench file remains unchanged.
    if robot_data_cameras:
        robot_data = data_list.get("robot_data", {})
        hdf5_root, hdf5_ext = os.path.splitext(hdf5_path)
        for robot_name, camera_names in robot_data_cameras.items():
            if robot_name not in robot_data:
                raise KeyError(
                    f"Robot data '{robot_name}' was requested but not collected"
                )
            split_data = {
                "joint_action": robot_data[robot_name]["joint_action"],
                "joint_state": robot_data[robot_name]["joint_state"],
                "endpose": robot_data[robot_name]["endpose"],
                "observation": {},
            }
            for camera_name in camera_names:
                camera_data = data_list["observation"].get(camera_name)
                if camera_data is None:
                    raise KeyError(
                        f"Camera '{camera_name}' for '{robot_name}' was not collected"
                    )
                split_data["observation"][camera_name] = camera_data
            split_path = f"{hdf5_root}_{robot_name}{hdf5_ext}"
            with h5py.File(split_path, "w") as split_file:
                create_hdf5_from_dict(split_file, split_data)


def process_folder_to_hdf5_video(
    folder_path,
    hdf5_path,
    video_path,
    video_cameras=None,
    robot_data_cameras=None,
):
    pkl_files = []
    for fname in os.listdir(folder_path):
        if fname.endswith(".pkl") and fname[:-4].isdigit():
            pkl_files.append((int(fname[:-4]), os.path.join(folder_path, fname)))

    if not pkl_files:
        raise FileNotFoundError(f"No valid .pkl files found in {folder_path}")

    pkl_files.sort()
    pkl_files = [f[1] for f in pkl_files]

    expected = 0
    for f in pkl_files:
        num = int(os.path.basename(f)[:-4])
        if num != expected:
            raise ValueError(f"Missing file {expected}.pkl")
        expected += 1

    pkl_files_to_hdf5_and_video(
        pkl_files,
        hdf5_path,
        video_path,
        video_cameras=video_cameras,
        robot_data_cameras=robot_data_cameras,
    )
