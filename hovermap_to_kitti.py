import numpy as np
import laspy
import os
import pandas as pd
import shutil
from scipy.spatial.transform import Rotation
import time
import glob
import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Hovermap pointclouds into KITTI format."
    )
    parser.add_argument(
        "hovermap_path",
        type=str,
        help="Path to the Hovermap output directory (the path to the first-level Output folder is sufficient)."
    )
    parser.add_argument(
        "outputpath",
        type=str,
        help="Path to the output directory for KITTI-format files."
    )
    return parser.parse_args()



def split_traj_100ms(traj):

    traj["gpstime"] = traj["gpstime"].round(1)   # 10hz


    traj = traj.drop_duplicates(subset=['gpstime'], keep='first')

    return traj


def quat_to_rotmat_batch(quats):
    """
    quats: (N,4) 数组，每行 [w, x, y, z]
    返回: (N,3,3) 旋转矩阵 R_w_s
    """
    quats = np.asarray(quats, dtype=np.float64)
    # 正规化
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / norms

    w = quats[:, 0]
    x = quats[:, 1]
    y = quats[:, 2]
    z = quats[:, 3]

    R = np.empty((quats.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2*(y**2 + z**2)
    R[:, 0, 1] = 2*(x*y - z*w)
    R[:, 0, 2] = 2*(x*z + y*w)

    R[:, 1, 0] = 2*(x*y + z*w)
    R[:, 1, 1] = 1 - 2*(x**2 + z**2)
    R[:, 1, 2] = 2*(y*z - x*w)

    R[:, 2, 0] = 2*(x*z - y*w)
    R[:, 2, 1] = 2*(y*z + x*w)
    R[:, 2, 2] = 1 - 2*(x**2 + y**2)

    return R



def quat_to_rotmat(w, x, y, z):
    """把四元数 (w, x, y, z) 转成 3x3 旋转矩阵"""
    # q = np.array([w, x, y, z], dtype=np.float64)
    # q = q / np.linalg.norm(q)  # 正规化一下，防止有点漂
    #
    # w, x, y, z = q
    # R = np.array([
    #     [1 - 2*(y**2 + z**2),     2*(x*y - z*w),         2*(x*z + y*w)],
    #     [2*(x*y + z*w),           1 - 2*(x**2 + z**2),   2*(y*z - x*w)],
    #     [2*(x*z - y*w),           2*(y*z + x*w),         1 - 2*(x**2 + y**2)]
    # ], dtype=np.float64)

    q = [x, y, z, w]

    R = Rotation.from_quat(q).as_matrix()

    return R




def split_pointcloud_with_gps_time_fast(traj, pointcloud,out_dir):
    # 轨迹时间段边界（升序）
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    os.makedirs(out_dir, exist_ok=True)

    velodyne_dir = os.path.join(out_dir, "velodyne")
    os.makedirs(velodyne_dir, exist_ok=True)



    time_intervals = traj['gpstime'].values.astype(np.float64)

    gps_times = pointcloud["gps_time"].astype(np.float64)

    # X, Y, Z, intensity
    # X = pointcloud.x
    # Y = pointcloud["Y"]
    # Z = pointcloud["Z"]

    XYZ = pointcloud.xyz
    I = pointcloud["intensity"].reshape(-1, 1)

    # 对每个点的 gps_time，在 time_intervals 里找到插入位置
    # bin_idx = 插入位置 - 1，就是该点属于的时间段下标
    # 例：time_intervals = [10, 20, 30]
    #     gps_time = 15 -> searchsorted(..., side='right')=1 -> bin_idx=0 -> 落在[10,20)
    bin_idx = np.searchsorted(time_intervals, gps_times, side="right") - 1


    # 取出有效traj




    # 只保留真正落在 [time[i], time[i+1]) 的点
    # 也就是 0 <= bin_idx < len(time_intervals)-1
    valid_mask = (bin_idx >= 0) & (bin_idx < len(time_intervals) - 1)
    bin_idx = bin_idx[valid_mask]

    # 取出对应点的坐标和强度，拼成 N×4 矩阵
    # points_xyzi = np.stack(
    #     [X[valid_mask], Y[valid_mask], Z[valid_mask], I[valid_mask]],
    #     axis=1
    # )

    points_xyzi = np.concatenate(
            [XYZ[valid_mask], I[valid_mask]],
            axis=1
        )

    #  变到传感器坐标系
    #t_all = traj[['x', 'y', 'z']].values.astype(np.float64)  # (M,3)
    #q_all = traj[['rot.w', 'rot.x', 'rot.y', 'rot.z']].values  # (M,4)
    #R_all = quat_to_rotmat_batch(q_all)  # (M,3,3)


    # traj的范围是覆盖了完整的点云的范围的，所有点云都是有效的，所以只需要考虑裁减，traj的范围
    print("Spliting the pointcloud...")
    frame_points_list = np.split(points_xyzi, np.where(np.diff(bin_idx))[0] + 1)
    traj = traj[min(bin_idx)-1: min((bin_idx))+len(frame_points_list)-1]              # 原则上是按照雷达开始帧记录pose，但是实际没有影响，因为真值已经是给定的了


    # 检查点云和pose是否数量一致
    assert len(traj) == len(frame_points_list), \
        f"Error: Number of poses ({len(traj)}) does not match number of point cloud frames ({len(frame_points_list)})."



    # ----------------------------
    # 按 bin_idx 分组并保存成 KITTI bin
    # ----------------------------

    num_frames = len(frame_points_list)


    pose_list = []
    
    full_point_num = 0
    for frame_id in range(num_frames):
        # 当前帧的点的 mask
        # mask_i = (bin_idx == frame_id)
        # if not np.any(mask_i):
        #     # 这一帧没有点，可以选择跳过或存一个空文件
        #     continue

        # frame_points = points_xyzi[mask_i]  # shape: (Ni, 4)
        frame_points = frame_points_list[frame_id]

        frame_points = frame_points.astype(np.float32)

         # 变换传感器坐标系
        Pw = frame_points[:, :3]
        row = traj.iloc[frame_id]
        t_w_s = np.array([row['x'], row['y'], row['z']], dtype=np.float64)
        R_w_s = quat_to_rotmat(row['rot.w'], row['rot.x'], row['rot.y'], row['rot.z'])


        Pl = (R_w_s.T @ (Pw - t_w_s).T).T

        frame_points_sensor = np.concatenate(
            [Pl, frame_points[:, 3:4]],
            axis=1
        ).astype(np.float32)



        # KITTI 风格命名：000000.bin, 000001.bin, ...
        filename = f"{frame_id:06d}.bin"
        filepath = os.path.join(velodyne_dir, filename)

        # 直接用 tofile 保存为 float32 的一维数组
        # frame_points.tofile(filepath)
        frame_points_sensor.tofile(filepath)


        # 如果想看效果，可以打印一下：
        print(f"saved frame {frame_id}/{num_frames-1} -> {filepath}, num points = {len(frame_points)}")
        full_point_num +=len(frame_points)

        # 保存位姿
        T_w_s = np.eye(4, dtype=np.float64)
        T_w_s[:3, :3] = R_w_s
        T_w_s[:3, 3] = t_w_s

        # KITTI poses.txt 一行是 3x4 矩阵，按行铺平成 12 个数
        pose_list.append(T_w_s[:3, :].reshape(-1))




    print(f"All points number : {full_point_num}")
    if pose_list:
        poses = np.vstack(pose_list)  # (num_saved_frames, 12)
        poses_path = os.path.join(out_dir, "poses.txt")
        np.savetxt(poses_path, poses, fmt="%.6f")
        print(f"saved poses -> {poses_path}")
    else:
        print("没有任何有效帧被保存")

    shutil.copy("calib.txt", os.path.join(out_dir, "calib.txt"))


def init(inputpath):
    hovermapoutput = os.path.join(inputpath,"Output")

    traj_path = glob.glob(os.path.join(hovermapoutput, "*.xyz"))
    pointcloud_path =  glob.glob(os.path.join(hovermapoutput, "*.las"))


    return traj_path[0],pointcloud_path[0]



if __name__ == "__main__":
    args = parse_args()

    # output的第一层文件夹即可
    hovermap_path = args.hovermap_path
    outputpath = args.outputpath

    # hovermap_path = "/home/z/zyc/dataset/slam_eval/cross02/Output"
    # outputpath = "/home/z/zyc/dataset/slam_eval/cross02/hovermap_kitti_format"

    # hovermap_path = "/media/z/Share/study/dataset/slameval/evagtplayground_01/Output"
    # outputpath = "/media/z/Share/study/dataset/slameval/evagtplayground_01/Output/Output/kitti"

    
    #  init path
    trajpath, pointcloudpath = init(hovermap_path)
    
    print("Load pointclouds...")
    las = laspy.read(pointcloudpath)

    #读取
    traj = pd.read_csv(trajpath, delim_whitespace=True)

    #  去重
    traj = split_traj_100ms(traj)  #  10Hz  反解

    start_time = time.time()
    split_pointcloud_with_gps_time_fast(traj, las, outputpath)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Done. Elapsed time: {elapsed_time:.2f} s")









