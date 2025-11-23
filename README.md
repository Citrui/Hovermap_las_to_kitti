# Hovermap_las_to_kitti
This repository provides a simple Python script to convert **Hovermap** point cloud outputs (LAS 1.4) and trajectory files into **KITTI-style** point cloud sequences.

---

## Features

- Reads **Hovermap** output directory (trajectory + LAS point cloud)
- Uses **GPS time** and trajectory data to split the global point cloud into frames
- Outputs per-frame point clouds in **KITTI-like format**


---

## Prerequisite

In the Hovermap Aura software, set the point cloud output format to the LAS (1.4) format.

![Aura_config.png](pic/Aura_config.png)

## Usage

        python hovermap_to_kitti.py <hoverma_poutput_folder_path> <outputpath>

hovermap_path ：Path to the Hovermap output directory (the path to the first-level Output folder is sufficient).

outputpath：Path to the output directory for KITTI-format files.