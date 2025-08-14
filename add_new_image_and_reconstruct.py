#!/usr/bin/env python3
"""
添加新图像到现有场景并重新运行3D重建的脚本

用法:
  python add_new_image_and_reconstruct.py --new_image new_image.jpg --scene ./bottles

该脚本会：
1. 将新图像添加到现有图像集合中
2. 重新运行特征提取、匹配和3D重建
3. 输出新图像的位姿
4. 生成GLB文件，其中已有图像的相机为蓝色，新图像的相机为红色
"""

import sys
sys.path.append('~/Hierarchical-Localization')
sys.path.append('~/Hierarchical-Localization/third_party/rdd/RDD/models/ops')

import os
import argparse
from tqdm import tqdm
from time import time
import gc
import numpy as np
import h5py
import shutil
from copy import deepcopy
from pathlib import Path
import itertools
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
import kornia as K

# IMPORTANT Utilities
import pycolmap
sys.path.append('./kaggle/input/imc25-utils')
from database import *
from h5_to_db import *
from pathlib import Path

from hloc import (
    extract_features,
    match_features,
    reconstruction,
    visualization,
    pairs_from_retrieval,
    pairs_from_exhaustive
)
from hloc.utils.parsers import names_to_pair, parse_retrieval
from hloc.utils.io import get_keypoints, get_matches
from hloc.reconstruction import * 

# 分类器相关
sys.path.append('./kaggle/input/kaggle-classifier/kaggle-classifier')
from model.transformer import LocalFeatureTransformer

# 旋转检测相关  
from torchvision.io import read_image as T_read_image
from torchvision.io import ImageReadMode
from torchvision import transforms as T
from check_orientation.pre_trained_models import create_model
from torch.utils.data import Dataset, DataLoader

device = K.utils.get_cuda_device_if_available(0)
print(f'Using device: {device}')

def convert_rot_k(index):
    """转换旋转索引"""
    if index == 0:
        return 0
    elif index == 1:
        return 3
    elif index == 2:
        return 2
    else:
        return 1

class CheckRotationDataset(Dataset):
    def __init__(self, files, transform=None):
        self.transform = transform
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        imgPath = self.files[idx]
        image = T_read_image(imgPath, mode=ImageReadMode.RGB)
        if self.transform:
            image = self.transform(image)
        return image

def get_CheckRotation_dataloader_crop(images, batch_size=1):
    """创建旋转检测的数据加载器"""
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ConvertImageDtype(torch.float),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    dataset = CheckRotationDataset(images, transform=transform)
    dataloader = DataLoader(
        dataset=dataset,
        shuffle=False,
        batch_size=batch_size,
        pin_memory=True,
        num_workers=2,
        drop_last=False
    )
    return dataloader

def exec_rotation_detection(img_files, device):
    """执行旋转检测"""
    model = create_model("swsl_resnext50_32x4d")
    model.eval().to(device)
    
    dataloader = get_CheckRotation_dataloader_crop(img_files)
    
    rots = []
    for idx, image in enumerate(dataloader):
        image = image.to(torch.float32).to(device)
        with torch.no_grad():
            prediction = model(image).detach().cpu().numpy()
            detected_rot = prediction[0].argmax()
            if prediction[0][detected_rot] > 0.9:
                rot_k = convert_rot_k(detected_rot)
            else:
                rot_k = 0
            rots.append(rot_k)
            print(f"{os.path.basename(img_files[idx])} -> rot_k={rot_k}")
    return rots

def output_rot_images(paths, output_dir, rots):
    """输出旋转校正后的图像"""
    corrected_image_paths = []
    for rot, path in tqdm(zip(rots, paths), total=len(paths), desc="Rotating images"):
        try:
            img = cv2.imread(str(path))
    
            if rot == 1:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif rot == 2:
                img = cv2.rotate(img, cv2.ROTATE_180)
            elif rot == 3:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    
            cv2.imwrite(str(output_dir / path.name), img)
        except:
            shutil.copy(str(path), str(output_dir / path.name))
        
        corrected_image_paths.append(output_dir / path.name)

    return corrected_image_paths

def exec_rotation_correction(paths, output_dir):
    """执行旋转校正"""
    rots = exec_rotation_detection(paths, device)
    corrected_image_paths = output_rot_images(paths, output_dir, rots)
    gc.collect()
    return corrected_image_paths

def get_descriptors(path: Path, name: str) -> np.ndarray:
    """获取描述符"""
    with h5py.File(str(path), "r", libver="latest") as hfile:
        dset = hfile[name]["descriptors"]
        return dset[:]
        
def exec_pair_classification(sfm_pairs, device, feature_path, output_path):
    """执行配对分类"""
    config = {
        "d_model": 256,
        "nhead": 8,
        "layer_names": ["self", "cross"] * 4,
        "attention": "linear",
        "input_dim": 768,
    }
    sys.path.append('./kaggle/input/kaggle-classifier/kaggle-classifier')
    
    model = LocalFeatureTransformer(config)
    model.load_state_dict(torch.load('./kaggle/input/kaggle-classifier/kaggle-classifier/checkpoints/checkpoint_epoch_16.pth')['model_state_dict'])
    model.eval().to(device)
    
    pairs = parse_retrieval(sfm_pairs)
    pairs = [(q, r) for q, rs in pairs.items() for r in rs]
    pairs = match_features.find_unique_new_pairs(pairs, None)
    new_pairs = []
    
    with torch.no_grad():
        for i, (q, r) in tqdm(enumerate(pairs)):
            desc_q = get_descriptors(feature_path, q)
            desc_r = get_descriptors(feature_path, r)
            desc_q = torch.from_numpy(desc_q).to(device)
            desc_r = torch.from_numpy(desc_r).to(device)
            desc_q = desc_q.unsqueeze(0).to(torch.float32)
            desc_r = desc_r.unsqueeze(0).to(torch.float32)
            out = model(desc_q, desc_r)
            if out[0][0] >= 0.6:
                new_pairs.append((q, r))
    
    with open(output_path, 'w') as f:
        f.write("\n".join(" ".join([i, j]) for i, j in new_pairs))
    return output_path

def remove_duplicate_pairs(pairs_path):
    """移除重复的配对"""
    pairs = parse_retrieval(pairs_path)
    pairs = [(q, r) for q, rs in pairs.items() for r in rs]
    pairs = match_features.find_unique_new_pairs(pairs, None)
    os.system(f'rm -rf {str(pairs_path)}')
    with open(pairs_path, 'w') as f:
        f.write("\n".join(" ".join([i, j]) for i, j in pairs))

def split_pairs(path):
    """分割配对文件"""
    path = Path(path)
    with open(path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    mid = len(lines) // 2
    pairs_split1 = lines[:mid]
    pairs_split2 = lines[mid:]

    output1 = path.parent / (path.stem + '_1.txt')
    output2 = path.parent / (path.stem + '_2.txt')

    with open(output1, 'w') as f:
        f.write('\n'.join(pairs_split1) + '\n')
    with open(output2, 'w') as f:
        f.write('\n'.join(pairs_split2) + '\n')

    return output1, output2

def combine_pairs(path1, path2, output_path):
    """合并配对文件"""
    path1 = Path(path1)
    path2 = Path(path2)
    output_path = Path(output_path)

    with open(path1, 'r') as f1:
        lines1 = [line.strip() for line in f1 if line.strip()]

    with open(path2, 'r') as f2:
        lines2 = [line.strip() for line in f2 if line.strip()]

    combined_lines = lines1 + lines2

    with open(output_path, 'w') as out_f:
        out_f.write('\n'.join(combined_lines) + '\n')

    return output_path

def merge_keypoints(image_list, feature_path1, feature_path2, save_name='feats-merged.h5'):
    """合并关键点"""
    output = feature_path1.parent / save_name
    with h5py.File(str(output), "a", libver="latest") as fd:
        for name in image_list:
            try:
                if name in fd:
                    del fd[name]
                grp = fd.create_group(name)
                kpts1 = get_keypoints(feature_path1, name)
                if isinstance(feature_path2, list):
                    try:
                        kpts2 = get_keypoints(feature_path2[0], name)
                    except:
                        kpts2 = get_keypoints(feature_path2[1], name)
                else:
                    kpts2 = get_keypoints(feature_path2, name)
                kpts = np.concatenate((kpts1, kpts2), axis=0)
                len1 = kpts1.shape[0]
                grp.create_dataset('keypoints', data=kpts)
                grp.create_dataset('length', data=len1)
                
            except OSError as error:
                if "No space left on device" in error.args[0]:
                    print("磁盘空间不足")
                    del grp, fd[name]
                raise error
    return output

def get_length(feature_path, name):
    """获取特征长度"""
    with h5py.File(str(feature_path), "r", libver="latest") as fd:
        length = fd[name]['length'][()]
    return length

def merge_matches(matches_path, matches_path_sg, pairs_path, merge_keypoints, save_name='matches-merged.h5'):
    """合并匹配"""
    output = matches_path.parent / save_name
    with open(str(pairs_path), "r") as f:
        pairs = [p.split() for p in f.readlines()]
    
    with h5py.File(str(output), "a", libver="latest") as fd:
        for name0, name1 in tqdm(pairs):
            pair = names_to_pair(name0, name1)
            
            try:
                out1 = get_matches(matches_path, name0, name1)
                matches1 = out1[0]
                scores1 = out1[1]

                out2 = get_matches(matches_path_sg, name0, name1)
                matches2 = out2[0]
                scores2 = out2[1]

                length1 = get_length(merge_keypoints, name0)
                length2 = get_length(merge_keypoints, name1)
                
                matches2[:, 0] += length1
                matches2[:, 1] += length2
                
                matches = np.concatenate((matches1, matches2), axis=0)
                scores = np.concatenate((scores1, scores2), axis=0)

                if pair in fd:
                    del fd[pair]
                grp = fd.create_group(pair)
                grp.create_dataset("matches0", data=matches)
                grp.create_dataset("matching_scores0", data=scores)
            except OSError as error:
                if "No space left on device" in error.args[0]:
                    print("磁盘空间不足")
                    del grp, fd[pair]
                raise error
    return output

def export_camera_poses_to_glb(reconstruction, output_file, new_image_name=None):
    """导出相机位姿到GLB文件，新图像相机为红色，其他为蓝色"""
    import trimesh
    
    cameras = []
    
    for image_id, image in reconstruction.images.items():
        # 获取相机位置和旋转
        cam_pos = -image.cam_from_world.rotation.matrix().T @ image.cam_from_world.translation
        cam_rot = image.cam_from_world.rotation.matrix().T
        
        # 创建相机几何体（简单的金字塔形状）
        camera_geometry = trimesh.creation.cone(radius=0.1, height=0.2)
        
        # 设置相机颜色
        if new_image_name and image.name == new_image_name:
            # 新图像的相机为红色
            camera_geometry.visual.vertex_colors = [255, 0, 0, 255]
        else:
            # 其他相机为蓝色
            camera_geometry.visual.vertex_colors = [0, 0, 255, 255]
        
        # 应用变换
        transform = np.eye(4)
        transform[:3, :3] = cam_rot
        transform[:3, 3] = cam_pos
        
        camera_geometry.apply_transform(transform)
        cameras.append(camera_geometry)
    
    # 合并所有相机几何体
    if cameras:
        scene = trimesh.Scene(cameras)
        scene.export(output_file)
        print(f"GLB文件已保存到: {output_file}")
    else:
        print("没有找到相机位姿，无法生成GLB文件")

def main():
    parser = argparse.ArgumentParser(description='添加新图像并重新运行3D重建')
    parser.add_argument('--new_image', required=True, help='新图像的路径')
    parser.add_argument('--scene', required=True, help='现有场景图像的文件夹路径')
    parser.add_argument('--output_dir', default='./new_reconstruction_output', help='输出目录')
    
    args = parser.parse_args()
    
    new_image_path = Path(args.new_image)
    scene_dir = Path(args.scene)
    output_dir = Path(args.output_dir)
    
    if not new_image_path.exists():
        print(f"错误: 新图像文件不存在: {new_image_path}")
        return
    
    if not scene_dir.exists():
        print(f"错误: 场景文件夹不存在: {scene_dir}")
        return
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建临时工作目录
    work_dir = output_dir / "temp_images"
    work_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"处理场景: {scene_dir}")
    print(f"新图像: {new_image_path}")
    print(f"输出目录: {output_dir}")
    
    # 复制现有图像到工作目录
    existing_images = list(scene_dir.glob('**/*.[pjJP][npNP][gG]'))
    print(f"找到 {len(existing_images)} 张现有图像")
    
    for img_path in existing_images:
        shutil.copy2(img_path, work_dir / img_path.name)
    
    # 复制新图像到工作目录
    new_image_name = new_image_path.name
    shutil.copy2(new_image_path, work_dir / new_image_name)
    print(f"已添加新图像: {new_image_name}")
    
    # 获取所有图像列表
    all_images = list(work_dir.glob('**/*.[pjJP][npNP][gG]'))
    images = [img.name for img in all_images]
    
    print(f"总共 {len(images)} 张图像将参与重建")
    
    # 创建特征输出目录
    feature_outputs = output_dir / "features"
    feature_outputs.mkdir(parents=True, exist_ok=True)
    
    # 1. 旋转校正
    print("\n=== 步骤 1: 旋转检测和校正 ===")
    corrected_images_dir = feature_outputs / "corrected_images"
    corrected_images_dir.mkdir(parents=True, exist_ok=True)
    corrected_images_paths = exec_rotation_correction(all_images, corrected_images_dir)
    torch.cuda.empty_cache()
    gc.collect()
    
    # 2. 生成配对
    print("\n=== 步骤 2: 生成图像配对 ===")
    sfm_pairs = feature_outputs / "pairs-all.txt"
    sfm_pairs_retrieval = feature_outputs / "pairs-netvlad.txt"
    
    pairs_from_exhaustive.main(sfm_pairs, images)
    
    # 3. 特征检索
    print("\n=== 步骤 3: 特征检索 ===")
    retrieval_conf = extract_features.confs["netvlad"]
    retrieval_path = extract_features.main(retrieval_conf, corrected_images_dir, feature_outputs, device='0')
    # 修复：确保匹配数量不超过可用的图像对数量
    max_possible_matches = len(images) - 1  # 每张图像最多能与其他所有图像匹配
    num_matched = min(max(5, int(0.12 * len(images))), max_possible_matches)
    print(f"设置匹配数量: {num_matched} (最大可能: {max_possible_matches})")
    pairs_from_retrieval.main(retrieval_path, sfm_pairs_retrieval, num_matched=num_matched)
    
    # 4. DINO特征提取和配对分类
    print("\n=== 步骤 4: DINO特征提取和配对分类 ===")
    dino_conf = {
        "output": "global-feats-dino",
        "model": {"name": "dino", "model_path": "./kaggle/input/dinov2/pytorch/base/1"},
        "preprocessing": {"resize_max": 1024, "grayscale": False},
    }
    dino_path = extract_features.main(dino_conf, corrected_images_dir, feature_outputs, device='0', overwrite=True)
    
    sfm_pairs1, sfm_pairs2 = split_pairs(sfm_pairs)
    sfm_pairs1_new = sfm_pairs1.parent / (sfm_pairs1.stem + '_new.txt')
    sfm_pairs2_new = sfm_pairs2.parent / (sfm_pairs2.stem + '_new.txt')
    
    # 配对分类
    exec_pair_classification(sfm_pairs1, 'cuda:0', dino_path, sfm_pairs1_new)
    exec_pair_classification(sfm_pairs2, 'cuda:0', dino_path, sfm_pairs2_new)
    
    sfm_pairs_new = sfm_pairs.parent / (sfm_pairs.stem + '_new.txt')
    combine_pairs(sfm_pairs1_new, sfm_pairs2_new, sfm_pairs_new)
    
    sfm_pairs_combine = sfm_pairs.parent / (sfm_pairs.stem + '_final.txt')
    combine_pairs(sfm_pairs_new, sfm_pairs_retrieval, sfm_pairs_combine)
    
    remove_duplicate_pairs(sfm_pairs_combine)
    
    # 5. RDD特征提取和LightGlue匹配
    print("\n=== 步骤 5: RDD特征提取和LightGlue匹配 ===")
    feature_conf1 = {
        'model': {'combine': False, 'max_keypoints': 8192, 'name': 'rdd'},
        'output': 'feats-rdd-r1024',
        'preprocessing': {'grayscale': False, 'resize_max': 1024, 'resize_force': True}
    }
    feature_conf2 = {
        'model': {'combine': False, 'max_keypoints': 8192, 'name': 'rdd'},
        'output': 'feats-rdd-r1280', 
        'preprocessing': {'grayscale': False, 'resize_max': 1280, 'resize_force': True}
    }
    
    matcher_conf1 = {
        'model': {'depth_confidence': -1, 'features': 'rdd', 'mp': True, 'name': 'lightglue', 'width_confidence': 0.99},
        'output': 'matches-rdd-lightglue'
    }
    matcher_conf2 = {
        'model': {'depth_confidence': -1, 'features': 'rdd', 'mp': True, 'name': 'lightglue', 'width_confidence': 0.99},
        'output': 'matches-rdd-lightglue'
    }
    
    feature_path1 = extract_features.main(feature_conf1, corrected_images_dir, feature_outputs, device='0', overwrite=True)
    feature_path2 = extract_features.main(feature_conf2, corrected_images_dir, feature_outputs, device='0', overwrite=True)
    
    match_path1 = match_features.main(matcher_conf1, sfm_pairs_combine, feature_conf1["output"], feature_outputs, overwrite=True, device='0')
    match_path2 = match_features.main(matcher_conf2, sfm_pairs_combine, feature_conf2["output"], feature_outputs, overwrite=True, device='0')
    
    # 6. 合并特征和匹配
    print("\n=== 步骤 6: 合并特征和匹配 ===")
    merged_features_path = merge_keypoints(images, feature_path1, feature_path2)
    merged_match_path = merge_matches(match_path1, match_path2, sfm_pairs_combine, merged_features_path)
    
    # 7. SfM重建
    print("\n=== 步骤 7: SfM重建 ===")
    sfm_dir = feature_outputs / "sfm_reconstruction"
    sfm_dir.mkdir(parents=True, exist_ok=True)
    database = sfm_dir / "database.db"
    models_path = sfm_dir / "models"
    models_path.mkdir(exist_ok=True, parents=True)
    
    # 创建数据库
    create_empty_db(database)
    import_images(corrected_images_dir, database, pycolmap.CameraMode.AUTO, None, None)
    image_ids = get_image_ids(database)
    import_features(image_ids, database, merged_features_path)
    import_matches(image_ids, database, sfm_pairs_combine, merged_match_path, 0.2, False)
    estimation_and_geometric_verification(database, sfm_pairs_combine, False)
    
    # 运行增量式映射
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.min_model_size = 3
    mapper_options.max_num_models = 5
    
    maps = pycolmap.incremental_mapping(
        database_path=database,
        image_path=corrected_images_dir,
        output_path=models_path,
        options=mapper_options
    )
    
    # 8. 分析结果并生成输出
    print("\n=== 步骤 8: 分析结果 ===")
    registered_count = 0
    new_image_registered = False
    new_image_pose = None
    
    for map_index, reconstruction in maps.items():
        print(f"\n重建 {map_index}: {len(reconstruction.images)} 张图像")
        
        for image_id, image in reconstruction.images.items():
            if image.name == new_image_name:
                new_image_registered = True
                new_image_pose = {
                    'rotation': image.cam_from_world.rotation.matrix(),
                    'translation': image.cam_from_world.translation,
                    'cluster': map_index
                }
                print(f"新图像 '{new_image_name}' 已成功注册!")
                print(f"  - 集群: {map_index}")
                print(f"  - 旋转矩阵:\n{new_image_pose['rotation']}")
                print(f"  - 平移向量: {new_image_pose['translation']}")
            registered_count += 1
        
        # 为每个重建生成GLB文件
        glb_file = output_dir / f"camera_poses_reconstruction_{map_index}.glb"
        export_camera_poses_to_glb(reconstruction, glb_file, new_image_name)
    
    print(f"\n总结:")
    print(f"- 总共注册了 {registered_count}/{len(images)} 张图像")
    print(f"- 生成了 {len(maps)} 个重建")
    
    if new_image_registered:
        print(f"- 新图像 '{new_image_name}' 成功注册")
        
        # 保存新图像位姿到文件
        pose_file = output_dir / "new_image_pose.txt"
        with open(pose_file, 'w') as f:
            f.write(f"新图像: {new_image_name}\n")
            f.write(f"集群: {new_image_pose['cluster']}\n")
            f.write(f"旋转矩阵:\n{new_image_pose['rotation']}\n")
            f.write(f"平移向量:\n{new_image_pose['translation']}\n")
        print(f"- 位姿信息已保存到: {pose_file}")
    else:
        print(f"- 新图像 '{new_image_name}' 未能注册到任何重建中")
    
    # 清理临时文件
    shutil.rmtree(work_dir)
    print(f"\n处理完成! 结果保存在: {output_dir}")

if __name__ == "__main__":
    main()
