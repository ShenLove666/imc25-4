#!/usr/bin/env python3
"""
用法:
  python image_reconstruction_pipeline.py <images_dir> \
      --output_dir <output_dir> \
      --dataset_name <name> \
      --save_csv <csv_file>

示例:
  python image_reconstruction_pipeline.py ./bottles \
      --output_dir ./results \
      --dataset_name bottles \
      --save_csv results.csv
"""

import sys
sys.path.append('~/Hierarchical-Localization')
sys.path.append('~/Hierarchical-Localization/third_party/rdd/RDD/models/ops')

import sys as _sys2
import os
from tqdm import tqdm
from time import time, sleep
import gc
import numpy as np
import h5py
import dataclasses
import pandas as pd
from IPython.display import clear_output
from collections import defaultdict
from copy import deepcopy
from PIL import Image

import cv2
import torch
import torch.nn.functional as F
import kornia as K
import kornia.feature as KF

# IMPORTANT Utilities: importing data into colmap and competition metric
import pycolmap
_sys2.path.append('./kaggle/input/imc25-utils')
from database import * 
from h5_to_db import *
import metric 
from pathlib import Path
import itertools
from concurrent.futures import ThreadPoolExecutor
from torch.backends import cudnn 
import importlib 
import shutil
from hloc import (
    extract_features,
    match_features,
    reconstruction,
    visualization,
    pairs_from_retrieval,
    pairs_from_exhaustive
)
from hloc.reconstruction import * 
from hloc.utils.parsers import names_to_pair, names_to_pair_old, parse_retrieval 
from torch.utils.data import Subset 

# Do not forget to select an accelerator on the sidebar to the right.
device = K.utils.get_cuda_device_if_available(0)
print(f'{device=}')

@dataclasses.dataclass
class Prediction:
    image_id: str | None  # A unique identifier for the row -- unused otherwise. Used only on the hidden test set.
    dataset: str
    filename: str
    cluster_index: int | None = None
    rotation: np.ndarray | None = None
    translation: np.ndarray | None = None

# 以下变量在独立脚本调用时若无竞赛数据也不会用到，可按需忽略
is_train = False
data_dir = './kaggle/input/image-matching-challenge-2025'
workdir = './kaggle/working/result/'
os.makedirs(workdir, exist_ok=True)

def remove_duplicate_pairs(pairs_path):
    pairs = parse_retrieval(pairs_path)
    pairs = [(q, r) for q, rs in pairs.items() for r in rs]
    pairs = match_features.find_unique_new_pairs(pairs, None)
    os.system(f'rm -rf {str(pairs_path)}')
    with open(pairs_path, 'w') as f:
        f.write("\n".join(" ".join([i, j]) for i, j in pairs))


def split_pairs(path):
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


config = {
    "d_model": 256,
    "nhead": 8,
    "layer_names": ["self", "cross"] * 4,
    "attention": "linear",
    "input_dim": 768,
}
sys.path.append('./kaggle/input/kaggle-classifier/kaggle-classifier')
from model.transformer import LocalFeatureTransformer 

def get_descriptors(path: Path, name: str) -> np.ndarray:
    with h5py.File(str(path), "r", libver="latest") as hfile:
        dset = hfile[name]["descriptors"]
        return dset[:]

def exec_pair_classification(sfm_pairs, device, feature_path, output_path):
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

from torchvision.io import read_image as T_read_image  
from torchvision.io import ImageReadMode 
from torchvision import transforms as T  
from check_orientation.pre_trained_models import create_model 
from torch.utils.data import Dataset, DataLoader  

def convert_rot_k(index):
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
            print(f"{os.path.basename(img_files[idx])} > rot_k={rot_k}")
    return rots

def output_rot_images(
    paths,
    output_dir,
    rots,
):
    corrected_image_paths = []
    for rot, path in tqdm(zip(rots, paths), total=len(paths), desc=f"Rotating images", dynamic_ncols=True):
        try:
            img = cv2.imread(str(path))
            if rot == 1:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif rot == 2:
                img = cv2.rotate(img, cv2.ROTATE_180)
            elif rot == 3:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            cv2.imwrite(str(output_dir / path.name), img)
        except Exception:
            shutil.copy(str(path), str(output_dir / path.name))
        corrected_image_paths.append(output_dir / path.name)
    return corrected_image_paths

def exec_rotation_correction(paths, output_dir):
    rots = exec_rotation_detection(paths, device)
    corrected_image_paths = []
    with ThreadPoolExecutor() as executor:
        results = executor.map(
            output_rot_images,
            np.array_split(paths, 2),
            itertools.repeat(output_dir),
            np.array_split(rots, 2),
        )
        for data in results:
            corrected_image_paths.append(data)
    corrected_image_paths = list(itertools.chain.from_iterable(corrected_image_paths))
    gc.collect()
    return corrected_image_paths

from hloc.utils.io import get_keypoints, get_matches, names_to_pair  # noqa: E402

def merge_keypoints(image_list, feature_path1, feature_path2, save_name='feats-merged.h5'):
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
                    except Exception:
                        kpts2 = get_keypoints(feature_path2[1], name)
                else:
                    kpts2 = get_keypoints(feature_path2, name)
                kpts = np.concatenate((kpts1, kpts2), axis=0)
                len1 = kpts1.shape[0]
                grp.create_dataset('keypoints', data=kpts)
                grp.create_dataset('length', data=len1)
            except OSError as error:
                if "No space left on device" in error.args[0]:
                    print("磁盘空间不足，无法写入特征文件。")
                    del grp, fd[name]
                raise error
    return output

def get_length(feature_path, name):
    with h5py.File(str(feature_path), "r", libver="latest") as fd:
        length = fd[name]['length'][()]
    return length

def merge_matches(matches_path, matches_path_sg, pairs_path, merge_keypoints, save_name='matches-merged.h5'):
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
                    print("磁盘空间不足，无法写入匹配文件。")
                    del grp, fd[pair]
                raise error
    return output

gc.collect()

def image_reconstruction_pipeline(images_dir, output_dir, dataset_name="custom_dataset", save_csv=None):
    """图像重建主函数 (从原 res.py 移植)"""
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    if not images_dir.exists():
        raise ValueError(f"输入图像目录不存在: {images_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list(images_dir.glob('**/*.[pjJP][npNP][gG]'))
    if not image_paths:
        raise ValueError(f"在目录 {images_dir} 中没有找到图像文件")
    images = [p.name for p in image_paths]
    print(f'找到 {len(images)} 张图像')
    predictions = []
    for idx, image_path in enumerate(image_paths):
        predictions.append(
            Prediction(
                image_id=f"{dataset_name}_{idx}",
                dataset=dataset_name,
                filename=image_path.name
            )
        )
    feature_dir = output_dir / 'features'
    feature_dir.mkdir(parents=True, exist_ok=True)
    outputs = feature_dir
    print("正在进行旋转检测和校正...")
    corrected_images_dir = outputs / "corrected_images"
    corrected_images_dir.mkdir(parents=True, exist_ok=True)
    exec_rotation_correction(image_paths, corrected_images_dir)
    corrected_images_paths = list(corrected_images_dir.glob('**/*.[pjJP][npNP][gG]')) 
    torch.cuda.empty_cache()
    gc.collect()
    sfm_pairs = outputs / "pairs-all.txt"
    sfm_pairs_retrival = outputs / "pairs-netvlad.txt"
    sfm_dir = outputs / "sfm_rdd+lightglue"
    feature_conf1 = {'model': {'combine': False, 'max_keypoints': 8192, 'name': 'rdd'},
     'output': 'feats-rdd-r1024',
     'preprocessing': {'grayscale': False, 'resize_max': 1024, 'resize_force': True}}
    feature_conf2 = {'model': {'combine': False, 'max_keypoints': 8192, 'name': 'rdd'},
     'output': 'feats-rdd-r1280',
     'preprocessing': {'grayscale': False, 'resize_max': 1280, 'resize_force': True}}
    matcher_conf = {'model': {'depth_confidence': -1,
                               'features': 'rdd',
                               'mp': True,
                               'name': 'lightglue',
                               'width_confidence': 0.99},
                     'output': 'matches-rdd-lightglue'}
    matcher_conf2 = {'model': {'depth_confidence': -1,
                               'features': 'rdd',
                               'mp': True,
                               'name': 'lightglue',
                               'width_confidence': 0.99},
                     'output': 'matches-rdd-lightglue'}
    print(f'正在处理数据集 "{dataset_name}": {len(images)} 张图像')
    filename_to_index = {p.filename: idx for idx, p in enumerate(predictions)}
    print("正在生成图像对...")
    pairs_from_exhaustive.main(sfm_pairs, images)
    retrieval_conf = extract_features.confs["netvlad"]
    retrieval_path = extract_features.main(retrieval_conf, corrected_images_dir, outputs, device='0')
    num_matched = max(20, int(0.12 * len(images)))
    pairs_from_retrieval.main(retrieval_path, sfm_pairs_retrival, num_matched=num_matched)
    print("正在提取DINO特征...")
    dino_conf = {
        "output": "global-feats-dino",
        "model": {"name": "dino", "model_path": "./kaggle/input/dinov2/pytorch/base/1"},
        "preprocessing": {"resize_max": 1024, "grayscale": False},
    }
    dino_path = extract_features.main(dino_conf, corrected_images_dir, outputs, device='0', overwrite=True)
    print("正在进行对分类...")
    sfm_pairs1, sfm_pairs2 = split_pairs(sfm_pairs)
    sfm_pairs1_new = sfm_pairs1.parent / (sfm_pairs1.stem + '_new.txt')
    sfm_pairs2_new = sfm_pairs2.parent / (sfm_pairs2.stem + '_new.txt')
    with ThreadPoolExecutor() as executor:
        sfm_pairs_list = list(executor.map(  # noqa: F841
            exec_pair_classification,
            [sfm_pairs1, sfm_pairs2],
            ['cuda:0', 'cuda:0'],
            [dino_path, dino_path],
            [sfm_pairs1_new, sfm_pairs2_new]
        ))
    sfm_pairs_new = sfm_pairs.parent / (sfm_pairs.stem + '_new.txt')
    combine_pairs(sfm_pairs1_new, sfm_pairs2_new, sfm_pairs_new)
    sfm_pairs_combine = sfm_pairs.parent / (sfm_pairs.stem + '_final.txt')
    combine_pairs(sfm_pairs_new, sfm_pairs_retrival, sfm_pairs_combine)
    remove_duplicate_pairs(sfm_pairs_combine)
    print("正在提取RDD特征...")
    feature_path1 = extract_features.main(feature_conf1, corrected_images_dir, outputs, device='0', overwrite=True)
    feature_path2 = extract_features.main(feature_conf2, corrected_images_dir, outputs, device='0', overwrite=True)
    print("正在进行特征匹配...")
    with ThreadPoolExecutor() as executor:
        match_paths = list(executor.map(
            match_features.main,
            [matcher_conf, matcher_conf2],
            [sfm_pairs_combine, sfm_pairs_combine],
            [feature_conf1["output"], feature_conf2["output"]],
            [outputs, outputs],
            [None, None],
            [None, None],
            [True, True],
            ['0', '0'],
            [0, 0]
        ))
    print("正在合并特征和匹配结果...")
    merged_features_path = merge_keypoints(images, feature_path1, feature_path2)
    merged_match_path = merge_matches(match_paths[0], match_paths[1], sfm_pairs_combine, merged_features_path, save_name='matches-merged.h5')
    print("正在进行3D重建...")
    sfm_dir.mkdir(parents=True, exist_ok=True)
    database = sfm_dir / "database.db"
    models_path = sfm_dir / "models"
    camera_mode = pycolmap.CameraMode.AUTO
    models_path.mkdir(exist_ok=True, parents=True)
    create_empty_db(database)
    import_images(corrected_images_dir, database, camera_mode, None, None)
    image_ids = get_image_ids(database)
    import_features(image_ids, database, merged_features_path)
    import_matches(
        image_ids,
        database,
        sfm_pairs_combine,
        merged_match_path,
        0.2,
        False,
    )
    estimation_and_geometric_verification(database, sfm_pairs_combine, False)
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.min_model_size = 3
    mapper_options.max_num_models = 5
    maps = pycolmap.incremental_mapping(
        database_path=database,
        image_path=corrected_images_dir,
        output_path=models_path,
        options=mapper_options)
    registered = 0
    for map_index, cur_map in maps.items():
        for index, image in cur_map.images.items():
            prediction_index = filename_to_index[image.name]
            predictions[prediction_index].cluster_index = map_index
            predictions[prediction_index].rotation = deepcopy(image.cam_from_world.rotation.matrix())
            predictions[prediction_index].translation = deepcopy(image.cam_from_world.translation)
            registered += 1
    mapping_result_str = f'数据集 "{dataset_name}" -> 已注册 {registered} / {len(images)} 张图像，共 {len(maps)} 个簇'
    print(mapping_result_str)
    result = {
        'dataset': dataset_name,
        'total_images': len(images),
        'registered_images': registered,
        'num_clusters': len(maps),
        'predictions': predictions,
        'models_path': models_path,
        'database_path': database
    }
    if save_csv:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        array_to_str = lambda array: ';'.join([f"{x:.09f}" for x in array])
        none_to_str = lambda n: ';'.join(['nan'] * n)
        with open(save_csv, 'w') as f:
            f.write('dataset,scene,image,rotation_matrix,translation_vector\n')
            for prediction in predictions:
                cluster_name = 'outliers' if prediction.cluster_index is None else f'cluster{prediction.cluster_index}'
                rotation = none_to_str(9) if prediction.rotation is None else array_to_str(prediction.rotation.flatten())
                translation = none_to_str(3) if prediction.translation is None else array_to_str(prediction.translation)
                f.write(f'{prediction.dataset},{cluster_name},{prediction.filename},{rotation},{translation}\n')
        print(f'结果已保存到: {save_csv}')
    gc.collect()
    if corrected_images_dir.exists():
        os.system(f'rm -rf {str(corrected_images_dir)}')
    return result

import argparse
from pathlib import Path as _PathCLI

def main():
    parser = argparse.ArgumentParser(
        description="图像重建管道 (单文件)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  %(prog)s ./bottles --output_dir ./results --dataset_name bottles --save_csv results.csv
  %(prog)s /path/to/images --output_dir /path/to/output
        """
    )
    parser.add_argument('images_dir', type=str, help='输入图像目录路径')
    parser.add_argument('--output_dir', type=str, default='./reconstruction_output', help='输出目录')
    parser.add_argument('--dataset_name', type=str, default='custom_dataset', help='数据集名称')
    parser.add_argument('--save_csv', type=str, default=None, help='保存结果CSV路径(可选)')
    args = parser.parse_args()
    images_dir = _PathCLI(args.images_dir)
    if not images_dir.exists():
        print(f"错误：输入图像目录不存在: {images_dir}")
        sys.exit(1)
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(images_dir.glob(f'**/*{ext}')))
    if not image_files:
        print(f"错误：在目录 {images_dir} 中没有找到图像文件")
        print(f"支持的格式: {', '.join(image_extensions)}")
        sys.exit(1)
    print(f"找到 {len(image_files)} 张图像")
    print(f"输入目录: {images_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"数据集名称: {args.dataset_name}")
    if args.save_csv:
        print(f"结果CSV文件: {args.save_csv}")
    try:
        result = image_reconstruction_pipeline(
            images_dir=str(images_dir),
            output_dir=args.output_dir,
            dataset_name=args.dataset_name,
            save_csv=args.save_csv
        )
        print("\n" + "="*50)
        print("重建完成！")
        print("="*50)
        print(f"数据集: {result['dataset']}")
        print(f"总图像数: {result['total_images']}")
        print(f"已注册图像数: {result['registered_images']}")
        print(f"簇数量: {result['num_clusters']}")
        print(f"3D模型路径: {result['models_path']}")
        print(f"数据库路径: {result['database_path']}")
        if result['registered_images'] > 0:
            print(f"\n注册成功率: {result['registered_images']/result['total_images']*100:.1f}%")
        else:
            print("\n警告：没有图像被成功注册到3D重建中")
    except Exception as e:
        print(f"错误：重建过程中出现问题: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
