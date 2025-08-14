### image_reconstruction_pipeline.py

输入一组图片，输出3d重建的结果

用法:
```python
python image_reconstruction_pipeline.py <images_dir> \
    --output_dir <output_dir> \
    --dataset_name <name> \
    --save_csv <csv_file>
```

示例:
```python
python image_reconstruction_pipeline.py ./bottles \
    --output_dir ./results \
    --dataset_name bottles \
    --save_csv results.csv
```

### add_new_image_and_reconstruct.py

添加新图像到现有场景并重新运行3D重建的脚本

该脚本会：

1. 将新图像添加到现有图像集合中

2. 重新运行特征提取、匹配和3D重建

3. 输出新图像的位姿

4. 生成GLB文件

用法:

--new_image: 新图像的路径

--scene：现有场景图像的文件夹路径

--output_dir：输出目录

示例：

`python add_new_image_and_reconstruct.py --new_image new_image.jpg --scene ./bottles --output_dir ./new_reconstruction_output`


### visualize_reconstruction_with_new_image.py

对add_new_image_and_reconstruct.py生成的结果进行可视化

用法：

--reconstruction_path: COLMAP重建结果路径

-new_image_name：新添加的图像名称

--output_html：输出的HTML文件名

--max_reproj_error：最大重投影误差阈值

--min_track_length：3D点的最小轨迹长度

--camera_size：相机锥体大小

第220行可以对红色相机椎体大小进行修改

示例：

`python add_new_image_and_reconstruct.py --new_image et_new_test.png --scene ./ETs`