#!/usr/bin/env python3

import argparse
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import pycolmap
from typing import Optional

def to_homogeneous(points):
    """转换为齐次坐标"""
    pad = np.ones((points.shape[:-1] + (1,)), dtype=points.dtype)
    return np.concatenate([points, pad], axis=-1)

def init_figure(height: int = 800) -> go.Figure:
    """初始化3D图形"""
    fig = go.Figure()
    axes = dict(
        visible=False,
        showbackground=False,
        showgrid=False,
        showline=False,
        showticklabels=True,
        autorange=True,
    )
    fig.update_layout(
        template="plotly_dark",
        height=height,
        scene_camera=dict(
            eye=dict(x=0.0, y=-0.1, z=-2),
            up=dict(x=0, y=-1.0, z=0),
            projection=dict(type="orthographic"),
        ),
        scene=dict(
            xaxis=axes,
            yaxis=axes,
            zaxis=axes,
            aspectmode="data",
            dragmode="orbit",
        ),
        margin=dict(l=0, r=0, b=0, t=0, pad=0),
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="left", x=0.1),
    )
    return fig

def plot_points(
    fig: go.Figure,
    pts: np.ndarray,
    color: str = "rgba(255, 255, 255, 1)",
    ps: int = 2,
    colorscale: Optional[str] = None,
    name: Optional[str] = None,
):
    """绘制3D点云"""
    x, y, z = pts.T
    tr = go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="markers",
        name=name,
        legendgroup=name,
        marker=dict(size=ps, color=color, line_width=0.0, colorscale=colorscale),
    )
    fig.add_trace(tr)

def plot_camera(
    fig: go.Figure,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    color: str = "rgb(0, 0, 255)",
    name: Optional[str] = None,
    legendgroup: Optional[str] = None,
    fill: bool = False,
    size: float = 1.0,
    text: Optional[str] = None,
):
    """绘制相机锥体"""
    W, H = K[0, 2] * 2, K[1, 2] * 2
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H], [0, 0]])
    if size is not None:
        image_extent = max(size * W / 1024.0, size * H / 1024.0)
        world_extent = max(W, H) / (K[0, 0] + K[1, 1]) / 0.5
        scale = 0.5 * image_extent / world_extent
    else:
        scale = 1.0
    corners = to_homogeneous(corners) @ np.linalg.inv(K).T
    corners = (corners / 2 * scale) @ R.T + t
    legendgroup = legendgroup if legendgroup is not None else name

    x, y, z = np.concatenate(([t], corners)).T
    i = [0, 0, 0, 0]
    j = [1, 2, 3, 4]
    k = [2, 3, 4, 1]

    if fill:
        pyramid = go.Mesh3d(
            x=x,
            y=y,
            z=z,
            color=color,
            i=i,
            j=j,
            k=k,
            legendgroup=legendgroup,
            name=name,
            showlegend=False,
            hovertemplate=text.replace("\n", "<br>") if text else None,
        )
        fig.add_trace(pyramid)

    triangles = np.vstack((i, j, k)).T
    vertices = np.concatenate(([t], corners))
    tri_points = np.array([vertices[i] for i in triangles.reshape(-1)])
    x, y, z = tri_points.T

    pyramid = go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines",
        legendgroup=legendgroup,
        name=name,
        line=dict(color=color, width=2),
        showlegend=False,  # 完全不显示图例
        hovertemplate=text.replace("\n", "<br>") if text else None,
    )
    fig.add_trace(pyramid)

def plot_camera_colmap(
    fig: go.Figure,
    image: pycolmap.Image,
    camera: pycolmap.Camera,
    color: str = "rgb(0, 0, 255)",
    name: Optional[str] = None,
    **kwargs
):
    """从COLMAP对象绘制相机"""
    world_t_camera = image.cam_from_world.inverse()
    plot_camera(
        fig,
        world_t_camera.rotation.matrix(),
        world_t_camera.translation,
        camera.calibration_matrix(),
        color=color,
        name=name or image.name,
        text=f"Image: {image.name}\nID: {image.image_id}\nCamera ID: {image.camera_id}",
        **kwargs
    )

def plot_reconstruction_with_new_image(
    fig: go.Figure,
    rec: pycolmap.Reconstruction,
    new_image_name: str,
    max_reproj_error: float = 6.0,
    existing_camera_color: str = "rgb(0, 100, 255)",
    new_camera_color: str = "rgb(255, 0, 0)",
    min_track_length: int = 2,
    points: bool = True,
    cameras: bool = True,
    points_rgb: bool = True,
    cs: float = 1.0,
):
    """绘制3D重建，区分已有相机和新相机的颜色"""
    
    # 过滤异常点
    bbs = rec.compute_bounding_box(0.001, 0.999)
    p3Ds = [
        p3D
        for _, p3D in rec.points3D.items()
        if (
            (p3D.xyz >= bbs[0]).all()
            and (p3D.xyz <= bbs[1]).all()
            and p3D.error <= max_reproj_error
            and p3D.track.length() >= min_track_length
        )
    ]
    
    # 绘制3D点云
    if points and p3Ds:
        xyzs = [p3D.xyz for p3D in p3Ds]
        if points_rgb:
            pcolor = [p3D.color for p3D in p3Ds]
        else:
            pcolor = "rgba(255, 255, 255, 0.8)"
        plot_points(fig, np.array(xyzs), color=pcolor, ps=2, name=None)  # 不显示图例
    
    # 绘制相机，区分颜色
    if cameras:
        existing_cameras = []
        new_cameras = []
        
        for image_id, image in rec.images.items():
            if image.name == new_image_name:
                new_cameras.append(image)
            else:
                existing_cameras.append(image)
        
        # 绘制已有相机（蓝色）
        for image in existing_cameras:
            plot_camera_colmap(
                fig, image, rec.cameras[image.camera_id],
                color=existing_camera_color,
                name=None,  # 不显示图例
                legendgroup="existing_cameras",
                size=cs
            )
        
        # 绘制新相机（红色）
        for image in new_cameras:
            plot_camera_colmap(
                fig, image, rec.cameras[image.camera_id],
                color=new_camera_color,
                name=None,  # 不显示图例
                legendgroup="new_camera",
                size=cs * 1.5  # 和已有相机大小一致
            )
        
        print(f"已有相机数量: {len(existing_cameras)}")
        print(f"新相机数量: {len(new_cameras)}")
        
        # 输出新相机的位姿信息
        for image in new_cameras:
            world_t_camera = image.cam_from_world.inverse()
            print(f"\n新相机 '{image.name}' 的位姿信息:")
            print(f"位置: {world_t_camera.translation}")
            print(f"旋转矩阵:\n{world_t_camera.rotation.matrix()}")

def main():
    parser = argparse.ArgumentParser(description='可视化3D重建结果，区分新旧相机')
    parser.add_argument('--reconstruction_path', required=True, 
                       help='COLMAP重建结果路径 (models/X 文件夹)')
    parser.add_argument('--new_image_name', required=True, 
                       help='新添加的图像名称')
    parser.add_argument('--output_html', default='reconstruction_viz.html', 
                       help='输出的HTML文件名')
    parser.add_argument('--max_reproj_error', type=float, default=6.0,
                       help='最大重投影误差阈值')
    parser.add_argument('--min_track_length', type=int, default=2,
                       help='3D点的最小轨迹长度')
    parser.add_argument('--camera_size', type=float, default=1.0,
                       help='相机锥体大小')
    
    args = parser.parse_args()
    
    reconstruction_path = Path(args.reconstruction_path)
    
    if not reconstruction_path.exists():
        print(f"错误: 重建路径不存在: {reconstruction_path}")
        return
    
    print(f"加载重建结果: {reconstruction_path}")
    
    try:
        # 加载COLMAP重建结果
        rec = pycolmap.Reconstruction(reconstruction_path)
        print(f"重建统计:")
        print(f"  - 相机数量: {len(rec.cameras)}")
        print(f"  - 图像数量: {len(rec.images)}")
        print(f"  - 3D点数量: {len(rec.points3D)}")
        
        # 检查新图像是否在重建中
        new_image_found = False
        for image_id, image in rec.images.items():
            if image.name == args.new_image_name:
                new_image_found = True
                break
        
        if not new_image_found:
            print(f"警告: 新图像 '{args.new_image_name}' 未在重建中找到")
            print("可用的图像名称:")
            for image_id, image in rec.images.items():
                print(f"  - {image.name}")
        else:
            print(f"找到新图像: {args.new_image_name}")
        
        # 初始化3D图形
        fig = init_figure(height=800)
        
        # 绘制重建结果
        plot_reconstruction_with_new_image(
            fig,
            rec,
            args.new_image_name,
            max_reproj_error=args.max_reproj_error,
            existing_camera_color="rgb(0, 100, 255)",  # 蓝色
            new_camera_color="rgb(255, 0, 0)",         # 红色
            min_track_length=args.min_track_length,
            points=True,
            cameras=True,
            points_rgb=True,
            cs=args.camera_size,
        )
        
        # 添加标题
        fig.update_layout(
            title=dict(
                text=f"3D重建可视化 - 新图像: {args.new_image_name}",
                x=0.5,
                font=dict(size=16)
            )
        )
        
        # 保存HTML文件
        output_path = Path(args.output_html)
        fig.write_html(str(output_path))
        print(f"\n可视化结果已保存到: {output_path}")
        print("在浏览器中打开该文件查看3D重建结果")
        print("- 蓝色相机: 已有图像")
        print("- 红色相机: 新添加的图像")
        
        # 也可以直接显示（如果在Jupyter中运行）
        try:
            fig.show()
        except:
            pass
            
    except Exception as e:
        print(f"错误: 无法加载重建结果: {e}")
        return

if __name__ == "__main__":
    main()
