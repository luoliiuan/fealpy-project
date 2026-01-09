# visualization.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from fealpy.backend import backend_manager as bm
import os

def plot_mesh_with_ids(mesh, radius, style_config):
    """绘制网格+编号（保存到results文件夹）"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    edge = mesh.entity('edge')
    
    plt.rcParams['font.size'] = style_config['font_size']
    plt.rcParams['figure.dpi'] = style_config['dpi']
    
    fig, ax = plt.subplots(figsize=style_config['figsize_mesh'])
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='gray', lw=1.0, alpha=0.8)
    
    # 节点编号
    for i, (x, y) in enumerate(node):
        ax.text(x, y, f'{i}', fontsize=8, ha='center', va='center', color='black', weight='bold')
    
    # 单元编号
    cell_centers = np.mean(node[cell], axis=1)
    for i, (x, y) in enumerate(cell_centers):
        ax.text(x, y, f'{i}', fontsize=7, ha='center', va='center', color='red')
    
    # 边编号
    edge_mid = np.mean(node[edge], axis=1)
    for i, (x, y) in enumerate(edge_mid):
        ax.text(x, y, f'{i}', fontsize=6, ha='center', va='center', color='green', alpha=0.8)
    
    # 圆边界参考线
    theta_circle = np.linspace(0, 2*np.pi, 100)
    x_circle = radius * np.cos(theta_circle)
    y_circle = radius * np.sin(theta_circle)
    ax.plot(x_circle, y_circle, 'b--', lw=1.5, alpha=0.8, label='Circle Boundary')
    
    ax.set_aspect('equal')
    ax.set_title(f"Circle Mesh (h={style_config.get('h_mesh', 0.2)}, radius={radius})\nNodes(black), Cells(red), Edges(green)", fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    plt.tight_layout()
    
    # 保存到results文件夹
    save_path = os.path.join(style_config['result_dir'], 'circle_mesh_with_ids.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"✅ 网格图已保存到: {save_path}")
    plt.show()

def plot_vector_quiver(mesh, U_np, radius, style_config):
    """绘制矢量箭头图（保存到results文件夹）"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    plt.rcParams['font.size'] = style_config['font_size']
    plt.rcParams['figure.dpi'] = style_config['dpi']
    
    fig, ax = plt.subplots(figsize=style_config['figsize_quiver'])
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='lightgray', lw=0.5, alpha=0.5)
    
    # 矢量箭头
    quiver = ax.quiver(node[:, 0], node[:, 1], U_np[:, 0], U_np[:, 1],
                       angles='xy', scale_units='xy', scale=1.0, width=0.004,
                       cmap='viridis', color='blue', alpha=0.8)
    
    # 颜色条
    umag = np.sqrt(U_np[:, 0]**2 + U_np[:, 1]**2)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=umag.min(), vmax=umag.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|u| (magnitude)', fontsize=10)
    
    # 圆边界
    theta_circle = np.linspace(0, 2*np.pi, 100)
    x_circle = radius * np.cos(theta_circle)
    y_circle = radius * np.sin(theta_circle)
    ax.plot(x_circle, y_circle, 'b--', lw=1.5, alpha=0.8, label='Circle Boundary')
    
    ax.set_aspect('equal')
    ax.set_title(f"Vector Field u at Nodes (Circle Domain, p={style_config.get('p_order', 1)})", fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    plt.tight_layout()
    
    # 保存到results文件夹
    save_path = os.path.join(style_config['result_dir'], 'circle_vector_quiver.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"✅ 矢量箭头图已保存到: {save_path}")
    plt.show()

def plot_magnitude_fill(mesh, U_np, radius, style_config):
    """绘制|u|着色图（保存到results文件夹）"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    plt.rcParams['font.size'] = style_config['font_size']
    plt.rcParams['figure.dpi'] = style_config['dpi']
    
    fig, ax = plt.subplots(figsize=style_config['figsize_magnitude'])
    umag = np.sqrt(U_np[:, 0]**2 + U_np[:, 1]**2)
    
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    tpc = ax.tripcolor(tri, umag, shading='gouraud', cmap='viridis', alpha=0.9)
    ax.triplot(tri, color='black', lw=0.3, alpha=0.5)
    
    # 圆边界
    theta_circle = np.linspace(0, 2*np.pi, 100)
    x_circle = radius * np.cos(theta_circle)
    y_circle = radius * np.sin(theta_circle)
    ax.plot(x_circle, y_circle, 'b--', lw=1.5, alpha=0.8, label='Circle Boundary')
    
    cbar = plt.colorbar(tpc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|u| (magnitude)', fontsize=10)
    
    ax.set_aspect('equal')
    ax.set_title(f"Magnitude of u (|u|) - Circle Domain", fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    plt.tight_layout()
    
    # 保存到results文件夹
    save_path = os.path.join(style_config['result_dir'], 'circle_magnitude_fill.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"✅ 幅值着色图已保存到: {save_path}")
    plt.show()

def plot_component_fill(mesh, U_np, radius, style_config):
    """绘制分量着色图（保存到results文件夹）"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    plt.rcParams['font.size'] = style_config['font_size']
    plt.rcParams['figure.dpi'] = style_config['dpi']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=style_config['figsize_component'])
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    theta_circle = np.linspace(0, 2*np.pi, 100)
    x_circle = radius * np.cos(theta_circle)
    y_circle = radius * np.sin(theta_circle)
    
    # u1分量
    tpc1 = ax1.tripcolor(tri, U_np[:, 0], shading='gouraud', cmap='coolwarm', alpha=0.9)
    ax1.triplot(tri, color='black', lw=0.3, alpha=0.5)
    ax1.plot(x_circle, y_circle, 'b--', lw=1.5, alpha=0.8, label='Circle Boundary')
    ax1.set_aspect('equal')
    ax1.set_title(f"u₁ Component (Circle Domain)", fontsize=12)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.legend()
    cbar1 = plt.colorbar(tpc1, ax=ax1, fraction=0.046, pad=0.03)
    cbar1.set_label('u₁ value', fontsize=10)
    
    # u2分量
    tpc2 = ax2.tripcolor(tri, U_np[:, 1], shading='gouraud', cmap='coolwarm', alpha=0.9)
    ax2.triplot(tri, color='black', lw=0.3, alpha=0.5)
    ax2.plot(x_circle, y_circle, 'b--', lw=1.5, alpha=0.8, label='Circle Boundary')
    ax2.set_aspect('equal')
    ax2.set_title(f"u₂ Component (Circle Domain)", fontsize=12)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.legend()
    cbar2 = plt.colorbar(tpc2, ax=ax2, fraction=0.046, pad=0.03)
    cbar2.set_label('u₂ value', fontsize=10)
    
    plt.suptitle(f"Components of u (Circle Domain, p={style_config.get('p_order', 1)})", fontsize=14)
    plt.tight_layout()
    
    # 保存到results文件夹
    save_path = os.path.join(style_config['result_dir'], 'circle_component_fill.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"✅ 分量着色图已保存到: {save_path}")
    plt.show()

def export_vtk(mesh, U_np, uh, h_mesh, p_order, result_dir):
    """导出VTU文件（保存到results文件夹）"""
    if p_order == 1:
        mesh.nodedata['u'] = U_np
        mesh.nodedata['u1'] = U_np[:, 0]
        mesh.nodedata['u2'] = U_np[:, 1]
        mesh.nodedata['|u|'] = np.sqrt((U_np**2).sum(axis=1))
    
    # 单元中心向量
    qf_cell = mesh.quadrature_formula(2, 'cell')
    bcs2, ws2 = qf_cell.get_quadrature_points_and_weights()
    u_cq = uh.value(bcs2)
    w = ws2 / bm.sum(ws2)
    u_cell = bm.einsum('q, cqk -> ck', w, u_cq)
    u_cell = np.asarray(u_cell)
    
    mesh.celldata['u_cell'] = u_cell
    mesh.celldata['|u|_cell'] = np.sqrt((u_cell**2).sum(axis=1))
    
    # 保存到results文件夹
    out_name = f"exp0014_circle_h{h_mesh}_p{p_order}.vtu"
    out_path = os.path.join(result_dir, out_name)
    mesh.to_vtk(out_path)
    print(f"✅ VTU文件已保存到: {out_path}")

def run_visualization(mesh, U_np, uh, config):
    """统一调用可视化函数"""
    # 补充样式配置
    style_config = config['PLOT_STYLE']
    style_config['h_mesh'] = config['H_MESH']
    style_config['p_order'] = config['P_ORDER']
    
    # 网格+编号
    if config['PLOT_CONFIG']['SHOW_MESH_WITH_IDS']:
        plot_mesh_with_ids(mesh, config['RADIUS'], style_config)
    
    # 矢量箭头
    if config['PLOT_CONFIG']['SHOW_VECTOR_QUIVER']:
        plot_vector_quiver(mesh, U_np, config['RADIUS'], style_config)
    
    # 幅值着色
    if config['PLOT_CONFIG']['SHOW_MAGNITUDE_FILL']:
        plot_magnitude_fill(mesh, U_np, config['RADIUS'], style_config)
    
    # 分量着色
    if config['PLOT_CONFIG']['SHOW_COMPONENT_FILL']:
        plot_component_fill(mesh, U_np, config['RADIUS'], style_config)
    
    # 导出VTU
    if config['PLOT_CONFIG']['EXPORT_VTU']:
        export_vtk(mesh, U_np, uh, config['H_MESH'], config['P_ORDER'], config['PLOT_STYLE']['result_dir'])
    
    print(f"\n✅ 所有结果已保存到 {config['PLOT_STYLE']['result_dir']} 文件夹！")