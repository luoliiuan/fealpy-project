# visualization.py
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from fealpy.backend import backend_manager as bm

# ===== 新增：定义图片输出目录 =====
# 1. 获取当前脚本目录（main.py所在目录）
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 2. 定义图片输出子文件夹（可自定义名称，如output_plots）
PLOT_OUTPUT_DIR = os.path.join(CURRENT_DIR, "output_plots")

# 3. 自动创建文件夹（若不存在）
if not os.path.exists(PLOT_OUTPUT_DIR):
    os.makedirs(PLOT_OUTPUT_DIR)
    print(f"[INFO] 创建图片输出文件夹：{PLOT_OUTPUT_DIR}")


def plot_mesh_with_ids(mesh, nx, ny, p):
    """绘制网格+节点/单元/边编号"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    edge = mesh.entity('edge')
    
    fig, ax = plt.subplots(figsize=(8, 8))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='gray', lw=1.0, alpha=0.8)
    
    # 节点编号
    for i, (x, y) in enumerate(node):
        ax.text(x, y, f'{i}', fontsize=9, ha='center', va='center', color='black', weight='bold')
    
    # 单元编号
    cell_centers = np.mean(node[cell], axis=1)
    for i, (x, y) in enumerate(cell_centers):
        ax.text(x, y, f'{i}', fontsize=8, ha='center', va='center', color='red')
    
    # 边编号
    edge_mid = np.mean(node[edge], axis=1)
    for i, (x, y) in enumerate(edge_mid):
        ax.text(x, y, f'{i}', fontsize=7, ha='center', va='center', color='green', alpha=0.8)
    
    # 突出L形边界
    ax.axvline(x=0, ymin=-1, ymax=0, color='red', lw=2, linestyle='--')
    ax.axhline(y=0, xmin=0.5, xmax=1, color='red', lw=2, linestyle='--')
    
    ax.set_aspect('equal')
    ax.set_title(f"L-shape Mesh (nx={nx}, ny={ny})\nNodes(black), Cells(red), Edges(green)", fontsize=12)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    plt.tight_layout()
    save_path = os.path.join(CURRENT_DIR, 'mesh_with_ids.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()

def plot_scalar_contour(mesh, U_np, nx, ny, p):
    """绘制标量等值线图"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    fig, ax = plt.subplots(figsize=(8, 6))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='lightgray', lw=0.5, alpha=0.5)
    
    contour = ax.tricontour(tri, U_np, levels=15, colors='black', linewidths=1.0)
    ax.clabel(contour, inline=True, fontsize=8, fmt='%.3f')
    contourf = ax.tricontourf(tri, U_np, levels=15, cmap='viridis', alpha=0.8)
    
    cbar = plt.colorbar(contourf, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('u(x, y)', fontsize=10)
    
    ax.axvline(x=0, ymin=-1, ymax=0, color='red', lw=2, linestyle='--')
    ax.axhline(y=0, xmin=0.5, xmax=1, color='red', lw=2, linestyle='--')
    
    ax.set_aspect('equal')
    ax.set_title(f"Scalar Solution u (p={p}) - Contours", fontsize=12)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    plt.tight_layout()
    save_path = os.path.join(CURRENT_DIR, 'scalar_contour.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()

def plot_scalar_fill(mesh, U_np, nx, ny, p):
    """绘制标量连续着色图"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    fig, ax = plt.subplots(figsize=(8, 6))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    tpc = ax.tripcolor(tri, U_np, shading='gouraud', cmap='viridis', alpha=0.9)
    ax.triplot(tri, color='black', lw=0.3, alpha=0.5)
    
    ax.axvline(x=0, ymin=-1, ymax=0, color='red', lw=2, linestyle='--')
    ax.axhline(y=0, xmin=0.5, xmax=1, color='red', lw=2, linestyle='--')
    
    cbar = plt.colorbar(tpc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('u(x, y)', fontsize=10)
    
    ax.set_aspect('equal')
    ax.set_title(f"Scalar Solution u - Continuous Coloring (p={p})", fontsize=12)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    plt.tight_layout()
    
    # ===== 修改：保存到output_plots文件夹 =====
    save_path = os.path.join(PLOT_OUTPUT_DIR, 'scalar_contour.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"[INFO] 图片已保存：{save_path}")
    plt.show()

def plot_gradient_quiver(mesh, uh, nx, ny, p):
    """绘制梯度矢量箭头图"""
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    # 计算节点梯度（p=1时单元平均）
    if p == 1:
        qf_cell = mesh.quadrature_formula(1, 'cell')
        bcs_c, ws_c = qf_cell.get_quadrature_points_and_weights()
        grad_uh_cell = uh.grad_value(bcs_c)
        grad_uh_cell = bm.squeeze(grad_uh_cell, axis=1)
        
        node_grad = np.zeros_like(node)
        node_count = np.zeros(node.shape[0])
        for c in range(mesh.number_of_cells()):
            nodes_in_cell = cell[c]
            node_grad[nodes_in_cell] += grad_uh_cell[c]
            node_count[nodes_in_cell] += 1
        node_grad = node_grad / node_count[:, np.newaxis]
    else:
        node_grad = uh.grad_value(mesh.bc_to_point([[1/3, 1/3, 0]]))
    
    # 绘图
    fig, ax = plt.subplots(figsize=(8, 6))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='lightgray', lw=0.5, alpha=0.5)
    
    quiver = ax.quiver(node[:, 0], node[:, 1], node_grad[:, 0], node_grad[:, 1],
                       angles='xy', scale_units='xy', scale=5.0, width=0.004,
                       cmap='coolwarm', alpha=0.8)
    
    grad_mag = np.sqrt(node_grad[:, 0]**2 + node_grad[:, 1]**2)
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(vmin=grad_mag.min(), vmax=grad_mag.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|∇u| (gradient magnitude)', fontsize=10)
    
    ax.axvline(x=0, ymin=-1, ymax=0, color='red', lw=2, linestyle='--')
    ax.axhline(y=0, xmin=0.5, xmax=1, color='red', lw=2, linestyle='--')
    
    ax.set_aspect('equal')
    ax.set_title(f"Gradient of u (∇u) at Nodes (p={p})", fontsize=12)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    plt.tight_layout()
    save_path = os.path.join(CURRENT_DIR, 'gradient_quiver.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()

def export_vtu(mesh, uh, U_np, nx, ny, p):
    """导出VTU文件（可选：也放到output_plots文件夹）"""
    # 若想把VTU也放到output_plots，新增以下目录
    vtu_output_dir = os.path.join(CURRENT_DIR, "output_plots")
    if not os.path.exists(vtu_output_dir):
        os.makedirs(vtu_output_dir)
    node = mesh.entity('node')
    cell = mesh.entity('cell')
    
    # 计算节点梯度（p=1时）
    if p == 1:
        qf_cell = mesh.quadrature_formula(1, 'cell')
        bcs_c, ws_c = qf_cell.get_quadrature_points_and_weights()
        grad_uh_cell = uh.grad_value(bcs_c)
        grad_uh_cell = bm.squeeze(grad_uh_cell, axis=1)
        
        node_grad = np.zeros_like(node)
        node_count = np.zeros(node.shape[0])
        for c in range(mesh.number_of_cells()):
            nodes_in_cell = cell[c]
            node_grad[nodes_in_cell] += grad_uh_cell[c]
            node_count[nodes_in_cell] += 1
        node_grad = node_grad / node_count[:, np.newaxis]
        
        # 节点数据
        mesh.nodedata['u'] = U_np
        mesh.nodedata['|∇u|'] = np.sqrt(node_grad[:, 0]**2 + node_grad[:, 1]**2)
        mesh.nodedata['∇u_x'] = node_grad[:, 0]
        mesh.nodedata['∇u_y'] = node_grad[:, 1]
    
    # 单元中心值
    qf_cell = mesh.quadrature_formula(2, 'cell')
    bcs2, ws2 = qf_cell.get_quadrature_points_and_weights()
    u_cq = uh.value(bcs2)
    w = ws2 / bm.sum(ws2)
    u_cell = bm.einsum('q, cq -> c', w, u_cq)
    u_cell = np.asarray(u_cell)
    mesh.celldata['u_cell'] = u_cell
    
      # ===== 修改：VTU也保存到output_plots（可选）=====
    out_path = os.path.join(vtu_output_dir, f"exp0004_tri_nx{nx}_ny{ny}_p{p}.vtu")
    mesh.to_vtk(out_path)
    print(f"[VTK] 写入完成: {out_path}")