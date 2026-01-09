// =====================
// Gmsh 4.15.0 官方标准语法（基于点定义闭合圆）
// =====================
SetFactory("OpenCASCADE");

// 1. 定义基础点（圆心+圆上点）
Point(1) = {0, 0, 0, 0.1};    // 圆心 (x,y,z, 网格尺寸)
Point(2) = {1.0, 0, 0, 0.1};  // 外圆上的点 (R=1.0)
Point(3) = {0.85, 0, 0, 0.1}; // 内圆上的点 (r=0.85)

// 2. 定义圆弧（通过三点闭合：起点→圆心→终点）
// 外圆：起点=Point(2), 圆心=Point(1), 终点=Point(2)（闭合圆）
Circle(1) = {2, 1, 2};
// 内圆：起点=Point(3), 圆心=Point(1), 终点=Point(3)（闭合圆）
Circle(2) = {3, 1, 3};

// 3. 定义曲线环（闭合曲线）
Curve Loop(1) = {1};  // 外圆曲线环
Curve Loop(2) = {2};  // 内圆曲线环

// 4. 定义平面曲面（分区）
Plane Surface(1) = {1, -2};  // 外环（外圆-内圆）→ 后续强制四边形
Plane Surface(2) = {2};      // 内环 → 三角形

// 5. 网格控制（核心：仅外环重组为四边形）
Mesh.CharacteristicLengthMin = 0.05;  // 最小网格尺寸
Mesh.CharacteristicLengthMax = 0.1;   // 最大网格尺寸
Recombine Surface{1};                 // 外环曲面强制四边形
Mesh 2;                               // 生成2D网格

// 6. 物理组（用于meshio识别单元类型）
Physical Surface("Inner_Tri") = {2};       // 内部三角形区域
Physical Surface("Boundary_Quad") = {1};  // 边界四边形区域
Physical Curve("Dirichlet") = {1};        // 外圆边界

// 7. 保存网格文件
Save "circle_hybrid.msh";