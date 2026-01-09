import gmsh

gmsh.initialize()
gmsh.model.add("domain")

# 建几何
gmsh.model.occ.addRectangle(0,0,0,1,1)

# 生成网格
gmsh.model.mesh.generate(2)

gmsh.write("mesh.msh")
gmsh.finalize()
