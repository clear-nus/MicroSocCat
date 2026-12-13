SoCCat v1.5 printable parts, servos and shells (STL, mm, robot frame B: x forward, y left, z up; parts are in
assembled position at the zero pose, not laid flat). Which body carries which part: robot.yaml `links:`.
Masses: robot.yaml `mass:` (per-mesh mass, infill and shell-wall settings, point masses).

Body:   FRONT, BACK (hull halves), HEADSHELL; frame MID, FLOOR, BPLATE, ribs/rails/seams (MRIB*, BRIB*, SEAM*, RAIL*, FLRIB)
Neck:   NBR (neck ring), HSINK, HPL*/HPR*, HPOST*, SPP*, HORNH, IDLH
Arms:   SHBALL*/SHBR* (upper arm shell/bracket), ARM* (forearm shell), APOCK*, HORNA*, HUBA*
Legs:   leg_<part>_L / _R: THIGH, HAUNCH, SHIN plates (SPI/SPO), FOOT, SOLE, plates TPI/TPO, hip brackets RBA/RBB/YB, horns, hubs
Servos: S1, S6, S11, S12, S13, S15, SR*, leg_*_RS/PS/KS/AS (XL330 housings)

collision/: convex pieces (CoACD) of the 21 concave meshes, <mesh>_<n>.stl. MuJoCo collides each mesh as its
convex hull, so open shells need pieces. Made by soccat_rl's robot/soccat_v15/decompose_collision.py; rerun it
(slow: minutes) when one of those meshes changes.

Source: the v1.5 generator (export_links12.py from gen12.py), "V2.0_SoCCat exploded model v1.5".
