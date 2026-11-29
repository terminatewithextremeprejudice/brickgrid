# brickgrid

Implementation of the voxel hierarchy from "Real-time Ray tracing and Editing of Large Voxel Scenes" by (Thijs van Wingerden, Utrecht University, 2015).

Ray tracing is performed using a 3D-DDA (3D Digital Differential Analyzer) grid traversal on each level of the hierarchy, terminating when a solid cell is encountered or the ray exits the grid.

![Example](screenshot.png)
