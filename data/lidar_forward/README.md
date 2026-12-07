# Lidar forward angle and direction (T4), 2026-12-06

STL-19P on the car, read straight from the serial port with `pi/lidar_dump.py` (3 s each, every point
kept: `deg` raw angle in degrees, `r` range in m (0 = no return), `scan` revolution index). The car was
on its rack (wheels in the air); nothing moved during a capture. Distances to the wall and box were
set by eye by Jason.

| File | Scene | Revolutions | Points |
|---|---|---|---|
| `2026-12-06_wall_front.npz` | wall about 19 cm in front of the car, "maybe not quite straight"; a cabinet to the left (given as a bit over 30 cm; the scan has a flat face at 0.68 m on the left) | 30 | 15060 |
| `2026-12-06_box_left.npz` | car moved; a box about 15 cm from the lidar on the car's left; a wall about 27 cm ahead | 31 | 15276 |

Results (analysis in `pi/README.md`):

- Front wall: a straight line at 0.202-0.204 m from the lidar, normal at raw 357.4 / 359.7 / 2.1 deg
  (least-squares line over raw 330-30, 300-40 and 345-15 deg; 3.1 / 4.6 / 2.5 mm rms off the line).
- Box: face at 0.153 m, normal at raw 268.4 deg (raw 245-295). So the car's left is raw ~270: the raw
  angles increase clockwise, and forward is raw ~0 (358 from the box, 357-2 from the wall).
- A part of the car returns 5-7 cm at raw 126-140 deg in both files (in the second also about 11 cm
  at raw 122-130, possibly the charging cable). Almost all zero ranges (0.43 % / 0.02 % of points) are
  in raw 120-142.
- Range noise on the wall at 0.20 m: per 1-degree bin, the std of the per-revolution median is
  0.5 mm (median over raw -20..20), at most 0.7 mm.
