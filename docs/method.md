# Method, step by step

Section numbers refer to the paper. Function names are those of `src/ice_aprons`.

## 1. From the surveys to the M3C2 core points (processing/, CloudComPy)

1. **Registration on the LiDAR HD** (Sect. 4.1), on stable rock only, so that the ice changes do not bias it:
   ICP point-to-plane on the rock outside the ice outline + 15 m (Linceul, Mallory; rigid for TLS, free scale for
   UAV clouds, which carried scale errors of 1-4 %); 3D point-to-point ICP pruned from 1.5 to 0.4 m on 400 000 points
   (Tour Ronde, Triangle du Tacul, very steep walls); stable-cell ICP of the rockfall code (Tacul seracs).
2. **Ice / rock classification** (Sect. 4.2): random forest on geometric features of 20 cm voxels (eigenvalue
   features of the local covariance at 0.5, 1, 2 and 4 m), trained on hand-outlined clouds of the Linceul. Classes:
   1 ice, 2 sure rock, 3 uncertain.
3. **M3C2** (Sect. 4.3; Lague et al., 2013): core points every 1 m on the first survey, normals at 6 m oriented
   outward of the face, cylinder of 2 m diameter and 15 m depth. Distance > 0: the surface moved outward.
   LoD95 = 1.96 (sqrt(s1^2/n1 + s2^2/n2) + reg), reg = registration error measured on the sure stable rock of the pair.

The core points of each pair are in the dataset (`<site>/processed/m3c2/m3c2_<date1>__<date2>.laz`).

## 2. Ice of each pair (`sites.read_pair`)

* **Linceul**: a core point is ice if it is classified ice at either date, or uncertain with a significant change
  (classification 1 or 2 of the M3C2 file), and lies in the envelope of the hand-drawn cut-outs of the glacier
  (glacier_body = 1: union of the cut-outs of five surveys, closed, holes filled and grown by 3 m, on 1 m cells of
  the mean plane of the glacier). Sure rock with a significant change (rockfall scar, debris) is classification 3 and
  is left out.
* **Mallory**: inside the glacier body (`processed/glacier_body_mask_0.5m.tif`), the same for all pairs.
* **Tour Ronde**: same rule as the Linceul inside the two aprons drawn by hand on the 2022 LiDAR HD and grown by
  3 m (apron_id 1 lower, 2 upper).
* **Triangle du Tacul**: ice of the classifier (no outline drawn yet).

## 3. Budget of each pair (`budgets.py`, Table 2)

dh = mean (Linceul, Mallory) or median (Tour Ronde, Triangle du Tacul) of the M3C2 distances of the ice; LoD95 =
median over all core points where M3C2 is defined; volume = sum of the distances (one core point per m2 of surface),
except at the Mallory where the distances are averaged on 1 m cells in plan and divided by |normal_z| (volume of
vertical columns). On faces of 45-50 deg, the vertical change is about 1.6 times the change along the normal.

## 4. Exposure (`topo.py`, `correlations.py`)

PISR, slope and aspect are read at each ice core point. PISR: mean annual clear-sky irradiance on the inclined
surface, from the LiDAR HD DEM (`processing/pisr`). Slope and aspect: DEM smoothed over 2 m (Horn, 1981). Statistics:
point by point (Pearson, Spearman), on 50 classes of the variable (classes > 1000 points), and on 10 m blocks in plan
with a multiple regression (PISR, slope, cos and sin of the aspect). At the Linceul, the summers 2022-2023 and 2026
are also tested on the stable rock within 40 m of the glacier (its dh must not follow PISR), with the smooth
deformation of the rock (Gaussian of 25 m on 5 m cells) removed from the ice, and over 10/2025-09/2026 without the
UAV survey of June 2026.

## 5. Lliboutry decomposition (`lliboutry.py`, Table 3)

dh(i, t) = alpha_i + beta_t + eps(i, t) on blocks present at all periods (balanced design, two-way ANOVA without
replication). Share of the spatial variance that repeats = var(alpha) / (var(alpha) + var(eps)), with the ANOVA
estimator var(alpha) = (MS_alpha - MS_eps) / p. Blocks: 10 m (and 20 m) in plan from the 1 m dh grids of the ice
(Linceul, Mallory; at least half of the cells filled); 5 m in the front view (X, Z) from the core points, at least
8 points, periods scaled by their spatial standard deviation (Tour Ronde, Triangle du Tacul: walls of 50-70 deg
where plan blocks would mix very different elevations).

## 6. Tour Ronde: runout and ablation (`runout.py`)

Sources: scars of each period with >= 80 % sure rock at the first date and a median slope >= 60 deg. Routing:
multiple flow (Holmgren, 1994, weights tan(beta)^6) on the LiDAR HD DEM at 1 m, each scar alone, until the energy
line of travel angle 28 deg falls below the ground. Runout zone: cells crossed by >= 5 m3 of debris. The ice change
inside and outside the zone is compared raw, stratified (20 m of elevation x 10 deg of slope, or x distance to the
rock edge), and by a regression on 5 m front-view blocks with elevation, slope, northness, eastness, PISR (and
distance to the rock edge), with a 95 % interval from 1000 bootstrap draws of 25 m tiles (seed 1). Control: the
zone of 2023-2026 applied to 2022-2023, before the large rockfalls. The sensitivity runs of the dataset
(`measurements/runout_sensitivity/`) change alpha (25, 28, 32 deg), the exponent (2, 6, 12) and the threshold
(1, 20 m3): set `runout.ALPHA`, `runout.EXPONENT` and `runout.T_MIN` to rerun them.
