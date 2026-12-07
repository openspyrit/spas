# -*- coding: utf-8 -*-
"""
Reconstruction of the 3D acquisition of 2026-12-03 (Drosophila, cuvette n2, leg n2, 16x256, Nz 7.1 - 7.6 mm, Lc 525 / 611 nm),
interrupted during the last spectral acquisition (Nz = 7.6 mm, Lc = 611 nm).

After a full reinitialization, on 2026-12-04, the spectral acquisition Nz = 7.6 mm / Lc = 611 nm and all the spatial
images were acquired again (stage_position not saved in metadata.json). The other 11 spectral acquisitions are of 2026-12-03.

Check of the positions (cell 'Registration check') : each spatial image of 2026-12-04 matches the 525 nm cube of
2026-12-03 at the same Nz with the same shift (within 1 pixel of the cube, 23 um) : the PI stage came back to the same
absolute positions, nothing to correct between the two days. The 611 nm cubes are mostly noise (no structure to register
the new 611 nm / 7.6 mm cube on the old ones) : a shift can be given to it in shift_611_76 if needed.

Uses the functions of spas only (nothing changed in spas).
"""

import os
for scripts_dir in ('E:\\openspyrit\\spas\\scripts', 'C:\\openspyrit\\spas\\scripts'):   # acquisition PC, office PC
    if os.path.isdir(scripts_dir):
        os.chdir(scripts_dir)
        break
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, shift as nd_shift


#%% Acquisition
data_folder_name = '2026-12-03_Drosophila'
data_name = 'obj_cuve_n2-leg_n2_3D_source_lasers-473-561nm_Lc_525nm_Gr_1_Walsh_sparse_im_16x256_ti_4000ms_zoom_x1'
#%% read metadata and raw_data (slit, lambda, Npatterns, NA, NLc, NR)
from spas.acquisition_SPIM1D import read_metadata, func_path, load_raw_data

all_path = func_path(data_folder_name, data_name, ask_overwrite = False)
dmd_params, spectrograph_params, cam_spat_params, cam_spec_params, acquisition_params, combi_params = read_metadata(all_path.subfolder_path + '/metadata.json')
raw_data = load_raw_data(all_path.raw_data_path, acquisition_params)
print('raw_data : ' + str(raw_data.shape) + ' (slit, lambda, Npatterns, NA, NLc, NR)')
#%% Reconstruction with the experimental matrix H_exp and spatial images
from spas.reconstruction_SPIM1D import had_exp_reco, spatial_reco

had_exp_reco_all = had_exp_reco(raw_data, acquisition_params, combi_params, all_path,
                                H_exp_key      = {525: '473nm', 611: '561nm'},   # lasers of laser_switch (lasers_state empty in metadata.json)
                                iLc_reco       = None,   # all the Lc
                                lambda_central = None,
                                c_step         = 10,
                                crop_level     = 0.3,
                                bin_x          = None,
                                Nx_full        = False,
                                rcond          = 1e-3,
                                med_filt       = True,
                                save_fig       = True)   # (slit, x, lambda, Nz, Lc)
spatial_acqui = spatial_reco(acquisition_params, all_path)   # (rows, cols, Nz)
#%% Registration check : spatial images (2026-12-04) vs 525 nm cubes (2026-12-03), 611 nm / 7.6 mm (2026-12-04) vs 525 nm
Nz = np.atleast_1d(np.asarray(acquisition_params.Nz, dtype = float))
S, X = had_exp_reco_all.shape[:2]
py, px, ps = 2.98 / S, 2.27 / X, 1.46e-3   # (mm) pixel of the cube along the slit, along x, pixel of the spatial camera

def norm_img(im, sigma = 1.0, highpass = None):
    im = gaussian_filter(im, sigma)
    if highpass:
        im = im - gaussian_filter(im, highpass)   # background (stray light) removed
    return (im - im.mean()) / (im.std() + 1e-12)

def best_shift(ref, img, max_dy, max_dx, min_overlap = 0.6):
    """(r, dy, dx) : img placed at (dy, dx) on ref (ref[y + dy, x + dx] ~ img[y, x]) with the best Pearson correlation."""
    best = (-2.0, 0, 0)
    for dy in range(-max_dy, max_dy + 1):
        for dx in range(-max_dx, max_dx + 1):
            ya, yb, xa, xb = max(dy, 0), max(-dy, 0), max(dx, 0), max(-dx, 0)
            h, w = min(ref.shape[0] - ya, img.shape[0] - yb), min(ref.shape[1] - xa, img.shape[1] - xb)
            if h <= 0 or w <= 0 or h * w < min_overlap * img.size:
                continue
            a = ref[ya:ya + h, xa:xa + w].ravel(); b = img[yb:yb + h, xb:xb + w].ravel()
            a, b = a - a.mean(), b - b.mean()
            r = (a @ b) / (np.sqrt((a @ a) * (b @ b)) + 1e-12)
            if r > best[0]:
                best = (r, dy, dx)
    return best

spat_grid = [norm_img(zoom(spatial_acqui[:, :, k].astype(float), (ps / py, ps / px), order = 1), highpass = 10)
             for k in range(len(Nz))]   # spatial images on the grid of the cube
spec_525 = [norm_img(had_exp_reco_all[:, :, :, k, 0].sum(axis = 2)) for k in range(len(Nz))]
print('correlation r (dy, dx in pixels of the cube) : 525 nm cube (03/12, rows) on the spatial images (04/12, columns)')
print('             ' + ''.join('spatial %.1f    ' % z for z in Nz))
for k in range(len(Nz)):
    print('525 nm %.1f  ' % Nz[k] + ' '.join('%.2f (%3d,%3d)' % best_shift(spat_grid[j], spec_525[k], S // 2 + 10, spat_grid[j].shape[1] // 2 + 10)
                                           for j in range(len(Nz))))
print('-> same Nz (diagonal) : same shift for all the Nz = same position of the PI stage on the two days')

def left(im):   # the right columns of the 611 nm cubes are noisy
    return norm_img(im, sigma = 2.5)[:, :75]
r, dy, dx = best_shift(left(had_exp_reco_all[:, :, :, -1, 0].sum(axis = 2)), left(had_exp_reco_all[:, :, :, -1, 1].sum(axis = 2)), 30, 20)
print('611 nm / %.1f mm (04/12) on 525 nm / %.1f mm (03/12) : r = %.2f, dy = %d px (%.3f mm), dx = %d px (%.3f mm) '
      '(different emissions : not necessarily a shift of the stage)' % (Nz[-1], Nz[-1], r, dy, dy * py, dx, dx * px))
#%% Correction of the 611 nm / 7.6 mm cube (2026-12-04) : shift in pixels of the cube (slit, x), (0, 0) : none (positions checked above)
shift_611_76 = (0, 0)   # ex. (-7, -5) to put the 611 nm spot on the 525 nm spot

had_rec = had_exp_reco_all.copy()
if shift_611_76 != (0, 0):
    had_rec[:, :, :, -1, 1] = nd_shift(had_exp_reco_all[:, :, :, -1, 1], (shift_611_76[0], shift_611_76[1], 0), order = 1, mode = 'constant')
    print('611 nm / %.1f mm shifted by %s pixels' % (Nz[-1], str(shift_611_76)))
    np.savez_compressed(all_path.subfolder_path + '/had_exp_reco_shifted.npz', had_exp_reco_all = had_rec.astype(np.float32))   # (slit, x, lambda, Nz, Lc) ; had_exp_reco.npz : not shifted (written by had_exp_reco)
#%% Plot Spatial and had_exp reconstruction
from spas.visualization_SPIM1D import plot_acqui, plot_fusion_2D

plot_acqui(had_rec, spatial_acqui, acquisition_params, all_path, name = 'had_exp_reco', iLc = 0, plot_spatial = True)
#%% 2D fusion : spatial camera (gray), 525 nm green, 611 nm red, overlap yellow / orange (web browser)
fig_2D = plot_fusion_2D(had_rec, spatial_acqui, acquisition_params, all_path, name = 'had_exp_reco',
                        register          = True,     # cubes placed on the spatial images by cross-correlation (one shift for all the Nz)
                        n_cols            = 4,
                        spec_fov_slit_mm  = 2.98,
                        spec_fov_x_mm     = 2.27,
                        spec_colors       = None,
                        spec_lambda_range = None,
                        spec_smooth       = 1.0,
                        spec_threshold    = 0.1,
                        spec_opacity      = 0.9,
                        spec_overlap      = True,
                        spat_px_um        = 1.46,
                        spat_gamma        = 0.5,
                        spat_bin          = 4)
