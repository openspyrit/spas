#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 2026
@author: mahieu

Sharpness of the light sheet vs its position on the DMD (offset of the pattern), to evaluate 2D Walsh patterns
(several light sheets side by side on the DMD) : for each offset, autofocus of the collection objective on the
finest Walsh pattern (127), images of a set of Walsh patterns at the best focus and a z-stack (scan_offsets).
Sample : fluorescent cuvette (uniform), spatial camera.

Evaluation (cell "Analysis") :
- modulation of the Walsh function k : M_k = sum |P - N| / sum (P + N) in the light sheet (P, N : positive and negative
  patterns minus the all-OFF image) ; M_k = 1 for a perfect projection, it decreases when the projection is blurred.
  The finest function (k = 63, patterns 126 / 127) is the most sensitive.
- M_63 along the propagation (bands of columns of the camera) : where the light sheet stays sharp.
- light sheet too degraded for a clean image : M_63 < 50 % of its best value (all offsets and bands).
- best focus of the objective vs offset : displacement of the light sheet along Nz ; best focus of each band in the
  z-stack : tilt of the light sheet with respect to the focal plane.
"""


# packages
import os
os.chdir('C:\\openspyrit\\spas\\scripts')
import glob, re, json
import numpy as np
import time
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter

from spas.DMD_module import init_DMD, disconnect_DMD, play_one_pattern
from spas.cam_Andor_module import AndorCam
from spas.PI_module import PIStage
from spas.shutter_TSC001_module import ThorlabsShutter
from spas.flipping_mirror_MFF101_module import MFF
from spas.stage_collect_obj_module import CollectObjStage, sharpness
from spas.combiner_module import Combiner
from spas.acquisition_SPIM1D import func_path, scan_offsets, walsh_pair
#%% Initialize hardware (no spectrograph nor spectral camera : spatial camera only)
DMD, DMD_initial_memory = init_DMD(dmd_lib_version = '4.3')
cam_spat = AndorCam()
cam_spat.init(model = 'ZYLA-4.2P-USB3-S', SN = 'VSC-10323', arm = 'spatial')
stage = PIStage()
stage.init(model = 'C-884', SN = '0000000000', verbose = True)
shutter = ThorlabsShutter()
shutter.init(model = 'TSC001', SN = '85855593')
mirror = MFF()
mirror.init(model = 'MFF101', SN = '37010810')
obj_stage = CollectObjStage()
obj_stage.init(model = 'Z825B', SN = '83850559', home = True)   # homed : needed by the autofocus
combi = Combiner()
combi.init(model = 'combiner', SN = '2')
#%% PI stage, collection objective and laser
# stage.move_to_middle()
position = stage.read_position(verbose = True)
obj_stage.go_to_last_position(verbose = True)   # collection objective back to its position of the last session

exc_lambda = 473 # (nm) 515 nm is absorbed by the fluorophore of the cuvette
combi.set_power(exc_lambda, 20, unit = 'mW')   # laser (nm), power
combi.laser_on(exc_lambda)
#%% setup Spatial Camera
cam_spat_params = cam_spat.setup(expos_time  = 0.2,      # (s) no saturation on pattern 0 (all the light sheet ON)
                                 gain        = 1,        # 1 or 2
                                 width       = 2048,     # max = 2048
                                 height      = 2048,     # max = 2048
                                 offsetX     = 1,        # min = 1
                                 offsetY     = 1,        # min = 1
                                 binningX    = 1,        # int < 2048
                                 binningY    = 1,        # int < 2048
                                 encodPix    = 12,       # 12 or 16 bit
                                 snapshot    = True)     # True : one image per pattern
#%% display spatial camera in continous mode : pattern 127 at the center of the DMD, focus by hand or with the AUTOFOCUS button
x_win, y_win = cam_spat.display_below_profile()
combi.control(x = x_win, y = y_win)   # control of the lasers : below the profile, on the left
mirror.set_position('spatial', verbose = True)
shutter.open()
stage.stage_adjustment(obj_stage = obj_stage, cam = cam_spat, x = x_win + combi.control_window_size()[0], y = y_win + combi.control_window_size()[1] + 20,
                       align = 'right')   # below the control of the lasers, on the right
time.sleep(1)
play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, pattern_to_display = 'gray_127',
                 pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                 offset_vert = 0, offset_horz = 0)
cam_spat.display(display_max = True, display_profile = True)
DMD.Halt()
shutter.close()
combi_params = combi.get_params(verbose = True)
#%% Offset scan : autofocus, patterns and z-stack for each offset of the light sheet on the DMD
# the pattern is drawn along the diagonal of the DMD (rows 249 - 519, columns 376 - 646 of 768 x 1024 at offset 0) ;
# the offsets are in the frame of the pattern, in diagonal steps (1 micromirror in both directions of the DMD = 1 row of the pattern) :
# 'horz' moves the light sheet across itself (along Nz, ~8.9 µm per step in the sample, ~6.4 µm of objective),
# 'vert' along itself ; the pattern is cropped by the edge of the DMD beyond +-248 steps
offset_axis       = 'horz'                          # 'horz' (offset_horz : across the light sheet) or 'vert' (offset_vert : along it)
offsets           = list(range(-240, 241, 20))      # (diagonal steps of µmirror) offsets on the DMD, to convert in distance, each step of a µmirror = 19.3 µm
pattern_thickness = 16                              # rows of the light sheet on the DMD
Np                = 128
patterns          = None                            # None : 0, 1 and the pairs of the Walsh functions 1, 2, 4, 8, 16, 32, 63 (16 images)
                                                    # list(range(128)) : all the patterns (full matrix, 128 images per offset)
object_name       = 'fluo-cuve'
data_folder       = time.strftime('%Y-%m-%d') + '_calib_offset_light_sheet'
data_name         = ('obj_' + object_name + '_source_laser-' + str(exc_lambda) + 'nm_Walsh_sparse_' + str(pattern_thickness) + 'x' + str(Np) +
                     '_offset_' + offset_axis + '_' + str(min(offsets)) + '_' + str(max(offsets)) + '_ti_' + str(round(cam_spat_params.exposure_time_μs / 1000)) + 'ms')
all_path = func_path(data_folder, data_name, ask_overwrite = True)
combi_params = combi.get_params(verbose = True)    # read again : the lasers can be changed in the control window
if not all_path.aborted:
    results = scan_offsets(DMD, DMD_initial_memory, cam_spat, cam_spat_params, obj_stage, shutter, mirror, offsets, all_path,
                           axis              = offset_axis,
                           patterns          = patterns,
                           focus_pattern     = 127,     # finest Walsh function (negative) : autofocus and z-stack
                           scan_mode         = 'Walsh_sparse', Np = Np, pattern_thickness = pattern_thickness,
                           af_half_range     = 0.3,     # (mm) coarse scan of the autofocus, extended if the best focus is at its edge
                           af_step           = 0.05,    # (mm) its step (fine scan : step / 5)
                           zstack_half_range = 0.1,     # (mm) z-stack of the pattern 127 around the best focus, 0 : none
                           zstack_step       = 0.025,   # (mm)
                           n_discard         = 1,       # images discarded after each change of pattern or move
                           warmup_s          = 5,       # (s) after the opening of the shutter
                           combi_params      = combi_params,
                           object_name       = object_name,
                           description       = 'Sharpness of the light sheet vs offset of the pattern on the DMD (2D Walsh patterns) : fluorescent cuvette, laser ' +
                                               str(exc_lambda) + ' nm, Walsh_sparse ' + str(pattern_thickness) + 'x' + str(Np) + ', autofocus of the collection objective on the pattern 127.')
    plt.figure(); o_done = sorted(results)
    plt.plot(o_done, [results[o]['focus_mm'] for o in o_done], 'o-'); plt.xlabel('offset ' + offset_axis + ' (diagonal steps)'); plt.ylabel('best focus of the objective (mm)')
    plt.title('scan offsets : best focus')
#%% Analysis : modulation of the Walsh functions along the propagation, best focus and tilt, for each offset
def analyse_scan_offsets(folder, n_bands = 16, threshold = 0.5, px_um = 1.46, show = True):
    """Modulation M_k = sum |P - N| / sum (P + N) of the Walsh functions in bands of columns (propagation) for each offset.

    folder : acquisition folder (all_path.subfolder_path) ; n_bands : bands of columns ; threshold : fraction of the best M
    of the finest function below which the light sheet is too degraded ; px_um : pixel of the camera in the sample (µm).
    Returns a dict {offset: {'M': {k: M_k per band}, 'focus_mm', 'usable_um', 'zbest_band_mm'}} and the band centers (µm)."""
    meta = json.load(open(os.path.join(folder, 'metadata_scan_offsets.json'), encoding = 'utf8'))
    axis, offs = meta['axis'], sorted(int(o) for o in meta['offsets_done'])
    raw = os.path.join(folder, 'raw_data')
    arm = meta['arm']
    ks = sorted({p // 2 for p in meta['patterns'] + [meta['focus_pattern']] if p >= 2})
    def load(o, p):
        f = os.path.join(raw, f'{arm}_off{axis}_{o:+04d}_pat_{p}.npz')
        return np.load(f)['arr_0'].astype(np.float32) if os.path.exists(f) else None
    out = {}
    edges = None
    # lit pixels : envelope > 30 % of the envelope level of the offset closest to 0 (the same threshold for all the offsets :
    # an offset where the light sheet is not lit is not analysed, its modulation would be noise / noise)
    o_ref = min(offs, key = abs)
    env_ref = gaussian_filter(load(o_ref, 0) - load(o_ref, 1), 8)
    level = np.median(env_ref[env_ref > 0.3 * np.percentile(env_ref, 99.5)])
    for o in offs:
        dark = load(o, 1); env = gaussian_filter(load(o, 0) - dark, 8)
        lit = env > 0.3 * level
        if edges is None:
            edges = np.linspace(0, env.shape[1], n_bands + 1).astype(int)
        if lit.mean() < 0.05:
            out[o] = {'M': {}, 'focus_mm': meta['results'][str(o)]['focus_mm'], 'lit_fraction': float(lit.mean())}
            continue
        M = {}
        for k in ks:
            P, N = load(o, 2 * k), load(o, 2 * k + 1)
            if P is None or N is None:
                continue
            P = gaussian_filter(P - dark, 1); N = gaussian_filter(N - dark, 1)
            m = []
            for a, b in zip(edges[:-1], edges[1:]):
                sel = lit[:, a:b]
                den = (P[:, a:b] + N[:, a:b])[sel].sum()
                m.append(np.abs(P[:, a:b] - N[:, a:b])[sel].sum() / den if sel.sum() > 500 and den > 0 else np.nan)
            M[k] = np.array(m)
        r = {'M': M, 'focus_mm': meta['results'][str(o)]['focus_mm'], 'lit_fraction': float(lit.mean())}
        zf = os.path.join(raw, f'{arm}_off{axis}_{o:+04d}_zstack_pat_{meta["focus_pattern"]}.npz')
        if os.path.exists(zf):
            d = np.load(zf); st, z = d['stack'], d['z_mm']
            sh = np.array([[sharpness(s[:, a:b][lit[:, a:b].any(1)]) if lit[:, a:b].any() else np.nan
                            for a, b in zip(edges[:-1], edges[1:])] for s in st])   # (z, bands), lit rows only
            r['zbest_band_mm'] = z[np.argmax(sh, 0)]
        out[o] = r
    kf = max(ks)
    lit_offs = [o for o in offs if out[o]['M']]
    best = np.nanmax([np.nanmax(out[o]['M'][kf]) for o in lit_offs])
    centers_um = (edges[:-1] + edges[1:]) / 2 * px_um
    for o in offs:
        m = out[o]['M'].get(kf, np.full(n_bands, np.nan))
        out[o]['usable_um'] = float(np.sum(m >= threshold * best) * (edges[1] - edges[0]) * px_um)
        out[o]['M_finest_max'] = float(np.nanmax(m)) if np.isfinite(m).any() else np.nan
    print(f'finest Walsh function k = {kf} : best modulation {best:.3f} ; too degraded below {threshold:.0%} of it ({threshold * best:.3f})')
    for o in offs:
        if not out[o]['M']:
            print(f'offset {o:+5d} : light sheet not lit (lit fraction {out[o]["lit_fraction"]:.2f}), autofocus meaningless')
            continue
        print(f'offset {o:+5d} : focus {out[o]["focus_mm"]:.4f} mm, lit fraction {out[o]["lit_fraction"]:.2f}, M_{kf} max {out[o]["M_finest_max"]:.3f}, '
              f'length along the propagation with M_{kf} >= {threshold:.0%} of the best : {out[o]["usable_um"]:.0f} µm')
    offs = lit_offs
    if show:
        fig, ax = plt.subplots(2, 2, figsize = (13, 9))
        cmap = plt.get_cmap('coolwarm', len(offs))
        for i, o in enumerate(offs):
            ax[0, 0].plot(centers_um, out[o]['M'][kf], 'o-', color = cmap(i), label = f'{o:+d}')
            ax[0, 1].plot(ks, [np.nanmax(out[o]['M'][k]) for k in ks], 'o-', color = cmap(i))
        ax[0, 0].axhline(threshold * best, color = 'k', ls = '--', lw = 1)
        ax[0, 0].set_xlabel('position along the propagation (µm, columns of the camera)'); ax[0, 0].set_ylabel(f'modulation M_{kf}')
        ax[0, 0].set_title(f'finest Walsh function (k = {kf}) along the propagation'); ax[0, 0].legend(title = 'offset', fontsize = 7, ncol = 2)
        ax[0, 1].set_xscale('log', base = 2); ax[0, 1].set_xlabel('Walsh function k'); ax[0, 1].set_ylabel('best modulation over the bands')
        ax[0, 1].set_title('modulation vs Walsh function (MTF)')
        ax[1, 0].plot(offs, [out[o]['M_finest_max'] for o in offs], 'o-', label = f'max of M_{kf}')
        ax[1, 0].axhline(threshold * best, color = 'k', ls = '--', lw = 1, label = f'{threshold:.0%} of the best')
        a2 = ax[1, 0].twinx(); a2.plot(offs, [out[o]['usable_um'] for o in offs], 's--', color = 'C1'); a2.set_ylabel('usable length (µm)', color = 'C1')
        ax[1, 0].set_xlabel(f'offset {axis} (diagonal steps)'); ax[1, 0].set_ylabel(f'modulation M_{kf}'); ax[1, 0].legend(fontsize = 8)
        ax[1, 0].set_title('sharpness of the light sheet vs offset')
        ax[1, 1].plot(offs, [out[o]['focus_mm'] for o in offs], 'o-', label = 'autofocus (whole image)')
        for i, o in enumerate(offs):
            if 'zbest_band_mm' in out[o]:
                zb = out[o]['zbest_band_mm']
                ax[1, 1].plot([o] * len(zb), zb, '.', color = 'C1', ms = 4, label = 'best focus of each band (z-stack)' if i == 0 else None)
        ax[1, 1].set_xlabel(f'offset {axis} (diagonal steps)'); ax[1, 1].set_ylabel('focus of the collection objective (mm)'); ax[1, 1].legend(fontsize = 8)
        ax[1, 1].set_title('position of the light sheet (focus) vs offset')
        fig.tight_layout()
        fig.savefig(os.path.join(folder, 'overview', 'scan_offsets_analysis.png'), dpi = 110)
    return out, centers_um

if not all_path.aborted:
    analysis, centers_um = analyse_scan_offsets(all_path.subfolder_path)
#%% Disconnect
disconnect_DMD(DMD)
cam_spat.disconnect()
stage.disconnect(go_home = True)
shutter.disconnect()
mirror.disconnect()
obj_stage.disconnect(go_home = True)
combi.disconnect()
