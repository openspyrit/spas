#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 2026
@author: mahieu

Calibration of the position of the collection objective vs the position Nz of the PI stage (axis 2).

When the sample moves along Nz (thickness of the cuvette, across the light sheet), the length of medium between the
light sheet and the wall of the cuvette changes : the image of the light sheet moves and the collection objective
must be moved to keep the focus (~ (1 - 1/n) x the displacement for an air objective, n : index of the medium).

Measure : the PI stage scans the whole fluorescent cuvette along Nz, autofocus of the collection objective on the
finest Walsh pattern (127) at each position (scan_focus_Nz). The positions where the light sheet is outside the
cuvette (signal < min_signal of the one of the start) are skipped.

Result : relative displacement of the objective vs Nz (polynomial fit, degree 1 by default) saved in
spas/scripts/collect_obj_vs_Nz_calib.json (and a copy in the acquisition folder).

Use in the acquisitions (main_SPIM1D.py) : after the focus at the current Nz,
    obj_follow = ObjFollowNz(obj_stage, Nz_ref = stage.read_position()[1])
and acquire(..., obj_follow = obj_follow) : before each acquisition, the objective is moved by
d_obj(Nz) - d_obj(Nz_ref) from its reference position.
"""


# packages
import os
os.chdir('C:\\openspyrit\\spas\\scripts')
import json, shutil
import numpy as np
import time
from matplotlib import pyplot as plt

from spas.DMD_module import init_DMD, disconnect_DMD, play_one_pattern
from spas.cam_Andor_module import AndorCam
from spas.PI_module import PIStage
from spas.shutter_TSC001_module import ThorlabsShutter
from spas.flipping_mirror_MFF101_module import MFF
from spas.stage_collect_obj_module import CollectObjStage, ObjFollowNz, save_Nz_calib, sharpness, NZ_CALIB_FILE
from spas.combiner_module import Combiner
from spas.acquisition_SPIM1D import func_path, scan_focus_Nz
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

# sample : 'beads' (fluorescent beads 0.3 µm in agarose : same medium as the Drosophila legs, point objects for the autofocus)
# or 'fluo-cuve' (uniform fluorescent cuvette, water : scan of 2026-12-10)
sample = 'beads'
settings = {'beads':     {'exc_lambda': 515, 'power_mW': 40, 'expos_time': 0.05, 'focus_pattern': 0,   'min_signal': 0.1},
            'fluo-cuve': {'exc_lambda': 473, 'power_mW': 20, 'expos_time': 0.2,  'focus_pattern': 127, 'min_signal': 0.3}}[sample]
# beads : 515 nm 40 mW, 0.05 s (12 / 19 beads saturated at 0.1 s on 2026-12-08) ; pattern 0 (whole light sheet) : the beads are lit everywhere
# fluo-cuve : 473 nm (515 nm is absorbed by its fluorophore) ; pattern 127 (finest Walsh function) : fringes for the autofocus
exc_lambda = settings['exc_lambda']   # (nm)
combi.set_power(exc_lambda, settings['power_mW'], unit = 'mW')   # laser (nm), power
combi.laser_on(exc_lambda)
#%% setup Spatial Camera
cam_spat_params = cam_spat.setup(expos_time  = settings['expos_time'],   # (s) no saturation on pattern 0 (all the light sheet ON)
                                 gain        = 1,        # 1 or 2
                                 width       = 2048,     # max = 2048
                                 height      = 2048,     # max = 2048
                                 offsetX     = 1,        # min = 1
                                 offsetY     = 1,        # min = 1
                                 binningX    = 1,        # int < 2048
                                 binningY    = 1,        # int < 2048
                                 encodPix    = 12,       # 12 or 16 bit
                                 snapshot    = True)     # True : one image per pattern
#%% display spatial camera in continous mode : light sheet inside the cuvette (PI stage axis 2), focus by hand or with the AUTOFOCUS button
# this position is the reference (signal, first prediction of the focus) : the light sheet must be inside the cuvette and the image focused.
# Read here the positions Nz of the two inner edges of the cuvette (Nz_min, Nz_max of the next cell) : the signal disappears beyond them
x_win, y_win = cam_spat.display_below_profile()
combi.control(x = x_win, y = y_win)   # control of the lasers : below the profile, on the left
mirror.set_position('spatial', verbose = True)
shutter.open()
stage.stage_adjustment(obj_stage = obj_stage, cam = cam_spat, x = x_win + combi.control_window_size()[0], y = y_win + combi.control_window_size()[1] + 20,
                       align = 'right')   # below the control of the lasers, on the right
time.sleep(1)
play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, pattern_to_display = 'gray_' + str(settings['focus_pattern']),
                 pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                 offset_vert = 0, offset_horz = 0)
cam_spat.display(display_max = True, display_profile = True)
DMD.Halt()
shutter.close()
combi_params = combi.get_params(verbose = True)
#%% Scan of the cuvette along Nz, from one edge to the other in one direction : autofocus of the collection objective at each position
# linear scan : the stage goes to Nz_min and the positions are done in increasing order up to Nz_max (no return in the middle :
# the center_out scan of 2026-12-10 had a jump of 156 µm between its two parts)
Nz_start          = float(stage.read_position(verbose = True)[list(stage.axes).index('2')])   # reference (inside the cuvette, focused)
Nz_min            = 3.5      # (mm) slightly beyond the inner edges of the cuvette (fluorescent cuvette of 2026-12-10 : edge between 3.5 and 4.0,
Nz_max            = 15.0     # (mm) other edge beyond 14.5) : the positions outside are skipped, the scan ends after max_outside of them
Nz_step           = 0.25     # (mm)
Nz                = np.round(np.arange(Nz_min, Nz_max + Nz_step / 2, Nz_step), 3)
pattern_thickness = 16       # rows of the light sheet on the DMD
Np                = 128
object_name       = 'billes-agarose' if sample == 'beads' else 'fluo-cuve'
data_folder       = time.strftime('%Y-%m-%d') + '_calib_collect_obj'
data_name         = ('obj_' + object_name + '_source_laser-' + str(exc_lambda) + 'nm_Walsh_sparse_' + str(pattern_thickness) + 'x' + str(Np) +
                     '_Nz_step_' + str(Nz_step) + 'mm_ti_' + str(round(cam_spat_params.exposure_time_μs / 1000)) + 'ms')
all_path = func_path(data_folder, data_name, ask_overwrite = True)
combi_params = combi.get_params(verbose = True)    # read again : the lasers can be changed in the control window
if not all_path.aborted:
    results = scan_focus_Nz(DMD, DMD_initial_memory, cam_spat, cam_spat_params, stage, obj_stage, shutter, mirror, Nz, all_path,
                            axis              = '2',
                            mode              = 'linear',   # Nz_min -> Nz_max in one direction ('center_out' : from the start, one side then the other)
                            backlash_mm       = 0.1,     # (mm) Nz_min reached from below
                            focus_pattern     = settings['focus_pattern'],   # pattern of the autofocus : 0 (beads), 127 (fluorescent cuvette)
                            scan_mode         = 'Walsh_sparse', Np = Np, pattern_thickness = pattern_thickness,
                            offset_vert       = 0, offset_horz = 0,
                            af_half_range     = 0.2,     # (mm) coarse scan of the autofocus around the predicted focus, extended if the best focus is at its edge
                            af_step           = 0.05,    # (mm) its step (fine scan : step / 5)
                            slope0            = -0.26,   # (mm / mm) expected slope, prediction of the first position (-0.2745 fluorescent cuvette 2026-12-10, -0.250 expected for water / agar)
                            min_signal        = settings['min_signal'],   # signal (pattern 0 - pattern 1) < min_signal x the one of the start : outside the cuvette
                            max_outside       = 2,       # positions outside the cuvette in a row (after the first one inside) : end of the scan
                            n_discard         = 1,       # images discarded after each change of pattern
                            warmup_s          = 5,       # (s) after the opening of the shutter
                            settle_s          = 0.5,     # (s) after each move of the PI stage
                            go_back           = True,    # PI stage and objective back to the start
                            combi_params      = combi_params,
                            object_name       = object_name,
                            description       = 'Calibration of the focus of the collection objective vs Nz of the PI stage : ' +
                                                ('fluorescent beads 0.3 µm in agarose' if sample == 'beads' else 'fluorescent cuvette (water)') +
                                                ' scanned along Nz from one edge to the other (linear), laser ' + str(exc_lambda) + ' nm, Walsh_sparse ' +
                                                str(pattern_thickness) + 'x' + str(Np) + ', autofocus on the pattern ' + str(settings['focus_pattern']) + '.')
#%% Analysis : fit of the focus vs Nz and calibration file spas/scripts/collect_obj_vs_Nz_calib.json
def analyse_scan_focus_Nz(folder, deg = 1, n_sigma = 4, save = True, show = True):
    """Fit of the best focus of the objective vs Nz (scan_focus_Nz), the outliers (failed autofocus : residual > n_sigma
    robust standard deviations) are removed. save : calibration written in NZ_CALIB_FILE and copied in folder, the previous
    calibration is kept in folder (previous_collect_obj_vs_Nz_calib.json).
    Returns the calibration (dict, see save_Nz_calib) and the mask of the points kept."""
    meta = json.load(open(os.path.join(folder, 'metadata_scan_focus_Nz.json'), encoding = 'utf8'))
    pts = [(float(z), r['focus_mm'], r['sharpness'], r['signal']) for z, r in meta['results'].items() if r['inside'] and r['focus_mm'] is not None]
    pts.sort()
    z, f = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    out = [(float(k), r['signal']) for k, r in meta['results'].items() if not r['inside']]
    keep = np.ones(len(z), bool)
    for _ in range(3):   # robust fit : outliers removed, fit again
        coefs = np.polyfit(z[keep], f[keep], deg)
        res = f - np.polyval(coefs, z)
        sigma = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new_keep = np.abs(res - np.median(res[keep])) <= max(n_sigma * sigma, 0.005)   # 5 µm min : step of the fine autofocus 10 µm
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if (~keep).any():
        print('outliers removed (failed autofocus ?) : Nz = ' + str(z[~keep].tolist()) + ' mm, residuals ' + str(np.round(res[~keep] * 1000, 1).tolist()) + ' µm')
    print('cuvette (light sheet inside) : Nz ' + f'{z.min():.3f}' + ' - ' + f'{z.max():.3f}' + ' mm, ' + str(len(z)) + ' positions ; ' +
          str(len(out)) + ' positions outside')
    calib = None
    if save:
        if os.path.isfile(NZ_CALIB_FILE):   # calibration in service before this one
            shutil.copy(NZ_CALIB_FILE, os.path.join(folder, 'previous_' + os.path.basename(NZ_CALIB_FILE)))
        calib = save_Nz_calib(z[keep], f[keep], Nz_ref = meta['Nz_start_mm'], deg = deg,
                              extra = {'object': meta['object'], 'acquisition_folder': folder, 'arm': meta['arm'],
                                       'pattern': meta['pattern'], 'autofocus': meta['autofocus'],
                                       'outliers_Nz_mm': z[~keep].tolist()})
        shutil.copy(NZ_CALIB_FILE, os.path.join(folder, os.path.basename(NZ_CALIB_FILE)))
    slope = np.polyfit(z[keep], f[keep], deg)[-2]
    print(f'slope {slope:.4f} mm of objective per mm of Nz ; expected for water / agar (n = 1.334) : -0.250 ; fluorescent cuvette 2026-12-10 : -0.2745')
    if show:
        coefs = np.polyfit(z[keep], f[keep], deg)
        zz = np.linspace(z.min(), z.max(), 200)
        fig, ax = plt.subplots(1, 3, figsize = (16, 4.8))
        ax[0].plot(z[keep], f[keep], 'o', label = 'autofocus')
        if (~keep).any():
            ax[0].plot(z[~keep], f[~keep], 'x', color = 'r', ms = 9, label = 'outliers')
        ax[0].plot(zz, np.polyval(coefs, zz), 'k-', lw = 1, label = 'fit deg ' + str(deg) + ', slope ' + f'{np.polyval(np.polyder(coefs), meta["Nz_start_mm"]):.4f}')
        ax[0].axvline(meta['Nz_start_mm'], color = 'gray', ls = ':', label = 'start (reference)')
        ax[0].set_xlabel('Nz : PI stage axis 2 (mm)'); ax[0].set_ylabel('best focus of the collection objective (mm)')
        ax[0].set_title('focus of the collection objective vs Nz'); ax[0].legend(fontsize = 8)
        ax[1].plot(z[keep], (f - np.polyval(coefs, z))[keep] * 1000, 'o-')
        ax[1].axhline(0, color = 'k', lw = 1)
        ax[1].set_xlabel('Nz (mm)'); ax[1].set_ylabel('residual (µm)'); ax[1].set_title('residuals of the fit')
        all_z = sorted(float(k) for k in meta['results'])
        ax[2].plot(all_z, [meta['results'][k]['signal'] for k in sorted(meta['results'], key = float)], 'o-', label = 'signal (pattern 0 - 1)')
        a2 = ax[2].twinx()
        a2.plot(z, [p[2] for p in pts], 's--', color = 'C1'); a2.set_ylabel('sharpness at the best focus', color = 'C1')
        ax[2].set_xlabel('Nz (mm)'); ax[2].set_ylabel('mean signal (counts)'); ax[2].set_title('signal of the light sheet (cuvette) and sharpness')
        fig.tight_layout()
        os.makedirs(os.path.join(folder, 'overview'), exist_ok = True)
        fig.savefig(os.path.join(folder, 'overview', 'calib_collect_obj_vs_Nz.png'), dpi = 110)
    return calib, keep

if not all_path.aborted:
    calib, keep = analyse_scan_focus_Nz(all_path.subfolder_path, deg = 1)
#%% Check : the objective follows the PI stage (ObjFollowNz), autofocus at a few Nz to measure the error of the calibration
# start : PI stage and objective at the start of the scan (go_back = True), image focused
Nz_check = [Nz_start - 3, Nz_start + 3, Nz_start]   # (mm) inside the cuvette
obj_follow = ObjFollowNz(obj_stage, Nz_ref = float(stage.read_position()[list(stage.axes).index('2')]))
mirror.set_position('spatial', verbose = True)
play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, pattern_to_display = 'gray_' + str(settings['focus_pattern']),
                 pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                 offset_vert = 0, offset_horz = 0)
shutter.open()
time.sleep(5)
for z in Nz_check:
    stage.move_axis(axis = '2', array_to_move = [z], verbose = False)
    time.sleep(0.5)
    predicted = obj_follow.move(z)
    sharp_pred = sharpness(cam_spat.snap())
    focus = obj_stage.autofocus(cam_spat, half_range = 0.1, step = 0.025)
    print(f'Nz = {z:.3f} mm : objective {predicted:.4f} mm (calibration), autofocus {focus:.4f} mm, error {(predicted - focus) * 1000:+.1f} µm, '
          f'sharpness {sharp_pred:.4g} -> {sharpness(cam_spat.snap()):.4g}')
obj_follow.back()
shutter.close()
DMD.Halt()
#%% Disconnect
disconnect_DMD(DMD)
cam_spat.disconnect()
stage.disconnect(go_home = True)
shutter.disconnect()
mirror.disconnect()
obj_stage.disconnect(go_home = True)
combi.disconnect()
