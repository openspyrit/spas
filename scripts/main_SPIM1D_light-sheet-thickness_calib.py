#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 2026
@author: mahieu

Calibration of the thickness of the light sheet of the SPIM : fluorescent beads in agar scanned along Nz
(PI stage axis 2) through the light sheet, one image of the spatial camera per position (scan_Nz).
The integrated signal of an isolated bead vs Nz is the profile of the light sheet.

Measured on 2026-12-08 (16 rows, laser 594 nm) : ~148 µm FWHM, top-hat with edges of ~65 µm, i.e. the image of
the 16 rows of the DMD (16 x 19.3 µm x 0.46 = 142 µm). Analysis : result/light_sheet_thickness_2026-12-08/final.py.
"""


# packages
import os
os.chdir('C:\\openspyrit\\spas\\scripts')
import numpy as np
import time
from matplotlib import pyplot as plt

from spas.DMD_module import init_DMD, disconnect_DMD, play_one_pattern
from spas.cam_Andor_module import AndorCam
from spas.PI_module import PIStage
from spas.shutter_TSC001_module import ThorlabsShutter
from spas.flipping_mirror_MFF101_module import MFF
from spas.stage_collect_obj_module import CollectObjStage
from spas.combiner_module import Combiner
from spas.acquisition_SPIM1D import func_path, scan_Nz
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
obj_stage.init(model = 'Z825B', SN = '83850559', home = True)
combi = Combiner()
combi.init(model = 'combiner', SN = '2')
#%% PI stage, collection objective and laser
# stage.move_to_middle()
position = stage.read_position(verbose = True)
obj_stage.go_to_last_position(verbose = True)   # collection objective back to its position of the last session

exc_lambda = 594 # (nm)
combi.set_power(exc_lambda, 20, unit = 'mW')   # laser (nm), power
combi.laser_on(exc_lambda)
#%% offset of the patterns on the DMD (for play_one_pattern and scan_Nz)
offset_vert = 0   # (diagonal steps) shift of the light sheet along itself (along its Np elements), > 0 : up
offset_horz = 0   # (diagonal steps) shift of the light sheet across itself (along Nz, ~8.9 µm per step in the sample), > 0 : to the right
#%% setup Spatial Camera
cam_spat_params = cam_spat.setup(expos_time  = 0.1,      # (s) 0.1 s : beads not saturated on 2026-12-08
                                 gain        = 1,        # 1 or 2
                                 width       = 2048,     # max = 2048
                                 height      = 2048,     # max = 2048
                                 offsetX     = 1,        # min = 1
                                 offsetY     = 1,        # min = 1
                                 binningX    = 1,        # int < 2048
                                 binningY    = 1,        # int < 2048
                                 encodPix    = 12,       # 12 or 16 bit
                                 snapshot    = True)     # True : one image per position (scan_Nz)
#%% get a snapshot of the spatial camera
mirror.set_position('spatial', verbose = True)
shutter.open()
play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, zoom = 1, pattern_to_display = 'gray_0',   # gray_0 : the whole light sheet
                 pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                 offset_vert = offset_vert, offset_horz = offset_horz)
data = cam_spat.snapshot(tilt_image = True)
DMD.Halt()
shutter.close()
#%% display spatial camera in continous mode : focus on the plane of the light sheet, choose a region of isolated beads
x_win, y_win = cam_spat.display_below_profile()
combi.control(x = x_win, y = y_win)   # control of the lasers : below the profile, on the left
mirror.set_position('spatial', verbose = True)
shutter.open()
stage.stage_adjustment(obj_stage = obj_stage, cam = cam_spat, x = x_win + combi.control_window_size()[0], y = y_win + combi.control_window_size()[1] + 20,
                       align = 'right')   # below the control of the lasers, on the right
time.sleep(1)
play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, pattern_to_display = 'gray_0',
                 pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                 offset_vert = offset_vert, offset_horz = offset_horz)
cam_spat.display(display_max = True, display_profile = True)
DMD.Halt()
shutter.close()
combi_params = combi.get_params(verbose = True)
position = stage.read_position(verbose = True)
#%% Nz scan : one scan per thickness of the light sheet, same center, range and step (the same beads are measured)
# light sheet of 16 rows : ~148 µm FWHM, a bead is lit over ~270 µm of Nz => scan +-300 µm, step 5 µm (121 positions, ~2-3 min)
# light sheet of 8 rows : ~85 µm FWHM expected (image of the DMD 71 µm + edges ~65 µm)
list_thickness  = [16, 8]                           # (rows of micromirrors) thickness of the light sheet on the DMD, scanned one after the other
Nz_center       = position[1]                       # (mm) center of the scans : position of the axis 2 now
Nz_half_range   = 0.300                             # (mm) scan from Nz_center - Nz_half_range to Nz_center + Nz_half_range
Nz_step         = 0.005                             # (mm) step
Nz_scan         = np.round(np.arange(Nz_center - Nz_half_range, Nz_center + Nz_half_range + Nz_step / 2, Nz_step), 4)
object_name     = 'fluo_µsphere-gel'
data_folder     = time.strftime('%Y-%m-%d') + '_calib_thickness_light_sheet'

combi_params = combi.get_params(verbose = True)    # read again : the lasers can be changed in the control window
stack_Nz = {}
for thickness in list_thickness:
    data_name = ('obj_' + object_name + '_source_laser-' + str(exc_lambda) + 'nm_Walsh_sparse_' + str(thickness) +
                 'x128_scan_Nz_' + str(round(Nz_step * 1000, 1)) + 'um_ti_' + str(round(cam_spat_params.exposure_time_μs / 1000)) + 'ms')
    all_path = func_path(data_folder, data_name, ask_overwrite = True)
    if all_path.aborted:
        print('scan of ' + str(thickness) + ' rows skipped')
        continue
    stack_Nz[thickness] = scan_Nz(DMD, DMD_initial_memory, cam_spat, cam_spat_params, stage, shutter, mirror, Nz_scan, all_path,
                                  pattern_to_display = 'gray_0',   # first Walsh function : the whole light sheet
                                  scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = thickness,
                                  offset_vert = offset_vert, offset_horz = offset_horz,
                                  axis              = '2',     # axis of the Nz of acquire
                                  n_frames          = 1,       # images averaged at each position
                                  n_discard         = 2,       # images discarded after each move
                                  warmup_s          = 5,       # (s) after the opening of the shutter (first image overexposed on 2026-12-07 and 08)
                                  settle_s          = 0.5,     # (s) after each move
                                  go_back           = True,    # the stage comes back to Nz_center
                                  combi_params      = combi_params,
                                  object_name       = object_name,
                                  description       = 'Thickness of the light sheet : fluorescent beads in agar scanned along Nz (PI stage axis 2), laser ' +
                                                      str(exc_lambda) + ' nm, pattern gray_0 (Walsh_sparse ' + str(thickness) + 'x128).')
# quick check : the median of each image must be flat (dips = excitation drop, e.g. -12 to -24 % on 2026-12-08 : scan again or n_frames = 2)
plt.figure()
for thickness, st in stack_Nz.items():
    plt.plot(Nz_scan[:len(st)], np.median(st.reshape(len(st), -1), 1), 'o-', label = str(thickness) + ' rows')
plt.xlabel('Nz (mm)'); plt.ylabel('median of the image'); plt.title('scan Nz : stability of the excitation'); plt.legend()
#%% Disconnect
disconnect_DMD(DMD)
cam_spat.disconnect()
stage.disconnect(go_home = True)
shutter.disconnect()
mirror.disconnect()
obj_stage.disconnect(go_home = True)
combi.disconnect()
