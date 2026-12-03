#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  4 09:08:24 2025
@author: mahieu

The main software to acquire in 1D an hyperspectral cube with the SPIM
"""


# packages
import os
os.chdir('C:\\openspyrit\\spas\\scripts')
import numpy as np
import time
import math
from matplotlib import pyplot as plt

from spas.spectro_Shamrock_module import Shamrock
from spas.DMD_module import init_DMD, disconnect_DMD, change_patterns, setup_DMD, play_one_pattern
from spas.cam_Andor_module import AndorCam
from spas.PI_module import PIStage, stage_parameters
from spas.shutter_TSC001_module import ThorlabsShutter
from spas.flipping_mirror_MFF101_module import MFF
from spas.stage_collect_obj_module import CollectObjStage
from spas.combiner_module import Combiner
from spas.acquisition_SPIM1D import AcquisitionParameters, func_path, acquire, define_wavelengths_matrix, plot_spectrum
from spas.reconstruction_SPIM1D import live_hadamard_reco, spatial_reco
from spas.visualization_SPIM1D import plot_acqui
from spas.transfer_data_to_girder import transfer_data_SPIM1D
#%% Initialize hardware
spectrograph = Shamrock()
spectrograph.init(model = 'andor_shamrock', SN = 'SR-2070')   
DMD, DMD_initial_memory = init_DMD(dmd_lib_version = '4.3')
cam_spat = AndorCam()
cam_spat.init(model = 'ZYLA-4.2P-USB3-S', SN = 'VSC-10323', arm = 'spatial')
cam_spec = AndorCam()
cam_spec.init(model = 'ZYLA-4.2P-USB3', SN = 'VSC-23585', arm = 'spectral')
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
#%% Move the PI stage to the middle and active one laser
stage.move_to_middle()
position = stage.read_position(verbose = True)
# stage.go_to_zero()

obj_stage.go_to_last_position(verbose = True)   # collection objective back to its position of the last session

exc_lambda = 473 # (nm)
combi.set_power(exc_lambda, 20, unit = 'mW')   # laser (nm), power
combi.laser_on(exc_lambda)
#%% offset of the patterns on the DMD (for play_one_pattern)
offset_vert = 0   # (micromirrors) vertical shift from the center of the DMD, > 0 : the pattern moves up
offset_horz = 0   # (micromirrors) horizontal shift from the center of the DMD, > 0 : the pattern moves to the right
#%% setup Spatial Camera
cam_spat_params = cam_spat.setup(expos_time  = 0.5,  # (s)
                                 gain        = 1,        # 1 or 2                              
                                 width       = 2048,     # max = 2048
                                 height      = 2048,     # max = 2048
                                 offsetX     = 1,        # min = 1
                                 offsetY     = 1,        # min = 1
                                 binningX    = 1,        # int < 2048
                                 binningY    = 1,        # int < 2048
                                 encodPix    = 12,       # 12 or 16 bit
                                 snapshot    = True)    # if false => acquire video, if True => acquire an image 
#%% get a snapshot of the spatial camera
mirror.set_position('spatial', verbose = True)
shutter.open()
DMD_params = play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, zoom = 1, pattern_to_display = 'gray_0', # white, black or gray_ + pattern number
                              pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                              offset_vert = offset_vert, offset_horz = offset_horz) 
data = cam_spat.snapshot(tilt_image = True) # data_format accepted: 8 or 16 bits
DMD.Halt()
shutter.close()
#%% display spatial camera in continous mode
x_win, y_win = cam_spat.display_below_profile()
combi.control(x = x_win, y = y_win)   
mirror.set_position('spatial', verbose = True)
shutter.open()
stage.stage_adjustment(obj_stage = obj_stage, cam = cam_spat, x = x_win + combi.control_window_size()[0], y = y_win + combi.control_window_size()[1] + 20, align = 'right')  
time.sleep(1)
play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spat_params, pattern_to_display = 'gray_0',                  
                 pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                 offset_vert = offset_vert, offset_horz = offset_horz) 
cam_spat.display(display_max = True, display_profile = True)
DMD.Halt()
shutter.close()
combi_params = combi.get_params(verbose = True)
position = stage.read_position(verbose = True)
#%% setup the Spectrograph
spectrograph_params = spectrograph.setup(grating_nbr =   1,  print_select   = True,   # Arg: 1 => 300 l/mm. 2: Doesn't exist
                                         position    = 525,  print_position = True,   # the central wavelength of the grating (nm)
                                         slit_width  = 350,                          # (µm) width of the manual input slit as set on the spectrograph : wavelength calibration of this width
                                         input_port  = None,                         # 'direct' or 'side', None : not changed
                                         output_port = None, print_ports  = True)    # 'direct' or 'side', None : not changed
#%% setup Spectral Camera
cam_spec_params = cam_spec.setup(expos_time  = 4,        # (s)
                                 gain        = 1,        # 1 or 2                              
                                 width       = 2048,     # max = 2048
                                 height      = 2048,     # max = 2048
                                 offsetX     = 1,        # 1
                                 offsetY     = 1,        # 1
                                 binningX    = 8,        # int < 2048        
                                 binningY    = 8,        # int < 2048
                                 encodPix    = 12,       # 12 or 16 bit
                                 snapshot    = False)    # if false => acquire video, if True => acquire an image   
#%% get a snapshot of the spectral camera
mirror.set_position('spectral', verbose = True)
shutter.open()
DMD_params = play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spec_params, zoom = 1, pattern_to_display = 'gray_0', 
                              pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                              offset_vert = offset_vert, offset_horz = offset_horz) 
data = cam_spec.snapshot(tilt_image = False) # data_format accepted: 8 or 16 bits
DMD.Halt()
plot_spectrum(data, cam_spec_params, spectrograph_params)
shutter.close()
#%% display spectral camera in continous mode
x_offset = 0      # (pixels) horizontal position of the camera window (0 = left edge of the screen, < 0 : off the screen on the left)
x_win, y_win = cam_spec.display_below_integral(x_offset = x_offset)
combi.control(x = x_win, y = y_win)   # control of the lasers : below the integral curve, on the left
mirror.set_position('spectral', verbose = True)
shutter.open()
stage.stage_adjustment(obj_stage = obj_stage, cam = cam_spec, x = cam_spec.display_width(curve = True, x_offset = x_offset) + 20, y = 0)   # window on the right of the integral curve
time.sleep(1)
DMD_params = play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_spec_params, pattern_to_display = 'gray_0', 
                              pattern_dim = '1D', scan_mode = 'Walsh_sparse', Np = 128, pattern_thickness = 16,
                              offset_vert = offset_vert, offset_horz = offset_horz) 
cam_spec.display(display_max = False, display_integral = True, x_offset = x_offset)
DMD.Halt()
shutter.close()
combi_params = combi.get_params(verbose = True)
position = stage.read_position(verbose = True)
#%% setup acquisition
setup_version            = 'setup_v1.0'
collection_access        = 'public' #'private'#
Np                       = 128      # Number of pixels in one dimension of the image (image: Np*Np)
Nz                       = np.array([position[1]])#np.linspace(7.3,7.6,4)# to move the stage to acquire the third spatial dimension
pattern_thickness        = 16
ti                       = cam_spec_params.exposure_time_μs / 1000 # Integration time of the spectral camera
NAverages                = 1        # Number of avegare (the acquisition is accumulated before moving the grating)
NRepetitions             = len(Nz)        # Number of repetitions (grating change after that, the acquisition is repeated)
Lc                       = [(spectrograph_params.position, spectrograph_params.grating.current_grating_nbr)]#[(511, 1), (615, 1)]#, (630, 1), (600, 1), (630, 1), (660, 1), (690, 1), (720, 1)]#, (922, 1), (927, 1)] # [(0, 1), (780, 1), (785, 1), (795, 1), (805, 1), (810, 1)] #[(0, 1), (676, 1), (686, 1), (696, 1), (706, 1), (716, 1)] #[(0, 1), (557, 1), (567, 1), (577, 1), (587, 1), (597, 1)] #[(0, 1), (526, 1), (536, 1), (546, 1), (556, 1), (566, 1)] #[(0, 1), (416, 1), (426, 1), (436, 1), (446, 1), (456, 1)] ##, (832, 2), (852, 2), (872, 2), (892, 2), (912, 2), (932, 2), (952, 2), (972, 2), (992, 2)]## # a vector containig the central wavelength following by the grating number
# array_to_move            = np.linspace(1, 10, 10, endpoint=True)
zoom                     = 1        # Numerical zoom applied in the DMD
xw_offset                = 128      # Default = 128
yh_offset                = 0        # Default = 0
pattern_compression      = 1
pattern_dim              = '1D'
scan_mode                = 'Walsh_sparse'  #'Walsh_inv' #'Raster_inv' #'Raster' #
source                   = 'lasers-473-561nm'#white_LED'#'No source'#'White_Zeiss_lamp'#'Thorlabs_White_halogen_lamp'#'HG-1_Oceanoptics'#No-light'#'Bioblock'#'Laser_405nm_1.2W_A_0.14'#'''#' + white LED might'#
object_name              = 'cuve_n2-leg_n2'#'fluo_µsphere-gel-bin10' #'cuve-fluo'#
data_folder_name         = '2026-12-03_Drosophila'#'2026-12-01_cuve-fluo'#'Patient-69_exvivo_LGG_BU'
data_name                = 'obj_' + object_name + '_source_' + source + '_Lc_' + str(Lc[0][0]) + 'nm_Gr_' + str(Lc[0][1]) + '_' + scan_mode + '_im_'+str(pattern_thickness)+'x'+str(Np)+'_ti_'+str(round(ti))+'ms_zoom_x'+str(zoom)

all_path = func_path(data_folder_name, data_name, ask_overwrite = False)
if 'mask_index' not in locals(): mask_index = [];  x_mask_coord = []; y_mask_coord = [] # execute "mask_index = []" to not apply the mask

if all_path.aborted == False:
    output_directory     = all_path.subfolder_path
    pattern_order_source = '../stats/' + pattern_dim + '/pattern_order_' + scan_mode + '_' + str(pattern_thickness) + 'x' + str(Np) + '.npz'
    pattern_source       = '../Patterns/' + pattern_dim + '/' + scan_mode + '_' + str(pattern_thickness) + 'x' + str(Np)
    pattern_prefix       = scan_mode + '_' + str(pattern_thickness) + 'x' + str(Np)
    experiment_name      = data_name
    light_source         = source,
    object               = object_name
    filter               = 'Notch filter at 473+/-12.5, 561+/-18 nm' #+ OD=0.3',''No filter',#'linear colored filter',#'Orange filter (600nm)',#'Dichroic_420nm',#'HighPass_500nm + LowPass_750nm + Dichroic_560nm',#'BandPass filter 560nm Dl=10nm',#'None', # + , #'Nothing',#'Diffuser + HighPass_500nm + LowPass_750nm',##'Microsope objective x40',#'' linear colored filter + OD#0',#'Nothing',#
    # description          = 'cuve of fluo to see if correction field intensity is ok'
    description          = 'Sample: 5–6 Drosophila melanogaster legs with GFP and RFP fluoresence in muscles. Wavelength vector calibrated with the HG-1 lamp (spectral_calib_SPIM1D). Optical setup: DMD -- 90mm --> Lens(f=100) -- 110mm --> objx4 -- 18mm --> sample. [axis1=> +0.2mm, axis3=> +0.1mm]' 
    
    acquisition_params = AcquisitionParameters(pattern_compression = pattern_compression, pattern_dimension_x = pattern_thickness, pattern_dimension_y = Np, 
                                               zoom = zoom, xw_offset = xw_offset, yh_offset = yh_offset, mask_index = mask_index, 
                                               x_mask_coord = x_mask_coord, y_mask_coord = y_mask_coord, output_directory = output_directory, 
                                               pattern_order_source = pattern_order_source, pattern_source = pattern_source, pattern_prefix = pattern_prefix, 
                                               experiment_name = experiment_name, light_source = light_source, object = object, filter = filter, 
                                               NAverages = NAverages, NRepetitions = NRepetitions, Lc = Lc, Nz = Nz, description = description)
    
    acquisition_params.wavelengths = define_wavelengths_matrix(cam_spec_params, Lc, display_figure = False, verbose = True)   # (len(Lc), width) : one wavelength vector per Lc
    
    stage_params = stage_parameters(array_to_move = Nz)
                        
    try: 
        change_patterns(DMD = DMD, acquisition_params = acquisition_params, zoom = zoom, xw_offset = xw_offset, yh_offset = yh_offset, 
                        force_change = True) 
    except: 
        print('pass by exception')
        pass
                  
    DMD_params = setup_DMD(DMD = DMD, DMD_initial_memory = DMD_initial_memory, acquisition_params = acquisition_params, 
                           integration_time = ti, add_illumination_time = 30000) # (µs) doit être > ReadoutTime de la caméra, quel que soit le binning : 24.6 ms à 100 MHz sur 2048 lignes (9.8 ms à 270 MHz, proportionnel au nombre de lignes lues). 30000 = 5 ms de marge. 1000000 pour la mesure de la calibration du feuillet
    

    if DMD_params.patterns != None:
        acq_time = Np*NRepetitions*NAverages*len(Lc)*(ti + DMD_params.add_illumination_time_us / 1000)
        print('Total expected acq time  : ' + str(int(acq_time/1000 // 60)) + ' min ' + 
              str(math.floor(acq_time/1000 % 60)) + ' s ' + str(round((acq_time / 1000 % 1) * 1000)) + ' ms')
else:
    print('setup aborted')
#%% Acquire
# time.sleep(20)
combi_params = combi.get_params(verbose = True)   # read again : the lasers can be changed in the control window
raw_data =  acquire(DMD                 = DMD,
                    DMD_params          = DMD_params,
                    cam_spat            = cam_spat,
                    cam_spat_params     = cam_spat_params,
                    cam_spec            = cam_spec,
                    cam_spec_params     = cam_spec_params,
                    spectrograph        = spectrograph,
                    spectrograph_params = spectrograph_params,
                    stage               = stage,
                    shutter             = shutter,
                    mirror              = mirror,
                    acquisition_params  = acquisition_params,
                    all_path            = all_path,
                    verbose             = False,
                    acquisition_arm     = 'spectral',
                    combi_params        = combi_params)
#%% Specral reconstruction
from scipy import signal
new_raw = np.zeros(raw_data.shape)
for i in range(raw_data.shape[2]):
    new_raw[:,:,i,0,0,0] = signal.medfilt2d(raw_data[:,:,i,0,0,0], kernel_size=3)
    
had_reco_all = live_hadamard_reco(new_raw, acquisition_params)
#%% Spatial reconstruction
spatial_acqui = spatial_reco(acquisition_params, all_path)
#%% Plot Spatial and had reconstruction
plot_acqui(had_reco_all, spatial_acqui, acquisition_params, all_path)#, med_filt = True)
#%% Reconstruction with the experimental matrix H_exp (main_SPIM1D_light-sheet_calib.py) of the laser(s) used
# H_exp[i, x] = I(x) * h_i(x) : pattern i of the DMD times the illumination profile I(x) of the light sheet (gaussian),
# measured with the uniform fluorescent cuvette. The pseudo-inverse of H_exp gives the object f(x) with the
# illumination corrected ; the pseudo-inverse of H_exp / I gives I(x) * f(x) (not corrected), for comparison.
# Row 0 of H_exp (Walsh pattern 0 = all the mirrors ON) is I(x).
# The Walsh_sparse patterns of Np are the first Np patterns of a larger Np (16x128 = the first 128 of 16x512) : the H_exp
# of the smallest Np >= Np of the acquisition is used, cut to its first Np / 2 rows (pairs positive / negative). Thickness different from the
# one of H_exp : warning only, the profile along x does not depend on it.
H_exp_key      = None    # None : the lasers ON during the acquisition (combi_params), or a key of the file : '473nm', ...
iLc_reco       = 0       # index of the central wavelength Lc to reconstruct
lambda_central = None    # (nm) center of the spectral band summed for the reconstruction, None : Lc[iLc_reco]
c_step         = 10      # half width of the spectral band (spectral channels)
crop_level     = 0.3     # columns of H_exp kept where I(x) > crop_level * max(I) : outside the patterns (stray light) only adds noise
bin_x          = None    # binning of the columns of H_exp, None : the smallest one giving fewer pixels than patterns (well-posed pseudo-inverse)
Nx_full        = True    # True : x on M pixels like had_reco_all, the window of M * bin_x columns is centered on the light sheet and
                         # also takes columns with I(x) < crop_level * max(I) (noisier at the edges) ; False : lit columns only (Nx <= M)
rcond          = 1e-3    # pseudo-inverse : singular values < rcond * the largest one are ignored (regularization). If noisy, increase the value to 1e-2
med_filt       = True    # median filter 3x3 on each image of the spectral camera before the reconstruction
save_fig       = True

import re
from scipy import signal
from scipy.ndimage import uniform_filter1d

# --- H_exp file : same scan mode, Np >= Np of the acquisition, same thickness if measured (otherwise 16, warning)
H_exp_folder = 'C:/openspyrit/spas/scripts/H_exp'
scan_mode_acq, thick_acq, Np_acq = re.match(r'^(.*)_(\d+)x(\d+)$', acquisition_params.pattern_prefix).groups()
thick_acq, Np_acq = int(thick_acq), int(Np_acq)
candidates = []   # (thickness, Np, file)
for name in os.listdir(H_exp_folder):
    found = re.match(r'^H_exp_(.*)_(\d+)x(\d+)\.npz$', name)
    if found and found.group(1) == scan_mode_acq and int(found.group(3)) >= Np_acq:
        candidates.append((int(found.group(2)), int(found.group(3)), name))
if not candidates:
    raise FileNotFoundError('no H_exp ' + scan_mode_acq + ' with Np >= ' + str(Np_acq) + ' in ' + H_exp_folder +
                            ' (available : ' + ', '.join(os.listdir(H_exp_folder)) + ') : run main_SPIM1D_light-sheet_calib.py')
same_thick = [c for c in candidates if c[0] == thick_acq]
if same_thick:
    thick_H, Np_H, name = min(same_thick, key = lambda c: c[1])
else:
    thick_H, Np_H, name = min(candidates, key = lambda c: (c[0] != 16, abs(c[0] - thick_acq), c[1]))
    print('Warning, no H_exp measured with a thickness of ' + str(thick_acq) + ' : H_exp of thickness ' + str(thick_H) + ' used')
H_exp_file = H_exp_folder + '/' + name
H_exp_all = dict(np.load(H_exp_file))

# --- H_exp of the laser(s)
if H_exp_key is None:
    lasers_on = sorted(int(laser['wavelength_nm']) for laser in combi_params.lasers if laser['state'] == 'ON')
    if not lasers_on:
        raise ValueError('no laser ON in combi_params : set H_exp_key (keys : ' + ', '.join(sorted(H_exp_all)) + ')')
    H_exp_key = '-'.join(str(w) for w in lasers_on) + 'nm'
if H_exp_key in H_exp_all:
    H_exp = H_exp_all[H_exp_key].astype(float)
else:   # several lasers ON together and not measured together : mean of the H_exp measured laser by laser
    keys = [k + 'nm' for k in H_exp_key[:-2].split('-')]
    missing = [k for k in keys if k not in H_exp_all]
    if missing:
        raise KeyError('H_exp ' + ', '.join(missing) + ' not measured in ' + name +
                       ' (keys : ' + ', '.join(sorted(H_exp_all)) + ')')
    H_exp = np.mean([H_exp_all[k] for k in keys], axis = 0)

# --- first Np / 2 rows : the patterns of the acquisition
M = raw_data.shape[2] // 2   # number of pairs positive / negative of the acquisition
if raw_data.shape[2] != Np_acq:
    print('Warning, ' + str(raw_data.shape[2]) + ' images acquired for ' + str(Np_acq) + ' patterns (' + acquisition_params.pattern_prefix + ')')
if M > H_exp.shape[0]:
    raise ValueError('acquisition with ' + str(M) + ' pairs of patterns, H_exp with ' + str(H_exp.shape[0]) + ' only')
H_exp = H_exp[:M]
print('H_exp ' + H_exp_key + ' from ' + name + ' : first ' + str(M) + ' rows of ' + str(H_exp_all[next(iter(H_exp_all))].shape[0]) +
      ' -> ' + str(H_exp.shape))

# --- illumination profile and crop of the columns without light
illum = uniform_filter1d(H_exp[0], 5)   # pattern 0 : all the mirrors ON -> I(x), smoothed
keep = np.flatnonzero(illum > crop_level * illum.max())
x1, x2 = keep[0], keep[-1] + 1
if bin_x is None:
    bin_x = int(np.ceil((x2 - x1) / M))
if Nx_full:   # window of M * bin_x columns centered on the lit columns, inside H_exp
    width = min(M * bin_x, H_exp.shape[1] // bin_x * bin_x)
    x1 = int(np.clip((x1 + x2) // 2 - width // 2, 0, H_exp.shape[1] - width))
    x2 = x1 + width
else:
    x2 = x1 + (x2 - x1) // bin_x * bin_x   # multiple of bin_x
H_crop = H_exp[:, x1:x2].reshape(M, -1, bin_x).mean(axis = 2)
illum_crop = np.clip(illum[x1:x2].reshape(-1, bin_x).mean(axis = 1), crop_level * illum.max(), None)
print('columns kept : ' + str(x1) + ' - ' + str(x2 - 1) + ' of ' + str(H_exp.shape[1]) + ', binned by ' + str(bin_x) +
      ' : ' + str(H_crop.shape[1]) + ' pixels for ' + str(M) + ' patterns')
if H_crop.shape[1] > M:
    print('Warning, more pixels than patterns : the pseudo-inverse is not unique, increase bin_x')

H_pinv       = np.linalg.pinv(H_crop, rcond = rcond)                    # (Nx, M) : illumination corrected
H_pinv_nocor = np.linalg.pinv(H_crop / illum_crop, rcond = rcond)       # (Nx, M) : I(x) * f(x)

# --- measurements : positive - negative, (slit, lambda, M)
raw = raw_data[:, :, :, 0, iLc_reco, 0].astype(float)
if med_filt:
    raw = np.stack([signal.medfilt2d(raw[:, :, i], kernel_size = 3) for i in range(raw.shape[2])], axis = 2)
y = raw[:, :, 0::2] - raw[:, :, 1::2]

lambda_all = acquisition_params.wavelengths_Lc(iLc_reco)   # wavelength vector of Lc[iLc_reco]
if lambda_central is None:
    lambda_central = acquisition_params.Lc[iLc_reco][0]
c_central = int(np.argmin(np.abs(lambda_all - lambda_central)))
c1, c2 = max(c_central - c_step, 0), min(c_central + c_step, y.shape[1])
print('spectral band : channels ' + str(c1) + ' - ' + str(c2 - 1) + ' (' + str(round(lambda_all[c1], 1)) + ' - ' +
      str(round(lambda_all[c2 - 1], 1)) + ' nm)')
m = y[:, c1:c2, :].sum(axis = 1)   # (slit, M)

def orient(rec):   # (slit, x) -> same orientation as the previous reconstructions
    return np.rot90(np.fliplr(rec.T), 1)

rec       = orient(m @ H_pinv.T)         # f(x), illumination corrected
rec_nocor = orient(m @ H_pinv_nocor.T)   # I(x) * f(x)

# --- hyperspectral cube, illumination corrected : (slit, x, lambda), same axis order as had_reco_all
# (slit binned like live_hadamard_reco : slit pixels / M, x = the Nx columns of H_crop, all the spectral channels of Lc[iLc_reco])
from spas.reconstruction_SPIM1D import binArray
had_exp_reco_all = np.einsum('slm,xm->sxl', y, H_pinv)
bin_slit = had_exp_reco_all.shape[0] / M   # same binning factor as live_hadamard_reco
if bin_slit != 1:
    had_exp_reco_all = binArray(had_exp_reco_all, 0, bin_slit, bin_slit)
print('had_exp_reco_all : ' + str(had_exp_reco_all.shape) + ' (slit, x, lambda)')

# --- figures
fig, axs = plt.subplots(1, 3, figsize = (15, 5))
axs[0].plot(np.arange(H_exp.shape[1]), H_exp[0], label = 'H_exp[0]')
axs[0].plot(np.arange(H_exp.shape[1]), illum, label = 'I(x) smoothed')
axs[0].axvspan(x1, x2 - 1, color = 'g', alpha = 0.1, label = 'columns kept')
axs[0].set_title('illumination profile (' + H_exp_key + ')')
axs[0].set_xlabel('x (column of H_exp)')
axs[0].legend()
for ax, img, title in [(axs[1], rec_nocor, 'not corrected : I(x) f(x)'), (axs[2], rec, 'corrected : f(x)')]:
    im = ax.imshow(img)
    ax.set_title(title + ', ' + str(round(lambda_central)) + ' nm')
    plt.colorbar(im, ax = ax, orientation = 'horizontal')
    ax.axis('off')
plt.tight_layout()
if save_fig:
    plt.savefig(all_path.overview_path + '/spectral_GRAY_IMAGE_reco_by_H_exp_' + H_exp_key + '_' + str(round(lambda_central)) + 'nm.png',
                dpi = 300, bbox_inches = 'tight')
#%% Plot Spatial and had reconstruction
plot_acqui(had_exp_reco_all, spatial_acqui, acquisition_params, all_path)#, med_filt = True)
#%%
import collections
collections.Callable = collections.abc.Callable
fig_folder = './figure/'
from pathlib import Path
from spyrit.misc.disp import add_colorbar, noaxis
import matplotlib.pyplot as plt
from spyrit.misc.walsh_hadamard import walsh_matrix
import numpy as np
import torch

from spyrit.core.meas import LinearSplit
from spyrit.core.noise import Poisson
from spyrit.core.prep import Rerange, UnsplitRescale
from spyrit.core.nnet import Unet, Identity
from spyrit.core.train import load_net

from spyrit.core.recon import TikhoNet
from spyrit.core.nnet import Unet, Identity
from typing import OrderedDict

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
save_rec = True
save_fig = True

M = cam_spec_params.width
N = Np

# Data Paths
data_folder = './data/2023_03_13_2023_03_14_eGFP_DsRed_3D'  # main directory
mat_folder = '/Reconstruction/Mat_rc/'  # prepped matrices
data_subfolder = 'data_2023_03_14/'  # raw data
prep_folder = '/Preprocess/'  # prepped raw data

H_exp = np.load(Path(data_folder + mat_folder) / f'motifs_Hadamard_{M}_{N}.npy')
H_exp /= H_exp[0,16:500].mean()


H_tar = walsh_matrix(Np)
H_tar = H_tar[:M]

# plot
f, axs = plt.subplots(2, 1)
axs[0].set_title('Target measurement patterns')
im = axs[0].imshow(H_tar, cmap='gray') 
add_colorbar(im, 'bottom')
axs[0].get_xaxis().set_visible(False)

axs[1].set_title('Experimental EGFP measurement patterns')
im = axs[1].imshow(H_exp, cmap='gray') 
add_colorbar(im, 'bottom')
axs[1].get_xaxis().set_visible(False)

H = torch.from_numpy(H_exp)
#%% débruitage
import numpy as np
from scipy import signal
import spyrit.misc.walsh_hadamard as wh
from matplotlib import pyplot as plt

new_raw = np.zeros((512,512,256))
for i in range(raw_data.shape[2]):
    new_raw[:,:,i] = signal.medfilt2d(raw_data[:,:,i,0,0,0], kernel_size=3)

plt.figure()
plt.imshow(new_raw[:,:,1])
    
M_sub = new_raw[:,:,0::2] - new_raw[:,:,1::2]
M_sub = M_sub.astype(float)
Npatterns = 256
temp_had_reco = wh.fwht(M_sub) / Npatterns
had_reco = np.swapaxes(temp_had_reco, 2, 1) 
s=np.sum(had_reco[:,:,100:400],axis=2)

plt.figure()
plt.imshow(s)

#%% transfer data to girder
transfer_data_SPIM1D(DMD_params, cam_spat_params, cam_spec_params, spectrograph_params, acquisition_params,
                    setup_version, data_folder_name, data_name, collection_access, upload_metadata = 1,
                    combi_params = combi_params)
#%% Disconnect
spectrograph.disconnect(goto_zero = False)
disconnect_DMD(DMD)
cam_spat.disconnect()
cam_spec.disconnect()
stage.disconnect(go_home = True)
shutter.disconnect()
mirror.disconnect()
obj_stage.disconnect(go_home = True)
combi.disconnect()
#%% below, old prog
# #%% Neural Network setup (executed it just one time)
# network_param = ReconstructionParameters(
#     # Reconstruction network    
#     M = Np*Np,                  # Number of measurements
#     img_size = 128,             # Image size of the NN reconstruction
#     arch = 'dc-net',            # Main architecture
#     denoi = 'unet',             # Image domain denoiser (possibility to do not apply, put : None)
#     subs = 'rect',              # Subsampling scheme
    
#     # Training
#     data = 'imagenet',          # Training database
#     N0 = 10,                    # Intensity (max of ph./pixel)
    
#     # Optimisation (from train2.py)
#     num_epochs = 30,            # Number of training epochs
#     learning_rate = 0.001,      # Learning Rate
#     step_size = 10,             # Scheduler Step Size
#     gamma = 0.5,                # Scheduler Decrease Rate   
#     batch_size = 256,           # Size of the training batch
#     regularization = 1e-7       # Regularisation Parameter
#     )

# cov_folder = 'C:/openspyrit/stat/ILSVRC2012_v10102019/'
# cov_path = Path(cov_folder) / f'Cov_8_{network_param.img_size}x{network_param.img_size}.npy'
# model_folder = 'C:/openspyrit/models/'
# model, device = setup_reconstruction(cov_path, model_folder, network_param)
# #%% Neural Network Reconstruction
# plot_reco_with_NN(acquisition_parameters, spectral_data, model, device, network_param, all_path, cov_path)
# #%% Draw a ROI
# # Comment data_folder_name & data_name to draw a ROI in the current acquisition, else specify the acquisition name
# data_folder_name = '2025-01-16_myFirstAcq'
# data_name = 'obj_cat_source_white_LED_Walsh_im_64x64_ti_1ms_zoom_x1'
# mask_index, x_mask_coord, y_mask_coord = extract_ROI_coord(DMD_params, acquisition_parameters, all_path, 
#                                                            data_folder_name, data_name, GT, ti, Np)























