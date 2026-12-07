# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 10:32:03 2026

@author: equipe-onli
"""

import os
# os.chdir('/home/mahieu/openspyrit/spim/spas/scripts')
for scripts_dir in ('E:\\openspyrit\\spas\\scripts', 'C:\\openspyrit\\spas\\scripts'):   # acquisition PC, office PC
    if os.path.isdir(scripts_dir):
        os.chdir(scripts_dir)
        break
import numpy as np


#%% Acquisition to read again : all the positions Nz, central wavelengths Lc and averages NA
data_folder_name = '2026-12-04_Drosophila'
data_name = 'obj_cuve_n1-leg_n3_3D_source_lasers-473-561nm_Lc_525nm_Gr_1_Walsh_sparse_im_16x256_ti_5000ms_zoom_x1'
#%% read metadata and raw_data (slit, lambda, Npatterns, NA, NLc, NR), as returned by acquire
from spas.acquisition_SPIM1D import read_metadata, func_path, load_raw_data

all_path = func_path(data_folder_name, data_name, ask_overwrite = False)
dmd_params, spectrograph_params, cam_spat_params, cam_spec_params, acquisition_params, combi_params = read_metadata(all_path.subfolder_path + '/metadata.json')
raw_data = load_raw_data(all_path.raw_data_path, acquisition_params)
print('raw_data : ' + str(raw_data.shape) + ' (slit, lambda, Npatterns, NA, NLc, NR)')
#%% Spectral reconstruction (Hadamard) and spatial images
from spas.reconstruction_SPIM1D import live_hadamard_reco, spatial_reco
from spas.visualization_SPIM1D import plot_acqui
from scipy import signal

new_raw = np.zeros(raw_data.shape)   # median filter 3x3 on all the images : patterns, NA, Lc, Nz
for idx in np.ndindex(raw_data.shape[2:]):
    new_raw[(slice(None), slice(None)) + idx] = signal.medfilt2d(raw_data[(slice(None), slice(None)) + idx].astype(float), kernel_size=3)

had_reco_all = live_hadamard_reco(new_raw, acquisition_params)
spatial_acqui = spatial_reco(acquisition_params, all_path)
plot_acqui(had_reco_all, spatial_acqui, acquisition_params, all_path)
#%% Reconstruction with the experimental matrix H_exp (main_SPIM1D_light-sheet_calib.py) of the laser(s) used
from spas.reconstruction_SPIM1D import had_exp_reco

had_exp_reco_all = had_exp_reco(raw_data, acquisition_params, combi_params, all_path,
                                H_exp_key      = {525: '473nm', 611: '561nm'},   # lasers of laser_switch (lasers_state empty in metadata.json) ; None : lasers ON for each Lc
                                iLc_reco       = None,   # None : all the Lc, or index of the only central wavelength Lc to reconstruct
                                lambda_central = None,   # (nm) center of the spectral band summed for the figures, None : Lc of each figure
                                c_step         = 10,     # half width of the spectral band of the figure (spectral channels)
                                crop_level     = 0.3,    # columns of H_exp kept where I(x) > crop_level * max(I)
                                bin_x          = None,   # binning of the columns of H_exp, None : the smallest one giving fewer pixels than patterns
                                Nx_full        = False,  # False : lit columns only
                                rcond          = 1e-3,   # pseudo-inverse regularization, 1e-2 if noisy
                                med_filt       = True,   # median filter 3x3 on each image of the spectral camera
                                save_fig       = True)
#%% Plot Spatial and had_exp reconstruction
plot_acqui(had_exp_reco_all, spatial_acqui, acquisition_params, all_path, name = 'had_exp_reco', iLc = 0, plot_spatial = True)
#%% 2D fusion : spatial camera (gray), 525 nm green, 611 nm red, overlap yellow / orange (web browser)
# click on '525 nm' in the legend : the green and the yellow / orange overlap disappear, only the red is left (and the reverse)
from spas.visualization_SPIM1D import plot_fusion_2D

fig_2D = plot_fusion_2D(had_exp_reco_all, spatial_acqui, acquisition_params, all_path, name = 'had_exp_reco',   # or had_reco_all, name = 'had_reco'
                        register          = True,     # cubes placed on the spatial images by cross-correlation, False : centered
                        n_cols            = 4,        # panels per row : projection of the Nz, then one panel per Nz
                        # spectral arm (hyperspectral cubes)
                        spec_fov_slit_mm  = 2.98,     # (mm) field of view of the cube along the slit (propagation of the light sheet, rows)
                        spec_fov_x_mm     = 2.27,     # (mm) field of view of the cube along the DMD patterns (columns)
                        spec_colors       = None,     # None : 525 nm green, 611 nm red, or {Lc : (r, g, b)}
                        spec_lambda_range = None,     # None : all the channels summed, or {Lc : (lambda_min, lambda_max)} : {525: (510, 560), 611: (590, 640)}
                        spec_smooth       = 1.0,      # (pixels) gaussian filter of the spectral images, 0 : none
                        spec_threshold    = 0.1,      # transparent below spec_threshold (0 : median, 1 : 99.9 percentile of each Lc) : higher = less noise
                        spec_opacity      = 0.9,      # opacity at the maximum intensity
                        spec_overlap      = True,     # overlap of the Lc : additive mixing (green + red : yellow if equal, orange if red dominates), shown only if both Lc are shown
                        # spatial arm (spatial camera)
                        spat_px_um        = 1.46,     # (µm) pixel of the spatial camera in the sample
                        spat_gamma        = 0.5,      # gamma of the spatial images (< 1 : dim structures enhanced)
                        spat_bin          = 4)        # binning of the spatial images (2048 / 4 = 512 pixels)
#%% read experimental Hadamard matrix, the light sheet

from spyrit.misc.walsh_hadamard import walsh_matrix
import matplotlib.pyplot as plt
import torch
# Load Hadamard matrices
# (https://github.com/openspyrit/spyrit-examples/blob/master/2025_hLSFM/main_v3_recon_net_EGFP-DsRed_14_all_slices.ipynb)

def binArray(data, axis, binstep, binsize, func=np.nanmean):
    """
    Binning on an array
    
    Parameters
    ----------
    data : TYPE
        data is your array.
    axis : TYPE
        axis is the axis you want to been.
    binstep : TYPE
        binstep is the number of points between each bin (allow overlapping bins).
    binsize : TYPE
        binsize is the size of each bin.
    func : TYPE, optional
        func is the function you want to apply to the bin (np.max for maxpooling, np.mean for an average ...). The default is np.nanmean.

    Returns
    -------
    data : TYPE
        The binning array.

    """
    data = np.array(data)
    dims = np.array(data.shape)
    argdims = np.arange(data.ndim)
    argdims[0], argdims[axis]= argdims[axis], argdims[0]
    data = data.transpose(argdims)
    data = [func(np.take(data,np.arange(int(i*binstep),int(i*binstep+binsize)),0),0) for i in np.arange(dims[axis]//binstep)]
    data = np.array(data).transpose(argdims)
    return data



all_path_bu = all_path
all_path_bu.raw_data_path = '../../data/2026-07-02_calib_light_sheet/obj_fluo_cuve_source_laser-473nm_Lc_580.0nm_Gr_1_Walsh_sparse_im_4x256_ti_25ms_zoom_x1/raw_data'
acquisition_params_bu = acquisition_params
acquisition_params_bu.Nz = 7.5001265
acquisition_params_bu.Lc[0] = (580.0, 1)
acquisition_params_bu.NAverages = 1

spatial_acqui = spatial_reco(acquisition_params_bu, all_path_bu)
prof = np.empty((spatial_acqui.shape[1], spatial_acqui.shape[2]))    
for i in range(spatial_acqui.shape[2]):
    # prof[:, i] = spatial_acqui[1024, :, i]
    prof[:, i] = np.mean(spatial_acqui[1024-1:1024+1, :, i], axis = 0)

prof2 = np.rot90(prof, 1)
prof3 = np.flip(prof2, axis = 0)
prof4 = binArray(prof3, 1, 2, 2)
pos = prof4[0::2, :]
neg = prof4[1::2, :]

H_exp = pos - neg

H_exp_rogn = H_exp[:, int(pos.shape[1]/4):int(pos.shape[1]/4 + pos.shape[1]/2)]
H_exp_bin = binArray(H_exp_rogn, axis = 1, binstep = 4, binsize = 4)

plt.figure()
plt.imshow(H_exp_bin)
plt.title('H_exp_bin')

# # Load positve data
# prep_pos = np.array(raw_data[:, :, 0::2, 0, 0, 0], dtype = np.int64)
# # Load negative data
# prep_neg =  np.array(raw_data[:, :, 1::2, 0, 0, 0], dtype = np.int64)

# Load positve data
prep_pos = np.array(new_raw[:, :, 0::2, 0, 0, 0], dtype = np.int64)
# Load negative data
prep_neg =  np.array(new_raw[:, :, 1::2, 0, 0, 0], dtype = np.int64)

# spectral dimension comes first
prep_pos = np.swapaxes(prep_pos, 0, 1)
prep_neg = np.swapaxes(prep_neg, 0, 1)

# prep_pos = np.rot90(prep_pos, 2)
# prep_neg = np.rot90(prep_neg, 2)

plt.figure()
plt.imshow(prep_pos[:,:,0])
plt.title('prep_pos')
plt.colorbar()

# param #2
y = prep_pos - prep_neg 

y = torch.from_numpy(y)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

y = y.to(device)
M = H_exp_bin.shape[0]
N = H_exp_bin.shape[1]
y = y.reshape(-1,1,N,M)

plt.figure()
plt.imshow(y[:,0,:,0].cpu().numpy())
plt.title('y')
plt.colorbar()
#%% RECO
from spyrit.core.meas  import Linear
from spyrit.core.recon import PinvNet
from spyrit.misc.disp import add_colorbar, noaxis

linop = Linear(torch.from_numpy(H_exp_bin), meas_shape = (1,N), device=device)
recon = PinvNet(linop, store_H_pinv=True, device=device)

# init output
rec = np.zeros((N, N))
recs = []
lambdas = []

lambda_all = acquisition_params.wavelengths_Lc(0)   # wavelength vector of the first Lc (raw_data[..., 0, 0, 0])
# lambda_central_list = [560, 580, 600, 620, 640]
lambda_central_list = [acquisition_params.Lc[0][0]]
c_step = 20

for lambda_central in lambda_central_list:
    with torch.no_grad():
        c_central = np.argmin((lambda_all-lambda_central)**2) # Central channel
        m = y[c_central-c_step:c_central+c_step].sum(0, keepdim=True).to(device, torch.float32)
        print(f'reconstructing spectral bin from channels: {c_central-c_step}--{c_central+c_step}')
        rec_gpu = recon.reconstruct_pinv(m)
        rec = rec_gpu.cpu().detach().numpy().squeeze()
        rec = np.moveaxis(rec, 0, -1) # spectral channel is now the last axis
        rec = np.flip(rec,0)
        rec = np.fliplr(rec)
        rec = np.rot90(rec,-1)
        
        # Plot 
        fig, axs = plt.subplots(1, 1, figsize=(5,5))
        im = axs.imshow(rec) 
        axs.set_title(f'{lambda_central} nm') 
        add_colorbar(im, 'bottom') 
        noaxis(axs)
                
    recs.append(rec)
    lambdas.append(lambda_central)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    