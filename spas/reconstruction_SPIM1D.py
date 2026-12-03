# -*- coding: utf-8 -*-
__author__ = 'Guilherme Beneti Martins / mahieu'

# import time
# import pickle
import os
import numpy as np
# from spas.acquisition_SPC1D import read_metadata
import spyrit.misc.walsh_hadamard as wh

# from matplotlib import pyplot as plt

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

def live_hadamard_reco(raw_data: np.array, acquisition_params):
    """
    

    Parameters
    ----------
    raw_data : np.array
        DESCRIPTION.
    acquisition_params : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """
    
    fisrt_pass = True
    NA = acquisition_params.NAverages
    NLc = len(acquisition_params.Lc)
    NR = acquisition_params.NRepetitions
    Nx = raw_data.shape[0]
    Npatterns = acquisition_params.pattern_amount
    bin_fact = Nx / (Npatterns/2)
    if Npatterns > 1:
        for iNA in range(NA):
            for iLc in range(NLc):
                for iNR in range(NR): 
                    for iNp in range(Npatterns):
                        temp = raw_data[:, :, iNp, iNA, iLc, iNR]
                        # M_sub = temp[:, :, 0::2, :, :, :] - raw_data[:, :, 1::2, :, :, :]
                        if bin_fact != 1:
                            bin_image = binArray(temp, 0, bin_fact, bin_fact)
                        else:
                            bin_image = temp
                            
                        if fisrt_pass == True:
                            spectral_data_all = np.empty((bin_image.shape[0], bin_image.shape[1], Npatterns, NR, NLc, NA), dtype = float)
                            had_reco_all = np.empty((bin_image.shape[0], int(Npatterns/2), bin_image.shape[1], NR, NLc, NA), dtype = float)
                            fisrt_pass = False
                            
                        spectral_data_all[:, :, iNp, iNR, iLc, iNA] = bin_image
                        
                    M_sub = spectral_data_all[:,:,0::2, iNR, iLc, iNA] - spectral_data_all[:,:,1::2, iNR, iLc, iNA]
                    temp_had_reco = wh.fwht(M_sub) / Npatterns
                    had_reco_all[:, :, :, iNR, iLc, iNA] = np.swapaxes(temp_had_reco, 2, 1)  
        
        had_reco_all = np.squeeze(had_reco_all)
        return had_reco_all
    else:
        had_reco_all = None
                

def spatial_reco(acquisition_params, all_path):
    """

    Parameters
    ----------
    acquisition_params : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """
    arm = 'spatial'
    NA = acquisition_params.NAverages
    NLc = 1#len(acquisition_params.Lc)
    NR = acquisition_params.NRepetitions
    # Npatterns = acquisition_params.pattern_amount
    fisrt_pass = True
    
    for iNA in range(NA):
        for iLc in range(NLc):
            for iNR in range(NR): 
                # for iNp in range(Npatterns):
                try:
                    file_name = arm + '_Ny_' + str(acquisition_params.Nz[iNR]) + 'mm_Gr_' + str(acquisition_params.Lc[iLc][1]) + '_Lc_' + str(acquisition_params.Lc[iLc][0]) + 'nm_NA_' + str(iNA)
                except:
                    file_name = arm + '_Ny_' + str(acquisition_params.Nz) + 'mm_Gr_' + str(acquisition_params.Lc[iLc][1]) + '_Lc_' + str(acquisition_params.Lc[iLc][0]) + 'nm_NA_' + str(iNA)
                    
                path_name = all_path.raw_data_path + '/' + file_name + '.npz'
                raw_data_file = np.load(path_name)
                raw_data = raw_data_file['arr_0']
                raw_data_file.close()
                
                raw_data = np.rot90(raw_data, k=1, axes=(0,1))

                if fisrt_pass == True:
                    spatial_acqui = np.empty((raw_data.shape + (NR, NLc, NA)), dtype = raw_data.dtype)
                    fisrt_pass = False
                if len(spatial_acqui.shape) == 6:
                    spatial_acqui[:, :, :, iNR, iLc, iNA] = raw_data
                elif len(spatial_acqui.shape) == 5:
                    spatial_acqui[:, :, iNR, iLc, iNA] = raw_data
                else:
                    print('warning, the length of the shape of the spatial acqui is lower than 5')
    
    spatial_acqui = np.squeeze(spatial_acqui)
    return spatial_acqui


H_EXP_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'H_exp')


def had_exp_reco(raw_data: np.ndarray, acquisition_params, combi_params = None, all_path = None,
                 H_exp_key: str = None, iLc_reco: int = 0, lambda_central: float = None, c_step: int = 10,
                 crop_level: float = 0.3, bin_x: int = None, Nx_full: bool = True, rcond: float = 1e-3,
                 med_filt: bool = True, H_exp_folder: str = H_EXP_FOLDER, plot: bool = True, save_fig: bool = True):
    """
    Reconstruction with the experimental matrix H_exp (main_SPIM1D_light-sheet_calib.py) of the laser(s) used.

    H_exp[i, x] = I(x) * h_i(x) : pattern i of the DMD times the illumination profile I(x) of the light sheet,
    measured with the uniform fluorescent cuvette. The pseudo-inverse of H_exp gives the object f(x) with the
    illumination corrected ; the pseudo-inverse of H_exp / I gives I(x) * f(x) (not corrected), for comparison.
    Row 0 of H_exp (Walsh pattern 0 = all the mirrors ON) is I(x).
    The Walsh_sparse patterns of Np are the first Np patterns of a larger Np (16x128 = the first 128 of 16x512) : the H_exp
    of the smallest Np >= Np of the acquisition is used, cut to its first Np / 2 rows (pairs positive / negative).
    Thickness different from the one of H_exp : warning only, the profile along x does not depend on it.

    Parameters
    ----------
    raw_data : np.ndarray
        raw data of the spectral camera (slit, lambda, Npatterns, NA, NLc, NR), as returned by acquire.
    acquisition_params : AcquisitionParameters
        pattern_prefix, Lc and wavelengths_Lc are used.
    combi_params : optional
        parameters of the combiner : the lasers ON give the key of H_exp if H_exp_key is None.
    all_path : optional
        paths of the acquisition : the figure is saved in all_path.overview_path if save_fig.
    H_exp_key : str, optional
        key of the H_exp file ('473nm', '405-473nm', ...). None : the lasers ON in combi_params. Several lasers not
        measured together : mean of the H_exp measured laser by laser.
    iLc_reco : int
        index of the central wavelength Lc to reconstruct.
    lambda_central : float, optional
        (nm) center of the spectral band summed for the 2D images of the figure. None : Lc[iLc_reco].
    c_step : int
        half width of the spectral band of the figure (spectral channels).
    crop_level : float
        columns of H_exp kept where I(x) > crop_level * max(I) : outside the patterns (stray light) only adds noise.
    bin_x : int, optional
        binning of the columns of H_exp. None : the smallest one giving fewer pixels than patterns (well-posed pseudo-inverse).
    Nx_full : bool
        True : x on M pixels like had_reco_all, the window of M * bin_x columns is centered on the light sheet and also
        takes columns with I(x) < crop_level * max(I) (noisier at the edges). False : lit columns only (Nx <= M).
    rcond : float
        pseudo-inverse : singular values < rcond * the largest one are ignored (regularization). If noisy, increase it to 1e-2.
    med_filt : bool
        median filter 3x3 on each image of the spectral camera before the reconstruction.
    H_exp_folder : str
        folder of the files H_exp_<scan_mode>_<thickness>x<Np>.npz.
    plot : bool
        figure : illumination profile and columns kept, images not corrected and corrected in the spectral band.
    save_fig : bool
        save the figure in all_path.overview_path (spectral_GRAY_IMAGE_reco_by_H_exp_<key>_<lambda>nm.png).

    Returns
    -------
    had_exp_reco_all : np.ndarray
        hyperspectral cube, illumination corrected : (slit, x, lambda), same axis order as had_reco_all (live_hadamard_reco).
        Slit binned like live_hadamard_reco (slit pixels / M), x = the Nx binned columns of H_exp, all the spectral
        channels of Lc[iLc_reco].
    """
    import re
    from scipy import signal
    from scipy.ndimage import uniform_filter1d

    # --- H_exp file : same scan mode, Np >= Np of the acquisition, same thickness if measured (otherwise 16, warning)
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
    H_exp_all = dict(np.load(os.path.join(H_exp_folder, name)))

    # --- H_exp of the laser(s)
    if H_exp_key is None:
        if combi_params is None:
            raise ValueError('combi_params or H_exp_key needed (keys : ' + ', '.join(sorted(H_exp_all)) + ')')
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

    H_pinv = np.linalg.pinv(H_crop, rcond = rcond)   # (Nx, M) : illumination corrected

    # --- measurements : positive - negative, (slit, lambda, M)
    raw = raw_data[:, :, :, 0, iLc_reco, 0].astype(float)
    if med_filt:
        raw = np.stack([signal.medfilt2d(raw[:, :, i], kernel_size = 3) for i in range(raw.shape[2])], axis = 2)
    y = raw[:, :, 0::2] - raw[:, :, 1::2]

    # --- hyperspectral cube, illumination corrected : (slit, x, lambda), slit binned like live_hadamard_reco
    had_exp_reco_all = np.einsum('slm,xm->sxl', y, H_pinv)
    bin_slit = had_exp_reco_all.shape[0] / M
    if bin_slit != 1:
        had_exp_reco_all = binArray(had_exp_reco_all, 0, bin_slit, bin_slit)
    print('had_exp_reco_all : ' + str(had_exp_reco_all.shape) + ' (slit, x, lambda)')

    # --- figure : images (slit, x) summed on a spectral band, not corrected I(x) f(x) and corrected f(x)
    if plot:
        from matplotlib import pyplot as plt
        H_pinv_nocor = np.linalg.pinv(H_crop / illum_crop, rcond = rcond)   # (Nx, M) : I(x) * f(x)
        lambda_all = acquisition_params.wavelengths_Lc(iLc_reco)   # wavelength vector of Lc[iLc_reco]
        if lambda_central is None:
            lambda_central = acquisition_params.Lc[iLc_reco][0]
        c_central = int(np.argmin(np.abs(lambda_all - lambda_central)))
        c1, c2 = max(c_central - c_step, 0), min(c_central + c_step, y.shape[1])
        print('spectral band of the figure : channels ' + str(c1) + ' - ' + str(c2 - 1) + ' (' + str(round(lambda_all[c1], 1)) + ' - ' +
              str(round(lambda_all[c2 - 1], 1)) + ' nm)')
        m = y[:, c1:c2, :].sum(axis = 1)   # (slit, M)
        rec, rec_nocor = m @ H_pinv.T, m @ H_pinv_nocor.T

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
        if save_fig and all_path is not None:
            plt.savefig(all_path.overview_path + '/spectral_GRAY_IMAGE_reco_by_H_exp_' + H_exp_key + '_' + str(round(lambda_central)) + 'nm.png',
                        dpi = 300, bbox_inches = 'tight')
        plt.show()

    return had_exp_reco_all

# def hadamard_reco(data_folder_name: str, data_name: str, mean_NA: bool = True, mean_NR: bool = False, save_spectral_data: bool = True, 
#                   save_spatial_data: bool = False, bin_fact: float = 1, zoom: int = 1):
#     """
#     The Hadamard reconstruction for 1D acquisition

#     Parameters
#     ----------
#     data_folder_name : str
#         The folder parent of the data. its name is a type of : '2025-06-17_name'
#     data_name : str
#         The folder of the data. its name is a type of : "obj_USAF_source_white_LED_Walsh_im_128x128_ti_1.0ms_zoom_x1".
#     mean_NA : bool, optional
#         Calculate the mean along the number of averages axis of the hadamard reconstruction matrix. The default is True.
#     mean_NR : bool, optional
#         Calculate the mean along the number of repetitions axis of the hadamard reconstruction matrix. The default is False.
#     save_spectral_data : bool, optional
#         To save the spectral data matrix. The default is True.
#     save_spatial_data : bool, optional
#         To save the spatial data matrix. The default is False.
        
#     Returns
#     -------
#     had_reco_all: np.array
#         The Hadamard reconstruction matrix. Its size is [pattern dim Y, pattern dim X, wavelength, NRepetitions, central wavelength, NAverages]

#     """


#     output_path = '../../data/' + data_folder_name + '/' + data_name
#     saved_DMD_params, saved_spectrograph_params, saved_cam_spat_params, saved_cam_spec_params, saved_acquisition_params = read_metadata(output_path + '/metadata.json')
    
    
#     Npatterns = saved_acquisition_params.pattern_amount
#     snapshot = saved_cam_spat_params.snapshot
#     if snapshot == True:
#         spatial_Npatterns = 1
#     else:
#         spatial_Npatterns = Npatterns
        
#     Nx = saved_cam_spec_params.width
#     Ny = saved_cam_spec_params.height
#     NR = saved_acquisition_params.NRepetitions
#     Lc = saved_acquisition_params.Lc
#     NLc = len(Lc)
#     NA = saved_acquisition_params.NAverages
#     Npx = saved_acquisition_params.pattern_dimension_x
#     Npy = saved_acquisition_params.pattern_dimension_y
#     height = saved_cam_spat_params.height
#     width = saved_cam_spat_params.width  
    
#     # spectral_data_all = np.empty((int(Ny/bin_fact), Nx, Npatterns, NR, NLc, NA), dtype = float)
#     spatial_data_all = np.empty((height, width, 3, spatial_Npatterns, NR, NLc, NA), dtype = float)
#     # bin_image = np.empty((Npy, Nx), dtype = float)
#     # had_reco_all = np.empty((int(Ny/bin_fact), Npx, Nx, NR, NLc, NA), dtype = float)# Ny must will be changed by the wavelength vector
#     t0 = time.time()
#     # save_image = ''#'pickle'
#     fisrt_pass = True
#     for iNA in range(NA):
#         for iLc in range(NLc):
#             for iNR in range(NR): 
#                 for iNp in range(Npatterns):
#                     data_path = output_path + '/raw_data/spectral_NR_' + str(iNR) + '_Gr_' + str(Lc[iLc][1]) + '_Lc_' + str(Lc[iLc][0]) + 'nm_NA_' + str(iNA) + '_NS_' + str(iNp) + '.npz'
                    
#                     file = np.load(data_path)    
#                     npz_image = file['arr_0']
                    
#                     # delete the two fisrt rows
#                     npz_image = np.delete(npz_image, (0), axis=0)
#                     npz_image = np.delete(npz_image, (1), axis=0)
                    
#                     if bin_fact != 1:
#                         bin_image = binArray(npz_image, 0, bin_fact, bin_fact)
#                     else:
#                         bin_image = npz_image
                        
#                     if fisrt_pass == True:
#                         spectral_data_all = np.empty((bin_image.shape[0], bin_image.shape[1], Npatterns, NR, NLc, NA), dtype = float)
#                         had_reco_all = np.empty((bin_image.shape[0], Npx, Nx, NR, NLc, NA), dtype = float)
#                         fisrt_pass = False
                     
#                     spectral_data_all[:, :, iNp, iNR, iLc, iNA] = bin_image

#                     if save_spatial_data:
#                         if snapshot == False:
#                             data_path = output_path + '/raw_data/spatial_NR_' + str(iNR) + '_Gr_' + str(Lc[iLc][1]) + '_Lc_' + str(Lc[iLc][0]) + 'nm_NA_' + str(iNA) + '_NS_' + str(iNp) + '.pkl'
#                             with open(data_path, "rb") as fp:
#                                 pickle_image = pickle.load(fp)
                            
#                             spatial_data_all[:, :, :, iNp, iNR, iLc, iNA] = pickle_image
#                         elif iNp ==1:
#                             data_path = output_path + '/raw_data/spatial_NR_' + str(iNR) + '_Gr_' + str(Lc[iLc][1]) + '_Lc_' + str(Lc[iLc][0]) + 'nm_NA_' + str(iNA) + '_NS_' + str(iNp) + '.pkl'
#                             with open(data_path, "rb") as fp:
#                                 pickle_image = pickle.load(fp)
                            
#                             spatial_data_all[:, :, :, iNp, iNR, iLc, iNA] = pickle_image
                        
                    
#                 M_sub = spectral_data_all[:,:,0::2, iNR, iLc, iNA] - spectral_data_all[:,:,1::2, iNR, iLc, iNA]
#                 had_reco = wh.fwht(M_sub) / Npy
#                 had_reco = np.swapaxes(had_reco, 2, 1)    
#                 had_reco_all[:, :, :, iNR, iLc, iNA] = had_reco
        
#     print(' read raw data, elapsed time = ' + str(time.time() - t0))
    
#     had_reco_all = np.flip(had_reco_all, axis = 0)
    
#     if mean_NA:
#         had_reco_all = np.mean(had_reco_all, axis = 5)
    
#     if mean_NR:
#         had_reco_all = np.mean(had_reco_all, axis = 3)
    
#     t0 = time.time()
#     had_reco_all = np.squeeze(had_reco_all)
    
#     np.savez_compressed(output_path + '/had_reco.npz', had_reco = had_reco_all)
#     print(' save had reco, elapsed time = ' + str(time.time() - t0))
    
    
#     if save_spectral_data:
#         t0 = time.time()
#         spectral_data_all = np.squeeze(spectral_data_all)
#         np.savez_compressed(output_path + '/spectral_data.npz', spectral_data = spectral_data_all)
#         print(' save spectral data, elapsed time = ' + str(time.time() - t0))
        
#     if save_spatial_data:
#         t0 = time.time()
#         spatial_data_all = np.squeeze(spatial_data_all)
        
#         np.savez_compressed(output_path + '/spatial_data.npz', spatial_data = spatial_data_all)
#         print(' save spatial reco, elapsed time = ' + str(time.time() - t0))
    
#     if save_spectral_data:
#         return had_reco_all, spectral_data_all
#     else:
#         return had_reco_all, 0


def reconstruction_raster(M: np.ndarray, N: int = 64) -> np.ndarray:    
    """Reconstruct an image obtained via Raster scan.

    Args:
        M (np.ndarray): 
             Spectral data matrix containing acquired spectra.
        N (int, optional): 
            Reconstructed image dimension. Defaults to 64.

    Returns:
        np.ndarray:
            Reconstructed matrix of size NxN pixels.
    """
    return np.reshape(M,(N,N,M.shape[1]))