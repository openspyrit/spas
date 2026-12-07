# -*- coding: utf-8 -*-
__author__ = 'Guilherme Beneti Martins'

import warnings
import colorsys
from typing import Tuple, Optional
import os

# from spas import *
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from spas.plot_spec_to_rgb_image import plot_spec_to_rgb_image
from spas.noise import noiseClass
# from spas.DMD_module import DMDParameters 
from spas.acquisition_SPIM1D import read_metadata, Nz_str
import time
from scipy import signal


def spectral_binning(F: np.ndarray, wavelengths: np.ndarray, lambda_min: int, 
    lambda_max: int, n_bin: int, noise: noiseClass=None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[noiseClass]]:
    """Bins data over the spectral dimension.

    The output bins are obtained by summing input bins, which garentees 
    that the output bins are Poisson distributed if input the bins are so. 
    Each output bin is the sum of the same number of input bins.
    Bins are calculated using the same amount of pixels each, however not all
    the spectrometer pixels are equally speced, so each bin has its own specific
    wavelength interval.
    Based on the work by N. Ducros, University of Lyon, CREATIS, 03-Jul-2020.
    
    Args:
        F (np.ndarray):
            2D or 3D array containing spectral data. If 2D case, matrix
            dimensions should be WxM, where W is the amount of wavelengths
            acquired and M are the patterns acquired. If 3D case, dimensions
            should be WxNxN, where W is the amount of wavelengths acquired and
            N is the image size for a squared NxN image.
        wavelengths (np.ndarray): 
            1D array containing acquired wavelengths.
        lambda_min (int):
            Minimum wavelength considered for binning.
        lambda_max (int):
            Maximum wavelength considered for binning.
        n_bin (int):
            Number of bins to be calculated.
        noise (noiseClass, optional):
            Noise dataclass containing the dark noise parameters (mu and sigma)
            and the constant K. If informed, it is taken into account for
            binnning.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]: Tuple
        containing data in bins.
            F_bin (np.ndarray):
                2D or 3D array containg n_bin spectral data bins.
            wavelengths_bin (np.ndarray):
                1D array containg n_bin wavelength bins.
            bin_width (np.ndarray):
                Array containing the spectral range per bin, simply put, the
                difference between the maximum and minimum wavelength composing
                a bin. This value depends on the specific bin since the
                wavelengths might not be equally spaced.
            noise_bin (noiseClass, optional):
                If a noiseClass is informed as a function input, noise_bin is
                returned contained a new noiseClass with the convinient values
                of mu, sigma and K according to the generated wavelength bins.
    """

    # Find the indices that fit the spectral range
    lambda_ind, = np.where((wavelengths > lambda_min) & 
                           (wavelengths < lambda_max))
    
    n_tot = len(lambda_ind)
    bin_pixels = n_tot // n_bin
    
    start_ind = (n_tot - bin_pixels*n_bin) // 2
    end_ind = start_ind + bin_pixels*n_bin
    lambda_ind = lambda_ind[start_ind:end_ind]

    wavelengths = wavelengths[lambda_ind]
    

    if noise is not None:
        mu_bin = np.zeros(n_bin)
        sigma_bin = np.zeros(n_bin)
        K_bin = np.zeros(n_bin)

    # Crop across spectral dimension
    # If F is 2D
    if F.ndim == 2:
        F = F[lambda_ind,:]
        is3D = False
        
    # If F is 3D, i.e. the data has been reshaped to an image shape
    elif F.ndim == 3:
        F = F[lambda_ind,:,:]
        [Fx, Fy, Fz] = F.shape
        F = np.reshape(F, (len(lambda_ind),Fy*Fz))
        is3D = True
    
    # Initializing outputs
    F_bin = np.zeros((n_bin,F.shape[1]))
    wavelengths_bin = np.zeros(n_bin)
    bin_width = np.zeros(n_bin)
    
    for b in range(n_bin):
        
        bin_range = range(b * bin_pixels, (b+1) * bin_pixels)
        F_bin[b,:] = np.sum(F[bin_range,:], axis=0)
        wavelengths_bin[b] = np.mean(wavelengths[bin_range])
        bin_width[b] = wavelengths[bin_range[-1]] - wavelengths[bin_range[0]]

        if noise is not None:
            mu_bin[b] = np.sum(noise.mu[bin_range])
            sigma_bin[b] = np.sqrt(np.sum(np.square(noise.sigma[bin_range])))
            K_bin[b] = np.median(noise.K[bin_range])

    if noise is not None:
        noise_bin = noiseClass(mu_bin, sigma_bin, K_bin)

    if is3D:
        F_bin = np.reshape(F_bin, (n_bin,Fy,Fz))

    if noise is None:
        return F_bin, wavelengths_bin, bin_width
    else:
        return F_bin, wavelengths_bin, bin_width, noise_bin
    
def spectral_slicing(F: np.ndarray, wavelengths: np.ndarray, lambda_min: int, 
    lambda_max: int, n_bin: int, noise: noiseClass=None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[noiseClass]]:
    """Slices data over the spectral dimension.

    The output are obtained a unique slice, which garentees 
    that the output slices are at the smae position than the spectral binning. 
    Based on the work by N. Ducros, University of Lyon, CREATIS, 03-Jul-2020.
    
    Args:
        F (np.ndarray):
            2D or 3D array containing spectral data. If 2D case, matrix
            dimensions should be WxM, where W is the amount of wavelengths
            acquired and M are the patterns acquired. If 3D case, dimensions
            should be WxNxN, where W is the amount of wavelengths acquired and
            N is the image size for a squared NxN image.
        wavelengths (np.ndarray): 
            1D array containing acquired wavelengths.
        lambda_min (int):
            Minimum wavelength considered for binning.
        lambda_max (int):
            Maximum wavelength considered for binning.
        n_bin (int):
            Number of bins to be calculated.
        noise (noiseClass, optional):
            Noise dataclass containing the dark noise parameters (mu and sigma)
            and the constant K. If informed, it is taken into account for
            binnning.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]: Tuple
        containing data in bins.
            F_bin (np.ndarray):
                2D or 3D array containg n_bin spectral data bins.
            wavelengths_bin (np.ndarray):
                1D array containg n_bin wavelength bins.
            bin_width (np.ndarray):
                Array containing the spectral range per bin, simply put, the
                difference between the maximum and minimum wavelength composing
                a bin. This value depends on the specific bin since the
                wavelengths might not be equally spaced.
            noise_bin (noiseClass, optional):
                If a noiseClass is informed as a function input, noise_bin is
                returned contained a new noiseClass with the convinient values
                of mu, sigma and K according to the generated wavelength bins.
    """
   
    # if F.ndim == 3:
    #     F  = np.transpose(F,(0, 2, 1))

    # Find the indices that fit the spectral range
    lambda_ind, = np.where((wavelengths > lambda_min) & 
                           (wavelengths < lambda_max))
    
    n_tot = len(lambda_ind)
    bin_pixels = n_tot // n_bin
    
    start_ind = (n_tot - bin_pixels*n_bin) // 2
    end_ind = start_ind + bin_pixels*n_bin
    lambda_ind = lambda_ind[start_ind:end_ind]

    wavelengths = wavelengths[lambda_ind]
    

    if noise is not None:
        mu_bin = np.zeros(n_bin)
        sigma_bin = np.zeros(n_bin)
        K_bin = np.zeros(n_bin)

    # Crop across spectral dimension
    # If F is 2D
    if F.ndim == 2:
        F = F[lambda_ind,:]
        is3D = False
        
    # If F is 3D, i.e. the data has been reshaped to an image shape
    elif F.ndim == 3:
        F = F[lambda_ind,:,:]
        [Fx, Fy, Fz] = F.shape
        F = np.reshape(F, (len(lambda_ind),Fy*Fz))
        is3D = True
    
    # Initializing outputs
    F_bin = np.zeros((n_bin,F.shape[1]))
    wavelengths_bin = np.zeros(n_bin)
    bin_width = np.zeros(n_bin)
    
    
    for b in range(n_bin):
        
        bin_range = range(b * bin_pixels, (b+1) * bin_pixels)
        F_bin[b,:] = F[round(np.mean(bin_range)),:]
            
        wavelengths_bin[b] = np.mean(wavelengths[bin_range])
        bin_width[b] = wavelengths[bin_range[-1]] - wavelengths[bin_range[0]]

        if noise is not None:
            mu_bin[b] = np.sum(noise.mu[bin_range])
            # mu_bin[b] = noise.mu[np.mean(bin_range)] ici c'est moi et je ne sais pas si c'est dans le cas où l'on utilisarait un modèle de bruit?????
            sigma_bin[b] = np.sqrt(np.sum(np.square(noise.sigma[bin_range])))
            K_bin[b] = np.median(noise.K[bin_range])

    if noise is not None:
        noise_bin = noiseClass(mu_bin, sigma_bin, K_bin)

    if is3D:
        F_bin = np.reshape(F_bin, (n_bin,Fy,Fz))

    if noise is None:
        return F_bin, wavelengths_bin, bin_width
    else:
        return F_bin, wavelengths_bin, bin_width, noise_bin


def wavelength_to_rgb(wavelength: float,
    gamma: float = 0.8) -> Tuple[float, float, float]:
    """Converts wavelength to RGB.

    Based on https://gist.github.com/friendly/67a7df339aa999e2bcfcfec88311abfc.
    Itself based on code by Dan Bruton: 
    http://www.physics.sfasu.edu/astro/color/spectra.html

    Args:
        wavelength (float): 
            Single wavelength to be converted to RGB.
        gamma (float, optional): 
            Gamma correction. Defaults to 0.8.

    Returns:
        Tuple[float, float, float]:
            RGB value.
    """

    if np.min(wavelength)< 380 or np.max(wavelength) > 750:
        warnings.warn(
            'Some wavelengths are not in the visible range [380-750] nm')

    if (wavelength >= 380 and wavelength <= 440):
        attenuation = 0.3 + 0.7 * (wavelength - 380) / (440 - 380)
        R = ((-(wavelength - 440) / (440 - 380)) * attenuation) ** gamma
        G = 0.0
        B = (1.0 * attenuation) ** gamma
    
    elif (wavelength >= 440 and wavelength <= 490):
        R = 0.0
        G = ((wavelength - 440) / (490 - 440)) ** gamma
        B = 1.0
        
    elif (wavelength >= 490 and wavelength <= 510):
        R = 0.0
        G = 1.0
        B = (-(wavelength - 510) / (510 - 490)) ** gamma
        
    elif (wavelength >= 510 and wavelength <= 580):
        R = ((wavelength - 510) / (580 - 510)) ** gamma
        G = 1.0
        B = 0.0
        
    elif (wavelength >= 580 and wavelength <= 645):
        R = 1.0
        G = (-(wavelength - 645) / (645 - 580)) ** gamma
        B = 0.0
        
    elif (wavelength >= 645 and wavelength <= 750):
        attenuation = 0.3 + 0.7 * (750 - wavelength) / (750 - 645)
        R = (1.0 * attenuation) ** gamma
        G = 0.0
        B = 0.0
        
    else:
        R = 0.0
        G = 0.0
        B = 0.0
    
    return R,G,B


def generate_colormap(wavelength: float, img_size: int,
    gamma: float) -> np.ndarray:
    """Generates colormap for a wavelength.

    Args:
        wavelength (float)):
            Single wavelength used for colormap generation.
        img_size (int):
            Reconstructed image size.
        gamma (float):
            Gamma correction.

    Returns:
        np.ndarray:
            Array with dimensions (img_size,4). Each column corresponds to the
            RGBA values. A stands for alpha or transparency and is currently
            set to 1.
    """

    saturation = np.arange(0,1,1/img_size)
    
    r,g,b = wavelength_to_rgb(wavelength, gamma)
    
    h,s,v = colorsys.rgb_to_hsv(r,g,b)
    
    # Creating colormap RGBA (A stands for alpha or transparency)
    colormap = np.ones((img_size,4))
        
    for i in range(img_size):
            
        r,g,b = colorsys.hsv_to_rgb(h, v, saturation[i])
        colormap[i,0] = r
        colormap[i,1] = g
        colormap[i,2] = b
        
    return colormap


def plot_color(F: np.ndarray, wavelengths: np.ndarray, filename: str = None,
    gamma: float = 0.8, fontsize: int = 12) -> None:
    """Plots data for each binned wavelength.

    Creates an image in a subplot for each wavelenght in collumns with 4 images
    each for optimized visualization. Each image has its own colorbar and
    colormap.

    Args:
        F (np.ndarray):
            3D Spectral data. First dimension must have n_bin wavelength bins.
            Second and third dimensions contain the reconstructed pixels. 
        wavelengths (np.ndarray): 
            Wavelenghts for plotting (must be already in bins).
        filename (str, option):
            Filename to save the resulting plot in the working directory.
            Defaults to None.
        gamma (float, optional): 
            Gamma correction. Defaults to 0.8.
        fontsize (int, optional): 
            Plot fontsize for axes and colorbars. Defaults to 12.
    """

    n_bin = F.shape[0]
    img_size = F.shape[1]
    
    cols = 4
    rows = int(np.round(n_bin/cols))
    
    fig = plt.figure(1, figsize=(16,16), dpi=300)
    
    for bin_ in range(n_bin):
        
        colormap = ListedColormap(
            generate_colormap(wavelengths[bin_], img_size, gamma))
        
        if bin_ + 1 <= rows*cols:
            
            ax = fig.add_subplot(rows, cols, bin_+1)
            ax.axis('off')
            
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.05)

            im = ax.imshow(F[bin_,:,:], cmap=colormap)
            ax.set_title('$\\lambda=$'f'{wavelengths[bin_]:.2f}',
                fontsize=fontsize)
            
            cbar = fig.colorbar(im, cax=cax, orientation='vertical')
            cbar.ax.tick_params(labelsize=fontsize)

            fig.tight_layout()
    
    fig.tight_layout()
    
    # save
    if filename is not None:
        fig.savefig(filename)
        
    # plt.show()


def plot_reco_without_NN(acquisition_parameters, GT, all_path, overwrite = True, iLc: int = 0,
                         name: str = 'had_reco', save_npz: bool = True):
    """Figures of one hyperspectral cube GT (slit, x, lambda) : BIN, SLICE, GRAY, RGB images and SPECTRA plot,
    saved as all_path.fig_had_reco_path + '_<type>_' + name + '.png'.

    name : str
        end of the file names, to distinguish the reconstructions ('had_reco', 'had_exp_reco', ...).
    save_npz : bool
        save GT in <data folder>/<name>.npz if this file does not exist.
    """
    wavelengths = acquisition_parameters.wavelengths_Lc(iLc)   # wavelength vector of the central wavelength Lc[iLc]
    
    had_reco_path = os.path.join(os.path.dirname(all_path.had_reco_path), name + '.npz')
    fig_had_reco_path = all_path.fig_had_reco_path
    
    if save_npz and not os.path.exists(had_reco_path):
        np.savez_compressed(had_reco_path, GT)
        
    size_x = GT.shape[0]
    size_y = GT.shape[1]
        
    F_bin, wavelengths_bin, bin_width = spectral_binning(GT.T, wavelengths, wavelengths[0], wavelengths[-1], 8)
    # F_bin, wavelengths_bin, bin_width = spectral_binning(GT.T, wavelengths, 530, 730, 8)
    F_bin_rot = np.rot90(F_bin, axes=(1,2))
    F_bin_flip = F_bin_rot[:,::-1,:]
    F_bin_1px, wavelengths_bin, bin_width = spectral_slicing(GT.T, wavelengths, wavelengths[0], wavelengths[-1], 8)
    # F_bin_1px, wavelengths_bin, bin_width = spectral_slicing(GT.T, wavelengths, 530, 730, 8)
    F_bin_1px_rot = np.rot90(F_bin_1px, axes=(1,2))
    F_bin_1px_flip = F_bin_1px_rot[:,::-1,:]
    ############### spatial view, wavelength bin #############
    # plt.figure()
    plot_color(F_bin_flip, wavelengths_bin)
    if overwrite == True:
        plt.savefig(fig_had_reco_path + '_BIN_IMAGE_' + name + '.png')
        print('save image')
    plt.show()

    ############### spatial view, one wavelength #############
    # plt.figure()
    plot_color(F_bin_1px_flip, wavelengths_bin)
    if overwrite == True:
        plt.savefig(fig_had_reco_path + '_SLICE_IMAGE_' + name + '.png')
    plt.show()

    ############### spatial view, wavelength sum #############
    # plt.figure()
    plt.imshow(np.mean(GT[:,:,33:-33], axis=2))#[:,:,193:877] #(540-625 nm)
    plt.title('Sum of all wavelengths')
    if overwrite == True:
        plt.savefig(fig_had_reco_path + '_GRAY_IMAGE_' + name + '.png')
    plt.show()

    ####################### RGB view ########################
    print('Beging RGB conversion ...')
    image_arr = plot_spec_to_rgb_image(GT, wavelengths)
    print('RGB convertion finished')
    # plt.figure()
    plt.imshow(image_arr) #, extent=[0, 10.5, 0, 10.5])
    # plt.xlabel('X (mm)')
    # plt.ylabel('Y (mm)')
    if overwrite == True:
        plt.savefig(fig_had_reco_path + '_RGB_IMAGE_' + name + '.png')
    plt.show()
    ####################### spectral view ###################
    GT50 = GT[round(size_x/4):round(size_x*3/4), round(size_y/4):round(size_y*3/4), :]
    GT25 = GT[round(size_x*3/8):round(size_x*5/8), round(size_y*3/8):round(size_y*5/8), :]
    # plt.figure()
    plt.plot(wavelengths, np.mean(np.mean(GT25,axis=1),axis=0))
    plt.plot(wavelengths, np.mean(np.mean(GT50,axis=1),axis=0))
    plt.plot(wavelengths, np.mean(np.mean(GT,axis=1),axis=0))
    plt.grid()
    plt.title("% of region from the center of the image")
    plt.legend(['25%', '50%', '100%'])
    plt.xlabel(r'$\lambda$ (nm)')
    if overwrite == True:
        plt.savefig(fig_had_reco_path + '_SPECTRA_PLOT_' + name + '.png')
    plt.show()


def plot_reco_with_NN(acquisition_parameters, spectral_data, model, device, network_param, all_path, cov_path, iLc: int = 0):
    wavelengths = acquisition_parameters.wavelengths_Lc(iLc)   # wavelength vector of the central wavelength Lc[iLc]
    from spas.reconstruction_nn import reorder_subsample, reconstruct   # imported here, it loads the SPC2D modules

    reorder_spectral_data = reorder_subsample(spectral_data.T, acquisition_parameters, network_param, cov_path)
    reco = reconstruct(model, device, reorder_spectral_data[:, np.newaxis, :]) # Reconstruction # add a dimension for the spyrit V3 new dim = [2048, 1 , 8192]
    reco = reco.T
    reco = np.rot90(reco, 3, axes=(0,1))

    nn_reco_path = all_path.nn_reco_path
    fig_nn_reco_path = all_path.fig_nn_reco_path
    
    if not os.path.exists(nn_reco_path):
        np.savez_compressed(nn_reco_path, reco)

    ############### spatial view, wavelength bin #############
    meas_bin, wavelengths_bin, _ = spectral_binning(reorder_spectral_data, wavelengths, 530, 730, 8)
    rec = reconstruct(model, device, meas_bin[:, np.newaxis, :]) # add a dimension for the spyrit V3 new dim = [8, 1 , 8192]
    rec = np.rot90(rec, 2, axes=(1,2))
    
    # plt.figure()
    plot_color(rec, wavelengths_bin)
    plt.savefig(fig_nn_reco_path + '_BIN_IMAGE_nn_reco.png')
    plt.show() 
    
    ############### spatial view, one wavelength #############
    meas_bin_1w, wavelengths_bin, _ = spectral_slicing(reorder_spectral_data, wavelengths, 530, 730, 8)
    rec = reconstruct(model, device, meas_bin_1w[:, np.newaxis, :]) # Reconstruction
    rec = np.rot90(rec, 2, axes=(1,2))
    
    # plt.figure()
    plot_color(rec, wavelengths_bin)
    plt.savefig(fig_nn_reco_path + '_SLICE_IMAGE_nn_reco.png')
    plt.show()
        
    ############### spatial view, wavelength sum #############
    sum_wave = np.zeros((1, reorder_spectral_data.shape[1]))
    moy = np.sum(reorder_spectral_data, axis=0)
    sum_wave[0, :] = moy
    rec_sum = reconstruct(model, device, sum_wave[:, np.newaxis, :])
    rec_sum = rec_sum[0, :, :]
    rec_sum = np.rot90(rec_sum, 2) 
                 
    # plt.figure()
    plt.imshow(rec_sum)#[:,:,193:877] #(540-625 nm)
    plt.title('Sum of all wavelengths')
    plt.savefig(fig_nn_reco_path + '_GRAY_IMAGE_nn_reco.png')
    plt.show()

    ####################### RGB view ########################
    print('Beging RGB convertion ...')
    image_arr = plot_spec_to_rgb_image(reco, wavelengths)
    image_arr = image_arr[:,::-1,:]
    image_arr = np.rot90(image_arr, 2)
    print('RGB convertion finished')
    plt.figure()
    plt.imshow(image_arr)
    plt.savefig(fig_nn_reco_path + '_RGB_IMAGE_nn_reco.png')
    plt.show()
    ####################### spectral view ###################
    size_x = reco.shape[0]
    size_y = reco.shape[1]
    GT50 = reco[round(size_x/4):round(size_x*3/4), round(size_y/4):round(size_y*3/4), :]
    GT25 = reco[round(size_x*3/8):round(size_x*5/8), round(size_y*3/8):round(size_y*5/8), :]
    plt.figure()
    plt.plot(wavelengths, np.mean(np.mean(GT25,axis=1),axis=0))
    plt.plot(wavelengths, np.mean(np.mean(GT50,axis=1),axis=0))
    plt.plot(wavelengths, np.mean(np.mean(reco,axis=1),axis=0))
    plt.grid()
    plt.title("% of region from the center of the image")
    plt.legend(['25%', '50%', '100%'])
    plt.xlabel(r'$\lambda$ (nm)')
    plt.savefig(fig_nn_reco_path + '_SPECTRA_PLOT_nn_reco.png')
    plt.show()
    
    
def plot_spatial_acqui(acquisition_parameters, spatial_acqui, all_path, med_filt: bool = True):
    """
    plot the spatial arm acquisition

    Parameters
    ----------
    acquisition_parameters : object
        metadata of the acquisition.
    spatial_acqui : numpy array
        DESCRIPTION.
    all_path : object
        all the path.
    med_filt : bool, default is TRue.
        apply a median filter on the data to take of spike, hot point.

    Returns
    -------
    None.

    """
    
    ######################### 2d median filter ################################
    if med_filt:
        spatial_acqui = signal.medfilt2d(spatial_acqui, kernel_size = 3)
    
    fig_spatial_path = all_path.fig_spatial_path
    
    plt.figure()
    plt.imshow(spatial_acqui)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.colorbar()
    plt.title('spatial view')
    plt.savefig(fig_spatial_path + '_view.png')
    plt.show()
    
    

def plot_acqui(had_reco_all, spatial_acqui, acquisition_params, all_path, name: str = 'had_reco',
               iNR: int = 0, iLc: int = 0, plot_spatial: bool = True, save_npz: bool = True):
    """Figures of all the reconstructed acquisitions (plot_reco_without_NN) and of the spatial arm, in the overview folder.

    Parameters
    ----------
    had_reco_all : np.ndarray
        (slit, x, lambda) followed by the dimensions (Nz, Lc, NA) of the acquisition, of size 1 or removed (np.squeeze),
        as returned by live_hadamard_reco : (slit, x, lambda), (..., Nz), (..., Lc), (..., Nz, Lc), (..., Nz, Lc, NA).
        A single cube of an acquisition with several Nz / Lc (had_exp_reco) is the acquisition (Nz[iNR], Lc[iLc]).
    spatial_acqui : np.ndarray
        images of the spatial arm (rows, cols) or (rows, cols, Nz) (spatial_reco), None : no spatial figure.
    name : str
        end of the file names : 'had_reco', 'had_exp_reco', ... (the figures of another reconstruction are not overwritten).
    iNR, iLc : int
        index of Nz and Lc of had_reco_all when it is a single cube (or the cubes of one Lc / one Nz only).
    plot_spatial : bool
        plot the images of the spatial arm.
    save_npz : bool
        save had_reco_all (all the dimensions) in <data folder>/<name>.npz if this file does not exist.

    The figures are named spectral_<type>_<name>.png for a single acquisition (one Nz, one Lc), else
    spectral_Ny_<Nz>mm_Lc_<Lc>nm[_NA_<k>]_<type>_<name>.png, and spatial_arm_[Ny_<Nz>mm_]view.png.
    """
    Lc = acquisition_params.Lc
    Nz = np.atleast_1d(acquisition_params.Nz)
    NR, NLc, NA = len(Nz), len(Lc), max(int(acquisition_params.NAverages or 1), 1)

    cube = np.asarray(had_reco_all)
    (S, X, L) = cube.shape[:3]
    n_cubes = cube.size // (S * X * L)
    # dimensions of the cube -> (slit, x, lambda, Nz, Lc, NA) : the squeezed dimensions are of size 1, the order is kept
    if n_cubes == NR * NLc * NA:
        (list_NR, list_Lc, n_NA) = (range(NR), range(NLc), NA)
    elif n_cubes == NR * NLc:
        (list_NR, list_Lc, n_NA) = (range(NR), range(NLc), 1)
    elif n_cubes == NR:
        (list_NR, list_Lc, n_NA) = (range(NR), [iLc], 1)
    elif n_cubes == NLc:
        (list_NR, list_Lc, n_NA) = ([iNR], range(NLc), 1)
    elif n_cubes == 1:
        (list_NR, list_Lc, n_NA) = ([iNR], [iLc], 1)
    else:
        raise ValueError('plot_acqui : had_reco_all ' + str(cube.shape) + ' does not match Nz (' + str(NR) + '), Lc (' +
                         str(NLc) + ') and NA (' + str(NA) + ')')
    cube = cube.reshape(S, X, L, len(list_NR), len(list_Lc), n_NA)

    if save_npz:
        npz_path = os.path.join(os.path.dirname(all_path.had_reco_path), name + '.npz')
        if not os.path.exists(npz_path):
            np.savez_compressed(npz_path, np.asarray(had_reco_all, dtype = np.float32))

    path_spec_temp = all_path.fig_had_reco_path
    single = (NR == 1 and NLc == 1 and n_NA == 1)
    try:
        for (k, iR) in enumerate(list_NR):
            for (l, iL) in enumerate(list_Lc):
                for iA in range(n_NA):
                    add_info_path = '' if single else ('_Ny_' + Nz_str(Nz[iR]) + 'mm_Lc_' + str(Lc[iL][0]) + 'nm' +
                                                       ('_NA_' + str(iA) if n_NA > 1 else ''))
                    all_path.fig_had_reco_path = path_spec_temp + add_info_path
                    plot_reco_without_NN(acquisition_params, cube[:, :, :, k, l, iA], all_path, iLc = iL,
                                         name = name, save_npz = False)
    finally:
        all_path.fig_had_reco_path = path_spec_temp

    if plot_spatial and spatial_acqui is not None:
        path_spat_temp = all_path.fig_spatial_path
        spat = np.asarray(spatial_acqui)
        spat = spat.reshape(spat.shape[0], spat.shape[1], -1)   # (rows, cols, Nz)
        list_spat = range(NR) if spat.shape[2] == NR else [iNR] * spat.shape[2]
        try:
            for (k, iR) in enumerate(list_spat):
                all_path.fig_spatial_path = path_spat_temp + ('' if NR == 1 else '_Ny_' + Nz_str(Nz[iR]) + 'mm')
                plot_spatial_acqui(acquisition_params, spat[:, :, k], all_path)
        finally:
            all_path.fig_spatial_path = path_spat_temp

    
def _prepare_3D(had_reco_all, spatial_acqui, acquisition_params, fov_slit_mm, fov_x_mm, px_spat_um, Lc_colors,
                lambda_range, smooth, gamma_spat, register):
    """Common part of plot_3D : spectral images v (slit, x, Nz, Lc) in [0, 1], colors of the Lc, spatial images in [0, 1],
    position (y0, x0) in mm of the cube on the spatial images (cross-correlation or centered)."""
    from scipy.ndimage import gaussian_filter, zoom

    Lc = acquisition_params.Lc
    Nz = np.atleast_1d(np.asarray(acquisition_params.Nz, dtype = float))
    NR, NLc, NA = len(Nz), len(Lc), max(int(acquisition_params.NAverages or 1), 1)

    # --- hyperspectral cubes -> (slit, x, lambda, Nz, Lc), mean over NA
    cube = np.asarray(had_reco_all, dtype = float)
    (S, X, L) = cube.shape[:3]
    n_cubes = cube.size // (S * X * L)
    if n_cubes == NR * NLc * NA:
        cube = cube.reshape(S, X, L, NR, NLc, NA).mean(axis = 5)
    elif n_cubes == NR * NLc:
        cube = cube.reshape(S, X, L, NR, NLc)
    else:
        raise ValueError('plot_3D : had_reco_all ' + str(cube.shape) + ' does not match Nz (' + str(NR) + '), Lc (' + str(NLc) + ')' +
                         ' and NA (' + str(NA) + ')')
    py, px = fov_slit_mm / S, fov_x_mm / X   # (mm) pixel of the cube

    # --- spectral images : sum over lambda, smoothed, normalized per Lc -> v (slit, x, Nz, Lc) in [0, 1]
    default_colors = {525: (0, 1, 0), 611: (1, 0, 0)}
    others = [(0.2, 0.4, 1), (1, 0, 1), (0, 1, 1), (1, 1, 0)]
    colors = []
    v = np.zeros((S, X, NR, NLc))
    for iL in range(NLc):
        Lc_nm = Lc[iL][0]
        c = (default_colors if Lc_colors is None else Lc_colors).get(Lc_nm)
        colors.append(np.array(c if c is not None else others[iL % len(others)], dtype = float))
        sel = slice(None)
        if lambda_range is not None and Lc_nm in lambda_range:
            lam = acquisition_params.wavelengths_Lc(iL)
            sel = (lam >= lambda_range[Lc_nm][0]) & (lam <= lambda_range[Lc_nm][1])
        img = cube[:, :, sel, :, iL].sum(axis = 2)   # (slit, x, Nz)
        if smooth > 0:
            img = gaussian_filter(img, sigma = (smooth, smooth, 0))
        bg, top = np.median(img), np.percentile(img, 99.9)
        v[:, :, :, iL] = np.clip((img - bg) / (top - bg), 0, 1)

    # --- spatial images : (rows, cols, Nz) in [0, 1], gamma
    spat, ps = None, px_spat_um / 1000   # (mm) pixel of the spatial camera
    if spatial_acqui is not None:
        spat = np.asarray(spatial_acqui, dtype = float)
        spat = spat.reshape(spat.shape[0], spat.shape[1], -1)
        if spat.shape[2] != NR:
            print('Warning, ' + str(spat.shape[2]) + ' spatial images for ' + str(NR) + ' positions Nz : first image at all the Nz')
            spat = np.repeat(spat[:, :, :1], NR, axis = 2)
        lo, hi = np.percentile(spat, 1), np.percentile(spat, 99.9)
        spat = np.clip((spat - lo) / (hi - lo), 0, 1) ** gamma_spat

    # --- position of the cubes on the spatial images (mm) : cross-correlation of the sums, otherwise centered
    y0, x0 = 0.0, 0.0
    if spat is not None:
        y0, x0 = (spat.shape[0] * ps - S * py) / 2, (spat.shape[1] * ps - X * px) / 2
        if register:
            ref = zoom(spat.sum(axis = 2), (ps / py, ps / px), order = 1)   # spatial sum on the grid of the cube
            ref = ref - gaussian_filter(ref, 10)                             # background (stray light) removed
            tpl = v.sum(axis = (2, 3))
            tpl = tpl - tpl.mean()
            shape = (ref.shape[0] + S, ref.shape[1] + X)
            corr = np.real(np.fft.ifft2(np.fft.fft2(ref - ref.mean(), shape) * np.conj(np.fft.fft2(tpl, shape))))
            dy, dx = np.unravel_index(np.argmax(corr), corr.shape)
            dy, dx = (dy - shape[0] if dy > shape[0] - S else dy), (dx - shape[1] if dx > shape[1] - X else dx)
            print('plot_3D : cube placed by cross-correlation at y = ' + str(round(dy * py, 3)) + ' mm, x = ' + str(round(dx * px, 3)) +
                  ' mm of the spatial image (centered : ' + str(round(y0, 3)) + ', ' + str(round(x0, 3)) + ' mm)')
            y0, x0 = dy * py, dx * px

    lc_txt = ', '.join(str(Lc[iL][0]) + ' nm ' + {(0, 1, 0): 'green', (1, 0, 0): 'red'}.get(tuple(colors[iL]), str(tuple(colors[iL])))
                       for iL in range(NLc))
    return {'v': v, 'colors': colors, 'spat': spat, 'ps': ps, 'py': py, 'px': px, 'y0': y0, 'x0': x0, 'Nz': Nz, 'Lc': Lc,
            'lc_txt': lc_txt}


def plot_3D(had_reco_all, spatial_acqui, acquisition_params, all_path = None, name: str = 'had_exp_reco',
            engine: str = 'plotly', z_scale: float = 2, thickness_mm: float = 0.145, register: bool = True,
            open_browser: bool = True, save_fig: bool = True,
            spec_fov_slit_mm: float = 2.98, spec_fov_x_mm: float = 2.27, spec_colors: dict = None, spec_lambda_range: dict = None,
            spec_smooth: float = 1.0, spec_threshold: float = 0.15, spec_min_px: int = 3, spec_marker: float = 4,
            spec_marker_size: float = 12,
            spat_px_um: float = 1.46, spat_3D: bool = True, spat_threshold: float = 0.15, spat_min_px: int = 12,
            spat_marker: float = 3, spat_crop: bool = True, spat_floor: bool = False, spat_gamma: float = 1.0,
            spat_bin: int = None, spat_alpha: float = 0.5):
    """3D view of a 3D acquisition (several positions Nz of the PI stage), rotated with the mouse.

    The hyperspectral cubes are summed over lambda, one color per Lc (525 nm green, 611 nm red), and placed on the
    images of the spatial camera by cross-correlation of the sums (register = True), otherwise centered.
    Parameters spec_... : spectral arm (hyperspectral cubes) only ; spat_... : spatial arm (spatial camera) only ;
    the others : both.

    engine = 'plotly' (default) : interactive figure in the web browser, saved in all_path.overview_path/3D_<name>.html
      (opened again with any browser, without Python). Each position Nz is a slab of points at its height, of the
      thickness of the light sheet (thickness_mm) : the pixels
      of the spatial camera (white) and of the cubes (green, red) above the thresholds, brightness = intensity.
      The spatial and spectral arms are at the same x, y, z. Images of the spatial camera : the background common to all
      the Nz (stray light) and the slow background (> 0.15 mm) are removed. Isolated pixels (noise) are removed.
      Click on the legend to hide / show the spatial, 525 nm or 611 nm layers ; double click to show one only.
    engine = 'matplotlib' : three figures (spatial planes at each Nz, spectral voxels, fusion) with 2D projections,
      rotated with the mouse with %matplotlib qt, saved in png (3D_spatial.png, 3D_<name>.png, 3D_fused_<name>.png).

    Parameters
    ----------
    had_reco_all : np.ndarray
        (slit, x, lambda) followed by (Nz, Lc, NA), squeezed or not (live_hadamard_reco, had_exp_reco). NA : mean.
    spatial_acqui : np.ndarray
        images of the spatial camera (rows, cols) or (rows, cols, Nz) (spatial_reco), None : spectral arm only.
    acquisition_params : AcquisitionParameters
        Nz, Lc, NAverages, wavelengths_Lc.
    all_path : optional
        the figures are saved in all_path.overview_path.
    name : str
        reconstruction in the file names : 'had_reco', 'had_exp_reco'.
    engine : str
        'plotly' or 'matplotlib'.
    z_scale : float
        exaggeration of z in the 3D views (the Nz span ~0.3 mm for a field of view of 3 mm) : axis labels in true mm.
    thickness_mm : float
        plotly : (mm) thickness of the light sheet : each layer is a slab of this thickness centered on its Nz (145 µm
        for a step of 150 µm : the slabs almost touch, gap of 5 µm). 0 : flat layers.
    register : bool
        cubes placed on the spatial images by cross-correlation, False : centered.
    open_browser : bool
        plotly : open the html file in the web browser.
    save_fig : bool
        save the figures in all_path.overview_path (plotly : html always written, in the temporary folder without all_path).

    spec_fov_slit_mm, spec_fov_x_mm : float
        (mm) field of view of the cube along the slit (light-sheet propagation, rows) and along the DMD patterns (columns) :
        2.98 and 2.27 mm (report result/spatial_sampling 03/12). Pixel = field of view / number of pixels.
    spec_colors : dict, optional
        {Lc (nm) : (r, g, b)}. None : 525 nm green, 611 nm red, other Lc blue / magenta / cyan / yellow.
    spec_lambda_range : dict, optional
        {Lc (nm) : (lambda_min, lambda_max)} : band summed for each Lc (nm). None : all the channels.
    spec_smooth : float
        (pixels) gaussian filter of each spectral image (slit, x), 0 : none (the reconstructions are noisy).
    spec_threshold : float
        pixels of the cubes plotted above spec_threshold (normalized intensity, 0 : median, 1 : 99.9 percentile of each Lc).
        matplotlib : 0.3 is better.
    spec_min_px : int
        plotly : groups of less than spec_min_px pixels of the cubes above spec_threshold (noise) are removed, in each layer.
    spec_marker : float
        plotly : size of the points of the cubes (screen pixels).
    spec_marker_size : float
        matplotlib : size of the voxels of the cubes (points^2).

    spat_px_um : float
        (µm) pixel of the spatial camera in the sample.
    spat_3D : bool
        plotly : layers of the spatial camera (white).
    spat_threshold, spat_min_px, spat_marker :
        plotly : same as spec_threshold, spec_min_px and spec_marker for the spatial camera (normalized on the 99.5 percentile).
    spat_crop : bool
        plotly : spatial camera inside the field of view of the cubes only.
    spat_floor : bool
        plotly : sum of the spatial images as the floor of the view.
    spat_gamma : float
        gamma of the spatial images (< 1 : dim structures enhanced).
    spat_bin : int, optional
        binning of the spatial images. None : 8 (plotly, 256 pixels of 12 µm), 16 (matplotlib, the rotation stays fluid).
    spat_alpha : float
        matplotlib : opacity of the spatial planes in the fused view.

    Returns
    -------
    plotly : the plotly figure ; matplotlib : list of the matplotlib figures.
    """
    d = _prepare_3D(had_reco_all, spatial_acqui, acquisition_params, spec_fov_slit_mm, spec_fov_x_mm, spat_px_um, spec_colors,
                    spec_lambda_range, spec_smooth, spat_gamma, register)
    if engine == 'plotly':
        return _plot_3D_plotly(d, all_path, name, spec_threshold, spec_min_px, spec_marker, spat_3D, spat_threshold, spat_min_px,
                               spat_marker, spat_crop, spat_floor, 8 if spat_bin is None else spat_bin, z_scale,
                               thickness_mm, open_browser, save_fig)
    if engine == 'matplotlib':
        return _plot_3D_matplotlib(d, all_path, name, spec_threshold, 16 if spat_bin is None else spat_bin, z_scale,
                                   spec_marker_size, spat_alpha, save_fig)
    raise ValueError("plot_3D : engine 'plotly' or 'matplotlib'")


def _plot_3D_plotly(d, all_path, name, threshold, min_px, marker, spatial_3D, spat_threshold, spat_min_px, spat_marker,
                    spat_crop, spatial_floor, spat_bin, z_scale, thickness_mm, open_browser, save_fig):
    """plot_3D with plotly : one layer of points per Nz (spatial camera and each Lc), html file opened in the browser."""
    import tempfile
    import webbrowser
    import plotly.graph_objects as go
    from scipy.ndimage import gaussian_filter, label

    v, colors, spat, ps, py, px, y0, x0, Nz = (d[k] for k in ('v', 'colors', 'spat', 'ps', 'py', 'px', 'y0', 'x0', 'Nz'))
    (S, X, NR, NLc) = v.shape

    def points(ys, xs, img, color, lab, thr, n_min, size, step):
        """Pixels of img (rows, cols, Nz) above thr, in groups of n_min pixels at least, at the height of their Nz,
        repeated every step (mm) over the thickness of the light sheet : each layer is a slab of thickness_mm."""
        mask = img > thr
        for k in range(mask.shape[2]):   # isolated pixels (noise) removed
            groups, _ = label(mask[:, :, k])
            mask[:, :, k] &= (np.bincount(groups.ravel()) >= n_min)[groups]
        iy, ix, iz = np.nonzero(mask)
        if len(iy) == 0:
            print('plot_3D : nothing above threshold ' + str(thr) + ' for ' + lab)
            return None
        rgb = ['rgb(%d,%d,%d)' % tuple(255 * c * (0.25 + 0.75 * a) for c in color) for a in img[iy, ix, iz]]   # brightness = intensity
        n_sub = max(int(np.ceil(thickness_mm / step)), 1)
        dz_sub = (np.arange(n_sub) - (n_sub - 1) / 2) * thickness_mm / n_sub   # heights in the slab, centered on Nz
        return go.Scatter3d(x = np.tile(xs[ix], n_sub).astype(np.float32), y = np.tile(ys[iy], n_sub).astype(np.float32),
                            z = (Nz[iz][None, :] + dz_sub[:, None]).ravel().astype(np.float32),
                            mode = 'markers', name = lab, hoverinfo = 'skip',
                            marker = dict(size = size, color = rgb * n_sub, symbol = 'square', line = dict(width = 0)))

    traces = []
    if spat is not None:
        b = max(int(spat_bin), 1)
        h, w = spat.shape[0] // b * b, spat.shape[1] // b * b
        ysp, xsp = (np.arange(h // b) + 0.5) * b * ps, (np.arange(w // b) + 0.5) * b * ps
    if spat is not None and spatial_3D:   # spatial camera : one layer per Nz
        small = spat[:h, :w].reshape(h // b, b, w // b, b, NR).mean(axis = (1, 3))   # (rows, cols, Nz)
        if NR > 1:
            small = small - small.min(axis = 2, keepdims = True)   # background common to all the Nz (stray light) removed
        small = small - gaussian_filter(small, sigma = (0.15 / (b * ps), 0.15 / (b * ps), 0))   # slow background removed
        if spat_crop:   # field of view of the cubes only
            small[(ysp < y0) | (ysp > y0 + S * py)] = 0
            small[:, (xsp < x0) | (xsp > x0 + X * px)] = 0
        bg, top = np.median(small), np.percentile(small, 99.5)
        tr = points(ysp, xsp, np.clip((small - bg) / (top - bg), 0, 1), (1, 1, 1), 'spatial', spat_threshold, spat_min_px, spat_marker,
                    b * ps)
        if tr is not None:
            traces.append(tr)
    ys, xs = y0 + (np.arange(S) + 0.5) * py, x0 + (np.arange(X) + 0.5) * px
    for iL in range(NLc):   # cubes : one color per Lc
        tr = points(ys, xs, v[..., iL], colors[iL], str(d['Lc'][iL][0]) + ' nm', threshold, min_px, marker, min(py, px))
        if tr is not None:
            traces.append(tr)

    dz = max(np.ptp(Nz), 0.1) * 0.25
    z_range = [Nz.min() - thickness_mm / 2 - dz / 2, Nz.max() + thickness_mm / 2 + dz / 2]
    if spat is not None and spatial_floor:   # sum of the spatial images as the floor
        img = spat[:h, :w].sum(axis = 2).reshape(h // b, b, w // b, b).mean(axis = (1, 3))
        traces.append(go.Surface(x = xsp, y = ysp, z = np.full(img.shape, z_range[0] + 0.2 * dz), surfacecolor = img / img.max(),
                                 colorscale = 'gray', cmin = 0, cmax = 1, showscale = False, opacity = 1, name = 'spatial (sum)',
                                 showlegend = True, lighting = dict(ambient = 1, diffuse = 0, specular = 0), hoverinfo = 'skip'))
    if spat is not None:   # field of view of the spatial camera
        x_range, y_range = [0, spat.shape[1] * ps], [spat.shape[0] * ps, 0]
    else:
        x_range, y_range = [x0, x0 + X * px], [y0 + S * py, y0]

    scale = max(abs(x_range[1] - x_range[0]), abs(y_range[1] - y_range[0]))
    fig = go.Figure(traces)
    fig.update_layout(title = name + ' summed over lambda : ' + d['lc_txt'] + ', spatial camera white (z x ' + str(z_scale) + ')',
                      template = 'plotly_dark', paper_bgcolor = 'black', legend = dict(itemsizing = 'constant'),
                      margin = dict(l = 0, r = 0, t = 40, b = 0),
                      scene = dict(xaxis = dict(title = 'x (mm)', range = x_range, backgroundcolor = 'black'),
                                   yaxis = dict(title = 'y : propagation (mm)', range = y_range, backgroundcolor = 'black'),
                                   zaxis = dict(title = 'Nz (mm)', range = z_range, tickvals = list(Nz), backgroundcolor = 'black'),
                                   aspectmode = 'manual',
                                   aspectratio = dict(x = abs(x_range[1] - x_range[0]) / scale, y = abs(y_range[1] - y_range[0]) / scale,
                                                      z = (z_range[1] - z_range[0]) * z_scale / scale),
                                   camera = dict(eye = dict(x = 0.4, y = 0.9, z = 1.3))))

    if save_fig and all_path is not None:
        html = os.path.join(all_path.overview_path, '3D_' + name + '.html')
    else:
        html = os.path.join(tempfile.gettempdir(), '3D_' + name + '.html')
    fig.write_html(html, include_plotlyjs = True)   # plotly.js in the file : opened without internet
    print('plot_3D : ' + html)
    if open_browser:
        webbrowser.open('file:///' + os.path.abspath(html).replace('\\', '/'))
    return fig


def _plot_3D_matplotlib(d, all_path, name, threshold, spat_bin, z_scale, marker_size, alpha_planes, save_fig):
    """plot_3D with matplotlib : spatial planes, spectral voxels, fusion, with 2D projections."""
    from matplotlib import cm

    v, colors, spat, ps, py, px, y0, x0, Nz = (d[k] for k in ('v', 'colors', 'spat', 'ps', 'py', 'px', 'y0', 'x0', 'Nz'))
    (S, X, NR, NLc) = v.shape
    lc_txt = d['lc_txt']

    # --- voxels of the spectral arm : color = sum of the colors of the Lc weighted by v, alpha = max of v
    ys, xs = y0 + (np.arange(S) + 0.5) * py, x0 + (np.arange(X) + 0.5) * px
    vmax = v.max(axis = 3)                     # (slit, x, Nz)
    iy, ix, iz = np.nonzero(vmax > threshold)
    rgb = np.clip(np.einsum('sxzl,lc->sxzc', v, np.array(colors)) / np.maximum(vmax, 1e-9)[..., None], 0, 1)
    rgba = np.concatenate([rgb[iy, ix, iz], vmax[iy, ix, iz, None]], axis = 1)
    print('plot_3D : ' + str(len(iy)) + ' voxels above threshold ' + str(threshold))
    proj = np.clip(np.einsum('sxl,lc->sxc', v.max(axis = 2), np.array(colors)), 0, 1)   # maximum projection along z, RGB

    def axes_3D(fig, title):
        ax = fig.add_subplot(1, 2, 1, projection = '3d', computed_zorder = False)
        ax.set_title(title)
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y : propagation (mm)')
        ax.set_zlabel('Nz (mm)')
        ax.set_zticks(Nz)
        return ax

    def limits(ax):
        if spat is not None:
            ax.set_xlim(0, spat.shape[1] * ps)
            ax.set_ylim(spat.shape[0] * ps, 0)   # rows downwards, as on the 2D images
        else:
            ax.set_xlim(xs[0] - px / 2, xs[-1] + px / 2)
            ax.set_ylim(ys[-1] + py / 2, ys[0] - py / 2)
        dz = max(np.ptp(Nz), 0.05)
        ax.set_zlim(Nz.min() - 0.05 * dz, Nz.max() + 0.05 * dz)
        (x1, x2), (y1, y2) = ax.get_xlim(), ax.get_ylim()
        ax.set_box_aspect((abs(x2 - x1), abs(y2 - y1), dz * 1.1 * z_scale))

    def planes(ax, alpha):
        b = max(int(spat_bin), 1)
        h, w = spat.shape[0] // b * b, spat.shape[1] // b * b
        small = spat[:h, :w].reshape(h // b, b, w // b, b, NR).mean(axis = (1, 3))
        yy, xx = np.meshgrid((np.arange(h // b) + 0.5) * b * ps, (np.arange(w // b) + 0.5) * b * ps, indexing = 'ij')
        for k in range(NR):
            ax.plot_surface(xx, yy, np.full_like(xx, Nz[k]), facecolors = cm.gray(small[:, :, k]), rstride = 1, cstride = 1,
                            shade = False, linewidth = 0, edgecolor = 'none', antialiased = False, alpha = alpha, zorder = 1)

    def voxels(ax):
        ax.scatter(xs[ix], ys[iy], Nz[iz], c = rgba, s = marker_size, marker = 's', linewidths = 0, depthshade = False, zorder = 2)

    figs, files = [], []
    if spat is not None:   # 1. spatial arm
        total = spat.sum(axis = 2)
        fig = plt.figure(figsize = (14, 7))
        ax = axes_3D(fig, 'spatial arm : images at each Nz')
        planes(ax, 1)
        limits(ax)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.imshow(total / total.max(), cmap = 'gray', extent = (0, spat.shape[1] * ps, spat.shape[0] * ps, 0))
        ax2.set_title('sum of the ' + str(NR) + ' spatial images')
        ax2.set_xlabel('x (mm)')
        ax2.set_ylabel('y : propagation (mm)')
        figs.append(fig)
        files.append('3D_spatial.png')

    fig = plt.figure(figsize = (14, 7))   # 2. spectral arm
    ax = axes_3D(fig, name + ' summed over lambda : ' + lc_txt)
    voxels(ax)
    limits(ax)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(proj, extent = (x0, x0 + X * px, y0 + S * py, y0))
    ax2.set_title('maximum projection along z : ' + lc_txt)
    ax2.set_xlabel('x (mm)')
    ax2.set_ylabel('y : propagation (mm)')
    figs.append(fig)
    files.append('3D_' + name + '.png')

    if spat is not None:   # 3. fusion
        fig = plt.figure(figsize = (14, 7))
        ax = axes_3D(fig, 'fusion : spatial arm (gray) + ' + lc_txt)
        planes(ax, alpha_planes)
        voxels(ax)
        limits(ax)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.imshow(total / total.max(), cmap = 'gray', extent = (0, spat.shape[1] * ps, spat.shape[0] * ps, 0))
        ax2.imshow(np.concatenate([proj, proj.max(axis = 2, keepdims = True)], axis = 2), extent = (x0, x0 + X * px, y0 + S * py, y0))
        ax2.add_patch(plt.Rectangle((x0, y0), X * px, S * py, fill = False, edgecolor = 'w', linestyle = '--', linewidth = 0.8))
        ax2.set_xlim(0, spat.shape[1] * ps)
        ax2.set_ylim(spat.shape[0] * ps, 0)
        ax2.set_title('fusion : sum of the spatial images + maximum projection')
        ax2.set_xlabel('x (mm)')
        ax2.set_ylabel('y : propagation (mm)')
        figs.append(fig)
        files.append('3D_fused_' + name + '.png')

    for (fig, file) in zip(figs, files):
        fig.tight_layout()
        fig.subplots_adjust(wspace = 0.35)   # z label of the 3D view not over the 2D image
        if save_fig and all_path is not None:
            fig.savefig(os.path.join(all_path.overview_path, file), dpi = 200, bbox_inches = 'tight')
    if 'inline' in plt.get_backend().lower():
        print('plot_3D : inline backend, the 3D views cannot be rotated : run %matplotlib qt before (%matplotlib inline to come back)')
    plt.show()
    return figs


_OVL_NH, _OVL_NA = 33, 20   # overlap layer of plot_fusion_2D : levels of the color mixing (hue) and of the opacity


# html of plot_fusion_2D : after each click on the legend, an overlap layer (meta.overlap = [legend group 1, legend group 2])
# is shown only if its 2 Lc are shown, otherwise only the color of the Lc left is seen
_OVERLAP_JS = '''
var gd = document.getElementById('{plot_id}');
function syncOverlap() {
    var shown = {};
    gd.data.forEach(function (t) {
        if (!(t.meta && t.meta.overlap) && t.legendgroup && !(t.legendgroup in shown))
            shown[t.legendgroup] = (t.visible === undefined || t.visible === true);
    });
    var idx = [], vis = [];
    gd.data.forEach(function (t, i) {
        if (t.meta && t.meta.overlap) {
            var v = !!(shown[t.meta.overlap[0]] && shown[t.meta.overlap[1]]);
            if (v !== (t.visible === undefined || t.visible === true)) { idx.push(i); vis.push(v); }
        }
    });
    if (idx.length) Plotly.restyle(gd, {visible: vis}, idx);
}
gd.on('plotly_restyle', syncOverlap);
'''


def _overlap_colorscale(c1, c2):
    """Discrete plotly colorscale of the overlap layer : value = ih * _OVL_NA + ia, ih : mixing f = w2 / (w1 + w2) from c1 (0) to
    c2 (1), additive mixing c1 * (1 - f) + c2 * f brought to the full brightness (green + red : yellow at f = 0.5, orange at 2/3),
    ia : opacity from 0 to 1."""
    n = _OVL_NH * _OVL_NA
    scale = []
    for ih in range(_OVL_NH):
        f = ih / (_OVL_NH - 1)
        c = np.asarray(c1, dtype = float) * (1 - f) + np.asarray(c2, dtype = float) * f
        c = c / max(c.max(), 1e-6)
        r, g, b = (int(round(255 * k)) for k in c)
        for ia in range(_OVL_NA):
            k = ih * _OVL_NA + ia
            col = 'rgba(%d,%d,%d,%.3f)' % (r, g, b, (ia + 0.5) / _OVL_NA)
            scale += [[k / n, col], [(k + 1) / n, col]]
    return scale


def _overlap_layer(I1, I2, thr, opacity):
    """Overlap layer of 2 spectral images in [0, 1] : value of _overlap_colorscale where both are above thr (NaN elsewhere :
    transparent), opacity of the two layers stacked 1 - (1 - a1) (1 - a2) ; customdata : the 2 intensities (hover)."""
    w1 = np.clip((I1 - thr) / (1 - thr), 0, 1)   # weights as the alpha of the Lc layers : 0 at thr, 1 at the maximum
    w2 = np.clip((I2 - thr) / (1 - thr), 0, 1)
    both = (w1 > 0) & (w2 > 0)
    f = w2 / np.where(both, w1 + w2, 1)
    alpha = 1 - (1 - opacity * w1) * (1 - opacity * w2)
    ih = np.clip(np.round(f * (_OVL_NH - 1)), 0, _OVL_NH - 1)
    ia = np.clip(np.floor(alpha * _OVL_NA), 0, _OVL_NA - 1)
    z = np.where(both, ih * _OVL_NA + ia + 0.5, np.nan).astype(np.float32)
    return z, np.stack([I1, I2], axis = -1).astype(np.float32)


def plot_fusion_2D(had_reco_all, spatial_acqui, acquisition_params, all_path = None, name: str = 'had_exp_reco',
                   register: bool = True, n_cols: int = 4, open_browser: bool = True, save_fig: bool = True,
                   spec_fov_slit_mm: float = 2.98, spec_fov_x_mm: float = 2.27, spec_colors: dict = None,
                   spec_lambda_range: dict = None, spec_smooth: float = 1.0, spec_threshold: float = 0.1,
                   spec_opacity: float = 0.9, spec_overlap: bool = True, spat_px_um: float = 1.46, spat_gamma: float = 0.5,
                   spat_bin: int = 4):
    """2D fusion of the spatial and spectral arms, each layer shown / hidden with a click on the legend.

    Interactive figure in the web browser (plotly), saved in all_path.overview_path/fusion_2D_<name>.html (opened again
    with any browser, without Python). One panel per position Nz and one panel of the projection over all the Nz
    (first panel) : image of the spatial camera in gray (sum of the Nz for the projection), and over it the hyperspectral
    cubes summed over lambda, one color per Lc (525 nm green, 611 nm red ; maximum over the Nz for the projection),
    transparent below spec_threshold and more and more opaque with the intensity.
    The cubes are placed on the images of the spatial camera by cross-correlation of the sums (register = True),
    otherwise centered. Click on 'spatial', '525 nm' or '611 nm' in the legend to hide / show the layer in all the
    panels ; double click to show one only. Zoom (drag a box) : the same zone in all the panels ; double click to reset.
    Parameters spec_... : spectral arm (hyperspectral cubes) only ; spat_... : spatial arm (spatial camera) only ;
    the others : both.

    Parameters
    ----------
    had_reco_all : np.ndarray
        (slit, x, lambda) followed by (Nz, Lc, NA), squeezed or not (live_hadamard_reco, had_exp_reco). NA : mean.
    spatial_acqui : np.ndarray
        images of the spatial camera (rows, cols) or (rows, cols, Nz) (spatial_reco), None : spectral arm only.
    acquisition_params : AcquisitionParameters
        Nz, Lc, NAverages, wavelengths_Lc.
    all_path : optional
        the figure is saved in all_path.overview_path.
    name : str
        reconstruction in the file name : 'had_reco', 'had_exp_reco'.
    register : bool
        cubes placed on the spatial images by cross-correlation, False : centered.
    n_cols : int
        number of panels per row.
    open_browser : bool
        open the html file in the web browser.
    save_fig : bool
        save the figure in all_path.overview_path (html always written, in the temporary folder without all_path).

    spec_fov_slit_mm, spec_fov_x_mm : float
        (mm) field of view of the cube along the slit (light-sheet propagation, rows) and along the DMD patterns (columns) :
        2.98 and 2.27 mm (report result/spatial_sampling 03/12). Pixel = field of view / number of pixels.
    spec_colors : dict, optional
        {Lc (nm) : (r, g, b)}. None : 525 nm green, 611 nm red, other Lc blue / magenta / cyan / yellow.
    spec_lambda_range : dict, optional
        {Lc (nm) : (lambda_min, lambda_max)} : band summed for each Lc (nm). None : all the channels.
    spec_smooth : float
        (pixels) gaussian filter of each spectral image (slit, x), 0 : none (the reconstructions are noisy).
    spec_threshold : float
        transparent below spec_threshold (normalized intensity, 0 : median, 1 : 99.9 percentile of each Lc) : higher = less noise.
    spec_opacity : float
        opacity of the cubes at the maximum intensity.
    spec_overlap : bool
        layer '525 + 611 nm' over the others where both Lc are above spec_threshold : additive mixing of the colors,
        yellow when the two intensities are equal, orange when red dominates, yellow-green when green dominates
        (one layer per pair of Lc). Not in the legend : shown only when both Lc are shown (html file, script _OVERLAP_JS) ;
        click on '525 nm' : the green and the mixing disappear, only the red is left.

    spat_px_um : float
        (µm) pixel of the spatial camera in the sample.
    spat_gamma : float
        gamma of the spatial images (< 1 : dim structures enhanced).
    spat_bin : int
        binning of the spatial images (2048 / 4 = 512 pixels of 6 µm).

    Returns
    -------
    fig : the plotly figure.
    """
    import tempfile
    import webbrowser
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    d = _prepare_3D(had_reco_all, spatial_acqui, acquisition_params, spec_fov_slit_mm, spec_fov_x_mm, spat_px_um, spec_colors,
                    spec_lambda_range, spec_smooth, spat_gamma, register)
    v, colors, spat, ps, py, px, y0, x0, Nz = (d[k] for k in ('v', 'colors', 'spat', 'ps', 'py', 'px', 'y0', 'x0', 'Nz'))
    (S, X, NR, NLc) = v.shape

    # --- panels : projection over the Nz, then each Nz
    titles = ['projection of the ' + str(NR) + ' Nz'] * (NR > 1) + ['Nz = ' + Nz_str(z) + ' mm' for z in Nz]
    spec_imgs = [v.max(axis = 2)] * (NR > 1) + [v[:, :, k] for k in range(NR)]   # (slit, x, Lc)
    n_pan = len(titles)
    n_cols = max(min(n_cols, n_pan), 1)
    n_rows = int(np.ceil(n_pan / n_cols))
    fig = make_subplots(rows = n_rows, cols = n_cols, subplot_titles = titles, shared_xaxes = 'all', shared_yaxes = 'all',
                        horizontal_spacing = 0.02, vertical_spacing = 0.06)

    if spat is not None:
        b = max(int(spat_bin), 1)
        h, w = spat.shape[0] // b * b, spat.shape[1] // b * b
        small = spat[:h, :w].reshape(h // b, b, w // b, b, NR).mean(axis = (1, 3))   # (rows, cols, Nz) in [0, 1]
        total = small.sum(axis = 2)
        spat_imgs = [total / total.max()] * (NR > 1) + [small[:, :, k] for k in range(NR)]
        ysp, xsp = (np.arange(h // b) + 0.5) * b * ps, (np.arange(w // b) + 0.5) * b * ps
        x_range, y_range = [0, w * ps], [h * ps, 0]
    else:
        x_range, y_range = [x0, x0 + X * px], [y0 + S * py, y0]
    ys, xs = y0 + (np.arange(S) + 0.5) * py, x0 + (np.arange(X) + 0.5) * px
    thr = float(np.clip(spec_threshold, 0, 0.99))
    overlap_scales = {(i, j): _overlap_colorscale(colors[i], colors[j]) for i in range(NLc) for j in range(i + 1, NLc)}

    for p in range(n_pan):
        row, col = p // n_cols + 1, p % n_cols + 1
        if spat is not None:
            fig.add_trace(go.Heatmap(x = xsp, y = ysp, z = spat_imgs[p].astype(np.float32), colorscale = 'gray', zmin = 0, zmax = 1,
                                     showscale = False, name = 'spatial', legendgroup = 'spatial', showlegend = (p == 0),
                                     hovertemplate = 'x %{x:.3f} mm, y %{y:.3f} mm<extra>spatial</extra>'), row = row, col = col)
        for iL in range(NLc):
            r, g, bl = (int(255 * c) for c in colors[iL])
            lab = str(d['Lc'][iL][0]) + ' nm'
            scale = [[0, 'rgba(%d,%d,%d,0)' % (r, g, bl)], [thr, 'rgba(%d,%d,%d,0)' % (r, g, bl)],
                     [1, 'rgba(%d,%d,%d,%.2f)' % (r, g, bl, spec_opacity)]]   # transparent below spec_threshold
            fig.add_trace(go.Heatmap(x = xs, y = ys, z = spec_imgs[p][:, :, iL].astype(np.float32), colorscale = scale, zmin = 0, zmax = 1,
                                     showscale = False, name = lab, legendgroup = lab, showlegend = (p == 0),
                                     hovertemplate = 'x %{x:.3f} mm, y %{y:.3f} mm, %{z:.2f}<extra>' + lab + '</extra>'),
                          row = row, col = col)
        if spec_overlap:
            for (iL, jL) in [(i, j) for i in range(NLc) for j in range(i + 1, NLc)]:
                lab = str(d['Lc'][iL][0]) + ' + ' + str(d['Lc'][jL][0]) + ' nm'
                z, cdata = _overlap_layer(spec_imgs[p][:, :, iL], spec_imgs[p][:, :, jL], thr, spec_opacity)
                fig.add_trace(go.Heatmap(x = xs, y = ys, z = z, customdata = cdata, colorscale = overlap_scales[(iL, jL)],
                                         zmin = 0, zmax = _OVL_NH * _OVL_NA, showscale = False, name = lab, legendgroup = 'overlap',
                                         showlegend = False, hoverongaps = False,
                                         meta = dict(overlap = [str(d['Lc'][iL][0]) + ' nm', str(d['Lc'][jL][0]) + ' nm']),
                                         hovertemplate = 'x %{x:.3f} mm, y %{y:.3f} mm, ' + str(d['Lc'][iL][0]) + ' : %{customdata[0]:.2f}, '
                                                         + str(d['Lc'][jL][0]) + ' : %{customdata[1]:.2f}<extra>' + lab + '</extra>'),
                              row = row, col = col)

    fig.update_xaxes(range = x_range, title_text = 'x (mm)', showgrid = False, zeroline = False)
    fig.update_yaxes(range = y_range, showgrid = False, zeroline = False, scaleanchor = 'x', scaleratio = 1)
    fig.update_yaxes(title_text = 'y : propagation (mm)', col = 1)
    fig.update_layout(title = name + ' summed over lambda : ' + d['lc_txt'] + ', spatial camera gray (click on the legend to show / hide)',
                      template = 'plotly_dark', paper_bgcolor = 'black', plot_bgcolor = 'black',
                      legend = dict(orientation = 'h', yanchor = 'bottom', y = 1.04, xanchor = 'right', x = 1, itemsizing = 'constant'),
                      height = 120 + 430 * n_rows, width = 60 + 400 * n_cols, margin = dict(l = 60, r = 20, t = 100, b = 50))

    if save_fig and all_path is not None:
        html = os.path.join(all_path.overview_path, 'fusion_2D_' + name + '.html')
    else:
        html = os.path.join(tempfile.gettempdir(), 'fusion_2D_' + name + '.html')
    fig.write_html(html, include_plotlyjs = True,   # plotly.js in the file : opened without internet
                   post_script = _OVERLAP_JS if spec_overlap else None)
    print('plot_fusion_2D : ' + html)
    if open_browser:
        webbrowser.open('file:///' + os.path.abspath(html).replace('\\', '/'))
    return fig


def extract_ROI_coord(DMD_params, acquisition_parameters, all_path, data_folder_name: str, 
                      data_name: str, GT: np.ndarray, ti: float, Np: int) -> Tuple[np.ndarray, np.array, np.array]:
    
    """Extract the coordinates of the ROI drawing in the hadamard reconstruction matrix.

    Display the sum of the hypercube between the initial and final wavelengths. Draw a ROI
    to evaluate its coordinates
    
    Args:
        DMD_params (DMDParameters):
            DMD metadata object to be updated with pattern related data and with
            memory available after patterns are sent to DMD.
        acquisition_parameters :
            Class containing acquisition specifications and timing results.
        all_path :
            function that store all the paths
        data_folder_name (str):
            the general folder name of the data to be load if acquisition is not the last one.
        data_name (str):
            the folder name of the data to be load if acquisition is not the last one.
        GT (np.ndarray): 
            the hyperspectral cube reconstruct by the hadamard transformation
        ti (float):
            integration time of the sepctrometer
        Np (int):
            Number of pixel of the desired initial image (in one dimension) define in the main prog
            
    Returns (only for the freehand ROI):
        mask_index (np.array):
            A 1D array of the index of the mask
        x_mask_coord (np.array):
            the x coord, first and last point of the rectangular that most closely the freehand ROI
        y_mask_coord (np.array):
            the y coord, first and last point of the rectangular that most closely the freehand ROI
    """

    import cv2    

    if data_name != all_path.data_name and data_name != '':
        print('Warning, you read an old acquisition')
        print('')
        # read GT from old acquisition
        old_data_path = '../data/' + data_folder_name + '/' + data_name + '/' + data_name + '_had_reco.npz'
        file_had_reco = np.load(old_data_path)  
        GT = file_had_reco['arr_0']
        
        # read metadata
        old_metadata_path = '../../data/' + data_folder_name + '/' + data_name + '/metadata.json'
        DMD_params, spectrograph_params, cam_spat_params, cam_spec_params, acquisition_parameters, combi_params = read_metadata(old_metadata_path)
        ti = cam_spec_params.exposure_time_µs / 1000   # integration time of the spectral camera (ms)
    else:
        GT = np.rot90(GT, 2) 
  
    # Find the indices that fit the spectral range  
    wavelengths = acquisition_parameters.wavelengths_Lc(0)   # first central wavelength
    init_lambda      = 550
    final_lambda     = 600
    init_lambda_index = min(range(len(wavelengths)), key=lambda i: abs(wavelengths[i]-init_lambda))
    final_lambda_index = min(range(len(wavelengths)), key=lambda i: abs(wavelengths[i]-final_lambda))
    
    GT_sum = np.sum(GT[:,:,init_lambda_index:final_lambda_index], axis=2)

    mask_index = acquisition_parameters.mask_index    

    # choose between a freehand drawn ROI or a geometrical drawn ROI
    ret = input('Draw a freehand[f] or geometrical[g] ROI ? [f/g]')
    
    # freehand drawn ROI
    if ret == 'f':
        #current zoom of the displayed image
        zoom_cu = acquisition_parameters.zoom
        xw_offset_cu = acquisition_parameters.xw_offset
        yh_offset_cu = acquisition_parameters.yh_offset
        Npxx = acquisition_parameters.pattern_dimension_x
        Npyy = acquisition_parameters.pattern_dimension_y
        HD = DMD_params.display_height
        WD = DMD_params.display_width

        if acquisition_parameters.x_mask_coord != [] and acquisition_parameters.x_mask_coord is not None:
            x_mask_coord_cu = acquisition_parameters.x_mask_coord[0]
            y_mask_coord_cu = acquisition_parameters.y_mask_coord[0]
        else:
            x_mask_coord_cu = 0
            y_mask_coord_cu = 0

        # GT_sum = np.mean(GT2, axis=2)
        GT_sum = GT_sum - GT_sum.min()
        GT_sum = GT_sum * 255 / GT_sum.max()
        GT_sum = GT_sum.astype(np.uint8)

        Npx = GT_sum.shape[1]
        Npy = GT_sum.shape[0]

        fac_resize = int(768/np.amax(GT_sum.shape))

        GT_sum_resized = cv2.resize(GT_sum, (Npx*fac_resize, Npy*fac_resize))#Warning, "cv2.resize" function inverte the axis

        # transform im to RGB matrix to use the freehand_ROI function
        im = np.zeros([GT_sum_resized.shape[0], GT_sum_resized.shape[1], 3], dtype=np.uint8)
        im[:,:,0] = GT_sum_resized
        im[:,:,1] = GT_sum_resized
        im[:,:,2] = GT_sum_resized

        # plt.figure()
        # plt.imshow(im)
        # plt.colorbar()

        print('Draw one or more ROI by holding down the mouse button')
        print(' ----')
        print('Press "r" after drawing a ROI to save it')
        print(' ----')
        print('Press "e" to erase the previous saved ROI')
        print(' ----')
        print('Press "Echap" to exit when done')
        print(' ----')

        # Draw ROIs to create a mask
        global drawing, mode, tab_roi
        drawing = False # true if mouse is pressed
        mode = True # if True, draw rectangle. Press 'm' to toggle to curve
        
        tab_roi = [] # tab of an unique ROI
        tab_all_roi = [] # tab of all the ROIs
        
        # mouse callback function
        def freehand_ROI(event,former_x,former_y,flags,param):
            global current_former_x, current_former_y, drawing, mode, tab_roi

            if event==cv2.EVENT_LBUTTONDOWN:
                drawing=True
                current_former_x,current_former_y=former_x,former_y

            elif event==cv2.EVENT_MOUSEMOVE:
                if drawing==True:
                    if mode==True:
                        cv2.line(im,(current_former_x,current_former_y),(former_x,former_y),(0,0,255),5)
                        current_former_x = former_x
                        current_former_y = former_y
                        # print('(x,y) = (' + str(former_x) + ',' + str(former_y) + ')')
                        tab_roi.append([former_x, former_y])
            elif event==cv2.EVENT_LBUTTONUP:
                drawing=False
                if mode==True:
                    cv2.line(im,(current_former_x,current_former_y),(former_x,former_y),(0,0,255),5)
                    current_former_x = former_x
                    current_former_y = former_y

        # Draw ROIs, return tab with its coordinates
        cv2.namedWindow("HyperSpectral Cube")
        cv2.setMouseCallback('HyperSpectral Cube', freehand_ROI)
        incROI = 0
        while(1):
            cv2.imshow('HyperSpectral Cube',im)
            k=cv2.waitKey(1)&0xFF
            if k==27: # Press "Echap" to exit
                break
            elif k == 114: # Press 'r' letter to save the drawing ROI
                incROI = incROI + 1
                tab_all_roi.append(np.array(tab_roi))
                tab_roi = []
                print('ROI n° ' + str(incROI) + ' saved')
            elif k == 101: # Press 'e' letter to erase the previous ROI
                del tab_all_roi[incROI-1]
                tab_roi = []
                print('ROI n° ' + str(incROI) + ' deleted')
                incROI = incROI - 1
                
            time.sleep(0.1)
                     
        cv2.destroyAllWindows()

        # Draw mask by filling into the contours of the ROIs
        mask = np.zeros(im.shape[:2], dtype=np.uint8)
        for i in range(len(tab_all_roi)):
            cv2.drawContours(mask, [tab_all_roi[i]], -1, 1, thickness=cv2.FILLED)

        # plt.figure()
        # plt.imshow(mask)
        # plt.title('mask')

        # Rotate the mask as the image is rotated
        mask_rot = np.rot90(mask, 2)

        # plt.figure()
        # plt.imshow(mask_rot)
        # plt.title('mask_rot')

        # resize image in respect of the DMD size of the previous acquisition
        # mask_rot_re = cv2.resize(mask_rot, (int(Npx*HD/(Np*zoom_cu)), int(Npy*HD/(Np*zoom_cu))))
        
        # plt.figure()
        # plt.imshow(mask_rot_re)
        # plt.title('mask_rot_re')
        
        mask_rot_re = cv2.resize(mask_rot, (HD, HD))
        
        # plt.figure()
        # plt.imshow(mask_rot_re)
        # plt.title('mask_rot_re')

        # define x, y offset in full HD of the DMD (offset by micromirror unit)
        lim_mask_rot = np.stack(np.nonzero(mask_rot_re), axis=-1)
        y_mask_coord_HD = np.array([lim_mask_rot[:,0].min(), lim_mask_rot[:,0].max()], dtype=np.uint64)
        x_mask_coord_HD = np.array([lim_mask_rot[:,1].min(), lim_mask_rot[:,1].max()], dtype=np.uint64)
        # print('x_mask_HD = ' + str(x_mask_coord_HD))     
        # print('y_mask_HD = ' + str(y_mask_coord_HD)) 
        # pour info, à commenter ultéreirement
        x_mask_HD_length = x_mask_coord_HD[1] - x_mask_coord_HD[0]
        y_mask_HD_length = y_mask_coord_HD[1] - y_mask_coord_HD[0]
        # print('x_mask_HD_length = ' + str(x_mask_HD_length))
        # print('y_mask_HD_length = ' + str(y_mask_HD_length))

        yh_offset = int(y_mask_coord_HD[0] + yh_offset_cu)
        xw_offset = int(x_mask_coord_HD[0] + xw_offset_cu)

        # find the best zoom factor
        zoom_tab = [1, 2, 3, 4, 6, 12, 24, 48, 96, 192, 384, 768]
        indx_1 = np.where(mask.ravel() > 0)[0]
        zoom_ratio = np.sqrt(HD**2/len(indx_1)) * zoom_cu
        for zoom_c in zoom_tab:
            if zoom_ratio <= zoom_c:
                break
            zoom_i = zoom_c
            
        print('Suggested zoom = x' + str(zoom_i))
        print('With image size = (' + str(Npx) + ',' + str(Npy) + ')')
        val = input("Are you ok with this zoom factor ?[y/n] ")
        if val == 'n':
            zoom_input = input('please enter the zoom factor you want :')
            zoom_i = int(zoom_input)
            print('Selected zoom = x' + str(zoom_i))
            print('With image size = (' + str(Npx) + ',' + str(Npy) + ')')

        val = input("Are you ok with this image size ?[y/n]")
        if val == 'n':
            Np_new = input('please entre the image side size you want (Np) : ')
            Npx = int(Np_new)
            Npy = int(Np_new)
            print('Selected zoom = x' + str(zoom_i))
            print('With image size = (' + str(Npx) + ',' + str(Npy) + ')')

        mask_re = cv2.resize(mask_rot, (int(Npx*zoom_i/zoom_cu), int(Npy*zoom_i/zoom_cu)))

        # plt.figure()
        # plt.imshow(mask_re)
        # plt.title('mask resized')

        # find the coordinates and lengths of the rectangular ROI that most closely match the freehand ROI
        lim_mask_re = np.stack(np.nonzero(mask_re), axis=-1)
        y_mask_coord = np.array([lim_mask_re[:,0].min(), lim_mask_re[:,0].max()], dtype=np.uint64)
        x_mask_coord = np.array([lim_mask_re[:,1].min(), lim_mask_re[:,1].max()], dtype=np.uint64)
        # print('x_mask = ' + str(x_mask_coord))     
        # print('y_mask = ' + str(y_mask_coord)) 
        x_mask_length = x_mask_coord[1] - x_mask_coord[0]
        y_mask_length = y_mask_coord[1] - y_mask_coord[0]
        # print('x_mask_length = ' + str(x_mask_length))
        # print('y_mask_length = ' + str(y_mask_length))

        # Crop the mask that most closely match the freehand ROI
        mask_re_crop = mask_re[y_mask_coord[0]:y_mask_coord[1], x_mask_coord[0]:x_mask_coord[1]]

        # plt.figure()
        # plt.imshow(mask_re_crop)
        # plt.title('mask_re_crop')


        # find index in the resized mask
        mask_index = np.where(mask_re_crop.ravel() > 0)[0]
        mask_element_nbr = len(mask_index)
        diff = (mask_element_nbr - Np**2) / (Np**2) * 100

        if diff > 0:
            print('!!! Warning, the ROI is ' + str(int(diff)) + '% larger than the pattern, this will lead to an error !!!') 
            print(' => please change the size of the ROI !!!')
        else:
            print('loss of = ' + str(-int(diff)) + ' % of the pattern size')
            print(' => ok, the ROI is smaller than the pattern')

        print('---------------')
        print('Set the following offsets in the "Setup acquisition" cell:')
        print('xw_offset = ' + str(int(xw_offset)))
        print('yh_offset = ' + str(int(yh_offset)))

        # Display the masked image
        im_re = cv2.resize(im, (int(Npx*zoom_i/zoom_cu), int(Npy*zoom_i/zoom_cu)))
        mask_re_rot = np.rot90(mask_re, 2)

        im2 = np.mean(im_re, axis=2)
        im_mask = im2*mask_re_rot

        plt.figure()
        plt.imshow(im_mask)
        plt.title('masked image')   
    
    # geometrical drawn ROI
    elif ret == 'g':
        # Convert hypercube into en RGB image to be read by the "selectROI" function
        GT_sum_pos = GT_sum - np.min(GT_sum)
        GT_sum_8bit = np.array(GT_sum_pos/np.amax(GT_sum_pos)*255, dtype=np.uint8)
        colored_img = np.stack((GT_sum_8bit,)*3, axis=-1)
    
        Np = GT.shape[0]
        # resize image for the "selectROI" function
        HD = DMD_params.display_height#768 => The DMD height
        WD = DMD_params.display_width#1024 => The DMD width
        
        #current zoom and offset of the displayed image
        zoom_cu = acquisition_parameters.zoom
        xw_offset_cu = acquisition_parameters.xw_offset
        yh_offset_cu = acquisition_parameters.yh_offset
        # if zoom_cu == 1: # warning, to be change if zoom = x1 and x offset is different than 128 !!!
        #     xw_offset_cu = (WD - HD)/2
        #     yh_offset_cu = 0
        
        # Draw the ROI
        print('Draw a ROI in the image by holding the left mouse button')
        print('Press "ENTER" when done')
        x, y, w, h = cv2.selectROI(cv2.resize(colored_img, (HD, HD)))
        cv2.destroyAllWindows()
        
        # rescale displayed image in the case of current zoom
        
        # calculate the factor size between the drawn ROI and the future ROI
        fac = np.sqrt(HD**2 / (w*h))
        fac_round = np.round(fac)
        dif_fac = fac_round - fac
    
        # Available digital zoom    
        zoom_tab = [1, 2, 3, 4, 6, 12, 24, 48, 96, 192, 384, 768]
        x = x / zoom_cu
        y = y / zoom_cu
        w = w / zoom_cu
        h = h / zoom_cu
        
        # calculate the center of the ROI
        Cx = x + w / 2
        Cy = y + h / 2
        
        # calculate the center of the ROI in the rotated image
        Crx = HD / zoom_cu - Cx
        Cry = HD / zoom_cu - Cy
        
        
        
        # find index of the zoom_tab for the current zoom
        inc_cu = zoom_tab.index(zoom_cu)
        
        # Define the two nearest zoom of the drawn ROI
        inc = inc_cu
        
        for zoom in zoom_tab:
            if fac <= zoom:
                break
            inc = inc + 1
        
        if dif_fac <= 0:
            zoom_range = np.array([zoom_tab[inc], zoom_tab[inc+1]], dtype=float)
        else:
            zoom_range = np.array([zoom_tab[inc-1], zoom_tab[inc]], dtype=float)
            
        w_roi = HD/zoom_range
        
        # calculate the difference of the drawn ROI and the final ROI (due to the available zoom)
        diff_size = np.round((w_roi**2 - w*h)/(w*h) * 10000) / 100
        
        # calculate x, y at the top left of the ROI
        x_roi = Crx - w_roi/2
        y_roi = Cry - w_roi/2
        
        # because the DMD is a rectangle and the pattern is square
        xw_offset = x_roi + xw_offset_cu
        yh_offset = y_roi + yh_offset_cu
        
        # calculate new integration time and acquisition time
        new_ti = ti*zoom_range**2
        
        # display result
        for inc in range(len(zoom_range)):           
            print('------------------------------------')
            print('Zoom = x' + str(int(zoom_range[inc])))
            print('This lead to a change of the drawn ROI by = ' + str(diff_size[inc]) + ' %')
            
            print('xw_offset = ' + str(int(xw_offset[inc])))
            print('yh_offset = ' + str(int(yh_offset[inc])))
            print('Suggested new ti = ' + str(new_ti[inc]) + (' ms'))
            print('Leading to a total acq time : ' + str(int(acquisition_parameters.pattern_amount*(new_ti[inc]+0.356)/1000 // 60)) + ' min ' + 
                  str(round(acquisition_parameters.pattern_amount*new_ti[inc]/1000 % 60)) + ' s')
            print('------------------------------------')
        
        mask_index = []
        x_mask_coord = []
        y_mask_coord = []
    else:
        print('Bad entry, aborted !!!')
        x_mask_coord = acquisition_parameters.x_mask_coord
        y_mask_coord = acquisition_parameters.y_mask_coord
        mask_index = acquisition_parameters.mask_index
    
    return mask_index, x_mask_coord, y_mask_coord
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
