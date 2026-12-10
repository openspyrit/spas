# -*- coding: utf-8 -*-
__author__ = 'Guilherme Beneti Martins'

"""Acquisition utility functions.

    Acquisition module is a generic module that call function in different setup (SPC2D_1arm, SPC2D_2arms, SCP1D and SPIM)
    
"""


from typing import Tuple, List, Optional, Union
from pathlib import Path   
import math
import os
import json 

import numpy as np
##### DLL for the DMD
try:
    from ALP4 import ALP4
except:
    class ALP4:
        pass

from spas.cam_Andor_module import AndorCam

import time
import threading

from dataclasses import dataclass, field
from dataclasses_json import dataclass_json
from progress.bar import Bar
from scipy import interpolate
from spas.spectral_calib_SPIM1D import define_wavelengths_matrix   # wavelength calibration (WAVELENGTH_CALIB)

from matplotlib import pyplot as plt

@dataclass_json
@dataclass
class AcquisitionParameters:
    """Class containing acquisition specifications and timing results.

    This class is adapted to be reconstructed from a JSON file.

    Attributes:
        pattern_compression (float):
            Percentage of total available patterns to be present in an
            acquisition sequence.
        pattern_dimension_x (int):
            Length of reconstructed image that defines pattern length.
        pattern_dimension_y (int):
            Width of reconstructed image that defines pattern width.
        zoom (int):
            numerical zoom of the patterns
        xw_offset (int):
            offset of the pattern in the DMD for zoom > 1 in the width (x) direction
        yh_offset (int):
            offset of the pattern in the DMD for zoom > 1 in the heihgt (y) direction   
        mask_index (Union[np.ndarray, str], optional):
            Array of `int` type corresponding to the index of the mask vector where
            the value is egal to 1
        x_mask_coord (Union[np.ndarray, str], optional):
            coordinates of the mask in the x direction x[0] and x[1] are the first
            and last points respectively
        y_mask_coord (Union[np.ndarray, str], optional):
            coordinates of the mask in the y direction y[0] and y[1] are the first
            and last points respectively    
        pattern_amount (int, optional):
            Quantity of patterns sent to DMD for an acquisition. This value is
            calculated by an external function. Default in None.
        acquired_spectra (int, optional):
            Amount of spectra actually read from the spectrometer. This value is
            calculated by an external function. Default in None.
        mean_callback_acquisition_time_ms (float, optional):
            Mean time between 2 callback executions during an acquisition. This 
            value is calculated by an external function. Default in None.
        total_callback_acquisition_time_s (float, optional):
            Total time of callback executions during an acquisition. This value
            is calculated by an external function. Default in None.
        mean_spectrometer_acquisition_time_ms (float, optional):
            Mean time between 2 spectrometer measurements during an acquisition
            based on its own internal clock. This value is calculated by an
            external function. Default in None.
        total_spectrometer_acquisition_time_s (float, optional):
            Total time of spectrometer measurements during an acquisition
            based on its own internal clock. This value is calculated by an
            external function. Default in None.
        saturation_detected (bool, optional):
            Boolean incating if saturation was detected during acquisition.
            Default is None.
        patterns (Union[List[int],str], optional) = None
            List `int` or `str` containing all patterns sent to the DMD for an
            acquisition sequence. This value is set by an external function and
            its type can be modified by multiple functions during object
            creation, manipulation, when dumping to a JSON file or
            when reconstructing an AcquisitionParameters object from a JSON
            file. It is intended to be of type List[int] most of the execution
            List[int]time. Default is None.
        wavelengths (Union[np.ndarray, str], optional):
            Matrix (len(Lc), width of the spectral camera) of `float` : the wavelength vector of each
            central wavelength Lc (define_wavelengths_matrix). Use wavelengths_Lc(iLc) to get the vector
            of one Lc (old metadata with a single vector are read as a matrix of one row).
        timestamps (Union[List[float], str], optional):
            List of `float` type elapsed time between each measurement
            made by the spectrometer based on its internal clock. Units in 
            milliseconds. Default is None.
        measurement_time (Union[List[float], str], optional):
            List of `float` type elapsed times between each callback. Units in
            milliseconds. Default is None.
        class_description (str):
            Class description used to improve redability when dumped to JSON
            file. Default is 'Acquisition parameters'.
    """

    pattern_compression: float
    pattern_dimension_x: int
    pattern_dimension_y: int
    zoom: Optional[int] = field(default=None) 
    xw_offset: Optional[int] = field(default=None) 
    yh_offset: Optional[int] = field(default=None) 
    mask_index: Optional[Union[np.ndarray, str]] = field(default=None, repr=False)
    x_mask_coord: Optional[Union[np.ndarray, str]] = field(default=None, repr=False)
    y_mask_coord: Optional[Union[np.ndarray, str]] = field(default=None, repr=False)
    
    pattern_amount: Optional[int] = 1
    acquired_spectra: Optional[int] = None

    mean_callback_acquisition_time_ms: Optional[float] = None
    total_callback_acquisition_time_s: Optional[float] = None
    mean_spectrometer_acquisition_time_ms: Optional[float] = None
    total_spectrometer_acquisition_time_s: Optional[float] = None

    saturation_detected: Optional[bool] = None

    patterns: Optional[Union[List[int], str]] = field(default=None, repr=False)
    patterns_wp: Optional[Union[List[int], str]] = field(default=None, repr=False)
    wavelengths: Optional[Union[np.ndarray, str]] = field(default=None, repr=False)
    spec_timestamps: Optional[Union[List[float], str]] = field(default=None, repr=False)
    spat_timestamps: Optional[Union[List[float], str]] = field(default=None, repr=False)
    measurement_time: Optional[Union[List[float], str]] = field(default=None, repr=False)
    
    output_directory: Optional[str] = field(default=None)  
    pattern_order_source: Optional[str] = field(default=None)    
    pattern_source: Optional[str] = field(default=None)  
    pattern_prefix: Optional[str] = field(default=None)  
    experiment_name: Optional[str] = field(default=None)  
    light_source: Optional[str] = field(default=None)  
    object: Optional[str] = field(default=None)  
    filter: Optional[str] = field(default=None)  
    description: Optional[str] = field(default=None)  
    
    NRepetitions: Optional[int] = field(default=None) 
    NAverages: Optional[int] = field(default=None) 
    Lc: Optional[Union[List[List[int]], str]] = field(default=None)
    receive_last_trig_spat:Optional[bool] = field(default=False, repr=False)
    receive_last_trig_spec:Optional[bool] = field(default=False, repr=False)
    
    Nz: Optional[Union[np.ndarray, str]] = field(default=None, repr=True)
    # (mm) position of the axes of the PI stage at the beginning of the acquisition, {'axis 1 (optical axis)': mm, ...}.
    # Axis 2 is then moved to each position of Nz
    stage_position: Optional[dict] = field(default=None)
    # state and power of the lasers read after each switch of acquire : {'Lc_611nm': {'561nm': {'state': 'ON', ...}}, 'spatial': ...}
    lasers_state: Optional[dict] = field(default=None)

    class_description: str = 'Acquisition parameters'

    def wavelengths_Lc(self, iLc: int = 0) -> np.ndarray:
        """
        Wavelength vector (nm) of the central wavelength Lc[iLc]. Works with the matrix (len(Lc), width)
        and with a single vector (old acquisitions, same vector for all the Lc).
        """
        w = np.asarray(self.wavelengths, dtype=float)
        if w.ndim == 1:
            return w
        if iLc >= w.shape[0]:
            raise IndexError('wavelengths : ' + str(w.shape[0]) + ' Lc in the matrix, iLc = ' + str(iLc))
        return w[iLc]


    def undo_readable_pattern_order(self) -> None:
        """Changes the patterns attribute from `str` to `List` of `int`.

        When reconstructing an AcquisitionParameters object from a JSON file,
        this method turns the patterns, wavelengths, timestamps and 
        measurement_time attributes from a string to a list of integers
        containing the pattern indices used in that acquisition.
        """
        
        def to_float(str_arr):
            arr = []
            for s in str_arr:
                try:
                    num = float(s)
                    arr.append(num)
                except ValueError:
                    pass
            return arr
        
        self.patterns = self.patterns.strip('[').strip(']').split(', ')
        self.patterns = [int(s) for s in self.patterns if s.isdigit()]
        try:
            self.patterns_wp = self.patterns_wp.text.strip('[').strip(']').split(', ')
            self.patterns_wp = [int(s) for s in self.patterns_wp if s.isdigit()]
        except:
            print('patterns_wp has no attribute ''strip''')    

        if self.wavelengths:   # '[[...], [...]]' : one vector per Lc, '[...]' : old metadata, one vector
            rows = self.wavelengths.strip().strip('[').strip(']').split('], [')
            self.wavelengths = np.asarray([to_float(row.strip('[').strip(']').split(', ')) for row in rows])
        else:
            print('wavelenghts not present in metadata.'
            ' Reading data in legacy mode.')

        if self.spat_timestamps:
            self.spat_timestamps = self.spat_timestamps.strip('[').strip(']').split(', ')
            self.spat_timestamps = to_float(self.spat_timestamps)
        else:
            print('spat_timestamps not present in metadata.'
            ' Reading data in legacy mode.')
        
        if self.spec_timestamps:
            self.spec_timestamps = self.spec_timestamps.strip('[').strip(']').split(', ')
            self.spec_timestamps = to_float(self.spec_timestamps)
        else:
            print('spec_timestamps not present in metadata.'
            ' Reading data in legacy mode.')
        
        if self.measurement_time:
            self.measurement_time = (
                self.measurement_time.strip('[').strip(']').split(', '))
            self.measurement_time = to_float(self.measurement_time)
        else:
            print('measurement_time not present in metadata.'
            ' Reading data in legacy mode.')

        if self.mask_index:
            self.mask_index = (
                self.mask_index.strip('[').strip(']').split(', '))
            self.mask_index = to_float(self.mask_index)
            self.mask_index = np.asarray(self.mask_index)
        else:
            print('mask_index not present in metadata.'
            ' Reading data in legacy mode.')
        
        if self.x_mask_coord:
            self.x_mask_coord = (
                self.x_mask_coord.strip('[').strip(']').split(', '))
            self.x_mask_coord = to_float(self.x_mask_coord)
            self.x_mask_coord = np.asarray(self.x_mask_coord)
        else:
            print('x_mask_coord not present in metadata.'
            ' Reading data in legacy mode.')
        
        if self.y_mask_coord:
            self.y_mask_coord = (
                self.y_mask_coord.strip('[').strip(']').split(', '))
            self.y_mask_coord = to_float(self.y_mask_coord)
            self.y_mask_coord = np.asarray(self.y_mask_coord)
        else:
            print('y_mask_coord not present in metadata.'
            ' Reading data in legacy mode.')
            
        if self.Lc:
            LLc = [] * 2            
            a = (
                self.Lc.strip('[').strip(']').split(')('))
            for ia in range(len(a)):
                if ia % 2 == 0:
                    b = a[ia] + ')'
                else:
                    b = '(' + a[ia]   
                c = b.strip('(').strip(')').split(', ')
                d = to_float(c)
                LLc.append(d)
            
            # self.Lc = LLc
            LLLc = [] * 2
            for sublist in LLc:
                sublist[:] = map(int, sublist[:])
                LLLc.append(sublist)
            self.Lc = LLLc
        else:
            print('Lc not present in metadata.'
            ' Reading data in legacy mode.')
            
        if self.Nz:
            self.Nz = (
                self.Nz.strip('[').strip(']').split(', '))
            self.Nz = to_float(self.Nz)
            self.Nz = np.asarray(self.Nz)
        else:
            print('Nz not present in metadata.'
            ' Reading data in legacy mode.')

        
    @staticmethod
    def readable_pattern_order(acquisition_params_dict: dict) -> dict:
        """Turns list of patterns into a string.

        Turns the list of pattern attributes from an AcquisitionParameters 
        object (turned into a dictionary) into a string that will improve
        readability once all metadata is dumped into a JSON file.
        This function must be called before dumping.

        Args:
            acquisition_params_dict (dict): Dictionary obtained from converting 
            an AcquisitionParameters object.

        Returns:
            [dict]: Modified dictionary with acquisition parameters metadata.
        """

        def _hard_coded_conversion(data):
            s = '['
            for value in data:
                s += f'{value:.4f}, '
            s = s[:-2]
            s += ']'

            return s
        
        def _hard_coded_conversion_for_list(data):
            s = '['
            for index in range(len(data)):
                s += '('
                for value in data[:][index]:
                    s += f'{value:.0f}, '
                s = s[:-2]
                s += ')'
            s += ']'

            return s
        
        readable_dict = acquisition_params_dict
        readable_dict['patterns'] = str(readable_dict['patterns'])
        readable_dict['patterns_wp'] = str(readable_dict['patterns_wp'])
        
        wavelengths = np.asarray(readable_dict['wavelengths'], dtype=float)
        if wavelengths.ndim == 2:   # one vector per Lc : '[[...], [...]]'
            readable_dict['wavelengths'] = '[' + ', '.join(_hard_coded_conversion(w) for w in wavelengths) + ']'
        else:
            readable_dict['wavelengths'] = _hard_coded_conversion(wavelengths)
    
        readable_dict['spat_timestamps'] = _hard_coded_conversion(
            readable_dict['spat_timestamps'])
        
        readable_dict['spec_timestamps'] = _hard_coded_conversion(
            readable_dict['spec_timestamps'])

        # readable_dict['measurement_time'] = _hard_coded_conversion(
        #     readable_dict['measurement_time'])
        
        # readable_dict['mask_index'] = _hard_coded_conversion(
        #     readable_dict['mask_index'])
        
        # readable_dict['x_mask_coord'] = _hard_coded_conversion(
        #     readable_dict['x_mask_coord'])
        
        # readable_dict['y_mask_coord'] = _hard_coded_conversion(
        #     readable_dict['y_mask_coord'])
        
        readable_dict['Lc'] = _hard_coded_conversion_for_list(
            readable_dict['Lc'])
        
        readable_dict['Nz'] = '[' + ', '.join(Nz_str(value) for value in np.atleast_1d(readable_dict['Nz'])) + ']'   # 3 decimals, as in the file names

        return readable_dict


    def update_timings(self, timestamps: np.ndarray, 
                       measurement_time: np.ndarray):
        """Updates acquisition timings.

        Args:
            timestamps (ndarray): 
                Array of `float` type elapsed time between each measurement made
                by the spectrometer based on its internal clock. Units in 
                milliseconds.
            measurement_time (ndarray):
                Array of `float` type elapsed times between each callback. Units
                in milliseconds.
        """
        self.mean_callback_acquisition_time_ms = np.mean(measurement_time)
        self.total_callback_acquisition_time_s = np.sum(measurement_time) / 1000
        self.mean_spectrometer_acquisition_time_ms = np.mean(
            timestamps, dtype=float)
        self.total_spectrometer_acquisition_time_s = np.sum(timestamps) / 1000

        self.timestamps = timestamps
        self.measurement_time = measurement_time

 
def _calculate_elapsed_time(start_measurement_time: int, 
                          measurement_time: np.ndarray,
                          timestamps: List[int],
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate acquisition timings.

    Calculates elapsed time between each callback measurement taking into
    account the moment when the DMD started running a sequence.
    Calculates elapsed time between each spectrum acquired by the spectrometer
    based on the spectrometer's internal clock.

    Args:
        start_measurement_time (int): 
            Time in nanoseconds when DMD is set to start running a sequence.
        measurement_time (np.ndarray): 
            1D array with `int` type timings in nanoseconds when each callbacks
            starts. 
        timestamps (List[int]):
            1D array with measurement timestamps from spectrometer.
            Timestamps count ticks for the last pixel of the spectrum was
            received by the spectrometer microcontroller. Ticks are in 10 
            microsecond units since the spectrometer started.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Tuple with measurement timings.
            measurement_time (np.ndarray): 
                1D array with `float` type elapsed times between each callback.
                Units in milliseconds. 
            timestamps (np.ndarray): 
                1D array with `float` type elapsed time between each measurement
                made by the spectrometer based on its internal clock. 
                Units in milliseconds.
    """

    measurement_time = np.concatenate(
        (start_measurement_time,measurement_time),axis=None)

    measurement_time = np.diff(measurement_time)/1e+6 # In ms
    timestamps = np.diff(timestamps)/100 # In ms

    return measurement_time, timestamps
 

def read_metadata(file_path: str):
                                    # -> Tuple[DMDParameters,
                                    #        Spectrograph_Parameters,
                                    #        cam_Parameters,
                                    #        cam_Parameters,
                                    #        AcquisitionParameters,
                                    #        Combiner_Parameters]:
    """Reads metadata of a previous acquisition from JSON file.

    Args:
        file_path (str):
            Name of JSON file containing all metadata.

    Returns:
        Tuple[MetaData, AcquisitionParameters, SpectrometerParameters, 
        DMDParameters]:
            saved_metadata (MetaData):
                Metadata object read from JSON.
            saved_acquisition_params(AcquisitionParameters):
                AcquisitionParameters object read from JSON.
            saved_spectrometer_params(SpectrometerParameters):
                SpectrometerParameters object read from JSON.
            saved_dmd_params(DMDParameters):
                DMDParameters object read from JSON.
            saved_combi_params(Combiner_Parameters):
                power and ON/OFF state of the lasers of the combiner, None if not in the metadata
                (acquisition before the combiner or without it).
    """
    
    from spas.DMD_module import DMDParameters
    from spas.spectro_Shamrock_module import Spectrograph_Parameters
    from spas.cam_Andor_module import cam_Parameters
    from spas.combiner_module import Combiner_Parameters
    
    saved_combi_params = None
    file = open(file_path,'r')
    # data_folder_name = '2025-06-16_test'
    # data_name = 'obj_USAF3_source_white_LED_Walsh_im_128x128_ti_1.0ms_zoom_x1'
    # file = open(metadata_path,'r')
    data = json.load(file)
    file.close()
        
    for object in data:
        if object['class_description'] == 'DMD parameters':
            saved_dmd_params = DMDParameters.from_dict(object)
            
        if object['class_description'] in ('spectrograph SP parameters', 'spectrograph Shamrock parameters'):
            saved_spectro_params = Spectrograph_Parameters.from_dict(Spectrograph_Parameters.undo_readable_class_spectro(object))
            # saved_spectro_params = Spectrograph_Parameters.undo_readable_class_spectro(object)
            # # saved_spectro_params.undo_readable_class_spectro(object)
            # break
        
        if object['class_description'] == 'spatial camera parameters':
            saved_cam_spat_params = cam_Parameters.from_dict(object)  
            
        if object['class_description'] == 'spectral camera parameters':
            saved_cam_spec_params = cam_Parameters.from_dict(object)  
            
        if object['class_description'] == 'Acquisition parameters':
            saved_acquisition_params = AcquisitionParameters.from_dict(object)
            saved_acquisition_params.undo_readable_pattern_order()

        if object['class_description'] == 'laser combiner parameters':
            saved_combi_params = Combiner_Parameters.from_dict(object)
            

    return (saved_dmd_params, saved_spectro_params, 
            saved_cam_spat_params, saved_cam_spec_params, saved_acquisition_params, saved_combi_params)


def save_metadata(DMD_params,#: DMDParameters, 
                  spectrograph_params,#: Spectrograph_Parameters, 
                  cam_spat_params,#: cam_Parameters,
                  cam_spec_params,
                  acquisition_params: AcquisitionParameters,
                  combi_params = None) -> None:
    """Saves metadata to JSON file.

    Args:
        metadata (MetaData):
            Metadata concerning the experiment, paths, file inputs and file
            outputs.
        DMD_params (DMDParameters):
            Class containing DMD configurations and status.
        spectrometer_params (SpectrometerParameters):
            Object containing spectrometer configurations.
        acquisition_parameters (AcquisitionParameters):
            Object containing acquisition specifications and timing results.
        combi_params (Combiner_Parameters):
            Power and ON/OFF state of the lasers of the combiner. None : not saved.
    """

    from spas.spectro_Shamrock_module import Spectrograph_Parameters
    from spas.acquisition_SPIM1D import AcquisitionParameters

    path = Path(acquisition_params.output_directory)
    with open(path / 'metadata.json', 'w', encoding='utf8') as output:

        output_params = [DMD_params.to_dict(), 
                         Spectrograph_Parameters.readable_class_spectro(spectrograph_params.to_dict()),
                         cam_spat_params.to_dict(),
                         cam_spec_params.to_dict(),
                         AcquisitionParameters.readable_pattern_order(acquisition_params.to_dict())]
        if combi_params is not None:
            output_params.append(combi_params.to_dict())

        json.dump(output_params, output, ensure_ascii=False, indent=4)


import tkinter as tk
import gc

def popup():
    """
    A popup to tell that the spectral data were acquired, it is need to swhitch the miror to acquire the spatial data

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    result = {"choice": None}

    def on_ok():
        result["choice"] = "ok"
        window.destroy()

    def on_abort():
        result["choice"] = "abort"
        window.destroy()

    window = tk.Tk()
    window.title("Information")

    label = tk.Label(
        window,
        text="Spectral acquisition is done, please switch the mirror for the spatial camera.\nClick OK when it is done",
        padx=20,
        pady=20
    )
    label.pack()

    frame = tk.Frame(window)
    frame.pack(pady=10)

    abort_button = tk.Button(frame, text="Abort", command=on_abort, width=10)
    abort_button.pack(side="left", padx=10)

    ok_button = tk.Button(frame, text="OK", command=on_ok, width=10)
    ok_button.pack(side="right", padx=10)

    window.mainloop()
    # the callbacks keep a reference cycle to window : freed by the garbage collector, maybe in a camera
    # thread => kernel crash "Tcl_AsyncDelete: async handler deleted by the wrong thread".
    # Cycle broken and Tcl interpreter freed now, in the main thread.
    window = None
    gc.collect()
    return result["choice"]

   
def raw_file_name(arm: str, acquisition_params, NR: int, iLc: int, NA: int) -> str:
    """Name (without the extension .npz) of the raw data file of one acquisition in all_path.raw_data_path.
    The position Nz is rounded to 3 decimals (Nz_str). Before 2026-12-08 the files were named <arm>_Ny_... :
    find_raw_file reads both names."""
    return (arm + '_Nz_' + Nz_str(np.atleast_1d(acquisition_params.Nz)[NR]) + 'mm_Gr_' + str(acquisition_params.Lc[iLc][1]) +
            '_Lc_' + str(acquisition_params.Lc[iLc][0]) + 'nm_NA_' + str(NA))


def find_raw_file(raw_data_path: str, arm: str, acquisition_params, NR: int, iLc: int, NA: int):
    """Path of the raw data file of one acquisition, None if it does not exist.

    The name with Nz rounded to 3 decimals is searched first, then the older name <arm>_Ny_... (before 2026-12-08). The older acquisitions were saved with the
    full value of Nz (7.199999999999999, 7.2502631) while metadata.json has it rounded : the file of the same
    arm, Lc and NA whose Nz is within 1 µm (or 0.1 µm of the 4-decimal rounding) is then used.
    """
    import glob, re
    path = raw_data_path + '/' + raw_file_name(arm, acquisition_params, NR, iLc, NA) + '.npz'
    if os.path.exists(path):
        return path
    path_Ny = raw_data_path + '/' + raw_file_name(arm, acquisition_params, NR, iLc, NA).replace(arm + '_Nz_', arm + '_Ny_', 1) + '.npz'
    if os.path.exists(path_Ny):
        return path_Ny
    Nz = float(np.atleast_1d(acquisition_params.Nz)[NR])
    (Lc, grating) = (float(acquisition_params.Lc[iLc][0]), int(acquisition_params.Lc[iLc][1]))
    candidates = []
    for f in glob.glob(glob.escape(raw_data_path) + '/' + arm + '_N[yz]_*.npz'):
        # older names : Ny instead of Nz, Lc can also be written as a float (Lc_525.0nm)
        m = re.match(re.escape(arm) + r'_N[yz]_([0-9.]+)mm_Gr_([0-9]+)_Lc_([0-9.]+)nm_NA_([0-9]+)\.npz$', os.path.basename(f))
        try:
            if m and int(m.group(2)) == grating and abs(float(m.group(3)) - Lc) < 1e-6 and int(m.group(4)) == NA:
                candidates.append((abs(float(m.group(1)) - Nz), f))
        except ValueError:
            pass
    candidates = [c for c in candidates if c[0] < 6e-4]
    return min(candidates)[1] if candidates else None


def load_raw_data(raw_data_path: str, acquisition_params, arm: str = 'spectral', verbose: bool = True) -> np.ndarray:
    """Raw data of a previous acquisition read from the files of raw_data_path, as returned by acquire.

    All the positions Nz (NR), central wavelengths Lc and averages NA of acquisition_params (read_metadata).

    Parameters
    ----------
    raw_data_path : str
        folder of the raw data files (all_path.raw_data_path).
    acquisition_params : AcquisitionParameters
        Nz, Lc and NAverages of the acquisition.
    arm : str
        'spectral' or 'spatial'.
    verbose : bool
        print the files read.

    Returns
    -------
    raw_data : np.ndarray
        (rows, cols, Npatterns, NA, NLc, NR), same axis order as acquire (Npatterns absent in snapshot mode).
    """
    NR, NLc, NA = acquisition_params.NRepetitions, len(acquisition_params.Lc), acquisition_params.NAverages
    raw_data = None
    for iLc in range(NLc):
        for iNR in range(NR):
            for iNA in range(NA):
                path = find_raw_file(raw_data_path, arm, acquisition_params, iNR, iLc, iNA)
                if path is None:
                    raise FileNotFoundError(raw_data_path + '/' + raw_file_name(arm, acquisition_params, iNR, iLc, iNA) + '.npz')
                with np.load(path) as f:
                    r = f['arr_0']
                if raw_data is None:
                    raw_data = np.empty(r.shape + (NA, NLc, NR), dtype = r.dtype)
                raw_data[..., iNA, iLc, iNR] = r
                if verbose:
                    print('load_raw_data : ' + os.path.basename(path))
    return raw_data


def scan_Nz(DMD, DMD_initial_memory, cam, cam_params, stage, shutter, mirror, Nz, all_path,
            pattern_to_display: str = 'gray_0', scan_mode: str = 'Walsh_sparse', Np: int = 128, pattern_thickness: int = 16,
            offset_vert: int = 0, offset_horz: int = 0, axis: str = '2', n_frames: int = 1, n_discard: int = 1,
            warmup_s: float = 2, settle_s: float = 0.5, go_back: bool = True, combi_params = None,
            object_name: str = '', description: str = '', verbose: bool = True) -> np.ndarray:
    """Scan of the PI stage along Nz with one fixed pattern on the DMD : one image of the camera per position.

    Measure of the thickness of the light sheet : sample of fluorescent beads (agar), the beads are lit when they
    cross the light sheet, the profile of each bead along Nz is the profile of the light sheet.
    The DMD plays pattern_to_display in loop (play_one_pattern) and triggers the camera (external trigger) : the
    images are read with cam.snap (raw, no median filter). The light sheet stays on during the whole scan.

    Parameters
    ----------
    DMD, DMD_initial_memory :
        the DMD (init_DMD).
    cam : AndorCam
        camera of the images (cam_spat in general) ; cam_params : its parameters (cam.setup).
    stage : PIStage
        stage moved along axis ; shutter, mirror : shutter and flipping mirror (set to cam.arm).
    Nz : array
        (mm) positions of the stage, e.g. np.round(np.arange(7.40, 7.65 + 1e-9, 0.005), 4).
    all_path : func_path
        the images are saved in all_path.raw_data_path as <arm>_Nz_<Nz>mm.npz (arr_0 : (rows, cols) uint16 if
        n_frames = 1, float32 mean of the n_frames else), metadata in all_path.subfolder_path/metadata_scan_Nz.json.
    pattern_to_display, scan_mode, Np, pattern_thickness, offset_vert, offset_horz :
        pattern of the DMD, as play_one_pattern ('gray_0' : first Walsh function, the whole light sheet).
    axis : str
        axis of the stage ('2' : the axis of the Nz of acquire).
    n_frames : int
        images averaged at each position.
    n_discard : int
        images read and discarded after each move (exposure started during the move).
    warmup_s : float
        (s) wait after the opening of the shutter, before the first position (the first image of a scan was
        overexposed on 2026-12-07).
    settle_s : float
        (s) wait after each move, added to the one of stage.move_axis.
    go_back : bool
        the stage comes back to its position before the scan.
    combi_params : Combiner_Parameters
        power and state of the lasers, saved in the metadata. None : not saved.
    object_name, description : str
        saved in the metadata.

    Returns
    -------
    stack : np.ndarray
        (len(Nz), rows, cols) images, float32.
    """
    import datetime
    from spas.DMD_module import play_one_pattern   # here : DMD_module imports acquisition_SPIM1D
    Nz = np.atleast_1d(np.asarray(Nz, dtype = float))
    arm = cam.arm
    start = stage.read_position(verbose = False)
    start_axis = float(start[list(stage.axes).index(axis)])
    bit_depth = cam.bit_depth()
    expo_s = cam.get("ExposureTime")
    t_est = len(Nz) * (n_frames + n_discard) * (expo_s + 0.05) + len(Nz) * (settle_s + 0.5) + warmup_s
    print('scan_Nz : ' + str(len(Nz)) + ' positions from ' + Nz_str(Nz[0]) + ' to ' + Nz_str(Nz[-1]) + ' mm (axis ' + axis +
          '), expected time ~ ' + str(int(t_est // 60)) + ' min ' + str(int(t_est % 60)) + ' s')
    stack = None
    measured = []
    t0 = time.time()
    mirror.set_position(arm, verbose = verbose)
    play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_params, pattern_to_display = pattern_to_display,
                     pattern_dim = '1D', scan_mode = scan_mode, Np = Np, pattern_thickness = pattern_thickness,
                     offset_vert = offset_vert, offset_horz = offset_horz)
    try:
        shutter.open()
        time.sleep(warmup_s)
        for (i, z) in enumerate(Nz):
            stage.move_axis(axis = axis, array_to_move = [z], verbose = False)
            time.sleep(settle_s)
            pos = float(stage.read_position(verbose = False)[list(stage.axes).index(axis)])
            measured.append(pos)
            for _ in range(n_discard):
                cam.snap()
            frames = np.stack([cam.snap() for _ in range(n_frames)])
            if frames.max() >= 2**bit_depth - 1:
                print('!!!!! Warning, saturation at Nz = ' + Nz_str(z) + ' mm !!!!!')
            img = frames[0] if n_frames == 1 else frames.astype(np.float32).mean(0)
            np.savez(all_path.raw_data_path + '/' + arm + '_Nz_' + Nz_str(z) + 'mm', img, allow_pickle = False)
            if stack is None:
                stack = np.empty((len(Nz),) + img.shape, dtype = np.float32)
            stack[i] = img
            if verbose:
                print('Nz = ' + Nz_str(z) + ' mm (measured ' + str(round(pos, 5)) + ' mm) : mean ' +
                      str(round(float(img.mean()), 1)) + ', max ' + str(int(img.max())) + '  [' + str(i + 1) + '/' + str(len(Nz)) + ']')
    finally:
        shutter.close()
        DMD.Halt()
        n_done = len(measured)
        metadata = {'date': datetime.datetime.now().isoformat(timespec = 'seconds'),
                    'type': 'scan_Nz (thickness of the light sheet)',
                    'object': object_name, 'description': description,
                    'arm': arm, 'axis': axis, 'Nz_mm': [float(Nz_str(z)) for z in Nz[:n_done]],
                    'Nz_measured_mm': measured, 'step_um': round(float(np.median(np.diff(Nz)) * 1000), 3) if len(Nz) > 1 else None,
                    'complete': n_done == len(Nz),
                    'stage_position_before_scan': {'axis ' + a: float(p) for a, p in zip(stage.axes, start)},
                    'pattern': {'pattern_to_display': pattern_to_display, 'scan_mode': scan_mode, 'Np': Np,
                                'pattern_thickness': pattern_thickness, 'offset_vert': offset_vert, 'offset_horz': offset_horz,
                                'offset_frame': 'pattern (diagonal steps, see spas.DMD_module.pattern_to_DMD_offsets)'},
                    'n_frames': n_frames, 'n_discard': n_discard, 'warmup_s': warmup_s, 'settle_s': settle_s,
                    'exposure_time_s': expo_s, 'total_time_s': round(time.time() - t0, 1),
                    'camera': json.loads(cam_params.to_json()) if hasattr(cam_params, 'to_json') else None,
                    'lasers': json.loads(combi_params.to_json()) if combi_params is not None else None}
        with open(Path(all_path.subfolder_path) / 'metadata_scan_Nz.json', 'w', encoding = 'utf8') as f:
            json.dump(metadata, f, ensure_ascii = False, indent = 4, default = str)
        if go_back:
            stage.move_axis(axis = axis, array_to_move = [start_axis], verbose = False)
        print('scan_Nz : ' + str(n_done) + ' / ' + str(len(Nz)) + ' positions in ' + str(round(time.time() - t0)) + ' s, saved in ' +
              all_path.raw_data_path)
    return stack


def walsh_pair(k: int) -> tuple:
    """Indexes (positive, negative) of the Walsh function k in the patterns Walsh_sparse_<thickness>x<Np> :
    pattern 0 = all the light sheet ON, 1 = all OFF, 2k / 2k+1 = Walsh function k positive / negative
    (k = Np / 2 - 1 : the finest one, patterns 126 / 127 for Np = 128)."""
    return (2 * k, 2 * k + 1)


def scan_offsets(DMD, DMD_initial_memory, cam, cam_params, obj_stage, shutter, mirror, offsets, all_path,
                 axis: str = 'horz', patterns = None, focus_pattern: int = 127,
                 scan_mode: str = 'Walsh_sparse', Np: int = 128, pattern_thickness: int = 16,
                 af_half_range: float = 0.3, af_step: float = 0.05,
                 zstack_half_range: float = 0.1, zstack_step: float = 0.025,
                 n_discard: int = 1, warmup_s: float = 5, combi_params = None,
                 object_name: str = '', description: str = '', verbose: bool = True) -> dict:
    """Light sheet moved on the DMD (offset of the pattern) : for each offset, autofocus of the collection objective
    on the image of focus_pattern, images of patterns at the best focus, and a z-stack of focus_pattern around it.

    Aim : find how far from the center of the DMD the light sheet stays sharp (2D Walsh patterns = several light
    sheets at different offsets) and which offset gives the sharpest light sheet. Sample : fluorescent cuvette
    (uniform), spatial camera (snapshot mode, triggered by the DMD that plays one pattern in loop).

    The offsets are done from the one closest to 0 outwards ; the autofocus of each offset starts from the best
    focus predicted by a straight line through the offsets already done (the nearest one if only one is done).

    The offsets are in the frame of the pattern (spas.DMD_module.pattern_to_DMD_offsets) : the 1D patterns are drawn
    along the diagonal of the DMD, 'horz' moves the light sheet across itself (along Nz, about 8.9 µm per step in the
    sample) and 'vert' along itself, in diagonal steps (one row of the pattern, 1 micromirror in both directions).

    Parameters
    ----------
    DMD, DMD_initial_memory :
        the DMD (init_DMD).
    cam, cam_params : AndorCam, its parameters
        camera of the images (cam_spat in general, snapshot mode).
    obj_stage : CollectObjStage
        stage of the collection objective (homed).
    shutter, mirror :
        shutter and flipping mirror (set to cam.arm).
    offsets : list of int
        (diagonal steps) shifts of the pattern in its own frame, e.g. range(-240, 241, 40) ; the 16 x 128 pattern
        is cropped by the edge of the DMD beyond +-248.
    all_path : func_path
        images in all_path.raw_data_path : <arm>_off<axis>_<+offset>_pat_<p>.npz (arr_0 : image uint16) and
        <arm>_off<axis>_<+offset>_zstack_pat_<focus_pattern>.npz (stack (nz, rows, cols) uint16, z_mm) ;
        metadata in all_path.subfolder_path/metadata_scan_offsets.json, written after each offset.
    axis : str
        'horz' (offset_horz : across the light sheet, along Nz) or 'vert' (offset_vert : along the light sheet).
    patterns : list of int
        patterns acquired at the best focus. None : 0 (all ON), 1 (all OFF) and the pairs (positive, negative) of the
        Walsh functions 1, 2, 4, 8, 16, 32 and Np / 2 - 1 (the finest one).
    focus_pattern : int
        pattern of the autofocus and of the z-stack (127 : finest Walsh function, negative).
    af_half_range, af_step : float
        (mm) coarse scan of the autofocus (see CollectObjStage.autofocus).
    zstack_half_range, zstack_step : float
        (mm) z-stack of focus_pattern around the best focus ; zstack_half_range = 0 : no z-stack.
    n_discard : int
        images discarded after each change of pattern or move of the objective.
    warmup_s : float
        (s) wait after the opening of the shutter.
    combi_params : Combiner_Parameters
        power and state of the lasers, saved in the metadata.

    Returns
    -------
    results : dict
        {offset: {'focus_mm', 'sharpness', 'zstack_z_mm', 'zstack_sharpness'}}.
    """
    import datetime
    from spas.DMD_module import play_one_pattern, pattern_to_DMD_offsets
    from spas.stage_collect_obj_module import sharpness
    if axis not in ('horz', 'vert'):
        raise ValueError("axis must be 'horz' or 'vert'")
    if patterns is None:
        patterns = [0, 1] + [p for k in (1, 2, 4, 8, 16, 32, Np // 2 - 1) for p in walsh_pair(k)]
    patterns = [int(p) for p in patterns]
    offsets = sorted({int(o) for o in offsets}, key = lambda o: (abs(o), o))   # 0, then outwards
    arm = cam.arm
    focus_start = obj_stage.read_position()
    results = {}
    t0 = time.time()

    def name(o):
        return arm + '_off' + axis + '_' + f'{o:+04d}'

    def dmd_offsets(o):
        return list(pattern_to_DMD_offsets(o if axis == 'vert' else 0, o if axis == 'horz' else 0,
                                           '../Patterns/1D/' + scan_mode + '_' + str(pattern_thickness) + 'x' + str(Np)))

    def show(p, o):
        DMD.Halt()
        play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_params, pattern_to_display = 'gray_' + str(p),
                         pattern_dim = '1D', scan_mode = scan_mode, Np = Np, pattern_thickness = pattern_thickness,
                         offset_vert = o if axis == 'vert' else 0, offset_horz = o if axis == 'horz' else 0)
        for _ in range(n_discard):
            cam.snap()

    def save_metadata(complete):
        metadata = {'date': datetime.datetime.now().isoformat(timespec = 'seconds'),
                    'type': 'scan_offsets (sharpness of the light sheet vs offset of the pattern on the DMD)',
                    'object': object_name, 'description': description, 'arm': arm, 'axis': axis,
                    'offsets': offsets, 'offsets_done': list(results.keys()), 'complete': complete,
                    'offset_frame': 'pattern (diagonal steps, see spas.DMD_module.pattern_to_DMD_offsets)',
                    'dmd_offsets_vert_horz': {str(o): dmd_offsets(o) for o in offsets},
                    'patterns': patterns, 'focus_pattern': focus_pattern,
                    'pattern': {'scan_mode': scan_mode, 'Np': Np, 'pattern_thickness': pattern_thickness},
                    'autofocus': {'half_range_mm': af_half_range, 'step_mm': af_step},
                    'zstack': {'half_range_mm': zstack_half_range, 'step_mm': zstack_step},
                    'n_discard': n_discard, 'objective_position_before_scan_mm': focus_start,
                    'results': {str(o): r for o, r in results.items()},
                    'exposure_time_s': cam.get("ExposureTime"), 'total_time_s': round(time.time() - t0, 1),
                    'camera': json.loads(cam_params.to_json()) if hasattr(cam_params, 'to_json') else None,
                    'lasers': json.loads(combi_params.to_json()) if combi_params is not None else None}
        with open(Path(all_path.subfolder_path) / 'metadata_scan_offsets.json', 'w', encoding = 'utf8') as f:
            json.dump(metadata, f, ensure_ascii = False, indent = 4, default = str)

    print('scan_offsets : ' + str(len(offsets)) + ' offsets (' + axis + ') ' + str(offsets) + ', ' + str(len(patterns)) +
          ' patterns at the best focus, z-stack of the pattern ' + str(focus_pattern))
    mirror.set_position(arm, verbose = verbose)
    try:
        shutter.open()
        time.sleep(warmup_s)
        for o in offsets:
            t_o = time.time()
            # autofocus on focus_pattern, from the best focus predicted by the offsets already done
            if len(results) >= 2:
                done = sorted(results)
                fit = np.polyfit(done, [results[d]['focus_mm'] for d in done], 1)
                obj_stage.move_to(float(np.polyval(fit, o)))
            elif results:
                nearest = min(results, key = lambda d: abs(d - o))
                obj_stage.move_to(results[nearest]['focus_mm'])
            show(focus_pattern, o)
            focus = float(obj_stage.autofocus(cam, half_range = af_half_range, step = af_step))
            img = cam.snap()
            results[o] = {'focus_mm': focus, 'sharpness': sharpness(img)}
            np.savez(all_path.raw_data_path + '/' + name(o) + '_pat_' + str(focus_pattern), img, allow_pickle = False)
            # the other patterns at the best focus
            for p in patterns:
                if p == focus_pattern:
                    continue
                show(p, o)
                img = cam.snap()
                if img.max() >= 2**cam.bit_depth() - 1:
                    print('!!!!! Warning, saturation : offset ' + str(o) + ', pattern ' + str(p) + ' !!!!!')
                np.savez(all_path.raw_data_path + '/' + name(o) + '_pat_' + str(p), img, allow_pickle = False)
            # z-stack of focus_pattern around the best focus
            if zstack_half_range > 0:
                show(focus_pattern, o)
                z = np.round(np.arange(focus - zstack_half_range, focus + zstack_half_range + zstack_step / 2, zstack_step), 4)
                stack = []
                obj_stage._approach(float(z[0]))   # from below, as the autofocus (backlash)
                for zi in z:
                    obj_stage.move_to(float(zi))
                    for _ in range(n_discard):
                        cam.snap()
                    stack.append(cam.snap())
                stack = np.stack(stack)
                np.savez(all_path.raw_data_path + '/' + name(o) + '_zstack_pat_' + str(focus_pattern), stack = stack, z_mm = z)
                results[o]['zstack_z_mm'] = z.tolist()
                results[o]['zstack_sharpness'] = [sharpness(s) for s in stack]
                obj_stage._approach(focus)
                obj_stage.move_to(focus)
            save_metadata(False)
            print('offset ' + f'{o:+d}' + ' : best focus ' + str(round(focus, 4)) + ' mm, sharpness ' + f'{results[o]["sharpness"]:.4g}' +
                  ' (' + str(round(time.time() - t_o)) + ' s) [' + str(len(results)) + '/' + str(len(offsets)) + ']')
    finally:
        shutter.close()
        DMD.Halt()
        save_metadata(len(results) == len(offsets))
        print('scan_offsets : ' + str(len(results)) + ' / ' + str(len(offsets)) + ' offsets in ' + str(round(time.time() - t0)) +
              ' s, saved in ' + all_path.raw_data_path)
    return results


def scan_focus_Nz(DMD, DMD_initial_memory, cam, cam_params, stage, obj_stage, shutter, mirror, Nz, all_path,
                  axis: str = '2', focus_pattern: int = 127, scan_mode: str = 'Walsh_sparse', Np: int = 128,
                  pattern_thickness: int = 16, offset_vert: int = 0, offset_horz: int = 0,
                  af_half_range: float = 0.2, af_step: float = 0.05, slope0: float = 0.0, min_signal: float = 0.3, max_outside: int = 2,
                  n_discard: int = 1, warmup_s: float = 5, settle_s: float = 0.5, go_back: bool = True,
                  mode: str = 'linear', backlash_mm: float = 0.1,
                  combi_params = None, object_name: str = '', description: str = '', verbose: bool = True) -> dict:
    """Calibration of the collection objective vs Nz : the PI stage scans the cuvette along Nz (its thickness) and
    the collection objective is focused (autofocus) on the light sheet at each position.

    The current position of the PI stage must be inside the cuvette, with the image focused by hand or with the
    autofocus : autofocus there (reference of the signal and of the first prediction).

    mode = 'linear' (default) : then the stage goes to Nz[0] (reached from below, backlash_mm) and does all the
    positions in increasing order, from one edge of the cuvette to the other, in one direction : no return in the
    middle of the scan (the scan of 2026-12-10 in 'center_out' had a jump of 156 µm between its two parts). The
    reference of the start is not in the results. The first position is predicted with slope0 from the start.
    Before the first position inside the cuvette, the positions outside it are skipped without ending the scan.

    mode = 'center_out' (scan of 2026-12-10) : autofocus at the start (in the results), then the positions of Nz above it in increasing order, then the
    stage comes back and does the positions below it in decreasing order. The objective is moved to the focus
    extrapolated (straight line) from the 2 previous positions of the same side (slope0 from the start for the
    first one), the signal is measured there, then the autofocus starts from it.
    At each position, the signal of the light sheet (pattern 0 - pattern 1 : all ON - all OFF) is compared with the
    one of the start : below min_signal of it, the light sheet is outside the cuvette (or in its wall), no autofocus ;
    after max_outside such positions in a row, the rest of the side is skipped.

    Parameters
    ----------
    DMD, DMD_initial_memory :
        the DMD (init_DMD).
    cam, cam_params : AndorCam, its parameters
        camera of the images (cam_spat, snapshot mode : the DMD triggers it).
    stage : PIStage
        moved along axis ; obj_stage : CollectObjStage (homed).
    shutter, mirror :
        shutter and flipping mirror (set to cam.arm).
    Nz : array
        (mm) positions of the PI stage, e.g. np.round(np.arange(2, 12 + 1e-9, 0.25), 3) ; the positions outside the
        travel range of the axis are removed.
    all_path : func_path
        images in all_path.raw_data_path : <arm>_Nz_<Nz>mm_pat_<p>.npz (p = 0, 1 at the predicted focus, focus_pattern
        at the best focus) ;
        metadata in all_path.subfolder_path/metadata_scan_focus_Nz.json, written after each position.
    axis : str
        axis of the PI stage ('2' : the Nz of acquire).
    focus_pattern : int
        pattern of the autofocus (127 : finest Walsh function, negative, of Walsh_sparse 16 x 128).
    scan_mode, Np, pattern_thickness, offset_vert, offset_horz :
        patterns of the DMD, as play_one_pattern.
    af_half_range, af_step : float
        (mm) coarse scan of the autofocus (see CollectObjStage.autofocus), extended if the focus is at its edge.
    slope0 : float
        (mm of objective per mm of Nz) expected slope, for the prediction of the first position of each side
        (-0.27 measured with the fluorescent cuvette on 2026-12-10). The default is 0 : focus of the start.
    min_signal : float
        fraction of the signal of the start below which a position is outside the cuvette.
    max_outside : int
        positions outside the cuvette in a row after which the rest of the side is skipped.
    n_discard : int
        images discarded after each change of pattern.
    warmup_s : float
        (s) wait after the opening of the shutter ; settle_s : (s) wait after each move of the PI stage.
    go_back : bool
        the PI stage and the objective come back to their positions of the start.
    combi_params : Combiner_Parameters
        power and state of the lasers, saved in the metadata.

    Returns
    -------
    results : dict
        {Nz: {'Nz_measured_mm', 'inside', 'signal', 'predicted_mm', 'focus_mm', 'sharpness'}} ('focus_mm' None outside).
        The reference of the start is in the metadata ('start').
    """
    import datetime
    from spas.DMD_module import play_one_pattern
    from spas.stage_collect_obj_module import sharpness
    i_axis = list(stage.axes).index(axis)
    Nz = np.unique(np.round(np.atleast_1d(np.asarray(Nz, dtype = float)), 4))
    (low, high) = (float(stage.pidevice.qTMN(axis)[axis]), float(stage.pidevice.qTMX(axis)[axis]))
    if np.any((Nz < low) | (Nz > high)):
        print('Warning, scan_focus_Nz : positions outside the travel range ' + str(low) + ' - ' + str(high) + ' mm removed')
        Nz = Nz[(Nz >= low) & (Nz <= high)]
    Nz_start = float(stage.read_position(verbose = False)[i_axis])
    obj_start = obj_stage.read_position()
    if mode == 'linear':
        sides = [Nz]                                                         # one edge to the other, increasing
    elif mode == 'center_out':
        sides = [Nz[Nz > Nz_start + 1e-4], Nz[Nz < Nz_start - 1e-4][::-1]]   # above the start (increasing), below (decreasing)
    else:
        raise ValueError("mode must be 'linear' or 'center_out'")
    start = {}
    arm = cam.arm
    results = {}
    t0 = time.time()
    displayed = [None]

    def show(p):
        if displayed[0] == p:
            return
        DMD.Halt()
        play_one_pattern(DMD, DMD_initial_memory, cam_Par = cam_params, pattern_to_display = 'gray_' + str(p),
                         pattern_dim = '1D', scan_mode = scan_mode, Np = Np, pattern_thickness = pattern_thickness,
                         offset_vert = offset_vert, offset_horz = offset_horz)
        displayed[0] = p
        for _ in range(n_discard):
            cam.snap()

    def snap(p, z):
        show(p)
        img = cam.snap()
        if img.max() >= 2**cam.bit_depth() - 1:
            print('!!!!! Warning, saturation : Nz = ' + Nz_str(z) + ' mm, pattern ' + str(p) + ' !!!!!')
        np.savez(all_path.raw_data_path + '/' + arm + '_Nz_' + Nz_str(z) + 'mm_pat_' + str(p), img, allow_pickle = False)
        return img

    def signal(z):
        """mean of (all ON - all OFF) : fluorescence of the light sheet in the cuvette."""
        return float(snap(0, z).astype(np.float64).mean() - snap(1, z).astype(np.float64).mean())

    def focus_at(z, predicted):
        obj_stage._approach(float(np.clip(predicted, *obj_stage.travel)))   # already there, except at the start
        show(focus_pattern)
        focus = float(obj_stage.autofocus(cam, half_range = af_half_range, step = af_step))
        img = snap(focus_pattern, z)
        return focus, sharpness(img)

    def save_metadata(complete):
        metadata = {'date': datetime.datetime.now().isoformat(timespec = 'seconds'),
                    'type': 'scan_focus_Nz (focus of the collection objective vs Nz of the PI stage)',
                    'object': object_name, 'description': description, 'arm': arm, 'axis': axis,
                    'mode': mode, 'Nz_mm': Nz.tolist(), 'Nz_start_mm': Nz_start, 'objective_start_mm': obj_start, 'start': start,
                    'complete': complete,
                    'pattern': {'scan_mode': scan_mode, 'Np': Np, 'pattern_thickness': pattern_thickness, 'focus_pattern': focus_pattern,
                                'offset_vert': offset_vert, 'offset_horz': offset_horz,
                                'offset_frame': 'pattern (diagonal steps, see spas.DMD_module.pattern_to_DMD_offsets)'},
                    'autofocus': {'half_range_mm': af_half_range, 'step_mm': af_step, 'slope0': slope0},
                    'min_signal': min_signal, 'max_outside': max_outside, 'n_discard': n_discard,
                    'warmup_s': warmup_s, 'settle_s': settle_s, 'backlash_mm': backlash_mm,
                    'results': {Nz_str(z): r for z, r in sorted(results.items())},
                    'exposure_time_s': cam.get("ExposureTime"), 'total_time_s': round(time.time() - t0, 1),
                    'camera': json.loads(cam_params.to_json()) if hasattr(cam_params, 'to_json') else None,
                    'lasers': json.loads(combi_params.to_json()) if combi_params is not None else None}
        with open(Path(all_path.subfolder_path) / 'metadata_scan_focus_Nz.json', 'w', encoding = 'utf8') as f:
            json.dump(metadata, f, ensure_ascii = False, indent = 4, default = str)

    print('scan_focus_Nz : ' + str(len(Nz)) + ' positions from ' + Nz_str(Nz[0]) + ' to ' + Nz_str(Nz[-1]) + ' mm (axis ' + axis +
          '), mode ' + mode + ', start at ' + Nz_str(Nz_start) + ' mm' +
          (' : ' + str(len(sides[0])) + ' above, ' + str(len(sides[1])) + ' below' if mode == 'center_out' else ''))
    mirror.set_position(arm, verbose = verbose)
    try:
        shutter.open()
        time.sleep(warmup_s)
        # reference : start position
        signal_ref = signal(Nz_start)
        if signal_ref <= 0:
            raise RuntimeError('scan_focus_Nz : no signal at the start position (all ON - all OFF = ' + f'{signal_ref:.1f}' +
                               ') : put the light sheet inside the fluorescent cuvette before the scan')
        focus, sharp = focus_at(Nz_start, obj_start)
        start.update({'Nz_mm': Nz_start, 'signal': signal_ref, 'focus_mm': focus, 'sharpness': sharp})
        if mode == 'center_out':
            results[Nz_start] = {'Nz_measured_mm': Nz_start, 'inside': True, 'signal': signal_ref, 'predicted_mm': obj_start,
                                 'focus_mm': focus, 'sharpness': sharp}
        save_metadata(False)
        print('Nz = ' + Nz_str(Nz_start) + ' mm (start) : focus ' + f'{focus:.4f}' + ' mm, signal ' + f'{signal_ref:.1f}')
        if mode == 'linear' and Nz[0] - backlash_mm >= low:
            stage.move_axis(axis = axis, array_to_move = [float(Nz[0] - backlash_mm)], verbose = False)   # Nz[0] reached from below
        for side in sides:
            # inside positions of this side : from the start outwards (center_out), none yet (linear : the start is a reference only)
            done = [(Nz_start, focus)] if mode == 'center_out' else []
            inside_seen = mode == 'center_out'
            n_out = 0
            for z in side:
                if n_out >= max_outside and inside_seen:
                    print('scan_focus_Nz : ' + str(max_outside) + ' positions outside the cuvette in a row, the side ends at ' +
                          Nz_str(z) + ' mm')
                    break
                t_z = time.time()
                stage.move_axis(axis = axis, array_to_move = [float(z)], verbose = False)
                time.sleep(settle_s)
                pos = float(stage.read_position(verbose = False)[i_axis])
                if len(done) >= 2:
                    (z1, f1), (z2, f2) = done[-2], done[-1]
                    predicted = f2 + (f2 - f1) / (z2 - z1) * (z - z2)
                elif done:
                    predicted = done[-1][1] + slope0 * (z - done[-1][0])
                else:
                    predicted = focus + slope0 * (z - Nz_start)   # from the reference of the start
                # signal measured at the predicted focus (otherwise the image is blurred after a long move)
                obj_stage._approach(float(np.clip(predicted, *obj_stage.travel)))
                s = signal(z)
                inside = s >= min_signal * signal_ref
                r = {'Nz_measured_mm': pos, 'inside': bool(inside), 'signal': s, 'predicted_mm': float(predicted),
                     'focus_mm': None, 'sharpness': None}
                if inside:
                    n_out = 0
                    inside_seen = True
                    r['focus_mm'], r['sharpness'] = focus_at(z, predicted)
                    done.append((float(z), r['focus_mm']))
                else:
                    n_out += 1
                results[float(z)] = r
                save_metadata(False)
                if verbose:
                    print('Nz = ' + Nz_str(z) + ' mm (measured ' + str(round(pos, 4)) + ') : signal ' + f'{s:.1f}' + ' (' +
                          f'{s / signal_ref:.0%}' + ' of the start), ' +
                          ('focus ' + f'{r["focus_mm"]:.4f}' + ' mm (predicted ' + f'{predicted:.4f}' + ')' if inside else 'outside the cuvette') +
                          ' (' + str(round(time.time() - t_z)) + ' s) [' + str(len(results)) + '/' + str(len(Nz) + (mode == 'center_out')) + ']')
    finally:
        shutter.close()
        DMD.Halt()
        save_metadata(all(float(z) in results for z in Nz))
        if go_back:
            stage.move_axis(axis = axis, array_to_move = [Nz_start], verbose = False)
            obj_stage._approach(start.get('focus_mm', obj_start))
        print('scan_focus_Nz : ' + str(len(results)) + ' positions in ' + str(round(time.time() - t0)) + ' s, saved in ' +
              all_path.subfolder_path)
    return results


def Nz_str(Nz: float) -> str:
    """Position Nz (mm) rounded to 3 decimals (1 µm) for the file names and metadata.json : 7.199999999999999 -> '7.2'."""
    return str(round(float(Nz), 3))


def runCam_thread(cam,acquisition_params, DMD_params, all_path, NR: int = 0, iLc: int = 0, NA: int = 0, first_acqui: bool = True, verbose: bool = False): 
    """Acquire video with the Ximea camera in a thread

    Parameters:
    ----------
    cam (obj): 
        a object to drive the Ximea camera
    acquisition_params (class):
        the class of the acquisition parameters
    NR (int):
        the increment of the number of repetitions (default = 1)
    iLc (int):
        the increment of the central wavenlength and grating number (default = 1)
    NA (int):
        the increment of the number of averages (default = 1)
    first_acqui (bool):
        a boolean to start the video acquistion just at the first call. (default = True)
        
    Returns:
    -------
        None.
    """
    # acquisition_params.receive_last_trig_spat = False
    exp_time = cam.get("ExposureTime")
    acquisition_params.receive_last_trig_spec = False
    arm = cam.arm
    file_name = raw_file_name(arm, acquisition_params, NR, iLc, NA)
    ####################### start data acquisition ############################
    cam.setup_acquisition(nframes = acquisition_params.pattern_amount) 
    if first_acqui:
        print('Starting ' + arm + ' data acquisition...\n')
        cam.start_acquisition()
        
    start_chrono = time.time()
    i = 0
    # acquire snapshot
    if cam.snapshot_mode:
        data_np = np.zeros((cam.get("AOIHeight"), cam.get("AOIWidth"), 1), dtype=np.uint16)
        timestamps = np.zeros((1),dtype=np.float64)
        ############## wait for next frame and read it #################
        data_np = cam.read_frame(timeout = exp_time + 5) # wait for the next available frame and read it
        timestamps[0] = cam.last_timestamp
        
        outp = all_path.raw_data_path + '/' + file_name
        np.savez(outp, data_np, allow_pickle = False)
        
        if arm == "spatial":
            acquisition_params.receive_last_trig_spat = True
            acquisition_params.spat_timestamps = timestamps
        elif arm == "spectral":
            acquisition_params.receive_last_trig_spec = True
            acquisition_params.spec_timestamps = timestamps
            acquisition_params.pattern_amount = 1
            return data_np
        
    # acquire all the frames
    else:
        bar = Bar('Processing', max = acquisition_params.pattern_amount)
        timestamps = np.zeros((acquisition_params.pattern_amount),dtype=np.float64)        
        # data_np = np.empty((acquisition_params.pattern_amount, cam.get("AOIHeight"), cam.get("AOIWidth")), dtype=np.int16)  
        data_np = np.zeros((cam.get("AOIHeight"), cam.get("AOIWidth"), acquisition_params.pattern_amount), dtype=np.uint16)
        
        while True: 
            counter_time = time.time() - start_chrono
            if i >= acquisition_params.pattern_amount:
                # data_np = np.transpose(data_np, (1, 2, 0))
                outp = all_path.raw_data_path + '/' + file_name
                np.savez(outp, data_np, allow_pickle = False)
                
                if arm == 'spectral':
                    acquisition_params.receive_last_trig_spec = True
                    acquisition_params.spec_timestamps = timestamps
                elif arm == 'spatial':
                    acquisition_params.receive_last_trig_spat = True
                    acquisition_params.spat_timestamps = timestamps
                print('\n iteration reach (' + arm + ') : ' + str(i + 1) + ' in the thread \n')
                check_timestamps(timestamps, arm)

                bar.finish()
                return data_np
                break
            elif counter_time > math.ceil(acquisition_params.pattern_amount * DMD_params.picture_time_us / 1e6) + 4:
                raise RuntimeError(arm + ' camera: ' + str(i) + ' / ' + str(acquisition_params.pattern_amount) + ' frames received after ' +
                                   str(math.ceil(acquisition_params.pattern_amount * DMD_params.picture_time_us / 1e6) + 4) + ' s')
            else:
                ############## wait for next frame and read it #################
                # the DMD is started some seconds after this thread (time.sleep in acquire),
                # so the timeout of the first frame is longer
                if i == 0:
                    timeout = exp_time + 10
                else:
                    timeout = exp_time + 2
                try:
                    data = cam.read_frame(timeout = timeout) # wait for the next available frame and read it
                except (RuntimeError, TimeoutError):
                    # diagnostic: are the lost frames spread over the acquisition (timing) or at the end ?
                    print('\n' + arm + ' camera: ' + str(i) + ' / ' + str(acquisition_params.pattern_amount) + ' frames received')
                    if i > 1:
                        periods = np.diff(timestamps[:i]) * 1e3
                        print('period between the received frames (ms): median = ' + str(round(np.median(periods), 3)) +
                              ', min = ' + str(round(np.min(periods), 3)) + ', max = ' + str(round(np.max(periods), 3)) +
                              ' (picture time of the DMD = ' + str(DMD_params.picture_time_us / 1e3) + ' ms)')
                        check_timestamps(timestamps[:i], arm)
                    raise
                if i == 0:
                    # the total duration of the acquisition is measured from the first frame
                    start_chrono = time.time()
                ################### timestamp #################################
                timestamps[i] = cam.last_timestamp
                ################### get image data as numpy array #########################
                data_np[:, :, i] = data

                i = i + 1

                bar.next()
    

def check_timestamps(timestamps: np.ndarray, arm: str) -> bool:
    """Check that the frames are regularly spaced in time, a longer period means a lost trigger (frame).

    Parameters
    ----------
    timestamps : np.ndarray
        the timestamps (s) of the frames, from the clock of the camera.
    arm : str
        'spatial' or 'spectral', for the message.

    Returns
    -------
    True if no frame seems lost.
    """
    periods = np.diff(timestamps)
    if len(periods) < 2:
        return True

    median_period = np.median(periods)
    late_frames = np.where(periods > 1.5 * median_period)[0] + 1
    if len(late_frames) > 0:
        print('!!!!! Warning, ' + arm + ' camera: the period between frames is ' + str(round(median_period * 1e3, 3)) +
              ' ms but it is longer before the frame(s) ' + str(late_frames.tolist()) + ' : trigger(s) probably lost !!!!!')
        return False

    return True


def check_trigger_timing(cam, DMD_params) -> bool:
    """Check that the period of the DMD patterns is long enough for the camera to receive all the triggers.

    Without Overlap, a trigger received while the previous frame is read out is ignored by the camera,
    so the frame is lost.

    Returns
    -------
    True if the timing is correct.
    """
    min_period = cam.min_trigger_period()
    picture_time = DMD_params.picture_time_us / 1e6
    if picture_time < min_period:
        print('!!!!! Warning, the picture time of the DMD (' + str(round(picture_time * 1e3, 3)) + ' ms) is shorter than the exposure + readout time of the ' +
              cam.arm + ' camera (' + str(round(min_period * 1e3, 3)) + ' ms): some triggers will be ignored and frames lost.' +
              ' Increase add_illumination_time in setup_DMD or reduce the exposure time / the AOI height !!!!!')
        return False

    print('trigger timing ok for the ' + cam.arm + ' camera: picture time of the DMD = ' + str(round(picture_time * 1e3, 3)) +
          ' ms >= exposure + readout time = ' + str(round(min_period * 1e3, 3)) + ' ms')
    return True


class CamThread(threading.Thread):
    """Thread that acquires the frames of a camera. If an error occurs, it is stored in self.error
    and self.finished is set anyway, so that the main loop does not wait forever."""
    def __init__(self, *args):
        super().__init__()
        self.args = args
        self.data_np = None
        self.error = None
        self.finished = threading.Event()

    def run(self):
        try:
            self.data_np = runCam_thread(*self.args)
        except Exception as e:
            self.error = e
        finally:
            self.finished.set()


def wait_cam_thread(cam_thread: CamThread, DMD, shutter, cams: list):
    """Wait for the end of the camera thread. If an error occurred in the thread, the DMD, the shutter
    and the cameras are stopped and the error is raised."""
    while not cam_thread.finished.is_set():
        time.sleep(0.01)   # laisse Windows respirer

    if cam_thread.error is not None:
        DMD.Halt()
        shutter.close()
        for cam in cams:
            cam.stop_acquisition()
        raise RuntimeError('acquisition aborted: ' + str(cam_thread.error)) from cam_thread.error


def switch_lasers(combi, states: dict, context: str = '', n_tries: int = 3, wait_s: float = 1):
    """Switch the lasers of the combiner and check their state.

    For each laser, the command (laser_on / laser_off) is sent then the state is read back (combi.read_laser) ;
    if it is not the requested one, the command and the reading are repeated, n_tries times at most.
    The acquisition is not stopped : a warning is printed if the state is still wrong.
    The driver of the combiner does not raise an error when a command fails (it only logs it), hence the reading.

    Parameters
    ----------
    states : dict
        {laser (nm): 'ON' or 'OFF'}.
    context : str
        beginning of the printed messages (e.g. 'Lc = 611 nm').
    """
    for laser_nm, state in states.items():
        wanted = (state == 'ON')
        read_state = None
        for i_try in range(1, n_tries + 1):
            try:
                if wanted:
                    combi.laser_on(laser_nm)
                else:
                    combi.laser_off(laser_nm)
            except Exception as e:
                print('!!!!! Warning, ' + context + ' : laser ' + str(laser_nm) + ' nm ' + state + ' command failed (' + str(e) + ') !!!!!')
            time.sleep(wait_s)
            try:
                (power_percent, read_state) = combi.read_laser(laser_nm)
            except Exception as e:
                print('!!!!! Warning, ' + context + ' : state of the laser ' + str(laser_nm) + ' nm not read (' + str(e) + ') !!!!!')
                (power_percent, read_state) = (None, None)
            read_str = '?' if read_state is None else ('ON' if read_state else 'OFF')
            power_str = '' if power_percent is None else ', ' + f"{power_percent:.3g}" + ' %'
            print(context + ' : laser ' + str(laser_nm) + ' nm ' + state + ' (try ' + str(i_try) + ' / ' + str(n_tries) +
                  ', state read : ' + read_str + power_str + ')')
            if read_state is not None and bool(read_state) == wanted:
                break
        else:
            print('!!!!! Warning, ' + context + ' : laser ' + str(laser_nm) + ' nm still not ' + state + ' after ' +
                  str(n_tries) + ' tries (state read : ' + read_str + '), the acquisition continues !!!!!')


def record_lasers(combi, acquisition_params, key: str):
    """Read the power and the state of all the lasers (combi.get_params) after a switch and store them in
    acquisition_params.lasers_state[key], saved in metadata.json (combi_params is the state before acquire)."""
    try:
        lasers = combi.get_params(verbose = True).lasers
    except Exception as e:
        print('!!!!! Warning, state of the lasers not read (' + str(e) + ') !!!!!')
        return
    if acquisition_params.lasers_state is None:
        acquisition_params.lasers_state = {}
    acquisition_params.lasers_state[key] = {f"{laser['wavelength_nm']:g}nm": {'state': laser['state'],
                                                                               'power_mW': laser['power_mW'],
                                                                               'power_percent': laser['power_percent']}
                                            for laser in lasers}


def keep_system_awake(func):
    """Decorator: prevent Windows from going to sleep (System Idle) while func runs.

    The idle sleep timer only counts user inputs (keyboard, mouse), not a running program:
    a long acquisition without any user action can be interrupted by the sleep of the PC
    (the camera thread then stops and the frames are lost). SetThreadExecutionState asks Windows
    to stay awake, the normal state is restored at the end, even after an error.
    """
    import ctypes
    import functools

    ES_CONTINUOUS      = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        kernel32 = getattr(getattr(ctypes, 'windll', None), 'kernel32', None)
        if kernel32 is not None:
            kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        try:
            return func(*args, **kwargs)
        finally:
            if kernel32 is not None:
                kernel32.SetThreadExecutionState(ES_CONTINUOUS)

    return wrapper


def lasers_off_at_the_end(func):
    """Decorator of acquire : all the lasers of the combiner are switched OFF at the end of the acquisition,
    also if it is stopped by an error or interrupted, when the argument combi is given and lasers_off is True."""
    import functools
    import inspect

    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        try:
            return func(*args, **kwargs)
        finally:
            combi = arguments.arguments.get('combi')
            if combi is not None and arguments.arguments.get('lasers_off', True):
                try:
                    combi.all_off()
                    print('end of the acquisition : all the lasers are OFF')
                except Exception as e:
                    print('!!!!! Warning, the lasers were not switched OFF at the end of the acquisition (' + str(e) + ') !!!!!')

    return wrapper


@keep_system_awake
@lasers_off_at_the_end
def acquire(DMD: ALP4,
            DMD_params,
            cam_spat: AndorCam,
            cam_spat_params,
            cam_spec: AndorCam,
            cam_spec_params,
            spectrograph,
            spectrograph_params,
            stage,
            shutter,
            mirror,
            acquisition_params,
            all_path,
            verbose,
            acquisition_arm,
            combi_params = None,
            combi = None,
            laser_switch: dict = {511: {473: 'ON', 561: 'OFF'}, 611: {473: 'OFF', 561: 'ON'}},
            laser_wait_s: float = 120,
            skip_existing: bool = False,
            spatial_lasers: dict = None,
            lasers_off: bool = True,
            obj_follow = None):
    """
    

    Parameters
    ----------
    DMD : ALP4
        DESCRIPTION.
    DMD_params : DMDParameters
        DESCRIPTION.
    cam_spat : xiapi
        DESCRIPTION.
    cam_spat_params : cam_Parameters
        DESCRIPTION.
    cam_spec : xiapi
        DESCRIPTION.
    cam_spec_params : cam_Parameters
        DESCRIPTION.
    spectrograph : TYPE, optional
        DESCRIPTION. The default is spectrograph.
    spectrograph_params : TYPE, optional
        DESCRIPTION. The default is spectrograph_params.
    stage: class.
        DESCRIPTION. To control the PI stage for a 3D acquisition
    shutter: Class.
        DESCRIPTION. To control the shutter
    mirror: Class.
        DESCRIPTION. To control the flipping mirror MFF101
    acquisition_params : TYPE, optional
        DESCRIPTION. The default is acquisition_params.
        
    acquisition_arm: str.
        specify which arm acquisiton is used, spectral or spatial
    combi_params: Combiner_Parameters.
        Power and ON/OFF state of the lasers of the combiner (combi.get_params()), saved in the metadata.
        None : read from combi if given, else not saved.
    combi: Class.
        To control the laser combiner. If combi_params is None, the power and the ON/OFF state of the
        lasers are read at the beginning of the acquisition. Also used to switch the lasers with laser_switch.
    laser_switch: dict.
        {central wavelength Lc (nm): {laser (nm): 'ON' or 'OFF'}} : before the acquisitions of this Lc, the lasers
        are switched (only if combi is given). Default : Lc 511 nm -> 473 ON, 561 OFF ; Lc 611 nm -> 473 OFF, 561 ON.
    laser_wait_s: float.
        (s) waiting time after a switch for the lasers to stabilize (shutter closed meanwhile).
    skip_existing: bool.
        True : to complete an interrupted acquisition. The spectral acquisitions whose raw data file already
        exists in all_path.raw_data_path are not acquired again but loaded (no stage move, and no grating change
        nor laser switch if all the positions of a Lc exist). The spatial acquisitions are then done for all the
        positions Nz, and the metadata are saved with all the Nz and Lc. Keep the same data_name, Nz and Lc
        as the interrupted acquisition. False (default) : everything is acquired, the existing files are overwritten.
    spatial_lasers: dict.
        {laser (nm): 'ON' or 'OFF'} : lasers switched before the spatial acquisitions done after the spectral ones
        (only if combi is given), followed by laser_wait_s. None (default) : the lasers are left as they are.
    lasers_off: bool.
        True (default) : all the lasers of the combiner are switched OFF at the end of the acquisition, also after
        an error or an interruption (only if combi is given). False : the lasers are left as they are.
    obj_follow: ObjFollowNz.
        the collection objective follows the PI stage along Nz : moved by obj_follow.move(Nz) after each move of
        the PI stage, before the acquisition (calibration of main_SPIM1D_calib_collect-obj, see
        spas.stage_collect_obj_module.ObjFollowNz), its moves are saved in metadata_obj_follow_Nz.json.
        The default is None : the objective does not move.

    Returns
    -------
    None.

    """   

    total_loop = acquisition_params.NRepetitions * acquisition_params.NAverages * len(acquisition_params.Lc)
    # total_iter = acquisition_params.pattern_amount * total_loop
    first_acqui = True
    boucle = 0
    begin_acqui = time.time()
    raw_data_arr = None
    acq_aborded = False

    def existing_file(iNR, iLc, NA):
        """Path of the spectral raw data file already acquired, None if it must be acquired."""
        if not skip_existing or acquisition_arm != 'spectral':
            return None
        return find_raw_file(all_path.raw_data_path, 'spectral', acquisition_params, iNR, iLc, NA)

    def store(raw_data, iNR, iLc, NA):
        """Store the frames of one acquisition in raw_data_arr (allocated at the first one)."""
        nonlocal raw_data_arr
        if raw_data_arr is None:
            if raw_data is not None:
                raw_data_arr = np.empty((raw_data.shape + (acquisition_params.NAverages,
                                                           len(acquisition_params.Lc),
                                                           acquisition_params.NRepetitions)), dtype=np.uint16)
            elif acquisition_arm == 'spatial':
                raw_data_arr = np.empty((cam_spat.get("AOIHeight"),
                                         cam_spat.get("AOIWidth"),
                                         acquisition_params.pattern_amount) +
                                        (acquisition_params.NAverages,
                                         len(acquisition_params.Lc),
                                         acquisition_params.NRepetitions), dtype=np.uint16)
        if acquisition_arm == 'spectral':
            if cam_spec.snapshot_mode:
                raw_data_arr[:, :, NA, iLc, iNR] = raw_data
            else:
                raw_data_arr[:, :, :, NA, iLc, iNR] = raw_data

    if combi_params is None and combi is not None:
        combi_params = combi.get_params(verbose = True)
    if obj_follow is not None:
        obj_follow.log_path = str(Path(all_path.subfolder_path) / 'metadata_obj_follow_Nz.json')
    try:
        # position of the 3 axes of the PI stage, saved in the metadata (to come back to the same place)
        acquisition_params.stage_position = {'axis ' + axis + ' (' + stage.axes_labels.get(axis, '') + ')': float(pos)
                                             for axis, pos in zip(stage.axes, stage.read_position(verbose = True))}
    except Exception as e:
        print('!!!!! Warning, position of the PI stage not read, not saved in the metadata (' + str(e) + ') !!!!!')
    if acquisition_arm == 'spatial':
        check_trigger_timing(cam_spat, DMD_params)
    elif acquisition_arm == 'spectral':
        check_trigger_timing(cam_spec, DMD_params)
    mirror.set_position(acquisition_arm, verbose = True)
    shutter.open()
    for iLc in range(len(acquisition_params.Lc)):#tqdm(range(len(acquisition_params.Lc))):
        # all the positions of the PI stage are acquired before changing the position of the grating
        if all(existing_file(iNR, iLc, NA) is not None for iNR in range(acquisition_params.NRepetitions)
                                                       for NA in range(acquisition_params.NAverages)):
            # already acquired : loaded, the grating and the lasers are not changed
            for iNR in range(acquisition_params.NRepetitions):
                for NA in range(acquisition_params.NAverages):
                    boucle = boucle + 1
                    print('Iteration : ' + str(boucle) + ' / ' + str(total_loop) + ' already acquired, loaded : ' +
                          os.path.basename(existing_file(iNR, iLc, NA)))
                    store(np.load(existing_file(iNR, iLc, NA))['arr_0'], iNR, iLc, NA)
            continue
        spectrograph.setup(grating_nbr =  acquisition_params.Lc[iLc][1], print_select   = False,
                           position    =  acquisition_params.Lc[iLc][0], print_position = True)
        Lc_nm = acquisition_params.Lc[iLc][0]
        if combi is not None and Lc_nm in laser_switch:
            shutter.close()
            switch_lasers(combi, laser_switch[Lc_nm], 'Lc = ' + str(Lc_nm) + ' nm')
            print('waiting ' + str(laser_wait_s) + ' s for the lasers to stabilize')
            time.sleep(laser_wait_s)
            record_lasers(combi, acquisition_params, 'Lc_' + str(Lc_nm) + 'nm')
            shutter.open()
        for iNR in range(acquisition_params.NRepetitions):#tqdm(range(acquisition_params.NRepetitions)):
            print('\n')
            if any(existing_file(iNR, iLc, NA) is None for NA in range(acquisition_params.NAverages)):
                stage.move_axis(axis = '2', array_to_move = [acquisition_params.Nz[iNR]], verbose = True)
                if obj_follow is not None:   # focus of the collection objective for this Nz, before the acquisition
                    obj_follow.move(acquisition_params.Nz[iNR])
            for NA in range(acquisition_params.NAverages):#tqdm(range(acquisition_params.NAverages)):
                boucle = boucle + 1
                if existing_file(iNR, iLc, NA) is not None:
                    print('Iteration : ' + str(boucle) + ' / ' + str(total_loop) + ' already acquired, loaded : ' +
                          os.path.basename(existing_file(iNR, iLc, NA)))
                    store(np.load(existing_file(iNR, iLc, NA))['arr_0'], iNR, iLc, NA)
                    continue
                print('Iteration : ' + str(boucle) + ' / ' + str(total_loop))
                acq_aborded = False
                if verbose:            
                    print('-----------------------------------------')
                    print('loop = ' + str(boucle) + ' / ' + str(acquisition_params.NRepetitions * len(acquisition_params.Lc) * acquisition_params.NAverages))                    
                    print('[NR = ' + str(iNR + 1) + '/' + str(acquisition_params.NRepetitions) + ' --- Lc = ' + str(iLc + 1) + '/' + str(len(acquisition_params.Lc)) + ' --- NA = ' + str(NA + 1) + '/' + str(acquisition_params.NAverages) + ']')
                                
                if acquisition_arm == 'spatial' and iLc == 0:
                    cam_thread = CamThread(cam_spat, acquisition_params, DMD_params, all_path, iNR, iLc, NA, first_acqui, verbose)
                    cam_thread.start()
                elif acquisition_arm == 'spectral':                      
                    cam_thread = CamThread(cam_spec, acquisition_params, DMD_params, all_path, iNR, iLc, NA, first_acqui, verbose)
                    cam_thread.start()
                else:
                    if iLc == 0:
                        print('Please, specify the acquisition arm: "spectral" or "spatial"')
                    else:
                        print('iLc > 0')
                    acq_aborded = True
                    print('!!!!! warning = acquisition aborted !!!!!')

                if acq_aborded == False:
                    if first_acqui:
                        time.sleep(2) # avant c'était 1.2, changement depuis acqui avec cam spat
                        begin_acqui = time.time()
                    
                    DMD.Run(loop=False)

                    wait_cam_thread(cam_thread, DMD, shutter, [cam_spat, cam_spec])

                    raw_data = cam_thread.data_np
                    
                    DMD.Halt()
                    print('DMD stopped')
                    store(raw_data, iNR, iLc, NA)
                    first_acqui = False
                    # elif acquisition_arm == 'spatial':
                    #     if cam_spat.snapshot_mode:
                    #         raw_data_arr[:, :, NA, iLc, iNR] = raw_data
                    #     else:
                    #         raw_data_arr[:, :, :, NA, iLc, iNR] = raw_data  
               
    acquisition_params.total_spectrometer_acquisition_time_s = time.time() - begin_acqui
    print('\n')
    print('\nTotal acquisition time = ' + str(round(acquisition_params.total_spectrometer_acquisition_time_s * 1000) / 1000) + ' s')
    
    shutter.close()
    print('shutter closed')

    if acquisition_arm == 'spatial':
        cam_spat.stop_acquisition()
        print('spatial cam stopped')
        try:
            a = acquisition_params.spat_timestamps[0]
            acquisition_params.spec_timestamps = []
        except:
            acquisition_params.spat_timestamps = np.empty(0)
            print('warning, timestamps for spatial camera is empty')
    elif acquisition_arm == 'spectral':   
        cam_spec.stop_acquisition()
        print('\n')
        print('spectral cam stopped')
        try:
            # a = acquisition_params.spec_timestamps[0]
            acquisition_params.spat_timestamps = []
        except:
            acquisition_params.spec_timestamps = np.empty(0)
            acquisition_params.spat_timestamps = []
            print('warning, timestamps for spatial camera set to zero')
            print('warning, timestamps for spectral camera is empty')

        
        # choice = popup()
        # print('choice = ' + choice)

        # if choice == "ok":
        print('----------------- other arm --------------------')
        if acquisition_arm == 'spatial':
            acquisition_arm = 'spectral'
        elif acquisition_arm == 'spectral':
            acquisition_arm = 'spatial'
        
        if acquisition_arm == 'spatial':
            check_trigger_timing(cam_spat, DMD_params)
        elif acquisition_arm == 'spectral':
            check_trigger_timing(cam_spec, DMD_params)
        mirror.set_position(acquisition_arm, verbose = True)
        if combi is not None and spatial_lasers:
            # lasers of the spatial images (e.g. all ON), after the switches of the spectral acquisitions
            switch_lasers(combi, spatial_lasers, acquisition_arm + ' acquisition')
            print('waiting ' + str(laser_wait_s) + ' s for the lasers to stabilize')
            time.sleep(laser_wait_s)
            record_lasers(combi, acquisition_params, acquisition_arm)
        print(acquisition_arm + " acquisition is beginning")
        first_acqui = True
        shutter.open()
        for iNR in range(acquisition_params.NRepetitions):#tqdm(range(acquisition_params.NRepetitions)):
            iLc = 0
            stage.move_axis(axis = '2', array_to_move = [acquisition_params.Nz[iNR]], verbose = True)
            if obj_follow is not None:   # focus of the collection objective for this Nz, before the acquisition
                obj_follow.move(acquisition_params.Nz[iNR])
            
            if acquisition_arm == 'spatial':
                cam_thread = CamThread(cam_spat, acquisition_params, DMD_params, all_path, iNR, iLc, NA, first_acqui, verbose)
            elif acquisition_arm == 'spectral':                      
                cam_thread = CamThread(cam_spec, acquisition_params, DMD_params, all_path, iNR, iLc, NA, first_acqui, verbose)

            cam_thread.start()
            
            if acq_aborded == False:
                if first_acqui:
                    time.sleep(2) # avant c'était 1.2, changé pour faire l'acqui avec la cam spatiale
                    begin_acqui = time.time()
                    first_acqui = False
            
            DMD.Run(loop=False)

            wait_cam_thread(cam_thread, DMD, shutter, [cam_spat, cam_spec])

            DMD.Halt()

        # the acquisition is stopped after all the repetitions, it is started only at the first one (first_acqui)
        cam_spat.stop_acquisition()
        print(acquisition_arm + ' cam stopped')
        shutter.close()
        # else:
        #     print("Spatial acquisition aborted")
        
        try:
            acquisition_params.spec_timestamps[0]
        except:
            acquisition_params.spec_timestamps = np.empty(0)
            print('warning, timestamps for spectral camera is empty')
        
        save_metadata(DMD_params, spectrograph_params, cam_spat_params, cam_spec_params, acquisition_params, combi_params)
        return raw_data_arr 

def plot_spectrum(data, cam_spec_params, spectrograph_params):
    """
    plot the spectrum of the spectral cam

    Parameters
    ----------
    data : np.array
        2d array of the spectral cam.
    cam_spec_params: class.
        A class containing the spectral cam parameters
    spectrograph_params: class.
        A class containing the spectrograph parameters

    Returns
    -------
    None.

    """
    from matplotlib import pyplot as plt
    
    wavelengths = define_wavelengths_matrix(cam_spec_params, [(spectrograph_params.position, spectrograph_params.grating.current_grating_nbr)],
                                            slit_width_um = spectrograph_params.slit_width)

    i, j = np.unravel_index(data.argmax(), data.shape)
    print('maximum found at the row : ' + str(i))
    
    data_m = data[i, :]
    plt.figure()
    plt.plot(wavelengths[0, :], data_m)
    plt.xlabel('Lambda (nm)')
    plt.ylabel('Intensity [0 - 1023]')
    plt.grid()
    

class func_path:
    """
    A class that contain all the path to save the data
    
    Args:
        None
        
    # Return:
        None
    """
    
    subfolder_path: str
    aborted: bool
    raw_data_path: str
    overview_path: str
    data_name: str
    data_path: str
    had_reco_path: str
    fig_had_reco_path: str
    nn_reco_path: str
    fig_nn_reco_path: str
    fig_spatial_path: str
    
    def __init__(self, data_folder_name, data_name, ask_overwrite=False):        
        if not os.path.exists('../../data/' + data_folder_name):
            os.makedirs('../../data/' + data_folder_name)
        
        self.subfolder_path = '../../data/' + data_folder_name + '/' + data_name
        if not os.path.exists(self.subfolder_path):
            os.makedirs(self.subfolder_path)
            aborted = False
        elif ask_overwrite == True:
            res = input('Acquisition already exists, overwrite it ?[y/n]')
            if res == 'n':
                aborted = True
            elif res == 'y':
                aborted = False
            else:
                print('')
                aborted = False
        else:
            aborted = False
                
        self.aborted = aborted
                   
        self.raw_data_path = self.subfolder_path + '/raw_data'
        if not os.path.exists(self.raw_data_path):
            os.makedirs(self.raw_data_path)

        self.overview_path = self.subfolder_path + '/overview'
        if not os.path.exists(self.overview_path):
            os.makedirs(self.overview_path)

        self.data_name = data_name
        self.data_path = self.subfolder_path + '/'# + data_name
        self.had_reco_path = self.data_path + 'had_reco.npz'         
        self.fig_had_reco_path = self.overview_path + '/spectral'   
        self.nn_reco_path = self.data_path + 'nn_reco.npz'
        self.fig_nn_reco_path = self.overview_path + '/spectral' 
        self.fig_spatial_path = self.overview_path + '/spatial_arm' 






    
    