# -*- coding: utf-8 -*-
"""
Created on Thu Sep 16 14:42:25 2021

@author: mahieu
"""

import girder_client
import os
import shutil

def transfer_data_SPIM1D(DMD_params, cam_spat_params, cam_spec_params, spectrograph_params, acquisition_params,
                            setup_version, data_folder_name, data_name, collection_access, upload_metadata,
                            combi_params = None):
    """


    Parameters
    ----------
    DMD_params : TYPE
        DESCRIPTION.
    cam_spat_params : TYPE
        DESCRIPTION.
    cam_spec_params : TYPE
        DESCRIPTION.
    spectrograph_params : TYPE
        DESCRIPTION.
    acquisition_params : TYPE
        DESCRIPTION.
    setup_version : TYPE
        DESCRIPTION.
    data_folder_name : TYPE
        DESCRIPTION.
    data_name : TYPE
        DESCRIPTION.
    collection_access : TYPE
        DESCRIPTION.
    upload_metadata : TYPE
        DESCRIPTION.
    combi_params : Combiner_Parameters
        power and ON/OFF state of the lasers of the combiner : only the lasers ON are displayed in girder
        (keys 'f)_COMBI_laser_...'). None : not uploaded.

    Returns
    -------
    None.

    """
    #%%########################## Girder info #################################    
    url = 'https://pilot-warehouse.creatis.insa-lyon.fr/api/v1'
    if collection_access == 'private':
        parent_data_folder = 'private_data'
    else:
        parent_data_folder = 'data'  
        
    collectionId = '63caa9497bef31845d991351'# '6140ba6929e3fc10d47dbe3e'
    txt_file = open('C:/Users/mahieu/girder/no_name.txt', 'r', encoding='utf8')
    apiKey = txt_file.read()
    txt_file.close()
    #%%############################## path ####################################
    data_path = '../../data/' + data_folder_name + '/' + data_name  # here, data_name is the subfolder
    temp_path = '../../temp/' + parent_data_folder + '/' + setup_version + '/' + data_folder_name + '/' + data_name
    #%%######################## erase temp folder #############################
    if len(os.listdir('../../temp')) != 0:      
        list_TempFolder = os.listdir('../../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../../temp/' + list_temp) 
    #%%################## copy data to temp folder ############################  
    shutil.copytree(data_path, temp_path)
    #%%################### Girder authentification ############################
    gc = girder_client.GirderClient(apiUrl=url)  # Generate the warehouse client
    gc.authenticate(apiKey=apiKey)  # Authentication to the warehouse
    #%%##################### begin data transfer ##############################
    gc.upload('../../temp/' + parent_data_folder + '/', collectionId, 'collection', reuseExisting=True)
    #%%############## find data folder id to uplaod metada ####################
    if collection_access == 'private':
        girder_data_folder_id = '??'
    else:
        girder_data_folder_id = '63caaa937bef31845d991353'
        
    version_list = gc.listFolder(girder_data_folder_id, 'folder')
    for version_folder in version_list:
        if version_folder['name'] == setup_version:  
            version_folder_id = version_folder['_id']
            data_folder_list = gc.listFolder(version_folder_id, 'folder')
            for temp_data_folder_name in data_folder_list:
                if temp_data_folder_name['name'] == data_folder_name:
                    data_folder_name_id = temp_data_folder_name['_id']                    
                    data_list = gc.listFolder(data_folder_name_id, 'folder')
                    for data_folder in data_list:
                        if data_folder['name'] == data_name:
                            data_folder_id = data_folder['_id']
                            #print('data_folder_id = ' + data_folder_id)                   
    #%%####################### prepare metadata dict ############################
    if upload_metadata == 1:
        gc.addMetadataToFolder(data_folder_id, metadata_dict_SPIM1D(DMD_params, cam_spat_params, cam_spec_params,
                                                                    spectrograph_params, acquisition_params, combi_params))
    #%%##################### erase temp folder ################################
    if len(os.listdir('../../temp')) != 0:      
        list_TempFolder = os.listdir('../../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../../temp/' + list_temp) 

def metadata_dict_SPIM1D(DMD_params, cam_spat_params, cam_spec_params, spectrograph_params, acquisition_params,
                         combi_params = None) -> dict:
    """Metadata of a SPIM1D acquisition for girder (keys a)_ACQ_, b)_SPECTRO_, c)_DMD_, d)_CAM_SPEC_, e)_CAM_SPAT_,
    f)_COMBI_ : the lasers ON only, per arm and per Lc from acquisition_params.lasers_state when acquire switched the
    lasers, else from the snapshot combi_params before acquire), from the parameters of the acquisition (objects of acquire or of read_metadata)."""
    acquisition_dict = acquisition_params.__dict__
    spectrograph_dict = spectrograph_params.__dict__
    DMD_dict = DMD_params.__dict__
    cam_spec_dict = cam_spec_params.__dict__
    cam_spat_dict = cam_spat_params.__dict__
        
    acquisition_dict2 = {}
    for key in acquisition_dict.keys():
        new_key = 'a)_ACQ_' + key
        if key == 'light_source':
            acquisition_dict2[new_key] = acquisition_dict[key][0]
        elif key == 'Lc':
            new_key = 'a)_ACQ_spectro_(central wavelength, grating)'
            value = str(acquisition_dict[key]) 
            acquisition_dict2[new_key] = value[1:-1]
        elif key == 'Nz':
            new_key = 'a)_ACQ_Stage_position(mm))'
            value = str(acquisition_dict[key]) 
            print(value)
            acquisition_dict2[new_key] = value
        else:
            acquisition_dict2[new_key] = acquisition_dict[key] 
    
    spectrograph_dict2 = {}
    for key in spectrograph_dict.keys():
        if key == 'grating':
            for key2 in dir(spectrograph_dict[key]):
                if key2.startswith('__') == False:
                    if key2 == 'grooves':
                        new_key = 'b)_SPECTRO_' + key + '_' + key2 + ' (gr/mm)'
                        spectrograph_dict2[new_key] = spectrograph_dict[key].grooves
                    elif key2 == 'blaze':
                        new_key = 'b)_SPECTRO_' + key + '_' + key2 + ' (nm)'
                        spectrograph_dict2[new_key] = spectrograph_dict[key].blaze
                    elif key2 == 'current_grating_nbr':
                        new_key = 'b)_SPECTRO_' + key2
                        spectrograph_dict2[new_key] = spectrograph_dict[key].current_grating_nbr    
                    elif key2 == 'number_of_grating':
                        new_key = 'b)_SPECTRO_' + '_nbr_of_grating'
                        spectrograph_dict2[new_key] = spectrograph_dict[key].current_grating_nbr 

        else:
            if key == 'slit_width':
                new_key = 'b)_SPECTRO_' + key + ' (µm)'
            elif key == 'slit_height':
                new_key = 'b)_SPECTRO_' + key + ' (µm)'
            elif key == 'resolution_th':
                new_key = 'b)_SPECTRO_' + key + ' (nm)'    
            else:
                new_key = 'b)_SPECTRO_' + key
            spectrograph_dict2[new_key] = spectrograph_dict[key]
    
    DMD_dict2 = {}
    for key in DMD_dict.keys():
        new_key = 'c)_DMD_' + key
        DMD_dict2[new_key] = DMD_dict[key]
           
    cam_spec_dict2 = {}
    for key in cam_spec_dict.keys():
        if key == 'height' or key == 'width':
            new_key = 'd)_CAM_SPEC_size_' + key
        else:
            new_key = 'd)_CAM_SPEC_' + key
        cam_spec_dict2[new_key] = cam_spec_dict[key]
        
    cam_spat_dict2 = {}
    for key in cam_spat_dict.keys():
        if key == 'height' or key == 'width':
            new_key = 'e)_CAM_SPAT_FOV_' + key
        else:
            new_key = 'e)_CAM_SPAT_' + key
        cam_spat_dict2[new_key] = cam_spat_dict[key]
        
    combi_dict2 = {}   # one group of keys per laser ON (all the lasers stay in metadata.json)
    lasers_state = acquisition_dict.get('lasers_state')
    if lasers_state:
        # states read by acquire after each switch of the lasers (laser_switch per Lc for the spectral arm,
        # spatial_lasers for the spatial arm) : the snapshot combi_params before acquire is not the state of the
        # acquisitions
        for (key, lasers) in lasers_state.items():
            arm = 'spatial' if key == 'spatial' else 'spectral_' + key
            prefix = 'f)_COMBI_' + arm + '_'
            ON = [name for (name, laser) in lasers.items() if laser.get('state') == 'ON']
            combi_dict2[prefix + 'lasers ON'] = ', '.join(ON) if ON else 'none'
            for name in ON:
                combi_dict2[prefix + 'laser_' + name + '_power (mW)'] = lasers[name].get('power_mW')
    elif combi_params is not None:
        for laser in combi_params.lasers:
            if laser['state'] != 'ON':
                continue
            prefix = 'f)_COMBI_laser_' + f"{laser['wavelength_nm']:g}" + 'nm_'
            combi_dict2[prefix + 'state'] = laser['state']
            combi_dict2[prefix + 'measured wavelength (nm)'] = laser.get('measured_wavelength_nm')
            combi_dict2[prefix + 'power (mW)'] = laser['power_mW']
            combi_dict2[prefix + 'max_power (mW)'] = laser['max_power_mW']
        
    dict = {}
    dict.update(acquisition_dict2)
    dict.update(spectrograph_dict2)
    dict.update(DMD_dict2)
    dict.update(cam_spec_dict2)
    dict.update(cam_spat_dict2)
    dict.update(combi_dict2)
    
    dict.pop('a)_ACQ_class_description', None)
    dict.pop('a)_ACQ_patterns', None)
    dict.pop('a)_ACQ_patterns_wp', None)
    dict.pop('a)_ACQ_measurement_time', None)
    dict.pop('a)_ACQ_spat_timestamps', None)
    dict.pop('a)_ACQ_spec_timestamps', None)
    dict.pop('a)_ACQ_wavelengths', None)
    dict.pop('a)_ACQ_mask_index', None)
    dict.pop('a)_ACQ_x_mask_coord', None)
    dict.pop('a)_ACQ_y_mask_coord', None)
    dict.pop('a)_ACQ_output_directory', None)
    dict.pop('a)_ACQ_pattern_order_source', None)
    dict.pop('a)_ACQ_pattern_source', None)
    dict.pop('a)_ACQ_lasers_state', None)   # given by the f)_COMBI_ keys

    dict.pop('c)_DMD_apps_fpga_temperature', None)
    dict.pop('c)_DMD_class_description', None)
    dict.pop('c)_DMD_ddc_fpga_temperature', None)
    dict.pop('c)_DMD_device_number', None)         
    dict.pop('c)_DMD_id', None)
    dict.pop('c)_DMD_initial_memory', None)         
    dict.pop('c)_DMD_pcb_temperature', None) 
    dict.pop('c)_DMD_bitplanes', None)  
    dict.pop('c)_DMD_type', None) 
    dict.pop('c)_DMD_usb_connection', None)    
    dict.pop('c)_DMD_ALP_version', None)
    return _jsonable(dict)


def transfer_data_SPC1D(DMD_params, cam_spat_params, cam_spec_params, spectrograph_params, acquisition_params,
                            setup_version, data_folder_name, data_name, collection_access, upload_metadata):
    """
    

    Parameters
    ----------
    DMD_params : TYPE
        DESCRIPTION.
    cam_spat_params : TYPE
        DESCRIPTION.
    cam_spec_params : TYPE
        DESCRIPTION.
    spectrograph_params : TYPE
        DESCRIPTION.
    acquisition_params : TYPE
        DESCRIPTION.
    setup_version : TYPE
        DESCRIPTION.
    data_folder_name : TYPE
        DESCRIPTION.
    data_name : TYPE
        DESCRIPTION.
    collection_access : TYPE
        DESCRIPTION.
    upload_metadata : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """
    #%%########################## Girder info #################################    
    url = 'https://pilot-warehouse.creatis.insa-lyon.fr/api/v1'
    if collection_access == 'private':
        parent_data_folder = 'private_data'
    else:
        parent_data_folder = 'data'  
        
    collectionId = '6140ba6929e3fc10d47dbe3e'
    txt_file = open('C:/private/no_name.txt', 'r', encoding='utf8')
    apiKey = txt_file.read()
    txt_file.close()
    #%%############################## path ####################################
    data_path = '../../data/' + data_folder_name + '/' + data_name  # here, data_name is the subfolder
    temp_path = '../../temp/' + parent_data_folder + '/' + setup_version + '/' + data_folder_name + '/' + data_name
    #%%######################## erase temp folder #############################
    if len(os.listdir('../../temp')) != 0:      
        list_TempFolder = os.listdir('../../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../../temp/' + list_temp) 
    #%%################## copy data to temp folder ############################  
    shutil.copytree(data_path, temp_path)
    #%%################### Girder authentification ############################
    gc = girder_client.GirderClient(apiUrl=url)  # Generate the warehouse client
    gc.authenticate(apiKey=apiKey)  # Authentication to the warehouse
    #%%##################### begin data transfer ##############################
    gc.upload('../../temp/' + parent_data_folder + '/', collectionId, 'collection', reuseExisting=True)
    #%%############## find data folder id to uplaod metada ####################
    if collection_access == 'private':
        girder_data_folder_id = '6509b645f5c5008d1c980f6c'
    else:
        girder_data_folder_id = '6149c3ce29e3fc10d47dbffb'
        
    version_list = gc.listFolder(girder_data_folder_id, 'folder')
    for version_folder in version_list:
        if version_folder['name'] == setup_version:  
            version_folder_id = version_folder['_id']
            data_folder_list = gc.listFolder(version_folder_id, 'folder')
            for temp_data_folder_name in data_folder_list:
                if temp_data_folder_name['name'] == data_folder_name:
                    data_folder_name_id = temp_data_folder_name['_id']                    
                    data_list = gc.listFolder(data_folder_name_id, 'folder')
                    for data_folder in data_list:
                        if data_folder['name'] == data_name:
                            data_folder_id = data_folder['_id']
                            #print('data_folder_id = ' + data_folder_id)                   
    #%%####################### prepare metadata dict ############################
    if upload_metadata == 1:
        acquisition_dict = acquisition_params.__dict__
        spectrograph_dict = spectrograph_params.__dict__
        DMD_dict = DMD_params.__dict__
        cam_spec_dict = cam_spec_params.__dict__
        cam_spat_dict = cam_spat_params.__dict__
            
        acquisition_dict2 = {}
        for key in acquisition_dict.keys():
            new_key = 'a)_ACQ_' + key
            if key == 'light_source':
                acquisition_dict2[new_key] = acquisition_dict[key][0]
            elif key == 'Lc':
                new_key = 'a)_ACQ_spectro_(central wavelength, grating)'
                value = str(acquisition_dict[key]) 
                acquisition_dict2[new_key] = value[1:-1]
            else:
                acquisition_dict2[new_key] = acquisition_dict[key] 
            #if not (key == 'patterns' or key == 'measurement_time' or key == 'timestamps' or key == 'wavelengths'):
              
                #print(key + '= ' + str(acq_par_dict[key]))
        
        spectrograph_dict2 = {}
        for key in spectrograph_dict.keys():
            if key == 'grating':
                for key2 in dir(spectrograph_dict[key]):
                    if key2.startswith('__') == False:
                        if key2 == 'grooves':
                            new_key = 'b)_SPECTRO_' + key + '_' + key2 + ' (gr/mm)'
                            spectrograph_dict2[new_key] = spectrograph_dict[key].grooves
                        elif key2 == 'blaze':
                            new_key = 'b)_SPECTRO_' + key + '_' + key2 + ' (nm)'
                            spectrograph_dict2[new_key] = spectrograph_dict[key].blaze
                        elif key2 == 'current_grating_nbr':
                            new_key = 'b)_SPECTRO_' + key2
                            spectrograph_dict2[new_key] = spectrograph_dict[key].current_grating_nbr    
                        elif key2 == 'number_of_grating':
                            new_key = 'b)_SPECTRO_' + '_nbr_of_grating'
                            spectrograph_dict2[new_key] = spectrograph_dict[key].current_grating_nbr 

            else:
                if key == 'slit_width':
                    new_key = 'b)_SPECTRO_' + key + ' (µm)'
                elif key == 'slit_height':
                    new_key = 'b)_SPECTRO_' + key + ' (µm)'
                elif key == 'resolution_th':
                    new_key = 'b)_SPECTRO_' + key + ' (nm)'    
                else:
                    new_key = 'b)_SPECTRO_' + key
                spectrograph_dict2[new_key] = spectrograph_dict[key]
        
        DMD_dict2 = {}
        for key in DMD_dict.keys():
            new_key = 'c)_DMD_' + key
            DMD_dict2[new_key] = DMD_dict[key]
               
        cam_spec_dict2 = {}
        for key in cam_spec_dict.keys():
            if key == 'height' or key == 'width':
                new_key = 'd)_CAM_SPEC_size_' + key
            else:
                new_key = 'd)_CAM_SPEC_' + key
            cam_spec_dict2[new_key] = cam_spec_dict[key]
            
        cam_spat_dict2 = {}
        for key in cam_spat_dict.keys():
            if key == 'height' or key == 'width':
                new_key = 'e)_CAM_SPAT_FOV_' + key
            else:
                new_key = 'e)_CAM_SPAT_' + key
            cam_spat_dict2[new_key] = cam_spat_dict[key]
            
        dict = {}
        dict.update(acquisition_dict2)
        dict.update(spectrograph_dict2)
        dict.update(DMD_dict2)
        dict.update(cam_spec_dict2)
        dict.update(cam_spat_dict2)
        
        del dict['a)_ACQ_class_description']
        del dict['a)_ACQ_patterns']
        del dict['a)_ACQ_patterns_wp']
        del dict['a)_ACQ_measurement_time']
        del dict['a)_ACQ_spat_timestamps']
        del dict['a)_ACQ_spec_timestamps']
        del dict['a)_ACQ_wavelengths']
        del dict['a)_ACQ_mask_index']
        del dict['a)_ACQ_x_mask_coord']
        del dict['a)_ACQ_y_mask_coord']
        del dict['a)_ACQ_output_directory']
        del dict['a)_ACQ_pattern_order_source']
        del dict['a)_ACQ_pattern_source']
                 
        del dict['c)_DMD_apps_fpga_temperature']
        del dict['c)_DMD_class_description']
        del dict['c)_DMD_ddc_fpga_temperature']
        del dict['c)_DMD_device_number']         
        del dict['c)_DMD_id']
        del dict['c)_DMD_initial_memory']         
        del dict['c)_DMD_pcb_temperature'] 
        del dict['c)_DMD_bitplanes']  
        del dict['c)_DMD_type'] 
        del dict['c)_DMD_usb_connection']    
        del dict['c)_DMD_ALP_version']  
        
        #%%################### begin metadata transfer ############################
        gc.addMetadataToFolder(data_folder_id, dict)     
    #%%##################### erase temp folder ################################
    if len(os.listdir('../../temp')) != 0:      
        list_TempFolder = os.listdir('../../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../../temp/' + list_temp) 


def transfer_data_2arms(metadata, acquisition_parameters, spectrometer_params, DMD_params, camPar,
                            setup_version, data_folder_name, data_name, collection_access, upload_metadata):

    #unwrap structure into camPar
    try:
        camPar.AOI_X = camPar.rectAOI.s32X.value
        camPar.AOI_Y = camPar.rectAOI.s32Y.value
        camPar.AOI_Width = camPar.rectAOI.s32Width.value
        camPar.AOI_Height = camPar.rectAOI.s32Height.value
    except:
        try:
            camPar['AOI_X'] = camPar['rectAOI'].s32X.value
            camPar['AOI_Y'] = camPar['rectAOI'].s32Y.value
            camPar['AOI_Width'] = camPar['rectAOI'].s32Width.value
            camPar['AOI_Height'] = camPar['rectAOI'].s32Height.value
        except:
            camPar.AOI_X = camPar.rectAOI['s32X']
            camPar.AOI_Y = camPar.rectAOI['s32Y']
            camPar.AOI_Width = camPar.rectAOI['s32Width']
            camPar.AOI_Height = camPar.rectAOI['s32Height']
    #%%########################## Girder info #################################    
    url = 'https://pilot-warehouse.creatis.insa-lyon.fr/api/v1'
    if collection_access == 'private':
        parent_data_folder = 'private_data'
    else:
        parent_data_folder = 'data'  
        
    collectionId = '6140ba6929e3fc10d47dbe3e'
    txt_file = open('C:/private/no_name.txt', 'r', encoding='utf8')
    apiKey = txt_file.read()
    txt_file.close()
    #%%############################## path ####################################
    data_path = '../data/' + data_folder_name + '/' + data_name  # here, data_name is the subfolder
    # data_path = '../' + parent_data_folder + '/' + data_folder_name + '/' + data_name
    temp_path = '../temp/' + parent_data_folder + '/' + setup_version + '/' + data_folder_name + '/' + data_name
    #%%######################## erase temp folder #############################
    if len(os.listdir('../temp')) != 0:      
        list_TempFolder = os.listdir('../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../temp/' + list_temp) 
    #%%################## copy data to temp folder ############################  
    shutil.copytree(data_path, temp_path)
    #%%################### Girder authentification ############################
    gc = girder_client.GirderClient(apiUrl=url)  # Generate the warehouse client
    gc.authenticate(apiKey=apiKey)  # Authentication to the warehouse
    #%%##################### begin data transfer ##############################
    gc.upload('../temp/' + parent_data_folder + '/', collectionId, 'collection', reuseExisting=True)
    #%%############## find data folder id to uplaod metada ####################
    if collection_access == 'private':
        girder_data_folder_id = '6509b645f5c5008d1c980f6c'
    else:
        girder_data_folder_id = '6149c3ce29e3fc10d47dbffb'
        
    version_list = gc.listFolder(girder_data_folder_id, 'folder')
    for version_folder in version_list:
        if version_folder['name'] == setup_version:  
            version_folder_id = version_folder['_id']
            data_folder_list = gc.listFolder(version_folder_id, 'folder')
            for temp_data_folder_name in data_folder_list:
                if temp_data_folder_name['name'] == data_folder_name:
                    data_folder_name_id = temp_data_folder_name['_id']                    
                    data_list = gc.listFolder(data_folder_name_id, 'folder')
                    for data_folder in data_list:
                        if data_folder['name'] == data_name:
                            data_folder_id = data_folder['_id']
                            #print('data_folder_id = ' + data_folder_id)                   
    #%%####################### prepare metadata dict ############################
    #metadata, acquisition_parameters, spectrometer_params, DMD_params = read_metadata(data_path + '/' + data_name +'_metadata.json')
    if upload_metadata == 1:
        experiment_dict = metadata.__dict__
        acq_par_dict = acquisition_parameters.__dict__
        spectrometer_dict = spectrometer_params.__dict__
        DMD_params_dict = DMD_params.__dict__
        CAM_params_dict = camPar.__dict__
        
        experiment_dict2 = {}
        for key in experiment_dict.keys():
            new_key = 'a)_EXP_' + key
            experiment_dict2[new_key] = experiment_dict[key]
            
        acq_par_dict2 = {}
        for key in acq_par_dict.keys():
            new_key = 'b)_ACQ_' + key
            #if not (key == 'patterns' or key == 'measurement_time' or key == 'timestamps' or key == 'wavelengths'):
            acq_par_dict2[new_key] = acq_par_dict[key]   
                #print(key + '= ' + str(acq_par_dict[key]))
        
        spectrometer_dict2 = {}
        for key in spectrometer_dict.keys():
            new_key = 'c)_SPECTRO_' + key
            spectrometer_dict2[new_key] = spectrometer_dict[key]
        
        DMD_params_dict2 = {}
        for key in DMD_params_dict.keys():
            new_key = 'd)_DMD_' + key
            DMD_params_dict2[new_key] = DMD_params_dict[key]
               
        CAM_params_dict2 = {}
        for key in CAM_params_dict.keys():
            if key == 'bandwidth':
                new_key = 'e)_CAM_' + key + ' (MB/s)'
            elif key == 'pixelClock':
                new_key = 'e)_CAM_' + key + ' (MHz)' 
            elif key == 'exposureTime':
                new_key = 'e)_CAM_' + key + ' (ms)'    
            else:
                new_key = 'e)_CAM_' + key
            CAM_params_dict2[new_key] = CAM_params_dict[key]
            
            
        dict = {}
        dict.update(experiment_dict2)
        dict.update(acq_par_dict2)
        dict.update(spectrometer_dict2)
        dict.update(DMD_params_dict2)
        dict.update(CAM_params_dict2)
        
        del dict['a)_EXP_date']
        del dict['a)_EXP_time']
        del dict['a)_EXP_output_directory']
        del dict['a)_EXP_pattern_order_source']
        del dict['a)_EXP_pattern_source']
        del dict['a)_EXP_class_description']
        del dict['b)_ACQ_class_description']
        del dict['b)_ACQ_patterns']
        del dict['b)_ACQ_patterns_wp']
        del dict['b)_ACQ_measurement_time']
        del dict['b)_ACQ_timestamps']
        del dict['b)_ACQ_wavelengths']
        del dict['b)_ACQ_mask_index']
        del dict['b)_ACQ_x_mask_coord']
        del dict['b)_ACQ_y_mask_coord']
        del dict['c)_SPECTRO_initial_available_pixels']
        del dict['c)_SPECTRO_store_to_ram'] 
        del dict['c)_SPECTRO_class_description']
        del dict['c)_SPECTRO_detector']#SENS_HAMS11639
        del dict['c)_SPECTRO_firmware_version']#001.011.000.000
        del dict['c)_SPECTRO_fpga_version']#014.000.012.000
        del dict['c)_SPECTRO_dll_version']#9.10.3.0
        del dict['d)_DMD_apps_fpga_temperature']
        del dict['d)_DMD_class_description']
        del dict['d)_DMD_ddc_fpga_temperature']
        del dict['d)_DMD_device_number']         
        del dict['d)_DMD_id']
        del dict['d)_DMD_initial_memory']         
        del dict['d)_DMD_pcb_temperature'] 
        del dict['d)_DMD_bitplanes']  
        del dict['d)_DMD_type'] 
        del dict['d)_DMD_usb_connection']    
        del dict['d)_DMD_ALP_version']  
        del dict['e)_CAM_hCam']
        del dict['e)_CAM_sInfo']
        del dict['e)_CAM_cInfo']
        del dict['e)_CAM_nBitsPerPixel']
        del dict['e)_CAM_m_nColorMode']
        del dict['e)_CAM_bytes_per_pixel']
        del dict['e)_CAM_rectAOI']
        del dict['e)_CAM_pcImageMemory']
        del dict['e)_CAM_MemID']
        del dict['e)_CAM_pitch']
        del dict['e)_CAM_camActivated']
        del dict['e)_CAM_Exit']
        del dict['e)_CAM_Memory']    
        del dict['e)_CAM_avi']
        del dict['e)_CAM_punFileID']
        del dict['e)_CAM_timeout']
        del dict['e)_CAM_time_array']
        del dict['e)_CAM_black_pattern_num']
        
        #%%################### begin metadata transfer ############################
        gc.addMetadataToFolder(data_folder_id, dict)     
    #%%##################### erase temp folder ################################
    if len(os.listdir('../temp')) != 0:      
        list_TempFolder = os.listdir('../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../temp/' + list_temp) 


def transfer_data(metadata, acquisition_parameters, spectrometer_params, DMD_params, 
                            setup_version, data_folder_name, data_name, upload_metadata):

    #%%########################## Girder info #################################    
    url = 'https://pilot-warehouse.creatis.insa-lyon.fr/api/v1'
    collectionId = '6140ba6929e3fc10d47dbe3e'# collection_name = 'spc'    
    txt_file = open('C:/private/no_name.txt', 'r', encoding='utf8')
    apiKey = txt_file.read()
    txt_file.close()
    
    #%%############################## path ####################################
    data_path = '../data/' + data_folder_name + '/' + data_name  # here, data_name is the subfolder
    temp_path = '../temp/data/' + setup_version + '/' + data_folder_name + '/' + data_name
    
    #%%######################## erase temp folder #############################
    if len(os.listdir('../temp')) != 0:      
        list_TempFolder = os.listdir('../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../temp/' + list_temp) 
            
    #%%################## copy data to temp folder ############################  
    shutil.copytree(data_path, temp_path)
    
    #%%################### Girder authentification ############################
    gc = girder_client.GirderClient(apiUrl=url)  # Generate the warehouse client
    gc.authenticate(apiKey=apiKey)  # Authentication to the warehouse
    
    #%%##################### begin data transfer ##############################
    gc.upload('../temp/data/', collectionId, 'collection', reuseExisting=True)
    
    #%%############## find data folder id to uplaod metada ####################
    girder_data_folder_id = '6149c3ce29e3fc10d47dbffb'
    version_list = gc.listFolder(girder_data_folder_id, 'folder')
    for version_folder in version_list:
        if version_folder['name'] == setup_version:  
            version_folder_id = version_folder['_id']
            data_folder_list = gc.listFolder(version_folder_id, 'folder')
            for temp_data_folder_name in data_folder_list:
                if temp_data_folder_name['name'] == data_folder_name:
                    data_folder_name_id = temp_data_folder_name['_id']                    
                    data_list = gc.listFolder(data_folder_name_id, 'folder')
                    for data_folder in data_list:
                        if data_folder['name'] == data_name:
                            data_folder_id = data_folder['_id']
                            #print('data_folder_id = ' + data_folder_id)        
                                       
    #%%####################### prepare metadata dict ############################
    #metadata, acquisition_parameters, spectrometer_params, DMD_params = read_metadata(data_path + '/' + data_name +'_metadata.json')
    if upload_metadata == 1:
        experiment_dict = metadata.__dict__
        acq_par_dict = acquisition_parameters.__dict__
        spectrometer_dict = spectrometer_params.__dict__
        DMD_params_dict = DMD_params.__dict__
        
        experiment_dict2 = {}
        for key in experiment_dict.keys():
            new_key = 'a)_EXP_' + key
            experiment_dict2[new_key] = experiment_dict[key]
            
        acq_par_dict2 = {}
        for key in acq_par_dict.keys():
            new_key = 'b)_ACQ_' + key
            #if not (key == 'patterns' or key == 'measurement_time' or key == 'timestamps' or key == 'wavelengths'):
            acq_par_dict2[new_key] = acq_par_dict[key]   
                #print(key + '= ' + str(acq_par_dict[key]))
        
        spectrometer_dict2 = {}
        for key in spectrometer_dict.keys():
            new_key = 'c)_SPECTRO_' + key
            spectrometer_dict2[new_key] = spectrometer_dict[key]
        
        DMD_params_dict2 = {}
        for key in DMD_params_dict.keys():
            new_key = 'd)_DMD_' + key
            DMD_params_dict2[new_key] = DMD_params_dict[key]
               
        dict = {}
        dict.update(experiment_dict2)
        dict.update(acq_par_dict2)
        dict.update(spectrometer_dict2)
        dict.update(DMD_params_dict2)
    
        del dict['a)_EXP_output_directory']
        del dict['a)_EXP_pattern_order_source']
        del dict['a)_EXP_pattern_source']
        del dict['a)_EXP_class_description']
        del dict['b)_ACQ_class_description']
        del dict['b)_ACQ_patterns']
        try:
            del dict['b)_ACQ_patterns_sub']
        except:
            print('b)_ACQ_patterns_sub metadata does not exist')
        del dict['b)_ACQ_patterns_wp']
        del dict['b)_ACQ_measurement_time']
        del dict['b)_ACQ_timestamps']
        del dict['b)_ACQ_wavelengths']
        del dict['c)_SPECTRO_initial_available_pixels']
        del dict['c)_SPECTRO_store_to_ram'] 
        del dict['c)_SPECTRO_class_description']
        del dict['c)_SPECTRO_detector'] #SENS_HAMS11639
        del dict['c)_SPECTRO_firmware_version'] #001.011.000.000
        del dict['c)_SPECTRO_fpga_version'] #014.000.012.000
        del dict['c)_SPECTRO_dll_version'] #9.10.3.0
        del dict['d)_DMD_apps_fpga_temperature']
        del dict['d)_DMD_class_description']
        del dict['d)_DMD_ddc_fpga_temperature']
        del dict['d)_DMD_device_number']         
        del dict['d)_DMD_id']
        del dict['d)_DMD_initial_memory']         
        del dict['d)_DMD_pcb_temperature'] 
        del dict['d)_DMD_bitplanes']  
        del dict['d)_DMD_type'] 
        del dict['d)_DMD_usb_connection']    
        del dict['d)_DMD_ALP_version']
          
        #%%################### begin metadata transfer ############################
        gc.addMetadataToFolder(data_folder_id, dict)     
    
    #%%##################### erase temp folder ################################
    if len(os.listdir('../temp')) != 0:      
        list_TempFolder = os.listdir('../temp')
        for list_temp in list_TempFolder:
            shutil.rmtree('../temp/' + list_temp) 

































def transfer_data_spectral_calib(calib, spectrograph_params, cam_spec_params, measurements,
                                 setup_version, data_folder_name, data_name, collection_access = 'public',
                                 combi_params = None):
    """
    Upload in girder the data of the wavelength calibration (script main_SPIM1D_spectral_calib.py):
    the folder data/<data_folder_name>/<data_name> (npz, json and figures), with the calibration,
    the spectrograph and the spectral camera as metadata of the girder folder.

    Parameters
    ----------
    calib : dict
        the entry of WAVELENGTH_CALIB (spas.spectral_calib_SPIM1D.new_calib_entry).
    spectrograph_params : Spectrograph_Parameters
        the parameters of the spectrograph during the calibration.
    cam_spec_params : cam_Parameters
        the parameters of the spectral camera during the calibration.
    measurements : list of dict
        the measurements (one per central wavelength), for the list of Lc and exposure times.
    setup_version, data_folder_name, data_name : str
        the girder path : <collection>/data/<setup_version>/<data_folder_name>/<data_name>.
    collection_access : str
        'public' or 'private'. The default is 'public'.
    combi_params : Combiner_Parameters
        the lasers (laser method of the resolution) : only the lasers ON are uploaded. None : not uploaded.
    """
    #%%########################## Girder info #################################
    url = 'https://pilot-warehouse.creatis.insa-lyon.fr/api/v1'
    if collection_access == 'private':
        parent_data_folder = 'private_data'
        girder_data_folder_id = '??'
    else:
        parent_data_folder = 'data'
        girder_data_folder_id = '63caaa937bef31845d991353'
    collectionId = '63caa9497bef31845d991351'
    with open('C:/Users/mahieu/girder/no_name.txt', 'r', encoding='utf8') as txt_file:
        apiKey = txt_file.read()
    #%%############################## path ####################################
    data_path = '../../data/' + data_folder_name + '/' + data_name
    temp_path = '../../temp/' + parent_data_folder + '/' + setup_version + '/' + data_folder_name + '/' + data_name
    #%%################## copy data to the temp folder ##########################
    for list_temp in os.listdir('../../temp'):
        shutil.rmtree('../../temp/' + list_temp)
    shutil.copytree(data_path, temp_path)
    #%%########################### upload #####################################
    gc = girder_client.GirderClient(apiUrl=url)
    gc.authenticate(apiKey=apiKey)
    gc.upload('../../temp/' + parent_data_folder + '/', collectionId, 'collection', reuseExisting=True)
    #%%################## id of the data folder in girder ######################
    data_folder_id = None
    for version_folder in gc.listFolder(girder_data_folder_id, 'folder'):
        if version_folder['name'] == setup_version:
            for day_folder in gc.listFolder(version_folder['_id'], 'folder'):
                if day_folder['name'] == data_folder_name:
                    for data_folder in gc.listFolder(day_folder['_id'], 'folder'):
                        if data_folder['name'] == data_name:
                            data_folder_id = data_folder['_id']
    if data_folder_id is None:
        raise RuntimeError('girder folder ' + setup_version + '/' + data_folder_name + '/' + data_name + ' not found : metadata not uploaded')
    #%%############################ metadata ##################################
    def to_json(value):
        if isinstance(value, (list, tuple, dict)):
            return str(value)
        if hasattr(value, 'item'):   # numpy scalar
            return value.item()
        return value

    metadata = {}
    for key, value in calib.items():
        metadata['a)_CALIB_' + key] = to_json(value)
    if 'dispersion' in calib:
        metadata['a)_CALIB_span_mean (nm)'] = calib['dispersion']['span_mean_nm']
        metadata['a)_CALIB_dispersion_mean (nm per px)'] = calib['dispersion']['disp_mean_nm_px']
    metadata['a)_CALIB_Lc_list (nm)'] = str([float(m['Lc']) for m in measurements])
    if any('laser_nm' in m for m in measurements):
        metadata['a)_CALIB_laser_list (nm)'] = str([float(m['laser_nm']) for m in measurements])
    metadata['a)_CALIB_exposure_times (s)'] = str([round(float(m['expos_time']), 4) for m in measurements])

    for key, value in spectrograph_params.__dict__.items():
        if key == 'grating':
            metadata['b)_SPECTRO_grating_grooves (gr/mm)'] = to_json(value.grooves)
            metadata['b)_SPECTRO_grating_blaze (nm)'] = to_json(value.blaze)
            metadata['b)_SPECTRO_current_grating_nbr'] = to_json(value.current_grating_nbr)
        elif key in ('position', 'class_description'):
            continue   # the position is the last Lc of the list : see a)_CALIB_Lc_list
        elif key in ('slit_width', 'slit_height'):
            metadata['b)_SPECTRO_' + key + ' (µm)'] = to_json(value)
        elif key == 'resolution_th':
            metadata['b)_SPECTRO_' + key + ' (nm)'] = to_json(value)
        else:
            metadata['b)_SPECTRO_' + key] = to_json(value)

    for key, value in cam_spec_params.__dict__.items():
        if key == 'class_description':
            continue
        new_key = 'd)_CAM_SPEC_size_' + key if key in ('height', 'width') else 'd)_CAM_SPEC_' + key
        metadata[new_key] = to_json(value)

    if combi_params is not None:
        for laser in combi_params.lasers:
            if laser['state'] == 'ON':
                prefix = 'f)_COMBI_laser_' + f"{laser['wavelength_nm']:g}" + 'nm_'
                metadata[prefix + 'measured wavelength (nm)'] = to_json(laser.get('measured_wavelength_nm'))
                metadata[prefix + 'power (mW)'] = to_json(laser['power_mW'])

    gc.addMetadataToFolder(data_folder_id, metadata)
    print('calibration uploaded in girder : ' + setup_version + '/' + data_folder_name + '/' + data_name)
    #%%##################### erase temp folder ################################
    for list_temp in os.listdir('../../temp'):
        shutil.rmtree('../../temp/' + list_temp)


#%%################ transfer of an acquisition already saved ###################
GIRDER_URL = 'https://pilot-warehouse.creatis.insa-lyon.fr/api/v1'
GIRDER_API_KEY_FILE = 'C:/Users/mahieu/girder/no_name.txt'
GIRDER_DATA_FOLDER_ID = {'public': '63caaa937bef31845d991353'}   # folder 'data' of the SPIM collection ('private' : not created)


def _jsonable(value):
    """Value accepted by girder (json) : numpy scalars and arrays -> python, keys with '.' or '$' (forbidden) -> ',' and ''."""
    if isinstance(value, dict):
        return {str(k).replace('.', ',').lstrip('$'): _jsonable(v) for (k, v) in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, 'tolist'):   # numpy array or scalar
        return _jsonable(value.tolist())
    if isinstance(value, float) and value != value:   # nan
        return None
    return value


def _summary_list(values):
    """Short text for a list in the metadata : the list itself if short, else its length and range."""
    if any(isinstance(v, (dict, list, tuple)) for v in values):   # list of records (e.g. moves) : left in the file
        return str(len(values)) + ' entries : see the json file'
    if len(values) <= 20 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return str(values) if len(str(values)) <= 500 else str(values)[:497] + '...'
    return str(len(values)) + ' values from ' + f'{min(values):g}' + ' to ' + f'{max(values):g}'


def _flatten(d: dict, prefix: str, out: dict, skip = ()):
    """Nested dict -> flat keys prefix + key1_key2 ; lists summarized (_summary_list)."""
    if not isinstance(d, dict):   # json file holding a list or a value
        out[prefix.rstrip('_')] = _summary_list(list(d)) if isinstance(d, (list, tuple)) else d
        return out
    for (key, value) in d.items():
        if key in skip or key == 'class_description':
            continue
        if isinstance(value, dict):
            _flatten(value, prefix + str(key) + '_', out, skip)
        elif isinstance(value, (list, tuple)):
            out[prefix + str(key)] = _summary_list(list(value))
        else:
            out[prefix + str(key)] = value
    return out


def _lasers_ON(lasers: dict) -> dict:
    """Keys f)_COMBI_laser_<nm>nm_... of the lasers ON (same keys as transfer_data_SPIM1D)."""
    out = {}
    for laser in (lasers or {}).get('lasers', []):
        if laser.get('state') != 'ON':
            continue
        prefix = 'f)_COMBI_laser_' + f"{laser['wavelength_nm']:g}" + 'nm_'
        out[prefix + 'state'] = 'ON'
        out[prefix + 'measured wavelength (nm)'] = laser.get('measured_wavelength_nm')
        out[prefix + 'power (mW)'] = laser.get('power_mW')
        out[prefix + 'max_power (mW)'] = laser.get('max_power_mW')
    return out


def _metadata_from_name(data_name: str) -> dict:
    """Parameters written in the name of the acquisition folder (obj_<object>_source_<source>_Lc_<Lc>nm_Gr_<grating>_
    <scan mode>_im_<thickness>x<Np>_ti_<time>ms_zoom_x<zoom>), for the acquisitions without a metadata file."""
    import re
    out = {}
    m = re.match(r'^obj_(.+?)_source_(.+?)_(?:Lc_([\d.]+)nm_Gr_(\d+)_)?(.+?)_(?:im_)?(\d+)x(\d+)(?:_.*?)?_ti_(\d+)ms(?:_zoom_x(\d+))?', data_name)
    if m:
        (obj, source, Lc, gr, scan_mode, thick, Np, ti, zoom) = m.groups()
        out['a)_ACQ_object'] = obj
        out['a)_ACQ_light_source'] = source
        if Lc:
            out['a)_ACQ_spectro_(central wavelength, grating)'] = Lc + ', ' + gr
        out['a)_ACQ_scan_mode'] = scan_mode
        out['a)_ACQ_pattern_thickness'] = int(thick)
        out['a)_ACQ_Np'] = int(Np)
        out['a)_ACQ_exposure_time (ms)'] = int(ti)
        if zoom:
            out['a)_ACQ_zoom'] = int(zoom)
    return out


def metadata_from_files(data_path: str) -> dict:
    """Metadata for girder of an acquisition already saved, read from its files :
    - metadata.json (acquire) : the same keys as transfer_data_SPIM1D (metadata_dict_SPIM1D) ;
    - metadata_scan_<type>.json (scan_Nz, scan_offsets, scan_focus_Nz...) : a)_SCAN_ (results per position not
      uploaded : they stay in the json file), e)_CAM_SPAT_ / d)_CAM_SPEC_ (camera), f)_COMBI_ (lasers ON) ;
    - other json files of the folder (calibrations...) : h)_<file name>_ (scalars and short lists), except
      metadata_obj_follow_Nz.json (moves of the collection objective) ;
    - H_exp.npz : laser of the H_exp ;
    - no metadata file : parameters of the name of the folder and positions of the raw data files."""
    import glob, json, re
    import numpy as np
    out = {}
    jsons = sorted(glob.glob(os.path.join(data_path, '*.json')))
    main = os.path.join(data_path, 'metadata.json')
    scans = [f for f in jsons if re.match(r'^metadata_scan_.*\.json$', os.path.basename(f))]
    if os.path.exists(main):
        from spas.acquisition_SPIM1D import read_metadata
        (DMD_params, spectrograph_params, cam_spat_params, cam_spec_params, acquisition_params, combi_params) = read_metadata(main)
        out.update(metadata_dict_SPIM1D(DMD_params, cam_spat_params, cam_spec_params, spectrograph_params, acquisition_params, combi_params))
    for f in scans:
        m = json.load(open(f, encoding = 'utf8'))
        cam = m.pop('camera', None) or {}
        lasers = m.pop('lasers', None)
        _flatten(m, 'a)_SCAN_', out, skip = ('results', 'dmd_offsets_vert_horz'))
        if 'results' in m:
            out['a)_SCAN_results'] = 'per position : see ' + os.path.basename(f)
        cam_prefix = 'd)_CAM_SPEC_' if cam.get('arm') == 'spectral' else 'e)_CAM_SPAT_'
        _flatten(cam, cam_prefix, out)
        out.update(_lasers_ON(lasers))
    for f in jsons:
        if os.path.basename(f) in ('metadata.json', 'metadata_obj_follow_Nz.json') or f in scans:
            continue   # obj_follow : moves of the collection objective, in its json file only
        name = os.path.splitext(os.path.basename(f))[0]
        _flatten(json.load(open(f, encoding = 'utf8')), 'h)_' + name + '_', out, skip = ('points', 'description'))
    hexp = os.path.join(data_path, 'H_exp.npz')
    if os.path.exists(hexp):
        with np.load(hexp) as d:
            out['a)_H_exp_shape (patterns, columns)'] = str(d['H_exp'].shape)
            if 'laser_nm' in d.files:
                out['a)_H_exp_laser'] = str(d['laser_nm'])
    if not os.path.exists(main) and not scans:
        out.update(_metadata_from_name(os.path.basename(os.path.normpath(data_path))))
        positions = sorted({float(p) for p in re.findall(r'_N[yz]_([\d.]+)mm', ' '.join(os.listdir(os.path.join(data_path, 'raw_data'))))}) \
            if os.path.isdir(os.path.join(data_path, 'raw_data')) else []
        if positions:
            out['a)_ACQ_Stage_position(mm))'] = _summary_list(positions)
        out['a)_ACQ_note'] = 'no metadata file saved with this acquisition : parameters from the name of the folder and of the raw data files'
    return _jsonable(out)


def transfer_saved_data(setup_version: str, data_folder_name: str, data_name: str, collection_access: str = 'public',
                        extra_metadata: dict = None, data_root: str = None, upload_files: bool = True) -> str:
    """
    Upload in girder an acquisition already saved (folder data/<data_folder_name>/<data_name>, with its subfolders)
    and its metadata read from its files (metadata_from_files), at <collection>/data/<setup_version>/<data_folder_name>/<data_name>.
    The files are uploaded from the data folder directly (no copy in temp) ; the files already in girder with the
    same name and size are not uploaded again : an interrupted transfer can be run again.

    Parameters
    ----------
    setup_version, data_folder_name, data_name : str
        the girder path (as transfer_data_SPIM1D).
    collection_access : str
        'public' only ('private' : no folder in girder yet).
    extra_metadata : dict
        added to the metadata (they replace the keys of the same name).
    data_root : str
        folder of the data. The default is None : ../../data from this module (C:/openspyrit/data).
    upload_files : bool
        False : metadata only (folder already uploaded).

    Returns
    -------
    data_folder_id : str
        id of the girder folder of the acquisition.
    """
    import girder_client
    if collection_access not in GIRDER_DATA_FOLDER_ID:
        raise ValueError('collection_access ' + str(collection_access) + ' : no folder in girder')
    if data_root is None:
        data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
    data_path = os.path.normpath(os.path.join(data_root, data_folder_name, data_name))
    if not os.path.isdir(data_path):
        raise FileNotFoundError(data_path)
    metadata = metadata_from_files(data_path)
    metadata.update(_jsonable(extra_metadata or {}))
    with open(GIRDER_API_KEY_FILE, 'r', encoding = 'utf8') as txt_file:
        apiKey = txt_file.read()
    gc = girder_client.GirderClient(apiUrl = GIRDER_URL)
    gc.authenticate(apiKey = apiKey)
    folder_id = GIRDER_DATA_FOLDER_ID[collection_access]
    for name in (setup_version, data_folder_name, data_name):
        folder_id = gc.createFolder(folder_id, name, reuseExisting = True)['_id']
    if upload_files:
        for entry in sorted(os.listdir(data_path)):
            gc.upload(os.path.join(data_path, entry), folder_id, 'folder', reuseExisting = True)
    gc.addMetadataToFolder(folder_id, metadata)
    print('uploaded in girder : ' + setup_version + '/' + data_folder_name + '/' + data_name + ' (' + str(len(metadata)) + ' metadata)')
    return folder_id
