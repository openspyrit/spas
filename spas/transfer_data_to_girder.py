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
        if combi_params is not None:
            for laser in combi_params.lasers:
                if laser['state'] != 'ON':
                    continue
                prefix = 'f)_COMBI_laser_' + f"{laser['wavelength_nm']:g}" + 'nm_'
                combi_dict2[prefix + 'state'] = laser['state']
                combi_dict2[prefix + 'measured wavelength (nm)'] = laser.get('measured_wavelength_nm')
                combi_dict2[prefix + 'power (mW)'] = laser['power_mW']
                combi_dict2[prefix + 'power (%)'] = laser['power_percent']
                combi_dict2[prefix + 'max_power (mW)'] = laser['max_power_mW']
            
        dict = {}
        dict.update(acquisition_dict2)
        dict.update(spectrograph_dict2)
        dict.update(DMD_dict2)
        dict.update(cam_spec_dict2)
        dict.update(cam_spat_dict2)
        dict.update(combi_dict2)
        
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
                metadata[prefix + 'power (%)'] = to_json(laser['power_percent'])

    gc.addMetadataToFolder(data_folder_id, metadata)
    print('calibration uploaded in girder : ' + setup_version + '/' + data_folder_name + '/' + data_name)
    #%%##################### erase temp folder ################################
    for list_temp in os.listdir('../../temp'):
        shutil.rmtree('../../temp/' + list_temp)
