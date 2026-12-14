import numpy as np
import argparse
import pandas as pd
import dask.dataframe as dd
import soundfile as sf
from tqdm import tqdm

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.ticker as mtick

import datetime as dt
from pathlib import Path
from torch import multiprocessing
import torch

import suncalc
from sklearn.cluster import KMeans
import scipy

from models.bat_call_detector.model_detector import BatCallDetector
from utils.utils import convert_df_ravenpro

import bout.assembly as bt
from file_dealer import get_related_field_records

# BatDetect2 settings used when generating detections (bd2__*.csv). Detections below this probability are not saved.
# Separate from the activity/plot thresholds (0.35 / 0.5 and SNR 3 / 7 dB) in run_pipeline_for_session_with_df.
DETECTION_THRESHOLD = 0.30
# Seconds of audio BatDetect2 processes at a time within each 30 s segment
DETECTOR_CHUNK_SIZE = 2

SEATTLE_LATITUDE = 47.655181
SEATTLE_LONGITUDE = -122.293123

SITE_NAMES = {
            'Central' : "Central Pond",
            'Foliage' : "Foliage",
            'Carp' : "Carp Pond",
            'Telephone' : "Telephone Field",
            'E18' : "E18 Bridge"
                }

SITES_FOR_YEARS = {'2025': ['Central Pond', 'Foliage', 'Telephone Field', 'Carp Pond', 'E18 Bridge'],
                   '2026': ['Central Pond', 'Foliage', 'Telephone Field', 'Carp Pond', 'E18 Bridge']
                   }

FREQ_GROUPS = {
                'E18 Bridge' : {'': [0, 96000],
                          'LF1_': [13000, 50000],
                          'HF1_': [34000, 74000],
                          'HF2_': [42000, 96000]},
                'Carp Pond' : {'': [0, 96000],
                          'LF1_': [13000, 50000],
                          'HF1_': [34000, 74000],
                          'HF2_': [42000, 96000]},

                'Foliage' : {'': [0, 96000],
                          'LF1_': [13000, 50000],
                          'HF1_': [34000, 74000],
                          'HF2_': [42000, 96000]},

                'Telephone Field' : {'': [0, 96000],
                          'LF1_': [13000, 50000],
                          'HF1_': [30000, 78000],
                          'HF2_': [41000, 102000]},

                'Central Pond' : {'': [0, 96000],
                          'LF1_': [13000, 50000],
                          'HF1_': [34000, 74000],
                          'HF2_': [42000, 96000]}
                }


LABEL_FOR_GROUPS = {
                    0: 'LF', 
                    1: 'HF'
                    }

METRIC_TAGS = {'CALLRATE':'CR',
               'BOUTTIMEPERCENTAGE':'BTP',
               'ACTIVITYINDEX':'AI'}
COLNAME_TAGS = {'CALLRATE':'callrate',
               'BOUTTIMEPERCENTAGE':'bout_time_percentage',
               'ACTIVITYINDEX':'activity_index'}
PLOT_UPPER_LIM = {'CALLRATE':1e3,
               'BOUTTIMEPERCENTAGE':1e2,
               'ACTIVITYINDEX':1e2}

def get_sd_card_folder(sd_unit):
    """Add the default prefix to numeric card IDs; preserve existing prefixes."""
    sd_unit = str(sd_unit)
    return f"UBNA_{sd_unit}" if sd_unit.isdigit() else sd_unit


def generate_segments_parallel(package_to_chunk):
    """
    Pool-friendly wrapper around `generate_segments` (pool workers take a single argument).

    Parameters
    ------------
    package_to_chunk : `dict`
        - audio_file (`pathlib.Path`), tmp_dir (`pathlib.Path`), start_time (`float`), segment_duration (`float`).
        - Passed to `generate_segments` as audio_file, output_dir, start_time and duration.

    Returns
    ------------
    output_files : `List`
        - Same as `generate_segments`: one dict per segment with input_filepath, audio_file and offset.
    """

    return generate_segments(
        audio_file=package_to_chunk['audio_file'],
        output_dir=package_to_chunk['tmp_dir'],
        start_time=package_to_chunk['start_time'],
        duration=package_to_chunk['segment_duration'],
    )

def generate_segments(audio_file: Path, output_dir: Path, start_time: float, duration: float):
    """
    Segments audio file into clips of duration length and saves them to output/tmp folder.
    Allows detection model to be run on segments instead of entire file as recommended.
    These segments will be deleted from the output/tmp folder after detections have been generated.

    Parameters
    ------------
    audio_file : `pathlib.Path`
        - The path to an audio_file from the input directory provided in the command line
    output_dir : `pathlib.Path`
        - The path to the tmp folder that saves all of our segments.
    start_time : `float`
        - The time at which the segments will start being generated from within the audio file
    duration : `float`
        - The duration of all segments generated from the audio file.

    Returns
    ------------
    output_files : `List`
        - The path (a str) to each generated segment of the given audio file will be stored in this list.
        - The offset of each generated segment of the given audio file will be stored in this list.
        - Both items are stored in a dict{} for each generated segment.
    """
    
    # Close the WAV file as soon as all segments are written
    with sf.SoundFile(audio_file) as ip_audio:

        sampling_rate = ip_audio.samplerate
        # Convert to sampled units
        ip_start = int(start_time * sampling_rate)
        ip_duration = int(duration * sampling_rate)
        ip_end = ip_audio.frames

        output_files = []

        # for the length of the duration, process the audio into duration length clips
        for sub_start in range(ip_start, ip_end, ip_duration):
            sub_end = np.minimum(sub_start + ip_duration, ip_end)

            # For file names, convert back to seconds 
            op_file = audio_file.name.replace(" ", "_")
            start_seconds =  sub_start / sampling_rate
            end_seconds =  sub_end / sampling_rate
            op_file_en = "__{:.2f}".format(start_seconds) + "_" + "{:.2f}".format(end_seconds)
            op_file = op_file[:-4] + op_file_en + ".wav"
        
            op_path = output_dir / op_file
            output_files.append({
                "input_filepath": audio_file,
                "audio_file": op_path, 
                "offset":  start_time + (sub_start/sampling_rate),
            })
        
            if (not(op_path.exists())):
                sub_length = sub_end - sub_start
                ip_audio.seek(sub_start)
                op_audio = ip_audio.read(sub_length)
                sf.write(op_path, op_audio, sampling_rate, subtype='PCM_16')

    return output_files 

def generate_segmented_paths(audio_files, cfg):
    """
    Generates and returns a list of segments using provided cfg parameters for each audio file in audio_files.

    Parameters
    ------------
    audio_files : `List`
        - List of pathlib.Path objects of the paths to each audio file in the provided input directory.
    cfg : `dict`
        - A dictionary of pipeline parameters:
        - tmp_dir is the directory where segments will be stored
        - start_time is the time at which segments are generated from each audio file.
        - segment_duration is the duration of each generated segment

    Returns
    ------------
    segmented_file_paths : `List`
        - A list of dictionaries related to every generated segment.
        - Each dictionary stores a generated segment's path in the tmp_dir and offset in the original audio file.
    """

    segmented_file_paths = []
    for audio_file in audio_files:
        segmented_file_paths += generate_segments(
            audio_file = audio_file, 
            output_dir = cfg['tmp_dir'],
            start_time = cfg['start_time'],
            duration   = cfg['segment_duration'],
        )
    return segmented_file_paths


def initialize_mappings(necessary_paths, cfg):
    """
    Generates and returns a list of mappings using provided cfg parameters for each audio segment in the provided necessary paths.

    Parameters
    ------------
    necessary_paths : `List`
        - List of dictionaries generated by generate_segmented_paths()
    cfg : `dict`
        - A dictionary of pipeline parameters:
        - models is the models in the pipeline that are being used.

    Returns
    ------------
    l_for_mapping : `List`
        - A list of dictionaries related to every generated segment with more pipeline details.
        - Each dictionary stores the prior segmented_path dict{}, the model to apply, and the original file name of the segment.
    """

    l_for_mapping = [{
        'audio_seg': audio_seg, 
        'model': cfg['models'][0],
        'original_file_name': audio_seg["input_filepath"],
        } for audio_seg in necessary_paths]

    return l_for_mapping

def get_section_of_call_in_file(detection, audio_file):
    fs = audio_file.samplerate

    call_dur = (detection['end_time'] - detection['start_time'])
    # Clamp padding to the length of the audio being read (a 30 s segment), so the window never runs past its end
    audio_duration = audio_file.frames / fs
    pad = min(min(detection['start_time'] - call_dur, audio_duration - detection['end_time']), 0.006) / 3
    start = detection['start_time'] - call_dur - (3*pad)
    duration = (2 * call_dur) + (4*pad)

    audio_file.seek(int(fs*start))
    audio_seg = audio_file.read(int(fs*duration))

    length_of_section = call_dur + (2*pad)

    return audio_seg, length_of_section

def get_snr_from_band_limited_signal(snr_call_signal, snr_noise_signal): 
    signal_power_rms = np.sqrt(np.square(snr_call_signal).mean())
    noise_power_rms = np.sqrt(np.square(snr_noise_signal).mean())
    snr = (20 * np.log10(signal_power_rms / noise_power_rms))
    return snr


def bandpass_audio_signal(audio_seg, fs, low_freq_cutoff, high_freq_cutoff):
    nyq = fs // 2
    low_cutoff = (low_freq_cutoff) / nyq
    high_cutoff =  (high_freq_cutoff) / nyq
    b, a = scipy.signal.butter(4, [low_cutoff, high_cutoff], btype='band', analog=False)
    band_limited_audio_seg = scipy.signal.filtfilt(b, a, audio_seg)

    return band_limited_audio_seg

def compute_welch_psd_of_call(call, fs, audio_info):
    freqs, welch = scipy.signal.welch(call, fs=fs, detrend=False, scaling='spectrum')
    cropped_welch = welch[(freqs<=audio_info['max_freq_visible'])]
    audio_spectrum_mag = np.abs(cropped_welch)
    audio_spectrum_db =  10*np.log10(audio_spectrum_mag)
    normalized_audio_spectrum_db = audio_spectrum_db - audio_spectrum_db.max()

    thresh = -100
    peak_db = np.zeros(len(normalized_audio_spectrum_db))+thresh
    peak_db[normalized_audio_spectrum_db>=thresh] = normalized_audio_spectrum_db[normalized_audio_spectrum_db>=thresh]

    original_freq_vector = np.arange(0, len(peak_db), 1).astype('int')
    common_freq_vector = np.linspace(0, len(peak_db)-1, audio_info['num_points']).astype('int')
    interp_kind = 'linear'
    interpolated_points_from_welch = scipy.interpolate.interp1d(original_freq_vector, peak_db, kind=interp_kind)(common_freq_vector)

    return interpolated_points_from_welch

def gather_features_of_interest(dets, kmean_welch, audio_file):
    fs = audio_file.samplerate
    features_of_interest = dict()
    features_of_interest['call_signals'] = []
    features_of_interest['welch_signals'] = []
    features_of_interest['snrs'] = []
    features_of_interest['peak_freqs'] = []
    features_of_interest['classes'] = []
    nyquist = fs//2
    for index, row in dets.iterrows():
        audio_seg, length_of_section = get_section_of_call_in_file(row, audio_file)
        
        freq_pad = 2000
        low_freq_cutoff = row['low_freq']-freq_pad
        high_freq_cutoff = min(nyquist-1, row['high_freq']+freq_pad)
        band_limited_audio_seg = bandpass_audio_signal(audio_seg, fs, low_freq_cutoff, high_freq_cutoff)

        signal = band_limited_audio_seg.copy()
        signal[:int(fs*(length_of_section))] = 0
        noise = band_limited_audio_seg - signal
        snr_call_signal = signal[-int(fs*length_of_section):]
        snr_noise_signal = noise[:int(fs*length_of_section)]
        features_of_interest['call_signals'].append(snr_call_signal)

        snr = get_snr_from_band_limited_signal(snr_call_signal, snr_noise_signal)
        features_of_interest['snrs'].append(snr)

        welch_info = dict()
        welch_info['num_points'] = 100
        max_visible_frequency = 96000
        welch_info['max_freq_visible'] = max_visible_frequency
        welch_signal = compute_welch_psd_of_call(snr_call_signal, fs, welch_info)
        features_of_interest['welch_signals'].append(welch_signal)

        peaks = np.where(welch_signal==max(welch_signal))[0][0]
        features_of_interest['peak_freqs'].append((max_visible_frequency/len(welch_signal))*peaks)
        
        welch_signal = (welch_signal).reshape(1, len(welch_signal))
        features_of_interest['classes'].append(kmean_welch.predict(welch_signal)[0])

    features_of_interest['call_signals'] = np.array(features_of_interest['call_signals'], dtype='object')

    return features_of_interest

KMEANS_TRAINING_CSV = Path(__file__).parent / '..' / 'kmeans_training_set' / '2022_all_locations_top1_inbouts_welch_signals.csv'
_KMEANS_WELCH_MODEL = None

def get_kmeans_welch_model():
    """
    Returns the LF/HF k-means model fit on the 2022 Welch PSD training set.
    The model is fit once per process on first use and reused afterwards; refitting for every
    30 s segment used to cost ~3 s per segment. Same data and random_state, so results are unchanged.
    """
    global _KMEANS_WELCH_MODEL
    if _KMEANS_WELCH_MODEL is None:
        welch_data = pd.read_csv(KMEANS_TRAINING_CSV, index_col=0, low_memory=False)
        _KMEANS_WELCH_MODEL = KMeans(n_clusters=2, n_init=10, random_state=1).fit(welch_data.values)
    return _KMEANS_WELCH_MODEL

def open_and_get_call_info(audio_file, dets):
    kmean_welch = get_kmeans_welch_model()

    features_of_interest = gather_features_of_interest(dets, kmean_welch, audio_file)

    dets.reset_index(drop=True, inplace=True)

    dets['sampling_rate'] = len(dets) * [audio_file.samplerate]
    dets.insert(0, 'SNR', features_of_interest['snrs'])
    dets.insert(0, 'peak_frequency', features_of_interest['peak_freqs'])
    dets.insert(0, 'KMEANS_CLASSES', pd.Series(features_of_interest['classes']).map(LABEL_FOR_GROUPS))

    return features_of_interest['call_signals'], dets

def classify_calls_from_file(bd2_predictions, data_params):
    file_path = Path(data_params['audio_file'])
    # Close the segment file once SNR / Welch features have been computed
    with sf.SoundFile(file_path) as audio_file:
        call_signals, dets = open_and_get_call_info(audio_file, bd2_predictions.copy())
    return dets

def _correct_annotation_offsets(annotations_df, input_file, actual_start_time):
    """Shift segment-relative detection times to file-relative times and record the original file."""
    annotations_df['start_time'] = annotations_df['start_time'] + actual_start_time
    annotations_df['end_time'] = annotations_df['end_time'] + actual_start_time
    annotations_df['input_file'] = input_file
    return annotations_df

def filter_calls_by_median_peak_frequency(bd_dets):
    """
    Keeps calls whose peak frequency is close to the file's median for their k-means class.
    LF calls: within 7 kHz of the median LF peak frequency. HF calls: above the median HF peak frequency minus 7 kHz.
    Used by both run_models (serial) and apply_models (pool).
    """
    median_peak_HF_freq = bd_dets[bd_dets['KMEANS_CLASSES']=='HF']['peak_frequency'].median()
    median_peak_LF_freq = bd_dets[bd_dets['KMEANS_CLASSES']=='LF']['peak_frequency'].median()
    print(f'Median LF frequency in File: {median_peak_LF_freq}')
    print(f'Median HF frequency in File: {median_peak_HF_freq}')
    lf_inds = (bd_dets['peak_frequency']<median_peak_LF_freq+7000)&(bd_dets['peak_frequency']>median_peak_LF_freq-7000)
    hf_inds = (bd_dets['peak_frequency']>median_peak_HF_freq-7000)

    lf_dets = bd_dets[lf_inds&(bd_dets['KMEANS_CLASSES']=='LF')]
    hf_dets = bd_dets[hf_inds&(bd_dets['KMEANS_CLASSES']=='HF')]

    all_dets = pd.concat([hf_dets, lf_dets]).sort_index()
    return all_dets

def run_models(file_mappings):
    """
    Runs the batdetect2 model to detect bat search-phase calls in the provided audio segments and saves detections into a .csv.

    Parameters
    ------------
    file_mappings : `List`
        - List of dictionaries generated by initialize_mappings()

    Returns
    ------------
    bd_dets : `pandas.DataFrame`
        - A DataFrame of detections that will also be saved in the provided output_dir under the above csv_name
        - 7 columns in this DataFrame: start_time, end_time, low_freq, high_freq, detection_confidence, event, input_file
        - Detections are always specified w.r.t their input_file; earliest start_time can be 0 and latest end_time can be 1795.
        - Events are always "Echolocation" as we are using a model that only detects search-phase calls.
    """

    bd_dets = pd.DataFrame()
    for i in tqdm(range(len(file_mappings))):
        cur_seg = file_mappings[i]
        bd_annotations_df = cur_seg['model']._run_batdetect(cur_seg['audio_seg']['audio_file'])
        bd_preds_classed = classify_calls_from_file(bd_annotations_df, cur_seg['audio_seg'])
        bd_offsetted = _correct_annotation_offsets(
                bd_preds_classed,
                cur_seg['original_file_name'],
                cur_seg['audio_seg']['offset']
            )
        bd_dets = pd.concat([bd_dets, bd_offsetted])

    return filter_calls_by_median_peak_frequency(bd_dets)

def apply_models(file_path_mappings, cfg):
    """
    Runs the batdetect2 model to detect bat search-phase calls in the provided audio segments and saves detections into a dataframe

    Parameters
    ------------
    file_mappings : `List`
        - List of dictionaries generated by initialize_mappings()
    cfg : `dict`
        - A dictionary of pipeline parameters:
        - models is the models in the pipeline that are being used.

    Returns
    ------------
    bd_preds : `pandas.DataFrame`
        - A DataFrame of detections that will also be saved in the provided output_dir under the above csv_name
        - 7 columns in this DataFrame: start_time, end_time, low_freq, high_freq, detection_confidence, event, input_file
        - Detections are always specified w.r.t their input_file; earliest start_time can be 0 and latest end_time can be 1795.
        - Events are always "Echolocation" as we are using a model that only detects search-phase calls.
    """

    torch.set_num_threads(1)
    # Results are collected inside the block; workers are shut down when detection finishes
    with multiprocessing.Pool(cfg['num_processes']) as process_pool:
        bd_dets = tqdm(
                process_pool.imap(apply_model, file_path_mappings, chunksize=1),
                desc=f"Applying BatDetect2",
                total=len(file_path_mappings),
            )

        bd_preds = pd.concat(bd_dets, ignore_index=True)

    return filter_calls_by_median_peak_frequency(bd_preds)

def apply_model(file_mapping):
    """
    Runs the batdetect2 model on a single provided audio segmens and corrects the offsets according the segment.

    Parameters
    ------------
    file_mappings : `List`
        - List of dictionaries generated by initialize_mappings()

    Returns
    ------------
    corrected_bd_dets : `pandas.DataFrame`
        - A DataFrame of detections that will also be saved in the provided output_dir under the above csv_name
        - 7 columns in this DataFrame: start_time, end_time, low_freq, high_freq, detection_confidence, event, input_file
        - Detections are always specified w.r.t their input_file; earliest start_time can be 0 and latest end_time can be 1795.
        - Events are always "Echolocation" as we are using a model that only detects search-phase calls.
    """

    bd_dets = file_mapping['model']._run_batdetect(file_mapping['audio_seg']['audio_file'])
    bd_preds_classed = classify_calls_from_file(bd_dets, file_mapping['audio_seg'])
    corrected_bd_dets = _correct_annotation_offsets(
                                                            bd_preds_classed,
                                                            file_mapping['original_file_name'],
                                                            file_mapping['audio_seg']['offset']
                                                            )

    return corrected_bd_dets

def _save_predictions(annotation_df, output_dir, cfg):
    """
    Saves a dataframe to the format that user desires: ravenpro .txt or gzipped .csv.gz
    (gzipped to keep detection files well under GitHub's 100 MiB per-file limit)
    """

    extension = ".csv.gz"
    sep = ","

    if not cfg["should_csv"]:
        extension = ".txt"
        sep = "\t"
        annotation_df = convert_df_ravenpro(annotation_df)

    filename = f"{cfg['csv_filename']}{extension}"

    csv_path = output_dir / filename
    annotation_df.to_csv(csv_path, sep=sep, index=False)
    return csv_path

def find_detections_file(output_dir, csv_filename):
    """
    Returns the path to a saved detections file: the gzipped .csv.gz (current format) if it exists,
    otherwise the legacy uncompressed .csv. Returns None if neither exists.
    """
    for extension in ('.csv.gz', '.csv'):
        path = Path(output_dir) / f"{csv_filename}{extension}"
        if path.is_file():
            return path
    return None

def read_site_detections(selection_of_dates, site):
    """
    Reads and concatenates every bd2__ detections file for a site across the matching recover folders.
    Accepts both legacy .csv files and gzipped .csv.gz files (pandas infers compression per file;
    dask cannot mix the two in one read).
    """
    output_root = Path(__file__).parent / '..' / 'output_dir'
    detection_files = sorted(output_root.glob(f"{selection_of_dates}*/{site}/bd2__*.csv"))
    detection_files += sorted(output_root.glob(f"{selection_of_dates}*/{site}/bd2__*.csv.gz"))
    return pd.concat([pd.read_csv(path) for path in detection_files], ignore_index=True)

def prepare_dets_and_get_bout_params(raw_bd2_df,  data_params):
    raw_bd2_df = raw_bd2_df[(raw_bd2_df['det_prob']>=data_params['detection_threshold_for_activity'])&(raw_bd2_df['SNR']>=data_params['SNR_threshold_for_activity'])]
    raw_bd2_df = raw_bd2_df.rename(columns={'KMEANS_CLASSES': 'freq_group'})
    file_dts = pd.to_datetime(raw_bd2_df['input_file'], format='%Y%m%d_%H%M%S', exact=False)

    anchor_start_times = file_dts + pd.to_timedelta(raw_bd2_df['start_time'].values.astype('float64'), unit='s')
    anchor_end_times = file_dts + pd.to_timedelta(raw_bd2_df['end_time'].values.astype('float64'), unit='s') 

    raw_bd2_df.insert(0, 'call_end_time', anchor_end_times)
    raw_bd2_df.insert(0, 'call_start_time', anchor_start_times)
    raw_bd2_df.insert(0, 'ref_time', anchor_start_times)

    valid_df = raw_bd2_df[(raw_bd2_df['freq_group']=='LF')|(raw_bd2_df['freq_group']=='HF')]
    valid_df = valid_df.sort_values('call_start_time')

    bout_params = bt.get_bout_params_from_location(valid_df, data_params)
    return bout_params

def prepare_and_threshold_dets_for_activity(raw_bd2dets, data_params):
    raw_bd2dets['freq_group'] = raw_bd2dets['KMEANS_CLASSES']
    file_dets = raw_bd2dets[(raw_bd2dets['det_prob']>=data_params['detection_threshold_for_activity'])&(raw_bd2dets['SNR']>=data_params['SNR_threshold_for_activity'])].copy()
    file_dets['freq_group'] = file_dets['KMEANS_CLASSES']
    file_dts = pd.to_datetime(file_dets['input_file'], format='%Y%m%d_%H%M%S', exact=False)

    anchor_start_times = file_dts + pd.to_timedelta(file_dets['start_time'].values.astype('float64'), unit='s')
    anchor_end_times = file_dts + pd.to_timedelta(file_dets['end_time'].values.astype('float64'), unit='s') 

    file_dets.insert(0, 'call_end_time', anchor_end_times)
    file_dets.insert(0, 'call_start_time', anchor_start_times)
    file_dets['ref_time'] = anchor_start_times
    file_dets['cycle_ref_time'] = pd.DatetimeIndex(file_dets['call_start_time'])

    resampled_cycle_length_df = file_dets.resample(f'30min', on='cycle_ref_time', origin='start_day')
    file_dets['cycle_ref_time'] = pd.DatetimeIndex(resampled_cycle_length_df['cycle_ref_time'].transform(lambda x: x.name))
    file_dets.insert(0, 'end_time_wrt_ref', (file_dets['call_end_time'] - file_dets['cycle_ref_time']).dt.total_seconds())
    file_dets.insert(0, 'start_time_wrt_ref', (file_dets['call_start_time'] - file_dets['cycle_ref_time']).dt.total_seconds())

    valid_df = file_dets[(file_dets['freq_group']=='LF')|(file_dets['freq_group']=='HF')]
    valid_df = valid_df.sort_values('call_start_time')

    return valid_df

def get_callrate_per_file_from_freq_group_df(freq_group_df, cfg):
    dets_per_file = freq_group_df.groupby(['ref_time'])['ref_time'].count() 
    callrate_per_file = dets_per_file / (cfg['duration']/60)

    return callrate_per_file

def get_site_bout_params(data_params):
    """
    Returns the site's bout criteria (BCIs) at the current detection/SNR thresholds.
    The site's detections are read once per run and the criteria are fit once per threshold/SNR combination,
    then reused for every frequency group (they used to be re-read and refit for each of the 12 group/threshold calls).
    """
    if data_params.get('all_site_bd2_df') is None:
        data_params['all_site_bd2_df'] = read_site_detections(data_params['cur_selection_of_dates'], data_params['site'])
    thresholds = (data_params['detection_threshold_for_activity'], data_params['SNR_threshold_for_activity'])
    bout_params_by_thresholds = data_params.setdefault('bout_params_by_thresholds', dict())
    if thresholds not in bout_params_by_thresholds:
        bout_params_by_thresholds[thresholds] = prepare_dets_and_get_bout_params(data_params['all_site_bd2_df'], data_params)
    return bout_params_by_thresholds[thresholds]

def get_btp_per_file_from_freq_group_df(valid_df, data_params, cfg):
    empty_btp = pd.Series(dtype=float, index=pd.DatetimeIndex([], name="ref_time"))
    if valid_df.empty:
        return empty_btp
    bout_params = get_site_bout_params(data_params)
    batdetect2_preds_with_bouttags = bt.classify_bouts_in_detector_preds_for_freqgroups(valid_df, bout_params)
    bout_metrics = bt.construct_bout_metrics_from_location_df_for_freqgroups(batdetect2_preds_with_bouttags)
    if bout_metrics.empty:
            return empty_btp
    bout_metrics['ref_time'] = pd.DatetimeIndex(bout_metrics['start_time_of_bout'])
    bout_metrics['total_bout_duration_in_secs'] = bout_metrics['bout_duration_in_secs']
    bout_metrics = bout_metrics.set_index('ref_time')
    bout_duration_per_file = bout_metrics.resample(f"30min")['total_bout_duration_in_secs'].sum()
    btp_per_file = 100 * (bout_duration_per_file / (cfg['duration']))

    return btp_per_file

def get_ai_per_file_from_freq_group_df(valid_df, data_params):
    temp = valid_df.resample(f'{data_params["index_time_block_in_secs"]}s', on='ref_time')['ref_time'].count()
    temp[temp>0] = 1
    activity_indices = temp.resample(f"{data_params['cycle_length']}min").sum()
    return activity_indices

def get_activity_index_per_time_on_index(num_blocks_presence, data_params):
    return 100*(num_blocks_presence / (data_params["time_on_in_secs"] / (data_params["index_time_block_in_secs"])))

def get_recording_pieces(file_starts, file_duration_secs, bin_minutes):
    """
    Splits each recorded file into pieces at the plot's time-bin boundaries (e.g. every 30 min from midnight UTC).
    A 5-min file inside one bin is a single piece; a 50-min file starting at :00 becomes a 30-min piece (:00-:30)
    and a 20-min piece (:30-:50). Activity metrics are computed per piece and normalized by the piece's recorded
    seconds, so they are correct for any ON/OFF schedule.
    Returns a DataFrame indexed by piece start time with columns file_start and recorded_secs.
    """
    rows = []
    bin_length = pd.Timedelta(minutes=bin_minutes)
    for file_start in sorted(pd.DatetimeIndex(file_starts)):
        file_end = file_start + pd.Timedelta(seconds=file_duration_secs)
        piece_start = file_start
        while piece_start < file_end:
            piece_end = min(file_end, piece_start.floor(bin_length) + bin_length)
            rows.append((piece_start, file_start, (piece_end - piece_start).total_seconds()))
            piece_start = piece_end
    pieces = pd.DataFrame(rows, columns=['piece_start', 'file_start', 'recorded_secs'])
    return pieces.set_index('piece_start')

def assign_times_to_pieces(times, pieces):
    """
    Returns, for each time, the start of the piece it falls in (the last piece starting at or before it).
    Times before the first piece get NaT. The result has one entry per input time, in the same order.
    """
    times = pd.DatetimeIndex(times)
    piece_starts = pieces.index
    positions = piece_starts.searchsorted(times, side='right') - 1
    assigned = pd.Series(pd.NaT, index=np.arange(len(times)), dtype='datetime64[ns]')
    valid = positions >= 0
    assigned[valid] = piece_starts[positions[valid]]
    return assigned

def get_callrate_per_piece(freq_group_df, pieces):
    """Calls per recorded minute in each piece."""
    call_times = (pd.to_datetime(freq_group_df['input_file'], format="%Y%m%d_%H%M%S", exact=False)
                  + pd.to_timedelta(freq_group_df['start_time'].values.astype('float64'), unit='s'))
    calls_per_piece = assign_times_to_pieces(call_times, pieces).value_counts()
    calls_per_piece = calls_per_piece.reindex(pieces.index, fill_value=0)
    return calls_per_piece / (pieces['recorded_secs'] / 60)

def get_btp_per_piece(valid_df, data_params, pieces):
    """
    Percentage of each piece's recorded seconds that falls inside bouts. Each bout's seconds are split across the
    pieces it overlaps, so a bout crossing a bin boundary in a long recording is counted in both bins.
    """
    empty_btp = pd.Series(0.0, index=pieces.index)
    if valid_df.empty:
        return empty_btp
    bout_params = get_site_bout_params(data_params)
    batdetect2_preds_with_bouttags = bt.classify_bouts_in_detector_preds_for_freqgroups(valid_df, bout_params)
    bout_metrics = bt.construct_bout_metrics_from_location_df_for_freqgroups(batdetect2_preds_with_bouttags)
    if bout_metrics.empty:
        return empty_btp
    piece_starts = pieces.index.values.astype('datetime64[ns]').astype('int64')
    piece_ends = piece_starts + (pieces['recorded_secs'].values * 1e9).astype('int64')
    bout_starts = pd.DatetimeIndex(bout_metrics['start_time_of_bout']).values.astype('datetime64[ns]').astype('int64')
    bout_ends = pd.DatetimeIndex(bout_metrics['end_time_of_bout']).values.astype('datetime64[ns]').astype('int64')
    bout_ns_per_piece = np.zeros(len(pieces), dtype='int64')
    for bout_start, bout_end in zip(bout_starts, bout_ends):
        overlap = np.minimum(bout_end, piece_ends) - np.maximum(bout_start, piece_starts)
        bout_ns_per_piece += np.clip(overlap, 0, None)
    bout_secs_per_piece = pd.Series(bout_ns_per_piece / 1e9, index=pieces.index)
    return 100 * (bout_secs_per_piece / pieces['recorded_secs'])

def get_ai_per_piece(valid_df, pieces, index_time_block_in_secs=5):
    """Percentage of each piece's recorded 5-s blocks that contain at least one call."""
    if valid_df.empty:
        return pd.Series(0.0, index=pieces.index)
    calls_per_block = valid_df.resample(f'{index_time_block_in_secs}s', on='ref_time')['ref_time'].count()
    blocks_with_calls = calls_per_block[calls_per_block > 0].index
    blocks_per_piece = assign_times_to_pieces(blocks_with_calls, pieces).value_counts()
    blocks_per_piece = blocks_per_piece.reindex(pieces.index, fill_value=0)
    return 100 * (blocks_per_piece / (pieces['recorded_secs'] / index_time_block_in_secs))

def construct_activity_arr(cfg, data_params, save=True):
    """
    Constructs DataFrames corresponding to different important ways of storing activity for a deployment session.
    plot_df is an activity grid with date headers and time indices and number of detections as values.
    activity_df is a 2-column dataframe with datetime indices and corresponding number of calls detected for resampling purposes.

    Parameters
    ------------
    csv_name : `str`
        - The detections of bat search-phase calls in each audio file existing in the provided input directory.
        - Stored as "bd2__recover-DATE_UBNA_###.csv"
    ref_audio_files : `List`
        - A list of audio files that should be recorded by the Audiomoth representing the times that were recorded.
    good_audio_files : `List`
        - A list of audio files that are error-free and were fed into the MSDS pipeline.
    output_dir : `str`
        - The path to the output directory where the activity grid and the 2-column activity .csv files will be saved.
    show_PST : `boolean`
        - A flag whether user wants to time in PST instead of UTC.
        - For example, today's 03:00 UTC will become yesterday's 20:00 PST (-7 hrs)

    Returns
    ------------
    plot_df : `pd.DataFrame`
        - Rows corresponding to the time of day ranging, for example, from 03:00 to 13:00 UTC.
        - Columns corresponding to the days of activity ranging, for example, from 2023-06-10 to 2023-06-15
        - Cell value corresponding to the number of detections per 30-min of each day
            - Values are 0 for error-files, 1 for call-absence, number of detections otherwise.
            - Recordings where the Audiomoth experienced errors are colored red.
    """

    csv_tag = cfg["csv_filename"].split('__')[-1]
    file_tag = f'DETTHRESH0p{int(100*data_params["detection_threshold_for_activity"])}_SNR{data_params["SNR_threshold_for_activity"]}dB'
    ref_datetimes = pd.to_datetime(data_params['ref_audio_files'], format="%Y%m%d_%H%M%S", exact=False)
    good_datetimes = pd.to_datetime(data_params['good_audio_files'], format="%Y%m%d_%H%M%S", exact=False)

    # One row per piece of each recorded file (split at the plot's 30-min bins), normalized by its recorded seconds.
    # Pieces of files with errors stay NaN (drawn red); pieces of good files with no calls are 0.
    pieces = get_recording_pieces(ref_datetimes, cfg['duration'], data_params.get('resample_in_min', 30))
    good_piece_mask = pieces['file_start'].isin(good_datetimes).values
    activity_datetimes_for_pieces = pieces.index.tz_localize('UTC')

    def to_activity_arr(values_per_piece, column_name):
        values = values_per_piece.where(good_piece_mask)
        activity_arr = pd.DataFrame({"date_and_time_UTC": activity_datetimes_for_pieces, column_name: values.values})
        return activity_arr.set_index("date_and_time_UTC")

    rawdets = pd.read_csv(find_detections_file(data_params["output_dir"], cfg["csv_filename"]))
    dets = rawdets[(rawdets['det_prob']>=data_params['detection_threshold_for_activity'])&(rawdets['SNR']>=data_params['SNR_threshold_for_activity'])].copy()
    activity_callrate_arr = pd.DataFrame()
    activity_btp_arr = pd.DataFrame()
    activity_ai_arr = pd.DataFrame()
    for group in ['', 'LF', 'HF']:
        if group != '':
            freq_group_df = dets.loc[dets['KMEANS_CLASSES']==group].copy()
        else:
            freq_group_df = dets.copy()
        callrate_per_piece = get_callrate_per_piece(freq_group_df, pieces)
        activity_callrate_arr = pd.concat([activity_callrate_arr, to_activity_arr(callrate_per_piece, f"{group}callrate")], axis=1)

        valid_df = prepare_and_threshold_dets_for_activity(freq_group_df, data_params)
        btp_per_piece = get_btp_per_piece(valid_df, data_params, pieces)
        activity_btp_arr = pd.concat([activity_btp_arr, to_activity_arr(btp_per_piece, f"{group}bout_time_percentage")], axis=1)

        ai_per_piece = get_ai_per_piece(valid_df, pieces)
        activity_ai_arr = pd.concat([activity_ai_arr, to_activity_arr(ai_per_piece, f"{group}activity_index")], axis=1)

    if save:
        activity_callrate_arr.to_csv(f"{data_params['output_dir']}/CALLRATE__{csv_tag}_{file_tag}.csv")
        activity_btp_arr.to_csv(f"{data_params['output_dir']}/BOUTTIMEPERCENTAGE__{csv_tag}_{file_tag}.csv")
        activity_ai_arr.to_csv(f"{data_params['output_dir']}/ACTIVITYINDEX__{csv_tag}_{file_tag}.csv")

    return activity_callrate_arr


def shape_activity_array_into_grid(cfg, data_params, group):

    csv_tag = cfg['csv_filename'].split('__')[-1]
    file_tag = f'DETTHRESH0p{int(100*data_params["detection_threshold_for_activity"])}_SNR{data_params["SNR_threshold_for_activity"]}dB'

    activity_arr = pd.read_csv(f"{data_params['output_dir']}/{cfg['METRIC']}__{csv_tag}_{file_tag}.csv", index_col=0)
    activity_arr.index = pd.DatetimeIndex(activity_arr.index)

    resampled_df = activity_arr.resample(data_params["resample_tag"]).mean().between_time(cfg['recording_start'], cfg['recording_end'], inclusive='left')

    activity_datetimes = pd.to_datetime(resampled_df.index.values)
    raw_dates = activity_datetimes.date
    raw_times = activity_datetimes.strftime("%H:%M")

    col_name = f"{group}{cfg['COL_TAG']}"
    data = list(zip(raw_dates, raw_times, resampled_df[col_name]))
    activity = pd.DataFrame(data, columns=["Date (UTC)", "Time (UTC)", col_name])
    activity_df = activity.pivot(index="Time (UTC)", columns="Date (UTC)", values=col_name)
    activity_df.columns = pd.to_datetime(activity_df.columns).strftime('%m/%d/%y')
    activity_df.to_csv(f"{data_params['output_dir']}/{cfg['METRIC']}_plot__{group}{csv_tag}_{file_tag}.csv")

    return activity_df


def plot_activity_grid(plot_df, cfg, data_params, group, show_PST=False, save=True):
    """
    Plots the above-returned plot_df DataFrame that represents activity over a deployment session.

    Parameters
    ------------
    plot_df : `pd.DataFrame`
        - Rows corresponding to the time of day ranging, for example, from 03:00 to 13:00 UTC.
        - Columns corresponding to the days of activity ranging, for example, from 2023-06-10 to 2023-06-15
        - Cell value corresponding to the number of detections per 30-min of each day
    output_dir : `str`
        - The path to the output directory where the activity grid and the 2-column activity .csv files will be saved.
    recover_folder : `str`
        - The name of the recover folder for the input deployment directory: recover-DATE
    audiomoth_folder : `str`
        - The name of the audiomoth SD card # folder for the input deployment directory: UBNA_###
    site_name: `str`
        - The location where the Audiomoth was deployed; Found using the field records.
    show_PST : `boolean`
        - A flag whether user wants to time in PST instead of UTC.
        - For example, today's 03:00 UTC will become yesterday's 20:00 PST (-7 hrs)
    """

    plot_title = group
    if plot_title!='':
        plot_title = group.upper().replace('_', ' ')
    plot_df = plot_df.replace(0, 1e-6)
    # masked_array_for_nodets = np.ma.masked_where(plot_df.values==np.NaN, plot_df.values)
    cmap = plt.get_cmap('viridis')
    cmap.set_bad(color='red', alpha=1.0)
    plot_dates = [''] * len(plot_df.columns)
    plot_dates[::3] = plot_df.columns[::3]
    plot_times = [''] * len(plot_df.index)
    plot_times[::3] = plot_df.index[::3]

    plt.rcParams.update({'font.size': 16})
    plt.figure(figsize=(12, 8))
    plt.title(f"{plot_title}Activity ({cfg['METRIC_TAG']}) from {data_params['site']}", loc='left', y=1.05)
    plt.imshow(plot_df, cmap=cmap, norm=colors.LogNorm(vmin=1e-1, vmax=cfg['UPPER_LIM']))
    plt.yticks(np.arange(0, len(plot_df.index))-0.5, plot_times, rotation=45)
    plt.xticks(np.arange(0, len(plot_df.columns))-0.5, plot_dates, rotation=45)
    plt.grid(which='both')
    plt.ylabel('UTC Time (HH:MM)')
    if show_PST:
        plt.ylabel('PST Time (HH:MM)')
    plt.xlabel('Date (MM/DD/YY)')
    plt.colorbar()
    file_tag = f'DETTHRESH0p{int(100*data_params["detection_threshold_for_activity"])}_SNR{data_params["SNR_threshold_for_activity"]}dB'
    if save:
        plt.savefig(f"{data_params['output_dir']}/{cfg['METRIC']}_plot__{group}{data_params['recover_folder']}_{data_params['audiomoth_folder']}_{file_tag}.png", bbox_inches='tight', pad_inches=0.5)
    plt.tight_layout()
    plt.close()

def construct_cumulative_activity(data_params, cfg, group, save=True):
    """
    Constructs a cumulative appended DataFrame grid using dask.dataframe.
    This DataFrame gathers all detected activity contained in output_dir for a given site.

    Parameters
    ------------
    output_dir : `str`
        - The output directory that will save the cumulative dataframes.
    site : `str`
        - The site we wish to assemble all activity from.
    resample_tag : `str`
        - The resample_tag associated with resampling: choose above 30T like 1H, 2H or D.

    Returns
    ------------
    activity_df : `pd.DataFrame`
        - Rows corresponding to the time of day ranging, for example, from 03:00 to 13:00 UTC.
        - Columns corresponding to the days of activity ranging, for example, from 2023-06-10 to 2023-06-15
        - Cell value corresponding to the number of detections per 30-min of each day
            - Values are 0 for error-files, 1 for call-absence, number of detections otherwise.
            - Recordings where the Audiomoth experienced errors are colored red.
    """

    file_tag = f'DETTHRESH0p{int(100*data_params["detection_threshold_for_activity"])}_SNR{data_params["SNR_threshold_for_activity"]}dB'
    new_df = dd.read_csv(f"{Path(__file__).parent}/../output_dir/{data_params['selection_of_dates']}/{data_params['site']}/{cfg['METRIC']}__*_{file_tag}.csv", assume_missing=True).compute()
    new_df["date_and_time_UTC"] = pd.to_datetime(new_df["date_and_time_UTC"], format="%Y-%m-%d %H:%M:%S%z")
    new_df = new_df.set_index('date_and_time_UTC')
    new_df = new_df[~new_df.index.duplicated(keep='first')]
    
    expected_dts = pd.date_range(new_df.iloc[0].name, new_df.iloc[-1].name, freq='10min')
    valid_nan_df = new_df.reindex(expected_dts, fill_value=np.NaN).reset_index()
    resampled_df = valid_nan_df.resample(data_params["resample_tag"], on="index").mean().between_time(cfg['recording_start'], cfg['recording_end'], inclusive='left').dropna()
    expected_dts = pd.date_range(resampled_df.iloc[0].name, resampled_df.iloc[-1].name, freq='30min')
    valid_resampled_nan_df = resampled_df.reindex(expected_dts, fill_value=np.NaN)

    activity_datetimes = pd.to_datetime(valid_resampled_nan_df.index.values)
    raw_dates = activity_datetimes.date
    raw_times = activity_datetimes.strftime("%H:%M")
    mask = valid_resampled_nan_df.columns.str.contains(f'{group}.*')
    data = list(zip(raw_dates, raw_times, valid_resampled_nan_df[f'{group}{cfg["COL_TAG"]}']))
    activity = pd.DataFrame(data, columns=["Date (UTC)", "Time (UTC)", f'{group}{cfg["COL_TAG"]}'])
    activity_df = activity.pivot(index="Time (UTC)", columns="Date (UTC)", values=f'{group}{cfg["COL_TAG"]}')
    activity_df.columns = pd.to_datetime(activity_df.columns).strftime('%m/%d/%y')
    cum_plots_dir = f'{Path(__file__).parent}/../output_dir/cumulative_plots/'
    if save:
        (Path(cum_plots_dir)/cfg["METRIC"]).mkdir(parents=True, exist_ok=True)
        save_folder = f'{cum_plots_dir}/{cfg["METRIC"]}/{data_params["selection_of_dates"][8:12]}'
        file_tag1 = f'{data_params["selection_of_dates"][8:12]}{cfg["METRIC"]}'
        file_tag2 = f'{group}{data_params["site"].split()[0]}_{data_params["resample_tag"]}'
        file_tag3 = f'DETTHRESH0p{int(100*data_params["detection_threshold_for_activity"])}_SNR{data_params["SNR_threshold_for_activity"]}dB'
        activity_df.to_csv(f'{save_folder}/cumulative_{file_tag1}__{file_tag2}__{file_tag3}.csv')

    return activity_df

def plot_cumulative_activity(activity_df, data_params, group, save=True, plot_in_line=False):
    """
    Plots the cumulative appended DataFrame grid of all detected activity a given site.

    Parameters
    ------------
    activity_df : `pd.DataFrame`
        - Rows corresponding to the time of day ranging, for example, from 03:00 to 13:00 UTC.
        - Columns corresponding to the days of activity ranging, for example, from 2023-06-10 to 2023-06-15
        - Cell value corresponding to the number of detections per 30-min of each day
    output_dir : `str`
        - The output directory that will save the cumulative dataframes.
    site : `str`
        - The site we wish to assemble all activity from.
    resample_tag : `str`
        - The resample_tag associated with resampling: choose above 30T like 1H, 2H or D.
    """

    plot_title = group
    if plot_title!='':
        if len(plot_title)==2:
            plot_title = group + ' '
        else:
            plot_title = group.upper().replace('_', ' ')

    plot_df = activity_df.replace(0, 1e-6)
    activity_times = pd.DatetimeIndex(plot_df.index).tz_localize('UTC')
    ylabel = 'UTC'
    if data_params["show_PST"]:
        activity_times = activity_times.tz_convert(tz='US/Pacific')
        ylabel = 'PST'
    activity_times = activity_times.strftime("%H:%M")

    cmap = plt.get_cmap('viridis')
    cmap.set_bad(color='red')
    plot_dates = [''] * len(plot_df.columns)
    plot_dates[::14] = plot_df.columns[::14]
    plot_times = [''] * len(activity_times)
    plot_times[::6] = activity_times[::6]

    activity_dates = pd.to_datetime(plot_df.columns.values, format='%m/%d/%y')
    activity_lat = [SEATTLE_LATITUDE]*len(activity_dates)
    activity_lon = [SEATTLE_LONGITUDE]*len(activity_dates)
    sunrise_time = pd.DatetimeIndex(suncalc.get_times(activity_dates, activity_lon, activity_lat)['sunrise_end'])
    sunset_time = pd.DatetimeIndex(suncalc.get_times(activity_dates, activity_lon, activity_lat)['sunset_start'])
    sunrise_seconds_from_midnight = sunrise_time.hour * 3600 + sunrise_time.minute*60 + sunrise_time.second
    sunset_seconds_from_midnight = sunset_time.hour * 3600 + sunset_time.minute*60 + sunset_time.second

    recent_sunrise = sunrise_time.tz_convert(tz="US/Pacific").strftime("%H:%M")[-1]
    recent_sunset = sunset_time.tz_convert(tz="US/Pacific").strftime("%H:%M")[-1]

    plt.rcParams.update({'font.size': 3*len(plot_dates)**0.5})
    plt.figure(figsize=(len(plot_dates)/4, len(plot_times)/4))
    plt.title(f"{plot_title}Activity ({data_params['METRIC_TAG']}) from {data_params['site']}", loc='center', y=1.05, fontsize=(4)*len(plot_dates)**0.5)
    plt.plot(np.arange(0, len(plot_dates)), ((sunset_seconds_from_midnight / (30*60)) % len(plot_times)) - 0.5, 
            color='white', linewidth=5, linestyle='dashed', label=f'Time of Sunset (Recent: {recent_sunset} Pacific)')
    # Rows are 30 min bins from 00:00 UTC; row 16 = 08:00 UTC = midnight PST (UTC-8). One line for the whole year,
    # so during daylight time (PDT) it falls at 01:00 local clock time.
    plt.axhline(y=16-0.5, linewidth=5, linestyle='dashed', color='white', label='Midnight 0:00 PST (08:00 UTC)')
    plt.plot(np.arange(0, len(plot_dates)), ((sunrise_seconds_from_midnight / (30*60)) % len(plot_times)) - 0.5, 
            color='white', linewidth=5, linestyle='dashed', label=f'Time of Sunrise (Recent: {recent_sunrise} Pacific)')
    if data_params['METRIC_TAG']=='CR':
        plt.imshow(plot_df, cmap=cmap, norm=colors.LogNorm(vmin=1e-1, vmax=data_params['UPPER_LIM']))
    else:
        plt.imshow(plot_df, cmap=cmap, vmin=0, vmax=1e2)
    plt.yticks(np.arange(0, len(plot_times))-0.5, plot_times, rotation=30)
    plt.xticks(np.arange(0, len(plot_dates))-0.5, plot_dates, rotation=30)
    plt.ylabel(f'{ylabel} Time (HH:MM)')
    plt.xlabel('Date (MM/DD/YY)')
    cbar = plt.colorbar()
    if data_params['METRIC_TAG'] == 'BTP' or data_params['METRIC_TAG'] == 'AI':
        cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
    # plt.legend(loc=3, fontsize=(2.5*len(plot_dates)**0.5))
    plt.grid(which='both')
    plt.tight_layout()
    cum_plots_dir = f'{Path(__file__).parent}/../output_dir/cumulative_plots'
    if save:
        (Path(cum_plots_dir)/data_params["METRIC"]).mkdir(parents=True, exist_ok=True)
        save_folder = f'{cum_plots_dir}/{data_params["METRIC"]}/{data_params["selection_of_dates"][8:12]}'
        file_tag1 = f'{data_params["selection_of_dates"][8:12]}{data_params["METRIC"]}'
        file_tag2 = f'{group}{data_params["site"].split()[0]}_{data_params["resample_tag"]}'
        file_tag3 = f'DETTHRESH0p{int(100*data_params["detection_threshold_for_activity"])}_SNR{data_params["SNR_threshold_for_activity"]}dB'
        plt.savefig(f'{save_folder}/cumulative_{file_tag1}__{file_tag2}__{file_tag3}.png', bbox_inches='tight')
    if plot_in_line:
        plt.show()
    else:
        plt.close()

def delete_segments(necessary_paths):
    """
    Deletes the segments whose paths are stored in necessary_paths

    Parameters
    ------------
    necessary_paths : `List`
        - A list of dictionaries generated from generate_segmented_paths()
    """

    for path in necessary_paths:
        path['audio_file'].unlink(missing_ok=False)


def run_pipeline_on_file(file, cfg):
    bd_preds = pd.DataFrame()

    if not cfg['output_dir'].is_dir():
        cfg['output_dir'].mkdir(parents=True, exist_ok=True)
    if not cfg['tmp_dir'].is_dir():
        cfg['tmp_dir'].mkdir(parents=True, exist_ok=True)

    if (cfg['run_model']):
        cfg["csv_filename"] = f"batdetect2_pipeline_{file.name.split('.')[0]}"
        print(f"Generating detections for {file.name}")
        segmented_file_paths = generate_segmented_paths([file], cfg)
        file_path_mappings = initialize_mappings(segmented_file_paths, cfg)
        bd_preds = run_models(file_path_mappings)
        # The command line never sets 'save', so save by default; notebooks can set cfg['save'] = False
        if cfg.get('save', True):
            _save_predictions(bd_preds, cfg['output_dir'], cfg)
        delete_segments(segmented_file_paths)

    return bd_preds


def run_pipeline_for_individual_files_with_df(cfg):

    good_location_df, data_params = get_params_relevant_to_data_at_location(cfg)

    bd_preds = pd.DataFrame()

    if not data_params['output_dir'].is_dir():
        data_params['output_dir'].mkdir(parents=True, exist_ok=True)
    if not cfg['tmp_dir'].is_dir():
        cfg['tmp_dir'].mkdir(parents=True, exist_ok=True)

    if (cfg['run_model']):
        for file in data_params['good_audio_files']:
            cfg["csv_filename"] = f"bd2__{data_params['site'].split()[0]}_{file.name.split('.')[0]}"
            if cfg['skip_existing'] and find_detections_file(data_params['output_dir'], cfg['csv_filename']) is not None:
                print(f'Detections for this {file.name} have already been generated!')
            else:
                print(f"Generating detections for {file.name}")
                recover_folder = good_location_df.loc[good_location_df['file_path'] == str(file), 'recover_folder'].values[0]
                audiomoth_folder = good_location_df.loc[good_location_df['file_path'] == str(file), "sd_card_num"].values[0]
                print(f"This file exists under {recover_folder}/{get_sd_card_folder(audiomoth_folder)}")
                segmented_file_paths = generate_segmented_paths([file], cfg)
                file_path_mappings = initialize_mappings(segmented_file_paths, cfg)
                if (cfg["num_processes"] <= 1):
                    bd_preds = run_models(file_path_mappings)
                else:
                    bd_preds = apply_models(file_path_mappings, cfg)
                bd_preds["Site name"] = data_params['site']
                bd_preds["Recover Folder"] = recover_folder
                bd_preds["SD Card"] = audiomoth_folder
                bd_preds["File Duration"] = f'{cfg["duration"]}'
                _save_predictions(bd_preds, data_params['output_dir'], cfg)
                delete_segments(segmented_file_paths)

    return bd_preds


def get_params_relevant_to_data_at_location(cfg):
    data_params = dict()
    data_params['site'] = cfg['site']
    print(f"Searching for files from {cfg['site']} in {cfg['month']} {cfg['year']}")

    hard_drive_df = dd.read_csv(f'{Path(__file__).parent}/../output_dir/ubna_data_*_collected_audio_records.csv', dtype=str).compute()
    if 'Unnamed: 0' in hard_drive_df.columns:
        hard_drive_df.drop(columns='Unnamed: 0', inplace=True)
    hard_drive_df["datetime_UTC"] = pd.DatetimeIndex(hard_drive_df["datetime_UTC"])
    hard_drive_df.set_index("datetime_UTC", inplace=True)
    
    files_from_location = filter_df_with_location(hard_drive_df, cfg)
    data_params['output_dir'] = cfg["output_dir"] / data_params["site"]
    print(f"Will save csv file to {data_params['output_dir']}")

    data_params['ref_audio_files'] = sorted(list(files_from_location["file_path"].apply(lambda x : Path(x)).values))
    file_status_cond = files_from_location["file_status"] == "Usable for detection"
    file_duration_cond = np.isclose(files_from_location["file_duration"].astype('float'), cfg['duration'])
    good_location_df = files_from_location.loc[file_status_cond&file_duration_cond]
    data_params['good_audio_files'] = sorted(list(good_location_df["file_path"].apply(lambda x : Path(x)).values))

    if data_params['good_audio_files'] == data_params['ref_audio_files']:
        print("All files from deployment session good!")
    else:
        print("Error files exist!")

    print(f"Will be looking at {len(data_params['good_audio_files'])} files from {data_params['site']}")

    return good_location_df, data_params


def filter_df_with_location(ubna_data_df, cfg):
    site_name_cond = ubna_data_df["site_name"] == cfg['site']
    file_year_cond = ubna_data_df.index.year == (dt.datetime.strptime(cfg['year'], '%Y')).year
    file_month_cond = ubna_data_df.index.month == (dt.datetime.strptime(cfg['month'], '%B')).month
    minute_cond = np.logical_or((ubna_data_df.index).minute == 30, (ubna_data_df.index).minute == 0)
    datetime_cond = np.logical_and((ubna_data_df.index).second == 0, minute_cond)
    file_error_cond = np.logical_and((ubna_data_df["file_duration"]!='File has no comment due to error!'), (ubna_data_df["file_duration"]!='File has no Audiomoth-related comment'))
    all_errors_cond = np.logical_and((ubna_data_df["file_duration"]!='Is empty!'), file_error_cond)
    file_date_cond = np.logical_and(file_year_cond, file_month_cond)

    filtered_location_df = ubna_data_df.loc[site_name_cond&datetime_cond&file_date_cond&all_errors_cond].sort_index()
    filtered_location_nightly_df = filtered_location_df.between_time(cfg['recording_start'], cfg['recording_end'], inclusive="left")

    return filtered_location_nightly_df


def run_pipeline_for_session_with_df(cfg):

    data_params = get_params_relevant_to_data(cfg)
    cfg["csv_filename"] = f"bd2__{data_params['recover_folder']}_{data_params['audiomoth_folder']}"

    bd_preds = pd.DataFrame()

    if not data_params['output_dir'].is_dir():
        data_params['output_dir'].mkdir(parents=True, exist_ok=True)
    if not cfg['tmp_dir'].is_dir():
        cfg['tmp_dir'].mkdir(parents=True, exist_ok=True)

    packages_to_chunk = []
    for path in data_params['good_audio_files']:
        chunk_instructions_and_files = dict()
        chunk_instructions_and_files['audio_file'] = path
        chunk_instructions_and_files['tmp_dir'] = cfg['tmp_dir']
        chunk_instructions_and_files['start_time'] = cfg['start_time']
        chunk_instructions_and_files['segment_duration'] = cfg['segment_duration']
        packages_to_chunk+=[chunk_instructions_and_files]

    if (cfg['run_model']):
        if (cfg["num_processes"] <= 1):
            segmented_file_paths = []
            for package in tqdm(packages_to_chunk, desc="Segmenting Files"):
                segmented_file_paths+=[generate_segments_parallel(package)]
            segmented_file_paths = np.concatenate(list(segmented_file_paths))
        else:
            torch.set_num_threads(1)
            ctx = multiprocessing.get_context("spawn")
            # Results are collected inside the block; segmentation workers exit before detection starts
            with ctx.Pool(processes=cfg["num_processes"]) as pool:
                segmented_file_paths = (tqdm(pool.imap(generate_segments_parallel, packages_to_chunk, chunksize=1),
                                desc=f"Segmenting Files", total=len(packages_to_chunk),))
                segmented_file_paths = np.concatenate(list(segmented_file_paths))
        file_path_mappings = initialize_mappings(segmented_file_paths, cfg)
        if (cfg["num_processes"] <= 1):
            bd_preds = run_models(file_path_mappings)
        else:
            bd_preds = apply_models(file_path_mappings, cfg)
        bd_preds["Recover Folder"] = data_params['recover_folder']
        bd_preds["SD Card"] = data_params["audiomoth_folder"]
        bd_preds["Site name"] = data_params['site']
        _save_predictions(bd_preds, data_params['output_dir'], cfg)
        delete_segments(segmented_file_paths)

    if (cfg['generate_fig']):
        data_params['resample_in_min'] = 30
        data_params['resample_tag'] = f"{data_params['resample_in_min']}min"
        for det_thresh in [0.35, 0.5]:
            data_params['detection_threshold_for_activity'] = det_thresh
            for snr in [3, 7]:
                data_params['SNR_threshold_for_activity'] = snr
                construct_activity_arr(cfg, data_params)
                for group in ['', 'LF', 'HF']:
                    for cfg['METRIC'] in ['CALLRATE', 'BOUTTIMEPERCENTAGE', 'ACTIVITYINDEX']:
                        cfg['METRIC_TAG'] = METRIC_TAGS[cfg['METRIC']]
                        cfg['COL_TAG'] = COLNAME_TAGS[cfg['METRIC']]
                        cfg['UPPER_LIM'] = PLOT_UPPER_LIM[cfg['METRIC']]
                        activity_df = shape_activity_array_into_grid(cfg, data_params, group)
                        plot_activity_grid(activity_df, cfg, data_params, group, save=True)
                        if data_params["site"] != "(Site not found in Field Records)":
                            # Same year as this recovery; handles both recover-YYYY* and archived recover-YYYY_detections/recover-YYYY*
                            data_params['selection_of_dates'] = f"{data_params['cur_selection_of_dates']}*"
                            cumulative_activity_df = construct_cumulative_activity(data_params, cfg, group)
                            data_params['show_PST'] = False
                            data_params['UPPER_LIM'] = cfg['UPPER_LIM']
                            data_params['METRIC_TAG'] = cfg['METRIC_TAG']
                            data_params['METRIC'] = cfg['METRIC']
                            plot_cumulative_activity(cumulative_activity_df, data_params, group)

    return bd_preds

def read_schedule_from_field_records(recover_folder, sd_unit):
    """ON/OFF seconds for this recovery + SD card from ../ubna-field/field_records/ubna_YYYY.csv, or None if not found."""
    try:
        df_fr = get_related_field_records(recover_folder.split('-')[1][:8])
    except Exception as error:
        print(f"Could not read field records for {recover_folder}: {error}")
        return None
    if df_fr.empty or 'ON (secs)' not in df_fr.columns:
        return None
    rows = df_fr[(df_fr['Upload folder name'] == recover_folder) & (df_fr['SD card #'] == str(sd_unit).zfill(3))]
    schedules = set()
    for on_secs, off_secs in zip(rows['ON (secs)'], rows['OFF (secs)']):
        try:
            schedules.add((int(float(on_secs)), int(float(off_secs))))
        except ValueError:
            continue
    if len(schedules) > 1:
        raise ValueError(f"Field records list more than one ON/OFF schedule for {recover_folder} SD {sd_unit}: {sorted(schedules)}")
    return schedules.pop() if schedules else None

def read_schedule_from_config(audio_dir):
    """ON/OFF seconds from the AudioMoth's CONFIG.TXT in audio_dir, or None if missing or unreadable."""
    config_path = Path(audio_dir) / 'CONFIG.TXT'
    if not config_path.is_file():
        return None
    config_details = pd.read_csv(config_path, header=0, index_col=0, sep=" : ", engine='python').transpose()
    config_details.columns = config_details.columns.str.strip()
    try:
        on_secs = int(float(str(config_details['Recording duration (s)'].values[0]).strip()))
        off_secs = int(float(str(config_details['Sleep duration (s)'].values[0]).strip()))
    except (KeyError, ValueError):
        return None
    return (on_secs, off_secs)

def set_recording_schedule(cfg, recover_folder, sd_unit, audio_dir):
    """
    Sets cfg['duration'] (seconds ON) and cfg['cycle_length'] (ON + OFF) when they weren't given on the command line.
    Uses the field records and the SD card's CONFIG.TXT; stops if they disagree or neither has the schedule.
    """
    if cfg.get('duration') is not None and cfg.get('cycle_length') is not None:
        print(f"Using recording schedule from arguments: ON {cfg['duration']} s, cycle {cfg['cycle_length']} s")
        return
    from_field_records = read_schedule_from_field_records(recover_folder, sd_unit)
    from_config = read_schedule_from_config(audio_dir)
    if from_field_records and from_config and from_field_records != from_config:
        raise ValueError(f"ON/OFF schedule for {recover_folder} SD {sd_unit} differs between field records "
                         f"(ON {from_field_records[0]} s, OFF {from_field_records[1]} s) and {Path(audio_dir) / 'CONFIG.TXT'} "
                         f"(ON {from_config[0]} s, OFF {from_config[1]} s). Fix the records or pass --duration and --cycle_length.")
    schedule = from_field_records or from_config
    if schedule is None:
        raise ValueError(f"No ON/OFF schedule found for {recover_folder} SD {sd_unit} in the field records or CONFIG.TXT. "
                         f"Pass --duration and --cycle_length.")
    sources = [name for name, found in [("field records", from_field_records), ("CONFIG.TXT", from_config)] if found]
    on_secs, off_secs = schedule
    if cfg.get('duration') is None:
        cfg['duration'] = on_secs
    if cfg.get('cycle_length') is None:
        cfg['cycle_length'] = on_secs + off_secs
    print(f"Recording schedule for {recover_folder} SD {sd_unit}: ON {on_secs} s, OFF {off_secs} s "
          f"(from {' and '.join(sources)}) -> duration {cfg['duration']} s, cycle length {cfg['cycle_length']} s")

def get_params_relevant_to_data(cfg, data_drive_num=9):
    data_params = dict()
    data_params['recover_folder'] = cfg['recover_folder']
    data_params['current_year_recovery'] = data_params['recover_folder'][8:12]
    if int(data_params['current_year_recovery']) < 2026:
        data_params['cur_selection_of_dates'] = f'recover-{data_params["current_year_recovery"]}_detections/recover-{data_params["current_year_recovery"]}'
    else:
        data_params['cur_selection_of_dates'] = f'recover-{data_params["current_year_recovery"]}'
    data_params["audiomoth_folder"] = get_sd_card_folder(cfg['sd_unit'])
    print(f"Searching for files from {cfg['recover_folder']} and {data_params['audiomoth_folder']}")

    # --records_csv (CLI) names the file_dealer.py output to use; data_drive_num is kept as a fallback for notebooks
    records_csv = cfg.get('records_csv') or f'ubna_data_{int(data_drive_num):02d}_collected_audio_records.csv'
    print(f"Reading recording records from output_dir/{records_csv}")
    cur_data_records = dd.read_csv(f'{Path(__file__).parent}/../output_dir/{records_csv}', dtype=str).compute()
    if 'Unnamed: 0' in cur_data_records.columns:
        cur_data_records.drop(columns='Unnamed: 0', inplace=True)
    cur_data_records["datetime_UTC"] = pd.DatetimeIndex(cur_data_records["datetime_UTC"])
    cur_data_records.set_index("datetime_UTC", inplace=True) 
    
    # Learn ON/OFF from the field records (checked against CONFIG.TXT) unless --duration/--cycle_length were given
    session_files = cur_data_records[(cur_data_records["recover_folder"] == data_params['recover_folder'])
                                     & (cur_data_records["sd_card_num"] == cfg["sd_unit"])]
    audio_dir = Path(session_files['file_path'].values[0]).parent if not session_files.empty else Path('.')
    set_recording_schedule(cfg, data_params['recover_folder'], cfg['sd_unit'], audio_dir)
    files_from_deployment_session = filter_df_with_deployment_session(cur_data_records, data_params['recover_folder'], cfg)
    site_name = files_from_deployment_session["site_name"].values[0]
    data_params["site"] = site_name
    data_params["site_tag"] = site_name.split()[0]
    if data_params["site"] != "(Site not found in Field Records)":
        data_params['output_dir'] = cfg["output_dir"] / data_params["site"]
    elif cfg['site']!='none':
        data_params['output_dir'] = cfg["output_dir"] / cfg['site']
        data_params['site'] = cfg['site']
    else:
        data_params['output_dir'] = cfg["output_dir"] / data_params["audiomoth_folder"]
    print(f"Will save csv file to {data_params['output_dir']}")

    data_params['ref_audio_files'] = sorted(list(files_from_deployment_session["file_path"].apply(lambda x : Path(x)).values))
    file_status_cond = files_from_deployment_session["file_status"] == "Usable for detection"
    file_duration_cond = files_from_deployment_session["file_duration"].astype('float') >= (cfg['duration'] - 1)
    good_deploy_session_df = files_from_deployment_session.loc[file_status_cond & file_duration_cond]
    data_params['good_audio_files'] = sorted(list(good_deploy_session_df["file_path"].apply(lambda x : Path(x)).values))

    if data_params['good_audio_files'] == data_params['ref_audio_files']:
        print("All files from deployment session good!")
    else:
        print("Error files exist!")

    return data_params

def filter_df_with_deployment_session(ubna_data_df, recover_folder, cfg):
    recover_folder_cond = ubna_data_df["recover_folder"] == recover_folder
    sd_unit_cond = ubna_data_df["sd_card_num"] == cfg["sd_unit"]
    filtered_location_df = ubna_data_df.loc[recover_folder_cond&sd_unit_cond].sort_index()

    start_time, end_time = get_recording_period(Path(filtered_location_df['file_path'].values[0]).parent)
    file_minutes = pd.to_datetime(filtered_location_df.index.minute, format="%M")
    offset_from_config = dt.timedelta(minutes=dt.datetime.strptime(start_time, "%H:%M").minute)
    corrected_minutes = (file_minutes - offset_from_config).minute
    datetime_cond = np.logical_and(np.mod(corrected_minutes, (cfg['cycle_length']/60)) == 0, filtered_location_df.index.second == 0)
    file_error_cond = np.logical_and((filtered_location_df["file_duration"]!='File has no comment due to error!'), (filtered_location_df["file_duration"]!='File has no Audiomoth-related comment'))
    all_errors_cond = np.logical_and((filtered_location_df["file_duration"]!='Is empty!'), file_error_cond)
    filtered_location_df = filtered_location_df.loc[datetime_cond&all_errors_cond].sort_index()
    filtered_location_nightly_df = filtered_location_df.between_time(cfg['recording_start'], cfg['recording_end'], inclusive="left")

    return filtered_location_nightly_df


def get_recording_period(audio_dir):
    """
    Gets configured recording period of Audiomoth over a deployment session using CONFIG.TXT.

    Parameters
    ------------
    audio_dir : `str`
        - The directory of Audiomoth recordings + CONFIG.TXT corresponding to a deployment session.

    Returns
    ------------
    start_time : `str`
        - The start time of the configured recording period.
    end_time : `str`
        - The end time of the configured recording period.
    """
    
    config_path = audio_dir / 'CONFIG.TXT'
    if (config_path.is_file()):
        config_details = pd.read_csv(config_path, header=0, index_col=0, sep=" : ", engine='python').transpose()
        config_details.columns = config_details.columns.str.strip()
        recording_period = config_details['Recording period 1'].values[0]
        period_tokens = recording_period.split(' ')
    else:
        period_tokens = ["00:00", "-", "23:59"]
    start_time = period_tokens[0]
    end_time = period_tokens[2]
    if end_time == "24:00":
        end_time = "23:59"

    return start_time, end_time

def parse_args():
    """
    Defines the command line interface for the pipeline.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_audio",
        type=str,
        help="the directory of WAV files to process",
        default="none"
    )
    parser.add_argument(
        "--recover_folder",
        type=str,
        help="The recover-DATE folder we have saved files into",
        default="none"
    )
    parser.add_argument(
        "--sd_unit",
        type=str,
        help="The SD card # we have saved files into",
        default="none"
    )
    parser.add_argument(
        "--site",
        type=str,
        help="The site we have collected files from",
        default="none"
    )
    parser.add_argument(
        "--year",
        type=str,
        help="The full year from which we want files",
        default="none"
    )
    parser.add_argument(
        "--month",
        type=str,
        help="The month's full name from which we want files",
        default="none"
    )
    parser.add_argument(
        "--recording_start",
        type=str,
        help="The start time of files to look at (inclusive)"
    )
    parser.add_argument(
        "--recording_end",
        type=str,
        help="The end time of files to look at (non-inclusive)"
    )
    parser.add_argument(
        "--duration",
        type=int,
        help="Seconds of audio recorded per cycle (AudioMoth ON time). For --recover_folder/--sd_unit runs, read from the field records if not given; otherwise defaults to 1795",
        default=None
    )
    parser.add_argument(
        "--cycle_length",
        type=int,
        help="Seconds between file starts (ON + OFF). For --recover_folder/--sd_unit runs, read from the field records if not given; otherwise defaults to 1800",
        default=None
    )
    parser.add_argument(
        "--output_directory",
        type=str,
        help="the directory where the .csv file goes",
        default="output_dir",
    )
    parser.add_argument(
        "--tmp_directory",
        type=str,
        help="the temp directory where the audio segments go",
        default="output/tmp",
    )
    parser.add_argument(
        "--records_csv",
        type=str,
        help="name of the file_dealer.py records csv in output_dir for the drive being processed",
        default="ubna_data_09_collected_audio_records.csv",
    )
    parser.add_argument(
        "--run_model",
        action="store_true",
        help="Do you want to run the model? As opposed to just generating the figure",
    )
    parser.add_argument(
        "--generate_fig",
        action="store_true",
        help="Do you want to generate and save a corresponding summary figure?",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Generate CSV instead of TSV",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="skip generating detections for files if .csv already exist",
    )
    parser.add_argument(
        "--num_processes",
        type=int,
        default=1,
    )
    return vars(parser.parse_args())


if __name__ == "__main__":
    args = parse_args()
    
    cfg = dict()
    cfg["time_expansion_factor"] = 1.0
    # Offset (seconds) from the beginning of the audio file to start processing
    cfg["start_time"] = 0.0
    # Input audio is divided into segments of this duration (seconds), each processed individually
    cfg["segment_duration"] = 30.0
    cfg["models"] = [BatCallDetector(detection_threshold=DETECTION_THRESHOLD,
                                    spec_slices=False,
                                    chunk_size=DETECTOR_CHUNK_SIZE,
                                    time_expansion_factor=1.0,
                                    quiet=False,
                                    cnn_features=True)]
    
    cfg["input_audio"] = args['input_audio']
    cfg["recover_folder"] = args["recover_folder"]
    cfg["sd_unit"] = args["sd_unit"]
    cfg["site"] = args["site"]
    cfg["year"] = args["year"]
    cfg["month"] = args["month"]
    cfg['recording_start'] = args['recording_start']
    cfg['recording_end'] = args['recording_end']
    cfg['duration'] = args['duration']
    cfg['cycle_length'] = args['cycle_length']
    cfg["output_dir"] = Path(args["output_directory"])
    cfg["tmp_dir"] = Path(args["tmp_directory"])
    cfg["records_csv"] = args["records_csv"]
    cfg["run_model"] = args["run_model"]
    cfg["generate_fig"] = args["generate_fig"]
    cfg["should_csv"] = args["csv"]
    cfg["skip_existing"] = args['skip_existing']
    cfg["num_processes"] = args["num_processes"]

    if cfg['input_audio']!='none':
        if Path(cfg['input_audio']).is_file():
            run_pipeline_on_file(Path(cfg['input_audio']), cfg)
        elif Path(cfg['input_audio']).is_dir():
            input_dir = Path(cfg['input_audio'])
            for file in input_dir.iterdir():
                cfg['input_audio'] = file
                run_pipeline_on_file(file, cfg)

    if cfg["recover_folder"]!="none" and cfg["sd_unit"]!="none":
        run_pipeline_for_session_with_df(cfg)

    if cfg['site']!="none" and cfg["year"]!="none" and cfg["month"]!="none":
        # Location-year-month mode keeps the 2022 defaults when --duration/--cycle_length aren't given
        cfg['duration'] = cfg['duration'] if cfg['duration'] is not None else 1795
        cfg['cycle_length'] = cfg['cycle_length'] if cfg['cycle_length'] is not None else 1800
        run_pipeline_for_individual_files_with_df(cfg)
