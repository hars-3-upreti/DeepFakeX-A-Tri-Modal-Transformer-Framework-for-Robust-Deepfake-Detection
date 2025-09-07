from utils.utils.frequency_utils import process_all_frames_to_freq

if __name__ == "__main__":
    frame_root = "data/frames"
    freq_root = "data/frequency"

    # Choose method: 'dct' or 'fft'
    process_all_frames_to_freq(frame_root, freq_root, method='dct')
