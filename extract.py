from utils.video_utils import extract_all_videos

if __name__ == "__main__":
    input_root = "archive"
    output_root = "data/frames"
    label_map = {
        "Celeb-real": 0,
        "YouTube-real": 0,
        "Celeb-synthesis": 1,
    }

    extract_all_videos(input_root, output_root, label_map, fps_interval=1)
