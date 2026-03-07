from src.clipper import Clipper, CropDecision


def test_compute_face_crop_center_keeps_face_inside_crop():
    frame_width = 1920
    frame_height = 1080
    crop_width = int(frame_height * 9 / 16)

    center = Clipper._compute_face_crop_center(
        face_left=1540,
        face_right=1710,
        frame_width=frame_width,
        frame_height=frame_height,
        anchor_x=1670,
    )
    crop_x = center - (crop_width // 2)

    assert 0 <= crop_x <= frame_width - crop_width
    assert crop_x <= 1540
    assert crop_x + crop_width >= 1710


def test_fill_missing_centers_uses_nearest_successful_detection():
    assert Clipper._fill_missing_centers([-1, 120, -1, -1, 480, -1]) == [120, 120, 120, 120, 480, 480]


def test_hybrid_mode_only_uses_clip_level_crop_for_dominant_face(tmp_path):
    clipper = Clipper(output_dir=str(tmp_path), smart_crop_mode="hybrid")

    nondominant = CropDecision(center_x=700, input_width=1920, input_height=1080, dominant=False)
    dominant = CropDecision(center_x=700, input_width=1920, input_height=1080, dominant=True)

    assert not clipper._should_use_clip_level_crop(nondominant, segment_count=4)
    assert clipper._should_use_clip_level_crop(dominant, segment_count=4)
