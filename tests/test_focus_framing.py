from src.clipper import Clipper, ClipAnalysis, CropDecision, FaceTrackSummary, SpeakerSlot


def _make_slot(slot_id, center_x, face_left, face_right, track_ids, frame_width=1920, frame_height=1080):
    return SpeakerSlot(
        slot_id=slot_id,
        center_x=center_x,
        face_left=face_left,
        face_right=face_right,
        crop_center_x=Clipper._compute_face_crop_center(
            face_left=face_left,
            face_right=face_right,
            frame_width=frame_width,
            frame_height=frame_height,
            anchor_x=center_x,
        ),
        track_ids=track_ids,
        visibility=0.8,
        area=20000.0,
        confidence=0.9,
        score=0.7,
    )


def _make_analysis(clipper, tracks, slots, start=0.0, end=2.0, frame_width=1920, frame_height=1080):
    crop_width = int(frame_height * 9 / 16)
    sample_times = sorted({t for track in tracks.values() for t in track["times"]})
    presets = clipper._build_presets(slots, frame_width, frame_height, crop_width)
    return ClipAnalysis(
        start=start,
        end=end,
        input_width=frame_width,
        input_height=frame_height,
        crop_width=crop_width,
        sample_times=sample_times,
        audio_levels=[1.0] * len(sample_times),
        speech_words=[{"start": start, "end": end}],
        tracks=tracks,
        slots=slots,
        presets=presets,
        dominant_preset_id=f"slot:{slots[0].slot_id}",
    )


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


def test_shot_plan_switches_speakers_inside_one_keep_segment(tmp_path):
    clipper = Clipper(output_dir=str(tmp_path), smart_crop_mode="hybrid")
    tracks = {
        0: {
            "times": [0.2, 0.5, 0.8],
            "anchors": [310, 318, 305],
            "lefts": [235, 240, 232],
            "rights": [385, 390, 382],
            "areas": [22000, 22100, 21900],
            "motions": [14.0, 13.5, 14.5],
            "confidences": [0.92, 0.92, 0.91],
        },
        1: {
            "times": [1.1, 1.4, 1.7],
            "anchors": [1555, 1564, 1552],
            "lefts": [1480, 1488, 1478],
            "rights": [1630, 1638, 1628],
            "areas": [21800, 21950, 21750],
            "motions": [15.0, 14.8, 15.2],
            "confidences": [0.9, 0.91, 0.9],
        },
    }
    slots = [
        _make_slot(0, center_x=311, face_left=232, face_right=390, track_ids=[0]),
        _make_slot(1, center_x=1557, face_left=1478, face_right=1638, track_ids=[1]),
    ]
    analysis = _make_analysis(clipper, tracks, slots)

    shot_plan = clipper._build_shot_plan(analysis)
    render_segments = clipper._build_render_segments([(0.0, 1.6)], shot_plan)

    assert len(shot_plan) >= 2
    assert shot_plan[0].preset.shot_id == "slot:0"
    assert shot_plan[1].preset.shot_id == "slot:1"
    assert render_segments[0][2] == slots[0].crop_center_x
    assert render_segments[-1][2] == slots[1].crop_center_x
    assert render_segments[0][1] <= 1.0
    assert render_segments[-1][0] >= 0.9


def test_ambiguous_window_prefers_single_preset_over_dead_space(tmp_path):
    clipper = Clipper(output_dir=str(tmp_path), smart_crop_mode="hybrid")
    tracks = {
        0: {
            "times": [0.2, 0.5, 0.8],
            "anchors": [700, 706, 697],
            "lefts": [630, 636, 628],
            "rights": [770, 776, 768],
            "areas": [21000, 21050, 20950],
            "motions": [12.0, 12.4, 12.2],
            "confidences": [0.91, 0.9, 0.91],
        },
        1: {
            "times": [0.2, 0.5, 0.8],
            "anchors": [980, 986, 975],
            "lefts": [910, 916, 906],
            "rights": [1050, 1056, 1048],
            "areas": [21200, 21150, 21250],
            "motions": [11.8, 12.0, 11.9],
            "confidences": [0.9, 0.9, 0.89],
        },
    }
    slots = [
        _make_slot(0, center_x=701, face_left=628, face_right=776, track_ids=[0]),
        _make_slot(1, center_x=980, face_left=906, face_right=1056, track_ids=[1]),
    ]
    analysis = _make_analysis(clipper, tracks, slots, start=0.0, end=0.9)

    decision = clipper._choose_window_preset(analysis, 0.0, 0.9)

    assert decision.preset.kind == "single"
    assert decision.preset.slot_ids in ([0], [1])


def test_build_layout_slots_keeps_adjacent_people_separate(tmp_path):
    clipper = Clipper(output_dir=str(tmp_path), smart_crop_mode="hybrid")
    track_summaries = [
        (
            0,
            FaceTrackSummary(
                center_x=705,
                face_left=640,
                face_right=770,
                motion=14.0,
                area=21000.0,
                confidence=0.92,
                hits=6,
                visibility=0.9,
                stability=0.95,
                score=0.8,
            ),
        ),
        (
            1,
            FaceTrackSummary(
                center_x=842,
                face_left=780,
                face_right=905,
                motion=13.2,
                area=20500.0,
                confidence=0.9,
                hits=6,
                visibility=0.88,
                stability=0.94,
                score=0.78,
            ),
        ),
    ]

    slots = clipper._build_layout_slots(
        track_summaries=track_summaries,
        frame_width=1920,
        frame_height=1080,
        crop_width=int(1080 * 9 / 16),
    )

    assert len(slots) == 2
    assert slots[0].track_ids == [0]
    assert slots[1].track_ids == [1]


def test_compute_av_sync_prefers_aligned_signals():
    aligned = Clipper._compute_av_sync(
        mouth_signal=[0.0, 0.2, 0.9, 0.3, 0.8, 0.1],
        audio_signal=[0.0, 0.3, 1.0, 0.2, 0.9, 0.1],
    )
    misaligned = Clipper._compute_av_sync(
        mouth_signal=[0.0, 0.2, 0.9, 0.3, 0.8, 0.1],
        audio_signal=[0.9, 0.1, 0.0, 0.2, 0.0, 0.8],
    )

    assert aligned > misaligned


def test_score_crop_safety_prefers_centered_face():
    centered = Clipper._score_crop_safety(
        crop_center_x=720,
        face_left=660,
        face_right=780,
        crop_width=int(1080 * 9 / 16),
    )
    edge_hugging = Clipper._score_crop_safety(
        crop_center_x=720,
        face_left=470,
        face_right=590,
        crop_width=int(1080 * 9 / 16),
    )

    assert centered > edge_hugging
    assert centered > 0.6


def test_build_shot_plan_drops_stale_slot_when_other_face_is_visible(tmp_path):
    clipper = Clipper(output_dir=str(tmp_path), smart_crop_mode="hybrid")
    tracks = {
        0: {
            "times": [0.1, 0.3],
            "sample_indexes": [0, 1],
            "anchors": [325, 330],
            "lefts": [250, 255],
            "rights": [400, 405],
            "areas": [22000, 21800],
            "motions": [15.0, 14.6],
            "confidences": [0.92, 0.91],
        },
        1: {
            "times": [0.5, 0.7, 0.9],
            "sample_indexes": [2, 3, 4],
            "anchors": [1530, 1538, 1542],
            "lefts": [1456, 1462, 1468],
            "rights": [1604, 1610, 1614],
            "areas": [22400, 22500, 22600],
            "motions": [14.8, 15.1, 15.0],
            "confidences": [0.93, 0.93, 0.92],
        },
    }
    slots = [
        _make_slot(0, center_x=328, face_left=250, face_right=405, track_ids=[0]),
        _make_slot(1, center_x=1537, face_left=1456, face_right=1614, track_ids=[1]),
    ]
    analysis = ClipAnalysis(
        start=0.0,
        end=1.0,
        input_width=1920,
        input_height=1080,
        crop_width=int(1080 * 9 / 16),
        sample_times=[0.1, 0.3, 0.5, 0.7, 0.9],
        audio_levels=[1.0, 1.0, 1.0, 1.0, 1.0],
        speech_words=[{"start": 0.0, "end": 1.0}],
        tracks=tracks,
        slots=slots,
        presets=clipper._build_presets(slots, 1920, 1080, int(1080 * 9 / 16)),
        dominant_preset_id="slot:0",
    )

    shot_plan = clipper._build_shot_plan(analysis)

    assert shot_plan[0].preset.shot_id == "slot:0"
    assert shot_plan[-1].preset.shot_id == "slot:1"
    assert shot_plan[0].end <= 0.45
