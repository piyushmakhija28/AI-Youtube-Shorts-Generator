"""Triad test suite for real-time multi-angle facial emotion camera switcher.

Validates positive golden path switching (Speaker Close-up, Reaction Cutaway, Split-Stack),
negative input handling (stream desynchronization, empty feeds, invalid layouts), and
edge cases (refractory hysteresis barrier, rapid speaker bounce, max-hold timeouts, GACS score).
"""

import math
from typing import Dict, List, Tuple
import numpy as np
import pytest

from shorts_generator.sovereign import (
    CameraAngle,
    CameraAngleState,
    CameraFrameFeed,
    CameraStreamSyncError,
    CameraSwitchStateMachine,
    CameraSwitchTimeline,
    EmotionCategory,
    EmotionSwitcherError,
    FaceActionUnits,
    FaceEmotionScore,
    FacialEmotionCameraSwitcher,
    FacialEmotionPromptRubric,
    FacialLandmarkTrackingError,
    LayoutCropBox,
    LayoutSynthesisError,
    MultiAngleSwitchingDAG,
    RefractoryViolationError,
    SlidingEmotionBuffer,
    SwitchDecision,
    SwitchLayoutMode,
)


def create_synthetic_landmarks(
    jaw_open: float = 0.1,
    brow_raise: float = 0.2,
    smile: float = 0.3,
    tilt_deg: float = 0.0
) -> np.ndarray:
    """Generate synthetic 68-point facial landmark array with custom facial geometry.

    Args:
        jaw_open: Relative aperture of the mouth opening.
        brow_raise: Relative elevation of the eyebrow points.
        smile: Relative lateral width of mouth corners.
        tilt_deg: Head rotation angle in degrees.

    Returns:
        NumPy float32 array with shape (68, 2).
    """
    pts = np.zeros((68, 2), dtype=np.float32)
    pts[27] = [100.0, 80.0]  # Nose bridge
    pts[8] = [100.0, 180.0]  # Chin
    pts[0] = [50.0, 100.0]   # Left jaw
    pts[16] = [150.0, 100.0] # Right jaw

    pts[21] = [85.0, 70.0 - brow_raise * 30.0]   # Left inner brow
    pts[22] = [115.0, 70.0 - brow_raise * 30.0]  # Right inner brow
    pts[17] = [60.0, 72.0 - brow_raise * 20.0]   # Left outer brow
    pts[26] = [140.0, 72.0 - brow_raise * 20.0]  # Right outer brow

    pts[51] = [100.0, 130.0]                     # Upper lip center
    pts[57] = [100.0, 130.0 + jaw_open * 40.0]   # Lower lip center
    pts[48] = [80.0 - smile * 15.0, 132.0]       # Left mouth corner
    pts[54] = [120.0 + smile * 15.0, 132.0]      # Right mouth corner

    if abs(tilt_deg) > 0.01:
        rad = math.radians(tilt_deg)
        cos_t, sin_t = math.cos(rad), math.sin(rad)
        center = pts[27].copy()
        for i in range(68):
            diff = pts[i] - center
            pts[i][0] = center[0] + (diff[0] * cos_t - diff[1] * sin_t)
            pts[i][1] = center[1] + (diff[0] * sin_t + diff[1] * cos_t)

    return pts


class TestEmotionSwitcherPositive:
    """Positive test cases verifying golden path camera switching behavior."""

    def test_golden_speaker_closeup_switch(self) -> None:
        """Verifies active speech on Host triggers Speaker Close-up layout."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5)
        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=0.0),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=0.0),
        ]
        vad = {0: 0.85, 1: 0.05}

        decision = switcher.evaluate_frame_slice(t=0.0, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is not None
        assert decision.layout_mode == SwitchLayoutMode.SPEAKER_CLOSEUP
        assert decision.primary_angle == CameraAngle.CAMERA_0_HOST
        assert decision.secondary_angle is None
        assert decision.primary_crop.width == 1080
        assert decision.primary_crop.height == 1920

    def test_golden_shock_reaction_cutaway(self) -> None:
        """Verifies intense jaw-drop and brow raise on non-speaker triggers Reaction Cutaway."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5)
        shock_landmarks = create_synthetic_landmarks(jaw_open=0.85, brow_raise=0.90)

        switcher.state_machine._last_cut_time = 0.0
        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=2.0),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=2.0, landmarks=shock_landmarks),
        ]
        vad = {0: 0.90, 1: 0.0}

        decision = switcher.evaluate_frame_slice(t=2.0, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is not None
        assert decision.layout_mode == SwitchLayoutMode.REACTION_CUTAWAY
        assert decision.primary_angle == CameraAngle.CAMERA_1_GUEST
        assert decision.trigger_emotion == EmotionCategory.SURPRISE

    def test_golden_amusement_reaction_cutaway(self) -> None:
        """Verifies intense smile and cheek raise triggers amusement reaction cutaway."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5)
        laugh_landmarks = create_synthetic_landmarks(smile=0.95, jaw_open=0.55)

        switcher.state_machine._last_cut_time = 0.0
        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=2.5),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=2.5, landmarks=laugh_landmarks),
        ]
        vad = {0: 0.80, 1: 0.0}

        decision = switcher.evaluate_frame_slice(t=2.5, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is not None
        assert decision.layout_mode == SwitchLayoutMode.REACTION_CUTAWAY
        assert decision.primary_angle == CameraAngle.CAMERA_1_GUEST
        assert decision.trigger_emotion == EmotionCategory.AMUSEMENT

    def test_golden_split_stack_vertical_on_debate(self) -> None:
        """Verifies simultaneous high speech energy triggers vertical 50/50 split stack."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5)
        switcher.state_machine._last_cut_time = 0.0

        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=3.0),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=3.0),
        ]
        vad = {0: 0.88, 1: 0.82}

        decision = switcher.evaluate_frame_slice(t=3.0, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is not None
        assert decision.layout_mode == SwitchLayoutMode.SPLIT_STACK_VERTICAL
        assert decision.primary_angle == CameraAngle.CAMERA_0_HOST
        assert decision.secondary_angle == CameraAngle.CAMERA_1_GUEST
        assert decision.primary_crop.height == 960
        assert decision.secondary_crop is not None
        assert decision.secondary_crop.height == 960

    def test_golden_pip_badge_crop_synthesis(self) -> None:
        """Verifies Picture-in-Picture layout crop box synthesis."""
        switcher = FacialEmotionCameraSwitcher()
        main_crop, pip_crop = switcher.compute_layout_crops(SwitchLayoutMode.PICTURE_IN_PICTURE)

        assert main_crop.width == 1080
        assert main_crop.height == 1920
        assert pip_crop is not None
        assert pip_crop.width == 320
        assert pip_crop.height == 320
        assert pip_crop.pane_id == "pip_badge"

    def test_sliding_buffer_pomdp_belief_update(self) -> None:
        """Verifies sliding emotion buffer maintains belief state and Merkle root."""
        buf = SlidingEmotionBuffer(window_sec=2.0)
        state = CameraAngleState(
            camera_id=0,
            angle=CameraAngle.CAMERA_0_HOST,
            timestamp=1.0,
            is_speaker=True,
            speech_energy=0.8,
            emotion_score=FaceEmotionScore(
                emotion=EmotionCategory.SURPRISE,
                confidence=0.9,
                intensity=0.85,
                action_units=FaceActionUnits(au26_jaw_drop=0.8),
                reaction_priority_score=0.95,
                editorial_reasoning="Test shock"
            )
        )
        initial_hash = buf.merkle_chain_hash
        buf.append_state(state)

        assert buf.merkle_chain_hash != initial_hash
        assert buf.get_latest_state(0) == state
        assert buf._belief_state[0] > 0.5


class TestEmotionSwitcherNegative:
    """Negative test cases verifying error rejection and graceful degradation."""

    def test_desynchronized_camera_streams_raises_sync_error(self) -> None:
        """Verifies temporal drift across camera inputs exceeding tolerance raises CameraStreamSyncError."""
        switcher = FacialEmotionCameraSwitcher(sync_tolerance_sec=0.1)
        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=1.00),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=1.25),
        ]
        vad = {0: 0.5, 1: 0.0}

        with pytest.raises(CameraStreamSyncError) as exc_info:
            switcher.evaluate_frame_slice(t=1.0, camera_feeds=feeds, speaker_energy_map=vad)
        assert "Camera stream desynchronization detected" in str(exc_info.value)

    def test_empty_camera_feeds_raises_sync_error(self) -> None:
        """Verifies passing an empty set of camera feeds raises CameraStreamSyncError."""
        dag = MultiAngleSwitchingDAG()
        with pytest.raises(CameraStreamSyncError):
            dag.synchronize_barrier([])

    def test_unsupported_layout_crop_synthesis_raises_layout_error(self) -> None:
        """Verifies attempting to compute crops for an invalid layout raises LayoutSynthesisError."""
        switcher = FacialEmotionCameraSwitcher()
        with pytest.raises(LayoutSynthesisError):
            switcher.compute_layout_crops("invalid_custom_mode")  # type: ignore

    def test_missing_landmarks_graceful_fallback(self) -> None:
        """Verifies feeds with None landmarks fall back gracefully to neutral default units."""
        switcher = FacialEmotionCameraSwitcher()
        feed = CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=0.0, landmarks=None)
        au = switcher._extract_action_units(feed)

        assert au.au01_inner_brow_raise == 0.0
        assert au.au26_jaw_drop == 0.0
        assert au.head_tilt_deg == 0.0


class TestEmotionSwitcherEdgeCases:
    """Edge-case test cases verifying boundary stability and pacing guarantees."""

    def test_refractory_hysteresis_anti_jitter_enforcement(self) -> None:
        """Verifies that an intense emotion spike during the refractory period does NOT trigger a cut."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5)
        switcher.state_machine._last_cut_time = 2.0
        shock_landmarks = create_synthetic_landmarks(jaw_open=0.9, brow_raise=0.9)

        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=2.8),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=2.8, landmarks=shock_landmarks),
        ]
        vad = {0: 0.8, 1: 0.0}

        decision = switcher.evaluate_frame_slice(t=2.8, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is None

    def test_rapid_alternating_speech_turns(self) -> None:
        """Verifies sub-second speaker flip-flops do not cause rapid camera ping-pong cuts."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5)
        switcher.state_machine._last_cut_time = 1.0

        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=1.8),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=1.8),
        ]
        vad = {0: 0.1, 1: 0.8}

        decision = switcher.evaluate_frame_slice(t=1.8, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is None

    def test_max_hold_timeout_forces_cut(self) -> None:
        """Verifies that a static camera shot exceeding max_hold_sec (6.0s) triggers a cut."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5, max_hold_sec=6.0)
        switcher.state_machine._last_cut_time = 0.0
        switcher.state_machine._current_primary = CameraAngle.CAMERA_0_HOST

        feeds = [
            CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=6.5),
            CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=6.5),
        ]
        vad = {0: 0.7, 1: 0.0}

        decision = switcher.evaluate_frame_slice(t=6.5, camera_feeds=feeds, speaker_energy_map=vad)
        assert decision is not None
        assert decision.timestamp == 6.5

    def test_timeline_gacs_score_and_pacing(self) -> None:
        """Verifies full-timeline simulation calculates valid GACS score and pacing metrics."""
        switcher = FacialEmotionCameraSwitcher(min_hold_sec=1.5, max_hold_sec=5.0)

        def mock_stream_gen(t: float) -> Tuple[List[CameraFrameFeed], Dict[int, float]]:
            if t < 4.0:
                host_spk = 0.8
                guest_spk = 0.0
                lm = None
            elif t < 7.0:
                host_spk = 0.9
                guest_spk = 0.0
                lm = create_synthetic_landmarks(jaw_open=0.85, brow_raise=0.88)
            elif t < 12.0:
                host_spk = 0.85
                guest_spk = 0.82
                lm = None
            else:
                host_spk = 0.0
                guest_spk = 0.85
                lm = None

            feeds = [
                CameraFrameFeed(camera_id=0, angle=CameraAngle.CAMERA_0_HOST, timestamp=t),
                CameraFrameFeed(camera_id=1, angle=CameraAngle.CAMERA_1_GUEST, timestamp=t, landmarks=lm),
            ]
            vad = {0: host_spk, 1: guest_spk}
            return feeds, vad

        timeline = switcher.process_timeline(duration_sec=15.0, step_sec=0.5, stream_generator=mock_stream_gen)

        assert isinstance(timeline, CameraSwitchTimeline)
        assert timeline.total_cuts >= 3
        assert timeline.refractory_violations == 0
        assert timeline.gacs_score >= 0.90
        assert timeline.cuts_per_minute >= 10.0
        assert len(timeline.merkle_root_hash) == 64
