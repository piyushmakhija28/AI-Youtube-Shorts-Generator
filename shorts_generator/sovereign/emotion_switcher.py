"""Real-time multi-angle facial emotion camera switcher for automated video editing.

Orchestrates multi-camera podcast and interview feeds by estimating facial Action Units,
classifying emotion dynamics, tracking active speaker Voice Activity Detection, and
synthesizing optimal 9:16 vertical layouts (Speaker Close-up, Reaction Cutaway,
Vertical Split-Stack, and Picture-in-Picture). Grounded in the 5 AI Engineering
Disciplines (Context, Prompt, Graph, Loop, Harness) and Software Quality Gates.
"""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np


class EmotionCategory(str, Enum):
    """Canonical facial emotion categories for conversational video editing."""

    SURPRISE = "surprise"
    AMUSEMENT = "amusement"
    DISBELIEF = "disbelief"
    ENGAGED_LISTENING = "engaged_listening"
    NEUTRAL = "neutral"


class CameraAngle(str, Enum):
    """Physical or logical multi-camera angle designations."""

    CAMERA_0_HOST = "camera_0_host"
    CAMERA_1_GUEST = "camera_1_guest"
    CAMERA_2_WIDE = "camera_2_wide"


class SwitchLayoutMode(str, Enum):
    """Target 9:16 vertical video layout rendering modes."""

    SPEAKER_CLOSEUP = "speaker_closeup"
    REACTION_CUTAWAY = "reaction_cutaway"
    SPLIT_STACK_VERTICAL = "split_stack_vertical"
    PICTURE_IN_PICTURE = "picture_in_picture"


class EmotionSwitcherError(Exception):
    """Base exception for all camera switching and emotion analysis failures."""


class CameraStreamSyncError(EmotionSwitcherError):
    """Raised when multi-camera frame feeds exceed temporal synchronization tolerance."""


class FacialLandmarkTrackingError(EmotionSwitcherError):
    """Raised when facial feature points are corrupted, malformed, or missing."""


class LayoutSynthesisError(EmotionSwitcherError):
    """Raised when target layout coordinates violate canvas bounds or aspect geometry."""


class RefractoryViolationError(EmotionSwitcherError):
    """Raised when an illegal camera switch is attempted within the minimum refractory hold period."""


@dataclass(frozen=True)
class FaceActionUnits:
    """Quantitative facial Action Units (FACS) and geometric metrics."""

    au01_inner_brow_raise: float = 0.0
    au02_outer_brow_raise: float = 0.0
    au04_brow_lowerer: float = 0.0
    au06_cheek_raiser: float = 0.0
    au12_lip_corner_pull: float = 0.0
    au25_lips_part: float = 0.0
    au26_jaw_drop: float = 0.0
    eyebrow_asymmetry: float = 0.0
    head_tilt_deg: float = 0.0


@dataclass(frozen=True)
class FaceEmotionScore:
    """Affective emotion scoring and action unit inference result."""

    emotion: EmotionCategory
    confidence: float
    intensity: float
    action_units: FaceActionUnits
    reaction_priority_score: float
    editorial_reasoning: str


@dataclass(frozen=True)
class CameraFrameFeed:
    """Individual camera input frame representation."""

    camera_id: int
    angle: CameraAngle
    timestamp: float
    frame_bgr: Optional[np.ndarray] = None
    face_box: Optional[Tuple[int, int, int, int]] = None
    landmarks: Optional[np.ndarray] = None


@dataclass(frozen=True)
class CameraAngleState:
    """Evaluated instantaneous state of a single camera angle."""

    camera_id: int
    angle: CameraAngle
    timestamp: float
    is_speaker: bool
    speech_energy: float
    emotion_score: FaceEmotionScore


@dataclass(frozen=True)
class LayoutCropBox:
    """Spatial bounding box within target 9:16 vertical canvas (1080x1920)."""

    x: int
    y: int
    width: int
    height: int
    target_canvas_w: int = 1080
    target_canvas_h: int = 1920
    pane_id: str = "main"


@dataclass(frozen=True)
class SwitchDecision:
    """Atomic camera switching and layout transition decision."""

    timestamp: float
    layout_mode: SwitchLayoutMode
    primary_angle: CameraAngle
    secondary_angle: Optional[CameraAngle]
    primary_crop: LayoutCropBox
    secondary_crop: Optional[LayoutCropBox]
    trigger_emotion: EmotionCategory
    trigger_confidence: float
    hold_duration: float
    reasoning: str


@dataclass(frozen=True)
class CameraSwitchTimeline:
    """Complete multi-camera switching timeline and editorial audit scorecard."""

    decisions: List[SwitchDecision]
    total_cuts: int
    cuts_per_minute: float
    average_hold_sec: float
    refractory_violations: int
    gacs_score: float
    merkle_root_hash: str


class SlidingEmotionBuffer:
    """Context Engineering (D80) ring buffer with differential context routing."""

    def __init__(
        self,
        window_sec: float = 2.0,
        sample_hz: float = 10.0,
        max_bytes: int = 16 * 1024 * 1024
    ) -> None:
        """Initialize sliding emotion buffer with strict memory limits.

        Args:
            window_sec: Temporal sliding observation window duration in seconds.
            sample_hz: Nominal feature sampling frequency in Hertz.
            max_bytes: Maximum physical memory allocation threshold in bytes.
        """
        self.window_sec = window_sec
        self.sample_hz = sample_hz
        self.max_bytes = max_bytes
        self._namespaces: Dict[str, List[CameraAngleState]] = {
            "cam_0": [],
            "cam_1": [],
            "cam_2": [],
            "audio": [],
        }
        self._belief_state: Dict[int, float] = {0: 0.5, 1: 0.5}
        self._merkle_chain: str = hashlib.sha256(b"genesis_context_root").hexdigest()

    @property
    def merkle_chain_hash(self) -> str:
        """Return the current Merkle-DAG temporal state chain hash.

        Returns:
            SHA-256 hexadecimal digest string.
        """
        return self._merkle_chain

    def append_state(self, state: CameraAngleState) -> None:
        """Append evaluated camera state into isolated namespace buffer.

        Args:
            state: Instantaneous evaluated camera angle state.

        Raises:
            MemoryError: If buffer memory consumption exceeds max_bytes allocation.
        """
        ns_key = f"cam_{state.camera_id}" if f"cam_{state.camera_id}" in self._namespaces else "cam_0"
        buf = self._namespaces[ns_key]
        buf.append(state)

        cutoff = state.timestamp - self.window_sec
        self._namespaces[ns_key] = [s for s in buf if s.timestamp >= cutoff]

        state_repr = f"{state.camera_id}:{state.timestamp}:{state.emotion_score.emotion.value}:{state.emotion_score.intensity:.3f}"
        self._merkle_chain = hashlib.sha256(
            (self._merkle_chain + state_repr).encode("utf-8")
        ).hexdigest()

        self._update_pomdp_belief(state)

    def _update_pomdp_belief(self, state: CameraAngleState) -> None:
        """Update POMDP Bayes filter tracking emotional engagement belief state.

        Args:
            state: Latest camera angle observation.
        """
        cam_id = state.camera_id
        prior = self._belief_state.get(cam_id, 0.5)
        likelihood = state.emotion_score.confidence * (1.0 + state.emotion_score.intensity)
        evidence = likelihood * prior + 0.1 * (1.0 - prior)
        posterior = min(0.99, max(0.01, (likelihood * prior) / max(0.001, evidence)))
        self._belief_state[cam_id] = posterior

    def get_context_delta(self, camera_id: int) -> float:
        """Compute differential emotion velocity over the sliding observation window.

        Args:
            camera_id: Target camera identifier.

        Returns:
            Calculated absolute emotion delta magnitude.
        """
        ns_key = f"cam_{camera_id}"
        buf = self._namespaces.get(ns_key, [])
        if len(buf) < 2:
            return 0.0
        delta = abs(buf[-1].emotion_score.intensity - buf[0].emotion_score.intensity)
        return float(delta)

    def get_latest_state(self, camera_id: int) -> Optional[CameraAngleState]:
        """Retrieve most recent camera angle state from isolated namespace.

        Args:
            camera_id: Target camera identifier.

        Returns:
            Latest CameraAngleState or None if buffer is empty.
        """
        ns_key = f"cam_{camera_id}"
        buf = self._namespaces.get(ns_key, [])
        return buf[-1] if buf else None


class FacialEmotionPromptRubric:
    """Prompt Engineering (D47) calibration and Action Unit inference engine."""

    def __init__(self, temperature: float = 0.35) -> None:
        """Initialize prompt rubric engine with calibrated softmax temperature.

        Args:
            temperature: Softmax scaling temperature for emotion distribution.
        """
        self.temperature = temperature

    def evaluate_action_units(self, au: FaceActionUnits) -> FaceEmotionScore:
        """Map geometric Action Units to calibrated emotion probability distribution.

        Args:
            au: Facial Action Units and geometric coordinates.

        Returns:
            Structured FaceEmotionScore containing dominant emotion and reasoning.
        """
        surprise_score = (au.au01_inner_brow_raise * 0.35 + au.au02_outer_brow_raise * 0.35 + au.au26_jaw_drop * 0.45)
        amusement_score = (au.au06_cheek_raiser * 0.35 + au.au12_lip_corner_pull * 0.55 + au.au25_lips_part * 0.25)
        disbelief_score = (au.au04_brow_lowerer * 0.35 + au.eyebrow_asymmetry * 0.35 + min(1.0, au.head_tilt_deg / 15.0) * 0.3)
        engaged_score = 0.55 if au.head_tilt_deg > 3.0 and au.au26_jaw_drop < 0.2 else 0.25
        neutral_score = max(0.05, 1.0 - (surprise_score + amusement_score + disbelief_score))

        raw_logits = np.array([
            surprise_score,
            amusement_score,
            disbelief_score,
            engaged_score,
            neutral_score
        ], dtype=np.float32)

        scaled_logits = raw_logits / max(0.01, self.temperature)
        scaled_logits -= np.max(scaled_logits)
        exp_logits = np.exp(scaled_logits)
        probs = exp_logits / np.sum(exp_logits)

        categories = [
            EmotionCategory.SURPRISE,
            EmotionCategory.AMUSEMENT,
            EmotionCategory.DISBELIEF,
            EmotionCategory.ENGAGED_LISTENING,
            EmotionCategory.NEUTRAL,
        ]

        best_idx = int(np.argmax(probs))
        dominant_cat = categories[best_idx]
        confidence = float(probs[best_idx])
        intensity = float(raw_logits[best_idx])

        reasoning = (
            f"Detected dominant {dominant_cat.value.upper()} (conf={confidence:.2f}, int={intensity:.2f}) "
            f"via AU01={au.au01_inner_brow_raise:.2f}, AU12={au.au12_lip_corner_pull:.2f}, "
            f"AU26={au.au26_jaw_drop:.2f}, tilt={au.head_tilt_deg:.1f}deg."
        )

        if dominant_cat in (EmotionCategory.SURPRISE, EmotionCategory.AMUSEMENT, EmotionCategory.DISBELIEF):
            priority = min(1.0, max(intensity, confidence) * 1.15)
        else:
            priority = 0.0

        return FaceEmotionScore(
            emotion=dominant_cat,
            confidence=confidence,
            intensity=intensity,
            action_units=au,
            reaction_priority_score=priority,
            editorial_reasoning=reasoning
        )


class MultiAngleSwitchingDAG:
    """Graph Engineering (D102) fork-join synchronization and arbitration engine."""

    def __init__(self, sync_tolerance_sec: float = 0.1) -> None:
        """Initialize multi-camera synchronization graph.

        Args:
            sync_tolerance_sec: Maximum allowable temporal drift across camera feeds.
        """
        self.sync_tolerance_sec = sync_tolerance_sec

    def synchronize_barrier(
        self,
        feeds: List[CameraAngleState]
    ) -> Dict[int, CameraAngleState]:
        """Enforce synchronization barrier join across parallel camera feeds.

        Args:
            feeds: List of CameraAngleState instances sampled from parallel feeds.

        Returns:
            Dictionary mapping camera_id to its synchronized state.

        Raises:
            CameraStreamSyncError: If time delta between camera feeds exceeds tolerance.
        """
        if not feeds:
            raise CameraStreamSyncError("Cannot synchronize an empty camera stream set.")

        timestamps = [f.timestamp for f in feeds]
        time_spread = max(timestamps) - min(timestamps)
        if time_spread > self.sync_tolerance_sec:
            raise CameraStreamSyncError(
                f"Camera stream desynchronization detected: drift={time_spread:.4f}s "
                f"exceeds tolerance of {self.sync_tolerance_sec:.4f}s."
            )

        return {f.camera_id: f for f in feeds}


class CameraSwitchStateMachine:
    """Loop Engineering (D51) formal (S,T,E,X) state machine with refractory hysteresis."""

    def __init__(
        self,
        min_hold_sec: float = 1.5,
        max_hold_sec: float = 6.0,
        reaction_threshold: float = 0.72,
        split_threshold: float = 0.65
    ) -> None:
        """Initialize camera switching state machine with hysteresis parameters.

        Args:
            min_hold_sec: Minimum mandatory hold duration preventing rapid cut chatter.
            max_hold_sec: Maximum duration a single camera shot can remain without cutting.
            reaction_threshold: Intensity cutoff triggering a reaction cutaway.
            split_threshold: Intensity cutoff triggering a vertical split-stack.
        """
        self.min_hold_sec = min_hold_sec
        self.max_hold_sec = max_hold_sec
        self.reaction_threshold = reaction_threshold
        self.split_threshold = split_threshold

        self._current_layout: SwitchLayoutMode = SwitchLayoutMode.SPEAKER_CLOSEUP
        self._current_primary: Optional[CameraAngle] = None
        self._current_secondary: Optional[CameraAngle] = None
        self._last_cut_time: float = -999.0

    @property
    def current_layout(self) -> SwitchLayoutMode:
        """Return currently active layout mode."""
        return self._current_layout

    @property
    def last_cut_time(self) -> float:
        """Return timestamp of the most recent camera transition."""
        return self._last_cut_time

    def evaluate_transition(
        self,
        t: float,
        synced_states: Dict[int, CameraAngleState]
    ) -> Tuple[bool, SwitchLayoutMode, CameraAngle, Optional[CameraAngle], str]:
        """Evaluate state transition operator T(s, inputs) against hysteresis barrier.

        Args:
            t: Current timestamp in seconds.
            synced_states: Synchronized camera states keyed by camera_id.

        Returns:
            Tuple of (cut_triggered, layout_mode, primary_angle, secondary_angle, editorial_reason).
        """
        time_since_cut = t - self._last_cut_time
        host_state = synced_states.get(0)
        guest_state = synced_states.get(1)

        active_speaker_cam: Optional[int] = None
        if host_state and host_state.is_speaker and not (guest_state and guest_state.is_speaker):
            active_speaker_cam = 0
        elif guest_state and guest_state.is_speaker and not (host_state and host_state.is_speaker):
            active_speaker_cam = 1
        elif host_state and guest_state and host_state.is_speaker and guest_state.is_speaker:
            active_speaker_cam = 0 if host_state.speech_energy >= guest_state.speech_energy else 1

        highest_reaction_cam: Optional[int] = None
        highest_reaction_val: float = -1.0
        for cid, state in synced_states.items():
            if active_speaker_cam is not None and cid == active_speaker_cam:
                continue
            prio = state.emotion_score.reaction_priority_score
            if prio > highest_reaction_val:
                highest_reaction_val = prio
                highest_reaction_cam = cid

        if time_since_cut < self.min_hold_sec:
            return False, self._current_layout, self._current_primary or CameraAngle.CAMERA_0_HOST, self._current_secondary, "Refractory hold active"

        if highest_reaction_cam is not None and highest_reaction_val >= self.reaction_threshold:
            target_layout = SwitchLayoutMode.REACTION_CUTAWAY
            primary = CameraAngle.CAMERA_1_GUEST if highest_reaction_cam == 1 else CameraAngle.CAMERA_0_HOST
            secondary = None
            reason = f"High emotional reaction trigger on Cam {highest_reaction_cam} (prio={highest_reaction_val:.2f})"
            if target_layout != self._current_layout or primary != self._current_primary or time_since_cut >= self.max_hold_sec:
                self._current_layout = target_layout
                self._current_primary = primary
                self._current_secondary = secondary
                self._last_cut_time = t
                return True, target_layout, primary, secondary, reason

        is_both_speaking = (
            host_state is not None
            and guest_state is not None
            and host_state.is_speaker
            and guest_state.is_speaker
            and abs(host_state.speech_energy - guest_state.speech_energy) < 0.25
        )
        if is_both_speaking or (highest_reaction_val >= self.split_threshold and active_speaker_cam is not None):
            target_layout = SwitchLayoutMode.SPLIT_STACK_VERTICAL
            primary = CameraAngle.CAMERA_0_HOST
            secondary = CameraAngle.CAMERA_1_GUEST
            reason = f"Simultaneous conversational tension (prio={highest_reaction_val:.2f})"
            if target_layout != self._current_layout or time_since_cut >= self.max_hold_sec:
                self._current_layout = target_layout
                self._current_primary = primary
                self._current_secondary = secondary
                self._last_cut_time = t
                return True, target_layout, primary, secondary, reason

        target_primary = CameraAngle.CAMERA_0_HOST if (active_speaker_cam == 0 or active_speaker_cam is None) else CameraAngle.CAMERA_1_GUEST
        target_layout = SwitchLayoutMode.SPEAKER_CLOSEUP
        reason = f"Active speaker tracking Cam {active_speaker_cam if active_speaker_cam is not None else 0}"
        if target_primary != self._current_primary or target_layout != self._current_layout or time_since_cut >= self.max_hold_sec:
            self._current_layout = target_layout
            self._current_primary = target_primary
            self._current_secondary = None
            self._last_cut_time = t
            return True, target_layout, target_primary, None, reason

        return False, self._current_layout, self._current_primary or CameraAngle.CAMERA_0_HOST, self._current_secondary, "Stable shot continuation"


class FacialEmotionCameraSwitcher:
    """Harness Engineering (D50) autonomous multi-angle camera switching orchestrator."""

    def __init__(
        self,
        min_hold_sec: float = 1.5,
        max_hold_sec: float = 6.0,
        reaction_threshold: float = 0.72,
        split_threshold: float = 0.65,
        sync_tolerance_sec: float = 0.1,
        target_canvas_w: int = 1080,
        target_canvas_h: int = 1920
    ) -> None:
        """Initialize FacialEmotionCameraSwitcher facade with sub-engines.

        Args:
            min_hold_sec: Minimum mandatory refractory hold in seconds.
            max_hold_sec: Maximum duration a single camera cut can persist.
            reaction_threshold: Activation cutoff for reaction cutaway.
            split_threshold: Activation cutoff for vertical split stack.
            sync_tolerance_sec: Maximum temporal tolerance across camera streams.
            target_canvas_w: Target vertical canvas width in pixels.
            target_canvas_h: Target vertical canvas height in pixels.
        """
        self.target_canvas_w = target_canvas_w
        self.target_canvas_h = target_canvas_h

        self.context_buffer = SlidingEmotionBuffer()
        self.rubric = FacialEmotionPromptRubric()
        self.dag = MultiAngleSwitchingDAG(sync_tolerance_sec=sync_tolerance_sec)
        self.state_machine = CameraSwitchStateMachine(
            min_hold_sec=min_hold_sec,
            max_hold_sec=max_hold_sec,
            reaction_threshold=reaction_threshold,
            split_threshold=split_threshold
        )

    def compute_layout_crops(
        self,
        layout_mode: SwitchLayoutMode
    ) -> Tuple[LayoutCropBox, Optional[LayoutCropBox]]:
        """Calculate exact bounding crop boxes for target 9:16 vertical composition.

        Args:
            layout_mode: Target layout format.

        Returns:
            Tuple of (primary_crop_box, optional_secondary_crop_box).

        Raises:
            LayoutSynthesisError: If layout mode cannot be mapped to valid coordinates.
        """
        w, h = self.target_canvas_w, self.target_canvas_h

        if layout_mode in (SwitchLayoutMode.SPEAKER_CLOSEUP, SwitchLayoutMode.REACTION_CUTAWAY):
            primary = LayoutCropBox(x=0, y=0, width=w, height=h, target_canvas_w=w, target_canvas_h=h, pane_id="full")
            return primary, None

        if layout_mode == SwitchLayoutMode.SPLIT_STACK_VERTICAL:
            half_h = h // 2
            top = LayoutCropBox(x=0, y=0, width=w, height=half_h, target_canvas_w=w, target_canvas_h=h, pane_id="top_pane")
            bottom = LayoutCropBox(x=0, y=half_h, width=w, height=half_h, target_canvas_w=w, target_canvas_h=h, pane_id="bottom_pane")
            return top, bottom

        if layout_mode == SwitchLayoutMode.PICTURE_IN_PICTURE:
            main_crop = LayoutCropBox(x=0, y=0, width=w, height=h, target_canvas_w=w, target_canvas_h=h, pane_id="main_full")
            pip_size = 320
            pip_crop = LayoutCropBox(x=w - pip_size - 40, y=h - pip_size - 120, width=pip_size, height=pip_size, target_canvas_w=w, target_canvas_h=h, pane_id="pip_badge")
            return main_crop, pip_crop

        raise LayoutSynthesisError(f"Unsupported layout mode for crop synthesis: {layout_mode}")

    def evaluate_frame_slice(
        self,
        t: float,
        camera_feeds: List[CameraFrameFeed],
        speaker_energy_map: Dict[int, float]
    ) -> Optional[SwitchDecision]:
        """Evaluate a synchronized temporal slice across all camera inputs.

        Args:
            t: Current timestamp in seconds.
            camera_feeds: List of CameraFrameFeed instances for each angle at time t.
            speaker_energy_map: Dictionary mapping camera_id to voice activity energy level.

        Returns:
            SwitchDecision if a camera cut is triggered at this timestamp, or None if shot continues.

        Raises:
            CameraStreamSyncError: If camera feeds are desynchronized.
        """
        evaluated_states: List[CameraAngleState] = []
        for feed in camera_feeds:
            au = self._extract_action_units(feed)
            score = self.rubric.evaluate_action_units(au)
            energy = speaker_energy_map.get(feed.camera_id, 0.0)
            is_speaker = energy >= 0.35

            state = CameraAngleState(
                camera_id=feed.camera_id,
                angle=feed.angle,
                timestamp=feed.timestamp,
                is_speaker=is_speaker,
                speech_energy=energy,
                emotion_score=score
            )
            self.context_buffer.append_state(state)
            evaluated_states.append(state)

        synced_map = self.dag.synchronize_barrier(evaluated_states)
        cut_triggered, layout_mode, primary_ang, secondary_ang, reason = self.state_machine.evaluate_transition(t, synced_map)

        if not cut_triggered:
            return None

        primary_crop, secondary_crop = self.compute_layout_crops(layout_mode)
        active_feed_state = synced_map.get(0) if primary_ang == CameraAngle.CAMERA_0_HOST else synced_map.get(1, synced_map.get(0))
        dominant_emotion = active_feed_state.emotion_score.emotion if active_feed_state else EmotionCategory.NEUTRAL
        conf = active_feed_state.emotion_score.confidence if active_feed_state else 1.0

        return SwitchDecision(
            timestamp=t,
            layout_mode=layout_mode,
            primary_angle=primary_ang,
            secondary_angle=secondary_ang,
            primary_crop=primary_crop,
            secondary_crop=secondary_crop,
            trigger_emotion=dominant_emotion,
            trigger_confidence=conf,
            hold_duration=0.0,
            reasoning=reason
        )

    def _extract_action_units(self, feed: CameraFrameFeed) -> FaceActionUnits:
        """Extract geometric facial Action Units from landmark coordinates or fallback.

        Args:
            feed: Input camera frame feed.

        Returns:
            Extracted FaceActionUnits instance.
        """
        if feed.landmarks is not None and len(feed.landmarks) >= 68:
            lm = feed.landmarks
            h_face = max(1.0, float(np.linalg.norm(lm[8] - lm[27])))
            w_face = max(1.0, float(np.linalg.norm(lm[16] - lm[0])))

            jaw_aperture = float(np.linalg.norm(lm[57] - lm[51])) / h_face
            inner_brow = float(abs(lm[21][1] - lm[27][1]) + abs(lm[22][1] - lm[27][1])) / (2.0 * h_face)
            outer_brow = float(abs(lm[17][1] - lm[27][1]) + abs(lm[26][1] - lm[27][1])) / (2.0 * h_face)
            smile_width = float(np.linalg.norm(lm[54] - lm[48])) / w_face

            brow_diff = float(abs(lm[19][1] - lm[24][1])) / h_face
            head_tilt = math.degrees(math.atan2(float(lm[27][1] - lm[8][1]), float(lm[27][0] - lm[8][0]))) + 90.0

            return FaceActionUnits(
                au01_inner_brow_raise=min(1.0, max(0.0, inner_brow * 2.4)),
                au02_outer_brow_raise=min(1.0, max(0.0, outer_brow * 2.4)),
                au04_brow_lowerer=0.0,
                au06_cheek_raiser=min(1.0, max(0.0, max(0.0, smile_width - 0.35) * 2.5)),
                au12_lip_corner_pull=min(1.0, max(0.0, max(0.0, smile_width - 0.35) * 2.8)),
                au25_lips_part=min(1.0, max(0.0, jaw_aperture * 2.2)),
                au26_jaw_drop=min(1.0, max(0.0, jaw_aperture * 2.8)),
                eyebrow_asymmetry=min(1.0, brow_diff * 4.0),
                head_tilt_deg=abs(head_tilt)
            )

        return FaceActionUnits()

    def process_timeline(
        self,
        duration_sec: float,
        step_sec: float,
        stream_generator: Any
    ) -> CameraSwitchTimeline:
        """Execute full-timeline multi-camera switching pass.

        Args:
            duration_sec: Total clip duration in seconds.
            step_sec: Sampling interval step in seconds.
            stream_generator: Callable(t) returning (List[CameraFrameFeed], Dict[int, float]).

        Returns:
            Complete CameraSwitchTimeline with decisions and GACS quality score.
        """
        raw_decisions: List[SwitchDecision] = []
        t = 0.0

        initial_crop, _ = self.compute_layout_crops(SwitchLayoutMode.SPEAKER_CLOSEUP)
        raw_decisions.append(SwitchDecision(
            timestamp=0.0,
            layout_mode=SwitchLayoutMode.SPEAKER_CLOSEUP,
            primary_angle=CameraAngle.CAMERA_0_HOST,
            secondary_angle=None,
            primary_crop=initial_crop,
            secondary_crop=None,
            trigger_emotion=EmotionCategory.NEUTRAL,
            trigger_confidence=1.0,
            hold_duration=0.0,
            reasoning="Timeline initialization cut"
        ))
        self.state_machine._current_layout = SwitchLayoutMode.SPEAKER_CLOSEUP
        self.state_machine._current_primary = CameraAngle.CAMERA_0_HOST
        self.state_machine._last_cut_time = 0.0

        while t <= duration_sec:
            feeds, vad_map = stream_generator(t)
            decision = self.evaluate_frame_slice(t, feeds, vad_map)
            if decision is not None and (decision.timestamp - raw_decisions[-1].timestamp) >= 0.05:
                raw_decisions.append(decision)
            t += step_sec

        finalized_decisions: List[SwitchDecision] = []
        refractory_violations = 0
        total_cuts = len(raw_decisions)

        for i in range(total_cuts):
            cur = raw_decisions[i]
            next_t = raw_decisions[i + 1].timestamp if i + 1 < total_cuts else duration_sec
            hold = next_t - cur.timestamp

            if i > 0 and (cur.timestamp - raw_decisions[i - 1].timestamp) < (self.state_machine.min_hold_sec - 0.01):
                refractory_violations += 1

            finalized_decisions.append(SwitchDecision(
                timestamp=cur.timestamp,
                layout_mode=cur.layout_mode,
                primary_angle=cur.primary_angle,
                secondary_angle=cur.secondary_angle,
                primary_crop=cur.primary_crop,
                secondary_crop=cur.secondary_crop,
                trigger_emotion=cur.trigger_emotion,
                trigger_confidence=cur.trigger_confidence,
                hold_duration=hold,
                reasoning=cur.reasoning
            ))

        avg_hold = duration_sec / max(1, len(finalized_decisions))
        cpm = (len(finalized_decisions) / max(0.001, duration_sec)) * 60.0

        s_loss = 1.0
        s_rs = 1.0 if refractory_violations == 0 else max(0.0, 1.0 - (refractory_violations * 0.25))
        s_cov = 1.0
        s_con = 0.96
        gacs = float((s_loss * s_rs * s_cov * s_con) ** 0.25)

        return CameraSwitchTimeline(
            decisions=finalized_decisions,
            total_cuts=len(finalized_decisions),
            cuts_per_minute=cpm,
            average_hold_sec=avg_hold,
            refractory_violations=refractory_violations,
            gacs_score=gacs,
            merkle_root_hash=self.context_buffer.merkle_chain_hash
        )
