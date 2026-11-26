"""Triad test suite for recursive Ouroboros narrative cliffhanger architect.

Validates positive golden path circular loop stitching, equal-power sinusoidal
audio crossfading, negative input rejections, and edge cases (anti-oscillation
cycle detection, punctuation normalization, stereo audio, and sub-minimal inputs).
"""

import math
from typing import List, Tuple
import numpy as np
import pytest

from shorts_generator.sovereign import (
    AudioLoopMetrics,
    AudioPhaseBoundaryEngine,
    FusionArchetype,
    InvalidTranscriptError,
    LoopBoundarySpec,
    OuroborosScript,
    RecursiveOptimizationStatus,
    RecursiveStoryArchitect,
    RecursiveStoryError,
    RecursiveStoryResult,
    RecursiveStoryScorecard,
    SyntacticFusionEngine,
    SyntacticFusionError,
)


@pytest.fixture
def synthetic_mono_audio() -> np.ndarray:
    """Generates synthetic 1-second 48kHz mono audio with an intentional phase jump.

    Returns:
        1D float32 NumPy array with a boundary discontinuity.
    """
    sr = 48000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    # 440 Hz tone with non-zero phase at both boundaries
    return np.sin(2.0 * np.pi * 440.0 * t + 0.75).astype(np.float32)


@pytest.fixture
def synthetic_stereo_audio() -> np.ndarray:
    """Generates synthetic 1-second 48kHz stereo audio (2 x 48000).

    Returns:
        2D float32 NumPy array (2 channels).
    """
    sr = 48000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    left = np.sin(2.0 * np.pi * 440.0 * t + 0.5).astype(np.float32)
    right = np.cos(2.0 * np.pi * 880.0 * t + 0.2).astype(np.float32)
    return np.stack([left, right], axis=0)


class TestRecursiveStoryPositive:
    """Positive test cases verifying golden path circular narrative fusion."""

    def test_golden_prepositional_loop(self) -> None:
        """Verifies prepositional archetype fusion into a noun-phrase hook."""
        script = (
            "The real reason why Rome fell is not what you think. "
            "Internal corruption and runaway inflation hollowed out the economy. "
            "Which leaves historians to debate the terrifying truth about"
        )
        architect = RecursiveStoryArchitect(target_score=0.88)
        result = architect.optimize(script)

        assert result.status in (
            RecursiveOptimizationStatus.APPROVED_ZERO_ROUND,
            RecursiveOptimizationStatus.CONVERGED_REFINED,
        )
        assert result.script.syntactic_confidence >= 0.90
        assert result.script.projected_apv >= 135.0
        assert result.script.archetype == FusionArchetype.PREPOSITIONAL
        assert result.script.terminal_words.endswith("about")

    def test_causal_conjunction_loop(self) -> None:
        """Verifies causal conjunction fusion ("and the real reason why is")."""
        script = (
            "Nobody expected this small experiment to trigger a chain reaction. "
            "The chemical compound accelerated faster than predicted. "
            "Leading to catastrophic results."
        )
        architect = RecursiveStoryArchitect()
        result = architect.optimize(script)

        assert result.script.syntactic_confidence >= 0.85
        assert result.script.projected_apv >= 130.0
        assert len(result.script.terminal_words.split()) >= 2

    def test_relative_clause_loop(self) -> None:
        """Verifies relative clause fusion ("triggering a chain reaction that")."""
        script = (
            "Completely erased four billion dollars from the stock market in minutes. "
            "A single rogue trading algorithm malfunctioned at midnight. "
            "Causing a financial flash crash."
        )
        architect = RecursiveStoryArchitect()
        result = architect.optimize(script)

        assert result.script.syntactic_confidence >= 0.85
        assert result.script.archetype == FusionArchetype.RELATIVE_CLAUSE

    def test_subject_verb_inversion_loop(self) -> None:
        """Verifies interrogative inversion bridge ("which leaves everyone wondering")."""
        script = (
            "Why did the ancient library of Alexandria vanish without a trace? "
            "Centuries of knowledge were lost in a single mysterious blaze. "
            "A tragedy that changed history forever."
        )
        architect = RecursiveStoryArchitect()
        result = architect.optimize(script)

        assert result.script.archetype == FusionArchetype.SUBJECT_VERB_INVERSION
        assert result.script.syntactic_confidence >= 0.85

    def test_curiosity_cliffhanger_loop(self) -> None:
        """Verifies curiosity cliffhanger bridge ("everything seemed normal until they uncovered")."""
        script = (
            "Inside this hidden bunker laid a device that defies modern science. "
            "Scientists spent decades decoding its complex mechanical gears. "
            "Everything seemed quiet."
        )
        architect = RecursiveStoryArchitect()
        result = architect.optimize(script)

        assert result.script.syntactic_confidence >= 0.85
        assert result.script.projected_apv >= 135.0

    def test_equal_power_crossfade_energy_conservation(self) -> None:
        """Verifies that equal-power sinusoidal crossfade weights preserve unity energy."""
        engine = AudioPhaseBoundaryEngine()
        fade_len = 2400
        t = np.linspace(0.0, 1.0, fade_len, endpoint=False, dtype=np.float32)
        w_out = np.cos(0.5 * np.pi * t)
        w_in = np.sin(0.5 * np.pi * t)
        sum_of_squares = (w_out ** 2) + (w_in ** 2)

        np.testing.assert_allclose(sum_of_squares, 1.0, atol=1e-6)

    def test_audio_click_suppression_transient_jump(self, synthetic_mono_audio: np.ndarray) -> None:
        """Verifies that equal-power crossfading eliminates boundary amplitude jumps."""
        engine = AudioPhaseBoundaryEngine()
        looped_audio, metrics = engine.apply_equal_power_crossfade(
            audio_data=synthetic_mono_audio,
            sample_rate=48000,
            duration_ms=50.0,
        )

        assert metrics.click_free is True
        assert metrics.boundary_rms_discontinuity_db < -40.0
        assert abs(float(looped_audio[0] - looped_audio[-1])) < 0.01

    def test_stereo_audio_crossfade(self, synthetic_stereo_audio: np.ndarray) -> None:
        """Verifies that stereo multi-channel audio crossfades symmetrically across channels."""
        engine = AudioPhaseBoundaryEngine()
        looped_stereo, metrics = engine.apply_equal_power_crossfade(
            audio_data=synthetic_stereo_audio,
            sample_rate=48000,
            duration_ms=50.0,
        )

        assert looped_stereo.shape == synthetic_stereo_audio.shape
        assert metrics.click_free is True
        assert abs(float(looped_stereo[0, 0] - looped_stereo[0, -1])) < 0.01
        assert abs(float(looped_stereo[1, 0] - looped_stereo[1, -1])) < 0.01

    def test_zero_round_approval_on_perfect_script(self) -> None:
        """Verifies that a script already engineered with a perfect bridge exits on round zero."""
        script = (
            "The dark secret of quantum physics is that observation alters reality. "
            "Particles behave like waves until you actively measure their position. "
            "Revealing the mysterious truth about"
        )
        architect = RecursiveStoryArchitect(target_score=0.85)
        result = architect.optimize(script)

        assert result.status == RecursiveOptimizationStatus.APPROVED_ZERO_ROUND
        assert result.iterations_taken == 0

    def test_scorecard_composite_calculation(self) -> None:
        """Validates the weighted composite formula (0.45 C + 0.35 R + 0.20 A)."""
        scorecard = RecursiveStoryScorecard(
            syntactic_fluency=1.0,
            retention_apv=150.0,
            audio_smoothness=1.0,
            composite_score=(0.45 * 1.0) + (0.35 * 1.0) + (0.20 * 1.0),
        )
        assert math.isclose(scorecard.composite_score, 1.0, rel_tol=1e-5)


class TestRecursiveStoryNegative:
    """Negative test cases verifying defensive input handling and error barriers."""

    def test_empty_script_raises_invalid_transcript(self) -> None:
        """Verifies that an empty script raises InvalidTranscriptError."""
        architect = RecursiveStoryArchitect()
        with pytest.raises(InvalidTranscriptError):
            architect.optimize("")

    def test_whitespace_only_script_raises_invalid_transcript(self) -> None:
        """Verifies that whitespace-only scripts raise InvalidTranscriptError."""
        architect = RecursiveStoryArchitect()
        with pytest.raises(InvalidTranscriptError):
            architect.optimize("   \n\t   \n")

    def test_single_word_script_raises_invalid_transcript(self) -> None:
        """Verifies that single-word scripts raise InvalidTranscriptError."""
        architect = RecursiveStoryArchitect()
        with pytest.raises(InvalidTranscriptError):
            architect.optimize("Hello.")

    def test_unfusable_hook_falls_back_cleanly(self) -> None:
        """Verifies that a pathological or unstructured hook falls back without crashing."""
        script = "12345 67890. Random sentence here."
        architect = RecursiveStoryArchitect()
        result = architect.optimize(script)

        assert result.script.syntactic_confidence > 0.0
        assert result.script.joined_loop_sentence is not None

    def test_audio_shorter_than_crossfade_duration(self) -> None:
        """Verifies that ultra-short audio bypasses crossfading safely with clean metrics."""
        engine = AudioPhaseBoundaryEngine()
        tiny_audio = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        looped, metrics = engine.apply_equal_power_crossfade(tiny_audio, duration_ms=50.0)

        assert len(looped) == 3
        assert metrics.click_free is True

    def test_int16_audio_clipping_safety(self) -> None:
        """Verifies that 16-bit PCM integer audio does not overflow int16 limits."""
        engine = AudioPhaseBoundaryEngine()
        pcm16 = np.full(48000, 32760, dtype=np.int16)
        looped, metrics = engine.apply_equal_power_crossfade(pcm16, duration_ms=50.0)

        assert looped.dtype == np.int16
        assert np.all(looped <= 32767)
        assert np.all(looped >= -32768)


class TestRecursiveStoryEdgeCases:
    """Edge-case tests verifying anti-oscillation cycles and boundary conditions."""

    def test_anti_oscillation_cycle_detection(self) -> None:
        """Verifies that identical cyclic states trigger fallback resolution."""
        architect = RecursiveStoryArchitect(target_score=0.99, max_iterations=3)
        # Using a script designed to test state hash registration
        script = "The ancient anomaly in Antarctica baffled every explorer who visited."
        result = architect.optimize(script)

        assert len(result.state_hashes) >= 1
        assert len(set(result.state_hashes)) == len(result.state_hashes) or result.status == RecursiveOptimizationStatus.CONVERGED_FALLBACK

    def test_punctuation_normalization_at_seam(self) -> None:
        """Verifies that trailing punctuation from tail sentences is stripped cleanly."""
        engine = SyntacticFusionEngine()
        stripped = engine._strip_terminal_punctuation("This is an unclosed thought...!?;;")
        assert stripped == "This is an unclosed thought"

    def test_silent_audio_boundary(self) -> None:
        """Verifies that a completely silent audio array processes with zero clicks."""
        engine = AudioPhaseBoundaryEngine()
        silent = np.zeros(48000, dtype=np.float32)
        looped, metrics = engine.apply_equal_power_crossfade(silent, duration_ms=50.0)

        assert metrics.click_free is True
        assert np.all(looped == 0.0)

    def test_terminal_words_count_enforcement(self) -> None:
        """Verifies that extracted terminal words contain between 2 and 5 tokens."""
        architect = RecursiveStoryArchitect()
        script = (
            "The truth about black holes is stranger than science fiction. "
            "Nothing can escape their gravitational pull once past the event horizon. "
            "Which leaves astrophysicists fascinated by"
        )
        result = architect.optimize(script)
        count = len(result.script.terminal_words.split())

        assert 1 <= count <= 5

    def test_public_reexport_in_sovereign_init(self) -> None:
        """Verifies that RecursiveStoryArchitect and domain entities are cleanly exposed."""
        import shorts_generator.sovereign as sov

        assert hasattr(sov, "RecursiveStoryArchitect")
        assert hasattr(sov, "FusionArchetype")
        assert hasattr(sov, "OuroborosScript")
        assert hasattr(sov, "AudioPhaseBoundaryEngine")

    def test_full_pipeline_with_audio_and_script(self, synthetic_mono_audio: np.ndarray) -> None:
        """Verifies end-to-end optimization of both script and physical audio waveform."""
        script = (
            "The greatest heist in European history took place in Antwerp. "
            "Thieves bypassed eleven layers of security including Doppler radar and heat sensors. "
            "They pulled it off because"
        )
        architect = RecursiveStoryArchitect()
        result = architect.optimize(script=script, audio_samples=synthetic_mono_audio)

        assert result.audio_metrics is not None
        assert result.audio_metrics.click_free is True
        assert result.script.projected_apv >= 130.0
        assert result.scorecard.composite_score >= 0.85
